"""The LOD shader and smooth/spec map from the grass material: Backlight source
Material, Light wrap and Gloss matching. At their defaults nothing of the output changes."""

from __future__ import annotations

import re
import struct
from dataclasses import replace

import numpy as np
import pytest

from fo4grasslod import pipeline, shading, viewerdata
from reference_ba2 import read_ba2
from fo4grasslod.lodgen import OPTIONS_NAME
from fo4grasslod.dds import decode_dds_level
from fo4grasslod.geometry import CardSpec
from fo4grasslod.materials import MaterialRecord
from fo4grasslod.nif_header import split_blocks
from fo4grasslod.nif_proxy import lighting_shader_values
from fo4grasslod.naming import ATLAS_TEXTURE
from fo4grasslod.pipeline import bake_runtime_textures, block_light, build_commonwealth, lod_block
from fo4grasslod.staging import StagedAssets
from fo4grasslod.tools.inspect_nif import light_rows
from fo4grasslod.visual import from_mapping

from test_build_fixes import _write_gid_groups
from test_lod_specular import ridged_normal
from test_pipeline_bake import MATERIAL, MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
from plain_look import plain

SHARED_SPECULAR_TEXTURE = ATLAS_TEXTURE[:-4] + '_s.dds'

OTHER = r'landscape\grass\syntheticother01.nif'


def _grass_material(staged: StagedAssets, **values) -> StagedAssets:
    mat = replace(staged.resolved_materials[MATERIAL], **values)
    return replace(staged, materials={MATERIAL: mat}, resolved_materials={MATERIAL: mat})


def test_settings_default_to_the_old_material():
    v = plain()
    assert (v.backlight_reference, v.light_wrap, v.game_gloss, v.material_light) == ('fixed', 0.0, False, False)
    on = from_mapping({'backlight_reference': 'material', 'light_wrap': '60', 'game_gloss': 'true'}, strict=True)
    assert (on.backlight_reference, on.light_wrap, on.wrap, on.game_gloss, on.material_light) == (
        'material',
        60.0,
        0.6,
        True,
        True,
    )
    assert plain(light_wrap=1).material_light and plain(backlight_reference='material').material_light
    with pytest.raises(ValueError, match='Backlight source'):
        from_mapping({'backlight_reference': 'grass'}, strict=True)
    with pytest.raises(ValueError, match='Light wrap'):
        from_mapping({'light_wrap': '101'}, strict=True)


def test_lod_blocks_are_four_cells_wide():
    assert lod_block(0, 0) == lod_block(3, 3) == (0, 0)
    assert lod_block(4, 0) == (4, 0) and lod_block(7, -1) == (4, -4)
    assert lod_block(-1, -1) == lod_block(-4, -4) == (-4, -4) and lod_block(-5, 8) == (-8, 8)


def test_block_light_is_the_weighted_mean_of_the_materials():
    cards = {
        'a': CardSpec(100, 100, 0, material_backlight=1.0, material_rolloff=4.0),
        'b': CardSpec(100, 50, 0, material_backlight=0.0, material_rolloff=1.2),
    }
    cells = [((0, 0), {'a': 10, 'b': 20}), ((3, 3), {'b': 10}), ((4, 0), {'a': 5}), ((-1, -1), {'b': 7, 'unknown': 3})]
    both = block_light(cells, cards, plain(backlight_reference='material', light_wrap=100))
    # Block (0, 0): a 10 x 10,000 against b 30 x 5,000 square units of card.
    assert both[(0, 0)] == (0.4, 2.32)
    # A block of one type has that type's values; backlight stays just inside 0..1.
    assert both[(4, 0)] == (pipeline.BLOCK_BACKLIGHT_MAX, 4.0)
    assert both[(-4, -4)] == (pipeline.BLOCK_BACKLIGHT_MIN, 1.2)
    # Both ends store as 0 and 1 in the 8 bits the game keeps.
    assert round(pipeline.BLOCK_BACKLIGHT_MAX * 255) == 255 and round(pipeline.BLOCK_BACKLIGHT_MIN * 255) == 0
    # Light wrap alone: a share of the rolloff, backlight still the fixed one.
    half = block_light(cells, cards, plain(light_wrap=50))
    assert half[(0, 0)] == (pipeline.BLOCK_BACKLIGHT_MAX, 1.16) and half[(4, 0)][1] == 2.0
    # Backlight is a percentage of the material's.
    dim = block_light(cells, cards, plain(backlight_reference='material', backlight=50))
    assert dim[(0, 0)] == (0.2, 0.0) and dim[(4, 0)] == (0.5, 0.0)


def _shaders(ba2) -> dict[str, list[tuple[float, float]]]:
    """Every proxy NIF's (backlight power, subsurface rolloff), one pair per shader."""
    out = {}
    for name, data in read_ba2(ba2).items():
        _h, blocks, _end = split_blocks(data)
        vals = [lighting_shader_values(b) for _i, typ, _o, b in blocks if typ == 'BSLightingShaderProperty']
        out[name.lower()] = [(round(v['backlight_power'], 4), round(v['subsurface_rolloff'], 4)) for v in vals]
    return out


def test_proxies_carry_one_pair_per_lod_block(tmp_path):
    staged = _grass_material(_stage(tmp_path / 'stage'), backlight_power=0.36, subsurface=True, subsurface_rolloff=4.0)
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='medium')
    card = cards[MODEL]
    assert (card.material_backlight, card.material_rolloff) == (0.36, 4.0)
    # A second grass type with another material, same card.
    cards = {MODEL: card, OTHER: replace(card, material_backlight=0.0, material_rolloff=1.2)}
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid_groups(gids / 'Commonwealthx0000y0000.gid', [(MODEL, 30), (OTHER, 10)])
    _write_gid_groups(gids / 'Commonwealthx0001y0002.gid', [(OTHER, 20)])
    _write_gid_groups(gids / 'Commonwealthx0004y0000.gid', [(MODEL, 15)])
    _write_gid_groups(gids / 'Commonwealthx0009y0005.gid', [(OTHER, 5)])

    unlit = build_commonwealth(gids, cards, tmp_path / 'plain', workers=1)
    old = _shaders(tmp_path / 'plain' / 'FO4GrassLOD_Build.ba2')
    assert len(old) == 4 and all(pair == (1.0, 0.0) for pairs in old.values() for pair in pairs)
    # Backlight alone is still the plain setting.
    build_commonwealth(gids, cards, tmp_path / 'dim', workers=1, visual=plain(backlight=40))
    assert {p for pairs in _shaders(tmp_path / 'dim' / 'FO4GrassLOD_Build.ba2').values() for p in pairs} == {(0.4, 0.0)}

    look = plain(backlight_reference='material', light_wrap=100)
    summary = build_commonwealth(gids, cards, tmp_path / 'lit', workers=1, visual=look)
    assert (summary.instances, summary.proxy_shapes) == (unlit.instances, unlit.proxy_shapes)
    lit = _shaders(tmp_path / 'lit' / 'FO4GrassLOD_Build.ba2')
    by_cell = {
        tuple(int(n) for n in re.findall(r'-?\d+', name.rsplit('\\', 1)[-1])[-2:]): set(p) for name, p in lit.items()
    }
    # 30 + 10 placements of the two types in cell (0, 0) and 20 of the second in (1, 2): one block.
    mean = (round(0.36 * 30 / 60, 3), round((4.0 * 30 + 1.2 * 30) / 60, 3))
    assert by_cell[(0, 0)] == by_cell[(1, 2)] == {mean}
    assert by_cell[(4, 0)] == {(0.36, 4.0)}
    assert by_cell[(9, 5)] == {(pipeline.BLOCK_BACKLIGHT_MIN, 1.2)}
    # With Light wrap the shaders are written as xLODGen writes its own (it keeps them: pass-through),
    # and the options file says so.
    opts = (tmp_path / 'lit' / OPTIONS_NAME).read_text(encoding='utf-8').splitlines()
    assert opts[1] == 'PassThruMeshMask=fo4grasslod\\commonwealth\\cells\\'
    assert all('fo4grasslod\\commonwealth\\cells\\' in row.lower() for row in opts[2:])
    assert 'PassThruMeshMask' not in (tmp_path / 'plain' / OPTIONS_NAME).read_text(encoding='utf-8')
    for data in read_ba2(tmp_path / 'lit' / 'FO4GrassLOD_Build.ba2').values():
        _h, blocks, _end = split_blocks(data)
        for v in (lighting_shader_values(b) for _i, typ, _o, b in blocks if typ == 'BSLightingShaderProperty'):
            assert (v['flags1'], v['flags2'] & ~0x20, v['specular_colour'], v['glossiness']) == (
                0x80400001,
                0x15,
                (1.0, 1.0, 1.0),
                1.0,
            )
    # Nothing else of the proxies changes: same bytes once those values are put back. (With Light
    # wrap every texture set names the one shared smooth/spec map, as with Specular strength 0.)
    build_commonwealth(gids, cards, tmp_path / 'matte', workers=1, visual=plain(lod_specular=0))
    before, after = (
        read_ba2(tmp_path / 'matte' / 'FO4GrassLOD_Build.ba2'),
        read_ba2(tmp_path / 'lit' / 'FO4GrassLOD_Build.ba2'),
    )
    assert all(SHARED_SPECULAR_TEXTURE.encode() in d for d in after.values())
    assert not any(
        SHARED_SPECULAR_TEXTURE.encode() in d for d in read_ba2(tmp_path / 'plain' / 'FO4GrassLOD_Build.ba2').values()
    )
    assert list(before) == list(after)
    for name in before:
        a, b = bytearray(before[name]), bytearray(after[name])
        assert len(a) == len(b)
        _h, blocks, _end = split_blocks(after[name])
        for _i, typ, off, _block in blocks:
            if typ == 'BSLightingShaderProperty':
                b[off + 96 : off + 100] = struct.pack('<f', 0.0)
                b[off + 104 : off + 108] = struct.pack('<f', 1.0)
                b[off + 16 : off + 24] = a[off + 16 : off + 24]  # flags
                b[off + 80 : off + 92] = struct.pack('<3f', 0.0, 0.0, 0.0)  # specular colour
        assert a == b, name
    # Material backlight without Light wrap: xLODGen keeps the backlight anyway, so no pass-through.
    build_commonwealth(gids, cards, tmp_path / 'back', workers=1, visual=plain(backlight_reference='material'))
    assert 'PassThruMeshMask' not in (tmp_path / 'back' / OPTIONS_NAME).read_text(encoding='utf-8')
    # The inspection tool reads the same values back (as it does from a BTO).
    name, data = next(iter(after.items()))
    rows = light_rows(data)
    assert rows and all(r['triangles'] > 0 and r['texture'].startswith('textures') for r in rows)
    assert {(round(r['backlight_power'], 4), round(r['subsurface_rolloff'], 4)) for r in rows} == set(lit[name.lower()])


def test_material_values_of_the_card():
    """Backlight power at most 1, whatever the Back Lighting switch says; rolloff only with Subsurface."""
    for values, want in (
        (dict(backlight_power=12.5, back_lighting=False, subsurface=True, subsurface_rolloff=4.25), (1.0, 4.25)),
        (dict(backlight_power=0.1, back_lighting=True, subsurface=False, subsurface_rolloff=3.0), (0.1, 0.0)),
        (dict(), (0.0, 0.0)),
    ):
        mat = replace(
            MaterialRecord(MATERIAL, 'BGSM', '', 'd.dds', 0, 0, 1, 1, 1, True, 128, True, False, False), **values
        )
        got = viewerdata.material_light(mat)
        assert (got['backlight'], got['rolloff']) == want


def test_game_gloss_fold_of_a_material():
    mat = MaterialRecord(MATERIAL, 'BGSM', '', 'd.dds', 0, 0, 1, 1, 1, True, 128, True, False, False)
    dry = replace(mat, smoothness=0.48, specular_multiplier=0.7)
    assert shading.game_gloss_fold(dry) == (1.0, 1.0)  # no wetness values: the game uses them once
    wet = replace(dry, wetness_spec_scale=0.25, wetness_spec_power_scale=2.0)
    assert shading.game_gloss_fold(wet) == (0.7, 0.48)
    assert shading.game_gloss_fold(replace(dry, wetness_spec_power_scale=2.0)) == (1.0, 0.48)
    light = viewerdata.material_light(wet)
    assert (light['spec_fold'], light['gloss_fold']) == (0.7, 0.48)
    # The same as gamelight's factors for the real grass, over the factors folded in once.
    import reference_gamelight as gamelight

    gloss, spec = gamelight.gloss_spec_factors(0.48, 0.7, 2.0, 0.25)
    assert gloss == pytest.approx(0.48 * 0.48) and spec == pytest.approx(0.7 * 0.7)


def test_fold_multiplies_the_source_before_the_mask_and_the_cap():
    rng = np.random.default_rng(3)
    spec = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
    n = ridged_normal()
    for args in ((35.0, 0.0, shading.SPEC_GLOSS_RANGE), (100.0, 1.0, 0.7), (60.0, 0.4, 0.3)):
        plain = shading.apply_lod_specular(spec, n, *args)
        assert np.array_equal(plain, shading.apply_lod_specular(spec, n, *args, fold=(1.0, 1.0)))
        out = shading.apply_lod_specular(spec, n, *args, fold=(0.7, 0.48))
        assert np.all(out[..., :2] <= plain[..., :2]) and out[..., 1].mean() < plain[..., 1].mean()
        assert np.array_equal(out[..., 2], spec[..., 2])
    # With no mask and no cap the map is the source times the factors.
    full = shading.apply_lod_specular(spec, n, 100.0, 1.0, 0.7, fold=(0.7, 0.48))
    want_r = np.floor(np.float32(spec[..., 0]) * np.float32(0.7) + 0.5)
    want_g = np.floor(np.float32(spec[..., 1]) * np.float32(0.48) + 0.5)
    assert np.array_equal(full[..., 0], want_r.astype(np.uint8)) and np.array_equal(
        full[..., 1], want_g.astype(np.uint8)
    )
    # A specular multiplier above 1 cannot take the map past white.
    assert shading.apply_lod_specular(spec, n, 100.0, 1.0, 0.7, fold=(3.0, 1.0))[..., 0].max() == 255


def test_a_build_with_game_gloss_writes_the_folded_map(tmp_path):
    staged = _grass_material(
        _stage(tmp_path / 'stage'),
        smoothness=0.5,
        specular_multiplier=0.5,
        wetness_spec_scale=0.25,
        wetness_spec_power_scale=2.0,
    )
    looks = {'off': plain(lod_specular=100, specular_spread=100, specular_gloss=0.7), 'on': None}
    looks['on'] = replace(looks['off'], game_gloss=True)
    maps = {}
    for name, look in looks.items():
        events = []
        bake_runtime_textures(
            staged, tmp_path / 'stage', tmp_path / name, workers=1, quality='medium', visual=look, events=events.append
        )
        model = next(e for e in events if e.get('type') == 'model')
        assert model['look']['game_gloss'] is (name == 'on')
        assert model['look']['material'] == {'backlight': 0.0, 'rolloff': 0.0, 'spec_fold': 0.5, 'gloss_fold': 0.5}
        maps[name] = np.asarray(
            decode_dds_level(next((tmp_path / name).rglob('*_s.dds')).read_bytes(), 0).convert('RGB')
        )
    off, on = maps['off'].astype(np.float32), maps['on'].astype(np.float32)
    seen = off[..., 1] > 8
    assert seen.any()
    assert abs(float((on[..., 1][seen] / off[..., 1][seen]).mean()) - 0.5) < 0.06
    assert abs(float((on[..., 0][seen] / np.maximum(off[..., 0][seen], 1)).mean()) - 0.5) < 0.08
