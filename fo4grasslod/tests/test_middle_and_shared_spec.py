"""Core darkening, and one shared smooth/spec map when the map would be constant."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest
from PIL import Image

from fo4grasslod import atlas, dds, shading
from fo4grasslod.ba2 import read_ba2
from fo4grasslod.canvas_opt import TextureMapping
from fo4grasslod.naming import ATLAS_TEXTURE, SHARED_SPECULAR_TEXTURE
from fo4grasslod.pipeline import bake_runtime_textures, build_commonwealth
from fo4grasslod.tools.inspect_nif import light_rows
from fo4grasslod.visual import VisualSettings

from test_build_fixes import _write_gid_groups
from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)


def _file(root: Path, rel: str) -> Path:
    return root / Path(*rel.split('\\'))


def _size(path: Path):
    h, w = struct.unpack_from('<II', path.read_bytes(), 12)
    return w, h


# ----------------------------------------------------------------------------- Core darkening


def test_middle_profile_is_one_on_the_crossing_and_zero_beyond_its_width():
    prof = shading.middle_profile(100, (40.0, 30.0), 50.0)  # reaches 15 texels either side
    assert prof[39] == pytest.approx(1.0, abs=0.01) and prof[40] == pytest.approx(1.0, abs=0.01)
    assert prof[24] == 0.0 and prof[56] == 0.0 and (prof[:25] == 0).all() and (prof[56:] == 0).all()
    assert prof[32] == pytest.approx(prof[47], abs=1e-6)  # symmetric about the crossing (40.0)
    assert np.all(np.diff(prof[25:40]) >= 0) and np.all(np.diff(prof[40:56]) <= 0)


def test_crossing_column_is_the_middle_of_the_view():
    # A view whose visible span [0.25, 0.75] fills texels 10..90 of a 100-wide canvas.
    m = TextureMapping(scale_u=160.0, scale_v=100.0, offset_u=30.0, offset_v=0.0, width=100, height=100)
    col, half = shading.crossing_columns(m)
    assert (col, half) == (50.0, 80.0)
    # Through the mapping: view u 0.5 lands on that column.
    assert m.to_view(np.array([[col / 100.0, 0.0]]))[0, 0] == pytest.approx(0.5)


def test_middle_darkening_off_changes_nothing():
    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, (32, 48, 4), dtype=np.uint8)
    plain = shading.apply_tint_and_darkening(rgba, (1.1, 1.0, 0.9), 20.0, 40.0)
    assert np.array_equal(shading.apply_tint_and_darkening(rgba, (1.1, 1.0, 0.9), 20.0, 40.0, 0.0, 80.0, (5, 7)), plain)
    assert np.array_equal(shading.apply_tint_and_darkening(rgba, (1, 1, 1), 0.0, 40.0, 0.0), rgba)


def test_middle_darkening_darkens_the_crossing_over_the_whole_height():
    rgba = np.full((40, 60, 4), 200, np.uint8)
    out = shading.apply_tint_and_darkening(rgba, (1, 1, 1), 0.0, 40.0, 50.0, 30.0, (30.0, 30.0))
    assert np.array_equal(out[..., 3], rgba[..., 3])
    assert (out[:, 29, :3] < 160).all() and (out[:, :20, :3] == 200).all() and (out[:, 40:, :3] == 200).all()
    assert (out[0] == out[-1]).all()  # the same in every row
    # Half the linear light on the crossing.
    lin = lambda v: shading._srgb_to_linear(np.float32(v) / 255.0)  # noqa: E731
    assert float(lin(out[0, 29, 0]) / lin(200)) == pytest.approx(0.5, abs=0.02)


def test_a_bake_darkens_its_textures_round_the_crossing(tmp_path, monkeypatch):
    seen = {}
    real = dds.write_dxt5_levels

    def capture(path, mips, **kw):  # what the build hands to the compressor
        seen[Path(path).name] = np.array(mips[0], copy=True).astype(int)
        return real(path, mips, **kw)

    monkeypatch.setattr(dds, 'write_dxt5_levels', capture)

    def bake(name, look):
        seen.clear()
        bake_runtime_textures(
            _stage(tmp_path / 'stage'), tmp_path / 'stage', tmp_path / name, workers=1, quality='high', visual=look
        )
        return dict(seen)

    plain = bake('plain', VisualSettings(billboard_variants=1.0, card_trim='off'))
    mid = bake('mid', VisualSettings(billboard_variants=1.0, card_trim='off', middle_darkening=50.0, middle_width=40.0))
    assert set(plain) == set(mid) and len(plain) == 2
    for name, a in plain.items():
        b = mid[name]
        assert np.array_equal(a[..., 3], b[..., 3])
        seen = a[..., 3] > 0
        drop = np.where(seen[..., None], a[..., :3] - b[..., :3], 0).sum(axis=(0, 2))
        cols = np.flatnonzero(seen.any(axis=0))
        centre = (cols[0] + cols[-1]) / 2
        assert drop.min() >= 0 and drop.max() > 0
        # Darkest round the middle of the view, nothing at its edges.
        assert abs(int(np.argmax(drop)) - centre) <= 0.15 * (cols[-1] - cols[0])
        assert drop[cols[0]] == 0 and drop[cols[-1]] == 0


# ----------------------------------------------------------------------------- shared smooth/spec map


def test_shared_specular_switches():
    assert not VisualSettings().shared_specular  # Specular strength 35, no Light wrap
    assert VisualSettings(lod_specular=0).shared_specular
    assert VisualSettings(light_wrap=50).shared_specular
    assert VisualSettings(light_wrap=50, lod_specular=80).shared_specular
    assert VisualSettings(lod_specular=0, game_gloss=True).shared_gloss_level == 0  # no pass-through: G is 0
    assert VisualSettings(light_wrap=1).shared_gloss_level == 0
    assert VisualSettings(light_wrap=1, game_gloss=True).shared_gloss_level == 1


@pytest.mark.parametrize('gloss', [0, 1])
def test_shared_specular_file(tmp_path, gloss):
    path = atlas.write_shared_specular(tmp_path, gloss=gloss)
    raw = path.read_bytes()
    assert path == _file(tmp_path, SHARED_SPECULAR_TEXTURE) and SHARED_SPECULAR_TEXTURE == ATLAS_TEXTURE[:-4] + '_s.dds'
    assert raw[84:88] == b'ATI2' and _size(path) == (4, 4) and len(raw) == 144
    rgb = np.asarray(Image.open(path).convert('RGB'))
    assert (rgb[..., 0] == 0).all() and (rgb[..., 1] == gloss).all()


def _spec_files(root: Path):
    return sorted(p.name for p in root.rglob('*_s.dds'))


@pytest.mark.parametrize(
    'look, gloss',
    [
        (dict(lod_specular=0), 0),
        (dict(light_wrap=100), 0),
        (dict(light_wrap=100, game_gloss=True), 1),
        (dict(light_wrap=60, lod_specular=80, build_atlas=True), 0),
    ],
)
def test_constant_map_is_one_small_file(tmp_path, look, gloss):
    staged = _stage(tmp_path / 'stage')
    rt = tmp_path / 'Runtime'
    # A build with its own maps first: the next build removes them.
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='high')
    own = _spec_files(rt)
    assert len(own) == 2 and 'commonwealth.grass_s.dds' not in own
    bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        rt,
        workers=1,
        quality='high',
        visual=VisualSettings(**look),
        preview_root=tmp_path / 'pv',
    )
    assert _spec_files(rt) == ['commonwealth.grass_s.dds']
    path = _file(rt, SHARED_SPECULAR_TEXTURE)
    assert _size(path) == (4, 4)
    assert (np.asarray(Image.open(path).convert('RGB'))[..., :2] == (0, gloss)).all()
    # And back: the textures' own maps again, the shared one gone.
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='high')
    assert _spec_files(rt) == own


def test_atlas_with_its_own_map_keeps_it(tmp_path):
    staged = _stage(tmp_path / 'stage')
    rt = tmp_path / 'Runtime'
    bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        rt,
        workers=1,
        quality='high',
        visual=VisualSettings(build_atlas=True),
        preview_root=tmp_path / 'pv',
    )
    d = _file(rt, ATLAS_TEXTURE)
    assert _spec_files(rt) == ['commonwealth.grass_s.dds'] and _size(d.with_name('commonwealth.grass_s.dds')) == _size(
        d
    ) != (4, 4)


def test_proxies_name_the_shared_map(tmp_path):
    staged = _stage(tmp_path / 'stage')
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid_groups(gids / 'Commonwealthx0000y0000.gid', [(MODEL, 12)])
    for name, look, shared in (
        ('plain', VisualSettings(), False),
        ('matte', VisualSettings(lod_specular=0), True),
        ('wrap', VisualSettings(light_wrap=100), True),
    ):
        cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / name / 'rt', workers=1, visual=look)
        build_commonwealth(gids, cards, tmp_path / name, workers=1, visual=look)
        nifs = read_ba2(tmp_path / name / 'FO4GrassLOD_Build.ba2').values()
        assert nifs and all((SHARED_SPECULAR_TEXTURE.encode() in d) == shared for d in nifs)
        assert all((b'_s.dds' in d) for d in nifs)
        # The inspection tool shows the slot (as it would in a .bto).
        rows = [r for d in nifs for r in light_rows(d)]
        assert rows and all((r['specular_texture'] == SHARED_SPECULAR_TEXTURE) == shared for r in rows)
        assert all(r['specular_texture'].endswith('_s.dds') for r in rows)
