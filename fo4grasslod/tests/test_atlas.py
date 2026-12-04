"""Shared normal map and Build atlas."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
from PIL import Image

from fo4grasslod import atlas, texconv
from fo4grasslod.dds import decode_dds_level
from fo4grasslod.geometry import build_proxy
from fo4grasslod.gid import read_gid
from fo4grasslod.naming import ATLAS_TEXTURE, SHARED_NORMAL_TEXTURE, runtime_texture_path
from fo4grasslod.nif_proxy import build_proxy_nif, parse_proxy_nif
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings
from fo4grasslod.variants import to_atlas
from test_pipeline_bake import MODEL, _stage, _write_gid
from test_quality import SCENE, _scene
from fo4grasslod import dds

ON = VisualSettings(build_atlas=True)


def _two_models(root: Path):
    a, b = _stage(root), _scene(root)
    return replace(
        a,
        meshes={**a.meshes, **b.meshes},
        materials={**a.materials, **b.materials},
        resolved_materials={**a.resolved_materials, **b.resolved_materials},
        diffuse_resources=tuple(sorted(set(a.diffuse_resources) | set(b.diffuse_resources))),
    )


def _file(root: Path, rel: str) -> Path:
    return root / Path(*rel.split('\\'))


def _size(path: Path):
    h, w = struct.unpack_from('<II', path.read_bytes(), 12)
    return w, h


def test_shared_normal_map_file(tmp_path):
    path = atlas.write_shared_normal(tmp_path)
    raw = path.read_bytes()
    assert path == _file(tmp_path, SHARED_NORMAL_TEXTURE)
    assert raw[84:88] == b'ATI2' and _size(path) == (4, 4) and len(raw) == 144
    rgb = np.asarray(Image.open(path).convert('RGB'))
    assert (rgb[..., 0] == 128).all() and (rgb[..., 1] == 0).all()  # tangent-space (0,-1,0)


@pytest.mark.parametrize('quality', ['medium', 'high'])
def test_build_atlas_leaves_three_grass_textures(tmp_path, quality):
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    events, info = [], {}
    cards, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        rt,
        workers=1,
        quality=quality,
        visual=ON,
        preview_root=pv,
        atlas_info=info,
        events=events.append,
    )
    assert {p.name for p in rt.rglob('*.dds')} == {
        'commonwealth.grass.dds',
        'commonwealth.grass_s.dds',
        'commonwealth.grass_n.dds',
    }
    assert info['built'] and info['textures'] == sum(len(b.views) for b in bakes.values())
    d = _file(rt, ATLAS_TEXTURE)
    w, h = _size(d)
    assert (w, h) == (info['width'], info['height']) and w & (w - 1) == 0 and h & (h - 1) == 0
    assert _size(d.with_name('commonwealth.grass_s.dds')) == (w, h)
    # The live panels read the models' own textures from the preview folder.
    tex = [e for e in events if e['type'] == 'texture']
    assert tex and all(e['location'] == 'preview' and _file(pv, e['texture']).exists() for e in tex)
    # Every card samples the atlas, inside the place of the texture it was fitted to.
    plan_alpha = np.asarray(Image.open(d).convert('RGBA'))[..., 3]
    for card in cards.values():
        assert card.texture_path == ATLAS_TEXTURE
        for vc in card.variants or (card,):
            assert vc.texture_path == ATLAS_TEXTURE and len(vc.uv_transforms) == len(vc.plane_vertex_counts)
    gid = tmp_path / 'Commonwealthx0001y0002.gid'
    _write_gid(gid, MODEL, 300)
    proxy = build_proxy(read_gid(gid), cards)
    assert {s.texture_path for s in proxy.shapes} == {ATLAS_TEXTURE}
    parsed = parse_proxy_nif(build_proxy_nif(proxy)[0])
    for t in parsed.textures.values():
        assert t[0] == ATLAS_TEXTURE and t[1] == SHARED_NORMAL_TEXTURE and t[7] == ATLAS_TEXTURE[:-4] + '_s.dds'
    for s in proxy.shapes:
        assert s.uvs.min() >= 0 and s.uvs.max() <= 1
    assert plan_alpha[0].max() < 128 and plan_alpha[-1].max() < 128


def test_atlas_cards_never_reach_another_texture(tmp_path):
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='high', visual=ON, preview_root=pv
    )
    # Re-plan from the preview textures to know where each one went.
    tiles = []
    for model in sorted(bakes):
        polys = atlas.card_polygons(model, bakes[model].card)
        for v in bakes[model].views:
            data = np.load(_file(pv, v.texture).with_suffix('.npz'))
            tiles.append(atlas.AtlasTile(v.texture, data['rgba'], data['spec'], polys[v.texture]))
    plan = atlas.plan_atlas(tiles)
    raw = _file(rt, ATLAS_TEXTURE).read_bytes()
    for level in range(0, 4):
        a = np.asarray(decode_dds_level(raw, level).convert('RGBA'))[..., 3].astype(int)
        H, W = a.shape
        for t in tiles:
            x, y = plan.offsets[t.texture]
            th, tw = t.rgba.shape[:2]
            own = np.zeros((H, W), bool)
            own[y >> level : (y + th) >> level, x >> level : (x + tw) >> level] = True
            for poly in t.polygons:
                p = np.asarray(to_atlas(poly, plan.transform(t.texture))) * (W, H)
                ys, xs = np.mgrid[0:H, 0:W]
                inside = np.ones((H, W), bool)
                n = len(p)
                area = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
                sgn = 1 if area > 0 else -1
                for i in range(n):
                    (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
                    edge = np.hypot(x1 - x0, y1 - y0) or 1
                    inside &= sgn * ((x1 - x0) * (ys + 0.5 - y0) - (y1 - y0) * (xs + 0.5 - x0)) / edge >= -1
                assert not (inside & ~own & (a >= 128)).any(), (t.texture, level)


def test_atlas_keeps_each_texture_own_mips(tmp_path):
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    _cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=ON, preview_root=pv
    )
    tiles = []
    for model in sorted(bakes):
        for v in bakes[model].views:
            data = np.load(_file(pv, v.texture).with_suffix('.npz'))
            tiles.append(atlas.AtlasTile(v.texture, data['rgba'], data['spec'], []))
    plan = atlas.plan_atlas(tiles)
    diffuse, specular = atlas.compose_levels(plan, tiles, 128)
    from fo4grasslod.dds import mip_chain

    for t in tiles:
        # The texture's plain chain: cards reaching outside read the atlas margin, so
        # nothing is erased from any level.
        own = mip_chain(t.rgba, threshold=128)
        x, y = plan.offsets[t.texture]
        for k in range(plan.exact_levels + 1):
            if min(own[0].shape[:2]) >> k < atlas.EXACT_MIN_TEXELS:
                break
            got = diffuse[k][y >> k : (y >> k) + own[k].shape[0], x >> k : (x >> k) + own[k].shape[1]]
            assert np.array_equal(got, own[k]), (t.texture, k)
        assert x % plan.align == 0 and y % plan.align == 0
    assert diffuse[-1].shape[:2] == (1, 1) and len(diffuse) == len(specular)


def test_too_large_atlas_keeps_separate_textures(tmp_path, monkeypatch):
    monkeypatch.setattr(atlas, 'ATLAS_MAX_SIDE', 16)
    monkeypatch.setattr(atlas.plan_atlas, '__kwdefaults__', {'margin': atlas.ATLAS_MARGIN, 'max_side': 16})
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    info = {}
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=ON, preview_root=pv, atlas_info=info
    )
    assert not info['built'] and 'larger than' in info['reason']
    assert all(c.texture_path is None for c in cards.values())
    names = {p.name for p in rt.rglob('*.dds')}
    assert 'commonwealth.grass.dds' not in names and 'commonwealth.grass_n.dds' in names
    for model in (MODEL, SCENE):
        rel = runtime_texture_path(model)
        assert _file(rt, rel).read_bytes() == _file(pv, rel).read_bytes()


def test_switching_atlas_on_and_off_leaves_only_what_the_build_uses(tmp_path):
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    # xLODGen's object LOD atlas shares the folder; it stays
    keep = rt / 'textures' / 'terrain' / 'commonwealth' / 'objects' / 'commonwealth.objects.dds'
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b'keep me')
    # An old build's per-model normal maps go away.
    old_n = _file(rt, runtime_texture_path(MODEL)[:-4] + '_n.dds')
    old_n.write_bytes(b'old')
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='medium')
    separate = {p.name for p in rt.rglob('*.dds')} - {keep.name}
    assert not old_n.exists() and 'commonwealth.grass_n.dds' in separate and 'commonwealth.grass.dds' not in separate
    assert len(separate) == 2 * 2 + 1
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=ON, preview_root=pv)
    assert {p.name for p in rt.rglob('*.dds')} - {keep.name} == {
        'commonwealth.grass.dds',
        'commonwealth.grass_s.dds',
        'commonwealth.grass_n.dds',
    }
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='medium')
    assert {p.name for p in rt.rglob('*.dds')} - {keep.name} == separate
    assert keep.read_bytes() == b'keep me'


def test_webui_reads_preview_textures_from_the_preview_folder(tmp_path):
    from test_live_panels import _load_webui

    webui = _load_webui(tmp_path)
    rel = r'textures\terrain\commonwealth\objects\x_1234abcd.dds'
    assert webui._runtime_texture_file(rel) == webui.OUTPUT_DIR / 'Runtime' / Path(*rel.split('\\'))
    assert webui._runtime_texture_file(rel, 'preview') == webui.OUTPUT_DIR / '_staging' / 'Preview' / Path(
        *rel.split('\\')
    )
    webui.JOB.add_event({'type': 'texture', 'file': 'x_1234abcd.dds', 'texture': rel, 'location': 'preview'})
    assert webui.JOB.texture_path('x_1234abcd.dds') == webui._runtime_texture_file(rel, 'preview')


def test_alignment_grows_with_texture_size():
    def tiles(h, w):
        z = np.broadcast_to(np.zeros(1, np.uint8), (h, w, 4))
        return [atlas.AtlasTile(f't{i}', z, None, []) for i in range(3)]

    def alignment(ts):
        return atlas._alignment(min(min(t.rgba.shape[:2]) for t in ts))

    # Each texture stays whole in the atlas's mips until it is 4 texels across.
    assert alignment(tiles(32, 256)) == 16  # size 64: the minimum
    assert alignment(tiles(256, 2048)) == 64  # size 512
    assert alignment(tiles(64, 512)) == 16
    plan = atlas.plan_atlas(tiles(256, 2048), max_side=65536)
    assert plan.align == 64 and plan.exact_levels == 6
    assert all(x % 64 == 0 and y % 64 == 0 for x, y in plan.offsets.values())


@pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in is a Python script, not an .exe')
def test_build_atlas_with_texconv(tmp_path, monkeypatch):
    # With texconv the textures are written when each model's batch ends, so the preview
    # folder did not exist yet when the bake saved the model's .npz (every model failed).
    import bc7_standin

    exe, _log = bc7_standin.install(tmp_path, monkeypatch)
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    failed, info = {}, {}
    texconv.configure(str(exe))
    try:
        cards, _ = bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            rt,
            workers=1,
            quality='medium',
            visual=ON,
            preview_root=pv,
            atlas_info=info,
            failed=failed,
        )
    finally:
        texconv.configure(None)
    assert not failed and cards
    assert info['built']
    assert {p.name for p in rt.rglob('*.dds')} == {
        'commonwealth.grass.dds',
        'commonwealth.grass_s.dds',
        'commonwealth.grass_n.dds',
    }
    # The atlas itself went through texconv too (BC7 payload, DX10 header).
    raw = _file(rt, ATLAS_TEXTURE).read_bytes()
    assert struct.unpack_from('<I', raw, 128)[0] == 98
    assert list(pv.rglob('*.npz'))


def test_every_shape_has_its_own_shader_and_texture_set(tmp_path):
    # LODGen keeps the texture of only one of the shapes that share a shader property or a
    # texture set in a NIF and writes the others with its fallback (Shared\\FlatWhite01_d.dds):
    # in the 0.2.9.19 atlas BTOs one grass type per cell had the atlas, every other the
    # fallback. With the atlas all shapes of a cell use the same texture, so each needs its own.
    staged = _two_models(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='medium',
        visual=ON,
        preview_root=tmp_path / 'pv',
    )
    assert len(cards) == 2
    # One cache cell with both grass types: two groups in one file.
    gid = tmp_path / 'Commonwealthx0001y0002.gid'
    groups = []
    for seed, model in enumerate(sorted(cards)):
        _write_gid(gid, model, 300, seed=seed + 1)
        groups.append(gid.read_bytes()[4:])
    gid.write_bytes(struct.pack('<I', len(groups)) + b''.join(groups))
    proxy = build_proxy(read_gid(gid), cards)
    assert len(proxy.shapes) >= 2 and {s.texture_path for s in proxy.shapes} == {ATLAS_TEXTURE}
    data, stats = build_proxy_nif(proxy)
    parsed = parse_proxy_nif(data)
    shaders = [s.shader_ref for s in parsed.shapes]
    assert len(set(shaders)) == len(parsed.shapes)
    assert len(parsed.textures) == len(parsed.shapes) and stats.texture_count == 1
    assert all(t[0] == ATLAS_TEXTURE and t[1] == SHARED_NORMAL_TEXTURE for t in parsed.textures.values())
    # The gate refuses a NIF whose shapes share the blocks: point shape 2 at shape 1's shader.
    from fo4grasslod.nif_header import split_blocks

    _h, blocks, _end = split_blocks(data)
    second = [off for _i, typ, off, _b in blocks if typ == 'BSTriShape'][1]
    shared = bytearray(data)
    struct.pack_into('<i', shared, second + 92, shaders[0])
    with pytest.raises(ValueError, match='share a shader'):
        parse_proxy_nif(bytes(shared))
    # The check that runs on every generated NIF counts the blocks: a NIF with
    # fewer shader properties or texture sets than shapes, as a sharing writer makes, is refused.
    from fo4grasslod import pipeline

    pipeline._check_proxy_nif(data, len(proxy.shapes), 'cell')

    def without(kind):
        skip = next(i for i, typ, _o, _b in blocks if typ == kind)
        return lambda _data: (_h, [b for b in blocks if b[0] != skip], _end)

    for kind in ('BSLightingShaderProperty', 'BSShaderTextureSet'):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pipeline, 'split_blocks', without(kind))
            with pytest.raises(ValueError, match='shader properties and texture sets'):
                pipeline._check_proxy_nif(data, len(proxy.shapes), 'cell')


def test_a_part_decodes_as_that_part_of_the_whole(tmp_path):
    rgba = np.random.default_rng(5).integers(0, 256, (96, 128, 4), dtype=np.uint8)
    path = tmp_path / 't.dds'
    dds.write_dxt5_mipped(path, rgba, threshold=128)
    whole = dds.compressed_alpha(path)
    level = dds.CompressedLevel(path)
    assert level.blocks is not None
    for x, y, w, h in ((0, 0, 128, 96), (16, 8, 64, 40), (4, 92, 124, 4), (3, 5, 30, 17), (120, 0, 8, 96)):
        assert np.array_equal(level.alpha(x, y, w, h), whole[y : y + h, x : x + w]), (x, y, w, h)
