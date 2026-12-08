"""Normal map and Up blend (Advanced > Lighting response)."""

import argparse

import numpy as np
import pytest

from fo4grasslod import atlas, normalmap, packing, visual
from fo4grasslod.dds import decode_dds_level
from fo4grasslod.geometry import build_proxy
from fo4grasslod.gid import read_gid
from fo4grasslod.naming import ATLAS_TEXTURE, runtime_texture_path
from fo4grasslod.nif_proxy import build_proxy_nif, parse_proxy_nif
from fo4grasslod.pipeline import bake_runtime_textures

from test_atlas import _file, _two_models
from test_pipeline_bake import MODEL, _stage, _write_gid, small_view_raster  # noqa: F401  (autouse fixture)
import plain_look

SHARED_NORMAL_TEXTURE = ATLAS_TEXTURE[:-4] + '_n.dds'

LOOK = dict(billboard_variants=2.0)


def _proxy(tmp_path, cards, **kw):
    gid = tmp_path / 'Commonwealthx0001y0002.gid'
    _write_gid(gid, MODEL, 200, seed=3)
    return build_proxy(read_gid(gid), cards, **kw)


def game_normal(rgb, tangent, bitangent, normal, toward_viewer) -> np.ndarray:
    """The normal the game shades one texel with (before its camera clamp), for a vertex
    frame as the proxies store it. ``toward_viewer``: 1 on the face ``normal`` points out
    of, -1 on the other."""
    x, y = (float(np.asarray(rgb)[i]) / 127.5 - 1.0 for i in (0, 1))
    z = float(np.sqrt(max(1.0 - x * x - y * y, 0.0))) * (1.0 if toward_viewer >= 0 else -1.0)
    n = x * np.asarray(tangent, float) + y * np.asarray(bitangent, float) + z * np.asarray(normal, float)
    return n / max(float(np.linalg.norm(n)), 1e-12)


def _engine_normal(rgb, T, B, N, view, front):
    """The G-buffer shader's normal, independently of game_normal: the frame's
    view-space rows are normalised one by one, then multiplied with the map's vector."""
    x, y = rgb[0] / 127.5 - 1.0, rgb[1] / 127.5 - 1.0
    z = np.sqrt(max(1.0 - x * x - y * y, 0.0)) * (1.0 if front else -1.0)
    rows = np.stack([[T @ view[i], B @ view[i], N @ view[i]] for i in range(3)])
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    n = rows @ np.array([x, y, z])
    return view.T @ (n / np.linalg.norm(n))


# ---------------------------------------------------------------- the frame


@pytest.mark.parametrize('look', [dict(), dict(normal_bake='lean'), dict(up_blend=60.0)])
def test_a_map_turns_the_normal_away_from_the_bake_and_never_to_the_far_side(tmp_path, look):
    staged = _stage(tmp_path / 'stage')
    v = plain_look.plain(**LOOK, **look)
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high', visual=v)
    proxy = _proxy(tmp_path, cards, lean_deg=v.lean_deg, up_blend=v.up_fraction)
    rng = np.random.default_rng(1)
    view = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    for shape in proxy.shapes:
        for i in rng.integers(0, len(shape.vertices), 12):
            T, B, N = (np.asarray(x[i], float) for x in (shape.tangents, shape.bitangents, shape.normals))
            M = -B  # the direction the Normal bake chose
            for front in (True, False):
                side = N if front else -N  # the viewer's side of the card
                # The flat map is the bake's direction.
                flat = game_normal(normalmap.FLAT, T, B, N, 1 if front else -1)
                assert np.allclose(flat, M, atol=0.02)
                for _ in range(8):
                    d = rng.normal(size=3) * (0.45, 0.45, 0.2) + (0, 0, 1)
                    d /= np.linalg.norm(d)
                    rgb = normalmap.encode(np.array(d[0]), np.array(d[2]))
                    n = game_normal(rgb, T, B, N, 1 if front else -1)
                    # Sideways as the detail says, along the bake as much as the detail faced
                    # out of the card, and what is left toward the viewer.
                    want = d[0] * T + d[2] * M + abs(d[1]) * side
                    want /= np.linalg.norm(want)
                    assert n @ want > 0.995
                    assert n @ M > 0 and n @ side > -1e-9
                    if abs(T @ M) < 1e-3:  # Contour's frame is orthonormal: the two models agree
                        assert np.allclose(_engine_normal(rgb, T, B, N, view, front), n, atol=1e-6)


# ---------------------------------------------------------------- the maps


class _Whole:
    """Texture UV = view UV."""

    def to_view(self, uv):
        return np.asarray(uv, float)


def _card_normal(dx=0.0, dy=0.0, size=8):
    d = np.array([dx, dy, np.sqrt(1 - dx * dx - dy * dy)])
    out = np.empty((size, size, 3), np.uint8)
    out[...] = np.floor((d + 1) * 127.5 + 0.5)
    return out


def test_detail_map():
    assert (normalmap.relative_map('detail', _card_normal(), _Whole()) == normalmap.FLAT).all()
    right = normalmap.relative_map('detail', _card_normal(dx=0.4), _Whole())
    a, b = normalmap.decode(right)
    assert np.allclose(a, 0.4, atol=0.01) and np.allclose(b, np.sqrt(1 - 0.16), atol=0.01)
    # Facing down the card or up: the same map, the rest goes toward the viewer.
    down, up = (normalmap.relative_map('detail', _card_normal(dy=s * 0.5), _Whole()) for s in (1, -1))
    assert (down == up).all() and np.allclose(normalmap.decode(down)[1], np.sqrt(0.75), atol=0.01)
    with pytest.raises(ValueError):
        normalmap.relative_map('off', _card_normal(), _Whole())


def test_dome_map():
    a, b = normalmap.decode(normalmap.relative_map('dome', _card_normal(size=32), _Whole()))
    assert np.allclose(a, -a[:, ::-1], atol=0.01) and a[0, 0] < -0.5 < 0.5 < a[0, -1]  # left to right
    assert (np.diff(a, axis=1) > 0).all()
    assert b[-1].max() < 0.05 and (np.diff(b[:, 16]) < 0).all()  # ground to top
    assert abs(b[0, 16] - normalmap.DOME_REACH) < 0.04
    assert (a * a + b * b <= 1.02).all() and a[0, 0] ** 2 + b[0, 0] ** 2 > 0.97  # the corners are pulled in
    # The foot of the tuft faces the viewer, its top the bake's direction.
    T, B, N = np.eye(3)[0], -np.eye(3)[2], np.eye(3)[1]
    dome = normalmap.relative_map('dome', _card_normal(size=32), _Whole())
    assert game_normal(dome[-1, 16], T, B, N, 1) @ N > 0.99
    assert game_normal(dome[0, 16], T, B, N, 1) @ -B > 0.85


def test_both_is_the_dome_bent_by_the_detail():
    dome = normalmap.relative_map('dome', _card_normal(size=16), _Whole())
    assert np.abs(normalmap.relative_map('both', _card_normal(size=16), _Whole()).astype(int) - dome).max() <= 1
    bent = normalmap.relative_map('both', _card_normal(dx=0.4, size=16), _Whole())
    more = normalmap.decode(bent)[0] - normalmap.decode(dome)[0]
    assert (more > 0.03).all() and more.mean() > 0.15  # further right everywhere


def test_mip_levels_keep_the_length():
    flat = np.empty((8, 16, 3), np.uint8)
    flat[...] = normalmap.FLAT
    chain = normalmap.mip_chain(flat)
    assert [x.shape[:2] for x in chain] == [(8, 16), (4, 8), (2, 4), (1, 2), (1, 1)]
    assert all((x == normalmap.FLAT).all() for x in chain)
    # Blades leaning left and right in turn: the plain average would be shorter, and what
    # is missing would turn the normal toward the viewer.
    a = np.where(np.arange(16) % 2 == 0, 0.6, -0.6) * np.ones((8, 1))
    chain = normalmap.mip_chain(normalmap.encode(a, np.full_like(a, 0.8)))
    for level in chain[1:]:
        la, lb = normalmap.decode(level)
        assert np.allclose(la, 0, atol=0.01) and np.allclose(lb, 1.0, atol=0.01)
    # A smooth map is reduced as usual.
    ramp = np.linspace(-0.5, 0.5, 16) * np.ones((8, 1))
    half = normalmap.decode(normalmap.mip_chain(normalmap.encode(ramp, np.full_like(ramp, 0.5)))[1])[0]
    assert np.allclose(half[0], (ramp[0, ::2] + ramp[0, 1::2]) / 2, atol=0.02)


def test_map_strength_and_the_floor_of_the_combined_map():
    full = normalmap.relative_map('dome', _card_normal(size=16), _Whole())
    assert (normalmap.relative_map('dome', _card_normal(size=16), _Whole(), 1.0) == full).all()
    assert (normalmap.relative_map('dome', _card_normal(size=16), _Whole(), 0.0) == normalmap.FLAT).all()
    T, B, N = np.eye(3)[0], -np.eye(3)[2], np.eye(3)[1]

    def turn(rgb):
        return np.degrees(np.arccos(np.clip(game_normal(rgb, T, B, N, 1) @ -B, -1, 1)))

    half = normalmap.relative_map('dome', _card_normal(size=16), _Whole(), 0.5)
    for y, x in ((15, 8), (8, 2), (4, 13)):
        assert 0.4 * turn(full[y, x]) < turn(half[y, x]) < 0.6 * turn(full[y, x])
    # Detail on the dome's foot would point below the bake's direction: it stops at level.
    both = normalmap.relative_map('both', _card_normal(dx=0.3, dy=0.6, size=16), _Whole())
    assert (normalmap.decode(both)[1] >= -0.005).all()


# ---------------------------------------------------------------- in a build


def _names(root):
    return sorted(p.name for p in root.rglob('*.dds'))


def test_bake_with_each_normal_map(tmp_path):
    staged = _stage(tmp_path / 'stage')
    out = {}
    for mode in normalmap.MODES:
        root = tmp_path / mode
        cards, bakes = bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            root,
            workers=1,
            quality='high',
            visual=plain_look.plain(**LOOK, normal_map=mode),
        )
        out[mode] = (cards, bakes, {p.name: p.read_bytes() for p in root.rglob('*.dds')})
    off = out['off']
    assert not [n for n in off[2] if n.endswith('_n.dds') and n != 'Commonwealth.Grass_n.dds']
    for mode in ('detail', 'dome', 'both'):
        cards, bakes, files = out[mode]
        # The map is one more file per texture; everything else is what Off writes.
        assert cards == off[0] and bakes == off[1]
        assert {n: b for n, b in files.items() if not n.endswith('_n.dds') or n == 'Commonwealth.Grass_n.dds'} == off[2]
        for view in bakes[MODEL].views:
            d = _file(tmp_path / mode, view.texture)
            n = d.with_name(d.stem + '_n.dds')
            image = np.asarray(decode_dds_level(n.read_bytes(), 0))
            assert image.shape[:2] == (view.canvas_height, view.canvas_width)
            assert len({tuple(x) for x in image[..., :2].reshape(-1, 2)}) > 8  # not a flat map
        # The proxies name each texture's own map.
        proxy = _proxy(tmp_path, cards)
        parsed = parse_proxy_nif(build_proxy_nif(proxy, normal_maps=True)[0])
        assert {t[1] for t in parsed.textures.values()} == {t[0][:-4] + '_n.dds' for t in parsed.textures.values()}
    assert (
        len({out[m][2][next(n for n in out[m][2] if n.endswith('_y_n.dds'))] for m in ('detail', 'dome', 'both')}) == 3
    )
    # Normal map strength changes the map and nothing else.
    weak = plain_look.plain(**LOOK, normal_map='dome', normal_map_strength=50.0)
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'weak', workers=1, quality='high', visual=weak)
    weak_files = {p.name: p.read_bytes() for p in (tmp_path / 'weak').rglob('*.dds')}
    assert {n for n in weak_files if weak_files[n] != out['dome'][2][n]} == {
        n for n in weak_files if n.endswith('_n.dds') and n != 'Commonwealth.Grass_n.dds'
    }
    plain = parse_proxy_nif(build_proxy_nif(_proxy(tmp_path, off[0]))[0])
    assert {t[1] for t in plain.textures.values()} == {SHARED_NORMAL_TEXTURE}


def test_normal_map_in_the_atlas(tmp_path):
    assert atlas.companion(ATLAS_TEXTURE, '_n') == SHARED_NORMAL_TEXTURE  # the atlas map takes its place
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    info = {}
    look = plain_look.plain(build_atlas=True, normal_map='both', **LOOK)
    cards, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=look, preview_root=pv, atlas_info=info
    )
    assert info['built'] and _names(rt) == [
        'Commonwealth.Grass.dds',
        'Commonwealth.Grass_n.dds',
        'Commonwealth.Grass_s.dds',
    ]
    n = np.asarray(decode_dds_level(_file(rt, SHARED_NORMAL_TEXTURE).read_bytes(), 0))
    d = np.asarray(decode_dds_level(_file(rt, ATLAS_TEXTURE).read_bytes(), 0))
    assert n.shape[:2] == d.shape[:2] == (info['height'], info['width'])
    assert np.abs(n[0, 0, :2].astype(int) - normalmap.FLAT[:2]).max() <= 2  # flat between the textures
    assert (np.abs(n[..., :2].astype(int) - normalmap.FLAT[:2]).max(axis=2) > 20).mean() > 0.05
    # The proxies point at it either way: it has the shared map's name (the game finds files without case).
    proxy = _proxy(tmp_path, cards)
    for flag in (True, False):
        parsed = parse_proxy_nif(build_proxy_nif(proxy, normal_maps=flag)[0])
        assert {(t[0], t[1].lower()) for t in parsed.textures.values()} == {
            (ATLAS_TEXTURE.lower(), SHARED_NORMAL_TEXTURE.lower())
        }
    # Off again: the one flat block is back.
    bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=plain_look.plain(build_atlas=True, **LOOK)
    )
    assert _file(rt, SHARED_NORMAL_TEXTURE).stat().st_size < 400


def test_separate_textures_have_their_maps_only_with_a_normal_map(tmp_path, monkeypatch):
    staged = _two_models(tmp_path / 'stage')
    on = plain_look.plain(normal_map='detail', **LOOK)
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'on', workers=1, quality='medium', visual=on)
    assert len(_names(tmp_path / 'on')) == 2 * 3 + 1
    off = plain_look.plain(**LOOK)
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'off', workers=1, quality='medium', visual=off)
    assert len(_names(tmp_path / 'off')) == 2 * 2 + 1
    # An atlas that cannot be built leaves the models' textures, with their maps.
    monkeypatch.setattr(atlas.plan_atlas, '__kwdefaults__', {**atlas.plan_atlas.__kwdefaults__, 'max_side': 16})
    monkeypatch.setattr(packing.smallest, '__defaults__', (16,))
    info = {}
    rt = tmp_path / 'Runtime'
    look = plain_look.plain(build_atlas=True, normal_map='detail', **LOOK)
    cards, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=look, atlas_info=info
    )
    assert not info['built'] and len(_names(rt)) == 2 * 3 + 1
    for model in cards:
        assert _file(rt, runtime_texture_path(model)[:-4] + '_n.dds').stat().st_size > 400


# ---------------------------------------------------------------- Up blend


@pytest.mark.parametrize('bake', ['contour', 'lean'])
def test_up_blend(tmp_path, bake):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high', visual=plain_look.plain(**LOOK)
    )
    lean = 24.0 if bake == 'lean' else None
    plain = _proxy(tmp_path, cards, lean_deg=lean)
    zero = _proxy(tmp_path, cards, lean_deg=lean, up_blend=0.0)
    half = _proxy(tmp_path, cards, lean_deg=lean, up_blend=0.5)
    full = _proxy(tmp_path, cards, lean_deg=lean, up_blend=1.0)
    up = np.array([0.0, 0.0, 1.0])
    for a, z, h, f in zip(plain.shapes, zero.shapes, half.shapes, full.shapes):
        for name in ('vertices', 'uvs', 'normals', 'triangles'):
            assert getattr(a, name).tobytes() == getattr(h, name).tobytes() == getattr(f, name).tobytes()
        assert a.bitangents.tobytes() == z.bitangents.tobytes() and a.tangents.tobytes() == z.tangents.tobytes()
        # 100%: straight up (these cards stand upright). 50%: in between.
        assert np.allclose(-f.bitangents, up, atol=2e-3)
        tilt = [np.degrees(np.arccos(np.clip(-x.bitangents @ up, -1, 1))) for x in (a, h, f)]
        assert tilt[0].max() > 10 and tilt[2].max() < 0.2
        leaning = tilt[0] > 1
        assert (tilt[1][leaning] < tilt[0][leaning]).all() and tilt[1].max() > 3
        if bake == 'contour':  # its frame stays orthonormal
            for s in (h, f):
                assert np.abs(np.einsum('ij,ij->i', s.tangents, s.bitangents)).max() < 2e-3
                assert np.abs(np.einsum('ij,ij->i', s.normals, s.bitangents)).max() < 2e-3


# ---------------------------------------------------------------- settings


def test_settings_and_the_names_of_the_normal_bakes():
    v = plain_look.plain()
    assert (v.normal_bake, v.up_blend, v.normal_map, v.lean_deg, v.normal_maps) == ('contour', 0.0, 'off', None, False)
    assert v.normal_map_strength == 100.0
    assert visual.from_mapping({'normal_map_strength': '35'}, strict=True).normal_map_strength == 35.0
    assert visual.from_mapping({'normal_bake': 'Contour'}, strict=True).normal_bake == 'contour'
    got = visual.from_mapping({'up_blend': '40', 'normal_map': 'DOME', 'normal_bake': 'contour'}, strict=True)
    assert got.up_fraction == 0.4
    assert visual.from_mapping({'normal_map': 'bumpy', 'up_blend': 140}, strict=False) == visual.VisualSettings()
    for bad in ({'normal_map': 'bumpy'}, {'up_blend': 140}, {'normal_bake': 'sphere'}):
        with pytest.raises(ValueError):
            visual.from_mapping(bad, strict=True)
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    assert visual.from_args(ap.parse_args(['--normal-bake', 'Contour'])).normal_bake == 'contour'
    # not a name of a bake
    with pytest.raises(SystemExit):
        ap.parse_args(['--normal-bake', 'v'])
    assert visual.from_mapping({'normal_bake': 'v'}, strict=False).normal_bake == visual.VisualSettings().normal_bake
    with pytest.raises(ValueError):
        visual.from_mapping({'normal_bake': 'v'}, strict=True)
    got = visual.from_args(ap.parse_args(['--normal-bake', 'lean', '--up-blend', '25', '--normal-map', 'both']))
    assert (got.normal_bake, got.up_blend, got.normal_map) == ('lean', 25.0, 'both')
    assert visual.from_args(ap.parse_args([str(x) for x in visual.cli_arguments(got)])) == got


def test_a_full_build_points_its_proxies_at_the_maps(tmp_path, monkeypatch):
    import json

    from fo4grasslod.ba2 import extract_ba2_entry, scan_ba2
    from test_live_panels import _full_build

    look = plain_look.plain(normal_map='dome', up_blend=20.0, billboard_variants=2.0)
    summary, _ = _full_build(tmp_path, monkeypatch, quality='high', visual=look)
    out = tmp_path / 'out'
    assert (summary.visual['normal_map'], summary.visual['up_blend'], summary.visual['normal_bake']) == (
        'dome',
        20.0,
        'contour',
    )
    assert json.loads((out / 'build_summary.json').read_text())['visual']['normal_map'] == 'dome'
    ba2 = next(out.rglob('FO4GrassLOD_Build.ba2'))
    entry = scan_ba2(ba2)[0]
    parsed = parse_proxy_nif(extract_ba2_entry(ba2, entry))
    names = {t[1] for t in parsed.textures.values()}
    assert names and all(n.endswith(('_y_n.dds', '_x_n.dds')) for n in names)
    written = {p.name for p in (out / 'Runtime').rglob('*_n.dds')}
    assert {n.rsplit('\\', 1)[-1] for n in names} <= written


# ---------------------------------------------------------------- Normal bake off

_T, _B, _N = np.eye(3)[0], -np.eye(3)[2], np.eye(3)[1]  # a card's own frame: sideways, down, face


def _random_card_normal(seed=4, size=12):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(size, size, 3)) * (0.5, 0.5, 0.3) + (0, 0, 1)
    d[..., 2] = np.abs(d[..., 2])
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    return d, np.clip(np.floor((d + 1) * 127.5 + 0.5), 0, 255).astype(np.uint8)


def test_bake_off_keeps_each_cards_own_frame(tmp_path):
    staged = _stage(tmp_path / 'stage')
    v = plain_look.plain(**LOOK, normal_bake='off', up_blend=60.0, lean_angle=40.0)
    assert (v.bake_normals, v.lean_deg, v.up_fraction) == (False, None, 0.0)  # nothing for those two to act on
    assert plain_look.plain().bake_normals and plain_look.plain(normal_bake='lean').bake_normals
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high', visual=v)
    off = _proxy(tmp_path, cards, lean_deg=v.lean_deg, up_blend=v.up_fraction, bake=v.bake_normals)
    baked = _proxy(tmp_path, cards)
    assert len(off.shapes) == len(baked.shapes) > 0
    for a, b in zip(off.shapes, baked.shapes):
        # The cards are the same; only the frame the light reads differs.
        for name in ('vertices', 'uvs', 'normals', 'triangles'):
            assert getattr(a, name).tobytes() == getattr(b, name).tobytes()
        assert a.bitangents.tobytes() != b.bitangents.tobytes()
        T, B, N = (np.asarray(x, float) for x in (a.tangents, a.bitangents, a.normals))
        assert np.allclose(B, (0, 0, -1), atol=1e-6)  # down the card (these stand upright)
        assert np.allclose(T[:, 2], 0, atol=1e-6) and np.allclose(np.linalg.norm(T, axis=1), 1, atol=1e-5)
        assert np.allclose(np.cross(T, B), N, atol=1e-5)
        # Up blend and Lean angle do nothing without a bake.
        again = _proxy(tmp_path, cards, lean_deg=30.0, up_blend=0.8, bake=False)
        assert again.shapes[0].bitangents.tobytes() == off.shapes[0].bitangents.tobytes()
        for i in (0, len(T) // 2, len(T) - 1):
            for side in (1, -1):
                # The flat map is the card's face, on the viewer's side.
                flat = game_normal(normalmap.FLAT_PLAIN, T[i], B[i], N[i], side)
                assert np.allclose(flat, side * N[i], atol=0.01)
    assert normalmap.flat(True) == normalmap.FLAT_PLAIN and normalmap.flat() == normalmap.FLAT


def test_maps_for_bake_off_are_ordinary_normal_maps_of_the_card():
    d, card = _random_card_normal()
    detail = normalmap.relative_map('detail', card, _Whole(), plain=True)
    # Source detail is the card's own normal map ...
    assert np.abs(detail[..., :2].astype(int) - card[..., :2]).max() <= 1
    # ... so the game lights every texel from where the grass faced when it was rendered.
    for y, x in ((0, 0), (3, 7), (11, 5), (6, 6)):
        n = game_normal(detail[y, x], _T, _B, _N, 1)
        assert n @ (d[y, x, 0] * _T + d[y, x, 1] * _B + d[y, x, 2] * _N) > 0.999
    assert (normalmap.relative_map('detail', _card_normal(), _Whole(), plain=True) == normalmap.FLAT_PLAIN).all()
    # (with a bake the same texels are turned onto the bake's direction instead)
    assert (normalmap.relative_map('detail', _card_normal(), _Whole()) == normalmap.FLAT).all()
    # The dome is the same ball either way: its texels do not depend on the bake.
    flat16 = _card_normal(size=16)
    dome = normalmap.relative_map('dome', flat16, _Whole(), plain=True)
    assert (dome == normalmap.relative_map('dome', flat16, _Whole())).all()
    assert game_normal(dome[-1, 8], _T, _B, _N, 1) @ _N > 0.99  # the foot faces the viewer
    assert game_normal(dome[0, 8], _T, _B, _N, 1) @ -_B > 0.85  # the top faces up
    # Both: the dome, bent by what the detail adds to a flat texel.
    assert np.abs(normalmap.relative_map('both', flat16, _Whole(), plain=True).astype(int) - dome).max() <= 1
    right = normalmap.relative_map('both', _card_normal(dx=0.4, size=16), _Whole(), plain=True)
    assert (normalmap.decode(right)[0] - normalmap.decode(dome)[0] > 0.03).all()
    down = normalmap.relative_map('both', _card_normal(dy=0.4, size=16), _Whole(), plain=True)
    assert (normalmap.decode(down)[1] < normalmap.decode(dome)[1] - 0.03).all()
    with pytest.raises(ValueError):
        normalmap.relative_map('off', flat16, _Whole(), plain=True)


def test_map_strength_with_bake_off_turns_toward_the_face():
    _d, card = _random_card_normal(seed=6)
    for mode in ('detail', 'dome', 'both'):
        full = normalmap.relative_map(mode, card, _Whole(), 1.0, plain=True)
        assert (normalmap.relative_map(mode, card, _Whole(), 0.0, plain=True) == normalmap.FLAT_PLAIN).all()
        half = normalmap.relative_map(mode, card, _Whole(), 0.5, plain=True)

        def turn(rgb):
            return np.degrees(np.arccos(np.clip(game_normal(rgb, _T, _B, _N, 1) @ _N, -1, 1)))

        for y, x in ((1, 2), (6, 9), (10, 4)):
            if turn(full[y, x]) > 8:
                assert 0.35 * turn(full[y, x]) < turn(half[y, x]) < 0.65 * turn(full[y, x])
    # Mip levels: a flat map stays flat.
    flat = np.empty((8, 8, 3), np.uint8)
    flat[...] = normalmap.FLAT_PLAIN
    assert all((lv == normalmap.FLAT_PLAIN).all() for lv in normalmap.mip_chain(flat))


def test_a_build_with_bake_off(tmp_path):
    staged = _stage(tmp_path / 'stage')
    files = {}
    for name, look in (
        ('contour', dict()),
        ('off', dict(normal_bake='off')),
        ('off_detail', dict(normal_bake='off', normal_map='detail')),
        ('contour_detail', dict(normal_map='detail')),
    ):
        root = tmp_path / name
        cards, bakes = bake_runtime_textures(
            staged, tmp_path / 'stage', root, workers=1, quality='high', visual=plain_look.plain(**LOOK, **look)
        )
        files[name] = (cards, bakes, {p.name: p.read_bytes() for p in root.rglob('*.dds')})
    shared = SHARED_NORMAL_TEXTURE.split('\\')[-1]
    # The bake is not in the textures: with the bake off only the shared flat map differs ...
    assert files['off'][0] == files['contour'][0] and files['off'][1] == files['contour'][1]
    assert {n for n in files['off'][2] if files['off'][2][n] != files['contour'][2][n]} == {shared}
    for name, want in (('contour', normalmap.FLAT), ('off', normalmap.FLAT_PLAIN)):
        block = np.asarray(decode_dds_level(_file(tmp_path / name, SHARED_NORMAL_TEXTURE).read_bytes(), 0))
        assert np.abs(block[..., :2].astype(int) - want[:2]).max() <= 1
    # ... and with a map, the maps: an ordinary one of the card instead of one about the bake.
    a, b = files['off_detail'][2], files['contour_detail'][2]
    maps = {n for n in a if n.endswith('_n.dds') and n != shared}
    assert len(maps) == 2 and {n for n in a if a[n] != b[n]} == maps | {shared}
    for view in files['off_detail'][1][MODEL].views:
        d = _file(tmp_path / 'off_detail', view.texture)
        image = np.asarray(decode_dds_level(d.with_name(d.stem + '_n.dds').read_bytes(), 0))[..., :2].astype(int)
        # The test grass is upright planes with a flat normal map, so its normals are level:
        # nothing up or down the card, and sideways only where a plane is seen at an angle
        # (the turned variation). The same build with a bake holds the bake's direction there.
        assert np.abs(image[..., 1] - 128).max() <= 2
        assert (image[..., 0] == 128).any() and (np.abs(image[..., 0] - 128) > 10).any()
        other = _file(tmp_path / 'contour_detail', view.texture)
        baked = np.asarray(decode_dds_level(other.with_name(other.stem + '_n.dds').read_bytes(), 0))[..., 1]
        assert baked.max() < 40


def test_bake_off_in_the_atlas_and_in_the_settings(tmp_path):
    staged = _two_models(tmp_path / 'stage')
    rt, pv = tmp_path / 'Runtime', tmp_path / 'Preview'
    info = {}
    look = plain_look.plain(build_atlas=True, normal_bake='off', normal_map='dome', **LOOK)
    bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='medium', visual=look, preview_root=pv, atlas_info=info
    )
    assert info['built']
    n = np.asarray(decode_dds_level(_file(rt, SHARED_NORMAL_TEXTURE).read_bytes(), 0))
    assert np.abs(n[0, 0, :2].astype(int) - normalmap.FLAT_PLAIN[:2]).max() <= 2  # the face between the textures
    assert (np.abs(n[..., :2].astype(int) - normalmap.FLAT_PLAIN[:2]).max(axis=2) > 20).mean() > 0.05

    assert visual.from_mapping({'normal_bake': 'OFF'}, strict=True).normal_bake == 'off'
    with pytest.raises(ValueError, match='Contour, Lean or Off'):
        visual.from_mapping({'normal_bake': 'none'}, strict=True)
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    got = visual.from_args(ap.parse_args(['--normal-bake', 'off', '--normal-map', 'detail', '--up-blend', '30']))
    assert (got.normal_bake, got.normal_map, got.up_blend, got.up_fraction) == ('off', 'detail', 30.0, 0.0)
    assert visual.from_args(ap.parse_args([str(x) for x in visual.cli_arguments(got)])) == got
    assert 'off' in ap.format_help()
