"""Split blades by arm and Normal map strength above 100%.

With Normal bake Off, every card arm used to carry all the grass model's blades, so the whole
arm changed from lit to backlit at once, at the arm's own angle: a step between the two arms.
Sorting draws each blade on the arm it most nearly faces; Normal map strength above 100% turns each
texel further from the card's face. Both are off by default (nothing in the output changes)."""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pytest

from fo4grasslod import normalmap, visual
from fo4grasslod.billboard import blades_for_view
from fo4grasslod.dds import decode_dds_level
from fo4grasslod.naming import runtime_texture_path
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.source_nif import SourceMesh
from fo4grasslod.visual import VisualSettings

from test_normal_map import _B, _N, _T, _random_card_normal, _Whole
from test_pipeline_bake import MATERIAL, MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)


def _plane(normal, width=80.0, height=60.0, centre=(0.0, 0.0)):
    """A vertical quad (or a flat one for an upward normal) facing ``normal``: 4 vertices, 2 triangles."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    if abs(n[2]) > 0.99:
        u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        base = np.array([*centre, 10.0])
    else:
        u = np.cross([0, 0, 1.0], n)
        u /= np.linalg.norm(u)
        v = np.array([0, 0, 1.0])
        base = np.array([*centre, 0.0]) - u * width / 2
    P = np.array([base, base + u * width, base + u * width + v * height, base + v * height])
    return P, np.array([[0, 1, 2], [2, 3, 0]])


def _mesh(planes):
    P, T = [], []
    for i, (p, t) in enumerate(planes):
        T.append(t + 4 * i)
        P.append(p)
    P, T = np.concatenate(P).astype(np.float32), np.concatenate(T).astype(np.uint32)
    uv = np.tile(np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32), (len(planes), 1))
    n = np.zeros_like(P)
    for i in range(len(planes)):
        a, b, c = P[4 * i : 4 * i + 3]
        f = np.cross(b - a, c - a)
        n[4 * i : 4 * i + 4] = f / np.linalg.norm(f)
    t = np.zeros_like(P)
    t[:, 0] = 1
    bt = np.zeros_like(P)
    bt[:, 2] = -1
    from fo4grasslod.geometry import CardSpec

    return SourceMesh(
        't', P, T, P.min(0), P.max(0), CardSpec(1, 1, 0), uv, MATERIAL, '', (0, 0), (1, 1), 0, None, n, t, bt
    )


def _planes_of(mesh, out):
    rows = {tuple(r) for r in np.asarray(out.triangles).tolist()}
    return sorted({i // 2 for i, r in enumerate(np.asarray(mesh.triangles).tolist()) if tuple(r) in rows})


def test_each_arm_gets_the_blades_that_face_its_way():
    s = np.sin(np.radians(20))
    mesh = _mesh(
        [
            _plane((0, 1, 0)),  # 0: faces Y
            _plane((1, 0, 0)),  # 1: faces X
            _plane((s, np.cos(np.radians(20)), 0)),  # 2: 20 deg from Y
            _plane((1, 1, 0)),  # 3: halfway: both arms
            _plane((0, 0, 1)),  # 4: lying flat: all arms
            _plane((-1, 0.3, 0)),  # 5: the back of an X-facing blade counts the same
        ]
    )
    y = blades_for_view(mesh, 'Y', ('Y', 'X'))
    x = blades_for_view(mesh, 'X', ('Y', 'X'))
    assert _planes_of(mesh, y) == [0, 2, 3, 4]
    assert _planes_of(mesh, x) == [1, 3, 4, 5]
    # Vertices stay, so the view's bounds (and the card) are where they were.
    assert y.vertices is mesh.vertices and np.array_equal(y.uvs, mesh.uvs)
    # Ultra: four arms 45 degrees apart; the halfway blade now has an arm of its own.
    views = ('Y', 'X', 'D1', 'D2')
    d = {v: _planes_of(mesh, blades_for_view(mesh, v, views)) for v in views}
    assert 3 in d['D1'] or 3 in d['D2']
    assert 3 not in d['Y'] and 3 not in d['X'] and 0 in d['Y'] and 1 in d['X']
    # One texture for both arms (Low, Medium): nothing to sort.
    assert blades_for_view(mesh, 'Y', ('Y',)) is mesh
    # An arm that would get nothing keeps the whole model.
    only_y = _mesh([_plane((0, 1, 0)), _plane((0.2, 1, 0))])
    assert blades_for_view(only_y, 'X', ('Y', 'X')) is only_y
    assert blades_for_view(only_y, 'Y', ('Y', 'X')) is only_y  # (keeps everything anyway)


def test_settings():
    v = VisualSettings()
    assert v.sort_blades is False and v.normal_map_strength == 100.0
    on = visual.from_mapping({'sort_blades': 'true', 'normal_map_strength': '400'}, strict=True)
    assert on.sort_blades is True and on.normal_map_strength == 400.0
    with pytest.raises(ValueError, match='Normal map strength'):
        visual.from_mapping({'normal_map_strength': '450'}, strict=True)
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    got = visual.from_args(ap.parse_args(['--sort-blades', '--normal-map-strength', '250']))
    assert got.sort_blades and got.normal_map_strength == 250.0
    assert visual.from_args(ap.parse_args([str(x) for x in visual.cli_arguments(got)])) == got


def test_map_strength_above_100_turns_further_from_the_face():
    d, card = _random_card_normal(seed=9, size=16)
    for mode in ('detail', 'both'):
        full = normalmap.relative_map(mode, card, _Whole(), 1.0, plain=True)

        def turn(rgb):
            return np.degrees(np.arccos(np.clip(normalmap.game_normal(rgb, _T, _B, _N, 1) @ _N, -1, 1)))

        four = normalmap.relative_map(mode, card, _Whole(), 4.0, plain=True)
        more = normalmap.relative_map(mode, card, _Whole(), 9.0, plain=True)
        assert (four == more).all()  # at most 4 times
        near = normalmap.relative_map(mode, card, _Whole(), 1.0001, plain=True)
        assert np.abs(near.astype(int) - full.astype(int)).max() <= 1
        for y, x in ((1, 2), (6, 9), (10, 4), (13, 13)):
            t1, t4 = turn(full[y, x]), turn(four[y, x])
            if 3 < t1 < 45:
                assert t4 > t1 and abs(np.tan(np.radians(t4)) / np.tan(np.radians(t1)) - 4) < 0.5, (t1, t4)
    # What it is: the sideways and up-the-card parts x k, then unit length.
    a, b = normalmap._plain('detail', card, _Whole())
    c = np.sqrt(np.maximum(1 - a * a - b * b, 0))
    L = np.sqrt(16 * a * a + 16 * b * b + c * c)
    want = normalmap.encode(*normalmap._limit(4 * a / L, 4 * b / L))
    assert (normalmap.relative_map('detail', card, _Whole(), 4.0, plain=True) == want).all()
    # A texel that faces straight out of the card stays so.
    flat = np.empty((4, 4, 3), np.uint8)
    flat[...] = (128, 128, 255)
    # (128 is 0.004 off centre in 8 bits; four times that is one step)
    assert (
        np.abs(normalmap.relative_map('detail', flat, _Whole(), 4.0, plain=True)[..., :2].astype(int) - 128).max() <= 1
    )
    # With a bake: the part that is not the bake's direction x k; the bake's direction stays.
    rel1 = normalmap.relative_map('detail', card, _Whole(), 1.0)
    rel4 = normalmap.relative_map('detail', card, _Whole(), 4.0)
    a1, b1 = normalmap.decode(rel1)
    a4, b4 = normalmap.decode(rel4)
    assert (b4 <= b1 + 0.01).all() and np.abs(a4).mean() > np.abs(a1).mean()


def _three_blades(root):
    """The test tuft's textures, with a model of three blades: facing Y, facing X, and 25 degrees off Y."""
    staged = _stage(root)
    s, c = np.sin(np.radians(25)), np.cos(np.radians(25))
    mesh = _mesh([_plane((0, 1, 0)), _plane((1, 0, 0), width=60), _plane((s, c, 0), width=50, centre=(5, 3))])
    old = staged.meshes[MODEL]
    mesh = replace(mesh, path=old.path, material_path=old.material_path)
    return replace(staged, meshes={MODEL: mesh})


def _coverage(root, view):
    p = root / runtime_texture_path(MODEL, view).replace('\\', '/')
    a = np.asarray(decode_dds_level(p.read_bytes(), 0).convert('RGBA'))[..., 3]
    return int((a >= 128).sum())


def test_a_build_with_sorted_blades(tmp_path, monkeypatch):
    import fo4grasslod.pipeline as pipeline

    staged = _three_blades(tmp_path / 'stage')
    drawn = []
    real = pipeline.rasterize_material_maps

    def spy(mesh, material, staging_root, size=512, view_axis=None, **k):
        drawn.append((view_axis, len(mesh.triangles)))
        return real(mesh, material, staging_root, size, view_axis=view_axis, **k)

    monkeypatch.setattr(pipeline, 'rasterize_material_maps', spy)
    events = {}
    for name, look in (
        ('off', VisualSettings(normal_bake='off', billboard_variants=1.0, card_trim='off')),
        ('on', VisualSettings(normal_bake='off', billboard_variants=1.0, card_trim='off', sort_blades=True)),
    ):
        ev = []
        drawn.clear()
        bake_runtime_textures(
            staged, tmp_path / 'stage', tmp_path / name, workers=1, quality='high', visual=look, events=ev.append
        )
        events[name] = next(e for e in ev if e['type'] == 'model')
        events[name]['drawn'] = sorted(set(drawn))
    assert events['on']['look']['sort_blades'] is True and events['off']['look']['sort_blades'] is False
    # Every arm used to draw all three blades (6 triangles); sorted, the Y arm draws the two
    # that face Y and the X arm the one that faces X.
    assert sorted(events['off']['drawn']) == [('X', 6), ('Y', 6)]
    assert sorted(events['on']['drawn']) == [('X', 2), ('Y', 4)]
    assert _coverage(tmp_path / 'on', 'x') > 0 and _coverage(tmp_path / 'on', 'y') > 0
    # Medium: one texture for both arms, so sorting changes nothing.
    files = {}
    for name, on in (('m_off', False), ('m_on', True)):
        look = VisualSettings(normal_bake='off', billboard_variants=1.0, sort_blades=on)
        bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / name, workers=1, quality='medium', visual=look)
        files[name] = {p.name: p.read_bytes() for p in (tmp_path / name).rglob('*.dds')}
    assert files['m_off'] == files['m_on'] and files['m_on']
