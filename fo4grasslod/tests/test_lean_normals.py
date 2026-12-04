"""Seam-free lean normals (0.2.9.16 test switch): exact crossing under Fallout 4's G-buffer path."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fo4grasslod import geometry, grassgen, nif_proxy
from fo4grasslod.geometry import CardSpec, build_proxy
from fo4grasslod.gid import read_gid
from fo4grasslod.shading import MacroNormalField

MODEL = 'Landscape\\Grass\\TestGrass.nif'
QUAD_ASYM = ((0.05, 1.0), (0.92, 1.0), (0.85, 0.0), (0.12, 0.0))
TRAP = ((0.0, 1.0), (1.0, 1.0), (0.8, 0.0), (0.2, 0.0))
TRI = ((-0.15, 1.0), (1.15, 1.0), (0.5, -0.1))


def one_cell(folder, yaw_deg=30.0, n=1):
    rows = np.zeros((n, 16), np.float32)
    a = math.radians(yaw_deg)
    r = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    A, B, C = r[:, 0], r[:, 1], r[:, 2]
    rows[:, 0] = 2048 + 300 * np.arange(n)
    rows[:, 1] = 2048
    rows[:, 3] = 1.0
    rows[:, 4:13] = [A[0], B[0], C[0], B[2], A[1], B[1], C[1], C[2], A[2]]
    data = grassgen.encode_cell(1, 1, {0x800: (grassgen.Grass(0x800, MODEL), [rows.tolist(), [], [], []])}, {})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / grassgen.cell_file_name(1, 1)
    path.write_bytes(data)
    return read_gid(path)


def card(poly, aspect=0.7, second=None):
    f = MacroNormalField(aspect, (0.6, 1.0, 1.6))
    kw = dict(secondary_normal_field=f)
    if second is not None:
        kw = dict(
            secondary_position_uv=second,
            secondary_texture_uv=second,
            secondary_normal_field=MacroNormalField(1.3, (1.0,)),
        )
    return CardSpec(60, 80, 0, position_uv=poly, texture_uv=poly, normal_field=f, **kw)


def arms_of(shapes):
    """(shape, triangle list) per connected arm."""
    out = []
    for s in shapes:
        tris = np.asarray(s.triangles)
        parent = list(range(len(s.vertices)))

        def f(x, parent=parent):
            while parent[x] != x:
                x = parent[x]
            return x

        for a, b, c in tris:
            parent[f(b)] = f(a)
            parent[f(c)] = f(a)
        groups = {}
        for t in tris:
            groups.setdefault(f(t[0]), []).append(t)
        out += [(s, g) for g in groups.values()]
    return out


def gbuffer_normal(s, tri, w, view):
    """Fallout 4 G-buffer PS: per-vertex normalized frame, interpolated, each view row normalized."""

    def lerp(a):
        v = a[tri].astype(np.float64)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return w @ v

    T, B, N = lerp(s.tangents), lerp(s.bitangents), lerp(s.normals)
    rows = np.stack([view @ T, view @ B, view @ N], 1)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    n = -rows[:, 1]
    return n / np.linalg.norm(n)


def crossing_mismatch(shapes, views, samples=15):
    """Largest angle (degrees) between arms at shared points of the crossing line u = 0.5."""
    worst = 0.0
    for v in np.linspace(0.03, 0.97, samples):
        normals = []
        for s, tris in arms_of(shapes):
            for t in tris:
                a, b, c = s.uvs[t].astype(np.float64)
                m = np.array([b - a, c - a]).T
                if abs(np.linalg.det(m)) < 1e-12:
                    continue
                w12 = np.linalg.solve(m, np.array([0.5, v]) - a)
                w = np.array([1 - w12.sum(), *w12])
                if (w >= -1e-7).all():
                    normals.append((s, t, w))
                    break
        if len(normals) < 2:
            continue
        for view in views:
            ns = [gbuffer_normal(s, t, w, view) for s, t, w in normals]
            for k in range(1, len(ns)):
                worst = max(worst, math.degrees(math.acos(np.clip(ns[0] @ ns[k], -1, 1))))
    return worst


def random_views(n=24, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        out.append(q.T)
    return out


LEAN = math.degrees(math.atan(0.45))  # the edge lean these tests were tuned at


@pytest.fixture
def lean_on(monkeypatch):
    """Bake the Lean field (Normal bake = Lean) in the test's build_proxy calls."""
    import functools
    import sys

    monkeypatch.setattr(sys.modules[__name__], 'build_proxy', functools.partial(geometry.build_proxy, lean_deg=LEAN))


@pytest.mark.parametrize('poly', [QUAD_ASYM, TRAP, TRI], ids=['asymmetric quad', 'trapezoid', 'triangle'])
def test_crossing_is_exact_under_row_normalization(tmp_path, lean_on, poly):
    shapes = build_proxy(one_cell(tmp_path), {MODEL.lower(): card(poly)}).shapes
    assert crossing_mismatch(shapes, random_views()) < 0.05


def test_shipped_v_field_is_not_exact_on_quads(tmp_path):
    shapes = build_proxy(one_cell(tmp_path), {MODEL.lower(): card(QUAD_ASYM)}).shapes
    assert crossing_mismatch(shapes, random_views()) > 5.0


def test_lean_is_outward_constant_tangent_and_aspect_scaled(tmp_path, lean_on):
    for aspect in (0.5, 1.0, 2.0):
        shapes = build_proxy(one_cell(tmp_path / str(aspect)), {MODEL.lower(): card(TRAP, aspect)}).shapes
        for s, tris in arms_of(shapes):
            vid = np.unique(np.concatenate(tris))
            t = s.tangents[vid].astype(np.float64)
            assert np.abs(t - t[0]).max() < 1e-6  # constant tangent slot along the arm
            assert np.abs(np.einsum('ij,ij->i', s.normals[vid], -s.bitangents[vid])).max() < 1e-5  # in plane
            pos = s.vertices[vid].astype(np.float64)
            u = s.uvs[vid, 0]
            du = pos[np.argmax(u)] - pos[np.argmin(u)]
            du[2] = 0
            du /= np.linalg.norm(du)
            n = -s.bitangents[vid].astype(np.float64)
            lean = np.degrees(np.arcsin(np.clip(n @ du, -1, 1)))
            edge = math.degrees(math.atan(aspect * 0.45))
            s_pos = np.clip(2 * u - 1, -1, 1)
            # sin(lean) = sin(edge) * s, pointing outward (toward the arm's own edge)
            assert np.allclose(np.sin(np.radians(lean)), math.sin(math.radians(edge)) * s_pos, atol=2e-4)


def test_nif_round_trip_keeps_the_non_orthogonal_tangent(tmp_path, lean_on):
    proxy = build_proxy(one_cell(tmp_path, n=3), {MODEL.lower(): card(QUAD_ASYM, second=TRI)})
    data, _ = nif_proxy.build_proxy_nif(proxy)
    q = nif_proxy.parse_proxy_nif(data)
    for src, dst in zip(proxy.shapes, q.shapes):
        assert np.abs(dst.tangents - src.tangents).max() < 0.02
        assert np.abs(dst.bitangents - src.bitangents).max() < 0.02


def test_lean_changes_the_basis_only(tmp_path):
    c = one_cell(tmp_path)
    a = build_proxy(c, {MODEL.lower(): card(TRAP)}).shapes
    b = build_proxy(c, {MODEL.lower(): card(TRAP)}, lean_deg=LEAN).shapes
    d = build_proxy(c, {MODEL.lower(): card(TRAP)}, lean_deg=None).shapes
    for x, y, z in zip(a, b, d):
        assert np.array_equal(x.vertices, y.vertices) and np.array_equal(x.triangles, y.triangles)
        assert not np.allclose(x.bitangents, y.bitangents)
        assert np.array_equal(x.bitangents, z.bitangents) and np.array_equal(x.tangents, z.tangents)
