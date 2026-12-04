"""The ambient-occlusion depth renders in Rust (fo4gl_ao_depths), the twin of
ao._depth_loop, bit for bit."""

from __future__ import annotations

import numpy as np
import pytest

from fo4grasslod import ao, rust
from fo4grasslod.billboard import _cached_alpha_planes

from test_rust_render_work import need_library


@pytest.fixture()
def fresh_rust():
    rust.reset()
    rust.configure('check')
    yield rust
    rust.reset()
    rust.configure(rust.DEFAULT_MODE)


def _scene(rng, n_dir, n_vert, n_tri, size):
    sx = rng.uniform(-0.2 * size, 1.2 * size, (n_dir, n_vert))
    sy = rng.uniform(-0.2 * size, 1.2 * size, (n_dir, n_vert))
    dep = rng.normal(0.0, 3.0, (n_dir, n_vert))
    dep[:, : n_vert // 4] = 0.0  # zeros of both signs: the first equal fragment stays
    dep[:, n_vert // 8 : n_vert // 4] = -0.0
    tris = rng.integers(0, n_vert, (n_tri, 3))
    tris[: n_tri // 10, 2] = tris[: n_tri // 10, 1]  # some flat ones
    return sx, sy, dep, tris


def _planes(rng, tw, th, alpha_mul, threshold):
    a = (rng.random((th, tw)) < 0.5) * rng.integers(0, 256, (th, tw))
    a = a.astype(np.uint8)
    # the same planes billboard._cached_alpha_planes makes, from this alpha
    m = a.copy()
    m[:, :-1] = np.maximum(m[:, :-1], a[:, 1:])
    m2 = m.copy()
    m2[:-1] = np.maximum(m2[:-1], m[1:])
    could = (m2.astype(np.float64) * alpha_mul >= threshold).ravel()
    flat = np.ascontiguousarray(a, np.float32).ravel()
    packed = np.packbits(could, bitorder='little')
    words = np.zeros((len(packed) + 7) // 8 * 8, np.uint8)
    words[: len(packed)] = packed
    return (flat, could), (a.ravel(), words.view('<u8'))


def _bits(a):
    return np.asarray(a, np.float32).view(np.uint32)


def test_the_rust_depths_without_alpha_are_the_pythons(fresh_rust):
    need_library()
    rng = np.random.default_rng(55)
    for size in (1, 7, 32):
        sx, sy, dep, tris = _scene(rng, 5, 40, 60, size)
        want = ao._depth_loop(sx, sy, dep, tris, size, None)
        got = rust.ao_depths(sx, sy, dep, tris, size, None)
        assert np.array_equal(_bits(want), _bits(got)), size


@pytest.mark.parametrize('tile_u,tile_v', [(False, False), (True, False), (False, True), (True, True)])
def test_the_rust_depths_with_the_alpha_test_are_the_pythons(fresh_rust, tile_u, tile_v):
    need_library()
    rng = np.random.default_rng(550 + 2 * tile_u + tile_v)
    hit = []
    for tw, th, alpha_mul, threshold in ((37, 53, 1.0, 128), (64, 64, 0.5, 40), (1, 9, 0.8, 0), (130, 3, 1.0, 200)):
        sx, sy, dep, tris = _scene(rng, 4, 30, 50, 24)
        uv = rng.uniform(-2.5, 3.5, (30, 2))
        uv[:3] = [[0.0, 1.0], [-0.0, 1.0 - 1e-9], [-1e-9, 2.0]]  # edges, -0 and just below 0
        py, rs = _planes(rng, tw, th, alpha_mul, threshold)
        rest = (tw, th, uv, tile_u, tile_v, alpha_mul, threshold)
        want = ao._depth_loop(sx, sy, dep, tris, 24, (*py, *rest))
        got = rust.ao_depths(sx, sy, dep, tris, 24, (*rs, *rest))
        assert np.array_equal(_bits(want), _bits(got)), (tw, th)
        hit.append(np.isfinite(want).mean())
    assert 0 < max(hit) < 1, hit  # some texels hit, some not


def test_threads_change_nothing(fresh_rust):
    need_library()
    rng = np.random.default_rng(5)
    sx, sy, dep, tris = _scene(rng, 9, 30, 40, 20)
    one = rust.ao_depths(sx, sy, dep, tris, 20, None, threads=1)
    many = rust.ao_depths(sx, sy, dep, tris, 20, None, threads=4)
    assert np.array_equal(_bits(one), _bits(many))


def test_bad_arguments_are_unavailable_not_a_crash(fresh_rust):
    need_library()
    sx = np.zeros((2, 3))
    with pytest.raises(rust.Unavailable):
        rust.ao_depths(sx, sx, sx, [[0, 1, 5]], 8)  # a vertex that is not there
    with pytest.raises(rust.Unavailable):
        rust.ao_depths(sx, sx[:1], sx, [[0, 1, 2]], 8)


def test_the_occluder_runs_both_twins_in_check_mode(fresh_rust, tmp_path):
    need_library()
    from test_ambient_occlusion import _occluder

    ao._MEMORY.clear()
    _cached_alpha_planes.cache_clear()
    rust.take()
    _occluder(tmp_path)
    t = rust.take()['ao_depths']
    assert t['calls'] == 1 and t['same'] == 1, t


def test_the_occluder_uses_the_rust_depths_when_on(tmp_path):
    need_library()
    from test_ambient_occlusion import _occluder

    rust.reset()
    rust.configure('on')
    try:
        ao._MEMORY.clear()
        rust.take()
        _, _, occ = _occluder(tmp_path)
        assert rust.take()['ao_depths']['used'] == 1
        rust.configure('off')
        ao._MEMORY.clear()
        _, _, again = _occluder(tmp_path / 'b')
        assert np.array_equal(_bits(occ.depth), _bits(again.depth))
    finally:
        rust.reset()
        rust.configure(rust.DEFAULT_MODE)


# ------------------------------------------------------------------ the look
def test_the_byte_table_is_the_srgb_decode():
    from fo4grasslod import shading

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (301, 77, 3), dtype=np.uint8)
    want = shading._srgb_to_linear(img.astype(np.float32) / 255.0)
    assert np.array_equal(_bits(shading._byte_to_linear(img)), _bits(want))


def test_the_rust_brightness_rounds_are_the_pythons(fresh_rust):
    need_library()
    from fo4grasslod import shading

    rng = np.random.default_rng(2)
    for n, m in ((1, 0), (5, 3), (1000, 0), (70001, 20000)):
        shown = rng.random((n, 3), dtype=np.float32) * rng.random((n, 1), dtype=np.float32)
        shown[: n // 3, 1] = 0.0  # a channel that stays dark in places
        hidden = rng.random((m, 3), dtype=np.float32) * 2.0
        for target in ((0.2, 0.3, 0.1), (0.9, 1.0, 0.0), (1e-9, 0.5, 0.5)):
            t = np.asarray(target, np.float32)
            want = shading._a8_rounds(shown, hidden, t, 12)
            s, h = shown.copy(), hidden.copy()
            rust.a8_rounds(s, h, t, 12)
            assert np.array_equal(_bits(want[0]), _bits(s)) and np.array_equal(_bits(want[1]), _bits(h)), (n, m, target)


def test_the_look_is_the_same_with_the_rust_rounds(fresh_rust):
    need_library()
    from fo4grasslod import shading

    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, (90, 60, 4), dtype=np.uint8)
    rgba[..., 3] = (rng.random((90, 60)) < 0.4) * 255
    normal = rng.integers(0, 256, (90, 60, 3), dtype=np.uint8)
    occ = rng.random((90, 60)).astype(np.float32)
    rust.take()
    for mode in ('off', 'on', 'check'):
        rust.configure(mode)
        got = shading.apply_a8_diffuse(rgba, normal, detail_strength=1.0, brightness_percent=60, occlusion=occ)
        if mode == 'off':
            want = got
        assert np.array_equal(got, want), mode
    t = rust.take()['a8_rounds']
    assert t['used'] == 1 and t['same'] == 1, t
