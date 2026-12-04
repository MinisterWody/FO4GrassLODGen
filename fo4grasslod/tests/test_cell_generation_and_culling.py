"""The grass cache is generated a cell at a time instead of a blade at a time, culling
casts each cell's grass in one go and starts each cell as soon as its collision meshes are
copied. The generated and the culled caches are the same as before, byte for byte."""

from __future__ import annotations

import dataclasses
import math
import threading
import time

import numpy as np
import pytest

from fo4grasslod import grassgen as G
from fo4grasslod import grasscull as gc
from fo4grasslod import staging

import test_grasscull as TC
from test_fast_grass_generation import _ref_generate_cell
from test_grassgen import generate_cell


def _grass(fid, rng, **k):
    g = G.Grass(
        fid,
        f'Landscape\\Grass\\Test{fid:X}.nif',
        density=int(rng.integers(5, 100)),
        min_slope=int(rng.integers(0, 20)),
        max_slope=int(rng.integers(30, 91)),
        units_from_water=int(rng.integers(0, 300)),
        water_type=int(rng.integers(0, 7)),
        position_range=float(rng.choice([8.0, 12.5, 16.0, 20.0, 32.0, 64.0, 0.0])),
        height_range=float(rng.uniform(0, 0.6)),
        color_range=float(rng.uniform(0, 1)),
        wave_period=1.0,
        fit_to_slope=bool(rng.integers(0, 2)),
    )
    return dataclasses.replace(g, **k)


def _world(seed):
    """A random cell: land with heights, normals, colours and alpha layers; several grass types
    on several land textures."""
    rng = np.random.default_rng(seed)
    rough = (5, 40, 300)[seed % 3]
    heights = np.cumsum(np.cumsum(rng.normal(0, rough, (33, 33)), 0), 1).astype(np.float32) / 8
    heights = (np.round(heights / 8) * 8).astype(np.float32)
    normals = rng.integers(-90, 91, (33, 33, 3)).astype(np.int8)
    normals[..., 2] = rng.integers(20, 128, (33, 33))
    if seed % 5 == 0:
        normals[3:9, 3:9] = 0  # (no length: the triangle's own normal)
    colors = rng.integers(0, 256, (33, 33, 3)).astype(np.uint8)
    textures = [0x100 + t for t in range(4)]
    grass = {0x900 + i: _grass(0x900 + i, rng) for i in range(6)}
    if seed % 4 == 1:
        for fid in list(grass)[:3]:
            grass[fid] = dataclasses.replace(grass[fid], fit_to_slope=True, min_slope=0, max_slope=90)
    ltex = {t: list(rng.choice(list(grass), int(rng.integers(1, 4)), replace=False)) for t in textures}
    ltex[textures[0]] = ltex[textures[0]] + [0xDEAD]  # a grass type the load order does not have
    base = [textures[int(rng.integers(0, 4))] if rng.random() < 0.85 else None for _ in range(4)]
    layers = []
    for _q in range(4):
        found = []
        for t in rng.choice(textures, int(rng.integers(0, 4)), replace=False):
            a = rng.integers(0, 256, (17, 17)).astype(np.uint8)
            a[rng.random((17, 17)) < 0.4] = 0
            found.append((int(t), a))
        layers.append(found)
    land = G.Land(
        heights,
        None if seed % 7 == 3 else normals,
        None if seed % 7 == 4 else colors,
        base,
        layers,
    )
    cx, cy = [(3, 5), (-7, 2), (0, -1), (-12, -13), (11, 0), (24, -24), (-1, -1)][seed % 7]
    water = float(rng.choice([-1e30, -2000.0, float(heights.mean()), 400.0]))
    st = G.GrassSettings(
        min_grass_size=int(rng.choice([10, 20, 40])) if seed % 9 else 0,
        max_types_per_texture=int(rng.integers(0, 4)),
        texture_pct_threshold=float(rng.choice([0.0, 0.005, 0.05])) if seed % 11 != 10 else 1.5,
    )
    return cx, cy, land, ltex, grass, water, st


def _same(a, b):
    assert list(a) == list(b)
    for fid in a:
        assert a[fid][0] is b[fid][0] or a[fid][0] == b[fid][0]
        assert a[fid][1] == b[fid][1]


@pytest.mark.parametrize('seed', range(20))
def test_a_cell_at_a_time_gives_the_blades_one_at_a_time_gives(seed):
    cx, cy, land, ltex, grass, water, st = _world(seed)
    want = G.generate_cell_scalar(cx, cy, land, ltex, grass, water, st)
    got = generate_cell(cx, cy, land, ltex, grass, water, st)
    _same(want, got)
    assert G.encode_cell(cx, cy, want, {}) == G.encode_cell(cx, cy, got, {})
    arrays = G.generate_cell_arrays(cx, cy, land, ltex, grass, water, st)
    assert all(q.shape[1:] == (16,) and q.dtype == np.float64 for _g, quads in arrays.values() for q in quads)
    assert G.encode_cell(cx, cy, arrays, {7: 1}) == G.encode_cell(cx, cy, want, {7: 1})
    if seed in (1, 2, 6, 8):
        # and the 0.2.9.35 generator
        _same(_ref_generate_cell(cx, cy, land, ltex, grass, water, st), got)


def test_the_worlds_place_plenty_of_blades():
    placed = rejected = 0
    for seed in range(20):
        cx, cy, land, ltex, grass, water, st = _world(seed)
        cells = generate_cell(cx, cy, land, ltex, grass, water, st)
        placed += sum(len(q) for _g, quads in cells.values() for q in quads)
    assert placed > 100_000
    # slopes and water reject some blades in some cells, so the passes have work to do
    cx, cy, land, ltex, grass, water, st = _world(2)
    every = {f: dataclasses.replace(g, min_slope=0, max_slope=90, water_type=6) for f, g in grass.items()}
    rejected = sum(len(q) for _g, qs in generate_cell(cx, cy, land, ltex, every, water, st).values() for q in qs)
    kept = sum(len(q) for _g, qs in generate_cell(cx, cy, land, ltex, grass, water, st).values() for q in qs)
    assert rejected > kept > 0


def test_land_samples_at_once_are_the_land_samples():
    rng = np.random.default_rng(3)
    for seed in (0, 1, 3, 4):
        cx, cy, land, *_ = _world(seed)
        x0, y0 = cx * G.CELL, cy * G.CELL
        xs = np.concatenate(
            [
                x0 + rng.uniform(-50, 4146, 3000),
                x0 + np.arange(0, 4097, 128.0),  # on vertices and quadrant edges
                x0 + np.array([0.0, 4096.0, 2048.0, 2047.5, 0.25, 4095.75]),
            ]
        )
        ys = np.concatenate(
            [
                y0 + rng.uniform(-50, 4146, 3000),
                y0 + rng.choice(np.arange(0, 4097, 128.0), 33),
                y0 + np.array([4096.0, 0.0, 2048.0, 128.0, 4095.75, 0.25]),
            ]
        )
        xs = xs.astype(np.float16).astype(np.float64) if seed == 0 else xs
        inside, z, n, col = G.sample_land_v(land, cx, cy, xs, ys)
        for k in range(len(xs)):
            one = G.sample_land(land, cx, cy, float(xs[k]), float(ys[k]))
            assert (one is not None) == bool(inside[k])
            if one is None:
                continue
            assert one[0] == z[k] and np.array_equal(one[1], n[k]) and one[1].dtype == n.dtype
            assert one[2] == tuple(col[k].tolist())


def test_rotations_at_once_are_the_rotations():
    rng = np.random.default_rng(4)
    m = 4000
    n = rng.normal(0, 1, (m, 3))
    n[: m // 8] = np.round(n[: m // 8])  # equal sizes: the first axis of equals is taken
    n[m // 8 : m // 4, rng.integers(0, 3)] = 0
    n[m // 4 : m // 4 + 50] = 0  # no direction at all
    n = (n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]).astype(np.float32)
    r = np.array(G.TABLE)[rng.integers(0, 512, m)]
    r[:20] = [0.0, 0.5, 0.99999, 0.25, 0.75] * 4
    fit = rng.random(m) < 0.7
    got = G._rotation_v(fit, r, n)
    for k in range(m):
        g = G.Grass(1, 'x', fit_to_slope=bool(fit[k]))
        assert got[k].tolist() == G._rotation(g, float(r[k]), n[k]), k


def test_batched_blas_products_are_the_single_ones():
    """The vectorised code relies on this: numpy's batched matmul makes the same BLAS call per
    row as the single products (their rounding is BLAS's, not a written-out formula's)."""
    rng = np.random.default_rng(5)
    for dt in (np.float64, np.float32):
        v = (rng.normal(0, 1, (5000, 3)) * 10.0 ** rng.integers(-3, 4, (5000, 1))).astype(dt)
        assert np.array_equal(G._batched_norm(v), np.array([np.linalg.norm(x) for x in v], dt))
    a = rng.normal(0, 1, (3000, 3, 3)).astype(np.float32)
    b = rng.normal(0, 1, (3000, 3, 3)).astype(np.float32)
    many = (a[:, :, None, :] @ b[:, None])[:, :, 0, :]
    assert np.array_equal(many, np.array([[a[i, j] @ b[i] for j in range(3)] for i in range(3000)]))


def test_every_worker_checks_its_first_cell_against_the_plain_generator(tmp_path, monkeypatch):
    cx, cy, land, ltex, grass, water, st = _world(2)
    ref = G.LandRef('x', 0, 0, 0, ())
    monkeypatch.setattr(G, '_land_bytes', lambda r: b'')
    monkeypatch.setattr(G, 'decode_land', lambda data, table: land)
    G._init_worker(ltex, grass, st, {}, str(tmp_path))
    first = G._generate_one((cx, cy, water, ref))
    again = G._generate_one((cx, cy, water, ref))
    assert first[4] == 'same' and again[4] is None and G._W['vector'] is True
    want = G.encode_cell(cx, cy, G.generate_cell_scalar(cx, cy, land, ltex, grass, water, st), {})
    assert (tmp_path / G.cell_file_name(cx, cy)).read_bytes() == want
    # A machine where the two differ: the plain generator's bytes, and from then on the plain one.
    real = G.generate_cell_arrays

    def off(*a):
        out = real(*a)
        for _g, quads in out.values():
            for q in quads:
                q[:, 2] += 1.0
        return out

    monkeypatch.setattr(G, 'generate_cell_arrays', off)
    G._init_worker(ltex, grass, st, {}, str(tmp_path / 'b'))
    (tmp_path / 'b').mkdir()
    first = G._generate_one((cx, cy, water, ref))
    assert first[4] == 'different' and G._W['vector'] is False
    assert (tmp_path / 'b' / G.cell_file_name(cx, cy)).read_bytes() == want
    called = []
    monkeypatch.setattr(G, 'generate_cell_arrays', lambda *a: called.append(1) or real(*a))
    G._generate_one((cx, cy, water, ref))
    assert not called  # (the plain generator)


def test_the_generation_report_says_how_the_check_went(tmp_path, monkeypatch):
    worlds = {100 * k: _world(s) for k, s in enumerate((6, 2, 8))}
    _cx, _cy, _land, ltex, grass, _water, st = worlds[0]
    state = G.LoadOrderData(ltex=ltex, grass=grass)
    jobs = [(cx, 0, w[5], G.LandRef(str(cx), 0, 0, 0, ())) for cx, w in worlds.items()]
    monkeypatch.setattr(G, 'grass_cells', lambda s: jobs)
    monkeypatch.setattr(G, '_land_bytes', lambda ref: ref.path.encode())
    monkeypatch.setattr(G, 'decode_land', lambda data, table: worlds[int(data)][2])
    lines = []
    rep = G.generate_cache(state, tmp_path / 'out', st, {}, workers=1, log=lines.append)
    assert rep['blades'] > 0 and rep['fast_generator_check'] == {'same': 1, 'different': 0}
    assert not any('WARNING' in m for m in lines)
    real = G.generate_cell_arrays

    def off(*a):
        out = real(*a)
        for _g, quads in out.values():
            for q in quads:
                q[:, 3] *= 0.5
        return out

    monkeypatch.setattr(G, 'generate_cell_arrays', off)
    plain = G.generate_cache(state, tmp_path / 'out2', st, {}, workers=1, log=lines.append)
    assert plain['fast_generator_check'] == {'same': 0, 'different': 1}
    assert any('WARNING' in m and 'plain one' in m for m in lines)
    # the plain generator's cache all the same
    assert {k: v for k, v in plain.items() if k not in ('seconds', 'fast_generator_check')} == {
        k: v for k, v in rep.items() if k not in ('seconds', 'fast_generator_check')
    }
    assert _files(tmp_path / 'out') == _files(tmp_path / 'out2')


# ------------------------------------------------------------------ culling
def _cull_world(tmp_path):
    """Two grass types with their own probe sizes around a few boxes."""
    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    refs = b''.join(TC.refr(0xA1 + k, TC.BOX, (300 + 900 * k, 400 + 700 * k, 0), (0, 0, k * 0.4)) for k in range(5))
    (data_dir / 'Test.esm').write_bytes(TC.world_plugin(refs))
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    TC.lattice_cache(gids, 1, 0)
    return data_dir, gids


def _cull(tmp_path, data_dir, gids, out, *, ready=None, mode=1, workers=1):
    from fo4grasslod import placements as pl
    from fo4grasslod.materials import staged_path

    st = pl.read_placement_data(['Test.esm'], {'test.esm': str(data_dir / 'Test.esm')})
    P = pl.flatten(st)
    stage = tmp_path / 'stage'
    p = staged_path(stage, 'meshes\\test\\box.nif')
    if ready is None and not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(TC.box_nif())
    bounds = {f: b for f, b in st.grass_bounds.items()}
    return gc.cull_cache(
        str(gids),
        out,
        P,
        bounds,
        st.plugins,
        gc.RaycastSettings(mode=mode),
        model_root=stage,
        ready=ready,
        workers=workers,
        log=lambda m: None,
    )


def _files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


@pytest.mark.parametrize('mode', [0, 1, 2])
def test_cells_culled_as_their_meshes_come_are_the_cells_culled_after(tmp_path, mode):
    from dataclasses import asdict

    from fo4grasslod.materials import staged_path

    data_dir, gids = _cull_world(tmp_path)
    before = _cull(tmp_path, data_dir, gids, tmp_path / 'before', mode=mode)
    assert before.culled > 0
    # the mesh appears a moment after culling asks for it
    p = staged_path(tmp_path / 'stage', 'meshes\\test\\box.nif')
    saved = p.read_bytes()
    p.unlink()
    asked = []

    def ready(resources):
        asked.append(list(resources))
        if not p.exists():
            time.sleep(0.05)
            p.write_bytes(saved)

    after = _cull(tmp_path, data_dir, gids, tmp_path / 'after', ready=ready, mode=mode)
    assert _files(tmp_path / 'before') == _files(tmp_path / 'after')
    plain = lambda r: {k: v for k, v in asdict(r).items() if k not in ('seconds', 'phases', 'output')}  # noqa: E731
    assert plain(before) == plain(after)
    assert asked and all(a == ['meshes\\test\\box.nif'] or a == [] for a in asked)
    assert set(after.phases) >= {'survey', 'cull', 'models', 'geometry', 'cast', 'write', 'waiting_for_meshes'}


def test_one_cast_per_cell_is_a_cast_per_grass_type(tmp_path, monkeypatch):
    """What a position's probe hits does not depend on the other positions cast with it."""
    from fo4grasslod import collisiongrid as cg

    rng = np.random.default_rng(7)
    tri = rng.uniform(-200, 4300, (400, 3, 3))
    tri[:, :, 2] = rng.uniform(-50, 300, (400, 3))
    g = cg.CellGeometry(0, 0, tri, rng.uniform(0, 5, 400), np.arange(400) % 37)
    pts = np.column_stack([rng.uniform(0, 4096, 6000), rng.uniform(0, 4096, 6000), rng.uniform(-20, 200, 6000)])
    sizes = [1000, 2500, 2500]
    radius = [4.0, 30.0, 0.5]
    for mode in (0, 1, 2):
        alone = np.concatenate(
            [
                g.cast(pts[e - s : e], height=150, depth=20, mode=mode, radius=r, half_x=r * 2, half_y=r)
                for s, e, r in zip(sizes, np.cumsum(sizes), radius)
            ]
        )
        each = np.repeat(radius, sizes)
        together = g.cast(pts, height=150, depth=20, mode=mode, radius=each, half_x=each * 2, half_y=each)
        assert np.array_equal(alone, together) and (together >= 0).sum() > 50, mode


def test_meshes_are_copied_in_the_order_cells_are_culled(tmp_path):
    """The copier copies the meshes of the first cells first, and culling waits for no more
    than one cell's meshes."""

    class State:
        grass_bounds = {}

    class Placed:
        models = ['m\\a.nif', 'm\\b.nif', 'm\\c.nif', 'm\\d.nif']
        model = np.array([3, 2, 1, 0])

    class Session:
        def __init__(self):
            self.batches = []
            self.go = threading.Event()

        def copy(self, resources, allow_missing=False):
            self.batches.append(list(resources))
            self.go.wait(5)

    prep = staging._CullPrep.__new__(staging._CullPrep)
    prep.request = staging.CullRequest()
    prep.stage = tmp_path
    prep.state, prep.placed = State(), Placed()
    prep.error = None
    prep.fetched, prep.copy_seconds, prep.read_seconds = [], 0.0, 0.0
    prep.plan, prep._have, prep._done, prep._cond = None, set(), False, threading.Condition()
    # (no resource containers from xEdit, so xEdit copies every mesh as here)
    prep.order = staging._LoadOrder([], {}, None)
    prep.sources, prep.mesh_reader, prep._served, prep._decided = None, {}, set(), False
    prep.read_where, prep._index_future, prep._helpers = 'thread', None, None
    prep._reader = threading.Thread(target=lambda: None)
    prep._reader.start()
    prep._copier = None
    near = {(1, 0): np.array([0]), (-1, 0): np.array([1, 2]), (0, 0): np.array([3, 1])}
    gen = G.LoadOrderData()
    import unittest.mock as um

    session = Session()
    with (
        um.patch.object(G, 'grass_cells', lambda s: [(cx, cy, 0.0, None) for cx, cy in near]),
        um.patch.object(gc, '_cell_candidates', lambda placed, cells, reach: near),
        um.patch.object(gc, 'COPY_BATCH', 1),
    ):
        prep.prefetch(session, gen)
        got = []
        t = threading.Thread(target=lambda: got.append(prep.ready(['m\\d.nif'])))
        t.start()
        time.sleep(0.2)
        assert not got  # (still copying)
        session.go.set()
        t.join(5)
        prep.wait()
    # file-name order of the cells: x-001y0000 (b, c), x0000y0000 (a; c was copied), x0001y0000 (d)
    assert session.batches == [['m\\b.nif'], ['m\\c.nif'], ['m\\a.nif'], ['m\\d.nif']]
    assert got == [[]] and prep.fetched == ['m\\b.nif', 'm\\c.nif', 'm\\a.nif', 'm\\d.nif']
    assert prep.ready(['m\\not_planned.nif']) == ['m\\not_planned.nif']


def test_a_copier_error_reaches_culling():
    prep = staging._CullPrep.__new__(staging._CullPrep)
    prep.error = RuntimeError('xEdit stopped')
    prep.plan, prep._have, prep._done, prep._cond = None, set(), False, threading.Condition()
    prep._served = set()
    prep._copier = object()
    with pytest.raises(RuntimeError, match='xEdit stopped'):
        prep.ready(['x'])
    assert math.isfinite(1.0)
