"""The fast grass cache generation gives the cache the plain generator below gives."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from fo4grasslod import grassgen as G
import reference_grassgen as R

import test_grassgen as TG


@pytest.fixture()
def plugins(tmp_path):
    d = tmp_path / 'Data'
    d.mkdir()
    (d / 'Test.esm').write_bytes(TG.master_plugin())
    (d / 'Override.esp').write_bytes(TG.override_plugin())
    return d


# ------------------------------------------------------------------ the plain generator, the reference
def _ref_sample_land(land, cx: int, cy: int, x: float, y: float):
    """Height on the land triangle (checkerboard diagonals); normal and colour of its nearest vertex."""
    lx, ly = x - cx * G.CELL, y - cy * G.CELL
    if not (0 <= lx <= G.CELL and 0 <= ly <= G.CELL):
        return None
    qx, qy = R._cell_index(lx, 2048), R._cell_index(ly, 2048)
    ux, uy = lx - qx * 2048, ly - qy * 2048
    ix, iy = R._cell_index(ux, 128), R._cell_index(uy, 128)
    px, py = ux - ix * 128, uy - iy * 128
    v = iy * G.QUAD_VERTS + ix
    if ((ix + iy) & 1) == 0:
        order = (v + 17 if px <= py else v + 1, v, v + 18)
    else:
        order = (v + 18 if px + py > 128.0 else v, v + 1, v + 17)
    H = land.heights
    pts = [(qv % G.QUAD_VERTS + 16 * qx, qv // G.QUAD_VERTS + 16 * qy) for qv in order]
    a, b, c = (np.array([cc * 128.0, rr * 128.0, float(H[rr, cc])]) for cc, rr in pts)
    n = np.cross(b - a, c - a)
    if n[2] < 0:
        n = -n
    n = n / (np.linalg.norm(n) or 1.0)
    z = a[2] - (n[0] * (lx - a[0]) + n[1] * (ly - a[1])) / n[2]
    if float(lx) % 128 == 0 and float(ly) % 128 == 0:
        vc, vr = int(lx) // 128, int(ly) // 128
    else:
        best = None
        for cc, rr in pts:
            d = np.float32((rr * 128.0 - ly) ** 2 + (cc * 128.0 - lx) ** 2)
            if best is None or d < best[0]:
                best = (d, (cc, rr))
        vc, vr = best[1]
    col = (1.0, 1.0, 1.0) if land.colors is None else tuple(float(x) / 255.0 for x in land.colors[vr, vc])
    if land.normals is not None:
        vn = land.normals[vr, vc].astype(np.float64)
        ln = float(np.linalg.norm(vn))
        if ln > 0:
            n = vn / ln
    return float(z), n.astype(np.float32), col


def _ref_rotation(g, r: float, n: np.ndarray) -> list[float]:
    c = G._f32(r) * G._f32(2.0) - G._f32(1.0)
    s = G._f32(math.sqrt(max(0.0, 1.0 - float(c) * float(c))))
    A = np.array([c, s, 0.0], np.float32)
    B = np.array([-s, c, 0.0], np.float32)
    C = np.array([0.0, 0.0, 1.0], np.float32)
    if g.fit_to_slope:
        ax = np.abs(n)
        if ax[0] <= ax[1] and ax[0] <= ax[2]:
            t = np.array([0.0, -n[2], n[1]], np.float32)
        elif ax[1] <= ax[0] and ax[1] <= ax[2]:
            t = np.array([-n[2], 0.0, n[0]], np.float32)
        else:
            t = np.array([-n[1], n[0], 0.0], np.float32)
        ln = float(np.linalg.norm(t))
        t = t / ln if ln > 1e-6 else np.zeros(3, np.float32)
        basis = np.stack([np.cross(t, n).astype(np.float32), t, n.astype(np.float32)])
        A, B, C = A @ basis, B @ basis, C @ basis
    return [
        float(A[0]),
        float(B[0]),
        float(C[0]),
        float(B[2]),
        float(A[1]),
        float(B[1]),
        float(C[1]),
        float(C[2]),
        float(A[2]),
    ]


def _ref_generate_cell(cx, cy, land, ltex, grass, water, st):
    """{form id: (G.Grass, [blades of quadrant 0..3])}, in the order the engine registers the types."""
    mt = G.MT19937((cx * cy) & 0xFFFFFFFF)
    bx0 = int(cx / G.BLOCK_CELLS) * G.BLOCK_CELLS * G.CELL
    by0 = int(cy / G.BLOCK_CELLS) * G.BLOCK_CELLS * G.CELL
    groups: dict[int, tuple[G.Grass, list[list[list[float]]]]] = {}
    seed = cx * cy
    accept_scale = 0.9999899864196777 * 32767
    for q in range(4):
        if land.base[q] is None and not land.layers[q]:
            continue
        for col in range(1, 16, 2):
            for row in range(1, 16, 2):
                idx = row * G.QUAD_VERTS + col
                vc, vr = col + (16 if q & 1 else 0), row + (16 if q & 2 else 0)
                ox = cx * G.CELL + vc * 128 - G.PATCH_HALF
                oy = cy * G.CELL + vr * 128 - G.PATCH_HALF
                for g, w in R.patch_grass_types(land, q, idx, ltex, grass, st):
                    out = groups.setdefault(g.form_id, (g, [[], [], [], []]))[1][q]
                    N = min(
                        int(G.PATCH / g.position_range) if g.position_range > 0 else 0,
                        int(G.PATCH / st.min_grass_size) if st.min_grass_size > 0 else 0,
                    )
                    if N == 0 or not any(w):
                        continue
                    inv = G._f32(1.0) / G._f32(N)
                    step = G._f32(G.PATCH) * inv
                    h = step * G._f32(0.5)
                    cmax = G._COS[int(g.min_slope * 1.4222221) & 0x1FF]
                    cmin = G._COS[int(g.max_slope * 1.4222221) & 0x1FF]
                    counter = seed
                    for i in range(N):
                        u = G._f32(i + 0.5) * (inv + inv)
                        iu = int(u)
                        fu = u - G._f32(iu)
                        for j in range(N):
                            v = G._f32(j + 0.5) * (inv + inv)
                            iv = int(v)
                            fv = v - G._f32(iv)
                            k = iu + iv * 3
                            p = ((G._f32(1) - fu) * G._f32(w[k + 3]) + fu * G._f32(w[k + 4])) * fv + (
                                fu * G._f32(w[k + 1]) + (G._f32(1) - fu) * G._f32(w[k])
                            ) * (G._f32(1) - fv)
                            thr = int(p * G._f32(32768.0))
                            if thr == 0 or int(mt.u32() / 4294967296.0 * accept_scale) >= thr:
                                continue
                            x = (G.TABLE[counter & 0x1FF] * 2 - 1) * h + (ox + step * G._f32(i + 0.5)) - bx0
                            counter += 1
                            y = (G.TABLE[counter & 0x1FF] * 2 - 1) * h + (oy + step * G._f32(j + 0.5)) - by0
                            counter += 1
                            xr, yr = R._half(x), R._half(y)
                            s = _ref_sample_land(land, cx, cy, xr + bx0, yr + by0)
                            if s is None:
                                continue
                            z, n, colr = s
                            if not R._water_ok(g, z, water) or not (cmin <= n[2] <= cmax):
                                continue
                            lum = colr[0] * 0.31 + colr[1] * 0.37 + colr[2] * 0.32
                            r = G.TABLE[counter & 0x1FF]
                            counter += 1
                            bright = lum * ((1.0 - g.color_range) + g.color_range * 0.5 * (r - 0.5))
                            bright = 0.99 if bright >= 1.0 else max(0.0, bright)
                            rot = _ref_rotation(g, G.TABLE[counter & 0x1FF], n)
                            counter += 1
                            hgt = (G.TABLE[counter & 0x1FF] * 2 - 1) * g.height_range
                            counter += 1
                            out.append([xr, yr, z, bright, *rot, hgt, 0.0, 0.0])
    return groups


def _state(data_dir):
    names = ['Test.esm', 'Override.esp']
    return G.read_load_order(names, {n.lower(): str(data_dir / n) for n in names}, log=lambda m: None)


def _land(state):
    ((cx, cy, water, ref),) = G.grass_cells(state)
    G._init_worker(state.ltex, state.grass, G.GrassSettings(), {}, '.')
    return cx, cy, water, G.decode_land(G._land_bytes(ref), ref.table)


def _same(a, b):
    assert list(a) == list(b)
    for fid in a:
        assert a[fid][1] == b[fid][1]


@pytest.mark.parametrize('seed', range(6))
def test_generation_places_the_blades_the_reference_placed(plugins, seed):
    """Random land (heights, normals, colours) and grass settings (slope limits, fit to slope,
    water, spacing, density): the vectorised lattice and the written-out cross products give the
    very same blades."""
    state = _state(plugins)
    cx, cy, water, land = _land(state)
    rng = np.random.default_rng(seed)
    heights = (land.heights + rng.normal(0, 60 if seed % 2 else 6, land.heights.shape)).astype(land.heights.dtype)
    normals = rng.integers(-60, 61, land.normals.shape).astype(land.normals.dtype)
    normals[..., 2] = rng.integers(70, 128, land.normals.shape[:2])
    colors = rng.integers(0, 256, land.colors.shape).astype(land.colors.dtype)
    land = dataclasses.replace(land, heights=heights, normals=normals if seed % 3 else land.normals, colors=colors)
    (fid,) = state.grass
    g = dataclasses.replace(
        state.grass[fid],
        density=int(rng.integers(5, 100)),
        min_slope=0 if seed % 3 == 0 else int(rng.integers(0, 12)),
        max_slope=int(rng.integers(35, 90)),
        fit_to_slope=bool(seed % 2),
        water_type=(0, 4, 2)[seed % 3],
        units_from_water=int(rng.integers(0, 200)),
        position_range=float(rng.choice([16.0, 20.0, 32.0, 64.0])),
        color_range=float(rng.uniform(0, 1)),
        height_range=float(rng.uniform(0, 0.5)),
    )
    grass = {fid: g}
    water = 5000.0 if g.water_type == 2 else float(rng.uniform(-3000, -100))
    st = G.GrassSettings(min_grass_size=int(rng.choice([10, 20, 40])))
    want = _ref_generate_cell(cx, cy, land, state.ltex, grass, water, st)
    got = TG.generate_cell(cx, cy, land, state.ltex, grass, water, st)
    assert sum(len(q) for _g, quads in want.values() for q in quads) > 500, seed
    _same(want, got)
    assert G.encode_cell(cx, cy, want, {}) == G.encode_cell(cx, cy, got, {})


def test_draws_follow_mt19937():
    for seed in (0, 1, 6, 4087 * 3, -7 * 5):
        draws, mt = G._Draws(seed), G.MT19937(seed & 0xFFFFFFFF)
        got = draws.take(5).tolist() + draws.take(0).tolist() + draws.take(700).tolist()
        assert got == [mt.u32() for _ in range(705)]
    assert G._NUMPY_MT


# ------------------------------------------------------------------ grass culling after generation
def test_culling_reads_and_copies_while_the_cache_is_generated(tmp_path, monkeypatch):
    """The plugins for culling are read on a thread, and the collision meshes near the cells with
    grass textures are copied before culling asks: culling then copies nothing and culls the
    same blades as without the head start."""
    import json

    from fo4grasslod import grasscull as gc
    from fo4grasslod import staging
    from fo4grasslod.materials import staged_path
    from fo4grasslod.xedit_stage import CopyResult

    import test_grasscull as TC

    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    (data_dir / 'Test.esm').write_bytes(TC.world_plugin(TC.refr(0xA1, TC.BOX, (1000, 2010, 0), (0, 0, math.pi / 2))))
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    order = staging._LoadOrder(['Test.esm'], {'test.esm': str(data_dir / 'Test.esm')}, data_dir)

    class Session:
        def __init__(self, stage):
            self.stage, self.copied = stage, []

        def copy(self, resources, allow_missing=False):
            self.copied.append(list(resources))
            for res in resources:
                if res == 'meshes\\test\\box.nif':
                    p = staged_path(self.stage, res)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(TC.box_nif())
            return CopyResult(tuple(resources), ())

    def run(stage, ahead):
        s = Session(stage)
        request = staging.CullRequest(workers=1, report_dir=str(stage / 'reports'))
        prep = None
        if ahead:
            prep = staging._CullPrep(order, request, stage)
            monkeypatch.setattr(G, 'grass_cells', lambda _state: [(0, 0, 0.0, None)])
            prep.prefetch(s, None)
        marks = {}
        out, report = staging.cull_grass_cache(s, stage, gids, request, order, timings=marks, prep=prep)
        return s, out, report, marks

    s1, out1, rep1, _ = run(tmp_path / 'a', False)
    s2, out2, rep2, marks = run(tmp_path / 'b', True)
    assert TC.culled_xy(out1) == TC.culled_xy(out2) == TC.BOX_BLADES
    assert (out1 / 'Commonwealthx0000y0000.gid').read_bytes() == (out2 / 'Commonwealthx0000y0000.gid').read_bytes()
    for key in ('blades', 'culled', 'candidate_instances', 'models_needed', 'by_object', 'by_grass'):
        assert rep1[key] == rep2[key], key
    assert s1.copied == [['meshes\\test\\box.nif']]
    assert s2.copied == [['meshes\\test\\box.nif']]  # ahead of culling, and not again
    assert {'cull_plugins_alongside', 'cull_xedit_meshes_alongside', 'cull'} <= set(marks)
    assert 'cull_xedit_meshes' not in marks
    # the copied collision meshes are removed after culling, as before
    assert not staged_path(tmp_path / 'b', 'meshes\\test\\box.nif').exists()
    assert json.loads((tmp_path / 'b' / 'reports' / gc.REPORT_NAME).read_text(encoding='utf-8'))['culled'] == 8
