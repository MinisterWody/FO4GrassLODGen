"""The grass cache generator blade by blade, as the game's own loop goes: the reference the
vectorised generator (fo4grasslod.grassgen: generate_cell_arrays, sample_land_v, _rotation_v)
is held to, blade for blade and byte for byte."""

from __future__ import annotations

import math

import numpy as np

from fo4grasslod import grassgen as G


def _half(v) -> float:
    return float(np.float32(np.float16(np.float32(v))))


def patch_grass_types(land: G.Land, q: int, idx: int, ltex: dict, grass: dict, st: G.GrassSettings):
    """FUN_1404b9700: up to 16 (grass, 3x3 weights) for the patch centred on quadrant vertex idx."""
    thr = st.texture_pct_threshold
    thr = 0.0 if thr <= 0 else (0.9 if thr > 1.0 else thr)
    offs = (-18, -17, -16, -1, 0, 1, 16, 17, 18)
    lay = land.layers[q]

    def alpha(layer, i):
        return int(lay[layer][1][i // G.QUAD_VERTS, i % G.QUAD_VERTS])

    out = []
    base = land.base[q]
    if base is not None:
        n = 0
        for gid in ltex.get(base, ()):
            g = grass.get(gid)
            if g is None:
                continue
            if len(out) >= 16 or n > st.max_types_per_texture:
                break
            n += 1
            dens = g.density * 0.01
            w = []
            for o in offs:
                tot = sum(alpha(li, idx + o) for li in range(len(lay)))
                w.append(dens if 1.0 - tot * 0.003921569 > thr else 0.0)
            if sum(w) / 9.0 < thr:
                w = [0.0] * 9
            out.append((g, w))
    cut = int(thr * 255.0)
    for li, (tex, _a) in enumerate(lay):
        if not any(alpha(li, idx + o) > 0x19 for o in offs):
            continue
        n = 0
        for gid in ltex.get(tex, ()):
            g = grass.get(gid)
            if g is None:
                continue
            if len(out) >= 16 or n > st.max_types_per_texture:
                break
            n += 1
            dens = g.density * 0.01
            w = [dens if alpha(li, idx + o) > cut else 0.0 for o in offs]
            if sum(w) / 9.0 < thr:
                w = [0.0] * 9
            out.append((g, w))
    return out


def _cell_index(v: float, size: int) -> int:
    i = int(v / size)
    if v != 0 and float(int(v)) == v and int(v) % size == 0:
        i -= 1
    return i


def sample_land(land: G.Land, cx: int, cy: int, x: float, y: float):
    """Height on the land triangle (checkerboard diagonals); normal and colour of its nearest vertex."""
    lx, ly = x - cx * G.CELL, y - cy * G.CELL
    if not (0 <= lx <= G.CELL and 0 <= ly <= G.CELL):
        return None
    qx, qy = _cell_index(lx, 2048), _cell_index(ly, 2048)
    ux, uy = lx - qx * 2048, ly - qy * 2048
    ix, iy = _cell_index(ux, 128), _cell_index(uy, 128)
    px, py = ux - ix * 128, uy - iy * 128
    v = iy * G.QUAD_VERTS + ix
    if ((ix + iy) & 1) == 0:
        order = (v + 17 if px <= py else v + 1, v, v + 18)
    else:
        order = (v + 18 if px + py > 128.0 else v, v + 1, v + 17)
    H = land.heights
    pts = [(qv % G.QUAD_VERTS + 16 * qx, qv // G.QUAD_VERTS + 16 * qy) for qv in order]
    (ac, ar), (bc, br), (cc_, cr) = pts
    a0, a1, a2 = ac * 128.0, ar * 128.0, float(H[ar, ac])
    # np.cross(b - a, c - a), written out: the same float64 products and differences.
    u0, u1, u2 = bc * 128.0 - a0, br * 128.0 - a1, float(H[br, bc]) - a2
    v0, v1, v2 = cc_ * 128.0 - a0, cr * 128.0 - a1, float(H[cr, cc_]) - a2
    n = np.array([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0])
    if n[2] < 0:
        n = -n
    n = n / (np.linalg.norm(n) or 1.0)
    a = (a0, a1, a2)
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


def _water_ok(g: G.Grass, h: float, water: float) -> bool:
    r = float(g.units_from_water)
    t = g.water_type
    if t == 0:
        return h >= water - r
    if t == 1:
        return water <= h <= water + r
    if t == 2:
        return h <= water - r
    if t == 3:
        return water - r <= h <= water
    if t == 4:
        return h >= water + r or h <= water - r
    if t == 5:
        return water - r <= h <= water + r
    return True


def _rotation(g: G.Grass, r: float, n: np.ndarray) -> list[float]:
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
        n32 = n.astype(np.float32)
        # np.cross(t, n) in float32, written out (the same float32 products and differences).
        t0, t1, t2 = t[0], t[1], t[2]
        n0, n1, n2 = n32[0], n32[1], n32[2]
        side = np.array([t1 * n2 - t2 * n1, t2 * n0 - t0 * n2, t0 * n1 - t1 * n0], np.float32)
        basis = np.array([side, t, n32], np.float32)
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


def generate_cell_scalar(cx: int, cy: int, land: G.Land, ltex: dict, grass: dict, water: float, st: G.GrassSettings):
    """grassgen.generate_cell one blade at a time, as the game's loop goes: the reference the
    vectorised code is held to."""
    draws = G._Draws(cx * cy)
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
                for g, w in patch_grass_types(land, q, idx, ltex, grass, st):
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
                    # The lattice's acceptance, every point at once: the same float32
                    # weights, and one draw for each point with a weight, in the same order.
                    lattice = G._lattice(N, inv)
                    wk = np.asarray(w, np.float32)
                    iu, fu, iv, fv = lattice
                    k = iu + iv * 3
                    one = np.float32(1.0)
                    pw = ((one - fu) * wk[k + 3] + fu * wk[k + 4]) * fv + (fu * wk[k + 1] + (one - fu) * wk[k]) * (
                        one - fv
                    )
                    thr = (pw * np.float32(32768.0)).astype(np.int64)
                    drawn = np.nonzero(thr)[0]
                    if not len(drawn):
                        continue
                    raw = draws.take(len(drawn)).astype(np.float64)
                    taken = drawn[(raw / 4294967296.0 * accept_scale).astype(np.int64) < thr[drawn]]
                    for at in taken.tolist():
                        i, j = divmod(at, N)
                        x = (G.TABLE[counter & 0x1FF] * 2 - 1) * h + (ox + step * G._f32(i + 0.5)) - bx0
                        counter += 1
                        y = (G.TABLE[counter & 0x1FF] * 2 - 1) * h + (oy + step * G._f32(j + 0.5)) - by0
                        counter += 1
                        xr, yr = _half(x), _half(y)
                        s = sample_land(land, cx, cy, xr + bx0, yr + by0)
                        if s is None:
                            continue
                        z, n, colr = s
                        if not _water_ok(g, z, water) or not (cmin <= n[2] <= cmax):
                            continue
                        lum = colr[0] * 0.31 + colr[1] * 0.37 + colr[2] * 0.32
                        r = G.TABLE[counter & 0x1FF]
                        counter += 1
                        bright = lum * ((1.0 - g.color_range) + g.color_range * 0.5 * (r - 0.5))
                        bright = 0.99 if bright >= 1.0 else max(0.0, bright)
                        rot = _rotation(g, G.TABLE[counter & 0x1FF], n)
                        counter += 1
                        hgt = (G.TABLE[counter & 0x1FF] * 2 - 1) * g.height_range
                        counter += 1
                        out.append([xr, yr, z, bright, *rot, hgt, 0.0, 0.0])
    return groups
