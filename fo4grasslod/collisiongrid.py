"""Collision of one exterior cell and the grass queries against it: NGIO's ``CellGeometry`` offline.

NGIO keeps, per cell, every collision body whose bounds reach the cell (plus a 256-unit
margin), bins them in a 36 x 36 grid and casts each grass candidate against the bodies of its
bin. Here the bodies are triangle soups decoded from the meshes (``nifcollision``), so the
bins hold triangles, and all candidates of a cell are tested together with NumPy.

Queries follow ``RaycastHelper::CanPlaceGrass``: the probe runs from ``z - depth`` to
``z + height`` above the grass position.

- mode 0, line: the segment must cross a triangle (or come within a convex shape's radius);
- mode 1, capsule: a triangle within ``radius`` of the segment blocks, as does standing
  inside a convex shape. This is the test NGIO's cache generation runs in the loaded Havok
  world (a capsule phantom); NGIO's own preloaded cells approximate it with five rays;
- mode 2, box: a world-aligned box of half extents (half x, half y, (height + depth) / 2).

Coordinates are cell-local (the cell's south-west corner is the origin) to keep full
precision in float64 pair arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CELL_SIZE = 4096.0
MARGIN = 256.0
BIN_SIZE = 64.0
# Candidate pairs tested per step; bounds the temporary arrays to a few hundred MiB.
PAIR_CHUNK = 400_000
MODE_LINE, MODE_CAPSULE, MODE_BOX = 0, 1, 2
_EPS = 1e-12


@dataclass(slots=True)
class CellGeometry:
    """World geometry near one cell, in cell-local coordinates."""

    cell_x: int
    cell_y: int
    triangles: np.ndarray = field(default_factory=lambda: np.empty((0, 3, 3)))
    triangle_radius: np.ndarray = field(default_factory=lambda: np.empty(0))
    triangle_owner: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    segments: np.ndarray = field(default_factory=lambda: np.empty((0, 2, 3)))
    segment_radius: np.ndarray = field(default_factory=lambda: np.empty(0))
    segment_owner: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    # Convex solids: planes of all solids back to back, and where each solid's planes start.
    planes: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))
    solid_start: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))
    solid_radius: np.ndarray = field(default_factory=lambda: np.empty(0))
    solid_owner: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    solid_min: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    solid_max: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    @property
    def origin(self) -> np.ndarray:
        return np.array([self.cell_x * CELL_SIZE, self.cell_y * CELL_SIZE, 0.0])

    @property
    def empty(self) -> bool:
        return not len(self.triangles) and not len(self.segments) and not len(self.solid_radius)

    def cast(
        self,
        points: np.ndarray,
        *,
        height: float,
        depth: float,
        mode: int = MODE_CAPSULE,
        radius: np.ndarray | float = 0.0,
        half_x: np.ndarray | float = 0.0,
        half_y: np.ndarray | float = 0.0,
    ) -> np.ndarray:
        """Owner index of a blocking body per grass position, -1 where the position is free.

        ``points`` are world positions (N, 3). ``radius`` is used by the capsule, ``half_x`` /
        ``half_y`` by the box; each may be one value or one per point. When several bodies
        block a position, the lowest owner index is reported.
        """
        pts = np.asarray(points, np.float64).reshape(-1, 3) - self.origin
        n = len(pts)
        owner = np.full(n, -1, np.int64)
        if not n or self.empty:
            return owner
        mode = int(mode)
        r = np.broadcast_to(np.asarray(radius, np.float64), (n,)) if mode == MODE_CAPSULE else np.zeros(n)
        hx = np.broadcast_to(np.asarray(half_x, np.float64), (n,)) if mode == MODE_BOX else r
        hy = np.broadcast_to(np.asarray(half_y, np.float64), (n,)) if mode == MODE_BOX else r
        z0 = pts[:, 2] - depth
        length = float(height + depth)
        reach = float(max(hx.max(), hy.max())) if n else 0.0
        probe = _Probe(pts[:, 0], pts[:, 1], z0, length, r, hx, hy, mode)

        if len(self.triangles):
            lo = self.triangles.min(axis=1) - self.triangle_radius[:, None]
            hi = self.triangles.max(axis=1) + self.triangle_radius[:, None]
            for pi, ti in _pairs(probe, lo, hi, reach):
                hit = _triangle_hits(probe, pi, self.triangles[ti], self.triangle_radius[ti])
                _report(owner, pi[hit], self.triangle_owner[ti[hit]])
        if len(self.segments):
            lo = self.segments.min(axis=1) - self.segment_radius[:, None]
            hi = self.segments.max(axis=1) + self.segment_radius[:, None]
            for pi, si in _pairs(probe, lo, hi, reach):
                hit = _segment_hits(probe, pi, self.segments[si], self.segment_radius[si])
                _report(owner, pi[hit], self.segment_owner[si[hit]])
        if len(self.solid_radius) and mode != MODE_LINE:
            for pi, si in _pairs(probe, self.solid_min, self.solid_max, 0.0, centre_only=True):
                hit = self._inside(probe, pi, si)
                _report(owner, pi[hit], self.solid_owner[si[hit]])
        return owner

    def _inside(self, probe: _Probe, pi: np.ndarray, si: np.ndarray) -> np.ndarray:
        """Is the probe's midpoint inside the convex solid (all planes)?"""
        start = self.solid_start[si]
        count = self.solid_start[si + 1] - start
        total = int(count.sum())
        if not total:
            return np.zeros(len(pi), bool)
        first = np.cumsum(count) - count
        pair = np.repeat(np.arange(len(pi)), count)
        plane = np.repeat(start - first, count) + np.arange(total)
        pl = self.planes[plane]
        p = pi[pair]
        s = pl[:, 0] * probe.x[p] + pl[:, 1] * probe.y[p] + pl[:, 2] * (probe.z0[p] + probe.length * 0.5) + pl[:, 3]
        worst = np.maximum.reduceat(s, first)
        return worst <= self.solid_radius[si]


@dataclass(slots=True)
class _Probe:
    x: np.ndarray
    y: np.ndarray
    z0: np.ndarray
    length: float
    radius: np.ndarray
    half_x: np.ndarray
    half_y: np.ndarray
    mode: int


def _report(owner: np.ndarray, probes: np.ndarray, owners: np.ndarray) -> None:
    if not len(probes):
        return
    best = np.full(len(owner), np.iinfo(np.int64).max, np.int64)
    np.minimum.at(best, probes, owners)
    hit = best != np.iinfo(np.int64).max
    free = hit & (owner < 0)
    owner[free] = best[free]
    both = hit & ~free
    owner[both] = np.minimum(owner[both], best[both])


def _pairs(probe: _Probe, lo: np.ndarray, hi: np.ndarray, reach: float, *, centre_only: bool = False):
    """Yield (probe index, primitive index) arrays whose boxes overlap, a chunk at a time.

    Primitives are binned by their box grown by the widest probe, so each probe only looks at
    the bin under its centre.
    """
    nb = int(np.ceil((CELL_SIZE + 2 * MARGIN) / BIN_SIZE))
    x0 = np.clip(np.floor((lo[:, 0] - reach + MARGIN) / BIN_SIZE), 0, nb - 1).astype(np.int64)
    x1 = np.clip(np.floor((hi[:, 0] + reach + MARGIN) / BIN_SIZE), 0, nb - 1).astype(np.int64)
    y0 = np.clip(np.floor((lo[:, 1] - reach + MARGIN) / BIN_SIZE), 0, nb - 1).astype(np.int64)
    y1 = np.clip(np.floor((hi[:, 1] + reach + MARGIN) / BIN_SIZE), 0, nb - 1).astype(np.int64)
    limit = (CELL_SIZE + MARGIN, -MARGIN)
    keep = (lo[:, 0] - reach <= limit[0]) & (hi[:, 0] + reach >= limit[1])
    keep &= (lo[:, 1] - reach <= limit[0]) & (hi[:, 1] + reach >= limit[1])
    prims = np.flatnonzero(keep)
    if not len(prims):
        return
    w = (x1 - x0 + 1)[prims]
    count = w * (y1 - y0 + 1)[prims]
    total = int(count.sum())
    rep = np.repeat(np.arange(len(prims)), count)
    k = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
    bins = (y0[prims][rep] + k // w[rep]) * nb + x0[prims][rep] + k % w[rep]
    # (bins < nb * nb, under 2**16: a stable sort of 16-bit numbers is a radix sort)
    order = np.argsort(bins.astype(np.uint16) if nb * nb <= 1 << 16 else bins, kind='stable')
    bin_prims = prims[rep[order]]
    bin_count = np.bincount(bins, minlength=nb * nb)
    bin_start = np.cumsum(bin_count) - bin_count

    bx = np.clip(np.floor((probe.x + MARGIN) / BIN_SIZE), 0, nb - 1).astype(np.int64)
    by = np.clip(np.floor((probe.y + MARGIN) / BIN_SIZE), 0, nb - 1).astype(np.int64)
    pb = by * nb + bx
    per_probe = bin_count[pb]
    active = np.flatnonzero(per_probe)
    if not len(active):
        return
    ends = np.cumsum(per_probe[active])
    begin = 0
    while begin < len(active):
        base = ends[begin - 1] if begin else 0
        stop = int(np.searchsorted(ends, base + PAIR_CHUNK, side='right'))
        stop = max(stop, begin + 1)
        part = active[begin:stop]
        c = per_probe[part]
        m = int(c.sum())
        pi = np.repeat(part, c)
        within = np.arange(m) - np.repeat(np.cumsum(c) - c, c)
        ti = bin_prims[bin_start[pb[pi]] + within]
        # box rejection before the exact test
        if centre_only:
            zc = probe.z0[pi] + probe.length * 0.5
            ok = (probe.x[pi] >= lo[ti, 0]) & (probe.x[pi] <= hi[ti, 0])
            ok &= (probe.y[pi] >= lo[ti, 1]) & (probe.y[pi] <= hi[ti, 1])
            ok &= (zc >= lo[ti, 2]) & (zc <= hi[ti, 2])
        else:
            hx, hy = probe.half_x[pi], probe.half_y[pi]
            cap = probe.radius[pi]
            ok = (probe.x[pi] + hx >= lo[ti, 0]) & (probe.x[pi] - hx <= hi[ti, 0])
            ok &= (probe.y[pi] + hy >= lo[ti, 1]) & (probe.y[pi] - hy <= hi[ti, 1])
            ok &= (probe.z0[pi] + probe.length + cap >= lo[ti, 2]) & (probe.z0[pi] - cap <= hi[ti, 2])
        if ok.any():
            yield pi[ok], ti[ok]
        begin = stop


# ----------------------------------------------------------------------------- exact tests
def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def segment_segment_d2(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Squared distance between segments p1 + s d1 and p2 + t d2, s, t in [0, 1] (rows)."""
    r = p1 - p2
    a = _dot(d1, d1)
    e = _dot(d2, d2)
    f = _dot(d2, r)
    c = _dot(d1, r)
    b = _dot(d1, d2)
    denom = a * e - b * b
    has_a, has_e = a > _EPS, e > _EPS
    skew = denom > 1e-9 * a * e
    safe_a = np.where(has_a, a, 1.0)
    safe_e = np.where(has_e, e, 1.0)
    s = np.where(skew & has_a, np.clip((b * f - c * e) / np.where(skew, denom, 1.0), 0.0, 1.0), 0.0)
    t = np.where(has_e, (b * s + f) / safe_e, 0.0)
    # where t leaves [0, 1] (or the second segment is a point), take the best s for that end
    low, high = (t < 0.0) | ~has_e, t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s = np.where(low & has_a, np.clip(-c / safe_a, 0.0, 1.0), s)
    s = np.where(high & has_a, np.clip((b - c) / safe_a, 0.0, 1.0), s)
    diff = r + d1 * s[:, None] - d2 * t[:, None]
    return _dot(diff, diff)


def _point_face_d2(p: np.ndarray, a: np.ndarray, e0: np.ndarray, e1: np.ndarray, n: np.ndarray, nn: np.ndarray):
    """Squared distance from p to the triangle's plane where p projects inside it, else inf."""
    w = p - a
    d00, d01, d11 = _dot(e0, e0), _dot(e0, e1), _dot(e1, e1)
    d20, d21 = _dot(w, e0), _dot(w, e1)
    den = d00 * d11 - d01 * d01
    ok = den > _EPS
    den = np.where(ok, den, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    u = (d00 * d21 - d01 * d20) / den
    inside = ok & (v >= 0.0) & (u >= 0.0) & (v + u <= 1.0)
    h = _dot(w, n)
    return np.where(inside, h * h / np.where(nn > _EPS, nn, 1.0), np.inf)


def vertical_segment_triangle_d2(x, y, z0, length: float, tri: np.ndarray) -> np.ndarray:
    """Squared distance between the vertical segment (x, y, z0..z0+length) and triangles (M, 3, 3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e0, e1 = b - a, c - a
    m = len(tri)
    # crossing: the foot point is inside the triangle's shadow and the plane is met inside the segment
    det = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    ok = np.abs(det) > _EPS
    safe = np.where(ok, det, 1.0)
    px, py = x - a[:, 0], y - a[:, 1]
    u = (px * e1[:, 1] - py * e1[:, 0]) / safe
    v = (e0[:, 0] * py - e0[:, 1] * px) / safe
    zh = a[:, 2] + u * e0[:, 2] + v * e1[:, 2]
    cross = ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (zh >= z0) & (zh <= z0 + length)

    p0 = np.stack([x, y, z0], 1)
    d = np.zeros((m, 3))
    d[:, 2] = length
    best = segment_segment_d2(p0, d, a, e0)
    best = np.minimum(best, segment_segment_d2(p0, d, b, c - b))
    best = np.minimum(best, segment_segment_d2(p0, d, c, a - c))
    n = np.cross(e0, e1)
    nn = _dot(n, n)
    best = np.minimum(best, _point_face_d2(p0, a, e0, e1, n, nn))
    best = np.minimum(best, _point_face_d2(p0 + d, a, e0, e1, n, nn))
    return np.where(cross, 0.0, best)


def box_triangle_overlap(centre: np.ndarray, half: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Axis-aligned box against triangles (rows), separating-axis test (Akenine-Moller)."""
    v0, v1, v2 = tri[:, 0] - centre, tri[:, 1] - centre, tri[:, 2] - centre
    e = (v1 - v0, v2 - v1, v0 - v2)
    ok = np.ones(len(tri), bool)
    # box face normals
    for k in range(3):
        lo = np.minimum(np.minimum(v0[:, k], v1[:, k]), v2[:, k])
        hi = np.maximum(np.maximum(v0[:, k], v1[:, k]), v2[:, k])
        ok &= (lo <= half[:, k]) & (hi >= -half[:, k])
    # triangle normal
    n = np.cross(e[0], e[1])
    ok &= np.abs(_dot(n, v0)) <= _dot(np.abs(n), half)
    # nine edge cross products
    for edge in e:
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            # axis = unit_k x edge, which has components only along i and j
            ai, aj = -edge[:, j], edge[:, i]
            p0 = ai * v0[:, i] + aj * v0[:, j]
            p1 = ai * v1[:, i] + aj * v1[:, j]
            p2 = ai * v2[:, i] + aj * v2[:, j]
            rad = np.abs(ai) * half[:, i] + np.abs(aj) * half[:, j]
            lo = np.minimum(np.minimum(p0, p1), p2)
            hi = np.maximum(np.maximum(p0, p1), p2)
            ok &= (lo <= rad) & (hi >= -rad)
    return ok


def _triangle_hits(probe: _Probe, pi: np.ndarray, tri: np.ndarray, tri_radius: np.ndarray) -> np.ndarray:
    x, y, z0 = probe.x[pi], probe.y[pi], probe.z0[pi]
    if probe.mode == MODE_BOX:
        half = np.stack([probe.half_x[pi], probe.half_y[pi], np.full(len(pi), probe.length * 0.5)], 1)
        half = half + tri_radius[:, None]
        centre = np.stack([x, y, z0 + probe.length * 0.5], 1)
        return box_triangle_overlap(centre, half, tri)
    reach = probe.radius[pi] + tri_radius
    return vertical_segment_triangle_d2(x, y, z0, probe.length, tri) <= reach * reach


def _segment_hits(probe: _Probe, pi: np.ndarray, seg: np.ndarray, seg_radius: np.ndarray) -> np.ndarray:
    """Capsule and sphere colliders (rare on the layers grass is tested against).

    The box probe is approximated: it must overlap the collider's bounding box, and a capsule
    of the box's wider half extent must touch the collider.
    """
    m = len(pi)
    p0 = np.stack([probe.x[pi], probe.y[pi], probe.z0[pi]], 1)
    d = np.zeros((m, 3))
    d[:, 2] = probe.length
    if probe.mode == MODE_BOX:
        wide = np.maximum(probe.half_x[pi], probe.half_y[pi])
        lo = seg.min(axis=1) - seg_radius[:, None]
        hi = seg.max(axis=1) + seg_radius[:, None]
        ok = (p0[:, 0] + probe.half_x[pi] >= lo[:, 0]) & (p0[:, 0] - probe.half_x[pi] <= hi[:, 0])
        ok &= (p0[:, 1] + probe.half_y[pi] >= lo[:, 1]) & (p0[:, 1] - probe.half_y[pi] <= hi[:, 1])
        ok &= (p0[:, 2] + probe.length >= lo[:, 2]) & (p0[:, 2] <= hi[:, 2])
    else:
        wide = probe.radius[pi]
        ok = np.ones(m, bool)
    reach = wide + seg_radius
    return ok & (segment_segment_d2(p0, d, seg[:, 0], seg[:, 1] - seg[:, 0]) <= reach * reach)


# ----------------------------------------------------------------------------- building
@dataclass(slots=True)
class Instance:
    """One placed mesh: world = rotation @ (scale * p_model) + position."""

    model: object  # nifcollision.CollisionModel
    rotation: np.ndarray
    position: np.ndarray
    scale: float
    owner: int


def layer_mask(layers) -> int:
    mask = 0
    for layer in layers:
        if 0 <= int(layer) < 64:
            mask |= 1 << int(layer)
    return mask


def build_cell_geometry(cell_x: int, cell_y: int, instances, layers, margin=MARGIN) -> CellGeometry:
    """Collect the bodies on ``layers`` that reach the cell (plus ``margin``), as NGIO's ``BuildCell``.

    ``margin`` is NGIO's MARGIN for the grass test; the sealed-space test (sealed.py) takes the
    bodies of a wider area, the same on every side or (west, east, south, north)."""
    origin = np.array([cell_x * CELL_SIZE, cell_y * CELL_SIZE, 0.0])
    w, e, s, n = (float(margin),) * 4 if np.isscalar(margin) else (float(m) for m in margin)
    x_lo, x_hi, y_lo, y_hi = -w, CELL_SIZE + e, -s, CELL_SIZE + n
    mask = layer_mask(layers)
    allowed = np.array([bool(mask >> i & 1) for i in range(256)])
    tris, tri_r, tri_o, segs, seg_r, seg_o = [], [], [], [], [], []
    planes, starts, sol_r, sol_o, sol_lo, sol_hi = [], [0], [], [], [], []

    def reaches(lo, hi):
        return lo[0] <= x_hi and hi[0] >= x_lo and lo[1] <= y_hi and hi[1] >= y_lo

    for inst in instances:
        m = inst.model
        if m is None or m.empty:
            continue
        rot = np.asarray(inst.rotation, np.float64)
        s = float(inst.scale)
        pos = np.asarray(inst.position, np.float64) - origin
        a = rot * s
        world_tris = None
        if len(m.triangles):
            keep = allowed[m.triangle_layer]
            if keep.any():
                world_tris = m.triangles.reshape(-1, 3).astype(np.float64) @ a.T + pos
                world_tris = world_tris.reshape(-1, 3, 3)
                t = world_tris[keep]
                r = m.triangle_radius[keep].astype(np.float64) * abs(s)
                pad = float(r.max())
                flat = t.reshape(-1, 3)
                if reaches(flat.min(0) - pad, flat.max(0) + pad):
                    tris.append(t)
                    tri_r.append(r)
                    tri_o.append(np.full(len(t), inst.owner, np.int64))
        if len(m.segments):
            keep = allowed[m.segment_layer]
            if keep.any():
                sg = (m.segments.reshape(-1, 3).astype(np.float64) @ a.T + pos).reshape(-1, 2, 3)[keep]
                r = m.segment_radius[keep].astype(np.float64) * abs(s)
                pad = float(r.max())
                flat = sg.reshape(-1, 3)
                if reaches(flat.min(0) - pad, flat.max(0) + pad):
                    segs.append(sg)
                    seg_r.append(r)
                    seg_o.append(np.full(len(sg), inst.owner, np.int64))
        if world_tris is not None:
            for pl, radius, layer, first, count in m.solids:
                if not allowed[layer] or len(pl) < 4 or not count or not s:
                    continue
                hull = world_tris[first : first + count].reshape(-1, 3)
                r = radius * abs(s)
                lo, hi = hull.min(0) - r, hull.max(0) + r
                if not reaches(lo, hi):
                    continue
                n = pl[:, :3] @ rot.T
                d = pl[:, 3] * s - n @ pos
                if s < 0:
                    n, d = -n, -d
                planes.append(np.column_stack([n, d]))
                starts.append(starts[-1] + len(pl))
                sol_r.append(r)
                sol_o.append(inst.owner)
                sol_lo.append(lo)
                sol_hi.append(hi)

    g = CellGeometry(cell_x, cell_y)
    if tris:
        g.triangles = np.concatenate(tris)
        g.triangle_radius = np.concatenate(tri_r)
        g.triangle_owner = np.concatenate(tri_o)
    if segs:
        g.segments = np.concatenate(segs)
        g.segment_radius = np.concatenate(seg_r)
        g.segment_owner = np.concatenate(seg_o)
    if sol_r:
        g.planes = np.concatenate(planes)
        g.solid_start = np.asarray(starts, np.int64)
        g.solid_radius = np.asarray(sol_r, np.float64)
        g.solid_owner = np.asarray(sol_o, np.int64)
        g.solid_min = np.stack(sol_lo)
        g.solid_max = np.stack(sol_hi)
    return g
