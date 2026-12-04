"""Grass sealed inside buildings and rocks: the sealed-space test (0.2.9.78; the wider grid,
0.2.9.80; the sky test, hidden grass, 0.2.9.81). Grass cache culling runs it at Medium, and
with the sky test at Strong (0.2.9.82).

The grass test (``collisiongrid``, No Grass In Objects' test) removes a blade when collision
touches it within 150 units above its base. Grass deep inside a hollow building or a big rock
touches nothing in that window and stays, just as grass under an overpass or a tree does.
What tells them apart is whether the spot is shut off from the outside: from under an overpass
you get out sideways, from under a tree straight up, from inside an inaccessible building or a
rock not at all.

The collision near a cell (on the culling's layers) and the land go into a grid of ``VOX``-unit
cubes, cell-local (the cell's south-west corner at the origin). The grid reaches ``margins``
(west, east, south, north) past the cell: ``NARROW`` (``SEAL_MARGIN`` on every side, ``GRID`` x
``GRID`` columns), or ``WIDE_MARGIN`` on the sides the culling widens:

- land: a cube wholly below the lowest of its column's four corner heights is solid;
- a triangle makes solid every cube its box test touches (``collisiongrid.box_triangle_overlap``,
  the cube grown by the triangle's radius), over the cubes of the triangle's box;
- a convex solid makes solid every cube whose centre is inside it (its faces are triangles too);
- a capsule or a sphere makes solid every cube whose centre is within its radius plus half the
  cube's diagonal.

Free cubes joined by faces form pockets. A pocket is open when it reaches the sky (a free cube
above the highest solid cube of its column) or a column without land. One that reaches only the
grid's sides is undecided: what is past them is not in the grid (a building or a rock wider than
the grid), so the culling tries it again in a grid widened on those sides (``sides``); any other
pocket is sealed. A blade is sealed (removed) when the cube just above its base (z + 1) is free
and in a sealed pocket, or solid with no open or undecided free cube beside it (east, west,
north, south or above) and no side of the grid there; it is undecided when its pocket, or a
pocket beside its solid cube, is. Gaps narrower than about a cube (seams between kit pieces)
seal; door-, window- and courtyard-sized openings let the pocket out.

Hidden grass (0.2.9.81). A pocket with any way out is open, even when the way out bends: up a
gap behind a wall, along an attic, out through a broken wall upstairs. Nobody outside can see
grass like that. With the test's ``sky`` directions (``sky_directions``), a blade the test
leaves (open or undecided) looks out along each direction from the centre of its cube, cube by
cube through the grid (``Grid.sky_out``), when a solid cube is above that cube in its column. A
line that leaves the grid through its top or a side gets out; one that meets a solid cube first
does not. A blade where fewer than ``SKY_MIN_RAYS`` get out is HIDDEN (removed). A blade whose
own cube is solid (in a wall's or a floor's cube) looks out of each free cube beside it, east,
west, north, south and above, whose pocket let it out, and is hidden only when it is hidden
from all of them: a blade against a wall with the outside beside it stays, as it does in the
sealed test. Whether a hole is meant to be there does not matter, only how much of the sky
the grass sees through it: grass just inside a doorway or right under a hole in a roof stays;
grass deeper inside, or with only a window to look out of, does not.

This is the reference. The Rust twin (seal.rs) decides the same blades: it fills a column only
when a pocket reaches it, and a line asks only the cubes it crosses (0.2.9.83), from the same
tests on the same cubes.

The land's heights at the grid's corners (``ground_lattice``) are grassgen.sample_land_v's. The
corners in a land cell are always at cell-local multiples of VOX, so the triangle sample_land_v
takes each from is the same in every land cell: it is worked out once (``_corner_pattern``),
and a land cell needs only the normals of those triangles (``land_planes``, made as
sample_land_v makes them) and each corner's height from them (0.2.9.83).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .collisiongrid import CELL_SIZE, CellGeometry, box_triangle_overlap, segment_segment_d2

VOX = 32.0
SEAL_MARGIN = 1024.0
# A widened side reaches over the whole neighbouring cell.
WIDE_MARGIN = 4096.0
NARROW = (SEAL_MARGIN,) * 4  # (west, east, south, north)
GRID = int((CELL_SIZE + 2 * SEAL_MARGIN) / VOX)  # columns per side of the narrow grid: 192
# A blade's answer: open (kept), sealed (removed), undecided (its pocket reaches only the
# grid's sides), hidden (removed: with the sky test, it sees almost none of the sky).
OPEN, SEALED, UNDECIDED, HIDDEN = 0, 1, 2, 3
# The sky test (0.2.9.81): this many directions over the sky; a covered blade where fewer than
# SKY_MIN_RAYS of them get out of the grid is hidden.
SKY_RAYS = 128
SKY_MIN_RAYS = 3
# The grid's sides an undecided pocket reaches, as bits.
WEST, EAST, SOUTH, NORTH = 1, 2, 4, 8
# Cubes per column at most (16,384 units); above them the grid is open sky.
MAX_LAYERS = 512
# Half a cube's diagonal: 16 * sqrt(3).
HALF_DIAGONAL = 27.712812921102035
# (triangle, cube) pairs box-tested at once
PAIR_CHUNK = 1_000_000


def dims(margins=NARROW) -> tuple[int, int]:
    """Columns along x and y of the grid that reaches ``margins`` (west, east, south, north,
    each a multiple of VOX) past the cell."""
    w, e, s, n = (float(m) for m in margins)
    if min(w, e, s, n) < 0 or any(m % VOX for m in (w, e, s, n)):
        raise ValueError(f'grid margins {margins}: not multiples of {VOX:g} from 0')
    return int((CELL_SIZE + w + e) / VOX), int((CELL_SIZE + s + n) / VOX)


def sky_directions(n: int = SKY_RAYS) -> np.ndarray:
    """``n`` (a power of two) directions over the upper half of the sky, (n, 3) unit vectors with
    z > 0, spread by cosine (as much light falls on the ground from each): a golden-angle spiral on
    the unit disc lifted to the half sphere. They come in bit-reversed order, so that high and
    low ones alternate and a blade that sees the sky finds it after a few."""
    if n < 1 or n & (n - 1):
        raise ValueError(f'the sky test needs a power of two of directions, not {n}')
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    th = i * (np.pi * (3.0 - np.sqrt(5.0)))
    d = np.column_stack([r * np.cos(th), r * np.sin(th), np.sqrt(1.0 - r * r)])
    bits = n.bit_length() - 1
    order = [int(f'{k:0{bits}b}'[::-1], 2) if bits else 0 for k in range(n)]
    return np.ascontiguousarray(d[order])


def lattice_offsets(margins=NARROW) -> list[tuple[int, int]]:
    """The cell offsets (dx, dy) whose land the lattice of a grid with ``margins`` reads."""
    w, e, s, n = (float(m) for m in margins)
    xs = range(int(np.floor(-w / CELL_SIZE)), int(np.floor((CELL_SIZE + e) / CELL_SIZE)) + 1)
    ys = range(int(np.floor(-s / CELL_SIZE)), int(np.floor((CELL_SIZE + n) / CELL_SIZE)) + 1)
    return [(dx, dy) for dx in xs for dy in ys]


# grid corners along each side of a land cell (VOX steps from its south-west corner)
CORNERS = int(CELL_SIZE / VOX)
_PATTERN: dict = {}


@dataclass(slots=True)
class LandSurface:
    """A land cell's heights (grassgen.land_heights, 33 x 33 float32) and, once a lattice has
    needed them, the normals of its corner triangles (``land_planes``): what the culling's
    workers keep of a LAND between cells."""

    heights: np.ndarray
    planes: np.ndarray | None = None


def _corner_pattern() -> dict:
    """What grassgen.sample_land_v picks for each grid corner of a land cell, the corner [a, b] at
    cell-local x = a * VOX, y = b * VOX (a, b < CORNERS), worked out with its own steps: 'tri',
    the triangles the corners use (rows and columns of their vertices a, b and c in the land's
    33 x 33 heights, one row each); per corner, (CORNERS, CORNERS) arrays of its triangle
    ('inv', a row of 'tri'), its vertex a ('ar', 'ac') and its offset from that vertex ('dx',
    'dy')."""
    got = _PATTERN.get('corners')
    if got is not None:
        return got
    from .grassgen import QUAD_VERTS, _cell_index_v

    side = np.arange(CORNERS) * VOX
    lx, ly = np.repeat(side, CORNERS), np.tile(side, CORNERS)
    qx, qy = _cell_index_v(lx, 2048), _cell_index_v(ly, 2048)
    ux, uy = lx - qx * 2048, ly - qy * 2048
    ix, iy = _cell_index_v(ux, 128), _cell_index_v(uy, 128)
    px, py = ux - ix * 128, uy - iy * 128
    v = iy * QUAD_VERTS + ix
    even = ((ix + iy) & 1) == 0
    o0 = np.where(even, np.where(px <= py, v + 17, v + 1), np.where(px + py > 128.0, v + 18, v))
    o1 = np.where(even, v, v + 1)
    o2 = np.where(even, v + 18, v + 17)
    (ac, bc, cc) = (o % QUAD_VERTS + 16 * qx for o in (o0, o1, o2))
    (ar, br, cr) = (o // QUAD_VERTS + 16 * qy for o in (o0, o1, o2))
    tri, inv = np.unique(np.stack([ar, ac, br, bc, cr, cc], 1), axis=0, return_inverse=True)
    shape = (CORNERS, CORNERS)
    got = _PATTERN['corners'] = {
        'tri': tri,
        'inv': inv.reshape(shape),
        'ar': ar.reshape(shape),
        'ac': ac.reshape(shape),
        'dx': (lx - ac * 128.0).reshape(shape),
        'dy': (ly - ar * 128.0).reshape(shape),
    }
    return got


def land_planes(heights: np.ndarray) -> np.ndarray:
    """The unit normal (T x 3, float64) of each corner triangle (``_corner_pattern``'s 'tri') of a
    land cell with ``heights``, made as grassgen.sample_land_v makes it: the cross product of
    two edges from vertex a, turned upward, divided by its length."""
    from .grassgen import _batched_norm

    t = _corner_pattern()['tri']
    ar, ac, br, bc, cr, cc = (t[:, k] for k in range(6))
    H = heights
    a0, a1 = ac * 128.0, ar * 128.0
    a2 = H[ar, ac].astype(np.float64)
    u0, u1, u2 = bc * 128.0 - a0, br * 128.0 - a1, H[br, bc].astype(np.float64) - a2
    v0, v1, v2 = cc * 128.0 - a0, cr * 128.0 - a1, H[cr, cc].astype(np.float64) - a2
    n = np.stack([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0], axis=1)
    n = np.where((n[:, 2] < 0)[:, None], -n, n)
    length = _batched_norm(n)
    return n / np.where(length == 0, 1.0, length)[:, None]


def ground_lattice(cell_x: int, cell_y: int, lands, margins=NARROW) -> np.ndarray:
    """Land heights at the grid's column corners, (nx + 1, ny + 1) float64 (``dims``): [i, j] at
    cell-local x = -west + i * VOX, y = -south + j * VOX. ``lands`` maps a cell offset (dx, dy)
    to its land: a ``LandSurface`` (its planes are made here once and kept) or a
    ``grassgen.Land``, or None; a corner takes the height of the cell it falls in (the one to its
    north-east on a border), grassgen.sample_land_v's, NaN where that cell has no land."""
    nx, ny = dims(margins)
    out = np.full((nx + 1, ny + 1), np.nan)
    # cell-local corner positions, and the land cell (offset) each falls in
    xs = -float(margins[0]) + np.arange(nx + 1) * VOX
    ys = -float(margins[2]) + np.arange(ny + 1) * VOX
    cxs = np.floor(xs / CELL_SIZE).astype(np.int64)
    cys = np.floor(ys / CELL_SIZE).astype(np.int64)
    p = _corner_pattern()
    for (dx, dy), land in lands.items():
        if land is None:
            continue
        ii = np.flatnonzero(cxs == dx)
        jj = np.flatnonzero(cys == dy)
        if not len(ii) or not len(jj):
            continue
        planes = getattr(land, 'planes', None)
        if planes is None:
            planes = land_planes(land.heights)
            if isinstance(land, LandSurface):
                land.planes = planes
        # the corners' places in the land cell: whole VOX steps from its south-west corner
        a0, b0 = int((xs[ii[0]] - dx * CELL_SIZE) / VOX), int((ys[jj[0]] - dy * CELL_SIZE) / VOX)
        ra, rb = slice(a0, a0 + len(ii)), slice(b0, b0 + len(jj))
        inv = p['inv'][ra, rb].ravel()
        a2 = land.heights[p['ar'][ra, rb].ravel(), p['ac'][ra, rb].ravel()].astype(np.float64)
        n = planes[inv]
        z = a2 - (n[:, 0] * p['dx'][ra, rb].ravel() + n[:, 1] * p['dy'][ra, rb].ravel()) / n[:, 2]
        out[ii[0] : ii[-1] + 1, jj[0] : jj[-1] + 1] = z.reshape(len(ii), len(jj))
    return out


class Grid:
    """The solid cubes of a cell's grid and its free runs (``runs``), with whether each is open
    and the sides an undecided one's pocket reaches (``sides``, 0 for open and sealed ones)."""

    def __init__(self, geometry: CellGeometry, ground: np.ndarray, points_z: np.ndarray, margins=NARROW):
        self.margins = tuple(float(m) for m in margins)
        self.nx, self.ny = nx, ny = dims(self.margins)
        g = np.asarray(ground, np.float64)
        if g.shape != (nx + 1, ny + 1):
            raise ValueError(f'ground lattice of shape {g.shape}, not {(nx + 1, ny + 1)}')
        # each column's land: the lowest of its four corners (NaN: no land)
        col = np.minimum(np.minimum(g[:-1, :-1], g[1:, :-1]), np.minimum(g[:-1, 1:], g[1:, 1:]))
        self.has_land = np.isfinite(col)
        self.z0 = bottom(col, points_z)
        self.nz = layers(self.z0, col, points_z, geometry)
        nz, z0 = self.nz, self.z0
        solid = np.zeros((nx, ny, nz), bool)
        kg = np.zeros((nx, ny), np.int64)
        kg[self.has_land] = np.clip(np.floor((col[self.has_land] - z0) / VOX), 0, nz).astype(np.int64)
        solid |= np.arange(nz)[None, None, :] < kg[:, :, None]
        origin = np.array([-self.margins[0], -self.margins[2], z0])
        _fill_triangles(solid, geometry, origin)
        _fill_solids(solid, geometry, origin)
        _fill_segments(solid, geometry, origin)
        self.solid = solid
        self._runs()

    def _runs(self) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        free = ~self.solid.reshape(nx * ny, nz)
        edge = np.diff(np.pad(free, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        col, start = np.nonzero(edge == 1)
        _c, end = np.nonzero(edge == -1)
        self.col, self.start, self.end = col, start, end
        span = nz + 2
        self.kstart = col * span + start
        kend = col * span + end
        n = len(col)
        # runs of neighbouring columns (east: i + 1, north: j + 1) that share a free cube
        a_parts, b_parts = [], []
        i, j = col // ny, col % ny
        for step, ok in ((ny, i < nx - 1), (1, j < ny - 1)):
            r = np.flatnonzero(ok)
            other = col[r] + step
            lo = np.searchsorted(kend, other * span + start[r], 'right')
            hi = np.searchsorted(self.kstart, other * span + end[r], 'left')
            cnt = np.maximum(hi - lo, 0)
            a_parts.append(np.repeat(r, cnt))
            b_parts.append(np.repeat(lo, cnt) + np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        a = np.concatenate(a_parts)
        b = np.concatenate(b_parts)
        root = _components(n, a, b)
        source = end == nz  # the sky: everything above the column's highest solid cube
        source |= ~self.has_land.reshape(-1)[col]
        open_root = np.zeros(n, bool)
        open_root[root[source]] = True
        self.open = open_root[root]
        # the grid's sides each pocket reaches
        side = (
            np.where(i == 0, WEST, 0)
            | np.where(i == nx - 1, EAST, 0)
            | np.where(j == 0, SOUTH, 0)
            | np.where(j == ny - 1, NORTH, 0)
        ).astype(np.uint8)
        side_root = np.zeros(n, np.uint8)
        np.bitwise_or.at(side_root, root, side)
        self.sides = np.where(self.open, 0, side_root[root]).astype(np.uint8)

    def run_at(self, i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        """The free run holding cube (i, j, k), -1 where the cube is solid (all in the grid)."""
        c = i * self.ny + j
        span = self.nz + 2
        r = np.searchsorted(self.kstart, c * span + k, 'right') - 1
        ok = r >= 0
        rr = np.where(ok, r, 0)
        ok &= (self.col[rr] == c) & (self.end[rr] > k)
        return np.where(ok, r, -1)

    def states(self, points: np.ndarray, origin: np.ndarray, sky: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        """Per point: OPEN, SEALED, UNDECIDED or (with ``sky``, the sky test's directions)
        HIDDEN (uint8); and the sides the undecided points' pockets reach (bits). A point outside
        the grid is open."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.zeros(len(p), np.uint8)
        if not len(p):
            return out, 0
        nx, ny, nz = self.nx, self.ny, self.nz
        lx = p[:, 0] - origin[0]
        ly = p[:, 1] - origin[1]
        i = np.floor((lx + self.margins[0]) / VOX)
        j = np.floor((ly + self.margins[2]) / VOX)
        k = np.floor((p[:, 2] + 1.0 - self.z0) / VOX)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (k >= 0) & (k < nz)
        idx = np.flatnonzero(ok)
        if not len(idx):
            return out, 0
        i, j, k = i[idx].astype(np.int64), j[idx].astype(np.int64), k[idx].astype(np.int64)
        # the sides each in-grid point's pocket reaches, when it is undecided
        psides = np.zeros(len(idx), np.uint8)
        r = self.run_at(i, j, k)
        free = r >= 0
        rf = r[free]
        out[idx[free]] = np.where(self.open[rf], OPEN, np.where(self.sides[rf] != 0, UNDECIDED, SEALED))
        psides[free] = self.sides[rf]
        s = np.flatnonzero(~free)
        if len(s):
            near_open = np.zeros(len(s), bool)
            near_sides = np.zeros(len(s), np.uint8)
            for di, dj, dk, bit in (
                (1, 0, 0, EAST),
                (-1, 0, 0, WEST),
                (0, 1, 0, NORTH),
                (0, -1, 0, SOUTH),
                (0, 0, 1, 0),
            ):
                ni, nj, nk = i[s] + di, j[s] + dj, k[s] + dk
                past = (ni < 0) | (ni >= nx) | (nj < 0) | (nj >= ny)  # a side of the grid
                near_sides[past] |= bit
                near_open |= ~past & (nk >= nz)  # above the grid: the sky
                q = np.flatnonzero(~past & (nk < nz))
                rq = self.run_at(ni[q], nj[q], nk[q])
                has = rq >= 0
                near_open[q[has]] |= self.open[rq[has]]
                near_sides[q[has]] |= self.sides[rq[has]]
            st = np.where(near_open, OPEN, np.where(near_sides != 0, UNDECIDED, SEALED)).astype(np.uint8)
            out[idx[s]] = st
            psides[s] = np.where(st == UNDECIDED, near_sides, 0)
        if sky is not None:
            self._hide(out, idx, i, j, k, r, sky)
        sides = int(np.bitwise_or.reduce(psides[out[idx] == UNDECIDED], initial=0))
        return out, sides

    def _hide(self, out, idx, i, j, k, r, sky) -> None:
        """The sky test: of the in-grid points ``idx`` (cubes i, j, k; their free run r, -1 where
        the cube is solid), the open and undecided ones become HIDDEN when they are hidden from
        every cube they look out of. A point in a free cube looks out of its own; one in a solid
        cube out of each of its neighbours east, west, north and south and above that let it out
        (a free cube of the grid in an open or undecided pocket), and a side of the grid or the
        sky above it there keeps it. A point is hidden from a cube with something solid above it
        (its run ends below the top of the grid) from which fewer than SKY_MIN_RAYS of ``sky``
        get out of the grid."""
        nx, ny, nz = self.nx, self.ny, self.nz
        cand = np.flatnonzero((out[idx] == OPEN) | (out[idx] == UNDECIDED))
        if not len(cand):
            return
        ci, cj, ck, rc = i[cand], j[cand], k[cand], r[cand]
        kept = np.zeros(len(cand), bool)
        seen = np.zeros(len(cand), bool)  # a way out was found (each candidate has one)
        own = np.flatnonzero(rc >= 0)
        who, at, runs = [own], [np.stack([ci[own], cj[own], ck[own]], 1)], [rc[own]]
        s = np.flatnonzero(rc < 0)
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)):
            if not len(s):
                break
            ni, nj, nk = ci[s] + di, cj[s] + dj, ck[s] + dk
            past = (ni < 0) | (ni >= nx) | (nj < 0) | (nj >= ny) | (nk >= nz)  # a side, the sky
            kept[s[past]] = True
            q = np.flatnonzero(~past)
            rq = self.run_at(ni[q], nj[q], nk[q])
            has = rq >= 0
            has[has] = self.open[rq[has]] | (self.sides[rq[has]] != 0)
            q, rq = q[has], rq[has]
            who.append(s[q])
            at.append(np.stack([ni[q], nj[q], nk[q]], 1))
            runs.append(rq)
            seen[s[past]] = True
        who, at, runs = np.concatenate(who), np.concatenate(at), np.concatenate(runs)
        seen[who] = True
        covered = self.end[runs] < nz  # something solid above the cube
        kept[who[~covered]] = True
        who, at = who[covered], at[covered]
        if len(who):
            cubes, inv = np.unique(at, axis=0, return_inverse=True)
            got = self.sky_out(cubes, sky)
            kept[who[got[inv.reshape(-1)] >= SKY_MIN_RAYS]] = True
        out[idx[cand[seen & ~kept]]] = HIDDEN

    def sky_out(self, cubes: np.ndarray, sky: np.ndarray) -> np.ndarray:
        """For each free cube of ``cubes`` (S x 3: i, j, k), how many of the directions ``sky``
        leave the grid, through its top or a side, before they meet a solid cube. Each line
        starts at the cube's centre and goes on cube by cube: to the next cube along x, y or z,
        whichever face it reaches first (on a tie x before y, y before z)."""
        cubes = np.asarray(cubes, np.int64).reshape(-1, 3)
        d = np.asarray(sky, np.float64).reshape(-1, 3)
        S, R = len(cubes), len(d)
        if not S:
            return np.zeros(0, np.int64)
        nx, ny, nz = self.nx, self.ny, self.nz
        ci = np.repeat(cubes[:, 0], R)
        cj = np.repeat(cubes[:, 1], R)
        ck = np.repeat(cubes[:, 2], R)
        dd = np.tile(d, (S, 1))
        with np.errstate(divide='ignore'):
            delta = 1.0 / np.abs(dd)  # cubes per unit of the line's length; inf along 0
        tm = 0.5 * delta  # how far along the line the next face of each axis is
        step = np.where(dd > 0, 1, -1).astype(np.int64)
        alive = np.ones(S * R, bool)
        gone = np.zeros(S * R, bool)
        while True:
            a = np.flatnonzero(alive)
            if not len(a):
                break
            tx, ty, tz = tm[a, 0], tm[a, 1], tm[a, 2]
            ax = np.where((tx <= ty) & (tx <= tz), 0, np.where(ty <= tz, 1, 2))
            for axis, cube in ((0, ci), (1, cj), (2, ck)):
                m = a[ax == axis]
                cube[m] += step[m, axis]
                tm[m, axis] += delta[m, axis]
            out = (ci[a] < 0) | (ci[a] >= nx) | (cj[a] < 0) | (cj[a] >= ny) | (ck[a] >= nz)
            gone[a[out]] = True
            alive[a[out]] = False
            rest = a[~out]
            under = ck[rest] < 0  # (below the grid: under the land; not for lines going up)
            alive[rest[under]] = False
            rest = rest[~under]
            alive[rest[self.solid[ci[rest], cj[rest], ck[rest]]]] = False
        return gone.reshape(S, R).sum(1)


def bottom(col_land: np.ndarray, points_z: np.ndarray) -> float:
    """The grid's lowest z: a cube below the lowest land and the lowest blade, on a VOX step."""
    pz = points_z[np.isfinite(points_z)]
    lows = [float(pz.min())] if len(pz) else []
    land = col_land[np.isfinite(col_land)]
    if len(land):
        lows.append(float(land.min()))
    low = min(lows) if lows else 0.0
    return float(np.floor((low - VOX) / VOX) * VOX)


def layers(z0: float, col_land: np.ndarray, points_z: np.ndarray, geometry: CellGeometry) -> int:
    """Cubes per column: up to a free one above the highest land, blade or body, at most MAX_LAYERS."""
    highs = [z0]
    pz = points_z[np.isfinite(points_z)]
    if len(pz):
        highs.append(float(pz.max()))
    land = col_land[np.isfinite(col_land)]
    if len(land):
        highs.append(float(land.max()))
    for v in (
        geometry.triangles[:, :, 2].max(axis=1) + geometry.triangle_radius if len(geometry.triangles) else None,
        geometry.segments[:, :, 2].max(axis=1) + geometry.segment_radius if len(geometry.segments) else None,
        geometry.solid_max[:, 2] if len(geometry.solid_radius) else None,
    ):
        if v is not None:
            v = v[np.isfinite(v)]
            if len(v):
                highs.append(float(v.max()))
    top = max(highs)
    return int(min(np.floor((top - z0) / VOX) + 2, MAX_LAYERS))


def _cube_boxes(lo_world: np.ndarray, hi_world: np.ndarray, origin: np.ndarray, size: tuple[int, int, int]):
    """The cube index boxes (lo, hi inclusive, clipped) of world boxes, and which reach the grid."""
    lo = np.floor((lo_world - origin) / VOX)
    hi = np.floor((hi_world - origin) / VOX)
    dims = np.array(size, np.float64)
    ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1) & (hi >= 0).all(1) & (lo <= dims - 1).all(1)
    lo = np.clip(lo, 0, dims - 1).astype(np.int64)
    hi = np.clip(hi, 0, dims - 1).astype(np.int64)
    return lo, hi, ok


def _expand(lo: np.ndarray, hi: np.ndarray):
    """Every cube of each index box: (box index, i, j, k) arrays."""
    ext = hi - lo + 1
    cnt = ext[:, 0] * ext[:, 1] * ext[:, 2]
    rep = np.repeat(np.arange(len(lo)), cnt)
    k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    e = ext[rep]
    ci = lo[rep, 0] + k // (e[:, 1] * e[:, 2])
    cj = lo[rep, 1] + (k // e[:, 2]) % e[:, 1]
    ck = lo[rep, 2] + k % e[:, 2]
    return rep, ci, cj, ck


def _centres(ci, cj, ck, origin):
    return np.stack([origin[0] + (ci + 0.5) * VOX, origin[1] + (cj + 0.5) * VOX, origin[2] + (ck + 0.5) * VOX], 1)


def _fill_triangles(solid: np.ndarray, geometry: CellGeometry, origin: np.ndarray) -> None:
    T = geometry.triangles
    if not len(T):
        return
    r = geometry.triangle_radius
    lo, hi, ok = _cube_boxes(T.min(axis=1) - r[:, None], T.max(axis=1) + r[:, None], origin, solid.shape)
    tri = np.flatnonzero(ok)
    if not len(tri):
        return
    ext = hi[tri] - lo[tri] + 1
    cnt = ext[:, 0] * ext[:, 1] * ext[:, 2]
    ends = np.cumsum(cnt)
    start = 0
    while start < len(tri):
        base = ends[start - 1] if start else 0
        stop = max(int(np.searchsorted(ends, base + PAIR_CHUNK, 'right')), start + 1)
        part = tri[start:stop]
        rep, ci, cj, ck = _expand(lo[part], hi[part])
        t = part[rep]
        half = np.full((len(t), 3), VOX / 2) + r[t][:, None]
        hit = box_triangle_overlap(_centres(ci, cj, ck, origin), half, T[t])
        solid[ci[hit], cj[hit], ck[hit]] = True
        start = stop


def _fill_solids(solid: np.ndarray, geometry: CellGeometry, origin: np.ndarray) -> None:
    n = len(geometry.solid_radius)
    if not n:
        return
    lo, hi, ok = _cube_boxes(geometry.solid_min, geometry.solid_max, origin, solid.shape)
    for s in np.flatnonzero(ok):
        pl = geometry.planes[geometry.solid_start[s] : geometry.solid_start[s + 1]]
        _rep, ci, cj, ck = _expand(lo[s : s + 1], hi[s : s + 1])
        c = _centres(ci, cj, ck, origin)
        v = pl[:, 0][:, None] * c[:, 0] + pl[:, 1][:, None] * c[:, 1] + pl[:, 2][:, None] * c[:, 2] + pl[:, 3][:, None]
        inside = v.max(axis=0) <= geometry.solid_radius[s]
        solid[ci[inside], cj[inside], ck[inside]] = True


def _fill_segments(solid: np.ndarray, geometry: CellGeometry, origin: np.ndarray) -> None:
    S = geometry.segments
    if not len(S):
        return
    r = geometry.segment_radius
    lo, hi, ok = _cube_boxes(
        np.minimum(S[:, 0], S[:, 1]) - r[:, None], np.maximum(S[:, 0], S[:, 1]) + r[:, None], origin, solid.shape
    )
    for s in np.flatnonzero(ok):
        _rep, ci, cj, ck = _expand(lo[s : s + 1], hi[s : s + 1])
        c = _centres(ci, cj, ck, origin)
        m = len(c)
        a = np.broadcast_to(S[s, 0], (m, 3))
        d = np.broadcast_to(S[s, 1] - S[s, 0], (m, 3))
        d2 = segment_segment_d2(c, np.zeros((m, 3)), a, d)
        reach = r[s] + HALF_DIAGONAL
        hit = d2 <= reach * reach
        solid[ci[hit], cj[hit], ck[hit]] = True


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest member of each run's component, given the joined pairs (a, b)."""
    parent = np.arange(n)
    if not len(a):
        return parent
    while True:
        while True:  # every entry points at its root
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
        ra, rb = parent[a], parent[b]
        differ = ra != rb
        if not differ.any():
            return parent
        ra, rb = ra[differ], rb[differ]
        low = np.minimum(ra, rb)
        np.minimum.at(parent, ra, low)
        np.minimum.at(parent, rb, low)


def seal(
    geometry: CellGeometry, ground: np.ndarray, points: np.ndarray, margins=NARROW, sky: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """The answer for each of ``points`` (world, N x 3) in the grid of the cell that reaches
    ``margins`` past it: (OPEN, SEALED, UNDECIDED or, with ``sky`` (the sky test's directions,
    ``sky_directions()``), HIDDEN per point, uint8; info with the sides the undecided points'
    pockets reach). ``geometry`` is ``build_cell_geometry(..., margin=margins)``; ``ground`` is
    ``ground_lattice(..., margins)``."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(pts):
        return np.zeros(0, np.uint8), {'layers': 0, 'runs': 0, 'sides': 0, 'hidden': 0}
    grid = Grid(geometry, ground, pts[:, 2], margins)
    out, sides = grid.states(pts, geometry.origin, sky)
    return out, {'layers': grid.nz, 'runs': len(grid.col), 'sides': sides, 'hidden': int((out == HIDDEN).sum())}
