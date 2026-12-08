"""The sealed-space test: sealed.py, its Rust twin (seal.rs) and the culling with it
(its places in the cull report with their teleports; the grid widened where a space
reaches its side; the sky test, hidden grass, the undecided places and places named
after the collision above them; the same answers with less work, and the test's parts
timed).

Grass deep inside a hollow building or a rock touches no collision within the grass test's 150
units, like grass under an overpass or a tree. The sealed-space test removes it only where the
space around it has no way out: closed buildings (thin shells, thick walls, kit pieces with
narrow seams), rocks, floors high above the grass. Doorways, windows, open roofs, porches,
overpasses and trees let the grass stay. Everything here is synthetic.
"""

from __future__ import annotations

import json
import struct
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import test_grasscull as TC

from fo4grasslod import collisiongrid as cg
from fo4grasslod import grasscull as gc
from fo4grasslod import grassgen, nifcollision, rust, sealed
from fo4grasslod.materials import staged_path

# columns per side of the narrow grid: 192
_GRID = int((cg.CELL_SIZE + 2 * sealed.SEAL_MARGIN) / sealed.VOX)

C = 2048.0  # the scenes stand in the middle of cell (0, 0)


# ----------------------------------------------------------------------------- scene builders
def quad(a, b, c, d):
    return [np.array([a, b, c], float), np.array([a, c, d], float)]


def box_faces(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return (
        quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
        + quad((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0))
        + quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
        + quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
        + quad((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))
        + quad((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))
    )


def box_planes(lo, hi):
    return np.array(
        [
            [1, 0, 0, -hi[0]],
            [-1, 0, 0, lo[0]],
            [0, 1, 0, -hi[1]],
            [0, -1, 0, lo[1]],
            [0, 0, 1, -hi[2]],
            [0, 0, -1, lo[2]],
        ],
        float,
    )


def wall_x(x0, x1, y, zb, zt, holes=()):
    """A wall surface along x at y with rectangular holes (hx0, hx1, hz0, hz1)."""
    xs = sorted({x0, x1, *[h[0] for h in holes], *[h[1] for h in holes]})
    zs = sorted({zb, zt, *[h[2] for h in holes], *[h[3] for h in holes]})
    out = []
    for i in range(len(xs) - 1):
        for j in range(len(zs) - 1):
            cx, cz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
            if not any(h[0] <= cx <= h[1] and h[2] <= cz <= h[3] for h in holes):
                out += quad((xs[i], y, zs[j]), (xs[i + 1], y, zs[j]), (xs[i + 1], y, zs[j + 1]), (xs[i], y, zs[j + 1]))
    return out


def shell(cx=C, cy=C, sx=1200, sy=900, zb=-20, zt=600, roof=True, holes=()):
    """Walls (single surfaces) around a sx x sy footprint from zb to zt, holes in the south wall."""
    x0, x1, y0, y1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
    out = wall_x(x0, x1, y0, zb, zt, holes) + wall_x(x0, x1, y1, zb, zt)
    out += quad((x0, y0, zb), (x0, y1, zb), (x0, y1, zt), (x0, y0, zt))
    out += quad((x1, y0, zb), (x1, y1, zb), (x1, y1, zt), (x1, y0, zt))
    if roof:
        out += quad((x0, y0, zt), (x1, y0, zt), (x1, y1, zt), (x0, y1, zt))
    return out


def rock(cx, cy, cz, rx, ry, rz, level=2):
    """A closed ellipsoid mesh (an icosphere)."""
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t)]
    v += [(t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6)]
    f += [(7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10)]
    f += [(8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        nf, cache = [], {}

        def mid(a, b, cache=cache):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return list(np.array(v)[np.array(f)] * np.array([rx, ry, rz]) + np.array([cx, cy, cz]))


class Scene:
    """Collision of cell (0, 0) built by hand: surfaces, convex boxes (solids) and capsules."""

    def __init__(self, ground=lambda x, y: np.zeros_like(x)):
        self.tris: list = []
        self.boxes: list = []
        self.caps: list = []
        self.ground = ground

    def solid(self, lo, hi):
        self.boxes.append((np.array(lo, float), np.array(hi, float)))
        return self

    def geometry(self) -> cg.CellGeometry:
        g = cg.CellGeometry(0, 0)
        tris = list(self.tris)
        firsts = []
        for lo, hi in self.boxes:
            firsts.append(len(tris))
            tris += box_faces(lo, hi)
        if tris:
            g.triangles = np.array(tris, float).reshape(-1, 3, 3)
            g.triangle_radius = np.zeros(len(g.triangles))
            g.triangle_owner = np.zeros(len(g.triangles), np.int64)
        if self.caps:
            g.segments = np.array([[a, b] for a, b, _r in self.caps], float)
            g.segment_radius = np.array([r for _a, _b, r in self.caps], float)
            g.segment_owner = np.zeros(len(self.caps), np.int64)
        if self.boxes:
            g.planes = np.concatenate([box_planes(lo, hi) for lo, hi in self.boxes])
            g.solid_start = np.arange(len(self.boxes) + 1, dtype=np.int64) * 6
            g.solid_radius = np.zeros(len(self.boxes))
            g.solid_owner = np.zeros(len(self.boxes), np.int64)
            g.solid_min = np.array([lo for lo, _hi in self.boxes])
            g.solid_max = np.array([hi for _lo, hi in self.boxes])
        return g

    def lattice(self, margins=sealed.NARROW) -> np.ndarray:
        nx, ny = sealed.dims(margins)
        x, y = np.meshgrid(
            -margins[0] + np.arange(nx + 1) * sealed.VOX, -margins[2] + np.arange(ny + 1) * sealed.VOX, indexing='ij'
        )
        return np.asarray(self.ground(x, y), float)

    def model(self, shift=(0.0, 0.0, 0.0)) -> nifcollision.CollisionModel:
        """The scene as one collision model (layer 1), moved by -shift."""
        g = self.geometry()
        m = nifcollision.CollisionModel()
        s = np.asarray(shift, float)
        m.triangles = (g.triangles - s).astype(np.float32)
        m.triangle_radius = np.zeros(len(m.triangles), np.float32)
        m.triangle_layer = np.ones(len(m.triangles), np.uint8)
        if self.caps:
            m.segments = (g.segments - s).astype(np.float32)
            m.segment_radius = g.segment_radius.astype(np.float32)
            m.segment_layer = np.ones(len(self.caps), np.uint8)
        first = len(self.tris)
        for k, (lo, hi) in enumerate(self.boxes):
            m.solids.append((box_planes(lo - s, hi - s), 0.0, 1, first + 12 * k, 12))
        return m


def blades(scene: Scene, x0, x1, y0, y1, step=32.0):
    xs = np.arange(x0 + step / 2, x1, step)
    ys = np.arange(y0 + step / 2, y1, step)
    x, y = (a.ravel() for a in np.meshgrid(xs, ys, indexing='ij'))
    return np.stack([x, y, scene.ground(x, y)], 1)


def answers(scene: Scene, pts, margins=sealed.NARROW, sky=None) -> tuple[np.ndarray, dict]:
    got, info = sealed.seal(scene.geometry(), scene.lattice(margins), pts, margins, sky=sky)
    assert info['layers'] > 0 and got.dtype == np.uint8
    return got, info


def shut(scene: Scene, pts, margins=sealed.NARROW) -> np.ndarray:
    return answers(scene, pts, margins)[0] == sealed.SEALED


def widened(*sides) -> tuple:
    """The grid's margins with ``sides`` (sealed.WEST, ...) widened."""
    bits = (sealed.WEST, sealed.EAST, sealed.SOUTH, sealed.NORTH)
    return tuple(sealed.WIDE_MARGIN if b in sides else sealed.SEAL_MARGIN for b in bits)


def inside(pts, x0, x1, y0, y1):
    return (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)


SKY = sealed.sky_directions()


def bent(cx=C, cy=C, sx=1200, sy=900):
    """A hall whose only way out bends: a ceiling at 400 with a 64-unit shaft at its north-east
    corner, and above it an attic with a window at the west end of its south wall."""
    x0, x1, y0, y1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
    out = shell(cx, cy, sx, sy, zt=600, holes=((x0 + 40, x0 + 200, 450, 550),))
    out += quad((x0, y0, 400), (x1 - 64, y0, 400), (x1 - 64, y1, 400), (x0, y1, 400))
    out += quad((x1 - 64, y0, 400), (x1, y0, 400), (x1, y1 - 64, 400), (x1 - 64, y1 - 64, 400))
    return out


# ----------------------------------------------------------------------------- the reference
def test_inside_a_closed_building_is_sealed_and_outside_is_not():
    s = Scene()
    s.tris = shell()
    pts = blades(s, C - 1000, C + 1000, C - 800, C + 800)
    got = shut(s, pts)
    within = inside(pts, C - 600 + 32, C + 600 - 32, C - 450 + 32, C + 450 - 32)
    near_walls = inside(pts, C - 600 - 1, C + 600 + 1, C - 450 - 1, C + 450 + 1) & ~within
    assert got[within].all()
    assert not got[~within & ~near_walls].any()


def test_a_doorway_a_window_or_no_roof_lets_the_pocket_out():
    for kind, tris in (
        ('doorway', shell(holes=((C - 64, C + 64, -20, 224),))),
        ('window', shell(holes=((C - 48, C + 48, 120, 216),))),
        ('courtyard', shell(roof=False)),
    ):
        s = Scene()
        s.tris = tris
        assert not shut(s, blades(s, C - 1000, C + 1000, C - 800, C + 800)).any(), kind


def test_thick_walls_kit_seams_and_a_raised_floor_seal():
    x0, x1, y0, y1 = C - 600, C + 600, C - 450, C + 450
    thick = Scene()
    for lo, hi in (
        ((x0, y0, -20), (x1, y0 + 32, 600)),
        ((x0, y1 - 32, -20), (x1, y1, 600)),
        ((x0, y0, -20), (x0 + 32, y1, 600)),
        ((x1 - 32, y0, -20), (x1, y1, 600)),
        ((x0, y0, 600), (x1, y1, 632)),
    ):
        thick.solid(lo, hi)
    kit = Scene()
    gap = 6  # narrower than a cube: sealed
    for lo, hi in (
        ((x0 + gap, y0, -20), (x1 - gap, y0 + 8, 600 - gap)),
        ((x0 + gap, y1 - 8, -20), (x1 - gap, y1, 600 - gap)),
        ((x0, y0 + gap, -20), (x0 + 8, y1 - gap, 600 - gap)),
        ((x1 - 8, y0 + gap, -20), (x1, y1 - gap, 600 - gap)),
        ((x0, y0, 600), (x1, y1, 608)),
    ):
        kit.tris += box_faces(lo, hi)
    floor = Scene()
    floor.tris = shell() + quad((x0, y0, 200), (x1, y0, 200), (x1, y1, 200), (x0, y1, 200))
    for name, s in (('thick walls', thick), ('kit pieces', kit), ('floor at 200', floor)):
        pts = blades(s, x0, x1, y0, y1)
        within = inside(pts, x0 + 40, x1 - 40, y0 + 40, y1 - 40)
        assert shut(s, pts)[within].all(), name


def test_overpass_tree_and_porch_keep_their_grass():
    over = Scene()
    over.tris = box_faces((C - 800, -1100, 600), (C + 800, 4096 + 1100, 720))
    for y in np.arange(-900, 4096 + 1000, 1500):
        over.solid((C - 60, y - 60, -20), (C + 60, y + 60, 600))
    for side in (-1, 1):  # closed buildings 100 from both edges of the deck
        for by in np.arange(200, 4096 - 600, 1200):
            over.tris += shell(C + side * 1400, by + 500, 1000, 1000, -20, 800)
    pts = blades(over, C - 780, C + 780, 0, 4096)
    got = shut(over, pts)
    m = (pts[:, 1] + 900) % 1500
    pillar = (np.abs(pts[:, 0] - C) < 100) & (np.minimum(m, 1500 - m) < 100)
    assert not got[~pillar].any()
    houses = blades(over, C + 920, C + 1880, 220, 1180)
    assert shut(over, houses)[inside(houses, C + 940, C + 1860, 240, 1160)].all()

    tree = Scene()
    tree.caps = [(np.array([C, C, -20.0]), np.array([C, C, 500.0]), 40.0)]
    pts = blades(tree, C - 400, C + 400, C - 400, C + 400)
    away = np.hypot(pts[:, 0] - C, pts[:, 1] - C) > 80
    assert not shut(tree, pts)[away].any()

    porch = Scene()
    porch.tris = shell() + box_faces((C - 600, C - 850, 300), (C + 600, C - 450, 312))
    for px in (C - 590, C + 570):
        porch.solid((px, C - 840, -20), (px + 20, C - 820, 300))
    pts = blades(porch, C - 590, C + 590, C - 840, C - 460)
    assert not shut(porch, pts).any()


def test_inside_a_rock_is_sealed_where_the_grass_test_misses_it():
    s = Scene()
    s.tris = rock(C, C, 100, 600, 400, 200)  # top 300 above the ground, 100 under it
    pts = blades(s, C - 600, C + 600, C - 400, C + 400)
    # (the rock meets the ground on the ellipse 0.75: inside it, well away from the rim)
    within = ((pts[:, 0] - C) / 600) ** 2 + ((pts[:, 1] - C) / 400) ** 2 < 0.6
    assert shut(s, pts)[within].all()
    # the grass test reaches 150 up: it leaves most of these
    g = s.geometry()
    blocked = g.cast(pts[within], height=150.0, depth=5.0, mode=cg.MODE_CAPSULE, radius=4.0) >= 0
    assert blocked.mean() < 0.5
    # an arch: two rocks and a span; under the span is open
    arch = Scene()
    arch.tris = rock(C - 700, C, 200, 250, 250, 400) + rock(C + 700, C, 200, 250, 250, 400)
    arch.tris += box_faces((C - 700, C - 200, 400), (C + 700, C + 200, 550))
    pts = blades(arch, C - 420, C + 420, C - 190, C + 190)
    assert not shut(arch, pts).any()


def test_a_closed_building_on_a_slope_is_sealed():
    slope = Scene(ground=lambda x, y: 0.27 * (x - C))
    lo, hi = 0.27 * -600, 0.27 * 600
    slope.tris = shell(zb=lo - 30, zt=hi + 600)
    pts = blades(slope, C - 600, C + 600, C - 450, C + 450)
    within = inside(pts, C - 560, C + 560, C - 410, C + 410)
    assert shut(slope, pts)[within].all()


def test_no_land_is_open_and_the_side_of_the_grid_undecided():
    s = Scene(ground=lambda x, y: np.full_like(x, np.nan))
    s.tris = shell()
    got, info = answers(s, blades(s, C - 560, C + 560, C - 410, C + 410))
    assert (got == sealed.OPEN).all() and info['sides'] == 0
    # a closed building that the grid cuts (it reaches past SEAL_MARGIN west of the cell):
    # undecided, the west side reached; sealed in the grid widened west
    edge = Scene()
    edge.tris = shell(cx=-1000, cy=C, sx=800, sy=800)
    pts = blades(edge, -1000, -650, C - 360, C + 360)
    got, info = answers(edge, pts)
    assert (got == sealed.UNDECIDED).all() and info['sides'] == sealed.WEST
    assert shut(edge, pts, widened(sealed.WEST)).all()
    assert (answers(edge, pts, widened(sealed.EAST))[0] == sealed.UNDECIDED).all()
    # the same building inside the grid is sealed
    edge.tris = shell(cx=-400, cy=C, sx=800, sy=800)
    pts = blades(edge, -760, -40, C - 360, C + 360)
    assert shut(edge, pts).all()
    # a building past the north-east corner: both sides; widened on one, the other is left
    corner = Scene()
    corner.tris = shell(cx=4096 + 700, cy=4096 + 700, sx=2400, sy=2400)
    pts = blades(corner, 3700, 4090, 3700, 4090)
    got, info = answers(corner, pts)
    assert (got == sealed.UNDECIDED).all() and info['sides'] == sealed.EAST | sealed.NORTH
    got, info = answers(corner, pts, widened(sealed.EAST))
    assert (got == sealed.UNDECIDED).all() and info['sides'] == sealed.NORTH
    assert shut(corner, pts, widened(sealed.EAST, sealed.NORTH)).all()
    # a closed tunnel through the widest grid stays undecided: sealed only by what is past it
    tunnel = Scene()
    tunnel.tris = box_faces((-9000, C - 300, -20), (4096 + 9000, C + 300, 300))
    pts = blades(tunnel, 200, 3900, C - 250, C + 250)
    got, info = answers(tunnel, pts, widened(sealed.WEST, sealed.EAST, sealed.SOUTH, sealed.NORTH))
    assert (got == sealed.UNDECIDED).all() and info['sides'] == sealed.WEST | sealed.EAST


def test_a_blade_in_a_solid_cube_goes_only_when_no_neighbour_is_open():
    s = Scene()
    s.solid((C - 200, C - 200, -20), (C + 200, C + 200, 400))  # a solid block
    deep = np.array([[C, C, 0.0]])
    edge = np.array([[C + 195, C, 0.0]])  # its cube holds the east face; the cube east of it is open air
    assert shut(s, deep).all() and not shut(s, edge).any()
    # in a building the grid cuts: a cube a thin wall makes solid, beside a free cube of the
    # pocket that reaches the grid's side, is undecided; one deep in a block is sealed
    cut = Scene()
    cut.tris = shell(cx=-1000, cy=C, sx=800, sy=800) + quad(
        (-800, C - 100, -20), (-800, C + 100, -20), (-800, C + 100, 300), (-800, C - 100, 300)
    )
    cut.solid((-1000, C - 100, -20), (-900, C + 100, 400))
    got, info = answers(cut, np.array([[-800.0, C, 0.0], [-950.0, C, 0.0]]))
    assert got.tolist() == [sealed.UNDECIDED, sealed.SEALED] and info['sides'] == sealed.WEST


def test_points_outside_the_grid_or_not_finite_stay():
    s = Scene()
    s.tris = shell()
    pts = np.array([[C, C, 0.0], [C, C, np.nan], [-5000.0, C, 0.0], [C, C, 1e6]])
    assert answers(s, pts)[0].tolist() == [sealed.SEALED, sealed.OPEN, sealed.OPEN, sealed.OPEN]
    assert sealed.seal(s.geometry(), s.lattice(), np.empty((0, 3)))[0].shape == (0,)
    with pytest.raises(ValueError):
        sealed.dims((1024, 1000, 1024, 1024))


# ----------------------------------------------------------------------------- the sky test
def test_sky_directions_spread_by_cosine_in_alternating_order():
    d = SKY
    assert d.shape == (sealed.SKY_RAYS, 3) and d.flags['C_CONTIGUOUS']
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0) and (d[:, 2] > 0).all()
    assert len(np.unique(d.round(9), axis=0)) == sealed.SKY_RAYS
    # cosine-weighted: the mean height of a direction over a half sphere is 2/3
    assert abs(d[:, 2].mean() - 2 / 3) < 0.005
    # high and low ones alternate: each half of the list covers the whole sky
    for part in (d[: sealed.SKY_RAYS // 2], d[sealed.SKY_RAYS // 2 :]):
        assert part[:, 2].max() > 0.95 and part[:, 2].min() < 0.15
    assert np.array_equal(sealed.sky_directions(), d)
    with pytest.raises(ValueError):
        sealed.sky_directions(100)


def test_a_way_out_that_bends_hides_the_grass_and_a_doorway_keeps_only_what_is_near_it():
    x0, x1, y0, y1 = C - 600, C + 600, C - 450, C + 450
    s = Scene()
    s.tris = bent()
    pts = blades(s, x0, x1, y0, y1)
    within = inside(pts, x0 + 40, x1 - 40, y0 + 40, y1 - 40)
    plain, _ = answers(s, pts)
    got, info = answers(s, pts, sky=SKY)
    assert (plain == sealed.OPEN).all()  # the pocket gets out, up the shaft and through the attic
    assert (got[within] == sealed.HIDDEN).all() and info['hidden'] == int((got == sealed.HIDDEN).sum())
    # a doorway: the grass in front of it sees the sky through it; deep in the hall it does not
    door = Scene()
    door.tris = shell(holes=((C - 64, C + 64, -20, 224),))
    pts = blades(door, x0, x1, y0, y1)
    got, _ = answers(door, pts, sky=SKY)
    front = inside(pts, C - 64, C + 64, y0, y0 + 96)
    back = inside(pts, x0 + 40, x1 - 40, C, y1 - 40)
    assert (got[front] == sealed.OPEN).all() and (got[back] == sealed.HIDDEN).all()
    deep = inside(pts, x0 + 40, x1 - 40, y0 + 40, y1 - 40) & ~inside(pts, C - 400, C + 400, y0, y0 + 400)
    assert (got[deep] == sealed.HIDDEN).all()
    # a window (96 x 96, 120 above the floor) shows too little sky to keep any of it
    window = Scene()
    window.tris = shell(holes=((C - 48, C + 48, 120, 216),))
    pts = blades(window, x0, x1, y0, y1)
    got, _ = answers(window, pts, sky=SKY)
    assert (got[inside(pts, x0 + 40, x1 - 40, y0 + 40, y1 - 40)] == sealed.HIDDEN).all()
    # a sealed hall stays sealed; the grass test's answer for blades in the open does not change
    closed = Scene()
    closed.tris = shell()
    pts = blades(closed, C - 1000, C + 1000, C - 800, C + 800)
    assert np.array_equal(answers(closed, pts, sky=SKY)[0], answers(closed, pts)[0])


def test_overpass_tree_and_porch_keep_their_grass_with_the_sky_test():
    over = Scene()
    over.tris = box_faces((C - 800, -1100, 600), (C + 800, 4096 + 1100, 720))
    for y in np.arange(-900, 4096 + 1000, 1500):
        over.solid((C - 60, y - 60, -20), (C + 60, y + 60, 600))
    pts = blades(over, C - 780, C + 780, 0, 4096)
    got, _ = answers(over, pts, sky=SKY)
    m = (pts[:, 1] + 900) % 1500
    pillar = (np.abs(pts[:, 0] - C) < 100) & (np.minimum(m, 1500 - m) < 100)
    assert (got[~pillar] == sealed.OPEN).all()
    tree = Scene()
    tree.caps = [(np.array([C, C, -20.0]), np.array([C, C, 500.0]), 40.0)]
    pts = blades(tree, C - 400, C + 400, C - 400, C + 400)
    away = np.hypot(pts[:, 0] - C, pts[:, 1] - C) > 80
    assert (answers(tree, pts, sky=SKY)[0][away] == sealed.OPEN).all()
    porch = Scene()
    porch.tris = shell() + box_faces((C - 600, C - 850, 300), (C + 600, C - 450, 312))
    for px in (C - 590, C + 570):
        porch.solid((px, C - 840, -20), (px + 20, C - 820, 300))
    pts = blades(porch, C - 590, C + 590, C - 840, C - 460)
    assert (answers(porch, pts, sky=SKY)[0] == sealed.OPEN).all()


def test_lines_leaving_by_a_side_of_the_grid_get_out_and_widening_still_seals():
    # a closed hall the grid cuts at its west side: lines from inside reach that side, so the
    # sky test leaves its grass undecided, and the grid widened west seals it
    edge = Scene()
    edge.tris = shell(cx=-1000, cy=C, sx=800, sy=800)
    pts = blades(edge, -1000, -650, C - 360, C + 360)
    got, info = answers(edge, pts, sky=SKY)
    assert (got == sealed.UNDECIDED).all() and info['sides'] == sealed.WEST
    assert (answers(edge, pts, widened(sealed.WEST), sky=SKY)[0] == sealed.SEALED).all()
    # a blade in a solid cube looks out of each free cube beside it whose pocket lets it out: on
    # a low block on the floor, out of the cube above it; in a wall's cube, out of the hall and
    # out of the open air outside, which keeps it, whichever wall it is (as in the sealed test)
    s = Scene()
    s.tris = bent()
    s.solid((C - 100, C - 100, -20), (C + 100, C + 100, 20))  # a low block on the floor
    walls = [[C + 600 - 4, C, 0.0], [C - 600 + 4, C, 0.0], [C, C + 450 - 1, 0.0], [C, C - 450 + 1, 0.0]]
    got, _ = answers(s, np.array([[C, C, 0.0], [C + 300, C, 0.0], *walls]), sky=SKY)
    assert got.tolist() == [sealed.HIDDEN, sealed.HIDDEN] + [sealed.OPEN] * 4


# ----------------------------------------------------------------------------- the land lattice
def land(heights) -> grassgen.Land:
    return grassgen.Land(np.asarray(heights, np.float32), None, None, [None] * 4, [[] for _ in range(4)])


def test_ground_lattice_follows_the_land_and_leaves_missing_land_out():
    rng = np.random.default_rng(78)
    lands = {(dx, dy): land(rng.uniform(-200, 800, (33, 33))) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    lands[(1, 1)] = None
    cx, cy = 5, -3
    g = sealed.ground_lattice(cx, cy, lands)
    assert g.shape == (_GRID + 1, _GRID + 1)
    off = -sealed.SEAL_MARGIN + np.arange(_GRID + 1) * sealed.VOX
    for i, j in ((0, 0), (40, 77), (32, 32), (160, 31), (192, 100), (17, 192)):
        wx, wy = cx * 4096 + off[i], cy * 4096 + off[j]
        dx, dy = int(np.floor(wx / 4096)) - cx, int(np.floor(wy / 4096)) - cy
        if lands[(dx, dy)] is None:
            assert np.isnan(g[i, j])
            continue
        _in, z, _n, _c = grassgen.sample_land_v(lands[(dx, dy)], cx + dx, cy + dy, np.array([wx]), np.array([wy]))
        assert g[i, j] == z[0], (i, j)
    # a corner on a cell border takes the cell to its north-east: (32, 32) is cell (0, 0)'s corner
    assert np.isnan(g[160:, 160:]).all() and np.isfinite(g[:160, :160]).all()
    # widened west and north: the lattice reads the cells it reaches, two out on a widened side
    m = widened(sealed.WEST, sealed.NORTH)
    assert sorted(sealed.lattice_offsets(m)) == [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1, 2)]
    assert sorted(sealed.lattice_offsets()) == [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    lands[(1, 1)] = land(rng.uniform(-200, 800, (33, 33)))
    wide = sealed.ground_lattice(cx, cy, lands, m)
    assert wide.shape == (sealed.dims(m)[0] + 1, sealed.dims(m)[1] + 1) == (289, 289)
    # the narrow grid's corners are the widened lattice's at the same places
    g = sealed.ground_lattice(cx, cy, lands)
    assert np.array_equal(wide[96 : 96 + 193, :193], g, equal_nan=True)
    # past the cells given (two north) there is no land
    assert np.isnan(wide[:, 288]).all()


def _lattice_by_sample(cx, cy, lands, margins=sealed.NARROW) -> np.ndarray:
    """sealed.ground_lattice the plain way: grassgen.sample_land_v at every corner."""
    nx, ny = sealed.dims(margins)
    offx = -float(margins[0]) + np.arange(nx + 1) * sealed.VOX
    offy = -float(margins[2]) + np.arange(ny + 1) * sealed.VOX
    wx = np.repeat(cx * 4096 + offx, ny + 1)
    wy = np.tile(cy * 4096 + offy, nx + 1)
    out = np.full(len(wx), np.nan)
    ix = np.floor(wx / 4096).astype(np.int64) - cx
    iy = np.floor(wy / 4096).astype(np.int64) - cy
    for (dx, dy), ld in lands.items():
        m = np.flatnonzero((ix == dx) & (iy == dy))
        if ld is None or not len(m):
            continue
        ld = ld if isinstance(ld, grassgen.Land) else land(ld.heights)
        inside_, z, _n, _c = grassgen.sample_land_v(ld, cx + dx, cy + dy, wx[m], wy[m])
        out[m[inside_]] = z[inside_]
    return out.reshape(nx + 1, ny + 1)


def vhgt(rng) -> bytes:
    """A VHGT subrecord's data: an offset, then 33 x 33 int8 steps (and 3 bytes of padding)."""
    steps = rng.integers(-128, 128, 33 * 33).astype(np.int8).tobytes()
    return struct.pack('<f', float(rng.uniform(-4000, 4000))) + steps + bytes(3)


def test_the_lattice_from_the_corner_pattern_is_sample_land_v_s():
    """ground_lattice takes each corner's triangle from a pattern worked out once, and
    each triangle's normal once per land cell; every corner's height is still sample_land_v's,
    to the bit, in narrow and widened grids, from a grassgen.Land or a LandSurface."""
    rng = np.random.default_rng(83)
    cases = (sealed.NARROW, widened(sealed.WEST), widened(sealed.EAST, sealed.SOUTH), (4096.0,) * 4)
    cases += ((0.0, 64.0, 4096.0, 96.0),)
    for trial in range(6):
        lands = {}
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if rng.random() < 0.15:
                    lands[(dx, dy)] = None
                    continue
                h = grassgen._vhgt(vhgt(rng)) if trial % 2 else rng.uniform(-3000, 9000, (33, 33)).astype(np.float32)
                lands[(dx, dy)] = land(h) if (dx + dy) % 2 else sealed.LandSurface(h)
        cx, cy = (int(v) for v in rng.integers(-40, 40, 2))
        for margins in cases:
            got = sealed.ground_lattice(cx, cy, lands, margins)
            assert got.tobytes() == _lattice_by_sample(cx, cy, lands, margins).tobytes(), (trial, margins)
    # a LandSurface the narrow grid reads keeps its triangles' normals for the next lattice
    near = set(sealed.lattice_offsets())
    surface = next(v for o, v in lands.items() if isinstance(v, sealed.LandSurface) and o in near)
    kept = surface.planes
    assert kept is not None and kept.shape == (len(sealed._corner_pattern()['tri']), 3)
    sealed.ground_lattice(cx, cy, lands)
    assert surface.planes is kept


def test_the_culling_reads_only_the_heights_of_the_land():
    """grassgen.land_heights gives decode_land's heights without the rest: the last
    full VHGT (one too short is passed over), also after a subrecord sized by XXXX; flat at 0
    without one."""
    rng = np.random.default_rng(5)

    def sub(t, d):
        return t + struct.pack('<H', len(d)) + d

    a, b = vhgt(rng), vhgt(rng)
    vtxt = b''.join(struct.pack('<HHf', k, 0, 0.5) for k in range(289))
    big = rng.integers(0, 256, 70_000).astype(np.uint8).tobytes()
    texture = sub(b'ATXT', struct.pack('<IBBH', 0x123, 1, 0, 0)) + sub(b'VTXT', vtxt)
    records = [
        sub(b'DATA', bytes(4)) + sub(b'VNML', bytes(3267)) + sub(b'VHGT', a) + texture,
        sub(b'VHGT', a) + sub(b'VHGT', b),
        sub(b'VHGT', b) + sub(b'VHGT', a[:100]),
        b'XXXX' + struct.pack('<HI', 4, len(big)) + b'VCLR' + struct.pack('<H', 0) + big + sub(b'VHGT', b),
        sub(b'BTXT', struct.pack('<IBBh', 0x10, 0, 0, -1)),
    ]
    for k, data in enumerate(records):
        want = grassgen.decode_land(data, ((False, 0),)).heights
        got = grassgen.land_heights(data)
        assert got.dtype == np.float32 and got.shape == (33, 33) and np.array_equal(got, want), k
    assert not grassgen.land_heights(records[-1]).any()
    assert np.array_equal(grassgen.land_heights(records[1]), grassgen._vhgt(b))


# ----------------------------------------------------------------------------- the Rust twin
def _scenes():
    x0, x1, y0, y1 = C - 600, C + 600, C - 450, C + 450
    out = []
    s = Scene()
    s.tris = shell()
    out.append(('shell', s, blades(s, C - 1000, C + 1000, C - 800, C + 800, 24.0)))
    s = Scene()
    s.tris = shell(holes=((C - 64, C + 64, -20, 224),))
    out.append(('doorway', s, blades(s, C - 1000, C + 1000, C - 800, C + 800, 24.0)))
    s = Scene()
    for lo, hi in (((x0, y0, -20), (x1, y0 + 32, 600)), ((x0, y0, 600), (x1, y1, 632))):
        s.solid(lo, hi)
    s.tris = shell(roof=False)
    out.append(('solids', s, blades(s, C - 900, C + 900, C - 700, C + 700, 24.0)))
    s = Scene()
    s.tris = rock(C, C, 100, 600, 400, 200)
    s.caps = [(np.array([C + 900, C, -20.0]), np.array([C + 900, C, 500.0]), 40.0)]
    out.append(('rock and tree', s, blades(s, C - 700, C + 1000, C - 500, C + 500, 20.0)))
    s = Scene(ground=lambda x, y: 0.27 * (x - C))
    s.tris = shell(zb=0.27 * -600 - 30, zt=0.27 * 600 + 600)
    out.append(('slope', s, blades(s, C - 800, C + 800, C - 600, C + 600, 24.0)))
    s = Scene(ground=lambda x, y: np.where(x > C + 300, np.nan, 0.0))
    s.tris = shell()
    out.append(('part without land', s, blades(s, C - 800, C + 800, C - 600, C + 600, 24.0)))
    # spaces the grid's side cuts: a building west, one past the north-east corner, a tunnel
    s = Scene(ground=lambda x, y: 0.05 * y)
    s.tris = shell(cx=-1000, cy=C, sx=800, sy=800, zb=-50, zt=900)
    s.solid((-900, C - 100, -20), (-700, C + 100, 400))
    out.append(('cut west', s, blades(s, -1100, -500, C - 450, C + 450, 24.0)))
    s = Scene()
    s.tris = shell(cx=4096 + 700, cy=4096 + 700, sx=2400, sy=2400) + rock(3000, 3000, 100, 500, 400, 200)
    out.append(('cut corner', s, blades(s, 2400, 4090, 2400, 4090, 24.0)))
    s = Scene()
    s.tris = box_faces((-9000, C - 300, -20), (4096 + 9000, C + 300, 300))
    out.append(('tunnel', s, blades(s, 100, 4000, C - 340, C + 340, 24.0)))
    s = Scene()
    s.tris = bent()
    s.solid((C - 100, C - 100, -20), (C + 100, C + 100, 20))
    out.append(('bent way out', s, blades(s, C - 700, C + 700, C - 550, C + 550, 24.0)))
    return out


@pytest.mark.skipif(rust.load() is None, reason='the Rust library is not built here')
@pytest.mark.parametrize('sky', [False, True])
@pytest.mark.parametrize('turned', [False, True])
def test_rust_twin_decides_the_same_blades(turned, sky):
    try:
        rust.blas()
    except rust.Unavailable as e:
        pytest.skip(f"numpy's BLAS cannot be called here: {e}")
    allowed = np.zeros(256, bool)
    allowed[1] = True
    a = 0.4 if turned else 0.0
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    shift = np.array([C, C, 0.0]) if turned else np.zeros(3)
    scale = 1.1 if turned else 1.0
    W, N, E, S = sealed.WEST, sealed.NORTH, sealed.EAST, sealed.SOUTH
    cases = (sealed.NARROW, widened(W), widened(E), widened(S), widened(N), widened(E, N), widened(W, E, S, N))
    cases += ((0.0, 32.0, 64.0, 96.0),)
    dirs = SKY if sky else None
    seen = set()
    for name, s, pts in _scenes():
        if turned and name == 'tunnel':
            continue  # (turned, its long faces make the reference test millions of cubes)
        model = s.model(shift)
        h = rust.cull_model(model)
        try:
            for margins in cases:
                geo = cg.build_cell_geometry(0, 0, [cg.Instance(model, rot, shift, scale, 0)], (1,), margin=margins)
                want, winfo = sealed.seal(geo, s.lattice(margins), pts, margins, sky=dirs)
                got, info = rust.seal_cell(
                    0,
                    0,
                    [h],
                    rot.reshape(1, 9),
                    shift.reshape(1, 3),
                    [scale],
                    allowed,
                    s.lattice(margins),
                    pts,
                    margins,
                    sky=dirs,
                )
                assert np.array_equal(got, want), (name, margins)
                assert info['sides'] == winfo['sides'], (name, margins)
                assert info['hidden'] == winfo['hidden'], (name, margins)
                assert 0.0 <= info['sky_seconds'] <= info['seal_seconds'], (name, margins)
                if not sky:
                    assert info['sky_cubes'] == info['sky_lines'] == info['hidden'] == 0, (name, margins)
                    assert info['sky_seconds'] == 0.0, (name, margins)
                assert info['layers'] == sealed.Grid(geo, s.lattice(margins), pts[:, 2], margins).nz, (name, margins)
                seen |= set(np.unique(want).tolist())
        finally:
            rust.cull_model_free(h)
    if not turned:  # (turned, the cut buildings leave the blades laid out for them)
        assert seen == {sealed.OPEN, sealed.SEALED, sealed.UNDECIDED} | ({sealed.HIDDEN} if sky else set())
    elif sky:
        assert sealed.HIDDEN in seen
    # nothing to test, and a lattice of the wrong size
    h = rust.cull_model(model)
    try:
        assert rust.seal_cell(
            0, 0, [h], rot.reshape(1, 9), shift.reshape(1, 3), [scale], allowed, s.lattice(), np.empty((0, 3))
        )[0].shape == (0,)
        with pytest.raises(rust.Unavailable):
            rust.seal_cell(0, 0, [h], rot.reshape(1, 9), shift.reshape(1, 3), [scale], allowed, np.zeros((5, 5)), pts)
        with pytest.raises(rust.Unavailable):  # margins not on the cubes
            rust.seal_cell(
                0, 0, [h], rot.reshape(1, 9), shift.reshape(1, 3), [scale], allowed, s.lattice(), pts, (1000.0,) * 4
            )
        with pytest.raises(rust.Unavailable):  # the sky test without directions
            rust.seal_cell(
                0,
                0,
                [h],
                rot.reshape(1, 9),
                shift.reshape(1, 3),
                [scale],
                allowed,
                s.lattice(),
                pts,
                sky=np.empty((0, 3)),
            )
    finally:
        rust.cull_model_free(h)


# ----------------------------------------------------------------------------- culling with it
def boxes_nif(boxes) -> bytes:
    """A mesh with one box body per (half sizes, centre), game units: a child node per box,
    each with a collision object for its body of the one physics system."""
    H = TC.H
    pack = TC.packfile(
        lambda p: [
            (TC.box_polytope(p, [v / H for v in half], [v / H for v in centre]), 1, TC.STATIC) for half, centre in boxes
        ]
    )
    n = len(boxes)
    system = 1 + 2 * n
    blocks = [('NiNode', TC.node(children=[1 + 2 * k for k in range(n)]))]
    for k in range(n):
        blocks += [
            ('NiNode', TC.node(collision=2 + 2 * k)),
            ('bhkNPCollisionObject', TC.collision_object(1 + 2 * k, system, k)),
        ]
    return TC.nif(blocks + [('bhkPhysicsSystem', TC.physics_block(pack))])


# a hall 1200 x 900 x 600 (walls and roof 16 thick) and a deck 1000 x 1200 at 600 on a pillar
HALL = [
    ((600, 8, 310), (0, -442, 290)),
    ((600, 8, 310), (0, 442, 290)),
    ((8, 450, 310), (-592, 0, 290)),
    ((8, 450, 310), (592, 0, 290)),
    ((600, 450, 8), (0, 0, 608)),
]
DECK = [((500, 600, 60), (0, 0, 660)), ((40, 40, 300), (0, 0, 300))]
HALL_FORM, DECK_FORM = 0x9A1, 0x9A2
# their object bounds where they are placed (world)
BOUNDS = [((1400, 1550, -20), (2600, 2450, 616)), ((2700, 300, 0), (3700, 1500, 720))]


def placed(models, rows, bounds=BOUNDS):
    p = TC.placed(models, rows)
    p.box_min[:] = [b[0] for b in bounds]
    p.box_max[:] = [b[1] for b in bounds]
    return p


def flat_land(path) -> grassgen.LandRef:
    """A LAND record (flat at 0) in a file of its own."""
    vhgt = struct.pack('<f', 0.0) + bytes(33 * 33) + bytes(3)
    data = b'VHGT' + struct.pack('<H', len(vhgt)) + vhgt
    path.write_bytes(b'LAND' + struct.pack('<I', len(data)) + bytes(16) + data)
    return grassgen.LandRef(str(path), 0, len(data), 0, ())


@pytest.fixture()
def hall_scene(tmp_path):
    stage = tmp_path / 'stage'
    for res, data in (('meshes\\test\\hall.nif', boxes_nif(HALL)), ('meshes\\test\\deck.nif', boxes_nif(DECK))):
        p = staged_path(stage, res)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    ref = flat_land(tmp_path / 'land.bin')
    lands = {(x, y): ref for x in (-1, 0, 1) for y in (-1, 0, 1)}
    models = ('meshes\\test\\hall.nif', 'meshes\\test\\deck.nif')
    rows = [(HALL_FORM, 0, (2000, 2000, 0), 0, 1.0), (DECK_FORM, 1, (3200, 900, 0), 0, 1.0)]
    return stage, gids, models, rows, lands


def _cull(hall_scene, out, more=(), **kw):
    """``more``: (resource, mesh bytes, row, bounds) placed besides the hall and the deck."""
    stage, gids, models, rows, lands = hall_scene
    for res, data, _row, _bounds in more:
        p = staged_path(stage, res)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    rows = list(rows) + [(m[2][0], len(models) + k, *m[2][1:]) for k, m in enumerate(more)]
    models = tuple(models) + tuple(m[0] for m in more)
    return gc.cull_cache(
        gids,
        out,
        placed(models, rows, BOUNDS + [m[3] for m in more]),
        {TC.GRASS: (-20, -10, 0, 20, 10, 30)},
        [('Test.esm', '00')],
        gc.RaycastSettings(width=8.0),
        model_root=stage,
        log=lambda m: None,
        **kw,
    )


def test_culling_removes_the_grass_sealed_in_the_hall_not_under_the_deck(hall_scene, tmp_path):
    hall = {(x, y) for x in range(16, 4096, 32) for y in range(16, 4096, 32) if 1408 < x < 2592 and 1558 < y < 2442}
    deck = {(x, y) for x in range(16, 4096, 32) for y in range(16, 4096, 32) if 2700 < x < 3700 and 300 < y < 1500}
    plain = _cull(hall_scene, tmp_path / 'plain')
    left = TC.culled_xy(tmp_path / 'plain')
    assert not plain.sealed and not (hall & left)  # the grass test leaves the hall's grass
    outs = {}
    for mode in ('on', 'check', 'off'):
        rust.configure(mode)
        out = tmp_path / f'sealed_{mode}'
        report = _cull(hall_scene, out, sealed=True, land=hall_scene[4])
        outs[mode] = (out / grassgen.cell_file_name(0, 0)).read_bytes()
        removed = TC.culled_xy(out)
        assert hall <= removed and not (deck - left) & removed, mode
        assert report.sealed['blades'] == len(removed - left) == report.culled - plain.culled
        assert report.sealed['cells'] == 1 and report.sealed['by_grass'] == {TC.GRASS: report.sealed['blades']}
        top = report.sealed['places'][0]
        assert (
            top['form'] == HALL_FORM
            and top['cell'] == [0, 0]
            and abs(top['x'] - 2000) < 40
            and abs(top['y'] - 2000) < 40
        )
    rust.configure(rust.DEFAULT_MODE)
    assert outs['on'] == outs['check'] == outs['off']
    # the report: the places with their console commands, the help on them first
    gc.write_report(report, tmp_path / 'r.json', object_names={HALL_FORM: 'meshes\\test\\hall.nif'})
    saved = json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))['sealed']
    assert list(saved) == [
        'blades',
        'cells',
        'widened_cells',
        'widened_blades',
        'undecided',
        'hidden_grass',
        'hidden',
        'by_grass',
        'hidden_by_grass',
        'teleport_help',
        'places',
        'hidden_places',
        'undecided_places',
    ]
    assert saved['hidden_grass'] is False and saved['hidden'] == 0 and saved['hidden_places'] == []
    assert 'tcl' in saved['teleport_help'] and 'tgm' in saved['teleport_help']
    first = saved['places'][0]
    assert first['model'] == 'meshes\\test\\hall.nif' and first['form'] == f'{HALL_FORM:08X}'
    assert first['teleport'] == [
        'cow Commonwealth 0 0',
        f"player.setpos x {top['x']}",
        f"player.setpos y {top['y']}",
        f"player.setpos z {top['z'] + gc.TELEPORT_RISE}",
    ]
    gc.write_report(report, tmp_path / 'r2.json', world='DLC03FarHarbor')
    again = json.loads((tmp_path / 'r2.json').read_text(encoding='utf-8'))['sealed']['places'][0]
    assert again['teleport'][0] == 'cow DLC03FarHarbor 0 0' and again['model'] == ''


def test_places_are_named_after_meshes_that_can_shut_them(hall_scene, tmp_path):
    """A map marker (no collision) and a tree (collision on the trees layer, which the culling
    does not use) stand in the hall with smaller bounds; the place is still the hall's."""
    marker = TC.nif([('NiNode', TC.node())])
    tree = TC.box_nif(half=(64.0, 32.0, 50.0), centre=(0.0, 0.0, 50.0), layer=9)
    more = (
        ('meshes\\test\\marker.nif', marker, (0x9A3, (2000, 2000, 0), 0, 1.0), ((1900, 1900, 0), (2100, 2100, 100))),
        ('meshes\\test\\tree.nif', tree, (0x9A4, (2000, 2000, 0), 0, 1.0), ((1936, 1968, 0), (2064, 2032, 100))),
    )
    plain = _cull(hall_scene, tmp_path / 'plain', sealed=True, land=hall_scene[4])
    for mode in ('on', 'off'):
        rust.configure(mode)
        try:
            report = _cull(hall_scene, tmp_path / f'more_{mode}', more=more, sealed=True, land=hall_scene[4])
        finally:
            rust.configure(rust.DEFAULT_MODE)
        assert report.sealed['blades'] == plain.sealed['blades'], mode  # (neither shuts anything)
        assert report.sealed['places'][0]['form'] == HALL_FORM, mode


# a hall 2,400 x 900 across the border of cells (0, 0) and (1, 0), 396 units in (0, 0): from
# (0, 0) it reaches 980 past the narrow grid; and a closed tunnel through the widest grid
BIG_HALL = [
    ((1200, 8, 310), (0, -442, 290)),
    ((1200, 8, 310), (0, 442, 290)),
    ((8, 450, 310), (-1192, 0, 290)),
    ((8, 450, 310), (1192, 0, 290)),
    ((1200, 450, 8), (0, 0, 608)),
]
TUNNEL = [((11000, 8, 170), (0, -200, 150)), ((11000, 8, 170), (0, 200, 150)), ((11000, 208, 8), (0, 0, 328))]
BIG_FORM, TUNNEL_FORM = 0x9A6, 0x9A7


# a hall like HALL whose only way out bends (as bent()): a ceiling at 400 with a 64-unit shaft
# at its north-east corner, and a window at the west end of its south wall above that
BENT = [
    ((600, 8, 310), (0, 442, 290)),
    ((8, 450, 310), (-592, 0, 290)),
    ((8, 450, 310), (592, 0, 290)),
    ((600, 450, 8), (0, 0, 608)),
    ((600, 8, 235), (0, -442, 215)),
    ((20, 8, 75), (-580, -442, 525)),
    ((500, 8, 75), (100, -442, 525)),
    ((80, 8, 25), (-480, -442, 575)),
    ((552, 434, 4), (-32, 0, 404)),
    ((32, 402, 4), (552, -32, 404)),
]
BENT_FORM, CRATE_FORM = 0x9A8, 0x9A9
BENT_AT = (900, 3300)


def _bent_more():
    return (
        (
            'meshes\\test\\bent.nif',
            boxes_nif(BENT),
            (BENT_FORM, (*BENT_AT, 0), 0, 1.0),
            ((BENT_AT[0] - 600, BENT_AT[1] - 450, -20), (BENT_AT[0] + 600, BENT_AT[1] + 450, 616)),
        ),
    )


def test_hidden_grass_goes_where_the_way_out_bends(hall_scene, tmp_path):
    more = _bent_more()
    x, y = BENT_AT
    within = {
        (a, b)
        for a in range(16, 4096, 32)
        for b in range(16, 4096, 32)
        if x - 600 + 48 < a < x + 600 - 48 and y - 450 + 48 < b < y + 450 - 48
    }
    hall = {(a, b) for a in range(16, 4096, 32) for b in range(16, 4096, 32) if 1408 < a < 2592 and 1558 < b < 2442}
    sealed_only = _cull(hall_scene, tmp_path / 'sealed', more=more, sealed=True, land=hall_scene[4])
    kept = TC.culled_xy(tmp_path / 'sealed')
    assert not (within & kept) and hall <= kept  # the sealed test leaves the bent hall's grass
    assert sealed_only.sealed['hidden_grass'] is False and sealed_only.sealed['hidden'] == 0
    outs = {}
    for mode in ('on', 'check', 'off'):
        rust.configure(mode)
        try:
            out = tmp_path / f'hidden_{mode}'
            report = _cull(hall_scene, out, more=more, sealed=True, land=hall_scene[4], hidden=True)
            tally = rust.take() if mode == 'check' else None
        finally:
            rust.configure(rust.DEFAULT_MODE)
        outs[mode] = (out / grassgen.cell_file_name(0, 0)).read_bytes()
        removed = TC.culled_xy(out)
        got = report.sealed
        assert within <= removed and hall <= removed, mode
        gone = removed - kept
        # everything it removed is in the bent hall, and counted
        assert all(x - 600 < a < x + 600 and y - 450 < b < y + 450 for a, b in gone), mode
        assert got['hidden_grass'] is True and got['hidden'] == len(gone) == report.culled - sealed_only.culled
        assert got['blades'] == sealed_only.sealed['blades'] and got['hidden_by_grass'] == {TC.GRASS: got['hidden']}
        top = got['hidden_places'][0]
        assert top['form'] == BENT_FORM and abs(top['x'] - x) < 60 and abs(top['y'] - y) < 60, (mode, top)
        if tally is not None:
            assert tally['seal_cells']['same'] >= 1 and not tally['seal_cells'].get('different'), tally
    assert outs['on'] == outs['check'] == outs['off']
    gc.write_report(report, tmp_path / 'r.json', object_names={BENT_FORM: 'meshes\\test\\bent.nif'})
    saved = json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))['sealed']
    first = saved['hidden_places'][0]
    assert first['model'] == 'meshes\\test\\bent.nif' and first['form'] == f'{BENT_FORM:08X}'
    assert first['teleport'][0] == 'cow Commonwealth 0 0' and saved['hidden_by_grass'][f'{TC.GRASS:08X}']['removed']
    # without the sealed-space test, there is no sky test either
    plain = _cull(hall_scene, tmp_path / 'plain', more=more, hidden=True)
    assert not plain.sealed


def test_places_are_named_after_the_collision_above_them(hall_scene, tmp_path):
    """A crate with collision stands in the middle of the hall: its bounds are the smallest that
    hold the place's centre, but the hall's roof is what is above the grass."""
    crate = boxes_nif([((50, 50, 40), (0, 0, 40))])
    more = (
        ('meshes\\test\\crate.nif', crate, (CRATE_FORM, (2000, 2000, 0), 0, 1.0), ((1950, 1950, 0), (2050, 2050, 80))),
    )
    report = _cull(hall_scene, tmp_path / 'out', more=more, sealed=True, land=hall_scene[4])
    assert report.sealed['places'][0]['form'] == HALL_FORM
    assert CRATE_FORM in report.by_object  # (the grass test removed the grass under it)


def _above_mesh_by_mesh(job, points, collides) -> int:
    """grasscull._above the plain way: the candidate meshes one after the other."""
    lo, hi = job.seal_box_min, job.seal_box_max
    if lo is None or not len(lo) or not len(points):
        return 0
    pick = points[np.unique(np.linspace(0, len(points) - 1, min(len(points), gc.PLACE_SAMPLES)).astype(np.int64))]
    px, py, pz = pick[:, 0], pick[:, 1], pick[:, 2]
    known = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
    slack = np.where(known[:, None], np.maximum((hi - lo) * gc.BOUNDS_SLACK, gc.BOUNDS_SLACK_MIN), 0.0)
    cand = known & (lo[:, 0] - slack[:, 0] <= px.max()) & (hi[:, 0] + slack[:, 0] >= px.min())
    cand &= (lo[:, 1] - slack[:, 1] <= py.max()) & (hi[:, 1] + slack[:, 1] >= py.min())
    cand &= hi[:, 2] + slack[:, 2] >= pz.min()
    if collides is not None:
        cand &= collides
    allowed = gc._W['allowed']
    best_z = np.full(len(pick), np.inf)
    best_k = np.full(len(pick), -1, np.int64)
    for k in np.flatnonzero(cand).tolist():
        m = gc._model(int(job.seal_model[k]))
        if m is None or not len(m.triangles):
            continue
        keep = allowed[m.triangle_layer]
        if not keep.any():
            continue
        tri = m.triangles[keep].astype(np.float64).reshape(-1, 3)
        w = ((tri * float(job.seal_scale[k])) @ np.asarray(job.seal_rotation[k]).T + job.seal_position[k]).reshape(
            -1, 3, 3
        )
        a, b, c = w[:, 0], w[:, 1], w[:, 2]
        det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        flat = np.abs(det) > 1e-9
        a, b, c, det = a[flat], b[flat], c[flat], det[flat]
        if not len(det):
            continue
        X, Y = px[:, None], py[:, None]
        l1 = ((b[:, 1] - c[:, 1]) * (X - c[:, 0]) + (c[:, 0] - b[:, 0]) * (Y - c[:, 1])) / det
        l2 = ((c[:, 1] - a[:, 1]) * (X - c[:, 0]) + (a[:, 0] - c[:, 0]) * (Y - c[:, 1])) / det
        l3 = 1.0 - l1 - l2
        z = l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2]
        over = (l1 >= 0) & (l2 >= 0) & (l3 >= 0) & (z >= pz[:, None] + gc.PLACE_ABOVE)
        z = np.where(over, z, np.inf).min(1)
        nearer = z < best_z
        best_z[nearer] = z[nearer]
        best_k[nearer] = k
    hit = best_k[best_k >= 0]
    if not len(hit):
        return 0
    ks, counts = np.unique(hit, return_counts=True)
    return int(job.seal_base[ks[int(np.argmax(counts))]])


def _naming_scene():
    """A worker with models in its cache and a job with their placed meshes: roofs at several
    heights, some overlapping, two the same in the same place (a tie), turned and scaled ones,
    edge-on triangles, a model on a layer the culling does not use, one that could not be read,
    one without object bounds."""
    rng = np.random.default_rng(81)
    roof = np.array(
        [[[-200, -200, 0], [200, -200, 0], [200, 200, 0]], [[-200, -200, 0], [200, 200, 0], [-200, 200, 0]]]
    )
    soup = rng.uniform(-150, 150, (40, 3, 3))
    edge = np.array([[[0, 0, 0], [100, 0, 0], [50, 0, 80]]])  # upright: no area from above
    tri = [roof, soup, np.concatenate([roof, edge]), roof, soup]
    layers = [1, 1, 1, 9, 2]
    models = [
        nifcollision.CollisionModel(
            triangles=np.asarray(t, np.float32),
            triangle_radius=np.zeros(len(t), np.float32),
            triangle_layer=np.full(len(t), layer, np.uint8),
        )
        for t, layer in zip(tri, layers)
    ] + [None]
    gc._init_worker(gc.RaycastSettings(), {}, frozenset(), '', tuple(f'm{k}' for k in range(len(models))))
    gc._W['cache'] = OrderedDict(enumerate(models))
    rows = []  # (model, x, y, z, turn, scale, bounds known)
    for k in range(60):
        rows.append(
            (
                int(rng.integers(0, len(models))),
                *rng.uniform(0, 1500, 2),
                rng.uniform(50, 400),
                rng.uniform(0, 3),
                rng.uniform(0.5, 2),
                k % 17 != 5,
            )
        )
    # away from the others: two of the same roof in the same place, and the roof with an edge-on
    # triangle there as well (a tie of three: the first wins)
    rows += [(0, 3000.0, 3000.0, 200.0, 0.0, 1.0, True)] * 2 + [(2, 3000.0, 3000.0, 200.0, 0.0, 1.0, True)]
    n = len(rows)
    rot = np.zeros((n, 3, 3))
    for i, r in enumerate(rows):
        a = r[4]
        rot[i] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    pos = np.array([r[1:4] for r in rows], np.float64)
    scale = np.array([r[5] for r in rows], np.float32)
    lo = pos - 300 * scale[:, None].astype(np.float64)
    hi = pos + 300 * scale[:, None].astype(np.float64)
    unknown = np.array([not r[6] for r in rows])
    lo[unknown], hi[unknown] = np.nan, np.nan
    job = SimpleNamespace(
        seal_box_min=lo,
        seal_box_max=hi,
        seal_base=np.arange(n, dtype=np.uint32) + 0x1000,
        seal_model=np.array([r[0] for r in rows], np.int32),
        seal_scale=scale,
        seal_rotation=rot,
        seal_position=pos,
    )
    collides = gc._collides(gc._models_of(job.seal_model), job.seal_model)
    return rng, job, collides


def test_places_are_named_after_the_same_mesh_as_mesh_by_mesh():
    """The culling tests the candidate meshes' triangles all at once and keeps them placed for the
    cell's other places; each place gets the name the mesh-by-mesh test gave, also where two
    meshes are equally near above it (the first in seal_index)."""
    rng, job, collides = _naming_scene()
    world: dict = {}
    named = 0
    for trial in range(300):
        cx, cy = rng.uniform(0, 1500, 2)
        pts = np.column_stack([cx + rng.uniform(-80, 80, 30), cy + rng.uniform(-80, 80, 30), rng.uniform(0, 150, 30)])
        pts = pts[: int(rng.integers(1, 31))]
        for mask in (collides, None):
            want = _above_mesh_by_mesh(job, pts, mask)
            assert gc._above(job, pts, mask) == want, trial
            if mask is collides:
                assert gc._above(job, pts, mask, world) == want, trial
            named += bool(want)
    assert named > 100
    # the tie under the three same roofs: the first of them
    pts = np.array([[3000.0, 3000.0, 0.0], [3010.0, 2990.0, 0.0]])
    assert gc._above(job, pts, collides) == _above_mesh_by_mesh(job, pts, collides) == int(job.seal_base[60])


def _places_every(job, points, collides) -> list[dict]:
    """grasscull._places the plain way: every place named (mesh by mesh), then the most
    blades first and the first PLACES_PER_CELL kept."""
    tile = np.floor(points[:, :2] / gc.PLACE_TILE).astype(np.int64)
    keys, inv = np.unique(tile, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    parent = list(range(len(keys)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    where = {(int(x), int(y)): i for i, (x, y) in enumerate(keys.tolist())}
    for i, (x, y) in enumerate(keys.tolist()):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = where.get((x + dx, y + dy))
                if j is not None:
                    a, b = find(i), find(j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    group = np.array([find(i) for i in range(len(keys))])[inv]
    out = []
    lo, hi = job.seal_box_min, job.seal_box_max
    for g in np.unique(group):
        p = points[group == g]
        cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())
        z = float(np.median(p[:, 2]))
        form = _above_mesh_by_mesh(job, p, collides)
        if not form:
            inside_ = (lo[:, 0] <= cx) & (hi[:, 0] >= cx) & (lo[:, 1] <= cy) & (hi[:, 1] >= cy)
            inside_ &= (lo[:, 2] <= z + gc.PLACE_TILE) & (hi[:, 2] >= z)
            k = np.flatnonzero(inside_ & collides & np.isfinite(lo[:, 0]))
            if len(k):
                area = (hi[k, 0] - lo[k, 0]) * (hi[k, 1] - lo[k, 1])
                form = int(job.seal_base[k[int(np.argmin(area))]])
        out.append({'blades': int(len(p)), 'x': round(cx), 'y': round(cy), 'z': round(z), 'form': form})
    out.sort(key=lambda d: -d['blades'])
    return out[: gc.PLACES_PER_CELL]


def test_only_the_places_a_cell_keeps_are_named(monkeypatch):
    """_places names only its PLACES_PER_CELL places with the most blades; the list is
    the one naming every place and keeping those gave."""
    rng, job, collides = _naming_scene()
    for trial in range(5):
        groups = []
        for k, n in enumerate(rng.integers(1, 9, 40)):
            x, y = 520.0 * (k % 5), 520.0 * (k // 5)
            groups.append(
                np.column_stack([x + rng.uniform(0, 200, n), y + rng.uniform(0, 200, n), rng.uniform(0, 100, n)])
            )
        pts = np.concatenate(groups)
        calls: list = []
        real = gc._above
        monkeypatch.setattr(gc, '_above', lambda *a, real=real, calls=calls: calls.append(1) or real(*a))
        got = gc._places(job, pts, collides)
        monkeypatch.setattr(gc, '_above', real)
        assert len(calls) == len(got) == gc.PLACES_PER_CELL < 40, trial
        assert got == _places_every(job, pts, collides), trial
        assert any(d['form'] for d in got)


def test_the_report_times_the_parts_of_the_sealed_test(hall_scene, tmp_path):
    """The cull report's phases split the sealed-space test into its meshes, its land,
    in Rust its geometry, grid and sky test (every pass whose answers were used), naming the
    places, and each cell's whole time ('busy')."""
    more = _bent_more()
    parts = ('seal_models', 'seal_land', 'seal', 'seal_geometry', 'seal_grid', 'seal_sky', 'places', 'busy')
    rust.configure('on')
    try:
        strong = _cull(hall_scene, tmp_path / 'strong', more=more, sealed=True, land=hall_scene[4], hidden=True)
        medium = _cull(hall_scene, tmp_path / 'medium', more=more, sealed=True, land=hall_scene[4])
        light = _cull(hall_scene, tmp_path / 'light')
    finally:
        rust.configure(rust.DEFAULT_MODE)
    assert all(strong.phases.get(name, -1) >= 0 for name in parts), strong.phases
    assert strong.phases['busy'] + 0.01 >= strong.phases['seal'] + strong.phases['seal_land']
    assert medium.phases['seal_sky'] == 0 and all(name in medium.phases for name in parts)
    assert 'busy' in light.phases and not {'seal', 'seal_land', 'places'} & set(light.phases)
    # the Python reference's answers (also what the check uses): no Rust parts
    for mode in ('off', 'check'):
        rust.configure(mode)
        try:
            python = _cull(hall_scene, tmp_path / mode, more=more, sealed=True, land=hall_scene[4], hidden=True)
        finally:
            rust.configure(rust.DEFAULT_MODE)
        assert 'seal_geometry' not in python.phases and python.phases['seal'] >= 0, mode


def _wide_lands(hall_scene):
    """Flat land on every cell up to two out (a widened grid reaches them)."""
    return {(x, y): hall_scene[4][(0, 0)] for x in range(-2, 3) for y in range(-2, 3)}


def test_a_building_past_the_narrow_grid_is_sealed_in_a_widened_one(hall_scene, tmp_path):
    more = (
        (
            'meshes\\test\\bighall.nif',
            boxes_nif(BIG_HALL),
            (BIG_FORM, (4900, 2050, 0), 0, 1.0),
            ((3700, 1600, -20), (6100, 2500, 616)),
        ),
    )
    big = {(x, y) for x in range(16, 4096, 32) for y in range(16, 4096, 32) if 3732 < x < 4096 and 1632 < y < 2468}
    hall = {(x, y) for x in range(16, 4096, 32) for y in range(16, 4096, 32) if 1408 < x < 2592 and 1558 < y < 2442}
    plain = _cull(hall_scene, tmp_path / 'plain', more=more)
    left = TC.culled_xy(tmp_path / 'plain')
    assert not (big & left) and plain.culled == len(left)
    outs = {}
    for mode in ('on', 'check', 'off'):
        rust.configure(mode)
        try:
            out = tmp_path / f'sealed_{mode}'
            report = _cull(hall_scene, out, more=more, sealed=True, land=_wide_lands(hall_scene))
            tally = rust.take() if mode == 'check' else None
        finally:
            rust.configure(rust.DEFAULT_MODE)
        outs[mode] = (out / grassgen.cell_file_name(0, 0)).read_bytes()
        removed = TC.culled_xy(out)
        got = report.sealed
        # the big hall's part in the cell goes (in a grid widened east), as the small hall's does
        assert big <= removed and hall <= removed, mode
        assert got['widened_cells'] == 1 and got['undecided'] == 0, (mode, got)
        # the widened grid sealed the big hall's part (the small hall's the narrow grid did)
        assert got['widened_blades'] == len({b for b in removed - left if b[0] > 3700}) > len(big) * 0.9
        assert got['blades'] == len(removed - left)
        if tally is not None:
            assert tally.get('seal_cells', {}).get('different', 0) == 0, tally
    assert outs['on'] == outs['check'] == outs['off']


def test_the_workers_read_the_meshes_from_the_placements_table(hall_scene, tmp_path):
    """Culled by workers (a pool of the culling's own, and the staging pool), the cells read
    their meshes from the placements table and give what one process gives; the table goes."""
    import os
    import tempfile
    from pathlib import Path

    from fo4grasslod.stagepool import StagingPool

    TC.lattice_cache(hall_scene[1], 1, 0)  # (the big hall's larger part: in the narrow grid there)
    more = (
        (
            'meshes\\test\\bighall.nif',
            boxes_nif(BIG_HALL),
            (BIG_FORM, (4900, 2050, 0), 0, 1.0),
            ((3700, 1600, -20), (6100, 2500, 616)),
        ),
    )
    kw = {'more': more, 'sealed': True, 'land': _wide_lands(hall_scene)}
    before = set(Path(tempfile.gettempdir()).glob('fo4grass_placements_*'))
    alone = _cull(hall_scene, tmp_path / 'alone', **kw)
    own = _cull(hall_scene, tmp_path / 'own', workers=2, **kw)
    pool = StagingPool(2)
    try:
        shared = _cull(hall_scene, tmp_path / 'shared', pool=pool, workers=2, **kw)
        folder = pool.folder
        if os.name != 'nt':  # (removed after the culling; on Windows its workers still map it)
            assert not list(folder.glob('placements_*'))
    finally:
        pool.close()
    names = sorted(p.name for p in (tmp_path / 'alone').glob('*.gid'))
    assert len(names) == 2
    for name, r in (('own', own), ('shared', shared)):
        assert [(tmp_path / name / n).read_bytes() for n in names] == [
            (tmp_path / 'alone' / n).read_bytes() for n in names
        ]
        assert r.sealed == alone.sealed and r.culled == alone.culled, name
    # cell (0, 0) needed the wider grid; cell (1, 0) holds the hall's larger part
    assert alone.sealed['widened_cells'] == 1 and alone.sealed['cells'] == 2
    assert not folder.exists() and set(Path(tempfile.gettempdir()).glob('fo4grass_placements_*')) == before


def test_a_space_past_the_widened_grid_stays_and_is_counted(hall_scene, tmp_path):
    more = (
        (
            'meshes\\test\\tunnel.nif',
            boxes_nif(TUNNEL),
            (TUNNEL_FORM, (2000, 3200, 0), 0, 1.0),
            ((-9000, 2992, -20), (13000, 3408, 336)),
        ),
    )
    tube = {(x, y) for x in range(16, 4096, 32) for y in range(16, 4096, 32) if 3016 < y < 3384}
    report = _cull(hall_scene, tmp_path / 'out', more=more, sealed=True, land=_wide_lands(hall_scene))
    removed = TC.culled_xy(tmp_path / 'out')
    assert not (tube & removed)
    got = report.sealed
    assert got['widened_cells'] == 1 and got['widened_blades'] == 0 and got['undecided'] == len(tube)
    # its places, named after the tunnel above them
    assert got['undecided_places'] and got['undecided_places'][0]['form'] == TUNNEL_FORM
    assert sum(pl['blades'] for pl in got['undecided_places']) == len(tube)
    # the cull report says so
    gc.write_report(report, tmp_path / 'r.json')
    saved = json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))['sealed']
    assert saved['undecided'] == len(tube) and saved['widened_cells'] == 1
    assert saved['undecided_places'][0]['teleport'][0] == 'cow Commonwealth 0 0'
    # with the sky test it goes: from inside, almost no line gets out of the tunnel (only those
    # low and along it), so it is hidden in the narrow grid already
    report = _cull(hall_scene, tmp_path / 'sky', more=more, sealed=True, land=_wide_lands(hall_scene), hidden=True)
    assert tube <= TC.culled_xy(tmp_path / 'sky')
    assert report.sealed['hidden'] == len(tube) and report.sealed['undecided'] == 0
    assert report.sealed['widened_cells'] == 0 and report.sealed['undecided_places'] == []


def test_without_land_the_sealed_test_is_not_run(hall_scene, tmp_path):
    lines = []
    stage, gids, models, rows, _lands = hall_scene
    report = gc.cull_cache(
        gids,
        tmp_path / 'out',
        placed(models, rows),
        {},
        [],
        gc.RaycastSettings(width=8.0),
        model_root=stage,
        log=lines.append,
        sealed=True,
    )
    assert not report.sealed and any('no land data' in m for m in lines)


def test_the_sealed_test_reads_the_meshes_of_its_wider_area(hall_scene, tmp_path):
    # the deck stands 1,200 units west of cell (1, 0): the grass test does not need it there,
    # the sealed-space test does
    stage, gids, models, rows, lands = hall_scene
    TC.lattice_cache(gids, 1, 0)
    near = gc._cell_candidates(placed(models, rows), [(1, 0)], 4.0)
    wide = gc._cell_candidates(placed(models, rows), [(1, 0)], 4.0, margin=sealed.SEAL_MARGIN)
    assert near[(1, 0)].tolist() == [] and wide[(1, 0)].tolist() == [1]
    # the widest grid reaches the hall too, 1,400 units further
    widest = gc._cell_candidates(placed(models, rows), [(1, 0)], 4.0, margin=sealed.WIDE_MARGIN)
    assert widest[(1, 0)].tolist() == [0, 1]


# ----------------------------------------------------------------------------- the setting
def test_the_culling_level_from_the_webui_and_cli_to_the_cull_request(tmp_path, monkeypatch, capsys):
    """Grass cache culling's level: Off, Light, Medium (sealed spaces) or Strong (and
    hidden grass; the default), from the page through the WebUI and the CLI to the cull."""
    import webui
    from fo4grasslod import cli, defaults, grasscull, pipeline, staging

    assert grasscull.CULL_LEVELS == ('off', 'light', 'medium', 'strong') and defaults.CULL_GRASS == 'strong'
    flags = [(False, False, False), (True, False, False), (True, True, False), (True, True, True)]
    assert [grasscull.cull_flags(v) for v in grasscull.CULL_LEVELS] == flags
    pairs = ((False, False), (True, False), (True, True), (False, True))
    assert [grasscull.cull_level(a, b) for a, b in pairs] == ['light', 'medium', 'strong', 'light']
    with pytest.raises(ValueError):
        grasscull.cull_flags('extreme')

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    base = {'fo4edit': str(fo4), 'generate_gid': True}

    def level(payload):
        cmd, _ = webui._validate_payload(payload)
        return cmd[cmd.index('--cull-grass') + 1]

    assert level(base) == 'strong'
    for v in grasscull.CULL_LEVELS:
        assert level({**base, 'cull_grass': v}) == level({**base, 'cull_grass': v.capitalize()}) == v
    with pytest.raises(ValueError, match='Grass cache culling must be Off, Light, Medium or Strong'):
        webui._validate_payload({**base, 'cull_grass': 'extreme'})
    # an on/off value is not a level
    for value in (True, False, 'true'):
        with pytest.raises(ValueError, match='Grass cache culling must be'):
            webui._validate_payload({**base, 'cull_grass': value})
    page = webui.HTML
    assert 'id="cull_grass"' in page and "cull_grass: $('cull_grass').value" in page
    assert '<option value="strong" selected>Strong</option>' in page
    assert 'cull_sealed' not in page and 'cull_hidden' not in page
    help_ = json.loads(webui.HELP_FILE.read_text(encoding='utf-8'))
    assert help_['cull_grass']['default'] == 'Strong' and set(help_['cull_grass']['off']) == {'no_generation'}
    assert 'cull_sealed' not in help_ and 'cull_hidden' not in help_
    assert all(f'{w} ' in help_['cull_grass']['text'] for w in ('Light', 'Medium', 'Strong'))
    assert 'seconds on' not in help_['cull_grass']['text']  # (no timing for Medium and Strong)

    settings = tmp_path / 'settings.json'
    monkeypatch.setattr(webui, 'SETTINGS_FILE', settings)
    webui._save_settings({'cull_grass': 'medium'})
    saved = json.loads(settings.read_text(encoding='utf-8'))
    assert saved['cull_grass'] == 'medium' and 'cull_sealed' not in saved and 'cull_hidden' not in saved
    webui._save_settings({})
    assert json.loads(settings.read_text(encoding='utf-8'))['cull_grass'] == 'strong'
    settings.write_text(json.dumps({'cull_grass': 'light'}), encoding='utf-8')
    assert webui._load_settings()['cull_grass'] == 'light'
    # a value that is not a level: the default
    settings.write_text(json.dumps({'cull_grass': True, 'cull_sealed': True}), encoding='utf-8')
    assert webui._load_settings()['cull_grass'] == 'strong'

    seen = {}
    monkeypatch.setattr(cli, 'run_full_build', lambda *a, **k: seen.update(k) or (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setattr(cli, 'cleanup_xedit_artifacts', lambda exe: [])
    gen = ['--fo4edit', str(fo4), '--generate-gid']
    for args, want in (
        ([], flags[3]),
        (['--cull-grass', 'off'], flags[0]),
        (['--cull-grass', 'light'], flags[1]),
        (['--cull-grass', 'medium'], flags[2]),
        (['--cull-grass', 'strong'], flags[3]),
    ):
        with pytest.raises(SystemExit):
            cli.main([*gen, *args])
        assert (seen['cull_grass'], seen['cull_sealed'], seen['cull_hidden']) == want, args
    out = capsys.readouterr().out
    assert 'Grass cache culling: Strong (grass inside objects, sealed inside buildings and rocks, and under' in out
    assert 'Grass cache culling: Medium (grass inside objects and sealed inside buildings and rocks)' in out
    assert 'Grass cache culling: Light (grass inside objects); settings: ' in out
    for gone in ('--cull-sealed', '--cull-hidden', '--no-cull-grass'):
        with pytest.raises(SystemExit):
            cli.main([*gen, gone])
        assert 'unrecognized arguments' in capsys.readouterr().err
    with pytest.raises(SystemExit):  # (a level is needed)
        cli.main([*gen, '--cull-grass'])
    assert 'expected one argument' in capsys.readouterr().err

    class Stop(Exception):
        pass

    def fake_stage(_exe, _script, _gids, _stage, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(pipeline, 'stage_active_assets', fake_stage)
    for v in ('light', 'medium', 'strong'):
        g, s_, h = grasscull.cull_flags(v)
        with pytest.raises(Stop):
            pipeline.run_full_build(
                'fake.exe',
                'fake.pas',
                tmp_path,
                tmp_path / 'out',
                generate_gid=True,
                cull_grass=g,
                cull_sealed=s_,
                cull_hidden=h,
                quality='medium',
            )
        assert (seen['cull'].sealed, seen['cull'].hidden) == (s_, h)
    assert staging.CullRequest().sealed is False and staging.CullRequest().hidden is False


def hall_plugin(with_land: bool, more=()) -> bytes:
    """Test.esm: the grass, the hall's STAT, the Commonwealth with cell (0, 0) holding the hall
    and (optionally) a flat LAND; ``more``: (STAT form, model, bounds, REFR form, position) to
    place beside it."""
    body = TC.tes4()
    body += TC.group(
        b'GRAS',
        0,
        TC.record(
            b'GRAS',
            TC.GRASS,
            TC.sub(b'OBND', struct.pack('<6h', -20, -10, 0, 20, 10, 30))
            + TC.sub(b'MODL', b'Landscape\\Grass\\TestGrass.nif\0'),
        ),
    )
    stats = TC.stat(HALL_FORM, 'Test\\Hall.nif', bounds=(-600, -450, -20, 600, 450, 616))
    stats += b''.join(TC.stat(form, model, bounds=bounds) for form, model, bounds, _ref, _pos in more)
    body += TC.group(b'STAT', 0, stats)
    world = TC.record(b'WRLD', TC.WORLD, TC.sub(b'EDID', b'Commonwealth\0'))
    cell = TC.record(b'CELL', 0x11, TC.sub(b'XCLC', struct.pack('<iiI', 0, 0, 0)))
    temporary = TC.refr(0xA1, HALL_FORM, (2000, 2000, 0))
    temporary += b''.join(TC.refr(ref, form, pos) for form, _model, _bounds, ref, pos in more)
    if with_land:
        vhgt = struct.pack('<f', 0.0) + bytes(33 * 33) + bytes(3)
        temporary += TC.record(b'LAND', 0xA2, TC.sub(b'VHGT', vhgt))
    children = TC.group(0, 4, TC.group(0, 5, cell + TC.group(0x11, 6, TC.group(0x11, 9, temporary))))
    return body + TC.group(b'WRLD', 0, world + TC.group(TC.WORLD, 1, children))


@pytest.mark.parametrize('with_land', [True, False])
def test_staging_reads_the_land_and_reports_the_places(tmp_path, with_land):
    from fo4grasslod import staging
    from fo4grasslod.xedit_stage import CopyResult

    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    (data_dir / 'Test.esm').write_bytes(hall_plugin(with_land))
    stage = tmp_path / 'stage'
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    ini = tmp_path / 'GrassCull.ini'
    ini.write_text('Ray-cast-width = 8\n', encoding='utf-8')

    class Session:
        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data_dir))

        def copy(self, resources, allow_missing=False):
            for res in resources:
                if res == 'meshes\\test\\hall.nif':
                    p = staged_path(stage, res)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(boxes_nif(HALL))
            return CopyResult(tuple(resources), ())

    reports = tmp_path / 'reports'
    reports.mkdir()
    req = staging.CullRequest(str(ini), workers=1, report_dir=str(reports), sealed=True)
    out, report = staging.cull_grass_cache(Session(), stage, gids, req)
    removed = TC.culled_xy(out)
    hall = {(x, y) for x in range(16, 4096, 32) for y in range(16, 4096, 32) if 1408 < x < 2592 and 1558 < y < 2442}
    # the places are in the cull report
    saved = json.loads((reports / gc.REPORT_NAME).read_text(encoding='utf-8'))['sealed']
    if not with_land:  # no land: every column is open, nothing is sealed
        assert not hall <= removed and report['sealed']['blades'] == 0
        assert saved['blades'] == 0 and saved['places'] == [] and saved['teleport_help']
        return
    assert hall <= removed and report['sealed']['blades'] > 0
    first = saved['places'][0]
    assert first['model'] == 'meshes\\test\\hall.nif' and first['teleport'][0] == 'cow Commonwealth 0 0'
    # without the test, the report's sealed part is empty
    staging.cull_grass_cache(Session(), stage, gids, staging.CullRequest(str(ini), workers=1, report_dir=str(reports)))
    assert json.loads((reports / gc.REPORT_NAME).read_text(encoding='utf-8'))['sealed'] == {}


def test_staging_reports_and_logs_the_hidden_places(tmp_path, capsys):
    from fo4grasslod import staging
    from fo4grasslod.xedit_stage import CopyResult

    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    bent = (BENT_FORM, 'Test\\Bent.nif', (-600, -450, -20, 600, 450, 616), 0xA3, (*BENT_AT, 0))
    (data_dir / 'Test.esm').write_bytes(hall_plugin(True, more=(bent,)))
    stage = tmp_path / 'stage'
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    ini = tmp_path / 'GrassCull.ini'
    ini.write_text('Ray-cast-width = 8\n', encoding='utf-8')
    meshes = {'meshes\\test\\hall.nif': boxes_nif(HALL), 'meshes\\test\\bent.nif': boxes_nif(BENT)}

    class Session:
        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data_dir))

        def copy(self, resources, allow_missing=False):
            for res in resources:
                if res in meshes:
                    p = staged_path(stage, res)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(meshes[res])
            return CopyResult(tuple(resources), ())

    reports = tmp_path / 'reports'
    reports.mkdir()
    for hidden in (False, True):
        req = staging.CullRequest(str(ini), workers=1, report_dir=str(reports), sealed=True, hidden=hidden)
        _out, report = staging.cull_grass_cache(Session(), stage, gids, req)
        text = capsys.readouterr().out
        whole = json.loads((reports / gc.REPORT_NAME).read_text(encoding='utf-8'))
        saved = whole['sealed']
        assert report['sealed']['places'][0]['form'] == HALL_FORM and saved['hidden_grass'] is hidden
        assert whole['level'] == report['level'] == ('strong' if hidden else 'medium')
        if not hidden:
            assert saved['hidden'] == 0 and saved['hidden_places'] == [] and 'blades hidden' not in text
            continue
        assert report['sealed']['hidden'] > 0 and saved['hidden'] == report['sealed']['hidden']
        first = saved['hidden_places'][0]
        assert first['model'] == 'meshes\\test\\bent.nif' and first['teleport'][0] == 'cow Commonwealth 0 0'
        assert 'hidden grass (under cover' in text
        assert (
            f"{first['blades']:>10,} blades hidden at x {first['x']}" in text and 'under meshes\\test\\bent.nif' in text
        )


def test_generation_hands_its_land_to_culling(tmp_path, monkeypatch):
    import test_worldspaces as TW

    from fo4grasslod import staging, worldspaces

    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    (data_dir / 'Test.esm').write_bytes(TW._plugin())
    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    names, paths = TW._order(data_dir)
    info = worldspaces.read_worlds(names, paths)
    plan = [('Coast', None, 0)] + [(c.edid, 'Coast', c.parent_use) for c in worldspaces.children_of(info, 'Coast')]
    lands: dict = {}
    staging.generate_grass_cache(
        TW._session(data_dir),
        tmp_path / 'stage',
        staging.GenerateRequest(workers=1, report_dir=str(tmp_path)),
        world='Commonwealth',
        more=lambda: plan,
        lands=lands,
    )
    assert sorted(lands) == ['coast', 'commonwealth', 'market'] and all(lands.values())
    order = staging._LoadOrder(names, paths, None)
    # read without the generation: the same land, the child's on its parent's
    assert staging.read_land(order, 'Commonwealth') == lands['commonwealth']
    assert staging.read_land(order, 'Market', 'Coast', dict((w, u) for w, _p, u in plan)['Market']) == lands['market']
    assert lands['market'] == {xy: ref for xy, ref in lands['coast'].items() if xy in lands['market']}


def test_staging_with_sealed_spaces_generates_culls_and_lists_each_worldspace(tmp_path, monkeypatch):
    """The staging of two worldspaces and a child with the generation and Sealed spaces: each
    worldspace's culling gets the land the generation read (the child its parent's) and reports
    its places in its cull report; with nothing sealed the
    culled cache is the one culled without the test."""
    import test_cache_folders as CF
    import test_worldspaces as TW

    from fo4grasslod import staging

    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    data = tmp_path / 'Data'
    data.mkdir()
    (data / 'Test.esm').write_bytes(TW._culling_plugin())
    got = {}
    for sealed_on in (False, True):
        stage = tmp_path / f'stage{sealed_on}'
        target = tmp_path / f'grass{sealed_on}'
        reports = tmp_path / f'r{sealed_on}'
        monkeypatch.setattr(staging, 'open_copy_session', CF._fake_session(data, stage))
        reports.mkdir()
        staged = staging.stage_active_assets(
            'fake.exe',
            'fake.pas',
            '',
            stage,
            worlds=('Commonwealth', 'Coast'),
            resources='xedit',
            generate=staging.GenerateRequest(workers=1, report_dir=str(reports)),
            cull=staging.CullRequest(workers=1, report_dir=str(reports), target_dir=str(target), sealed=sealed_on),
        )
        got[sealed_on] = {p.name: p.read_bytes() for p in target.iterdir()}
        names = ('cull_report.json', 'cull_report_Coast.json', 'cull_report_Market.json')
        if not sealed_on:
            assert 'cull_land' not in staged.timings
            assert all(json.loads((reports / n).read_text(encoding='utf-8'))['sealed'] == {} for n in names)
            continue
        for name in names:
            sealed_part = json.loads((reports / name).read_text(encoding='utf-8'))['sealed']
            assert sealed_part['blades'] == 0 and sealed_part['places'] == [] and sealed_part['teleport_help']
        assert 'cull_land' not in staged.timings  # (the generation's land was used)
    assert got[True] == got[False] and len(got[True]) == 3


def test_places_too_small_for_the_report_are_not_named(hall_scene, tmp_path, monkeypatch):
    """A place with fewer blades than the PLACES_KEPT with the most of the cells culled before has
    cannot be in the report: it is not named (_Job.places_floor), and the report is the one
    naming every place gives."""
    rng, job, collides = _naming_scene()
    for trial in range(5):
        groups = []
        for k, n in enumerate(rng.integers(1, 9, 40)):
            x, y = 520.0 * (k % 5), 520.0 * (k // 5)
            groups.append(
                np.column_stack([x + rng.uniform(0, 200, n), y + rng.uniform(0, 200, n), rng.uniform(0, 100, n)])
            )
        pts = np.concatenate(groups)
        every = gc._places(job, pts, collides)
        floor = every[len(every) // 2]['blades']
        calls: list = []
        real = gc._above
        monkeypatch.setattr(gc, '_above', lambda *a, real=real, calls=calls: calls.append(1) or real(*a))
        got = gc._places(job, pts, collides, floor=floor)
        monkeypatch.setattr(gc, '_above', real)
        assert got == [p for p in every if p['blades'] >= floor] and len(calls) == len(got) < len(every), trial
    # the floor: the fewest blades of the PLACES_KEPT with the most, of each kind (0 until there
    # are that many)
    ended = gc._Ended(3)
    ended({'culled': 0, 'places': [{'blades': b} for b in range(1, gc.PLACES_KEPT)]})
    assert ended.floor() == (0, 0, 0)
    ended({'culled': 0, 'places': [{'blades': 50}, {'blades': 500}], 'hidden_places': [{'blades': 7}]})
    assert ended.floor() == (2, 0, 0)
    # a culling with it: the report is the one naming every place gives
    TC.lattice_cache(hall_scene[1], 1, 0)
    more = (
        (
            'meshes\\test\\bighall.nif',
            boxes_nif(BIG_HALL),
            (BIG_FORM, (4900, 2050, 0), 0, 1.0),
            ((3700, 1600, -20), (6100, 2500, 616)),
        ),
    )
    kw = {'more': more, 'sealed': True, 'land': _wide_lands(hall_scene)}
    monkeypatch.setattr(gc, 'PLACES_KEPT', 1)
    floored = _cull(hall_scene, tmp_path / 'floored', **kw)
    monkeypatch.setattr(gc._Ended, 'floor', lambda self: (0, 0, 0))
    every = _cull(hall_scene, tmp_path / 'every', **kw)
    assert floored.sealed == every.sealed and len(floored.sealed['places']) == 1
