"""LOD density: thin the LOD's grass cards before the bake, densest areas first.

Every placement of the grass cache gets a LOD card. Most of them overlap a card of the same grass
(94.9% in a full Commonwealth cache), so a LOD of all of them spends triangles on cards that hide
each other. This module picks which cards the LOD keeps. It changes only the copy of the cache the
LOD is built from (``<staging>/LodGrass``); the cache the game loads is never touched.

Method: weighted sample elimination (Yuksel, "Sample Elimination for Generating Poisson Disk Sample
Sets", Eurographics 2015), with three changes:

* A card's weight is the sum over the cards of its own grass type within three footprint radii.
  An overlapping card counts by the share of the footprint the two cover together (1 for two
  cards on one spot, 0 for cards that just touch), and every card within reach adds
  ``neighbour_weight * (1 - d / reach) ** 2``.
* The weight is multiplied by how densely grass covers the area around the card (all types:
  the footprints' area over a 512-unit tile, ``** area_density``) and its game cell
  (``** cell_density``). Dense areas and dense cells are thinned more than sparse ones.
  Both densities fall as cards are removed, so a thinned area stops being dense.
* Cards are removed in rounds, not one at a time: each round takes the highest priorities, but
  never two cards of one type within reach of each other, so a cluster loses its cards one by one
  as the weights fall. The rounds are deterministic (ties go by a hash of the position).

``density`` is the share of all the LOD's cards in the worldspace that is kept, not a share per
cell. Lone cards (no card of their type within reach in the cache) have weight 0; with
``protect_lone`` they are never removed. ``type_balance`` is the share of the overall density
every type keeps at least (0: one ranking for all types, so the densest types lose most; 1: every
type keeps exactly the overall share). ``remove_duplicates`` first drops cards of one type on the
same spot (the cache's half-float positions put about 4% of the blades on a spot another blade of
their type already has).
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .gid import CELL_SIZE, WORLDSPACE, block_positions, discover_gid_files, encode_gid_raw, filter_block, read_gid_raw

REACH_RADII = 3.0  # neighbours count within this many footprint radii
AREA_TILE = 512.0  # game units: the area weighting tile
DUPLICATE_DISTANCE = 0.5  # game units: cards of one type closer than this are on the same spot
BATCH_SHARE = 0.03  # each round takes at most this share of the cards that may still go
MIN_BATCH = 1024
PAIR_CHUNK = 2_000_000  # candidate pairs looked at in one go when finding neighbours (per thread)
LOD_FOLDER = 'LodGrass'


def lod_folder(world: str = WORLDSPACE, level: int = 4) -> str:
    """The staging folder of a worldspace's LOD copy of the cache: LodGrass (the Commonwealth),
    LodGrass_<editor ID> (another); the LOD8 level's: LodGrass8, LodGrass8_<editor ID>."""
    name = LOD_FOLDER if level == 4 else f'{LOD_FOLDER}{level}'
    return name if world.lower() == WORLDSPACE.lower() else f'{name}_{world}'


@dataclass(frozen=True)
class ThinSettings:
    density: float = 1.0  # share kept, 0.1-1.0; 1.0 = thinning off
    area_density: float = 2.0
    cell_density: float = 2.0
    type_balance: float = 0.0  # 0-1
    neighbour_weight: float = 0.15  # 0-0.5
    footprint_size: float = 1.0  # 0.5-1.5
    protect_lone: bool = True
    remove_duplicates: bool = True

    @property
    def active(self) -> bool:
        return self.density < 1.0

    @classmethod
    def from_visual(cls, v) -> ThinSettings:
        return cls(
            density=v.lod4_share / 100.0,
            area_density=float(v.area_density),
            cell_density=float(v.cell_density),
            type_balance=float(v.type_balance) / 100.0,
            neighbour_weight=float(v.neighbour_weight) / 100.0,
            footprint_size=float(v.footprint_size) / 100.0,
            protect_lone=bool(v.protect_lone),
            remove_duplicates=bool(v.remove_duplicates),
        )


@dataclass
class ThinReport:
    settings: dict = field(default_factory=dict)
    cards: int = 0  # LOD cards in the cache
    target: int = 0  # cards the density asks to keep
    kept: int = 0
    duplicates_removed: int = 0
    lone: int = 0  # cards with no card of their type within reach
    thinned: int = 0  # removed by the ranking (not counting duplicates)
    short: int = 0  # cards kept above the target because nothing else could go
    rounds: int = 0
    seconds: float = 0.0
    cells: int = 0
    cells_changed: int = 0
    by_model: dict = field(default_factory=dict)  # model -> {'cards', 'kept'}
    # seconds of each part: reading the cache, choosing the cards, counting, writing
    phases: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def text(self, label: str = 'LOD density', of: int | None = None) -> str:
        """``of``: the grass cards the share is of (LOD8: the cache's, not the LOD4 cards it thinned)."""
        total = self.cards if of is None else of
        share = 100.0 * self.kept / total if total else 100.0
        s = (
            f'{label}: kept {self.kept:,} of {total:,} grass cards ({share:.1f}%); '
            f'{self.duplicates_removed:,} duplicates, {self.thinned:,} thinned; '
            f'{self.lone:,} lone cards'
        )
        if self.short:
            s += f'; {self.short:,} more than the target kept (nothing else could go)'
        return s + f'; {self.seconds:.0f} s'


def footprint_radius(mesh) -> float:
    """Radius of a card's footprint on the ground: a quarter of the model's width plus depth."""
    v = np.asarray(mesh.vertices, np.float64)
    if not len(v):
        return 0.0
    return float((np.ptp(v[:, 0]) + np.ptp(v[:, 1])) / 4.0)


def stable_hash(x: np.ndarray, y: np.ndarray, salt: np.ndarray) -> np.ndarray:
    """A deterministic number in [0, 1) per position, for ties."""
    qx = np.round(np.asarray(x, np.float64) * 8.0).astype(np.int64)
    qy = np.round(np.asarray(y, np.float64) * 8.0).astype(np.int64)
    h = (qx * 73856093) ^ (qy * 19349663) ^ (np.asarray(salt, np.int64) * 83492791)
    h = (h ^ (h >> 13)) * 0x5BD1E995
    return ((h ^ (h >> 15)) & 0xFFFFFF).astype(np.float64) / float(1 << 24)


# ----------------------------------------------------------------------------- neighbours
NEIGHBOUR_CELLS = ((0, 0), (1, -1), (1, 0), (1, 1), (0, 1))  # a card's own grid cell, and half of those around it


def _stable_order(key: np.ndarray) -> np.ndarray:
    """``np.argsort(key, kind='stable')`` of non-negative numbers below 2**32, as two radix
    sorts of 16 bits (no comparisons)."""
    if len(key) and int(key.max()) < (1 << 32):
        low = np.argsort((key & 0xFFFF).astype(np.uint16), kind='stable')
        if int(key.max()) < (1 << 16):
            return low
        return low[np.argsort((key >> 16)[low].astype(np.uint16), kind='stable')]
    return np.argsort(key, kind='stable')


class _Grid:
    """One type's cards on a grid of squares as wide as the reach, in the order of their squares
    (and in the cards' own order within a square)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, reach: float):
        self.reach = reach
        self.n = len(x)
        cx = np.floor(x / reach).astype(np.int64)
        cy = np.floor(y / reach).astype(np.int64)
        cx -= cx.min()
        cy -= cy.min()
        self.span = int(cy.max()) + 3
        key = (cx + 1) * self.span + (cy + 1)
        # (int32 card indices: half the memory of the pair lists while they are built)
        self.order = _stable_order(key).astype(np.int32)
        sk = key[self.order]
        self.sx, self.sy = x[self.order], y[self.order]
        # The squares that hold cards: their keys and where their cards start and end.
        change = np.flatnonzero(sk[1:] != sk[:-1]) + 1
        self.first = np.concatenate(([0], change))
        self.last = np.concatenate((change, [self.n]))
        self.keys = sk[self.first]

    def pairs(self, dx: int, dy: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The pairs of every card with the cards of the square (dx, dy) from its own that are
        closer than the reach: (i, j, distance) pieces, i < j in the cards' order."""
        n, reach = self.n, self.reach
        sizes = self.last - self.first
        if dx == 0 and dy == 0:
            # same square: each pair once (a card with those after it)
            lo = np.arange(1, n + 1)
            cnt = np.repeat(self.last, sizes) - lo
        else:
            target = self.keys + (dx * self.span + dy)
            at = np.minimum(np.searchsorted(self.keys, target), len(self.keys) - 1)
            there = self.keys[at] == target
            lo = np.repeat(np.where(there, self.first[at], 0), sizes)
            cnt = np.repeat(np.where(there, sizes[at], 0), sizes)
        cum = np.cumsum(cnt)
        limit = reach * reach * (1.0 + 1e-9)
        out = []
        start = 0
        while start < n:
            # Cards [start, stop) give at most about PAIR_CHUNK candidates.
            base = cum[start - 1] if start else 0
            stop = int(np.searchsorted(cum, base + PAIR_CHUNK, 'right'))
            stop = max(stop, start + 1)
            c = cnt[start:stop]
            total = int(c.sum())
            if total:
                ii = np.repeat(np.arange(start, stop), c)
                jj = np.repeat(lo[start:stop] - (np.cumsum(c) - c), c) + np.arange(total)
                ex = np.repeat(self.sx[start:stop], c) - self.sx[jj]
                ey = np.repeat(self.sy[start:stop], c) - self.sy[jj]
                # The exact distance only where the squared one comes near the reach (a
                # distance past the reach by more than rounding is never below it).
                maybe = ex * ex + ey * ey < limit
                ex, ey, ii, jj = ex[maybe], ey[maybe], ii[maybe], jj[maybe]
                d = np.hypot(ex, ey)
                near = d < reach
                a, b = self.order[ii[near]], self.order[jj[near]]
                out.append((np.minimum(a, b), np.maximum(a, b), d[near]))
            start = stop
        return out


def neighbour_pairs(x: np.ndarray, y: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair (i < j in the input order) closer than ``reach``: (i, j, distance).
    Not used by the build: the tests check the fast paths' pairs against it."""
    empty = (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float64))
    if len(x) < 2 or reach <= 0:
        return empty
    grid = _Grid(x, y, reach)
    found = [piece for dx, dy in NEIGHBOUR_CELLS for piece in grid.pairs(dx, dy)]
    if not found:
        return empty
    return tuple(np.concatenate([f[k] for f in found]) for k in range(3))


def pair_weight(d: np.ndarray, r: np.ndarray, neighbour_weight: float) -> np.ndarray:
    """What a neighbour at distance ``d`` adds to a card's weight (footprint radius ``r``)."""
    q = np.clip(d / (2.0 * r), 0.0, 1.0)
    lens = (2.0 * r * r * np.arccos(q) - 0.5 * d * np.sqrt(np.maximum(4.0 * r * r - d * d, 0.0))) / (np.pi * r * r)
    t = np.clip(1.0 - d / (REACH_RADII * r), 0.0, 1.0)
    return lens + neighbour_weight * t * t


# ----------------------------------------------------------------------------- density grids
class _Coverage:
    """Grass coverage (footprint area over tile area) on a grid of square tiles, sampled
    bilinearly between tile centres, and lowered as cards are removed."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        area: np.ndarray,
        tile: float,
        sampled: bool = True,
        pool=None,
        into: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        """``into``: arrays to keep each card's (u, v, corner) in (they are made otherwise)."""
        self.tile = tile
        n = len(x)
        # (the lowest and highest tile are those of the lowest and highest position)
        self.x0 = int(np.floor(x.min() / tile)) - 1
        self.y0 = int(np.floor(y.min() / tile)) - 1
        columns = int(np.floor(x.max() / tile)) - self.x0 + 2
        self.rows = int(np.floor(y.max() / tile)) - self.y0 + 2
        self.grid = np.zeros((columns, self.rows))
        # Each card's tile as an index into the flat grid.
        self.cell = np.empty(n, np.int32)
        self.corner = self.u = self.v = None
        if sampled:
            # What every sample needs, worked out once: the lower-left tile centre (flat index)
            # and the card's place between the four centres around it.
            self.u, self.v, self.corner = into or (np.empty(n), np.empty(n), np.empty(n, np.int32))

        def place(s, e):
            # (a stretch of cards at a time: the numbers in between stay small)
            for b in range(s, e, BLOCK):
                xs, ys = x[b : min(e, b + BLOCK)], y[b : min(e, b + BLOCK)]
                ix = np.floor(xs / tile).astype(np.int64) - self.x0
                iy = np.floor(ys / tile).astype(np.int64) - self.y0
                self.cell[b : b + len(xs)] = ix * self.rows + iy
                if sampled:
                    fx = xs / tile - 0.5 - self.x0
                    fy = ys / tile - 0.5 - self.y0
                    lx = np.floor(fx)
                    ly = np.floor(fy)
                    self.u[b : b + len(xs)] = fx - lx
                    self.v[b : b + len(xs)] = fy - ly
                    self.corner[b : b + len(xs)] = lx.astype(np.int64) * self.rows + ly.astype(np.int64)

        _map_pieces(pool, n, place)
        np.add.at(self.grid.ravel(), self.cell, area / (tile * tile))
        total = self.grid.sum()
        # The coverage the average card sits in (each tile weighted by its own coverage).
        self.ref = float((self.grid * self.grid).sum() / total) if total > 0 else 1.0

    def remove(self, idx: np.ndarray, area: np.ndarray) -> None:
        np.add.at(self.grid.ravel(), self.cell[idx], -area[idx] / (self.tile * self.tile))

    def factor(self, idx: np.ndarray, power: float) -> np.ndarray:
        if power == 0.0:
            return np.ones(len(idx))
        return self.factor_of(self.corner[idx], self.u[idx], self.v[idx], power)

    def factor_of(self, c: np.ndarray, u: np.ndarray, v: np.ndarray, power: float) -> np.ndarray:
        """``factor`` of cards given what is kept for them: corner, u and v."""
        if power == 0.0:
            return np.ones(len(c))
        g = self.grid.ravel()
        ou, ov = 1 - u, 1 - v
        d = g[c] * ou * ov + g[c + self.rows] * u * ov + g[c + 1] * ou * v + g[c + (self.rows + 1)] * u * v
        return (np.maximum(d, 0.0) / self.ref) ** power


# What a card's priority is worked out from, side by side: a round reads the cards it looks at
# from one place each instead of seven.
PRIORITY_RECORD = np.dtype(
    [('weight', 'f8'), ('ru', 'f8'), ('rv', 'f8'), ('cu', 'f8'), ('cv', 'f8'), ('rc', 'i4'), ('cc', 'i4')]
)


# ----------------------------------------------------------------------------- parallel parts
THREADS_MAX = 8  # threads for the per-card arithmetic of a round (numpy releases the GIL)
THREAD_CHUNK = 262_144  # cards per piece of work
BLOCK = 32_768  # cards per step of the per-card arithmetic
IO_THREADS = 8  # threads reading and writing cache files
WEIGHT_PIECE = 1 << 21  # pairs weighed at a time
ADJACENCY_PIECE = 1 << 24  # pair ends sorted at a time
ADJACENCY_THREADS = 2  # ranges of cards sorted at once (each holds its own keys)
# after the first round, a round works out the priority only of the cards that can be
# among its highest (see _Rounds). False: of every card that may still go, as before.
LAZY = True
LAZY_SLACK = 1e-9  # a priority counts as no higher than (1 + this) times an earlier one
HOT_SHARE = 0.9  # cards within this share of a round's threshold are looked at again next round
LAZY_STEP = 0.95  # each next level tried for a round's threshold, as a share of the one before


def _threads() -> int:
    return max(1, min(THREADS_MAX, os.cpu_count() or 1))


PAIR_PIECE = 16_384  # cards per piece of work when a piece visits the cards' pairs


def _pieces(n: int, pool, piece: int = THREAD_CHUNK) -> list[tuple[int, int]]:
    if pool is None or n < 2 * piece:
        return [(0, n)]
    step = max(piece, -(-n // (4 * _threads())))
    return [(s, min(n, s + step)) for s in range(0, n, step)]


def _map_pieces(pool, n: int, fn, piece: int = THREAD_CHUNK) -> None:
    """``fn(start, stop)`` over [0, n) in pieces, on ``pool`` when there is one. Every piece
    writes its own part of the result, so the result is the same for any number of threads."""
    pieces = _pieces(n, pool, piece)
    if len(pieces) == 1:
        fn(0, n)
        return
    for f in [pool.submit(fn, s, e) for s, e in pieces]:
        f.result()


# ----------------------------------------------------------------------------- adjacency
class _Adjacency:
    """The pairs of every card (both ends), for the rounds to visit only the cards they touch
    instead of every pair. ``pairs(nodes)`` gives the pair indices of those cards."""

    def __init__(self, pi: np.ndarray, pj: np.ndarray, n: int, degree: np.ndarray | None = None, pool=None):
        p = len(pi)
        bits = max(1, (p - 1).bit_length())
        if (max(n, 1) - 1).bit_length() + bits > 62:
            raise ValueError('too many grass cards for LOD density')
        if degree is None:
            degree = np.bincount(pi, None, n) + np.bincount(pj, None, n)
        self.start = np.zeros(n + 1, np.int64)
        np.cumsum(degree, out=self.start[1:])
        self.entries = np.empty(2 * p, np.int32)
        # (card << bits | pair) keys sorted, so every card's pairs end up together in pair order;
        # a range of cards at a time, to keep the memory down. Every range fills its own part
        # of ``entries``, so a few are done at once.
        mask = (1 << bits) - 1
        parts = max(1, -(-2 * p // ADJACENCY_PIECE))
        bounds = np.linspace(0, n, parts + 1).astype(np.int64)

        def fill(lo, hi):
            first, last = int(self.start[lo]), int(self.start[hi])
            keys = np.empty(last - first, np.int64)
            inside = np.empty(p, bool)
            below = np.empty(p, bool)
            at = 0
            for ends in (pi, pj):
                np.greater_equal(ends, lo, out=inside)
                np.less(ends, hi, out=below)
                inside &= below
                found = np.flatnonzero(inside)
                part = keys[at : at + len(found)]
                part[:] = ends[found]
                part <<= bits
                part |= found
                at += len(found)
                del found
            del inside, below
            keys.sort()
            keys &= mask
            self.entries[first:last] = keys

        ranges = [(int(lo), int(hi)) for lo, hi in zip(bounds[:-1], bounds[1:]) if lo != hi]
        if pool is None or len(ranges) < 2:
            for lo, hi in ranges:
                fill(lo, hi)
        else:
            for at in range(0, len(ranges), ADJACENCY_THREADS):
                for f in [pool.submit(fill, lo, hi) for lo, hi in ranges[at : at + ADJACENCY_THREADS]]:
                    f.result()

    def pairs(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(pair indices, position in ``nodes`` of the card each was found under)."""
        lo = self.start[nodes]
        lens = self.start[nodes + 1] - lo
        total = int(lens.sum())
        if not total:
            return np.empty(0, np.int32), np.empty(0, np.int64)
        owner = np.repeat(np.arange(len(nodes)), lens)
        at = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens - lo, lens)
        return self.entries[at], owner


# ----------------------------------------------------------------------------- elimination
def eliminate(
    x: np.ndarray,
    y: np.ndarray,
    kind: np.ndarray,
    radius: np.ndarray,
    settings: ThinSettings,
    *,
    salt: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Which cards to keep. ``kind``: grass type per card (int); ``radius``: footprint radius per
    card. Returns (keep mask, counts)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    kind = np.asarray(kind, np.int64)
    radius = np.asarray(radius, np.float64)
    n = len(x)
    keep = np.ones(n, bool)
    info = {'duplicates_removed': 0, 'lone': 0, 'thinned': 0, 'short': 0, 'rounds': 0, 'target': n}
    if n == 0:
        return keep, info
    target = int(round(settings.density * n))
    info['target'] = target
    if not settings.active:
        return keep, info
    threads = _threads()
    # the Rust code (the Rust code setting): this function is its reference
    from . import rust

    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            got = rust.thin(x, y, kind, radius, settings, salt, target, threads)
        except rust.Unavailable as e:
            err = str(e)
        tn = time.perf_counter() - t
    if got is not None and use == 'on':
        alive, counts = got
        info.update({k: counts[k] for k in ('duplicates_removed', 'lone', 'thinned', 'short', 'rounds', 'evaluations')})
        rust.record('lod_density', verdict='used', rust_seconds=tn, cards=n, pairs=counts['pairs'])
        return alive, info
    t = time.perf_counter()
    if threads > 1:
        with ThreadPoolExecutor(threads, thread_name_prefix='lod-density') as pool:
            alive, info = _eliminate(x, y, kind, radius, settings, salt, keep, info, target, pool)
    else:
        alive, info = _eliminate(x, y, kind, radius, settings, salt, keep, info, target, None)
    tp = time.perf_counter() - t
    if use != 'off':
        if got is None:
            rust.record('lod_density', verdict=f'python: {err}', python_seconds=tp, cards=n)
        else:
            mine, counts = got
            differ = int(np.count_nonzero(mine != alive))
            names = ('duplicates_removed', 'lone', 'thinned', 'short', 'rounds')
            other = [k for k in names if counts[k] != info[k]]
            rust.record(
                'lod_density',
                verdict='same' if not differ and not other else 'DIFFERENT',
                python_seconds=tp,
                rust_seconds=tn,
                cards=n,
                pairs=counts['pairs'],
                cards_differ=differ,
                counts_differ=', '.join(f'{k} {info[k]} / {counts[k]}' for k in other),
            )
    return alive, info


def _type_grid(x, y, idx, rk):
    """One grass type's cards laid out for the neighbour search (None: no pair possible)."""
    if len(idx) < 2 or REACH_RADII * rk <= 0:
        return None
    return _Grid(x[idx], y[idx], REACH_RADII * rk), idx.astype(np.int32)


def _type_pairs(grid, index, rk, settings, dx, dy):
    """The pairs of one grass type with the square (dx, dy) (indices into all cards), their
    weights and the duplicates among them, as pieces in the pairs' order; int32 indices and
    float32 weights (a full cache has some 50 million pairs)."""
    out = []
    for a, b, d in grid.pairs(dx, dy):
        a, b = index[a], index[b]
        dup = None
        if settings.remove_duplicates:
            same = d < DUPLICATE_DISTANCE
            dup = (a[same], b[same])
        # The weights in pieces (the same numbers; less memory at once).
        w = np.empty(len(d), np.float32)
        for s in range(0, len(d), WEIGHT_PIECE):
            e = min(len(d), s + WEIGHT_PIECE)
            w[s:e] = pair_weight(d[s:e], np.full(e - s, rk), settings.neighbour_weight)
        out.append([a, b, w, dup])
    return out


def _by_kind(kind: np.ndarray):
    """(kinds, kind_index, cards): what ``np.unique(kind, return_inverse=True)`` gives, and per
    kind its cards in rising order (``np.nonzero(kind == k)[0]``), without sorting the cards
    when the kinds are small numbers."""
    n = len(kind)
    if n and int(kind.min()) >= 0 and int(kind.max()) < (1 << 16):
        present = np.bincount(kind, minlength=int(kind.max()) + 1) > 0
        kinds = np.flatnonzero(present).astype(kind.dtype)
        kind_index = (np.cumsum(present) - 1)[kind]
        # (a stable sort of 16-bit numbers is a radix sort: no comparisons)
        order = np.argsort(kind_index.astype(np.uint16), kind='stable')
        ends = np.cumsum(np.bincount(kind_index, minlength=len(kinds)))
        return kinds, kind_index, [order[s:e] for s, e in zip(np.concatenate(([0], ends[:-1])), ends)]
    kinds, kind_index = np.unique(kind, return_inverse=True)
    return kinds, kind_index, [np.nonzero(kind == k)[0] for k in kinds]


def _priority_order(pt: np.ndarray, h: np.ndarray, cards: np.ndarray) -> np.ndarray:
    """``np.lexsort((cards, h[cards], pt))``: by priority, then the position hash, then the
    index. One sort by priority; only equal priorities are then put in order."""
    order = np.argsort(pt)
    sp = pt[order]
    same = sp[1:] == sp[:-1]
    if same.any():
        tied = np.zeros(len(sp), bool)
        tied[1:] |= same
        tied[:-1] |= same
        at = np.flatnonzero(tied)
        sub = order[at]
        order[at] = sub[np.lexsort((cards[sub], h[cards[sub]], pt[sub]))]
    return order


def _limit_bits(limits: np.ndarray) -> np.ndarray:
    """Limits as float32 numbers no lower than they are (negative ones as 0), as their bits:
    whole numbers in the limits' order."""
    low = np.maximum(limits, 0.0) + 0.0
    with np.errstate(over='ignore'):  # (past float32: infinite, still no lower)
        as32 = low.astype(np.float32)
    short = as32 < low
    as32[short] = np.nextafter(as32[short], np.float32(np.inf))
    return as32.view(np.uint32)


class _Parked:
    """The cards a round does not look at, each with a limit its priority cannot pass (what it
    was when last worked out). ``cold``: never looked at since the first round, in the order of
    their limits (highest first), taken from the top; ``warm``: looked at since and put back."""

    def __init__(self, cards: np.ndarray, limits: np.ndarray):
        # Limit and card in one number each, so one plain sort puts them in order.
        key = (np.uint64(0xFFFFFFFF) - _limit_bits(limits).astype(np.uint64)) << np.uint64(32)
        key |= cards.astype(np.uint64)
        key.sort()
        self.cold = (key & np.uint64(0xFFFFFFFF)).astype(np.int32)
        self.cold_low = (key >> np.uint64(32)).astype(np.uint32)  # rising as the limits fall
        self.at = 0
        # Warm cards in a store that grows; one taken out keeps its place with no limit (NaN)
        # until the store is tidied.
        self.warm = np.empty(1024, np.int64)
        self.warm_limit = np.empty(1024)
        self.used = self.live = 0

    def __len__(self) -> int:
        return len(self.cold) - self.at + self.live

    def park(self, cards: np.ndarray, limits: np.ndarray) -> None:
        end = self.used + len(cards)
        if end > len(self.warm):
            if self.live + len(cards) <= len(self.warm) // 2:
                self._tidy(len(self.warm))
            else:
                self._tidy(max(2 * len(self.warm), 2 * (self.live + len(cards))))
            end = self.used + len(cards)
        self.warm[self.used : end] = cards
        self.warm_limit[self.used : end] = limits
        self.used = end
        self.live += len(cards)

    def _tidy(self, room: int) -> None:
        keep = ~np.isnan(self.warm_limit[: self.used])
        warm, limit = np.empty(room, np.int64), np.empty(room)
        self.used = self.live = int(keep.sum())
        warm[: self.used] = self.warm[: len(keep)][keep]
        limit[: self.used] = self.warm_limit[: len(keep)][keep]
        self.warm, self.warm_limit = warm, limit

    def _take_warm(self, at: np.ndarray) -> np.ndarray:
        got = self.warm[at]
        self.warm_limit[at] = np.nan
        self.live -= len(at)
        return got

    def reaching(self, level: float) -> np.ndarray:
        """Take out the cards whose limit is ``level`` or more."""
        if level > 0:
            reach = np.uint32(0xFFFFFFFF) - _limit_bits(np.array([level]))[0]
            end = max(self.at, int(np.searchsorted(self.cold_low, reach, 'right')))
        else:
            end = len(self.cold)
        got = [self.cold[self.at : end]]
        self.at = end
        if self.live:
            limits = self.warm_limit[: self.used]
            at = np.flatnonzero(limits >= level if level > -math.inf else ~np.isnan(limits))
            if len(at):
                got.append(self._take_warm(at))
        return np.concatenate(got)


def _eliminate(x, y, kind, radius, settings, salt, keep, info, target, pool):
    n = len(x)
    by = kind if salt is None else salt
    h = np.empty(n)

    def hash_piece(s, e):
        h[s:e] = stable_hash(x[s:e], y[s:e], by[s:e])

    _map_pieces(pool, n, hash_piece)
    r_eff = radius * float(settings.footprint_size)
    kinds, kind_index, cards_of = _by_kind(kind)

    # Same-type neighbours within reach, type by type. Each type's cards are laid out on a grid,
    # then each of the five squares a card is paired with is a piece of work of its own
    # (a large type is no longer one thread's work); the pieces are joined in the
    # order of the types and squares.
    jobs = []
    for idx in cards_of:
        rk = float(r_eff[idx[0]])
        if rk > 0:
            jobs.append((idx, rk))
    del cards_of
    run = pool.map if pool is not None else map
    grids = list(run(lambda j: _type_grid(x, y, j[0], j[1]), jobs))
    work = [
        (g[0], g[1], rk, dx, dy) for g, (_idx, rk) in zip(grids, jobs) if g is not None for dx, dy in NEIGHBOUR_CELLS
    ]
    del grids, jobs
    found = [
        piece for pieces in run(lambda t: _type_pairs(t[0], t[1], t[2], settings, t[3], t[4]), work) for piece in pieces
    ]
    del work
    dup_i = [f[3][0] for f in found if f[3] is not None]
    dup_j = [f[3][1] for f in found if f[3] is not None]

    def join(rows, k, dtype):
        # one list at a time, each type's part let go as soon as it is copied
        parts = [f[k] for f in rows]
        for f in rows:
            f[k] = None
        out = np.concatenate(parts) if parts else np.empty(0, dtype)
        del parts
        return out

    pi = join(found, 0, np.int32)
    pj = join(found, 1, np.int32)
    pw = join(found, 2, np.float32)
    del found

    # Duplicates: of cards of one type on one spot, the one with the lower hash goes.
    if dup_i:
        di, dj = np.concatenate(dup_i), np.concatenate(dup_j)
        order = np.lexsort((dj, di))
        for a, b in zip(di[order].tolist(), dj[order].tolist()):
            if keep[a] and keep[b]:
                gone = a if (h[a], a) < (h[b], b) else b
                keep[gone] = False
        info['duplicates_removed'] = int(n - keep.sum())

    alive = keep.copy()
    if not alive.all():
        live = alive[pi] & alive[pj]
        pi = pi[live]
        pj = pj[live]
        pw = pw[live]
        del live

    def together(*calls):
        """The results of the calls, each on a thread of its own when there are threads."""
        if pool is None:
            return [fn(*a) for fn, *a in calls]
        return [f.result() for f in [pool.submit(fn, *a) for fn, *a in calls]]

    # Each card's weight and number of pairs: per end, the two sums at once over one copy of
    # the ends and weights in the sums' own number types.
    record = np.empty(n, PRIORITY_RECORD)
    wide = pw.astype(np.float64)
    weight = degree = None
    for ends in (pi, pj):
        at = ends.astype(np.intp)
        part, count = together((np.bincount, at, wide, n), (np.bincount, at, None, n))
        weight = part if weight is None else weight + part
        degree = count if degree is None else degree + count
        del at, part, count
    del wide
    record['weight'] = weight
    weight = record['weight']
    lone = alive & (degree == 0)
    info['lone'] = int(lone.sum())
    protected = lone if settings.protect_lone else np.zeros(n, bool)

    area = np.pi * radius * radius
    dead = np.nonzero(~alive)[0]
    region = _Coverage(
        x, y, area, AREA_TILE, settings.area_density != 0.0, pool, (record['ru'], record['rv'], record['rc'])
    )
    cell = _Coverage(
        x, y, area, CELL_SIZE, settings.cell_density != 0.0, pool, (record['cu'], record['cv'], record['cc'])
    )
    region.remove(dead, area)
    cell.remove(dead, area)
    del dead

    counts = np.bincount(kind_index, None, len(kinds)).astype(np.int64)
    floor = np.ceil(settings.type_balance * settings.density * counts).astype(np.int64)
    kept_per_kind = np.bincount(kind_index, alive.astype(np.float64), len(kinds)).astype(np.int64)

    # Every card's pairs: a round visits only the pairs of its candidates and of the cards it
    # removes (pairs with a removed end stay listed; they are never both candidates, and what
    # they add to a removed card's weight is not used).
    adjacency = _Adjacency(pi, pj, n, degree, pool)
    del degree

    to_go = int(alive.sum()) - target
    eps = 1e-9
    area_power, cell_power = settings.area_density, settings.cell_density
    active = alive & ~protected  # alive and not protected
    active_per_kind = np.bincount(kind_index[active], None, len(kinds)).astype(np.int64)

    def priorities(cards):
        """The priority of each of ``cards`` as things stand."""
        out = np.empty(len(cards))

        def run(s, e):
            # In blocks that stay in the processor's cache (several times faster than one pass).
            for b in range(s, e, BLOCK):
                r = record[cards[b : min(e, b + BLOCK)]]
                out[b : b + len(r)] = (
                    (r['weight'] + eps)
                    * region.factor_of(r['rc'], r['ru'], r['rv'], area_power)
                    * cell.factor_of(r['cc'], r['cu'], r['cv'], cell_power)
                )

        _map_pieces(pool, len(cards), run, piece=PAIR_PIECE)
        return out

    def may_go(cards, above, every, removed=True):
        """Those of ``cards`` that may still go: not removed, their type above its floor."""
        ok = active[cards] if removed else np.ones(len(cards), bool)
        return cards[ok] if every else cards[ok & above[kind_index[cards]]]

    def look_at(known, value, got, above, every):
        """(known, value), in card order, with the parked cards ``got`` and their priorities
        added. A parked card was never chosen, so it is still there; its type may be at its
        floor."""
        got = np.sort(may_go(got.astype(np.int64), above, every, removed=False))
        at = np.searchsorted(known, got)
        return np.insert(known, at, got), np.insert(value, at, priorities(got))

    def highest(values, count):
        """The ``count``-th highest of ``values`` (fewer than ``len(values)``)."""
        return np.partition(values, len(values) - count)[len(values) - count]

    # A card's priority never rises: its weight only loses what removed neighbours added (no
    # pair adds a negative weight), the coverage around it only loses footprints, and a
    # non-negative power keeps that order. So a priority worked out in an earlier round is an
    # upper limit now, and a round needs the priority only of the cards whose limit reaches its
    # threshold (the cards chosen are the same, see _Rounds in the notes below).
    lazy = (
        LAZY
        and area_power >= 0
        and cell_power >= 0
        and (not len(pw) or float(pw.min()) >= 0)
        and (not n or float(area.min()) >= 0)
    )
    hot = parked = None  # cards looked at every round; the rest, with their limits
    last_tau = 0.0
    rank = np.full(n, -1, np.int32)
    scratch = np.zeros(n)
    evaluations = 0
    while to_go > 0:
        above = kept_per_kind > floor  # types above their floor
        every = bool(above.all())
        if hot is None:
            cand_idx = np.nonzero(active if every else active & above[kind_index])[0]
            if not len(cand_idx):
                break
            pc = priorities(cand_idx)
            evaluations += len(pc)
            batch = min(to_go, max(MIN_BATCH, int(math.ceil(BATCH_SHARE * len(cand_idx)))))
            tau = highest(pc, batch) if batch < len(cand_idx) else -1.0
            chosen = pc >= tau
            take_idx = cand_idx[chosen]
            pt = pc[chosen]
            if lazy and batch < len(cand_idx) and bool(np.isfinite(pc).all()):
                last_tau = float(tau)
                stay = pc >= HOT_SHARE * tau if tau > 0 else np.ones(len(pc), bool)
                hot = cand_idx[stay]
                parked = _Parked(cand_idx[~stay], pc[~stay])
                del stay
            del pc, chosen, cand_idx
        else:
            m = int(active_per_kind[above].sum())  # cards that may still go
            if not m:
                break
            batch = min(to_go, max(MIN_BATCH, int(math.ceil(BATCH_SHARE * m))))
            if batch >= m:
                hot = parked = None  # (every card is chosen: the round above)
                continue

            known = may_go(hot, above, every)
            value = priorities(known)
            # The round's threshold is its ``batch``-th highest priority. A level is tried:
            # every parked card whose limit (with the slack) reaches it is looked at, and when
            # ``batch`` cards reach the level, the threshold is no lower, so no parked card is
            # at or above it. The levels go down in steps from what was kept to look at; the
            # batch-th highest of the cards looked at so far ends the search at the latest.
            level = HOT_SHARE * last_tau
            for attempt in range(400):
                if len(value) >= batch:
                    sure = highest(value, batch) if batch < len(value) else float(value.min())
                    level = max(level, sure)
                elif attempt == 399:
                    level = -math.inf
                got = parked.reaching(level * (1.0 - 2.0 * LAZY_SLACK) if level > 0 else -math.inf)
                if len(got):
                    known, value = look_at(known, value, got, above, every)
                if int(np.count_nonzero(value >= level)) >= batch or not len(parked):
                    break
                level *= LAZY_STEP
            if len(known) < batch:
                raise AssertionError('LOD density lost track of its cards')
            evaluations += len(known)
            tau = highest(value, batch) if batch < len(value) else float(value.min())
            last_tau = float(tau)
            chosen = value >= tau
            take_idx = known[chosen]
            pt = value[chosen]
            stay = value >= HOT_SHARE * tau if tau > 0 else np.ones(len(value), bool)
            hot = known[stay]
            parked.park(known[~stay], value[~stay])
            del known, value, chosen, stay
        # A candidate is taken only when no other candidate of its type within reach comes
        # before it (an eligible card that is not a candidate has a lower priority anyway).
        # Order: priority, then the position hash, then the index.
        order = _priority_order(pt, h, take_idx)
        rank[take_idx[order]] = np.arange(len(order), dtype=np.int32)
        beaten = np.zeros(len(take_idx), bool)

        def check(s, e, nodes=take_idx, out=beaten):
            # A pair's ends: the owner's rank is one of the two, so the pair beats it when the
            # higher of the two is above the owner's (non-candidates have rank -1).
            pairs, owner = adjacency.pairs(nodes[s:e])
            mine = rank[nodes[s:e]]
            top = np.maximum(rank[pi[pairs]], rank[pj[pairs]])
            out[s:e][owner[top > mine[owner]]] = True

        _map_pieces(pool, len(take_idx), check, piece=PAIR_PIECE)
        take = take_idx[~beaten]
        del beaten
        # Type floors, then the overall target: the highest priorities go first.
        take = take[np.argsort(-rank[take], kind='stable')]
        rank[take_idx] = -1  # (as it was, for the next round)
        if settings.type_balance > 0:
            room = kept_per_kind - floor
            pos = np.zeros(len(take), np.int64)
            ki = kind_index[take]
            for k in np.unique(ki):
                m = ki == k
                pos[m] = np.arange(int(m.sum()))
            take = take[pos < room[ki]]
        take = take[:to_go]
        if not len(take):
            break
        alive[take] = False
        active[take] = False
        to_go -= len(take)
        np.subtract.at(kept_per_kind, kind_index[take], 1)
        np.subtract.at(active_per_kind, kind_index[take], 1)
        region.remove(take, area)
        cell.remove(take, area)
        # A pair with one end removed now lowers the other end's weight (if that end is dead
        # already, its weight no longer matters). The pairs are summed in their own order, as
        # one pass over every pair would; only the cards they touch are visited.
        pairs, owner = adjacency.pairs(take)
        own = take[owner]
        # Each pair once: under its first end, then under its second (a pair listed under a
        # card has it as one end or the other).
        first_end = pi[pairs]
        first = first_end == own
        for mine in (first, ~first):
            gone = pairs[mine]
            order = np.argsort(gone)
            gone = gone[order]
            at = pj[gone] if mine is first else first_end[mine][order]
            np.add.at(scratch, at, pw[gone].astype(np.float64))
            weight[at] -= scratch[at]
            scratch[at] = 0.0
        del pairs, owner, own, gone, at, first_end, first, order
        info['rounds'] += 1
    info['thinned'] = int(keep.sum() - alive.sum())
    info['short'] = max(0, int(alive.sum()) - target)
    info['evaluations'] = evaluations
    return alive, info


# ----------------------------------------------------------------------------- the cache
def thin_cache(
    gid_dir: str | Path,
    out_dir: str | Path,
    radii: dict[str, float],
    settings: ThinSettings,
    *,
    log=print,
    counted=None,
    worldspace: str = WORLDSPACE,
) -> tuple[ThinReport, dict[str, list[np.ndarray]]]:
    """Write the LOD's copy of the grass cache of ``worldspace`` (editor ID) in ``gid_dir`` to
    ``out_dir`` (emptied first) with only the cards
    it keeps. ``radii``: footprint radius per LOD model (lower-case model path); grass of other
    models is copied as it is (a radius for a model the cache does not hold changes nothing).
    Returns the report and, per file name (lower case), one keep mask per grass group (in the
    file's order; all True for groups that are not thinned).

    ``counted``: called with (report, masks) as soon as the cards are chosen and
    counted, before the copy of the cache is written (``report.seconds`` is the time so far)."""
    t0 = time.perf_counter()
    clock = [t0]
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = list(discover_gid_files(gid_dir, worldspace).files)
    report = ThinReport(settings=asdict(settings), cells=len(files))

    def lap(name):
        now = time.perf_counter()
        report.phases[name] = round(now - clock[0], 2)
        clock[0] = now

    radii = {k.lower(): float(v) for k, v in radii.items() if v and v > 0}
    names = sorted(radii)
    kind_of = {k: i for i, k in enumerate(names)}

    def read(f):
        g = read_gid_raw(f)
        found = []
        for grp in g.groups:
            k = kind_of.get(grp.model_path.lower())
            if k is None:
                continue
            for b in grp.blocks:
                if len(b.words):
                    found.append((k, block_positions(g, b)))
        return Path(f), g, found

    def read_all():
        """Every file read on threads, in their order: (path, RawGid, per group (kind
        or None, blades)) per file, and x, y and kind of every card counted."""
        with ThreadPoolExecutor(threads, thread_name_prefix='lod-density-io') as pool:
            read_back = list(pool.map(read, files))
        gids = []
        xs, ys, ks = [], [], []
        for path, g, found in read_back:
            gids.append((path, g, [(kind_of.get(grp.model_path.lower()), grp.blade_count) for grp in g.groups]))
            for k, p in found:
                xs.append(p[:, 0])
                ys.append(p[:, 1])
                ks.append(np.full(len(p), k, np.int64))
        del read_back
        x = np.concatenate(xs) if xs else np.empty(0)
        y = np.concatenate(ys) if ys else np.empty(0)
        kind = np.concatenate(ks) if ks else np.empty(0, np.int64)
        return gids, x, y, kind

    threads = max(1, min(IO_THREADS, os.cpu_count() or 1))
    # the read in Rust under the Rust code setting; the files are then parsed again
    # by the write below, only the ones that change
    from . import rust

    use = rust.mode()
    got, why, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            got = rust.lod_read(files, names, threads)
        except rust.Unavailable as e:
            why = str(e)
        tn = time.perf_counter() - t
    if use == 'on' and got is not None:
        layout, x, y, kind = got
        gids = [(Path(f), None, groups) for f, groups in zip(files, layout)]
        rust.record('lod_density_read', verdict='used', rust_seconds=tn, cards=int(len(x)))
    else:
        t = time.perf_counter()
        gids, x, y, kind = read_all()
        tp = time.perf_counter() - t
        if use != 'off':
            if got is None:
                rust.record('lod_density_read', verdict=f'python: {why}', python_seconds=tp, cards=int(len(x)))
            else:
                layout, nx, ny, nk = got
                differ = ''
                if layout != [groups for _p, _g, groups in gids]:
                    differ = 'groups'
                elif nx.tobytes() != x.tobytes() or ny.tobytes() != y.tobytes() or nk.tobytes() != kind.tobytes():
                    differ = 'positions'
                rust.record(
                    'lod_density_read',
                    verdict='DIFFERENT' if differ else 'same',
                    python_seconds=tp,
                    rust_seconds=tn,
                    cards=int(len(x)),
                    **({'differ': differ} if differ else {}),
                )
        got = None
    radius = np.array([radii[names[k]] for k in range(len(names))], np.float64)[kind] if len(kind) else np.empty(0)
    report.cards = int(len(x))
    salt = np.array([zlib.crc32(n.encode('utf-8')) & 0x7FFFFFFF for n in names], np.int64)[kind] if len(kind) else None
    lap('read')
    keep, info = eliminate(x, y, kind, radius, settings, salt=salt)
    del x, y, radius, salt
    lap('choose')
    report.kept = int(keep.sum())
    report.target = info['target']
    report.duplicates_removed = info['duplicates_removed']
    report.lone = info['lone']
    report.thinned = info['thinned']
    report.short = info['short']
    report.rounds = info['rounds']
    if len(kind):
        cards = np.bincount(kind, minlength=len(names))
        kept = np.bincount(kind[keep], minlength=len(names))
        for k, name in enumerate(names):
            if cards[k]:
                report.by_model[name] = {'cards': int(cards[k]), 'kept': int(kept[k])}
    del kind

    # Each file's keep masks (one per group), and where its cards start in ``keep``.
    masks: dict[str, list[np.ndarray]] = {}
    plans, at = [], 0
    for path, g, groups in gids:
        file_masks = []
        changed = False
        start = at
        for k, total in groups:
            if k is None:
                file_masks.append(np.ones(total, bool))
                continue
            m = keep[at : at + total].copy()
            at += total
            file_masks.append(m)
            changed = changed or not m.all()
        masks[path.name.lower()] = file_masks
        report.cells_changed += int(changed)
        plans.append((path, g, start, changed))
    del gids
    lap('count')
    report.seconds = time.perf_counter() - t0
    if counted is not None:
        counted(report, masks)

    def write(item):
        path, g, at, changed = item
        target = out / path.name
        if not changed:
            shutil.copyfile(path, target)
            return
        if g is None:  # (read in Rust: the file is parsed here, only when it changes)
            g = read_gid_raw(path)
        for grp in g.groups:
            if grp.model_path.lower() not in kind_of:
                continue
            sizes = [len(b.words) for b in grp.blocks]
            total = sum(sizes)
            m = keep[at : at + total]
            at += total
            if m.all():
                continue
            kept_blocks, start = [], 0
            for b, size in zip(grp.blocks, sizes):
                nb = filter_block(g, b, m[start : start + size])
                start += size
                if nb is not None:
                    kept_blocks.append(nb)
            grp.blocks = kept_blocks
        tmp = str(target) + '.tmp'
        with open(tmp, 'wb') as fh:
            fh.write(encode_gid_raw(g))
        os.replace(tmp, target)

    # The write in Rust under the Rust code setting (gidwrite.rs). Called through ctypes it runs
    # without the GIL, so it does not hold up the asset staging it runs alongside (0.2.9.74:
    # in Python, its threads slowed that by about as long as they wrote). The files it leaves,
    # and all of them with Rust off, are written here (the reference).
    py_plans, left, why, tn = plans, None, '', 0.0
    if use != 'off':
        rust_out = out if use == 'on' else Path(tempfile.mkdtemp(prefix='fo4grass_lod_write_'))
        items = [
            (path, rust_out / path.name, np.concatenate(masks[path.name.lower()]) if changed else None)
            for path, _g, _at, changed in plans
        ]
        t = time.perf_counter()
        try:
            left, why = rust.lod_write(items, threads)
        except rust.Unavailable as e:
            why = str(e)
        tn = time.perf_counter() - t
        del items
        if use == 'on':
            if left is None:
                rust.record('lod_density_write', verdict=f'python: {why}', rust_seconds=tn, files=len(plans))
            else:
                py_plans = [plans[i] for i in left]
                verdict = f'used ({len(left)} in Python: {why})' if left else 'used'
                rust.record('lod_density_write', verdict=verdict, rust_seconds=tn, files=len(plans))
    t = time.perf_counter()
    with ThreadPoolExecutor(threads, thread_name_prefix='lod-density-io') as pool:
        for _ in pool.map(write, py_plans):
            pass
    tp = time.perf_counter() - t
    if use == 'check':
        if left is None:
            rust.record('lod_density_write', verdict=f'python: {why}', python_seconds=tp, files=len(plans))
        else:
            skip = set(left)
            differ = [
                p.name
                for k, (p, _g, _a, _c) in enumerate(plans)
                if k not in skip and (rust_out / p.name).read_bytes() != (out / p.name).read_bytes()
            ]
            rust.record(
                'lod_density_write',
                verdict='DIFFERENT' if differ else 'same',
                python_seconds=tp,
                rust_seconds=tn,
                files=len(plans),
                **({'differ': differ[:5]} if differ else {}),
            )
        shutil.rmtree(rust_out, ignore_errors=True)
    lap('write')
    report.seconds = time.perf_counter() - t0
    if log:
        log(report.text())
    return report, masks
