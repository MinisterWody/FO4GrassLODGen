"""Where every texture goes in the Build atlas (atlas.py).

A texture is a row of equal tiles: one grass type's view, one tile per billboard variation, in
the order variants.plan_row chose. Rows are laid in lines, tallest first; a row may go on in
another line, cut between two of its tiles. Every piece sits on the alignment grid, so the atlas's
first mip levels are assembled from each texture's own (atlas.compose_levels).

The cards reach outside their tiles: triangle tips above, base corners at the sides. Room for
them:

* between two pieces in a line: one gap, the further reach of the two plus ATLAS_MARGIN;
* between two lines: as little as the cards allow. A card may lie over any transparent texel of
  the other line, never over an opaque one, column by column: the rule the tiles of a row follow
  among themselves;
* at the atlas's edges: one alignment step. The game samples the grass with clamped texture
  coordinates, so a card reaching past the edge reads the edge texels, which the step keeps
  transparent.

Each line puts the pieces whose cards reach furthest sideways at its ends, and slides along within
the room it leaves to where it comes closest to the line above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

ATLAS_MARGIN = 8  # texels between a card's side reach and the next texture
ATLAS_ALIGN = 16  # the smallest alignment; larger textures get a larger one (alignment)
# Offsets keep each texture whole down to the mip level where its smallest side is this many
# texels across.
EXACT_MIN_TEXELS = 4
ATLAS_MAX_SIDE = 16384
# The column profiles are kept in blocks of this many texels per alignment step's sixteenth (at
# least one): a block holds the most a card reaches and the least room of its columns.
PROFILE_STEPS = 16
# Sideways places tried for a line (evenly over the room it leaves)
MOST_SHIFTS = 16


def up_to(x: float, step: int) -> int:
    """``x`` rounded up to a multiple of ``step``."""
    return int(-(-int(math.ceil(x)) // step) * step)


def alignment(smallest: int) -> int:
    """Offsets keep each texture whole down to the mip level where its smallest side is
    EXACT_MIN_TEXELS across (at least ATLAS_ALIGN). ``smallest``: the smallest side of all."""
    return max(ATLAS_ALIGN, 2 ** max(0, int(math.log2(max(1, smallest // EXACT_MIN_TEXELS)))))


@dataclass(eq=False, slots=True)
class Tile:
    """What one tile needs around it, column by column (texels of the tile, x across, y down).

    ``top`` / ``bottom``: transparent texels above the first and below the last opaque one of each
    column (the tile's height where none is opaque). ``x0``: the first column the tile's cards
    cover, ``up`` / ``down`` from it: the rows they cover above the tile's top and below its bottom.
    ``reach``: how far the cards reach past the tile's left, top, right and bottom edges."""

    top: np.ndarray
    bottom: np.ndarray
    x0: int
    up: np.ndarray
    down: np.ndarray
    reach: tuple[float, float, float, float]
    _blocks: dict = field(default_factory=dict)

    def blocks(self, b: int) -> tuple:
        """The profiles in blocks of ``b`` columns: the least room and the furthest reach of each
        block (the blocks start at the tile's left edge)."""
        got = self._blocks.get(b)
        if got is None:
            if b == 1:
                got = (self.top, self.bottom, self.x0, self.up, self.down)
            else:
                w = len(self.top)
                top = self.top.reshape(w // b, b).min(axis=1)
                bottom = self.bottom.reshape(w // b, b).min(axis=1)
                lo = self.x0 // b  # (floor)
                n = -(-(self.x0 + len(self.up)) // b) - lo
                pad_l = self.x0 - lo * b
                upr = np.zeros(n * b, np.int32)
                down = np.zeros(n * b, np.int32)
                upr[pad_l : pad_l + len(self.up)] = self.up
                down[pad_l : pad_l + len(self.down)] = self.down
                got = (top, bottom, lo, upr.reshape(n, b).max(axis=1), down.reshape(n, b).max(axis=1))
            self._blocks[b] = got
        return got


def tile_of(opaque: np.ndarray, polygons) -> Tile:
    """The Tile of an opaque mask (h x w) and the cards drawn from it (polygons in the tile's
    texels; convex, as every card is)."""
    opaque = np.asarray(opaque, bool)
    h, w = opaque.shape
    filled = opaque.any(axis=0)
    top = np.where(filled, opaque.argmax(axis=0), h).astype(np.int32)
    bottom = np.where(filled, opaque[::-1].argmax(axis=0), h).astype(np.int32)
    polys = [np.asarray(p, np.float64).reshape(-1, 2) for p in polygons]
    polys = [p for p in polys if len(p) >= 3]
    if not polys:
        return Tile(top, bottom, 0, np.zeros(0, np.int32), np.zeros(0, np.int32), (0.0, 0.0, 0.0, 0.0))
    xs = np.concatenate([p[:, 0] for p in polys])
    ys = np.concatenate([p[:, 1] for p in polys])
    reach = (
        max(0.0, -float(xs.min())),
        max(0.0, -float(ys.min())),
        max(0.0, float(xs.max()) - w),
        max(0.0, float(ys.max()) - h),
    )
    x0 = int(math.floor(xs.min()))
    x1 = int(math.ceil(xs.max())) + 1
    cx = np.arange(x0, x1) + 0.5
    upr = np.zeros(len(cx), np.int32)
    down = np.zeros(len(cx), np.int32)
    for p in polys:
        lo = np.full(len(cx), np.inf)
        hi = np.full(len(cx), -np.inf)
        n = len(p)
        for a in range(n):
            (xa, ya), (xb, yb) = p[a], p[(a + 1) % n]
            if xa == xb:
                continue
            t = (cx - xa) / (xb - xa)
            on = (t >= 0.0) & (t <= 1.0)
            y = ya + t * (yb - ya)
            lo = np.where(on, np.minimum(lo, y), lo)
            hi = np.where(on, np.maximum(hi, y), hi)
        hit = np.isfinite(lo)
        # rows whose centres the card covers: from ceil(lo - 0.5) to floor(hi - 0.5)
        first = np.where(hit, np.ceil(lo - 0.5), 0)
        last = np.where(hit, np.floor(hi - 0.5), -1)
        upr = np.maximum(upr, np.where(hit & (first < 0), -first, 0).astype(np.int32))
        down = np.maximum(down, np.where(hit & (last > h - 1), last - (h - 1), 0).astype(np.int32))
    return Tile(top, bottom, x0, upr, down, reach)


@dataclass(eq=False, slots=True)
class Row:
    """A texture: equal tiles (w x h) side by side, in the texture's order."""

    key: object
    w: int
    h: int
    tiles: tuple[Tile, ...]

    @property
    def tip(self) -> float:
        """How far its cards reach above or below its tiles."""
        return max((max(t.reach[1], t.reach[3]) for t in self.tiles), default=0.0)


@dataclass(frozen=True, slots=True)
class Piece:
    """Tiles ``start`` .. ``start + count - 1`` of a row, at (x, y) in the atlas."""

    key: object
    start: int
    count: int
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Layout:
    width: int
    height: int
    align: int
    pieces: tuple[Piece, ...]
    lines: int = 0
    used: int = 0  # rows of texels the lines and their gaps take, the edges included


class _Part:
    """A piece while the lines are made."""

    __slots__ = ('row', 'start', 'count', 'width', 'left', 'right', 'key')

    def __init__(self, row: Row, start: int, count: int):
        self.row, self.start, self.count = row, start, count
        self.width = row.w * count
        self.left = row.tiles[start].reach[0]
        self.right = row.tiles[start + count - 1].reach[2]
        self.key = (row, start, count)


def _side_gap(a: _Part, b: _Part, align: int) -> int:
    # (up_to of the further reach of the two plus ATLAS_MARGIN)
    return -(-math.ceil(max(a.right, b.left) + ATLAS_MARGIN) // align) * align


def _span(parts: list[_Part], align: int) -> int:
    """The width a line of these parts in this order takes, its edges included."""
    span = 2 * align
    last = None
    for p in parts:
        if last is not None:
            span += _side_gap(last, p, align)
        span += p.width
        last = p
    return span


def _ordered(parts: list[_Part], align: int) -> list[tuple[tuple[int, ...], int]]:
    """Orders worth trying for a line (the parts' indices), with their spans: as filled, and with
    the parts reaching furthest sideways at its ends (each end's reach goes out of the line) and the
    rest paired by reach."""
    n = len(parts)
    out = [(tuple(range(n)), _span(parts, align))]
    if n < 2:
        return out
    by_left = sorted(range(n), key=lambda i: (-parts[i].left, i))[:3]
    by_right = sorted(range(n), key=lambda i: (-parts[i].right, i))[:3]
    best = None
    for i in by_left:
        for j in by_right:
            if i == j:
                continue
            seq = [i]
            rest = [k for k in range(n) if k not in (i, j)]
            while rest:
                prev = parts[seq[-1]]
                gaps = [_side_gap(prev, parts[q], align) for q in rest]
                # (the nearest; of equal ones the first)
                seq.append(rest.pop(gaps.index(min(gaps))))
            seq.append(j)
            s = _span([parts[k] for k in seq], align)
            if best is None or s < best[1]:
                best = (tuple(seq), s)
    if best is not None and best[1] < out[0][1]:
        out.append(best)
    return out


def _orders_of(parts: list[_Part], align: int, memo: dict | None, key: tuple) -> list:
    """_ordered, kept in ``memo`` (layout's) by the parts' keys."""
    if memo is None:
        return _ordered(parts, align)
    k = ('orders', key, align)
    got = memo.get(k)
    if got is None:
        got = memo[k] = _ordered(parts, align)
    return got


def _narrowest(parts: list[_Part], align: int, memo: dict | None = None, key: tuple = ()) -> int:
    """The least span of the orders worth trying."""
    return min(s for _o, s in _orders_of(parts, align, memo, key))


class _Line:
    __slots__ = ('h', 'parts', 'span', 'narrowest', 'key')

    def __init__(self, h: int):
        self.h = h
        self.parts: list[_Part] = []
        self.span = 0  # in the order filled
        self.narrowest = 0  # in the best order found
        self.key: tuple = ()  # its parts' keys

    def fits(self, p: _Part, W: int, align: int, memo: dict | None = None) -> bool:
        if not self.parts:
            return 2 * align + p.width <= W
        if self.span + _side_gap(self.parts[-1], p, align) + p.width <= W:
            return True
        if self.narrowest + p.width > W:
            return False
        return _narrowest(self.parts + [p], align, memo, self.key + (p.key,)) <= W

    def most(self, row: Row, start: int, most: int, W: int, align: int, memo: dict | None = None) -> int:
        """The most tiles of ``row`` from tile ``start``, at most ``most``, that fit (as ``fits``
        tries them, from ``most`` down), or 0. A part's left reach is its first tile's, so its gap
        after the last part is the same for every count; ``fits``'s first two tests then hold
        up to a count, and only the counts between need its third."""
        w = row.w
        if not self.parts:
            return max(0, min(most, (W - 2 * align) // w))
        gap = _side_gap(self.parts[-1], _Part(row, start, 1), align)
        filled = (W - self.span - gap) // w  # fits in the order filled up to this many
        least = (W - self.narrowest) // w  # cannot fit past this many
        k = min(most, max(filled, least))
        while k >= 1:
            if k <= filled:
                return k
            p = _Part(row, start, k)
            if _narrowest(self.parts + [p], align, memo, self.key + (p.key,)) <= W:
                return k
            k -= 1
        return 0

    def add(self, p: _Part, align: int, memo: dict | None = None) -> None:
        self.span = 2 * align + p.width if not self.parts else self.span + _side_gap(self.parts[-1], p, align) + p.width
        self.parts.append(p)
        self.key += (p.key,)
        self.narrowest = (
            min(self.span, _narrowest(self.parts, align, memo, self.key)) if len(self.parts) > 1 else self.span
        )


def _lines(rows: list[Row], W: int, align: int, memo: dict | None = None) -> list[_Line] | None:
    """The rows in lines, tallest first (then the furthest tips, then the widest): each goes in the
    first line it fits in; one that fits in none goes on in the line with the most room for its
    tiles, a part in each, and what is left starts a new line."""
    order = sorted(rows, key=lambda r: (-r.h, -up_to(r.tip + ATLAS_MARGIN, align), -r.w * len(r.tiles)))
    lines: list[_Line] = []
    for r in order:
        start, left = 0, len(r.tiles)
        while left:
            whole = _Part(r, start, left)
            line = next((ln for ln in lines if r.h <= ln.h and ln.fits(whole, W, align, memo)), None)
            if line is not None:
                line.add(whole, align, memo)
                break
            best = None
            for ln in lines:
                if r.h > ln.h:
                    continue
                k = ln.most(r, start, left - 1, W, align, memo)
                if k and (best is None or k > best[0]):
                    best = (k, ln)
            if best is None:
                ln = _Line(r.h)
                k = ln.most(r, start, left, W, align, memo)
                if not k:
                    return None
                lines.append(ln)
                best = (k, ln)
            k, ln = best
            ln.add(_Part(r, start, k), align, memo)
            start, left = start + k, left - k
    return lines


class _Profile:
    """A line's columns, in blocks: transparent rows from its top and its bottom, rows its cards
    cover above its top and below its bottom. ``pad`` blocks each side of the atlas's width hold
    what reaches past it, so the line can be slid along without losing it."""

    __slots__ = ('top', 'bottom', 'up', 'down', 'pad')

    def __init__(self, parts: list[_Part], hl: int, wb: int, pad: int, b: int, align: int):
        n = wb + 2 * pad
        self.pad = pad
        self.top = np.full(n, hl, np.int32)
        self.bottom = np.full(n, hl, np.int32)
        self.up = np.zeros(n, np.int32)
        self.down = np.zeros(n, np.int32)
        x = align
        last = None
        for p in parts:
            if last is not None:
                x += _side_gap(last, p, align)
            w, h = p.row.w, p.row.h
            for j in range(p.count):
                t = p.row.tiles[p.start + j]
                top, bottom, c0, upr, down = t.blocks(b)
                b0 = (x + j * w) // b + pad
                self.top[b0 : b0 + len(top)] = top
                self.bottom[b0 : b0 + len(top)] = bottom + (hl - h)
                lo = b0 + c0
                a, z = max(0, lo), min(n, lo + len(upr))
                if a < z:
                    np.maximum(self.up[a:z], upr[a - lo : z - lo], out=self.up[a:z])
                    np.maximum(self.down[a:z], down[a - lo : z - lo] - (hl - h), out=self.down[a:z])
            x += p.width
            last = p

    def window(self, shift_blocks: int, wb: int) -> tuple:
        s = self.pad - shift_blocks
        return self.top[s : s + wb], self.bottom[s : s + wb], self.up[s : s + wb], self.down[s : s + wb]


def _gap(above: tuple, below: tuple, align: int) -> int:
    """Rows between two lines so that no card of either covers an opaque texel of the other."""
    _ta, ba, _ua, da = above
    tb, _bb, ub, _db = below
    g = max(0, int((ub - ba).max(initial=0)), int((da - tb).max(initial=0)))
    return up_to(g, align) if g else 0


def layout(rows: list[Row], W: int, H: int, memo: dict | None = None) -> Layout | None:
    """The rows in a W x H atlas, or None when they do not fit.

    ``memo`` (a dict, empty at first): what a layout works out about its lines is kept there by
    the Rows in them (the same objects), for the next layout of mostly the same rows (the variant
    plan's trials). The layout is the same with it or without it."""
    if not rows:
        return Layout(W, H, ATLAS_ALIGN, (), 0, 0)
    align = alignment(min(min(r.w, r.h) for r in rows))
    if W < 3 * align or H < 3 * align:
        return None
    lines = _lines(rows, W, align, memo)
    if lines is None:
        return None
    if 2 * align + sum(ln.h for ln in lines) > H:
        return None
    b = max(1, align // PROFILE_STEPS)
    wb = W // b
    reach = max((max(t.reach[0], t.reach[2]) for r in rows for t in r.tiles), default=0.0)
    chosen = []  # (order, shift) per line
    gaps = []
    above = None  # the line above: (its window or None until it is needed, how to make it, its key)
    for ln in lines:
        best = None  # (gap to the line above, room left, order, shift, profile, pad, the order's key)
        for at, span in _orders_of(ln.parts, align, memo, ln.key):
            o = [ln.parts[i] for i in at]
            room = W - span
            if room < 0:
                continue
            steps = room // align
            shifts = (
                sorted({align * round(i * steps / MOST_SHIFTS) for i in range(MOST_SHIFTS + 1)})
                if steps > MOST_SHIFTS
                else [align * i for i in range(steps + 1)]
            )
            pad = -(-(room + int(reach) + align) // b)
            prof = None  # (made when a gap is not known yet)
            okey = tuple(p.key for p in o) if memo is not None else None
            for s in shifts if above is not None else shifts[:1]:
                g = 0
                if above is not None:
                    gk = ('gap', above[2], okey, ln.h, s, W, align) if memo is not None else None
                    got = memo.get(gk) if gk is not None else None
                    if got is None:
                        if above[0] is None:
                            ao, ah, apad, ashift = above[1]
                            above = (_Profile(ao, ah, wb, apad, b, align).window(ashift // b, wb),) + above[1:]
                        if prof is None:
                            prof = _Profile(o, ln.h, wb, pad, b, align)
                        got = _gap(above[0], prof.window(s // b, wb), align)
                        if gk is not None:
                            memo[gk] = got
                    g = got
                # the least gap; of equal ones the order that leaves the most room (the cards
                # reaching furthest sideways at the ends)
                if best is None or (g, -room) < best[:2]:
                    best = (g, -room, o, s, prof, pad, okey)
                if g == 0:
                    break
        if best is None:
            return None
        g, _room, o, s, prof, pad, okey = best
        if above is not None:
            gaps.append(g)
        chosen.append((o, s))
        above = (None if prof is None else prof.window(s // b, wb), (o, ln.h, pad, s), (okey, ln.h, s))
    used = 2 * align + sum(ln.h for ln in lines) + sum(gaps)
    if used > H:
        return None
    pieces = []
    y = align
    for n, (ln, (o, s)) in enumerate(zip(lines, chosen)):
        if n:
            y += gaps[n - 1]
        x = align + s
        last = None
        for p in o:
            if last is not None:
                x += _side_gap(last, p, align)
            pieces.append(Piece(p.row.key, p.start, p.count, x, y))
            x += p.width
            last = p
        y += ln.h
    return Layout(W, H, align, tuple(pieces), len(lines), used)


def sizes(need: int, max_side: int = ATLAS_MAX_SIDE) -> list[tuple[int, int]]:
    """Power-of-two sizes holding ``need`` texels, smallest first (then the squarer, then the
    wider)."""
    sides = [2**k for k in range(4, int(math.log2(max_side)) + 1)]
    return sorted(
        ((W, H) for W in sides for H in sides if W * H >= need), key=lambda s: (s[0] * s[1], max(s) / min(s), -s[0])
    )


def smallest(rows: list[Row], max_side: int = ATLAS_MAX_SIDE) -> Layout | None:
    """The rows in the smallest atlas they fit in, or None past ``max_side``."""
    need = sum(r.w * r.h * len(r.tiles) for r in rows)
    for W, H in sizes(need, max_side):
        got = layout(rows, W, H)
        if got is not None:
            return got
    return None
