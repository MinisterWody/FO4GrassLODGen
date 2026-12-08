"""Billboard variants: several renders of one grass model in one texture.

Each variant renders the model turned about its vertical axis by its own angle, so the
same grass type shows different blade arrangements and silhouettes. The renders of one
view are packed into one texture (an atlas), each in its own slot. Every blade picks a
variant from a hash of its world position, so the choice is stable across builds and
does not depend on cells or chunks.

No triangles are added: a variant changes only the UVs and the card polygon of a blade.
Every render of a view uses the same canvas and keeps its full resolution; the renders
sit in one row, edge to edge, with no gutters (plan_row). A triangle card reaching up,
down or past the ends of the row samples the clamped atlas edge, transparent as in a
texture of its own. Reaching into a neighbouring render can pick up a few of its opaque
texels at the card's corners, so the row takes the order of the renders that picks up
the fewest (on the 27 vanilla grass types: none for 20, at most 0.53% of a card).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math

import numpy as np


def variant_fraction(k: int) -> float:
    """Where the ``k``-th variant sits in the angle range the views leave (0 <= f < 1): 0, 1/2,
    1/4, 3/4, 1/8, 5/8, 3/8, 7/8, 1/16, 9/16, ... (k's binary digits read backwards). Every
    count's set holds the smaller counts' sets, so the bake can add or drop variants without
    rendering again; 1, 2, 4, 8, 16, ... are evenly spread."""
    f, d = 0.0, 0.5
    k = int(k)
    while k:
        if k & 1:
            f += d
        k >>= 1
        d /= 2
    return f


def variant_angles(count: int, view_count: int) -> tuple[float, ...]:
    """Turn of each variant in degrees, in increasing order, within the angle range the views
    leave.

    Views already cover the model every 180 / view_count degrees (a double-sided card
    turned 180 degrees is the same card), so the variants share that range: the first
    ``count`` places of variant_fraction.
    """
    count = max(1, int(count))
    span = 180.0 / max(1, int(view_count))
    return tuple(sorted(variant_fraction(k) * span for k in range(count)))


def rotate_mesh(mesh, degrees: float):
    """The source mesh turned about Z (its origin) by ``degrees``; bounds follow."""
    if not degrees:
        return mesh
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float64)

    def turn(v):
        if v is None:
            return None
        return (np.asarray(v, np.float64) @ r.T).astype(np.float32)

    v = turn(mesh.vertices)
    return replace(
        mesh,
        vertices=v,
        normals=turn(mesh.normals),
        tangents=turn(mesh.tangents),
        bitangents=turn(mesh.bitangents),
        bounds_min=v.min(axis=0),
        bounds_max=v.max(axis=0),
    )


def variant_indices(cell_x: int, cell_y: int, instances: np.ndarray, count: int, cell_size: float) -> np.ndarray:
    """Variant of each blade (0..count-1) from its world position (half-unit grid)."""
    n = len(instances)
    if count <= 1 or n == 0:
        return np.zeros(n, np.int64)
    mask = np.uint64(0xFFFFFFFF)
    x = np.floor((cell_x * cell_size + instances[:, 0].astype(np.float64)) * 2.0).astype(np.int64)
    y = np.floor((cell_y * cell_size + instances[:, 1].astype(np.float64)) * 2.0).astype(np.int64)
    h = (x.astype(np.uint64) * np.uint64(0x9E3779B1)) & mask
    h ^= (y.astype(np.uint64) * np.uint64(0x85EBCA77)) & mask
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x7FEB352D)) & mask
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x846CA68B)) & mask
    h ^= h >> np.uint64(16)
    return (h % np.uint64(count)).astype(np.int64)


@dataclass(frozen=True, slots=True)
class AtlasLayout:
    width: int
    height: int
    # Per tile: (x, y) of its top-left texel in the atlas.
    offsets: tuple[tuple[int, int], ...]
    # Per tile: tile UV -> atlas UV as (scale_u, scale_v, offset_u, offset_v).
    transforms: tuple[tuple[float, float, float, float], ...]


def _pow2(x: int) -> int:
    return 1 << max(0, int(x) - 1).bit_length()


def _card_mask(uvs, w: int, h: int, reach: int) -> np.ndarray:
    """Texel centres inside a card, over its tile and ``reach`` tiles each side (h x (2*reach+1)*w)."""
    p = np.asarray(uvs, np.float64).reshape(-1, 2) * (w, h) + (reach * w, 0)
    ys, xs = np.mgrid[0:h, 0 : (2 * reach + 1) * w]
    px, py = xs + 0.5, ys + 0.5
    n = len(p)
    area = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    sign = 1.0 if area > 0 else -1.0
    inside = np.ones(px.shape, bool)
    for i in range(n):
        (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
        inside &= sign * ((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)) >= 0
    return inside


def _card_box(uvs, w: int, h: int, reach: int) -> tuple[int, int, int, int] | None:
    """The texel columns and rows [x0, x1) x [y0, y1) of _card_mask that can be inside the card:
    those whose centres lie within the card's bounding box (a card is convex, so no centre
    outside it is inside). None for a card without area (then only the full mask is exact)."""
    p = np.asarray(uvs, np.float64).reshape(-1, 2) * (w, h) + (reach * w, 0)
    n = len(p)
    area = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    if not area:
        return None
    # Centre c + 0.5 within [lo, hi]: c from ceil(lo - 0.5) to floor(hi - 0.5), one more
    # each side against rounding.
    x0 = max(0, math.ceil(p[:, 0].min() - 0.5) - 1)
    x1 = min((2 * reach + 1) * w, math.floor(p[:, 0].max() - 0.5) + 2)
    y0 = max(0, math.ceil(p[:, 1].min() - 0.5) - 1)
    y1 = min(h, math.floor(p[:, 1].max() - 0.5) + 2)
    return x0, max(x0, x1), y0, max(y0, y1)


def _card_mask_box(uvs, w: int, h: int, reach: int, box) -> np.ndarray:
    """_card_mask over ``box`` only (the same test on the same texel centres)."""
    x0, x1, y0, y1 = box
    p = np.asarray(uvs, np.float64).reshape(-1, 2) * (w, h) + (reach * w, 0)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    px, py = xs + 0.5, ys + 0.5
    n = len(p)
    area = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    sign = 1.0 if area > 0 else -1.0
    inside = np.ones(px.shape, bool)
    for i in range(n):
        (ax, ay), (bx, by) = p[i], p[(i + 1) % n]
        inside &= sign * ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) >= 0
    return inside


def borrowed_matrix(alphas: list[np.ndarray], uvs: list, threshold: int = 128) -> np.ndarray:
    """B[k, j, d]: opaque texels of tile j inside tile k's card when j sits d slots right of k.

    ``d`` runs from -(n-1) to n-1 (index d + n - 1). Tiles share one size.

    Only the part of each slot under the card's bounding box is looked at: elsewhere no texel
    is inside the card, so every count is what the whole mask gives (a card
    usually reaches a few texels into its neighbours and no further).
    """
    n = len(alphas)
    h, w = np.asarray(alphas[0]).shape[:2]
    reach = n - 1
    out = np.zeros((n, n, 2 * n - 1), np.int64)
    opaque = [np.asarray(a) >= threshold for a in alphas]
    for k in range(n):
        box = _card_box(uvs[k], w, h, reach)
        m = None
        if box is None:
            m = _card_mask(uvs[k], w, h, reach)
            box = (0, (2 * reach + 1) * w, 0, h)
        bx0, bx1, by0, by1 = box
        for d in range(-reach, reach + 1):
            if d == 0:
                continue
            s0 = (reach + d) * w
            lo, hi = max(s0, bx0), min(s0 + w, bx1)
            if lo >= hi or by0 >= by1:
                continue
            # the test on this slot's part of the box only: the same texel centres,
            # without the card's own slot, which no count reads
            part = m[by0:by1, lo:hi] if m is not None else _card_mask_box(uvs[k], w, h, reach, (lo, hi, by0, by1))
            if not part.any():
                continue
            for j in range(n):
                if j != k:
                    out[k, j, d + reach] = int((part & opaque[j][by0:by1, lo - s0 : hi - s0]).sum())
    return out


# Rows of at most this many tiles get the best of every order of their tiles (_best_order);
# longer ones the best a search of moves and swaps finds from the baked order (_searched_order).
EXHAUSTIVE_TILES = 8

# Per tile count: every order of the tiles (itertools.permutations order) and, per order, where
# in a flattened borrowed matrix each of its (tile, other tile, distance) counts is (
# made once per count instead of on every call; 8 tiles: 2.6 + 4.4 MB).
_ORDER_TABLES: dict = {}


def _order_tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    got = _ORDER_TABLES.get(n)
    if got is None:
        orders = np.array(list(itertools.permutations(range(n))), np.int64)  # [order][slot] = tile
        slots = np.argsort(orders, axis=1)  # [order][tile] = slot
        k, j = np.nonzero(~np.eye(n, dtype=bool))
        at = (k * n + j)[None, :] * (2 * n - 1) + slots[:, j] - slots[:, k] + (n - 1)
        got = _ORDER_TABLES[n] = (orders, at.astype(np.int16))
    return got


def _best_order(b: np.ndarray) -> tuple[int, tuple[int, ...]]:
    """The order of the tiles (order[slot] = tile) that borrows the fewest texels, of every
    order, and its count; ties keep the first in itertools.permutations order (the baked
    order first). Every order is scored at once (8 tiles: 40,320 orders): tile k's card over
    tile j, j sitting slot[j] - slot[k] slots right of k, for every pair, as whole numbers.
    Rows longer than EXHAUSTIVE_TILES: _searched_order."""
    n = b.shape[0]
    if n > EXHAUSTIVE_TILES:
        return _searched_order(b)
    orders, at = _order_tables(n)
    scores = np.take(np.ascontiguousarray(b, np.int64).ravel(), at).sum(axis=1)
    best = int(np.argmin(scores))
    return int(scores[best]), tuple(int(x) for x in orders[best])


def _order_score(b: np.ndarray, order) -> int:
    n = len(order)
    slot = np.empty(n, np.int64)
    slot[np.asarray(order, np.int64)] = np.arange(n)
    k, j = np.nonzero(~np.eye(n, dtype=bool))
    return int(b[k, j, slot[j] - slot[k] + (n - 1)].sum())


def _searched_order(b: np.ndarray) -> tuple[int, tuple[int, ...]]:
    """An order of many tiles that borrows few texels: from the baked order, the move of one tile
    to another slot or the swap of two that lowers the count most, until none does (ties: the
    first found, so the result is the same on every run)."""
    n = b.shape[0]
    order = list(range(n))
    score = _order_score(b, order)
    while score:
        best = (score, None)
        for a in range(n):
            for c in range(n):
                if a == c:
                    continue
                moved = order[:a] + order[a + 1 :]
                moved.insert(c, order[a])
                got = _order_score(b, moved)
                if got < best[0]:
                    best = (got, moved)
                if a < c:
                    swapped = list(order)
                    swapped[a], swapped[c] = swapped[c], swapped[a]
                    got = _order_score(b, swapped)
                    if got < best[0]:
                        best = (got, swapped)
        if best[1] is None:
            break
        score, order = best
    return score, tuple(order)


def plan_row(
    alphas: list[np.ndarray], uvs: list, threshold: int = 128, *, pad: bool = True
) -> tuple[AtlasLayout, tuple[int, ...], int]:
    """One row of equal tiles, edge to edge, in the order that borrows the fewest texels.

    Every render keeps its full resolution and there are no gutters. A card reaching
    outside its tile up, down, or past either end of the row samples the clamped atlas
    edge, which is the tile's own transparent border; a card reaching into a neighbouring
    tile may pick up its opaque texels. Of every order of the tiles, the one with the
    fewest such texels wins (ties keep the baked order). Returns the layout, the order
    (order[slot] = tile) and the borrowed texel count.

    ``pad``: the row is as wide as the next power of two (a texture of its own); without it
    (a texture that goes into the Build atlas) exactly as wide as its tiles.
    """
    n = len(alphas)
    h, w = np.asarray(alphas[0]).shape[:2]
    if n == 1:
        return AtlasLayout(w, h, ((0, 0),), ((1.0, 1.0, 0.0, 0.0),)), (0,), 0
    if any(np.asarray(a).shape[:2] != (h, w) for a in alphas):
        raise ValueError('billboard variants of one view must share one canvas size')
    score, order = _best_order(borrowed_matrix(alphas, uvs, threshold))
    W = _pow2(w * n) if pad else w * n
    slot = {k: s for s, k in enumerate(order)}
    offsets = tuple((slot[k] * w, 0) for k in range(n))
    transforms = tuple((w / W, 1.0, slot[k] * w / W, 0.0) for k in range(n))
    return AtlasLayout(W, h, offsets, transforms), tuple(order), score


def compose(layout: AtlasLayout, tiles: list[np.ndarray], fill=0) -> np.ndarray:
    """The atlas image: ``fill`` everywhere, each tile at its offset."""
    first = np.asarray(tiles[0])
    out = np.empty((layout.height, layout.width) + first.shape[2:], first.dtype)
    out[...] = fill
    for (x, y), t in zip(layout.offsets, tiles):
        t = np.asarray(t)
        out[y : y + t.shape[0], x : x + t.shape[1]] = t
    return out


def to_atlas(uvs, transform) -> tuple[tuple[float, float], ...]:
    su, sv, ou, ov = transform
    return tuple((float(u) * su + ou, float(v) * sv + ov) for u, v in uvs)


def distribute_variants(priority: list[str], fits, base: int = 4, start: dict | None = None) -> dict[str, int]:
    """Variants per grass type: at least ``base``, and as many more as ``fits`` allows, evenly
    first. ``start``: the counts to go on from (every type ``base`` when not given).

    ``priority``: the grass types, most placed first. ``fits(counts)`` says whether a set of
    counts still fits (the Build atlas at the size ``base`` each needs). Every type starts at
    ``base``. While one more for every type fits, every one gets it. When that no longer fits,
    one round goes down the priority list giving one more to each type that still fits; rounds
    repeat until one gives nothing. So the counts stay as even as the space allows, the most
    placed types get the extra first, and a type further down still gets one where only it
    fits.
    """
    counts = {m: int(start[m]) if start is not None else int(base) for m in priority}
    if not priority:
        return counts
    while True:
        trial = {m: counts[m] + 1 for m in priority}
        if fits(trial):
            counts = trial
            continue
        gave = 0
        for m in priority:
            trial = dict(counts)
            trial[m] += 1
            if fits(trial):
                counts = trial
                gave += 1
        if not gave:
            return counts
