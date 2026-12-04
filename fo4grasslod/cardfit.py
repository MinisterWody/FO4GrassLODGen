"""Card trim and clamp footprints.

Card trim
    A card that encloses every opaque texel is held open by lone texels at blade tips: one
    speck moves a whole side. ``trimmed_fit`` chooses the card that minimises

        card area (texels) + trim * opaque texels it gives up

    where ``trim`` is how many texels of card area one grass texel is worth (light 32, medium 16,
    strong 8). A texel is given up when the card cannot show all of it (its square and
    the half texel around it that bilinear filtering can make visible): it is then erased
    from the texture, so no card edge ever crosses visible grass. For triangles, grass is
    also given up by reaching past the texture where its mip levels hold grass (those
    texels are erased, see below; averaged over the mip levels). Every side still lies one
    texel clear of the outermost texel it was fitted to, as in the plain fit.

Clamp footprint
    A UV outside the texture reads the texture's edge texels (clamp addressing). Only those
    texels have to be transparent, and only where a card really reaches outside:
    ``clamp_footprint`` gives exactly them for one mip level. Quads never leave the
    texture, so nothing is erased for them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .billboard import _support_fit_tables

TRIM_LEVELS = {'off': None, 'light': 32.0, 'medium': 16.0, 'strong': 8.0}
TRIM_MAX_SHARE = 0.05  # a side gives up at most this share of the opaque texels
TRIM_STEPS = 10  # choices per side between none and that share
TRIM_MIN_TEXELS = 16  # below this many opaque texels the plain fit is used
SHORTLIST = 48  # candidates re-ranked with the exact cost
SWEEPS = 3
CHUNK = 512  # direction sets searched at a time
SAFETY = 1.5  # half a texel plus the one-texel safety margin, per side
# A texel is shown when its square and half a texel around it are inside the card: next to
# a texel under the alpha cutoff, bilinear filtering shows it up to that far out.
SHOWN = 1.0
# Mip levels at least this many texels across count towards the erase cost; in smaller
# ones every edge texel is a large part of the tuft whatever the card does.
ERASE_MIN_SIDE = 8

DIRECTIONS = {'triangle': (3, 64), 'quad': (4, 32), 'rect': (4, 4)}


@dataclass(slots=True)
class TrimFit:
    shape: str
    polygon: np.ndarray  # k x 2, texture UV
    area: float  # texels
    drop: np.ndarray  # h x w bool: opaque texels the card gives up (to erase)
    erased: float  # grass texels erased at mip levels, averaged over the levels (triangles)
    cost: float

    @property
    def dropped(self) -> int:
        return int(self.drop.sum())


def trim_value(name: str | float | None) -> float | None:
    """'off' / 'light' / 'strong' (or a number) -> texels of card area per grass texel."""
    if name is None:
        return None
    if isinstance(name, str):
        if name not in TRIM_LEVELS:
            raise ValueError(f'unknown card trim: {name}')
        return TRIM_LEVELS[name]
    return float(name) if float(name) > 0 else None


# ---------------------------------------------------------------------------- footprint


def _clip(poly: np.ndarray, axis: int, bound: float, keep_below: bool) -> np.ndarray:
    """Sutherland-Hodgman against one axis-aligned line."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina = a[axis] <= bound if keep_below else a[axis] >= bound
        inb = b[axis] <= bound if keep_below else b[axis] >= bound
        if ina:
            out.append(a)
        if ina != inb:
            t = (bound - a[axis]) / (b[axis] - a[axis])
            out.append(a + t * (b - a))
    return np.asarray(out, np.float64).reshape(-1, 2)


def outside_ranges(polygon) -> list[tuple[int, float, float]]:
    """Where a card leaves the unit square: (side, from, to) along that side.

    Sides: 0 left (u < 0), 1 right (u > 1), 2 top (v < 0), 3 bottom (v > 1); the range runs
    along the other axis and may itself pass 0 or 1 (a corner)."""
    p = np.asarray(polygon, np.float64).reshape(-1, 2)
    eps = 1e-7
    out = []
    for side, (axis, bound, below) in enumerate(((0, 0.0, True), (0, 1.0, False), (1, 0.0, True), (1, 1.0, False))):
        reach = (bound - p[:, axis].min()) if below else (p[:, axis].max() - bound)
        if reach <= eps:
            continue
        part = _clip(p, axis, bound, below)
        if len(part) < 3:
            continue
        other = part[:, 1 - axis]
        out.append((side, float(other.min()), float(other.max())))
    return out


def _edge_texels(lo: float, hi: float, n: int, reach: float) -> tuple[int, int]:
    """Edge texels (first, last) that samples from ``lo`` to ``hi`` along an edge of ``n``
    texels can show: clamp addressing pins a sample to the edge texels' centres, and a
    texel shows where its bilinear weight can reach the alpha cutoff."""
    a = min(max(lo, 0.5 / n), 1.0 - 0.5 / n) * n - 0.5
    b = min(max(hi, 0.5 / n), 1.0 - 0.5 / n) * n - 0.5
    first = int(np.floor(a - reach + 1e-9)) + 1
    last = int(np.ceil(b + reach - 1e-9)) - 1
    return max(0, first), min(n - 1, last)


def clamp_footprint(polygons, height: int, width: int, *, threshold: int = 128) -> np.ndarray:
    """Edge texels of a ``height`` x ``width`` level that cards read from outside the texture.

    ``polygons`` are card polygons in the texture's UV space. A texel outside this mask is
    never visible past the texture's edge, so it can keep its grass."""
    mask = np.zeros((int(height), int(width)), bool)
    reach = 1.0 - min(254, max(1, int(threshold))) / 255.0
    for poly in polygons:
        for side, lo, hi in outside_ranges(poly):
            if side < 2:
                a, b = _edge_texels(lo, hi, height, reach)
                if a <= b:
                    mask[a : b + 1, 0 if side == 0 else width - 1] = True
            else:
                a, b = _edge_texels(lo, hi, width, reach)
                if a <= b:
                    mask[0 if side == 2 else height - 1, a : b + 1] = True
    return mask


def footprint_eraser(polygons, *, threshold: int = 128):
    """``erase(height, width)`` for dds.mip_chain: the clamp footprint of these cards."""
    polygons = [np.asarray(p, np.float64).reshape(-1, 2) for p in polygons]
    if not any(outside_ranges(p) for p in polygons):
        return None

    def erase(height: int, width: int) -> np.ndarray:
        return clamp_footprint(polygons, height, width, threshold=threshold)

    return erase


# ------------------------------------------------------------------------- trimmed fit


def _levels(count: int) -> np.ndarray:
    top = int(TRIM_MAX_SHARE * count)
    if top < 1:
        return np.zeros(1, np.int64)
    steps = np.unique(np.round(np.geomspace(1, top, TRIM_STEPS)).astype(np.int64))
    return np.concatenate([[0], steps])


def _side_tables(proj: np.ndarray, levels: np.ndarray, slack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per direction and level: the support value of the texels left after setting aside
    the outermost ones, and how many texels lie more than ``slack`` beyond it (those are
    the ones a side placed there cannot show). ``proj``: directions x texels (each
    direction's values side by side; they are sorted where they lie)."""
    d, n = proj.shape
    m = int(min(n - 1, levels[-1]))
    neg = -proj
    if m + 1 < n:
        neg.partition(m, axis=1)
    top = np.sort(neg[:, : m + 1], axis=1) if m + 1 < n else np.sort(neg, axis=1)  # d x (m + 1), rising
    lv = np.minimum(levels, m)
    keep = -top[:, lv]  # d x L
    beyond = np.empty(keep.shape, np.int64)
    for j in range(d):
        beyond[j] = np.searchsorted(top[j], top[j, lv] - slack[j] - 1e-12, side='left')
    return keep, beyond


def _search_inputs(opaque: np.ndarray, shape: str) -> dict:
    """What the search starts from, worked out with numpy (the Rust search is given
    these): the opaque texels, their centres, the direction tables, the product of the two (a
    BLAS product: its rounding is the CPU's) and the trim levels."""
    k, dirs = DIRECTIONS[shape]
    h, w = opaque.shape
    ys, xs = np.nonzero(opaque)
    pts = np.column_stack([(xs + 0.5) / w, (ys + 0.5) / h])
    tables = _support_fit_tables(k, dirs)
    normals = tables[0]
    return {
        'ys': ys,
        'xs': xs,
        'pts': pts,
        'normals': normals,
        'C': tables[1].astype(np.int64),
        'ax': tables[4],
        'bx': tables[5],
        'ay': tables[6],
        'by': tables[7],
        'product': pts @ normals.T,
        'levels': _levels(len(pts)),
    }


class _Search:
    """Every k-gon of sampled support directions, for one opaque mask."""

    def __init__(self, opaque: np.ndarray, shape: str, inputs=None):
        self.shape = shape
        self.k, _dirs = DIRECTIONS[shape]
        self.h, self.w = opaque.shape
        inputs = inputs or _search_inputs(opaque, shape)
        self.ys, self.xs, self.pts = inputs['ys'], inputs['xs'], inputs['pts']
        self.normals, self.C = inputs['normals'], inputs['C']
        self.ax, self.bx, self.ay, self.by = inputs['ax'], inputs['bx'], inputs['ay'], inputs['by']
        # Each direction's values side by side (the product is worked out as before).
        self.proj = np.ascontiguousarray(inputs['product'].T)
        self.levels = inputs['levels']
        texel = np.abs(self.normals[:, 0]) / self.w + np.abs(self.normals[:, 1]) / self.h
        self.margin = SAFETY * texel
        self.slack = (SAFETY - SHOWN) * texel
        self.keep, self.beyond = _side_tables(self.proj, self.levels, self.slack)
        self.inside_only = shape != 'triangle'
        self._next = np.roll(np.arange(self.k), -1)

    def _polygons(self, sup: np.ndarray, rows=None):
        """sup: M x Q x k support values -> vertices (x, y), area (UV), validity."""
        sel = slice(None) if rows is None else rows
        nxt = sup[..., self._next]
        ax, bx, ay, by = (t[sel][:, None, :] for t in (self.ax, self.bx, self.ay, self.by))
        x = ax * sup + bx * nxt
        y = ay * sup + by * nxt
        if self.k == 3:
            # Three half-planes whose normals surround the origin always bound a triangle.
            ok = np.ones(x.shape[:-1], bool)
        else:
            nrm = self.normals[self.C[sel]]  # M x k x 2
            vals = x[..., :, None] * nrm[:, None, None, :, 0] + y[..., :, None] * nrm[:, None, None, :, 1]
            ok = (vals <= sup[..., None, :] + 1e-7).all(axis=(-1, -2))
        if self.inside_only:
            ok &= ((x >= -1e-8) & (x <= 1 + 1e-8) & (y >= -1e-8) & (y <= 1 + 1e-8)).all(axis=-1)
        area = 0.5 * np.abs((x * y[..., self._next] - y * x[..., self._next]).sum(axis=-1))
        return x, y, area, ok

    def _descend(self, rows: np.ndarray, lam: float):
        """Best levels of the direction sets ``rows`` (coordinate descent from the plain
        fit): levels, area in texels, cost."""
        k, L = self.k, len(self.levels)
        C = self.C[rows]
        T = (self.keep + self.margin[:, None])[C]  # m x k x L
        B = self.beyond[C]
        idx = np.arange(len(rows))
        sides = np.arange(k)[None, :]
        lev = np.zeros((len(rows), k), np.int64)
        sup = T[:, :, 0].copy()
        wh = float(self.w * self.h)
        for _ in range(SWEEPS if L > 1 else 0):
            moved = False
            for i in range(k):
                trial = np.repeat(sup[:, None, :], L, axis=1)
                trial[:, :, i] = T[:, i, :]
                _x, _y, area, ok = self._polygons(trial, rows)
                beyond = B[idx[:, None], sides, lev].sum(axis=1) - B[idx, i, lev[:, i]]
                cost = np.where(ok, area * wh + lam * (beyond[:, None] + B[:, i, :]), np.inf)
                best = cost.argmin(axis=1)
                better = cost[idx, best] < cost[idx, lev[:, i]] - 1e-9
                if better.any():
                    moved = True
                    lev[better, i] = best[better]
                    sup[better, i] = T[better, i, best[better]]
            if not moved:
                break
        _x, _y, area, ok = self._polygons(sup[:, None, :], rows)
        area = area[:, 0] * wh
        cost = np.where(ok[:, 0], area + lam * B[idx[:, None], sides, lev].sum(axis=1), np.inf)
        return lev, area, cost

    def candidates(self, lam: float, count: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """The ``count`` best direction sets by area + lam * texels their sides cannot show,
        each with its best levels: (directions, levels, area in texels).

        A direction set cannot beat its own area with every side fully trimmed, so the sets
        are tried in that order and the search stops once that bound passes the ``count``-th
        best cost found."""
        wh = float(self.w * self.h)
        T = self.keep + self.margin[:, None]
        _x, _y, least, _ok = self._polygons(T[self.C, -1][:, None, :])
        least = np.nan_to_num(least[:, 0] * wh, nan=0.0, posinf=0.0)
        order = np.argsort(least, kind='stable')
        found: list[tuple[float, int, np.ndarray, float]] = []
        for start in range(0, len(order), CHUNK):
            rows = order[start : start + CHUNK]
            if len(found) >= count and least[rows[0]] > found[count - 1][0]:
                break
            lev, area, cost = self._descend(rows, lam)
            for j in np.flatnonzero(np.isfinite(cost)):
                found.append((float(cost[j]), int(rows[j]), lev[j].copy(), float(area[j])))
            found.sort(key=lambda f: (f[0], f[1]))
            del found[max(count, 1) :]
        return [(self.C[row], lev, area) for _cost, row, lev, area in found]

    def polygon(self, dirs: np.ndarray, lev: np.ndarray) -> np.ndarray:
        j = int(np.flatnonzero((self.C == dirs).all(axis=1))[0])
        sup = (self.keep + self.margin[:, None])[dirs, lev]
        x, y, _a, _ok = self._polygons(sup[None, None, :], np.array([j]))
        poly = np.column_stack([x[0, 0], y[0, 0]])
        return np.clip(poly, 0.0, 1.0) if self.inside_only else poly

    def dropped(self, dirs: np.ndarray, lev: np.ndarray) -> np.ndarray:
        """Opaque texels (as a mask over the point list) the card cannot show whole."""
        return (self.proj[dirs] > ((self.keep[dirs, lev] + self.slack[dirs]) + 1e-12)[:, None]).any(axis=0)


def _pools(opaque: np.ndarray) -> list[np.ndarray]:
    """Opaque base texels under each texel of the mip levels that count (level 1 first)."""
    h, w = opaque.shape
    out = []
    n = 1
    while h % (1 << n) == 0 and w % (1 << n) == 0 and min(h >> n, w >> n) >= ERASE_MIN_SIDE:
        f = 1 << n
        out.append(opaque.reshape(h >> n, f, w >> n, f).sum(axis=(1, 3)))
        n += 1
    return out


def erase_cost(polygon, pools: list[np.ndarray], ys, xs, gone, threshold: int) -> float:
    """Grass texels (base level equivalents) in the card's clamp footprint, averaged over
    the base level (none) and the mip levels in ``pools``. ``gone`` marks dropped texels."""
    if not pools or not outside_ranges(polygon):
        return 0.0
    total = 0.0
    for n, pool in enumerate(pools, start=1):
        fp = clamp_footprint([polygon], *pool.shape, threshold=threshold)
        if not fp.any():
            continue
        total += float(pool[fp].sum())
        if gone.any():
            total -= float(fp[ys[gone] >> n, xs[gone] >> n].sum())
    return total / (len(pools) + 1)


def trimmed_fit(
    opaque: np.ndarray, shape: str, trim: float, *, threshold: int = 128, erase: bool = True
) -> TrimFit | None:
    """The card of ``shape`` ('triangle', 'quad' or 'rect') with the lowest trim cost, or
    None when the mask is too small to trim (use the plain fit)."""
    opaque = np.asarray(opaque, bool)
    if int(opaque.sum()) < TRIM_MIN_TEXELS:
        return None
    lam = float(trim)
    # the Rust search (the Rust code setting): this function is its reference
    from time import perf_counter

    from . import rust

    use = rust.mode()
    inputs = got = None
    err, tn, ti = '', 0.0, 0.0
    if use != 'off':
        t = perf_counter()
        inputs = _search_inputs(opaque, shape)
        ti = perf_counter() - t  # (numpy's part, which both share)
        try:
            got = rust.trim_fit(
                opaque,
                DIRECTIONS[shape][0],
                inputs['normals'],
                inputs['C'],
                inputs['ax'],
                inputs['bx'],
                inputs['ay'],
                inputs['by'],
                inputs['product'],
                inputs['levels'],
                lam,
                threshold,
                erase,
                shape == 'triangle',
            )
            got = None if got is None else TrimFit(shape, *got)
        except rust.Unavailable as e:
            err, got = str(e), None
        tn = perf_counter() - t
        if use == 'on' and not err:
            rust.tally('card_trim', 'used', rust_seconds=tn)
            return got
    t = perf_counter()
    fit = _trimmed_fit(opaque, shape, lam, threshold, erase, inputs)
    if use != 'off':
        tp = perf_counter() - t + ti
        if err:
            rust.tally('card_trim', 'python', python_seconds=tp, detail=err)
        else:
            diff = rust.first_difference(fit, got) if fit is not None and got is not None else None
            if (fit is None) != (got is None):
                diff = f'Python {fit is not None}, Rust {got is not None}'
            rust.tally('card_trim', 'different' if diff else 'same', tp, tn, diff or '')
    return fit


def _trimmed_fit(opaque, shape: str, lam: float, threshold: int, erase: bool, inputs=None) -> TrimFit | None:
    search = _Search(opaque, shape, inputs)
    pools = _pools(opaque) if (erase and shape == 'triangle') else []
    best = None
    for dirs, lev, area in search.candidates(lam, SHORTLIST if pools else 1):
        gone = search.dropped(dirs, lev)
        poly = search.polygon(dirs, lev)
        erased = erase_cost(poly, pools, search.ys, search.xs, gone, threshold) if pools else 0.0
        cost = area + lam * (int(gone.sum()) + erased)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, poly, area, gone, erased)
    if best is None:
        return None
    cost, poly, area, gone, erased = best
    drop = np.zeros(opaque.shape, bool)
    drop[search.ys[gone], search.xs[gone]] = True
    return TrimFit(shape, poly, float(area), drop, float(erased), float(cost))


def shown(polygon, height: int, width: int) -> np.ndarray:
    """Texels the card shows whole: their square and half a texel around it are inside it."""
    p = np.asarray(polygon, np.float64).reshape(-1, 2)
    n = len(p)
    twice = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    sign = 1.0 if twice > 0 else -1.0
    # Only texels whose centres lie within the card's bounding box can be inside it (
    # the test runs there alone, the same test on the same centres). A card without area keeps
    # the whole texture, as edges too short to have a direction are skipped.
    x0b, x1b, y0b, y1b = 0, width, 0, height
    if twice != 0:
        x0b = max(0, math.floor(p[:, 0].min() * width - 0.5) - 1)
        x1b = min(width, math.ceil(p[:, 0].max() * width - 0.5) + 2)
        y0b = max(0, math.floor(p[:, 1].min() * height - 0.5) - 1)
        y1b = min(height, math.ceil(p[:, 1].max() * height - 0.5) + 2)
    out = np.zeros((height, width), bool)
    if x0b >= x1b or y0b >= y1b:
        return out
    ys, xs = np.mgrid[y0b:y1b, x0b:x1b]
    cx, cy = (xs + 0.5) / width, (ys + 0.5) / height
    inside = np.ones(cx.shape, bool)
    for i in range(n):
        (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
        # Outward normal of this edge (UV space), not normalised.
        nx, ny = sign * (y1 - y0), -sign * (x1 - x0)
        length = float(np.hypot(nx, ny))
        if length < 1e-12:
            continue
        nx, ny = nx / length, ny / length
        margin = SHOWN * (abs(nx) / width + abs(ny) / height)
        inside &= (cx - x0) * nx + (cy - y0) * ny + margin <= 1e-7
    out[y0b:y1b, x0b:x1b] = inside
    return out


# With texconv the file is BC7, while cards are fitted to the texture as the built-in BC3
# encoder stores it. The written file is therefore checked again, and texels BC7 turned
# opaque outside the cards are erased and the texture compressed again, at most this often.
BC7_CHECK_ROUNDS = 3


def shown_at(polygon, height: int, width: int, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """``shown(polygon, height, width)[ys, xs]``, tested at those texels alone: the
    same test on the same centres, each texel on its own."""
    p = np.asarray(polygon, np.float64).reshape(-1, 2)
    n = len(p)
    twice = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    sign = 1.0 if twice > 0 else -1.0
    x0b, x1b, y0b, y1b = 0, width, 0, height
    if twice != 0:
        x0b = max(0, math.floor(p[:, 0].min() * width - 0.5) - 1)
        x1b = min(width, math.ceil(p[:, 0].max() * width - 0.5) + 2)
        y0b = max(0, math.floor(p[:, 1].min() * height - 0.5) - 1)
        y1b = min(height, math.ceil(p[:, 1].max() * height - 0.5) + 2)
    out = np.zeros(len(ys), bool)
    if x0b >= x1b or y0b >= y1b or not len(ys):
        return out
    box = np.flatnonzero((xs >= x0b) & (xs < x1b) & (ys >= y0b) & (ys < y1b))
    if not len(box):
        return out
    cx, cy = (xs[box] + 0.5) / width, (ys[box] + 0.5) / height
    inside = np.ones(len(box), bool)
    for i in range(n):
        (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
        nx, ny = sign * (y1 - y0), -sign * (x1 - x0)
        length = float(np.hypot(nx, ny))
        if length < 1e-12:
            continue
        nx, ny = nx / length, ny / length
        margin = SHOWN * (abs(nx) / width + abs(ny) / height)
        inside &= (cx - x0) * nx + (cy - y0) * ny + margin <= 1e-7
    out[box] = inside
    return out


def cut_texels(alpha: np.ndarray, polygons, threshold: int = 128) -> np.ndarray:
    """Opaque texels of a texture that none of its cards shows whole (``shown``): a card
        edge would cut through them. ``polygons`` are the cards, in the texture's UV space.

    The cards are tested at the opaque texels alone, each card at those no card
        before it shows: the same texels as testing every texel."""
    h, w = alpha.shape
    opaque = np.asarray(alpha) >= int(threshold)
    ys, xs = np.nonzero(opaque)
    for polygon in polygons:
        if not len(ys):
            break
        keep = ~shown_at(polygon, h, w, ys, xs)
        ys, xs = ys[keep], xs[keep]
    out = np.zeros((h, w), bool)
    out[ys, xs] = True
    return out
