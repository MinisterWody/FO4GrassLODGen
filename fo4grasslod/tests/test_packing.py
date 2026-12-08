"""Where the textures go in the Build atlas (packing.py): pieces on the alignment grid inside the
edge strip, rows cut between tiles, lines as close as the cards allow, and no card over another
texture's grass."""

from __future__ import annotations

import numpy as np
import pytest

from fo4grasslod import atlas, packing


def _covered(poly, H, W):
    """Texels whose centres a convex polygon (atlas texels) covers."""
    p = np.asarray(poly, float)
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    inside = np.ones((H, W), bool)
    area = sum(p[i - 1, 0] * p[i, 1] - p[i, 0] * p[i - 1, 1] for i in range(len(p)))
    sgn = 1 if area > 0 else -1
    for i in range(len(p)):
        (x0, y0), (x1, y1) = p[i - 1], p[i]
        inside &= sgn * ((x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0)) >= 0
    return inside


def _scene(seed, count=14):
    """Rows of grass-like tiles: opaque from the bottom up in a blob, a triangle card per tile whose
    tip reaches above it and whose base corners reach past its sides."""
    rng = np.random.default_rng(seed)
    rows, masks, polys = [], {}, {}
    for r in range(count):
        w = int(rng.choice([32, 64, 128]))
        h = int(rng.choice([32, 64]))
        n = int(rng.integers(1, 10))
        tiles, tm, tp = [], [], []
        for _ in range(n):
            m = np.zeros((h, w), bool)
            cx, top = rng.uniform(0.3, 0.7) * w, int(rng.uniform(0.2, 0.6) * h)
            half = rng.uniform(0.15, 0.4) * w
            for y in range(top, h):
                k = (y - top) / max(1, h - top)
                m[y, max(0, int(cx - half * (0.3 + 0.7 * k))) : int(cx + half * (0.3 + 0.7 * k)) + 1] = True
            tip = rng.uniform(0, 0.9) * h
            side = rng.uniform(0, 0.5) * w
            poly = [(cx, top - tip), (cx + half + side, h - 0.5), (cx - half - side, h - 0.5)]
            tiles.append(packing.tile_of(m, [poly]))
            tm.append(m)
            tp.append(poly)
        rows.append(packing.Row(f'r{r}', w, h, tuple(tiles)))
        masks[f'r{r}'] = tm
        polys[f'r{r}'] = tp
    return rows, masks, polys


def _check(made, rows, masks, polys):
    W, H, align = made.width, made.height, made.align
    by_key = {r.key: r for r in rows}
    owner = np.full((H, W), -1)
    opaque = np.zeros((H, W), bool)
    held = {}
    for k, p in enumerate(made.pieces):
        r = by_key[p.key]
        w, h = r.w, r.h
        # on the grid, inside the edge strip
        assert p.x % align == 0 and p.y % align == 0
        assert align <= p.x and p.x + p.count * w <= W - align and align <= p.y and p.y + h <= H - align
        assert (owner[p.y : p.y + h, p.x : p.x + p.count * w] == -1).all()  # no overlap
        owner[p.y : p.y + h, p.x : p.x + p.count * w] = k
        for j in range(p.count):
            opaque[p.y : p.y + h, p.x + j * w : p.x + (j + 1) * w] = masks[p.key][p.start + j]
        held.setdefault(p.key, []).append((p.start, p.count))
    # every tile of every row once, the pieces of a row in its order
    for r in rows:
        parts = sorted(held[r.key])
        assert [s for s, _c in parts] == [sum(c for _s, c in parts[:i]) for i in range(len(parts))]
        assert sum(c for _s, c in parts) == len(r.tiles)
    # no card over another piece's grass
    for k, p in enumerate(made.pieces):
        for j in range(p.count):
            if polys[p.key][p.start + j] is None:
                continue
            poly = np.asarray(polys[p.key][p.start + j]) + (p.x + j * by_key[p.key].w, p.y)
            assert not (_covered(poly, H, W) & opaque & (owner != k)).any(), (p.key, p.start + j)


@pytest.mark.parametrize('seed', range(6))
def test_pieces_on_the_grid_and_no_card_over_another_textures_grass(seed):
    rows, masks, polys = _scene(seed)
    made = packing.smallest(rows)
    assert made is not None and made.used <= made.height
    _check(made, rows, masks, polys)
    # in another shape of the same size, too, when the rows fit it
    other = packing.layout(rows, made.height, made.width) if made.width != made.height else None
    if other is not None:
        _check(other, rows, masks, polys)


def test_a_row_too_long_for_a_line_goes_on_in_the_next():
    m = np.zeros((32, 64), bool)
    m[16:, 20:44] = True
    tile = packing.tile_of(m, [[(32, 4), (50, 31.5), (14, 31.5)]])
    long = packing.Row('long', 64, 32, (tile,) * 12)
    made = packing.layout([long], 256, 512)
    assert made is not None and len(made.pieces) > 1 and made.lines == len(made.pieces)
    _check(made, [long], {'long': [m] * 12}, {'long': [[(32, 4), (50, 31.5), (14, 31.5)]] * 12})
    # the atlas plan finds every tile in its piece
    t = atlas.AtlasTile('long', np.zeros((32, 64 * 12, 4), np.uint8), None, [], tiles=12)
    plan = atlas.plan_of(made, [t])
    for p in made.pieces:
        for j in range(p.count):
            k = p.start + j
            su, _sv, ou, _ov = plan.transform('long', (k + 0.5) / 12)
            assert (ou + su * k / 12) * plan.width == pytest.approx(p.x + j * 64)


def _two_lines(below_opaque_side):
    """Two rows that each fill a line: the upper one's card reaches 40 texels below it on its
    right; the lower one has grass on one side only."""
    up_mask = np.zeros((64, 64), bool)
    up_mask[:, :28] = True
    down_card = [(36, 10), (60, 10), (48, 104)]
    upper = packing.Row('upper', 64, 64, (packing.tile_of(up_mask, [down_card]),))
    low_mask = np.zeros((64, 64), bool)
    if below_opaque_side == 'left':
        low_mask[:, :28] = True
    else:
        low_mask[:, 32:] = True
    lower = packing.Row('lower', 64, 64, (packing.tile_of(low_mask, []),))
    made = packing.layout([upper, lower], 96, 256)
    pos = {p.key: p for p in made.pieces}
    _check(made, [upper, lower], {'upper': [up_mask], 'lower': [low_mask]}, {'upper': [down_card], 'lower': [None]})
    return pos['lower'].y - (pos['upper'].y + 64)


def test_lines_lie_as_close_as_the_cards_allow():
    # the card may lie over the other line's transparent texels: no gap at all
    assert _two_lines('left') == 0
    # never over its grass: the gap is the card's reach, aligned
    assert _two_lines('right') == 48


def test_the_cards_reaching_furthest_sideways_sit_at_the_line_ends():
    m = np.ones((64, 64), bool)

    def row(key, left, right):
        return packing.Row(key, 64, 64, (packing.tile_of(m, [[(-left, 63), (32, 0), (64 + right, 63)]]),))

    rows = [row('a', 0, 0), row('wide_left', 60, 0), row('b', 0, 0), row('wide_right', 0, 60)]
    made = packing.layout(rows, 512, 128)
    assert made.lines == 1
    order = [p.key for p in sorted(made.pieces, key=lambda p: p.x)]
    assert order[0] == 'wide_left' and order[-1] == 'wide_right'
    # their reach goes into the edge strip and past the atlas's edge, not into a gap
    first = min(made.pieces, key=lambda p: p.x)
    assert first.x == made.align


def test_rows_that_do_not_fit_give_no_layout():
    rows, _m, _p = _scene(1)
    assert packing.layout(rows, 64, 64) is None
    assert packing.smallest(rows, max_side=64) is None
    assert packing.layout([], 64, 64).pieces == ()


def test_sizes_go_from_the_smallest():
    got = packing.sizes(5000, 256)
    assert got[0] == (128, 64) and all(a[0] * a[1] <= b[0] * b[1] for a, b in zip(got, got[1:]))
    assert all(w * h >= 5000 and max(w, h) <= 256 for w, h in got)
    assert packing.alignment(16) == packing.ATLAS_ALIGN and packing.alignment(256) == 64


def _trials(seed):
    """Layouts as the variant plan makes them: random scenes in several sizes, each then with one
    tile fewer in each row in turn."""
    rows, _m, _p = _scene(seed, count=30)
    first = packing.smallest(rows)
    for W, H in ((first.width, first.height), (first.height, first.width), (first.width, first.height // 2)):
        seq = [rows] + [
            rows[:i] + [packing.Row(r.key, r.w, r.h, r.tiles[:-1])] + rows[i + 1 :]
            for i, r in enumerate(rows)
            if len(r.tiles) > 1
        ]
        yield W, H, seq


def test_the_same_layouts_as_before_with_or_without_a_memo():
    """The layouts of 0.3.2's packing (its digest), with the trials' memo and without it."""
    import hashlib

    for memo in (None, {}):
        digest = hashlib.sha256()
        for seed in range(8):
            for W, H, seq in _trials(seed):
                trial_memo = None if memo is None else {}
                for rows in seq:
                    got = packing.layout(rows, W, H, trial_memo)
                    pieces = (
                        None if got is None else (got.width, got.height, got.align, got.lines, got.used, got.pieces)
                    )
                    digest.update(repr(pieces).encode())
        assert digest.hexdigest() == EXPECTED_LAYOUTS


# (computed with 0.3.2's packing.py)
EXPECTED_LAYOUTS = 'a642d1f1a819165b83f6db27973f7ac283309ccf77d03102a8d6e3fffa91f1cf'


def test_the_most_tiles_a_line_takes_is_what_trying_each_count_gives():
    """_Line.most: the counts fits says yes to, tried from the most down."""
    rng = np.random.default_rng(4)
    rows, _m, _p = _scene(3, count=30)
    for W in (256, 384, 512):
        align = packing.alignment(min(min(r.w, r.h) for r in rows))
        lines = packing._lines(rows, W, align) or []
        for ln in lines:
            for r in rng.choice(len(rows), 6, replace=False):
                row = rows[int(r)]
                n = len(row.tiles)
                for start in range(n):
                    left = n - start
                    tried = next((k for k in range(left, 0, -1) if ln.fits(packing._Part(row, start, k), W, align)), 0)
                    assert ln.most(row, start, left, W, align) == tried
