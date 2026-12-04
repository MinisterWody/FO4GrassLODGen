"""Card trim and the clamp footprint: smaller cards, and nothing erased that no card reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fo4grasslod import cardfit, visual
from fo4grasslod.atlas import card_polygons
from fo4grasslod.billboard import _dilate, _support_fit
from fo4grasslod.canvas_opt import (
    SHAPE_AUTO,
    SHAPE_QUAD,
    SHAPE_RECT,
    SHAPE_TRIANGLE,
    TextureMapping,
    decode_runtime,
    fit_card,
    trim_card,
)
from fo4grasslod.dds import dds_layout, decode_dds_level, mip_chain
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings
from test_pipeline_bake import MODEL, _stage, _tuft_texture, small_view_raster  # noqa: F401  (autouse fixture)
from fo4grasslod import rust


def _mapping(w, h):
    return TextureMapping(float(w), float(h), 0.0, 0.0, w, h)


def _tuft(size=64, specks=((6, 5), (7, 58), (20, 3))):
    """A tapered tuft with lone texels at blade-tip height, far from it."""
    op = np.zeros((size, size), bool)
    yy, xx = np.mgrid[0:size, 0:size]
    t = np.clip((yy - 14) / (size - 16), 0, 1)
    op[(yy >= 14) & (yy < size - 1) & (np.abs(xx - (size - 1) / 2) <= size * 0.42 * t)] = True
    for y, x in specks:
        op[y, x] = True
    return op


def _rgba(op):
    out = np.zeros(op.shape + (4,), np.uint8)
    out[op] = (70, 150, 60, 255)
    return out


def _area(poly):
    p = np.asarray(poly, float)
    return abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2


def _sample(alpha, u, v):
    """Bilinear sample with clamp addressing, as the game reads a texture level."""
    h, w = alpha.shape
    x, y = np.clip(u * w - 0.5, 0, w - 1), np.clip(v * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    a = alpha.astype(float)
    return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y1, x0] * (1 - fx) + a[y1, x1] * fx) * fy


def _inside(poly, u, v):
    p = np.asarray(poly, float)
    n = len(p)
    twice = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    res = np.ones(np.shape(u), bool)
    for i in range(n):
        (x0, y0), (x1, y1) = p[i], p[(i + 1) % n]
        res &= np.sign(twice) * ((x1 - x0) * (v - y0) - (y1 - y0) * (u - x0)) >= -1e-9
    return res


def _outside_points(poly, count=20000, seed=5):
    """Random points of a card that lie outside the texture."""
    p = np.asarray(poly, float)
    pts = np.random.default_rng(seed).random((count, 2)) * (p.max(0) - p.min(0)) + p.min(0)
    u, v = pts[:, 0], pts[:, 1]
    keep = _inside(p, u, v) & ((u < 0) | (u > 1) | (v < 0) | (v > 1))
    return u[keep], v[keep]


# ----------------------------------------------------------------------------- the fit


@pytest.mark.parametrize('shape', ('triangle', 'quad', 'rect'))
def test_untrimmed_fit_is_the_plain_fit(shape):
    op = _tuft()
    # A texel is never worth giving up, and overhang is free: the plain fit, except that a
    # side may stop half a texel short of a texel it still shows whole.
    fit = cardfit.trimmed_fit(op, shape, 1e12, erase=False)
    k, dirs = cardfit.DIRECTIONS[shape]
    _poly, plain = _support_fit(_dilate(op, 1), k, dirs, allow_outside=shape == 'triangle')
    assert fit.dropped == 0 and 0.9 * plain * op.size < fit.area <= plain * op.size * (1 + 1e-9)
    assert cardfit.shown(fit.polygon, *op.shape)[op].all()


@pytest.mark.parametrize('shape', ('triangle', 'quad', 'rect'))
def test_trim_gives_up_the_specks_for_a_smaller_card(shape):
    op = _tuft()
    plain = cardfit.trimmed_fit(op, shape, 1e12)
    fit = cardfit.trimmed_fit(op, shape, cardfit.TRIM_LEVELS['light'])
    assert fit.area < 0.85 * plain.area
    # Exactly the three specks are given up, none of the tuft.
    assert sorted(map(tuple, np.argwhere(fit.drop))) == [(6, 5), (7, 58), (20, 3)]
    # Every texel it keeps is shown whole, and the sides keep their margin to the tuft.
    kept = op & ~fit.drop
    assert cardfit.shown(fit.polygon, *op.shape)[kept].all()
    assert _area(fit.polygon) * op.size == pytest.approx(fit.area)
    if shape != 'triangle':
        assert fit.polygon.min() >= 0 and fit.polygon.max() <= 1


def test_trim_strength_orders_the_cards():
    rng = np.random.default_rng(11)
    op = _tuft(specks=())
    op |= (rng.random(op.shape) < 0.012) & (np.mgrid[0:64, 0:64][0] < 40)  # scattered tips
    areas, drops = [], []
    for name in ('light', 'medium', 'strong'):
        fit = cardfit.trimmed_fit(op, 'triangle', cardfit.TRIM_LEVELS[name])
        areas.append(fit.area)
        drops.append(fit.dropped)
        assert cardfit.shown(fit.polygon, *op.shape)[op & ~fit.drop].all()
    assert areas[0] >= areas[1] >= areas[2] and drops[0] <= drops[1] <= drops[2]
    assert areas[2] < areas[0] and drops[2] > drops[0]
    assert cardfit.trim_value('off') is None and cardfit.trim_value('light') == 32
    with pytest.raises(ValueError):
        cardfit.trim_value('extreme')


def test_a_solid_tuft_loses_nothing():
    op = _tuft(specks=())
    # A triangle fits the tapered tuft at any strength, and light trim takes next to nothing
    # from it with any shape. (A strong rectangle does shave the corners of its base: three
    # texels in a hundred for a card a fifth smaller.)
    for name in ('light', 'medium', 'strong'):
        assert cardfit.trimmed_fit(op, 'triangle', cardfit.TRIM_LEVELS[name]).dropped == 0
    for shape in ('quad', 'rect'):
        assert cardfit.trimmed_fit(op, shape, cardfit.TRIM_LEVELS['light']).dropped <= 0.002 * op.sum()
    strong = cardfit.trimmed_fit(op, 'rect', cardfit.TRIM_LEVELS['strong'])
    assert strong.dropped <= 0.04 * op.sum() and strong.area < 0.85 * cardfit.trimmed_fit(op, 'rect', 1e12).area
    assert cardfit.trimmed_fit(np.zeros((16, 16), bool), 'triangle', 8.0) is None  # nothing to fit


def test_pruned_search_finds_the_same_card(monkeypatch):
    rng = np.random.default_rng(3)
    op = _tuft(specks=())
    inner = np.zeros(op.shape, bool)
    inner[2:44, 2:62] = True  # textures keep a transparent border
    op |= (rng.random(op.shape) < 0.01) & inner
    fast = [cardfit.trimmed_fit(op, s, 16.0) for s in ('triangle', 'quad')]
    monkeypatch.setattr(cardfit, 'CHUNK', 10**9)  # every direction set
    full = [cardfit.trimmed_fit(op, s, 16.0) for s in ('triangle', 'quad')]
    for a, b in zip(fast, full):
        assert a.cost == pytest.approx(b.cost) and np.array_equal(a.drop, b.drop)


def test_triangle_prefers_to_overhang_where_the_mips_are_empty():
    # Grass against the left edge at half height: a triangle reaching out there would have
    # that grass erased at the mip levels. The erase cost counts it; without it the fit
    # goes by card area and dropped texels alone.
    op = np.zeros((64, 64), bool)
    yy, xx = np.mgrid[0:64, 0:64]
    op[(yy >= 30) & (yy < 63) & (xx >= 1) & (xx < 63)] = True
    op[(yy >= 8) & (yy < 30) & (np.abs(xx - 31.5) <= (yy - 6) * 0.7)] = True
    with_cost = cardfit.trimmed_fit(op, 'triangle', 16.0)
    without = cardfit.trimmed_fit(op, 'triangle', 16.0, erase=False)
    assert without.erased == 0.0  # not measured
    ys, xs = np.nonzero(op)
    gone = without.drop[ys, xs]
    erased_without = cardfit.erase_cost(without.polygon, cardfit._pools(op), ys, xs, gone, 128)
    assert with_cost.erased <= erased_without
    assert with_cost.cost <= without.area + 16.0 * (without.dropped + erased_without) + 1e-6


# ---------------------------------------------------------------- trim on the texture


def test_trim_card_erases_what_the_card_gives_up():
    op = _tuft()
    rgba = _rgba(op)
    m = _mapping(64, 64)
    out, decoded, card, erased = trim_card(rgba, m, SHAPE_TRIANGLE, trim='light')
    assert card.shape == SHAPE_TRIANGLE and erased >= 3
    for y, x in ((6, 5), (7, 58), (20, 3)):
        assert out[y, x, 3] == 0 and decoded[y, x, 3] < 128
    # On the compressed texture, a card edge only crosses transparent texels.
    opaque = decoded[..., 3] >= 128
    assert cardfit.shown(card.texture_uv, 64, 64)[opaque].all()
    assert np.array_equal(decoded, decode_runtime(out))
    # The input is not modified, and the tuft itself is untouched.
    assert rgba[6, 5, 3] == 255 and int(opaque.sum()) >= int(op.sum()) - erased
    plain = fit_card(decode_runtime(rgba), m, SHAPE_TRIANGLE)
    assert card.area_texels < 0.85 * plain.area_texels


def test_trim_off_is_the_plain_fit():
    rgba = _rgba(_tuft())
    m = _mapping(64, 64)
    for trim in (None, 'off'):
        out, decoded, card, erased = trim_card(rgba, m, SHAPE_QUAD, trim=trim)
        assert out is rgba and erased == 0
        assert card == fit_card(decoded, m, SHAPE_QUAD)


def test_shape_is_chosen_from_the_trimmed_cards():
    m = _mapping(64, 64)
    tapered = _rgba(_tuft())
    assert trim_card(tapered, m, SHAPE_AUTO, trim='light')[2].shape == SHAPE_TRIANGLE
    assert trim_card(tapered, m, SHAPE_AUTO, trim='light', triangle_allowance=0.5)[2].shape == SHAPE_QUAD
    box = np.zeros((64, 64), bool)
    box[6:60, 5:59] = True
    assert trim_card(_rgba(box), m, SHAPE_AUTO, trim='light')[2].shape == SHAPE_QUAD
    assert trim_card(_rgba(box), m, SHAPE_AUTO, trim='light', triangle_allowance=2.5)[2].shape == SHAPE_TRIANGLE
    # Specks at the top corners make the plain triangle too large for the allowance; the
    # trimmed one is not held open by them.
    held = _tuft(specks=((2, 2), (2, 61), (3, 1), (3, 62)))
    plain = trim_card(_rgba(held), m, SHAPE_AUTO, trim='off', triangle_allowance=1.1)[2]
    trimmed = trim_card(_rgba(held), m, SHAPE_AUTO, trim='strong', triangle_allowance=1.1)[2]
    assert plain.shape == SHAPE_QUAD and trimmed.shape == SHAPE_TRIANGLE


def test_fit_uses_the_alpha_cutoff():
    op = _tuft(specks=())
    rgba = _rgba(op)
    rgba[4:8, 4:8] = (70, 150, 60, 100)  # visible only with a cutoff of 100 or lower
    m = _mapping(64, 64)
    high = fit_card(decode_runtime(rgba), m, SHAPE_RECT)
    low = fit_card(decode_runtime(rgba), m, SHAPE_RECT, threshold=64)
    assert np.asarray(low.texture_uv)[:, 1].min() < np.asarray(high.texture_uv)[:, 1].min()


# --------------------------------------------------------------------- clamp footprint


def test_footprint_is_only_the_edge_texels_a_card_reads():
    # A card inside the texture reads nothing from outside.
    quad = [(0.1, 0.9), (0.9, 0.9), (0.9, 0.1), (0.1, 0.1)]
    assert not cardfit.clamp_footprint([quad], 8, 8).any() and cardfit.footprint_eraser([quad]) is None
    # A triangle whose apex is above the texture and whose base corners are beside it.
    tri = [(-0.25, 1.0), (0.5, -0.5), (1.25, 1.0)]
    fp = cardfit.clamp_footprint([tri], 8, 8)
    ring = np.zeros((8, 8), bool)
    ring[0] = ring[-1] = ring[:, 0] = ring[:, -1] = True
    assert fp.any() and not (fp & ~ring).any()  # edge texels only
    # Top: the sides cross v = 0 at u = 0.25 and 0.75, so texels 2..5. Sides: the sides
    # cross u = 0 and u = 1 at v = 0.5, so rows 4..7. Nothing else.
    assert fp[0].tolist() == [False, False, True, True, True, True, False, False]
    assert fp[:, 0].tolist() == fp[:, -1].tolist() == [False] * 4 + [True] * 4
    assert int(fp.sum()) == 4 + 4 + 4
    # A lower alpha cutoff shows more of a neighbouring texel, so the footprint grows.
    assert cardfit.clamp_footprint([tri], 8, 8, threshold=64).sum() > fp.sum()
    # Past a corner, the corner texel.
    corner = [(-0.5, -0.5), (0.05, -0.5), (-0.5, 0.05)]
    assert np.argwhere(cardfit.clamp_footprint([corner], 8, 8)).tolist() == [[0, 0]]
    # Reaching further along the edges takes the texels it reads there, and no others.
    wider = [(-0.5, -0.5), (0.2, -0.5), (-0.5, 0.2)]
    assert np.argwhere(cardfit.clamp_footprint([wider], 8, 8)).tolist() == [[0, 0], [0, 1], [1, 0]]
    # A base lying exactly on the edge is not outside.
    flat = [(0.0, 1.0), (0.5, 0.2), (1.0, 1.0)]
    assert not cardfit.clamp_footprint([flat], 8, 8).any()


@pytest.mark.parametrize('threshold', (128, 80))
def test_mip_levels_erase_only_the_footprint_and_never_smear(threshold):
    # Grass against every edge at the mip levels, and a triangle reaching past three of them.
    base = np.zeros((64, 64, 4), np.uint8)
    base[1:63, 1:63] = (70, 150, 60, 255)
    tri = [(-0.3, 1.0), (0.5, -0.6), (1.3, 1.0)]
    erase = cardfit.footprint_eraser([tri], threshold=threshold)
    levels = mip_chain(base, threshold=threshold, erase=erase)
    plain = mip_chain(base, threshold=threshold)
    framed = mip_chain(base, threshold=threshold, transparent_border=True)
    u, v = _outside_points(tri)
    assert len(u) > 1000
    for lv, pl, fr in zip(levels[1:], plain[1:], framed[1:]):
        h, w = lv.shape[:2]
        fp = erase(h, w)
        assert (lv[..., 3][fp] == 0).all()
        # Nothing the card reads from outside the texture is visible, at any level.
        assert (_sample(lv[..., 3], u, v) < threshold).all()
        if min(h, w) >= 4:
            # The bottom edge is not read from outside: its grass stays (the frame erased it).
            keep = ~fp
            keep[1:-1, 1:-1] = False
            assert (lv[..., 3][keep] >= threshold).any() and (fr[..., 3][keep] == 0).all()
        # Without the footprint this grass would smear across the overhang.
        if min(h, w) >= 2:
            assert (_sample(pl[..., 3], u, v) >= threshold).any()
    # More grass is left at the small levels than inside the frame (4 x 4: the bottom edge).
    assert (levels[4][..., 3] >= threshold).sum() > (framed[4][..., 3] >= threshold).sum()
    # A card inside the texture erases nothing at all.
    assert cardfit.footprint_eraser([[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]]) is None


# ----------------------------------------------------------------------------- the bake


def _specked_stage(root):
    staged = _stage(root)
    img = _tuft_texture()
    for y, x in ((6, 2), (7, 3), (6, 60), (7, 61), (12, 1), (12, 62)):
        img[y : y + 2, x : x + 2] = (70, 150, 60, 255)
    Image.fromarray(img, 'RGBA').save(root / 'textures' / 'fake' / 'tuft_d.dds', format='DDS')
    return staged


def _levels(path):
    raw = Path(path).read_bytes()
    return [np.asarray(decode_dds_level(raw, k))[..., 3] for k in range(len(dds_layout(raw).levels))]


def _bake(tmp_path, name, staged, **look):
    rt = tmp_path / name
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', rt, workers=1, quality='high', visual=VisualSettings(**look)
    )
    return rt, cards[MODEL], bakes[MODEL]


def _textures(rt, card, bake):
    polys = card_polygons(MODEL, card)
    for view in bake.views:
        yield view, _levels(rt / Path(*view.texture.split('\\'))), polys[view.texture]


def test_bake_with_trim_gives_smaller_cards_and_no_cut_grass(tmp_path):
    staged = _specked_stage(tmp_path / 'stage')
    off = _bake(tmp_path, 'off', staged, card_trim='off')
    on = _bake(tmp_path, 'on', staged, card_trim='strong')
    assert sum(v.trimmed_texels for v in off[2].views) == 0
    assert sum(v.trimmed_texels for v in on[2].views) > 0
    assert all(v.opaque_texels > v.trimmed_texels for v in on[2].views)
    assert on[1].card_area_ratio < off[1].card_area_ratio
    for rt, card, bake in (off, on):
        for view, levels, polygons in _textures(rt, card, bake):
            h, w = levels[0].shape
            # Base level: every opaque texel lies whole inside a card (4 variations in a row).
            whole = np.zeros((h, w), bool)
            for p in polygons:
                whole |= _texel_inside(p, h, w)
            assert whole[levels[0] >= 128].all(), view.view
            # Every level: nothing visible where a card reaches outside the texture.
            for p in polygons:
                u, v = _outside_points(p, 4000)
                for lv in levels:
                    assert (_sample(lv, u, v) < 128).all()


def _texel_inside(poly, h, w):
    """Texels whose four corners are inside the card (to a thousandth of a texel)."""
    ys, xs = np.mgrid[0:h, 0:w]
    res = np.ones((h, w), bool)
    for dx in (1e-3, 1 - 1e-3):
        for dy in (1e-3, 1 - 1e-3):
            res &= _inside(poly, (xs + dx) / w, (ys + dy) / h)
    return res


def test_quads_keep_their_grass_at_every_mip_level(tmp_path):
    # A boxy tuft gets quads; they never read outside the texture, so no level is framed
    # and the grass is still there in the smallest levels (0.2.9.18 blanked those).
    staged = _stage(tmp_path / 'stage', tapered=False)
    rt, card, bake = _bake(tmp_path, 'rt', staged, billboard_variants=1.0)
    assert card.topology == 'quad'
    for _view, levels, polygons in _textures(rt, card, bake):
        assert all(0 <= c <= 1 for p in polygons for uv in p for c in uv)
        for lv in levels[1:]:
            assert (lv >= 128).any(), lv.shape
        # The grass reaches the level's edge once the frame of the base level is averaged in.
        edge = np.concatenate([levels[3][0], levels[3][-1], levels[3][:, 0], levels[3][:, -1]])
        assert (edge >= 128).any()


def test_triangles_erase_only_what_they_read(tmp_path):
    staged = _stage(tmp_path / 'stage')
    rt, card, bake = _bake(tmp_path, 'rt', staged, billboard_variants=1.0)
    assert card.topology == 'triangle'
    for _view, levels, polygons in _textures(rt, card, bake):
        erase = cardfit.footprint_eraser(polygons)
        for lv in levels[1:]:
            h, w = lv.shape
            if min(h, w) < 4:
                continue
            # The tuft stands on the bottom edge, which the card does not read from outside:
            # that grass stays (0.2.9.18 erased the whole outer ring of every level).
            fp = erase(h, w)
            assert not fp[-1, 1:-1].all() and (lv[-1][~fp[-1]] >= 128).any(), (h, w)
        for p in polygons:
            u, v = _outside_points(p, 4000)
            assert all((_sample(lv, u, v) < 128).all() for lv in levels)


# ------------------------------------------------------------------------- the setting


def test_card_trim_setting():
    assert VisualSettings().card_trim == 'light'
    assert visual.from_mapping({'card_trim': 'STRONG'}, strict=True).card_trim == 'strong'
    assert visual.from_mapping({'card_trim': 'bogus'}, strict=False).card_trim == 'light'
    with pytest.raises(ValueError, match='Card trim'):
        visual.from_mapping({'card_trim': 'bogus'}, strict=True)
    args = visual.cli_arguments(VisualSettings(card_trim='medium'))
    assert args[args.index('--card-trim') + 1] == 'medium'
    import argparse

    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    assert visual.from_args(ap.parse_args([])).card_trim == 'light'
    assert visual.from_args(ap.parse_args(['--card-trim', 'off'])).card_trim == 'off'
    assert set(visual.CARD_TRIMS) == set(cardfit.TRIM_LEVELS)


@pytest.fixture()
def fresh_rust():
    rust.reset()
    rust.configure('check')
    yield rust
    rust.reset()
    rust.configure(rust.DEFAULT_MODE)


def need_library():
    if not rust.status()['loaded']:
        pytest.skip(f"Rust library not available here: {rust.status()['reason']}")


# ------------------------------------------------------------------------------ the bleed
def _grass(rng, h, w):
    """A billboard-like RGBA: thin blades over a mostly empty texture."""
    img = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    alpha = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(3, 30))):
        x = rng.uniform(0, w)
        lean = rng.uniform(-0.6, 0.6)
        top = int(rng.integers(0, h))
        for y in range(top, h):
            cx = int(x + lean * (y - top))
            half = int(rng.integers(0, 3))
            if 0 <= cx < w:
                alpha[y, max(0, cx - half) : cx + half + 1] = rng.integers(1, 256)
    img[..., 3] = alpha
    return img


# ------------------------------------------------------------------------------ card search
def _same_fit(a, b):
    if a is None or b is None:
        return a is b
    return (
        a.shape == b.shape
        and np.array_equal(np.asarray(a.polygon), np.asarray(b.polygon))
        and a.area == b.area
        and np.array_equal(a.drop, b.drop)
        and a.erased == b.erased
        and a.cost == b.cost
    )


@pytest.mark.parametrize('seed', [1, 2])
def test_the_card_search_of_large_masks_rust_is_the_python(fresh_rust, seed):
    # masks of many opaque texels (the sampled bound, the selected sides) with blocky edges
    # (many equal projections)
    need_library()
    rng = np.random.default_rng(seed)
    for i, (h, w) in enumerate([(256, 512), (512, 256), (256, 1024)]):
        img = _grass(rng, h, w)
        opaque = img[..., 3] >= 128
        if i == 1:
            opaque = np.kron(opaque[::8, ::8], np.ones((8, 8), bool))[:h, :w]
        for shape in ('triangle', 'quad'):
            rust.configure('on')
            got = cardfit.trimmed_fit(opaque, shape, 32.0)
            rust.configure('off')
            ref = cardfit.trimmed_fit(opaque, shape, 32.0)
            assert _same_fit(ref, got), (seed, i, shape)
