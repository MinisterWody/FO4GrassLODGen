"""Billboard variants: Minimum billboard variants for every grass type, and as many more as the
textures have room for: with Build atlas the atlas the minimum needs, without it the width each
texture takes anyway."""

from __future__ import annotations

import hashlib
import itertools
import struct

import numpy as np
import pytest

from fo4grasslod import pipeline, variants, visual
from fo4grasslod.naming import ATLAS_TEXTURE
from fo4grasslod.pipeline import bake_runtime_textures, row_fill
from fo4grasslod.visual import VisualSettings

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)

WIDE, DEEP = r'landscape\grass\wide01.nif', r'landscape\grass\deep01.nif'


def _models(root, placements=None):
    staged = _stage(root)
    staged.meshes = {
        MODEL: staged.meshes[MODEL],
        WIDE: _stage(root, width_x=400.0, height=25.0).meshes[MODEL],
        DEEP: _stage(root, width_x=30.0, width_y=90.0, height=60.0).meshes[MODEL],
    }
    staged.placements = placements if placements is not None else {DEEP: 900, MODEL.lower(): 500, WIDE: 100}
    return staged


def _size(path):
    h, w = struct.unpack_from('<II', path.read_bytes(), 12)
    return w, h


# ------------------------------------------------------------------ the distribution rule


def _fits_area(sizes, room):
    """A toy atlas: every model's variant costs its size; the counts fit while their total does."""
    return lambda counts: sum(sizes[m] * n for m, n in counts.items()) <= room


def test_everyone_gets_more_while_everyone_fits():
    sizes = {'a': 1, 'b': 1, 'c': 1}
    assert variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 18)) == {'a': 6, 'b': 6, 'c': 6}
    assert variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 12)) == {'a': 4, 'b': 4, 'c': 4}
    # no most: as many as the room holds
    assert variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 100)) == {'a': 34, 'b': 33, 'c': 33}


def test_what_is_left_goes_down_the_placement_list():
    sizes = {'a': 1, 'b': 1, 'c': 1}
    # 3 x 5 = 15 fits, 3 x 6 = 18 does not: of the 2 left, the two most placed get one each.
    assert variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 17)) == {'a': 6, 'b': 6, 'c': 5}
    assert variants.distribute_variants(['c', 'b', 'a'], _fits_area(sizes, 16)) == {'a': 5, 'b': 5, 'c': 6}


def test_a_type_further_down_gets_one_where_only_it_fits():
    # 'a' is the most placed but large: once 'a' can take no more, the small ones still can.
    sizes = {'a': 10, 'b': 1, 'c': 1}
    got = variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 50 + 4 + 4 + 3))
    assert got == {'a': 5, 'b': 6, 'c': 5}
    # The counts stay as even as the space allows: no one gets a second extra before every
    # one that fits has had its first.
    got = variants.distribute_variants(['a', 'b', 'c'], _fits_area({'a': 1, 'b': 1, 'c': 1}, 12 + 2))
    assert sorted(got.values()) == [4, 5, 5]


def test_the_distribution_goes_on_from_given_counts():
    sizes = {'a': 1, 'b': 1}
    got = variants.distribute_variants(['a', 'b'], _fits_area(sizes, 10), start={'a': 2, 'b': 7})
    assert got == {'a': 3, 'b': 7}
    assert variants.distribute_variants(['a', 'b'], _fits_area(sizes, 9), start={'a': 2, 'b': 7}) == {'a': 2, 'b': 7}


# ------------------------------------------------------------------ angles, rows and their order


def test_every_count_holds_the_smaller_counts_angles():
    first = [variants.variant_fraction(k) for k in range(8)]
    assert first == [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]
    for views in (1, 2, 4):
        span = 180.0 / views
        for n in range(1, 24):
            a, b = variants.variant_angles(n, views), variants.variant_angles(n + 1, views)
            assert set(a) < set(b) and len(set(b)) == n + 1 and all(0.0 <= x < span for x in b)
        for n in (1, 2, 4, 8, 16, 32):
            assert np.allclose(np.diff(variants.variant_angles(n, views)), span / n)


def test_row_fill_is_the_next_power_of_two():
    assert [row_fill(n) for n in range(1, 10)] == [1, 2, 4, 4, 8, 8, 8, 8, 16]


def test_row_order_is_the_best_of_every_order():
    rng = np.random.default_rng(7)
    for n in (2, 3, 5):
        b = rng.integers(0, 6, (n, n, 2 * n - 1))
        reach = n - 1
        best = min(
            (
                sum(b[k, j, order.index(j) - order.index(k) + reach] for k in range(n) for j in range(n) if j != k),
                order,
            )
            for order in itertools.permutations(range(n))
        )
        assert variants._best_order(b) == (int(best[0]), best[1])


def test_a_long_row_gets_an_order_no_move_or_swap_improves():
    rng = np.random.default_rng(11)
    n = variants.EXHAUSTIVE_TILES + 4
    b = rng.integers(0, 6, (n, n, 2 * n - 1))
    score, order = variants._best_order(b)
    assert sorted(order) == list(range(n)) and score == variants._order_score(b, order)
    assert score <= variants._order_score(b, range(n))
    for a in range(n):
        for c in range(n):
            if a != c:
                moved = list(order[:a] + order[a + 1 :])
                moved.insert(c, order[a])
                swapped = list(order)
                swapped[a], swapped[c] = swapped[c], swapped[a]
                assert variants._order_score(b, moved) >= score and variants._order_score(b, swapped) >= score
    assert variants._best_order(b) == (score, order)  # (the same on every run)


def test_unpadded_rows_are_as_wide_as_their_tiles():
    alpha = np.zeros((32, 64), np.uint8)
    alpha[8:24, 16:48] = 255
    uv = ((0.25, 0.75), (0.75, 0.75), (0.75, 0.25), (0.25, 0.25))
    padded, _o, _s = variants.plan_row([alpha] * 5, [uv] * 5)
    exact, _o, _s = variants.plan_row([alpha] * 5, [uv] * 5, pad=False)
    assert (padded.width, exact.width) == (512, 320)
    assert exact.transforms[0][0] == pytest.approx(64 / 320)
    # any count: nine tiles, padded to sixteen
    nine, order, _s = variants.plan_row([alpha] * 9, [uv] * 9)
    assert nine.width == 1024 and sorted(order) == list(range(9))


# ------------------------------------------------------------------ the setting


def test_the_setting_is_the_minimum():
    v = VisualSettings()
    assert v.variant_count == 4 and not hasattr(v, 'variants_auto') and v.build_atlas
    o = visual.BY_NAME['billboard_variants']
    assert (o.low, o.high, o.label) == (1.0, 8.0, 'Minimum billboard variants')
    assert VisualSettings(billboard_variants=7.0).variant_count == 7
    with pytest.raises(ValueError):
        visual.from_mapping({'billboard_variants': 9}, strict=True)


# ------------------------------------------------------------------ the bake


def test_the_atlas_the_minimum_needs_is_filled(tmp_path):
    staged = _models(tmp_path / 'stage')
    info = {}
    cards, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(build_atlas=True, card_trim='light'),
        atlas_info=info,
    )
    plan = info['variants']
    assert plan['minimum'] == 4 and plan['atlas'] == [info['width'], info['height']] and info['built']
    counts = plan['counts']
    assert set(counts) == set(cards) and all(n >= 4 for n in counts.values()) and sum(counts.values()) > 12
    assert {m: len(b.card.variants) for m, b in bakes.items()} == counts
    # the atlas, named as xLODGen names its own, is the planned size
    assert _size(tmp_path / 'rt' / 'textures' / 'terrain' / 'commonwealth' / 'objects' / 'Commonwealth.Grass.dds') == (
        info['width'],
        info['height'],
    )
    # Every card samples the atlas, and every variant has its own card.
    for m, card in cards.items():
        assert card.texture_path == ATLAS_TEXTURE and len(card.variants) == counts[m]
    assert 'at least 4 each, filling the' in pipeline.variant_plan_text(plan)


def test_the_fill_renders_every_variation_once(tmp_path, monkeypatch):
    staged = _models(tmp_path / 'stage')
    seen = []
    real = pipeline._render_tile

    def spy(job, view, vmesh, *a, **k):
        seen.append((job.model, view, hashlib.sha1(np.ascontiguousarray(vmesh.vertices).tobytes()).hexdigest()))
        return real(job, view, vmesh, *a, **k)

    monkeypatch.setattr(pipeline, '_render_tile', spy)
    info = {}
    bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(build_atlas=True),
        atlas_info=info,
    )
    # Every view of every variation rendered exactly once: none again after planning.
    used = sum(2 * n for n in info['variants']['counts'].values())
    assert len(seen) == len(set(seen)) and len(seen) >= used


@pytest.mark.parametrize('minimum, filled', [(3.0, 4), (4.0, 4), (5.0, 8)])
def test_without_the_atlas_each_texture_is_filled_to_its_width(tmp_path, minimum, filled):
    staged = _models(tmp_path / 'stage')
    cards, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(billboard_variants=minimum, build_atlas=False),
    )
    assert {len(c.variants) for c in cards.values()} == {filled}
    assert all(v.canvas_width & (v.canvas_width - 1) == 0 for b in bakes.values() for v in b.views)


def test_textures_go_into_the_atlas_unpadded(tmp_path):
    staged = _models(tmp_path / 'stage')
    info = {}
    _, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(billboard_variants=5.0, build_atlas=True),
        preview_root=tmp_path / 'pv',
        atlas_info=info,
    )
    counts = info['variants']['counts']
    assert info['built'] and info['variants']['minimum'] == 5 and min(counts.values()) >= 5
    for m, b in bakes.items():
        for v in b.views:
            # its renders side by side, not rounded up to a power of two
            tile = v.canvas_width // counts[m]
            assert v.canvas_width == tile * counts[m] and tile & (tile - 1) == 0


def _plan_with(monkeypatch, change):
    real = pipeline.plan_variant_counts

    def plan(rendered, look, priority, keys):
        counts, pad, info = real(rendered, look, priority, keys)
        return change(counts, info), pad, info

    monkeypatch.setattr(pipeline, 'plan_variant_counts', plan)


def test_variations_that_do_not_fit_are_dropped_again(tmp_path, monkeypatch):
    """When the finished cards need more room than planned, the last variants go again."""
    staged = _models(tmp_path / 'stage')
    _plan_with(monkeypatch, lambda counts, info: {m: n + 6 for m, n in counts.items()})
    info = {}
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(build_atlas=True, card_trim='off'),
        atlas_info=info,
    )
    plan = info['variants']
    assert plan['dropped'] > 0 and info['built'] and [info['width'], info['height']] == plan['atlas']
    assert plan['counts'] == {m: len(c.variants) for m, c in cards.items()}
    assert 'dropped again where the finished cards needed more room' in pipeline.variant_plan_text(plan)


def test_room_the_finished_cards_leave_gets_more_variations(tmp_path, monkeypatch):
    staged = _models(tmp_path / 'stage')
    _plan_with(monkeypatch, lambda counts, info: {m: info['minimum'] for m in counts})
    info = {}
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(build_atlas=True),
        atlas_info=info,
    )
    plan = info['variants']
    assert plan['added'] > 0 and sum(plan['counts'].values()) == 3 * 4 + plan['added'] - plan['dropped']
    assert plan['counts'] == {m: len(c.variants) for m, c in cards.items()}
    assert info['built'] and [info['width'], info['height']] == plan['atlas']
    assert 'more where the finished cards left room' in pipeline.variant_plan_text(plan)


def test_variant_counts_reach_the_proxies(tmp_path):
    from fo4grasslod.geometry import build_proxy
    from fo4grasslod.gid import read_gid

    from test_build_fixes import _write_gid_groups

    staged = _models(tmp_path / 'stage')
    info = {}
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(build_atlas=True),
        atlas_info=info,
    )
    gid = tmp_path / 'Commonwealthx0000y0000.gid'
    _write_gid_groups(gid, [(MODEL, 400)])
    proxy = build_proxy(read_gid(gid), {MODEL.lower(): cards[MODEL]})
    uvs = {tuple(np.round(s.uvs[:3].ravel(), 5)) for s in proxy.shapes}
    # Blades spread over every variant of this model's own count.
    n = info['variants']['counts'][MODEL]
    picked = variants.variant_indices(0, 0, read_gid(gid).groups[0].instances, n, 4096.0)
    assert set(np.unique(picked)) == set(range(n)) and uvs
