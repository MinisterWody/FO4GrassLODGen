"""Auto billboard variants: the Build atlas's free space filled with more variants."""

from __future__ import annotations

import hashlib
import itertools
import struct
from dataclasses import replace

import numpy as np
import pytest

from fo4grasslod import atlas, pipeline, variants
from fo4grasslod.naming import ATLAS_TEXTURE
from fo4grasslod.pipeline import bake_runtime_textures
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
    assert variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 100)) == {'a': 8, 'b': 8, 'c': 8}
    assert variants.distribute_variants(['a', 'b', 'c'], _fits_area(sizes, 12)) == {'a': 4, 'b': 4, 'c': 4}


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


# ------------------------------------------------------------------ rows and angles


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


def test_unpadded_rows_are_as_wide_as_their_tiles():
    alpha = np.zeros((32, 64), np.uint8)
    alpha[8:24, 16:48] = 255
    uv = ((0.25, 0.75), (0.75, 0.75), (0.75, 0.25), (0.25, 0.25))
    padded, _o, _s = variants.plan_row([alpha] * 5, [uv] * 5)
    exact, _o, _s = variants.plan_row([alpha] * 5, [uv] * 5, pad=False)
    assert (padded.width, exact.width) == (512, 320)
    assert exact.transforms[0][0] == pytest.approx(64 / 320)
    with pytest.raises(ValueError):
        variants.plan_row([alpha] * 9, [uv] * 9)


# ------------------------------------------------------------------ the bake


def test_auto_fills_the_atlas_the_base_count_needs(tmp_path):
    staged = _models(tmp_path / 'stage')
    look = VisualSettings(variants_auto=True, build_atlas=True, card_trim='light')
    base = VisualSettings(billboard_variants=4.0, build_atlas=True, card_trim='light')
    info, plain = {}, {}
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'auto' / 'rt', workers=1, quality='high', visual=look, atlas_info=info
    )
    bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'four' / 'rt', workers=1, quality='high', visual=base, atlas_info=plain
    )
    plan = info['variants']
    assert plan['auto'] and plan['base'] == 4 and plan['atlas'] == [plain['width'], plain['height']]
    counts = plan['counts']
    assert set(counts) == set(cards) and all(4 <= n <= 8 for n in counts.values()) and sum(counts.values()) > 12
    assert {m: len(b.card.variants) for m, b in bakes.items()} == counts
    # The atlas the extra variants went into is the size four each make.
    assert info['built'] and (info['width'], info['height']) == (plain['width'], plain['height'])
    assert _size(
        tmp_path / 'auto' / 'rt' / 'textures' / 'terrain' / 'commonwealth' / 'objects' / 'commonwealth.grass.dds'
    ) == (
        plain['width'],
        plain['height'],
    )
    # Every card samples the atlas, and every variant has its own card.
    for m, card in cards.items():
        assert card.texture_path == ATLAS_TEXTURE and len(card.variants) == counts[m]
    # The most placed grass type never has fewer than one placed less with the same size.
    assert counts[DEEP] >= 4
    assert 'Auto billboard variants' in pipeline.variant_plan_text(plan)


def test_auto_reuses_the_base_renders(tmp_path, monkeypatch):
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
        visual=VisualSettings(variants_auto=True, build_atlas=True),
        atlas_info=info,
    )
    # Every view of every variation rendered exactly once: none again after planning.
    assert len(seen) == len(set(seen)) == sum(2 * n for n in info['variants']['counts'].values())


def test_without_the_atlas_auto_is_four(tmp_path):
    staged = _models(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(variants_auto=True),
    )
    assert {len(c.variants) for c in cards.values()} == {4}


def test_manual_count_with_the_atlas_is_unpadded(tmp_path):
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
    assert info['built'] and info['variants'] == {**info['variants'], 'auto': False, 'base': 5}
    for b in bakes.values():
        for v in b.views:
            # five renders side by side, not rounded up to eight
            assert v.canvas_width % 5 == 0 and (v.canvas_width // 5) & (v.canvas_width // 5 - 1) == 0
    # Without the atlas the same count is padded to a power of two (a texture of its own).
    _, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt2',
        workers=1,
        quality='high',
        visual=VisualSettings(billboard_variants=5.0),
    )
    assert all(v.canvas_width & (v.canvas_width - 1) == 0 for b in bakes.values() for v in b.views)


def test_an_atlas_that_comes_out_larger_drops_variants(tmp_path, monkeypatch):
    """When the finished cards need more room than planned, the last variants go again."""
    staged = _models(tmp_path / 'stage')
    real = pipeline._row_entries
    # Plan as if the cards never reached past their tiles: the plan is too generous.
    monkeypatch.setattr(
        pipeline, '_row_entries', lambda m, r, n: [(k, w, h, (0.0, 0.0, 0.0, 0.0)) for k, w, h, _o in real(m, r, n)]
    )
    monkeypatch.setattr(atlas, 'ATLAS_MARGIN', atlas.ATLAS_MARGIN)
    info = {}
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='high',
        visual=VisualSettings(variants_auto=True, build_atlas=True, card_trim='off'),
        atlas_info=info,
    )
    plan = info['variants']
    w, h = plan['atlas']
    assert info['width'] * info['height'] <= w * h
    assert plan['counts'] == {m: len(c.variants) for m, c in cards.items()}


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
        visual=VisualSettings(variants_auto=True, build_atlas=True),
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


def test_shipped_defaults_turn_auto_on():
    from fo4grasslod import visual

    v = visual.shipped()
    assert v.variants_auto and v.build_atlas and v.auto_variants and v.variant_count == 4
    assert not replace(v, build_atlas=False).auto_variants
    assert replace(v, variants_auto=False, billboard_variants=7.0).variant_count == 7
