"""LOD density is no longer what the build waits for. Its rounds look only at the
cards that can be among a round's highest, its counts are ready before its copy of the cache is
written, and with the generator it starts as soon as the cache is final. The cards it keeps
are the same."""

from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import cardfit, pipeline, staging, thinning, visual
from fo4grasslod.gid import read_gid
from fo4grasslod.terrain import brightness_histogram
from fo4grasslod.thinning import ThinSettings, eliminate, neighbour_pairs, thin_cache
from test_live_panels import _full_build, _write_gid
from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)
from test_overlapped_stages import _files, _thin_runs, _without_seconds


def _cards(seed=3, n=6000, kinds=4):
    """Clumped cards of a few types, some on the same spot."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, 9000, (60, 2))
    at = rng.integers(0, len(centres), n)
    xy = centres[at] + rng.normal(0, 90, (n, 2))
    xy[: n // 40] = xy[n // 40 : 2 * (n // 40)]  # duplicates
    kind = rng.integers(0, kinds, n)
    radius = np.array([28.0, 40.0, 55.0, 33.0])[kind]
    return np.round(xy[:, 0] * 8) / 8, np.round(xy[:, 1] * 8) / 8, kind, radius


SETTINGS = [
    ThinSettings(density=0.75),
    ThinSettings(
        density=0.4, type_balance=0.5, neighbour_weight=0.0, protect_lone=False, area_density=1.0, cell_density=3.0
    ),
    ThinSettings(density=0.6, area_density=0.0, cell_density=0.0, remove_duplicates=False),
    ThinSettings(density=0.2, type_balance=1.0, area_density=0.5, cell_density=0.5),
    ThinSettings(density=0.9, footprint_size=1.4, neighbour_weight=0.5),
]


@pytest.mark.parametrize('settings', SETTINGS)
@pytest.mark.parametrize('threads', [1, 3])
def test_rounds_that_look_at_few_cards_keep_the_same_cards(monkeypatch, settings, threads):
    x, y, kind, radius = _cards()
    monkeypatch.setattr(thinning, '_threads', lambda: threads)
    monkeypatch.setattr(thinning, 'MIN_BATCH', 24)
    monkeypatch.setattr(thinning, 'THREAD_CHUNK', 500)
    monkeypatch.setattr(thinning, 'PAIR_PIECE', 70)
    monkeypatch.setattr(thinning, 'BLOCK', 211)
    monkeypatch.setattr(thinning, 'LAZY', False)
    every, info_every = eliminate(x, y, kind, radius, settings)
    monkeypatch.setattr(thinning, 'LAZY', True)
    for share, step in ((0.9, 0.95), (1.0, 0.5), (0.3, 0.99)):
        monkeypatch.setattr(thinning, 'HOT_SHARE', share)
        monkeypatch.setattr(thinning, 'LAZY_STEP', step)
        few, info_few = eliminate(x, y, kind, radius, settings)
        assert np.array_equal(every, few)
        assert {k: v for k, v in info_few.items() if k != 'evaluations'} == {
            k: v for k, v in info_every.items() if k != 'evaluations'
        }
    assert info_every['rounds'] > 5
    monkeypatch.setattr(thinning, 'HOT_SHARE', 0.9)
    monkeypatch.setattr(thinning, 'LAZY_STEP', 0.95)
    assert eliminate(x, y, kind, radius, settings)[1]['evaluations'] < info_every['evaluations']


def test_the_slack_is_what_makes_a_limit_safe(monkeypatch):
    """Without it a level a hair above a limit would still find the card (the limit is the
    priority itself here); the search is exact either way on these cards, and stays so with a
    slack a million times larger."""
    x, y, kind, radius = _cards(seed=11)
    monkeypatch.setattr(thinning, 'MIN_BATCH', 24)
    settings = ThinSettings(density=0.5)
    plain, _ = eliminate(x, y, kind, radius, settings)
    monkeypatch.setattr(thinning, 'LAZY_SLACK', 1e-3)
    assert np.array_equal(plain, eliminate(x, y, kind, radius, settings)[0])


def _old_neighbour_pairs(x, y, reach, chunk):
    """thinning.neighbour_pairs as it was up to 0.2.9.39."""
    n = len(x)
    empty = (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float64))
    if n < 2 or reach <= 0:
        return empty
    cx = np.floor(x / reach).astype(np.int64)
    cy = np.floor(y / reach).astype(np.int64)
    cx -= cx.min()
    cy -= cy.min()
    span = int(cy.max()) + 3
    key = (cx + 1) * span + (cy + 1)
    order = np.argsort(key, kind='stable').astype(np.int32)
    sk = key[order]
    sx, sy = x[order], y[order]
    pos = np.arange(n)
    out_i, out_j, out_d = [], [], []
    for dx, dy in ((0, 0), (1, -1), (1, 0), (1, 1), (0, 1)):
        target = sk + dx * span + dy
        lo = np.searchsorted(sk, target, 'left')
        hi = np.searchsorted(sk, target, 'right')
        if dx == 0 and dy == 0:
            lo = pos + 1
        cnt = np.maximum(hi - lo, 0)
        cum = np.cumsum(cnt)
        start = 0
        while start < n:
            base = cum[start - 1] if start else 0
            stop = max(int(np.searchsorted(cum, base + chunk, 'right')), start + 1)
            c = cnt[start:stop]
            total = int(c.sum())
            if total:
                ii = np.repeat(pos[start:stop], c)
                jj = np.repeat(lo[start:stop] - (np.cumsum(c) - c), c) + np.arange(total)
                d = np.hypot(sx[ii] - sx[jj], sy[ii] - sy[jj])
                near = d < reach
                a, b = order[ii[near]], order[jj[near]]
                out_i.append(np.minimum(a, b))
                out_j.append(np.maximum(a, b))
                out_d.append(d[near])
            start = stop
    if not out_i:
        return empty
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_d)


@pytest.mark.parametrize('reach', [30.0, 95.5, 400.0, 20000.0])
def test_neighbour_pairs_as_before_in_the_same_order(monkeypatch, reach):
    x, y, _kind, _radius = _cards(seed=5, n=3000)
    monkeypatch.setattr(thinning, 'PAIR_CHUNK', 5000)
    old = _old_neighbour_pairs(x, y, reach, 5000)
    new = neighbour_pairs(x, y, reach)
    for a, b in zip(old, new):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert len(new[0]) > 100


def test_the_small_sorts_are_the_plain_ones():
    rng = np.random.default_rng(2)
    for top in (7, 60_000, 70_000, 3_000_000_000, 6_000_000_000):
        key = rng.integers(0, top, 5000)
        assert np.array_equal(thinning._stable_order(key), np.argsort(key, kind='stable'))
    for kind in (
        rng.integers(0, 9, 4000),
        rng.integers(3, 6, 50) * 7,
        rng.integers(0, 100_000, 300),
        np.array([-2, 5, -2]),
    ):
        kinds, index, cards = thinning._by_kind(kind.astype(np.int64))
        want_kinds, want_index = np.unique(kind, return_inverse=True)
        assert np.array_equal(kinds, want_kinds) and kinds.dtype == want_kinds.dtype
        assert np.array_equal(index, want_index)
        assert len(cards) == len(kinds)
        for k, c in zip(kinds, cards):
            assert np.array_equal(c, np.nonzero(kind == k)[0])
    # by priority, then the hash, then the index: with and without equal priorities
    n = 3000
    cards = np.sort(rng.choice(50_000, n, replace=False))
    h = rng.integers(0, 4, 50_000) / 4.0
    for pt in (rng.random(n), rng.integers(0, 40, n) / 8.0, np.zeros(n)):
        assert np.array_equal(thinning._priority_order(pt, h, cards), np.lexsort((cards, h[cards], pt)))


def test_parked_cards_come_out_when_their_limit_reaches_the_level():
    rng = np.random.default_rng(4)
    limits = np.concatenate([rng.lognormal(0, 3, 4000), [0.0, -1.0, 1e-300, 3.4e38, 1e39, 7.0, 7.0]])
    cards = rng.permutation(len(limits)).astype(np.int64) * 3
    parked = thinning._Parked(cards, limits)
    assert len(parked) == len(limits)
    warm, warm_limits = np.arange(100_000, 100_300), rng.lognormal(0, 3, 300)
    parked.park(warm, warm_limits)
    left = dict(zip(cards.tolist(), limits.tolist())) | dict(zip(warm.tolist(), warm_limits.tolist()))
    for level in (1e30, 50.0, 7.0, 6.999999, 1.0, 1.0, 0.03, 1e-310, -np.inf):
        got = set(parked.reaching(level).tolist())
        must = {c for c, v in left.items() if v >= level}
        assert must <= got  # none that reaches the level is left behind
        # and nothing far below it comes along (float32 limits: a hair more at most)
        assert all(left[c] >= level * (1 - 1e-6) for c in got) or level <= 0
        for c in got:
            del left[c]
        assert len(parked) == len(left)
        more = np.arange(200_000 + len(left), 200_050 + len(left))
        parked.park(more, np.full(50, level if np.isfinite(level) else 1.0) * 0.5)
        left |= dict.fromkeys(more.tolist(), (level if np.isfinite(level) else 1.0) * 0.5)
    assert not left or set(parked.reaching(-np.inf).tolist()) == set(left)


def test_the_weights_fall_by_the_same_sums():
    """What a round takes off the weights: np.add.at into a store, as np.bincount adds up."""
    rng = np.random.default_rng(6)
    n = 5000
    at = rng.integers(0, n, 40_000).astype(np.int32)
    w = rng.random(40_000).astype(np.float32)
    weight = rng.random(n)
    want = weight - np.bincount(at, w, n)
    scratch = np.zeros(n)
    np.add.at(scratch, at, w.astype(np.float64))
    weight[at] -= scratch[at]
    scratch[at] = 0.0
    assert np.array_equal(weight, want) and not scratch.any()


def test_coverage_in_stretches_is_the_coverage(monkeypatch):
    x, y, kind, radius = _cards(seed=9)
    area = np.pi * radius * radius
    monkeypatch.setattr(thinning, 'BLOCK', 100_000)
    whole = thinning._Coverage(x, y, area, 512.0)
    monkeypatch.setattr(thinning, 'BLOCK', 97)
    record = np.empty(len(x), thinning.PRIORITY_RECORD)
    pieces = thinning._Coverage(x, y, area, 512.0, into=(record['ru'], record['rv'], record['rc']))
    for name in ('grid', 'cell', 'u', 'v', 'corner'):
        assert np.array_equal(getattr(whole, name), getattr(pieces, name)), name
    assert (whole.x0, whole.y0, whole.rows, whole.ref) == (pieces.x0, pieces.y0, pieces.rows, pieces.ref)
    # as it was worked out up to 0.2.9.39
    tx, ty = np.floor(x / 512.0).astype(np.int64), np.floor(y / 512.0).astype(np.int64)
    assert (whole.x0, whole.y0) == (int(tx.min()) - 1, int(ty.min()) - 1)
    assert whole.grid.shape == (int((tx - whole.x0).max()) + 2, int((ty - whole.y0).max()) + 2)
    idx = np.arange(0, len(x), 7)
    assert np.array_equal(
        whole.factor(idx, 2.0), pieces.factor_of(record['rc'][idx], record['ru'][idx], record['rv'][idx], 2.0)
    )


def _cache(root, n=900):
    root.mkdir(parents=True)
    _write_gid(root / 'Commonwealthx0000y0000.gid', r'Landscape\Grass\ForestGrass01.nif', n, seed=1)
    _write_gid(root / 'Commonwealthx0001y0000.gid', r'landscape\grass\forestgrass01.nif', n // 2, seed=2)
    _write_gid(root / 'Commonwealthx0002y0000.gid', r'Landscape\Grass\Other01.nif', 40, seed=3)
    return root


def test_the_counts_come_before_the_cache_is_written(tmp_path):
    src = _cache(tmp_path / 'gids')
    out = tmp_path / 'lod'
    radii = {r'landscape\grass\forestgrass01.nif': 40.0}
    seen = []

    def counted(report, masks):
        seen.append(
            (report.kept, report.cards, dict(report.by_model), sorted(masks), sorted(p.name for p in out.iterdir()))
        )

    report, masks = thin_cache(src, out, radii, ThinSettings(density=0.5), log=None, counted=counted)
    kept, cards, by_model, names, files = seen[0]
    assert files == [] and len(seen) == 1  # nothing written yet
    assert (kept, cards, by_model) == (report.kept, report.cards, report.by_model) and kept < cards
    assert names == sorted(masks) == sorted(p.name.lower() for p in out.iterdir())
    assert set(report.phases) == {'read', 'choose', 'count', 'write'}
    # the kept cards are those of the masks, and of the files written
    assert sum(int(m.sum()) for name in masks for m in masks[name]) == report.kept + 40
    assert sum(len(g.instances) for p in out.iterdir() for g in read_gid(p).groups) == report.kept + 40
    # a radius for a model the cache does not place changes nothing
    again, masks_again = thin_cache(
        src,
        tmp_path / 'lod2',
        {**radii, r'landscape\grass\aaa_not_placed.nif': 99.0},
        ThinSettings(density=0.5),
        log=None,
    )
    assert _without_seconds(again.to_dict()) == _without_seconds(report.to_dict())
    assert all(np.array_equal(a, b) for name in masks for a, b in zip(masks[name], masks_again[name]))
    assert _files(out) == _files(tmp_path / 'lod2')


def test_inventory_from_the_raw_files_is_the_inventory(tmp_path):
    src = _cache(tmp_path / 'gids')
    brightness, densest = {}, {}
    inventory = staging.inventory_gid_models(src, brightness, densest)
    # as it was read up to 0.2.9.39
    names, counts, hists, most, where = {}, {}, {}, {}, {}
    for p in sorted(src.iterdir()):
        in_cell = {}
        for g in read_gid(p).groups:
            key = g.model_path.lower()
            names.setdefault(key, g.model_path)
            counts[key] = counts.get(key, 0) + len(g.instances)
            in_cell[key] = in_cell.get(key, 0) + len(g.instances)
            h = brightness_histogram(g.instances[:, 3])
            hists[key] = h if key not in hists else hists[key] + h
        for key, n in in_cell.items():
            if n > most.get(key, 0):
                most[key], where[key] = n, p.name
    assert inventory == {k: (names[k], counts[k]) for k in sorted(counts)} and list(inventory) == sorted(counts)
    assert densest == where
    assert set(brightness) == set(hists) and all(np.array_equal(brightness[k], hists[k]) for k in hists)
    assert staging.inventory_gid_models(src) == inventory  # (both extras optional)


def test_an_early_run_is_the_builds_when_the_placed_models_agree():
    look = visual.shipped()
    done = threading.Event()

    class Run(pipeline._LodRun):
        def __init__(self, gid_dir, radii):  # (no thread: only what it was started with)
            self.gid_dir, self.radii, self.world = str(gid_dir), dict(radii), 'Commonwealth'

    run = Run('cache', {'a.nif': 40.0, 'b.nif': 55.0, 'never_placed.nif': 70.0})
    placed = {'a.nif', 'b.nif', 'skipped.nif'}
    assert run.matches('cache', {'a.nif': 40.0, 'b.nif': 55.0}, placed)
    assert run.matches('cache', {'a.nif': 40.0, 'b.nif': 55.0, 'other_unplaced.nif': 1.0}, placed)
    assert not run.matches('cache', {'a.nif': 40.0}, placed)  # b was left out of the build
    assert not run.matches('cache', {'a.nif': 40.0, 'b.nif': 56.0}, placed)
    assert not run.matches('other', {'a.nif': 40.0, 'b.nif': 55.0}, placed)
    assert not run.matches('cache', {'a.nif': 40.0, 'b.nif': 55.0})  # (unknown what is placed: all must agree)
    assert look.thinning and not done.is_set()


def test_lod_density_from_the_generators_meshes_is_the_builds(tmp_path, monkeypatch):
    """With the generator, LOD density starts with the meshes of every grass type of the load
    order, more than the cache places: the run is still the build's."""
    runs = _thin_runs(monkeypatch)

    def every_type(st):
        mesh = next(iter(st.meshes.values()))
        return {
            **st.meshes,
            r'Landscape\Grass\NeverPlaced01.nif': dataclasses.replace(mesh, vertices=mesh.vertices * 3),
        }

    early, _ = _full_build(
        tmp_path / 'a', monkeypatch, visual=visual.shipped(), meshes_seen=every_type, placements=True
    )
    assert early.timings['lod_density_early'] == 1.0 and len(runs) == 1
    assert r'landscape\grass\neverplaced01.nif' in runs[0]
    assert early.timings['lod_density'] > 0 and early.timings['lod_density_write'] >= 0
    assert set(early.lod_thinning['phases']) == {'read', 'choose', 'count', 'write'}
    plain, _ = _full_build(tmp_path / 'b', monkeypatch, visual=visual.shipped(), placements=True)
    assert len(runs) == 2 and r'landscape\grass\neverplaced01.nif' not in runs[1]
    assert _without_seconds(early.lod_thinning) == _without_seconds(plain.lod_thinning)
    a, b = _files(tmp_path / 'a' / 'out'), _files(tmp_path / 'b' / 'out')
    assert a == b and any('LodGrass' in k for k in a)


def test_the_plan_waits_for_the_counts_and_the_proxies_for_the_cache(tmp_path, monkeypatch):
    """The variant plan needs only LOD density's counts; its copy of the cache is written
    meanwhile and is whole before the proxies read it."""
    order = []
    release = threading.Event()
    real_thin, real_proxies, real_patches = (
        pipeline.thin_cache,
        pipeline.build_commonwealth,
        pipeline._write_viewer_patches,
    )

    def thin(gid_dir, out_dir, radii, settings, *, log=print, counted=None, worldspace='Commonwealth'):
        def held(report, masks):
            counted(report, masks)
            order.append('counted')
            assert release.wait(60)  # the cache is not written until the plan was made
            order.append('writing')

        out = real_thin(gid_dir, out_dir, radii, settings, log=log, counted=held)
        order.append('written')
        return out

    def patches(*a, masks=None, **k):
        if masks is not None and not release.is_set():
            order.append('plan')  # (the build went on with the counts)
            release.set()
        return real_patches(*a, masks=masks, **k)

    def proxies(folder, *a, **k):
        order.append('proxies')
        return real_proxies(folder, *a, **k)

    monkeypatch.setattr(pipeline, 'thin_cache', thin)
    monkeypatch.setattr(pipeline, '_write_viewer_patches', patches)
    monkeypatch.setattr(pipeline, 'build_commonwealth', proxies)
    summary, _ = _full_build(tmp_path / 'a', monkeypatch, visual=visual.shipped())
    assert (
        order.index('counted')
        < order.index('plan')
        < order.index('writing')
        < order.index('written')
        < order.index('proxies')
    )
    monkeypatch.setattr(pipeline, 'thin_cache', real_thin)
    monkeypatch.setattr(pipeline, '_write_viewer_patches', real_patches)
    monkeypatch.setattr(pipeline, 'build_commonwealth', real_proxies)
    plain, _ = _full_build(tmp_path / 'b', monkeypatch, visual=visual.shipped())
    assert _files(tmp_path / 'a' / 'out') == _files(tmp_path / 'b' / 'out')
    assert _without_seconds(summary.lod_thinning) == _without_seconds(plain.lod_thinning)


def test_an_error_while_the_cache_is_written_stops_the_build(tmp_path, monkeypatch):
    real = pipeline.thin_cache

    def thin(gid_dir, out_dir, radii, settings, *, log=print, counted=None, worldspace='Commonwealth'):
        def then_fail(report, masks):
            counted(report, masks)
            raise OSError('disk full')

        return real(gid_dir, out_dir, radii, settings, log=log, counted=then_fail)

    monkeypatch.setattr(pipeline, 'thin_cache', thin)
    with pytest.raises(OSError, match='disk full'):
        _full_build(tmp_path, monkeypatch, visual=visual.shipped())


def test_the_generators_meshes_start_lod_density_before_the_assets(tmp_path, monkeypatch):
    """stage_active_assets tells on_meshes once: with the generator right after the cache is
    final (generated and culled), before the asset staging; otherwise from the asset staging."""
    order = []

    class Session:
        def start(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def generate(
        session,
        stage,
        request,
        order_,
        *,
        timings=None,
        before_generate=None,
        meshes_out=None,
        pool=None,
        world='Commonwealth',
        more=None,
        reports=None,
        meter=None,
    ):
        order.append('generate')
        if meshes_out is not None:
            meshes_out['Landscape\\Grass\\A.nif'] = 'mesh a'
        return _cache(tmp_path / 'generated')

    def cull(
        session,
        stage,
        gid_dir,
        request,
        order_,
        *,
        timings=None,
        prep=None,
        pool=None,
        world=None,
        server=None,
        read=None,
        meter=None,
        found=None,
    ):
        order.append('cull')
        return _cache(tmp_path / 'culled'), {'culled': 1}

    def assets(session, gid_dir, stage, on_inventory=None, on_meshes=None, worlds=('Commonwealth',), meter=None, **_k):
        order.append('assets')
        if on_meshes:
            on_meshes(gid_dir, {'from the assets': 1})
        return staging.StagedAssets({}, {}, {}, (), (), ())

    monkeypatch.setattr(staging, 'open_copy_session', lambda *a, **k: Session())
    monkeypatch.setattr(staging, '_load_order', lambda session, stage: staging._LoadOrder([], {}, None))
    monkeypatch.setattr(staging, 'generate_grass_cache', generate)
    monkeypatch.setattr(staging, 'cull_grass_cache', cull)
    monkeypatch.setattr(staging, '_CullPrep', lambda *a, **k: None)
    monkeypatch.setattr(staging, '_stage_with_session', assets)
    told = []

    def on_meshes(folder, meshes):
        order.append('meshes')
        told.append((folder, meshes))

    staging.stage_active_assets(
        'x.exe',
        'x.pas',
        '',
        tmp_path / 's1',
        generate=staging.GenerateRequest(),
        cull=staging.CullRequest(),
        on_meshes=on_meshes,
    )
    assert order == ['generate', 'cull', 'meshes', 'assets']
    assert told == [(tmp_path / 'culled', {'Landscape\\Grass\\A.nif': 'mesh a'})]
    # without the generator: from the asset staging, once
    order.clear()
    told.clear()
    gids = _cache(tmp_path / 'gids')
    staging.stage_active_assets('x.exe', 'x.pas', gids, tmp_path / 's2', on_meshes=on_meshes)
    assert order == ['assets', 'meshes'] and told == [(gids, {'from the assets': 1})]


def test_each_worldspaces_lod_density_can_start_as_soon_as_it_is_culled(tmp_path, monkeypatch):
    """With generation and culling of several worldspaces, on_culled gets each one's culled
    cache as soon as it is final, before the next worldspace is culled (0.2.9.73 for the first:
    it waited for every cull; 0.2.9.74 for the others: their LOD density waited for their bakes).
    on_meshes still comes once, after the culls, before the assets."""
    order = []

    class Session:
        def start(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Worlds:
        def __init__(self, _order):
            pass

        def get(self, edid):
            return None

        def plan(self, worlds):
            return [(w, None, 0) for w in worlds[1:]]

    def generate(session, stage, request, order_, *, meshes_out=None, **_kw):
        order.append('generate')
        meshes_out['Landscape\\Grass\\A.nif'] = 'mesh a'
        root = _cache(tmp_path / 'generated')
        _write_gid(root / 'DLC03FarHarborx0000y0000.gid', r'Landscape\Grass\Other01.nif', 30, seed=4)
        return root

    def cull(session, stage, gid_dir, request, order_, *, world=None, **_kw):
        order.append(f'cull {world}')
        out = tmp_path / 'culled'
        out.mkdir(exist_ok=True)
        for f in Path(gid_dir).glob(f'{world}x*.gid'):
            (out / f.name).write_bytes(f.read_bytes())
        return out, {'culled': 1}

    def assets(session, gid_dir, stage, on_inventory=None, on_meshes=None, worlds=('Commonwealth',), meter=None, **_k):
        order.append('assets')
        return staging.StagedAssets({}, {}, {}, (), (), ())

    monkeypatch.setattr(staging, 'open_copy_session', lambda *a, **k: Session())
    monkeypatch.setattr(staging, '_load_order', lambda session, stage: staging._LoadOrder([], {}, None))
    monkeypatch.setattr(staging, '_WorldInfo', Worlds)
    monkeypatch.setattr(staging, 'generate_grass_cache', generate)
    monkeypatch.setattr(staging, 'cull_grass_cache', cull)
    monkeypatch.setattr(staging, '_CullPrep', lambda *a, **k: None)
    monkeypatch.setattr(staging, '_stage_with_session', assets)
    told = []
    staging.stage_active_assets(
        'x.exe',
        'x.pas',
        '',
        tmp_path / 's1',
        generate=staging.GenerateRequest(),
        cull=staging.CullRequest(),
        worlds=('Commonwealth', 'DLC03FarHarbor'),
        on_culled=lambda world, folder, meshes: (order.append(f'culled {world}'), told.append((folder, meshes))),
        on_meshes=lambda folder, meshes: order.append('meshes'),
    )
    assert order == [
        'generate',
        'cull Commonwealth',
        'culled Commonwealth',
        'cull DLC03FarHarbor',
        'culled DLC03FarHarbor',
        'meshes',
        'assets',
    ]
    assert told == [(tmp_path / 'culled', {'Landscape\\Grass\\A.nif': 'mesh a'})] * 2


def test_card_fit_tables_per_direction_are_the_tables():
    """cardfit._side_tables and _Search.dropped on directions x texels, against
    texels x directions as they were."""
    rng = np.random.default_rng(8)
    n, d = 700, 12
    proj = rng.random((n, d))
    proj[:40] = proj[40:80]  # equal values
    levels = cardfit._levels(n)
    slack = rng.random(d) * 0.01
    m = int(min(n - 1, levels[-1]))
    neg = -proj
    top = np.sort(np.partition(neg, m, axis=0)[: m + 1], axis=0)
    lv = np.minimum(levels, m)
    keep = -top[lv].T
    beyond = np.empty(keep.shape, np.int64)
    for j in range(d):
        beyond[j] = np.searchsorted(top[:, j], top[lv, j] - slack[j] - 1e-12, side='left')
    got_keep, got_beyond = cardfit._side_tables(np.ascontiguousarray(proj.T), levels, slack)
    assert np.array_equal(keep, got_keep) and np.array_equal(beyond, got_beyond)
    for few in (np.arange(3), np.arange(0, 12, 2)):  # every texel: sorted whole
        k, b = cardfit._side_tables(np.ascontiguousarray(proj[: len(few) + 1].T), np.array([0, 50]), slack)
        assert k.shape == (d, 2) and b.shape == (d, 2)
    opaque = np.zeros((40, 56), bool)
    yy, xx = np.mgrid[:40, :56]
    opaque[((xx - 28) / 20.0) ** 2 + ((yy - 20) / 15.0) ** 2 < 1] = True
    opaque[3, 50] = True
    search = cardfit._Search(opaque, 'triangle')
    old_proj = search.pts @ search.normals.T
    assert np.array_equal(search.proj, old_proj.T)
    for dirs, lev, _area in search.candidates(16.0, 6):
        want = (old_proj[:, dirs] > (search.keep[dirs, lev] + search.slack[dirs])[None, :] + 1e-12).any(axis=1)
        assert np.array_equal(search.dropped(dirs, lev), want)


def test_timings_line_tells_the_cache_write_apart():
    text = pipeline.timings_text({'lod_density': 30, 'lod_density_write': 5, 'lod_density_early': 1.0, 'total': 100})
    assert text == 'Times: LOD density 30 s started ahead of the renders (then 5 s writing its cache); total 100 s'
    text = pipeline.timings_text({'lod_density': 30, 'lod_density_early': 0.0, 'total': 100})
    assert text == 'Times: LOD density 30 s alongside the first renders; total 100 s'
