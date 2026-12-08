"""Speed work: every faster path gives the same result as the one it replaced."""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import atlas, dds, pipeline, thinning, variants, visual
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.thinning import ThinSettings, eliminate

from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)

sys.path.insert(0, str(Path(__file__).resolve().parent / 'browser'))
import synthetic_assets  # noqa: E402


# ------------------------------------------------------------------ LOD density
def _eliminate_reference(x, y, kind, radius, settings, salt):
    """The rounds with every pair looked at in every round: the reference."""
    from fo4grasslod.thinning import (
        AREA_TILE,
        BATCH_SHARE,
        DUPLICATE_DISTANCE,
        MIN_BATCH,
        REACH_RADII,
        pair_weight,
        stable_hash,
    )
    from fo4grasslod.gid import CELL_SIZE
    from test_lod_density import neighbour_pairs

    class Coverage:
        def __init__(self, x, y, area, tile):
            self.tile = tile
            tx, ty = np.floor(x / tile).astype(np.int64), np.floor(y / tile).astype(np.int64)
            self.x0, self.y0 = int(tx.min()) - 1, int(ty.min()) - 1
            self.ix, self.iy = tx - self.x0, ty - self.y0
            self.grid = np.zeros((int(self.ix.max()) + 2, int(self.iy.max()) + 2))
            np.add.at(self.grid, (self.ix, self.iy), area / (tile * tile))
            self.fx, self.fy = x / tile - 0.5 - self.x0, y / tile - 0.5 - self.y0
            total = self.grid.sum()
            self.ref = float((self.grid * self.grid).sum() / total) if total > 0 else 1.0

        def remove(self, idx, area):
            np.add.at(self.grid, (self.ix[idx], self.iy[idx]), -area[idx] / (self.tile * self.tile))

        def factor(self, idx, power):
            if power == 0.0:
                return np.ones(len(idx))
            fx, fy = self.fx[idx], self.fy[idx]
            a, b = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
            u, v = fx - a, fy - b
            g = self.grid
            d = g[a, b] * (1 - u) * (1 - v) + g[a + 1, b] * u * (1 - v) + g[a, b + 1] * (1 - u) * v
            d = d + g[a + 1, b + 1] * u * v
            return (np.maximum(d, 0.0) / self.ref) ** power

    n = len(x)
    keep = np.ones(n, bool)
    target = int(round(settings.density * n))
    h = stable_hash(x, y, salt)
    r_eff = radius * settings.footprint_size
    pi, pj, pw, di, dj = [], [], [], [], []
    for k in np.unique(kind):
        idx = np.nonzero(kind == k)[0]
        rk = float(r_eff[idx[0]])
        a, b, d = neighbour_pairs(x[idx], y[idx], REACH_RADII * rk)
        if not len(a):
            continue
        a, b = idx[a], idx[b]
        if settings.remove_duplicates:
            di.append(a[d < DUPLICATE_DISTANCE])
            dj.append(b[d < DUPLICATE_DISTANCE])
        pi.append(a)
        pj.append(b)
        pw.append(pair_weight(d, np.full(len(d), rk), settings.neighbour_weight))
    pi = np.concatenate(pi).astype(np.int32)
    pj = np.concatenate(pj).astype(np.int32)
    pw = np.concatenate(pw).astype(np.float32)
    if di:
        di, dj = np.concatenate(di), np.concatenate(dj)
        order = np.lexsort((dj, di))
        for a, b in zip(di[order].tolist(), dj[order].tolist()):
            if keep[a] and keep[b]:
                keep[a if (h[a], a) < (h[b], b) else b] = False
    alive = keep.copy()
    live = alive[pi] & alive[pj]
    pi, pj, pw = pi[live], pj[live], pw[live]
    weight = np.bincount(pi, pw, n) + np.bincount(pj, pw, n)
    degree = np.bincount(pi, None, n) + np.bincount(pj, None, n)
    protected = (alive & (degree == 0)) if settings.protect_lone else np.zeros(n, bool)
    area = np.pi * radius * radius
    region, cell = Coverage(x, y, area, AREA_TILE), Coverage(x, y, area, CELL_SIZE)
    region.remove(np.nonzero(~alive)[0], area)
    cell.remove(np.nonzero(~alive)[0], area)
    kinds, kind_index = np.unique(kind, return_inverse=True)
    counts = np.bincount(kind_index, None, len(kinds)).astype(np.int64)
    floor = np.ceil(settings.type_balance * settings.density * counts).astype(np.int64)
    kept_per_kind = np.bincount(kind_index, alive.astype(np.float64), len(kinds)).astype(np.int64)
    to_go = int(alive.sum()) - target
    rounds = 0
    while to_go > 0:
        eligible = alive & ~protected & (kept_per_kind[kind_index] > floor[kind_index])
        cand_idx = np.nonzero(eligible)[0]
        if not len(cand_idx):
            break
        p = np.zeros(n)
        p[cand_idx] = (
            (weight[cand_idx] + 1e-9)
            * region.factor(cand_idx, settings.area_density)
            * cell.factor(cand_idx, settings.cell_density)
        )
        batch = min(to_go, max(MIN_BATCH, int(math.ceil(BATCH_SHARE * len(cand_idx)))))
        tau = np.partition(p[cand_idx], len(cand_idx) - batch)[len(cand_idx) - batch] if batch < len(cand_idx) else -1
        cand = np.zeros(n, bool)
        cand[cand_idx[p[cand_idx] >= tau]] = True
        take_idx = np.nonzero(cand)[0]
        order = np.lexsort((take_idx, h[take_idx], p[take_idx]))
        rank = np.full(n, -1, np.int32)
        rank[take_idx[order]] = np.arange(len(order), dtype=np.int32)
        both = cand[pi] & cand[pj]
        bi, bj = pi[both], pj[both]
        blocked = np.zeros(n, bool)
        blocked[bi[rank[bj] > rank[bi]]] = True
        blocked[bj[rank[bi] > rank[bj]]] = True
        take = take_idx[~blocked[take_idx]]
        take = take[np.argsort(-rank[take], kind='stable')]
        if settings.type_balance > 0:
            room = kept_per_kind - floor
            pos = np.zeros(len(take), np.int64)
            ki = kind_index[take]
            for k in np.unique(ki):
                pos[ki == k] = np.arange(int((ki == k).sum()))
            take = take[pos < room[ki]]
        take = take[:to_go]
        if not len(take):
            break
        alive[take] = False
        to_go -= len(take)
        np.subtract.at(kept_per_kind, kind_index[take], 1)
        region.remove(take, area)
        cell.remove(take, area)
        now = np.zeros(n, bool)
        now[take] = True
        gi, gj = now[pi], now[pj]
        weight -= np.bincount(pj[gi], pw[gi], n)
        weight -= np.bincount(pi[gj], pw[gj], n)
        if rounds % 6 == 5:
            live = alive[pi] & alive[pj]
            pi, pj, pw = pi[live], pj[live], pw[live]
        rounds += 1
    return alive, rounds


def _meadows(seed=7):
    """Three grass types over a few cells: dense patches, a scatter and duplicates."""
    rng = np.random.default_rng(seed)
    parts = []
    for k, (cx, cy, n, spread) in enumerate(
        [(2000, 2000, 9000, 900), (6000, 3000, 6000, 1500), (3000, 7000, 2500, 3000)]
    ):
        p = rng.normal((cx, cy), spread, (n, 2))
        parts.append(np.c_[p, np.full(n, k)])
    dup = parts[0][:300].copy()
    dup[:, :2] += rng.uniform(-0.2, 0.2, (300, 2))
    p = np.vstack(parts + [dup])
    kind = p[:, 2].astype(np.int64)
    radius = np.array([30.0, 45.0, 25.0])[kind]
    salt = np.array([11, 22, 33], np.int64)[kind]
    return p[:, 0], p[:, 1], kind, radius, salt


@pytest.mark.parametrize(
    'settings',
    [
        ThinSettings(density=0.75),
        ThinSettings(density=0.4, type_balance=0.5, neighbour_weight=0.0, protect_lone=False, cell_density=3.0),
        ThinSettings(density=0.6, area_density=0.0, cell_density=0.0, remove_duplicates=False),
        ThinSettings(density=0.3, area_density=1.0, cell_density=0.0, footprint_size=1.4),
    ],
)
@pytest.mark.parametrize('threads', [1, 4])
def test_lod_density_keeps_the_cards_the_reference_kept(settings, threads, monkeypatch):
    """The rounds visit only the cards they touch, in blocks and on threads; the cards kept are
    the same as when every pair was looked at in every round."""
    monkeypatch.setattr(thinning, 'THREADS_MAX', threads)
    monkeypatch.setattr(thinning, '_threads', lambda: threads)
    # small pieces, so a test-sized set is split over the threads
    monkeypatch.setattr(thinning, 'THREAD_CHUNK', 700)
    monkeypatch.setattr(thinning, 'PAIR_PIECE', 90)
    monkeypatch.setattr(thinning, 'BLOCK', 333)
    monkeypatch.setattr(thinning, 'MIN_BATCH', 64)
    x, y, kind, radius, salt = _meadows()
    want, rounds = _eliminate_reference(x, y, kind, radius, settings, salt)
    keep, info = eliminate(x, y, kind, radius, settings, salt=salt)
    assert rounds > 3 and info['rounds'] == rounds
    assert np.array_equal(keep, want)


def test_adjacency_lists_every_pair_of_a_card_in_pair_order():
    rng = np.random.default_rng(2)
    n = 50
    pi = rng.integers(0, n, 400).astype(np.int32)
    pj = ((pi + rng.integers(1, n, 400)) % n).astype(np.int32)  # never a card with itself
    adj = thinning._Adjacency(pi, pj, n)
    nodes = np.array([3, 7, 7, 49, 0])
    pairs, owner = adj.pairs(nodes)
    for at, node in enumerate(nodes):
        got = pairs[owner == at]
        want = np.nonzero((pi == node) | (pj == node))[0]
        assert np.array_equal(got, want)


# ------------------------------------------------------------------ textures
def _bleed_reference(rgb, known, steps=dds.BLEED_STEPS):
    rgb = np.asarray(rgb)
    known = np.asarray(known, dtype=bool)
    if known.all() or not known.any():
        return rgb.copy()
    h, w, c = rgb.shape
    work = rgb.astype(np.float32)
    work[~known] = 0.0
    filled = known.copy()
    for _ in range(steps):
        pad = np.pad(work * filled[..., None], ((1, 1), (1, 1), (0, 0)))
        padk = np.pad(filled.astype(np.float32), 1)
        acc = np.zeros((h, w, c), np.float32)
        cnt = np.zeros((h, w), np.float32)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                acc += pad[dy : dy + h, dx : dx + w]
                cnt += padk[dy : dy + h, dx : dx + w]
        new = (~filled) & (cnt > 0)
        if not new.any():
            break
        work[new] = acc[new] / cnt[new][:, None]
        filled |= new
        if filled.all():
            break
    if not filled.all():
        work[~filled] = work[known].mean(axis=0)
    out = rgb.copy()
    out[~known] = np.clip(np.floor(work[~known] + 0.5), 0, 255).astype(rgb.dtype)
    return out


def test_bleed_rings_give_what_whole_image_steps_gave():
    rng = np.random.default_rng(4)
    for t in range(60):
        h, w = int(rng.integers(1, 60)), int(rng.integers(1, 60))
        rgb = rng.integers(0, 256, (h, w, 3)).astype(np.uint8)
        if t % 3 == 0:
            yy, xx = np.mgrid[0:h, 0:w]
            known = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (min(h, w) / 3) ** 2
        else:
            known = rng.random((h, w)) < rng.uniform(0.005, 0.9)
        steps = int(rng.integers(0, 11))
        assert np.array_equal(dds.bleed_rgb(rgb, known, steps=steps), _bleed_reference(rgb, known, steps)), t


def _borrowed_reference(alphas, uvs, threshold=128):
    n = len(alphas)
    h, w = alphas[0].shape[:2]
    reach = n - 1
    out = np.zeros((n, n, 2 * n - 1), np.int64)
    opaque = [a >= threshold for a in alphas]
    for k in range(n):
        m = variants._card_mask(uvs[k], w, h, reach)
        for j in range(n):
            for d in range(-reach, reach + 1):
                if j != k and d:
                    x0 = (reach + d) * w
                    out[k, j, d + reach] = int((m[:, x0 : x0 + w] & opaque[j]).sum())
    return out


def test_borrowed_texels_from_the_card_box_alone():
    rng = np.random.default_rng(9)
    for t in range(80):
        n = int(rng.integers(2, 7))
        h, w = int(rng.integers(6, 50)), int(rng.integers(6, 50))
        alphas = [rng.integers(0, 256, (h, w)).astype(np.uint8) for _ in range(n)]
        uvs = []
        for _ in range(n):
            c, r = rng.uniform(0.3, 0.7, 2), rng.uniform(0.2, 1.6)
            angles = np.sort(rng.uniform(0, 2 * np.pi, int(rng.choice([3, 4]))))
            pts = [(float(c[0] + r * np.cos(a)), float(c[1] + 0.6 * r * np.sin(a))) for a in angles]
            uvs.append(pts[::-1] if t % 2 else pts)
        assert np.array_equal(variants.borrowed_matrix(alphas, uvs), _borrowed_reference(alphas, uvs)), t


def test_atlas_chains_on_threads_match_one_thread(monkeypatch):
    rng = np.random.default_rng(1)
    tiles = []
    for i in range(5):
        rgba = rng.integers(0, 256, (16, 32, 4)).astype(np.uint8)
        rgba[..., 3] = np.where(rng.random((16, 32)) < 0.5, 0, 255)
        tiles.append(atlas.AtlasTile(f't{i}', rgba, rng.integers(0, 256, (16, 32, 3)).astype(np.uint8), [], None))
    plan = atlas.plan_atlas(tiles)
    monkeypatch.setattr(atlas, 'CHAIN_THREADS', 1)
    one = atlas.compose_levels(plan, tiles, 128)
    monkeypatch.setattr(atlas, 'CHAIN_THREADS', 4)
    monkeypatch.setattr(atlas.os, 'cpu_count', lambda: 4)
    many = atlas.compose_levels(plan, tiles, 128)
    for a, b in zip(one[0] + one[1], many[0] + many[1]):
        assert np.array_equal(a, b)


# ------------------------------------------------------------------ billboard variants
@pytest.mark.parametrize('workers', [1, 2])
def test_dropped_variants_are_decided_before_any_texture_is_written(tmp_path, monkeypatch, workers):
    """With a plan too generous (more variations than the atlas holds) the fit drops variants
    again; each texture is still written once, with the final count."""
    staged = synthetic_assets.make_models(tmp_path / 'stage', 6, 7)
    real = pipeline.plan_variant_counts

    def generous(rendered, look, priority, keys):
        counts, pad, info = real(rendered, look, priority, keys)
        return {m: n + 6 for m, n in counts.items()}, pad, info

    monkeypatch.setattr(pipeline, 'plan_variant_counts', generous)
    finished = []
    real_assemble = pipeline._assemble_model
    monkeypatch.setattr(
        pipeline,
        '_assemble_model',
        lambda job, tiles, parts: finished.append(job.model) or real_assemble(job, tiles, parts),
    )
    events, info, timings = [], {}, {}
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=workers,
        quality='high',
        visual=dataclasses.replace(visual.VisualSettings(), card_trim='off'),
        atlas_info=info,
        events=events.append,
        timings=timings,
    )
    plan = info['variants']
    assert plan['dropped'] > 0
    assert sorted(finished) == sorted(cards)  # once per model
    textures = [(e['model'], e['view']) for e in events if e['type'] == 'texture']
    assert len(textures) == len(set(textures)) == 2 * len(cards)
    for e in events:
        if e['type'] == 'texture':
            assert e['variants'] == plan['counts'][e['model']]
    w, h = plan['atlas']
    assert info['width'] * info['height'] <= w * h
    assert {'first_renders', 'more_variations', 'variant_fit', 'textures', 'atlas'} <= set(timings)


def test_timings_line_has_the_parts_of_staging_the_assets():
    """Where the staging of the grass assets goes, to a tenth of a second."""
    text = pipeline.timings_text(
        {
            'staging': 20,
            'staging_assets': 4.2,
            'staging_assets_inventory': 0.14,
            'staging_assets_mesh_copy': 1.26,
            'staging_assets_bake_start': 0.5,
            'total': 100,
        }
    )
    assert text == (
        'Times: staging 20 s [staging the grass assets 4 s (the cache inventory 0.1 s, copying the meshes 1.3 s,'
        ' starting LOD density and the bake workers 0.5 s)]; total 100 s'
    )


def test_timings_line():
    text = pipeline.timings_text(
        {
            'staging': 40.2,
            'staging_xedit_load_order': 12,
            'staging_generation_plugins': 8,
            'staging_generation': 10,
            'staging_assets': 9,
            'billboards': 200,
            'billboards_first_renders': 90,
            'billboards_waiting_for_lod_density': 0.4,
            'billboards_more_variations': 60,
            'billboards_textures': 30,
            'billboards_atlas': 19.6,
            'billboards_atlas_mips': 5,
            'billboards_atlas_compress': 12,
            'billboards_render_tasks': 300,
            'billboards_render_task_seconds': 720,
            'billboards_render_task_longest': 9.04,
            'lod_density': 35,
            'proxies': 80,
            'total': 330,
        }
    )
    assert text == (
        'Times: staging 40 s [xEdit loading the plugins 12 s, reading plugins for generation 8 s, generating the'
        ' cache 10 s, staging the grass assets 9 s]; billboards 200 s [first renders 90 s, waiting for LOD density'
        ' 0 s, more variations 60 s, textures 30 s, atlas 20 s (mip levels 5 s, compression'
        ' 12 s)]; renders: 300 of 2.4 s on average, the longest 9.0 s; LOD density 35 s alongside the first'
        ' renders; proxies 80 s; total 330 s'
    )


def test_one_blas_thread_per_process_unless_set():
    import os
    import subprocess

    root = str(Path(__file__).resolve().parents[2])
    code = 'import fo4grasslod, os; print(os.environ["OPENBLAS_NUM_THREADS"], os.environ["MKL_NUM_THREADS"])'
    env = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    out = subprocess.run([sys.executable, '-c', code], cwd=root, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ['1', '1']
    out = subprocess.run(
        [sys.executable, '-c', code], cwd=root, env={**env, 'OPENBLAS_NUM_THREADS': '4'}, capture_output=True, text=True
    )
    assert out.stdout.split() == ['4', '1']
    assert (
        'OMP_NUM_THREADS'
        not in subprocess.run(
            [sys.executable, '-c', 'import fo4grasslod, os; print(sorted(os.environ))'],
            cwd=root,
            env={k: v for k, v in env.items() if k != 'OMP_NUM_THREADS'},
            capture_output=True,
            text=True,
        ).stdout
    )


def test_lod_density_runs_alongside_the_first_renders(tmp_path, monkeypatch):
    """LOD density starts before the billboards and is waited for only when the variant plan
    needs the thinned counts; the summary has the times."""
    import threading

    from test_live_panels import _full_build

    order = []
    rendered = threading.Event()
    real_render, real_thin, real_plan = pipeline._render_tile, pipeline.thin_cache, pipeline.plan_variant_counts

    def render(*a, **k):
        out = real_render(*a, **k)
        rendered.set()
        return out

    def thin(*a, **k):
        order.append(('thin', threading.current_thread().name, rendered.wait(120)))
        out = real_thin(*a, **k)
        order.append(('thinned',))
        return out

    def plan(*a, **k):
        order.append(('plan',))
        return real_plan(*a, **k)

    monkeypatch.setattr(pipeline, '_render_tile', render)
    monkeypatch.setattr(pipeline, 'thin_cache', thin)
    monkeypatch.setattr(pipeline, 'plan_variant_counts', plan)
    summary, _events = _full_build(tmp_path, monkeypatch, visual=visual.VisualSettings())
    # (it waited for a render: had it run before the bake, the wait would have timed out)
    assert order == [('thin', 'lod-density', True), ('thinned',), ('plan',)]
    assert summary.lod_thinning['kept'] < summary.lod_thinning['cards']
    assert {'staging', 'lod_density', 'billboards', 'billboards_first_renders', 'proxies', 'total'} <= set(
        summary.timings
    )
