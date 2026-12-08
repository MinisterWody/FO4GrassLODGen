"""How the bake hands out its work: each worker a queue of its own, renders to the workers that
hold their model's textures, the variations rendered while LOD density runs, and the workers'
end side by side."""

from __future__ import annotations
import hashlib
import threading
from collections import deque
import numpy as np
from fo4grasslod import pipeline
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings
from test_auto_variants import DEEP, MODEL, WIDE, _models
import time


# ------------------------------------------------------------------ the bake while LOD waits
def _digest(root):
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob('*') if p.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def test_variations_rendered_while_lod_density_runs_are_the_same(tmp_path, monkeypatch):
    seen = []
    real = pipeline._render_tile
    lock = threading.Lock()

    def spy(job, view, vmesh, *a, **k):
        with lock:
            seen.append((job.model, view, hashlib.sha1(np.ascontiguousarray(vmesh.vertices).tobytes()).hexdigest()))
        return real(job, view, vmesh, *a, **k)

    monkeypatch.setattr(pipeline, '_render_tile', spy)
    plans = []
    real_plan = pipeline.plan_variant_counts

    def plan(rendered, look, priority, keys):
        counts, pad, info = real_plan(rendered, look, priority, keys)
        plans.append(dict(counts))
        if len(plans) == 1 and waiting_run:
            # the guess: one variation fewer for the first model, one more for the last
            a, b = sorted(counts)[0], sorted(counts)[-1]
            counts = {**counts, a: counts[a] - 1, b: counts[b] + 1}
        return counts, pad, info

    monkeypatch.setattr(pipeline, 'plan_variant_counts', plan)
    look = VisualSettings(build_atlas=True, card_trim='light')
    # what LOD density leaves: the reverse of the staged order, so the guess is wrong where
    # the priority decides
    after = {DEEP: 100, MODEL.lower(): 500, WIDE: 900}
    out = {}
    for name, waits in (('plain', None), ('waiting', lambda: True)):
        plans.clear()
        waiting_run = waits is not None
        staged = _models(tmp_path / f'stage_{name}')
        if waits is None:
            staged.placements = dict(after)
        seen.clear()
        info, timings = {}, {}

        def lod_done(staged=staged):
            staged.placements = dict(after)

        cards, _bakes = bake_runtime_textures(
            staged,
            tmp_path / f'stage_{name}',
            tmp_path / name / 'rt',
            workers=3,
            quality='high',
            visual=look,
            atlas_info=info,
            timings=timings,
            before_plan=lod_done,
            plan_waits=waits,
        )
        plan = info['variants']
        made = len(seen)
        assert made == len(set(seen))  # nothing rendered twice
        out[name] = (cards, _digest(tmp_path / name / 'rt'), plan, timings, made)
    plain, waiting = out['plain'], out['waiting']
    # the same bake, whatever was rendered while waiting
    assert waiting[0] == plain[0] and waiting[1] == plain[1] and waiting[2]['counts'] == plain[2]['counts']
    assert 'variations_waiting' not in plain[3] and 'variations_waiting' in waiting[3]
    w = waiting[2]['while_waiting']
    used = sum(2 * n for n in plain[2]['counts'].values())
    assert used <= plain[4] <= used + 2 * plain[2]['dropped']  # (a variation dropped again was rendered)
    assert waiting[4] == plain[4] + w['unused']  # only what the guess had and the plan has not
    assert w['right'] == 1 and w['missing'] == 2 and w['unused'] == 2
    assert 'rendered while LOD density ran' in pipeline.variant_plan_text(waiting[2])


# ------------------------------------------------------------------ the workers
def test_a_task_goes_to_the_worker_it_is_given_to():
    # (conftest: the workers are threads here)
    ws = pipeline._WorkerSet(3)
    try:
        names = [
            [ws.submit_to(w, lambda: threading.current_thread().name).result() for _ in range(3)] for w in range(3)
        ]
        assert all(len(set(n)) == 1 for n in names) and len({n[0] for n in names}) == 3
        assert len(ws) == 3
    finally:
        ws.shutdown()


def test_a_free_worker_goes_on_with_its_own_models():
    a = pipeline._Affinity(4)
    a.gave(0, 'x')
    a.gave(1, 'y')
    a.gave(2, 'y')
    ready = deque([('x', 0, 1), ('y', 0, 1), ('z', 1, 2)])
    states = {'x': 1, 'y': 1, 'z': 1}
    # worker 2 holds y: it takes y's render, not x's at the front
    assert a.pick(ready, [2, 3], states, True) == (2, 1)
    # worker 3 holds none: the render of the model fewest workers hold (z, held by none)
    assert a.pick(ready, [3], states, True) == (3, 2)
    # with only models a worker holds waiting, a free worker opens the next model
    assert a.pick(deque([('y', 0, 1)]), [3], states, True) == (3, None)
    assert a.pick(deque([('x', 0, 1)]), [3], states, True) == (3, None)
    assert a.pick(deque([('y', 0, 1)]), [3], states, False) == (3, 0)  # (no model left)
    # a finish needs no textures: it goes before renders of models held elsewhere
    assert a.pick(deque([('y', 0, 1), ('x', None, 0)]), [3], states, True) == (3, 1)
    assert a.pick(ready, [], states, True) == (None, None)
    # a worker remembers its last three models
    for m in 'abcd':
        a.gave(3, m)
    assert a.recent[3] == ['b', 'c', 'd']


class _SlowExit:
    def __init__(self, seen):
        self.seen = seen

    def shutdown(self, wait=True, cancel_futures=False):
        self.seen.append((threading.current_thread().name, wait, cancel_futures))
        if wait:
            time.sleep(0.3)


def test_the_workers_are_waited_for_side_by_side():
    seen = []
    ws = pipeline._WorkerSet.__new__(pipeline._WorkerSet)
    ws.pools = [_SlowExit(seen) for _ in range(6)]
    t = time.perf_counter()
    ws.shutdown(wait=True, cancel_futures=True)
    assert time.perf_counter() - t < 1.0  # (one after the other: 1.8 s)
    assert len(seen) == 6 and all(w and c for _n, w, c in seen)
    # not waiting: each told at once, here
    seen.clear()
    ws.shutdown(wait=False)
    assert [w for _n, w, _c in seen] == [False] * 6


def test_a_real_set_ends_and_its_end_is_timed(tmp_path):
    ws = pipeline._WorkerSet(3)
    assert [ws.submit_to(w, int, w).result() for w in range(3)] == [0, 1, 2]
    ws.shutdown()
    assert 'workers_exit' in dict(pipeline._TIMING_PARTS)
