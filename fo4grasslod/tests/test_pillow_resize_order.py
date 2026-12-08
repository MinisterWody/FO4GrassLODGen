"""Pillow's pass order. Pillow 13.0 resizes vertically first when the height shrinks by
more than twice as much as the width (12.2 and 12.3 did so only for images over 100 times as tall
as wide); the Rust resize copies whichever order the installed Pillow has, found by a probe."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fo4grasslod import ao, canvas_opt, dds, rust, resources

from test_rust_render_work import _rgba, need_library


@pytest.fixture()
def fresh_rust():
    rust.reset()
    rust.configure('check')
    yield rust
    rust.reset()
    rust.configure(rust.DEFAULT_MODE)


def _pillow(src, ow, oh, box=None):
    return np.asarray(Image.fromarray(src, 'F').resize((ow, oh), Image.Resampling.BOX, box=box), np.float32)


def _same(a, b):
    return np.array_equal(np.asarray(a, np.float32).view(np.uint32), np.asarray(b, np.float32).view(np.uint32))


def test_the_probe_finds_the_installed_pillow_order(fresh_rust):
    need_library()
    matches = rust.probe_resample_rules()
    assert matches == [rust._expected_rule()]
    assert rust.resample_rule() == rust._expected_rule()


def test_the_probes_tell_every_rule_apart(fresh_rust):
    need_library()
    rng = np.random.default_rng(20261122)
    outs = {r: [] for r in range(len(rust.RESAMPLE_RULES))}
    for w, h, ow, oh, box in rust._PROBES:
        src = rng.random((h, w), dtype=np.float32)
        for r in outs:
            outs[r].append(rust.resample_rust(src, ow, oh, box, r))
    for a in outs:
        for b in outs:
            if a < b:
                assert not all(_same(x, y) for x, y in zip(outs[a], outs[b])), (a, b)


def test_the_rust_resize_is_pillows_on_tall_and_wide_shrinks(fresh_rust):
    need_library()
    rule = rust.resample_rule()
    rng = np.random.default_rng(50)
    cases = [
        (1083, 1626, 423, 254, None),  # the size a user's Pillow 13 build differed on
        (2, 300, 1, 40, None),
        (3, 400, 1, 399, None),
        (77, 31, 77, 8, None),
        (31, 77, 8, 77, None),
        (90, 200, 80, 20, (3.5, 1.0, 88.0, 199.0)),
    ]
    for _ in range(120):
        w, h = int(rng.integers(1, 160)), int(rng.integers(1, 160))
        ow, oh = int(rng.integers(1, w + 20)), int(rng.integers(1, h + 20))
        box = None
        if rng.random() < 0.5:
            x0, y0 = float(rng.random() * w / 3), float(rng.random() * h / 3)
            box = (
                x0,
                y0,
                x0 + (w - x0) * float(0.3 + 0.7 * rng.random()),
                y0 + (h - y0) * float(0.3 + 0.7 * rng.random()),
            )
        cases.append((w, h, ow, oh, box))
    for w, h, ow, oh, box in cases:
        src = rng.random((h, w), dtype=np.float32) * 3
        assert _same(rust.resample_rust(src, ow, oh, box, rule), _pillow(src, ow, oh, box)), (w, h, ow, oh, box)


def test_resolve_and_maps_match_python_where_the_height_shrinks_most(fresh_rust):
    need_library()
    rng = np.random.default_rng(51)
    for (h, w), (height, width) in (((1626, 1083), (254, 423)), ((400, 60), (40, 50)), ((77, 31), (8, 31))):
        crop = _rgba(rng, h, w)
        ref, ref_alpha = dds._resolve_any(crop, width, height, 128, 1.0)
        got, got_alpha = rust.resolve(crop, width, height, 128.0, dds._boost_table(1.0))
        assert np.array_equal(ref, got) and np.array_equal(ref_alpha, got_alpha), ((h, w), (height, width))
    for rh, rw, box, cw, ch in ((400, 120, (4, 10, 110, 390), 90, 30), (300, 64, (0, 0, 64, 300), 64, 20)):
        diffuse = _rgba(rng, rh, rw)
        normal = rng.integers(0, 256, (rh, rw, 3), dtype=np.uint8)
        specular = rng.integers(0, 256, (rh, rw, 3), dtype=np.uint8)
        openness = rng.integers(0, 256, (rh, rw), dtype=np.uint8)
        fbox = tuple(float(v) for v in box)
        ref = canvas_opt._material_maps(diffuse, normal, specular, fbox, cw, ch)
        got = rust.material_maps(diffuse, normal, specular, fbox, cw, ch)
        assert all(np.array_equal(a, b) for a, b in zip(ref, got)), (rh, rw, box)
        assert np.array_equal(
            ao._openness(diffuse, openness, fbox, cw, ch), rust.occlusion(diffuse, openness, fbox, cw, ch)
        )


def test_an_unknown_order_runs_the_python(fresh_rust, monkeypatch):
    need_library()
    monkeypatch.setattr(rust, 'probe_resample_rules', lambda: [])
    with pytest.raises(rust.Unavailable, match='resize order'):
        rust.resample_rule()
    crop = _rgba(np.random.default_rng(52), 200, 150)
    matched = []
    out = dds.resolve_fant_keep_coverage_x4_any(crop, 47, 61, threshold=128, boost=1.0, matched=matched)
    assert np.array_equal(out, dds._resolve_any(crop, 47, 61, 128, 1.0)[0])
    assert rust.parity()['diffuse_resolve']['verdict'].startswith('python')


def test_the_rule_is_checked_by_the_library(fresh_rust):
    need_library()
    src = np.zeros((4, 4), np.float32)
    with pytest.raises(rust.Unavailable, match='bad arguments'):
        rust.resample_rust(src, 2, 2, None, 3)


# --------------------------------------------------------- the resources' path verdicts
def test_paths_that_differ_only_by_case_are_the_same_on_windows():
    same = resources.same_path
    assert same(
        'C:/Program Files (x86)/Steam/steamapps/common/Fallout 4/Data',
        r'C:\Program Files (x86)\Steam\SteamApps\common\Fallout 4\Data',
        windows=True,
    )
    assert not same('/games/SteamApps/Data', '/games/steamapps/Data', windows=False)
    assert not same('C:/Fallout 4/Data', 'D:/Fallout 4/Data', windows=True)


def test_the_parity_report_counts_case_only_paths_as_the_same_on_windows(monkeypatch):
    monkeypatch.setattr(resources, 'WINDOWS', True)
    par = resources.Parity()
    par.compare_value(
        'data_path', r'C:\Steam\SteamApps\common\Fallout 4\Data', 'C:/Steam/steamapps/common/Fallout 4/Data/', path=True
    )
    par.compare_list('archives', [r'C:\Data\Fallout4 - Meshes.ba2'], [r'c:\data\fallout4 - meshes.ba2'], paths=True)
    par.compare_list('load_order', ['Fallout4.esm', 'A.esp'], ['Fallout4.esm', 'a.esp'])
    v = par.verdicts()
    assert v['data_path'] == 'same' and v['archives'] == 'same' and v['load_order'] == 'different'
    assert par.parts['data_path']['same_ignoring_case'] and par.parts['archives']['same_ignoring_case']
    assert any('letter case aside' in line for line in par.lines())
    monkeypatch.setattr(resources, 'WINDOWS', False)
    par = resources.Parity()
    par.compare_value('data_path', '/g/SteamApps/Data', '/g/steamapps/Data', path=True)
    assert par.verdicts()['data_path'] == 'different'


# ------------------------------------------------------- culling on a larger staging pool
def _peak_counter():
    import threading
    import time

    lock, now, peak, started = threading.Lock(), [0], [0], []

    def work(x):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
            started.append(x)
        time.sleep(0.004 * (x % 4))
        with lock:
            now[0] -= 1
        return {'x': x, 'culled': x}

    return work, peak, started


def test_culling_on_a_larger_pool_runs_at_most_its_workers(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from fo4grasslod import grasscull as gc

    # the heaviest cells first, at most 3 at once; the results in the cells' order
    work, peak, started = _peak_counter()
    jobs = [SimpleNamespace(n=i) for i in range(60)]
    weights = [(i * 37) % 60 for i in range(60)]
    seen = []
    ended = gc._Ended(60, lambda *a: seen.append(a))
    with ThreadPoolExecutor(8) as pool:
        got = [r['x'] for r in gc._heaviest_first(pool, lambda job: work(job.n), jobs, weights, 3, ended)]
    assert got == list(range(60)) and 2 <= peak[0] <= 3
    assert started[:3] == sorted(range(60), key=lambda i: -weights[i])[:3]
    assert ended.count == 60 and ended.culled == sum(range(60)) and seen[-1] == ('cull', 60, 60, sum(range(60)))
    # the cells started as their meshes are ready: in order, at most 3 at once
    work, peak, _started = _peak_counter()
    monkeypatch.setattr(gc, '_cull', lambda job: work(job.n))
    placements = SimpleNamespace(models=['a.nif', 'b.nif'])
    jobs = [SimpleNamespace(n=i, model=np.array([i % 2])) for i in range(50)]
    asked = []
    phases = {}
    with ThreadPoolExecutor(8) as pool:
        got = [r['x'] for r in gc._as_ready(jobs, placements, asked.append, pool, phases, gc._Ended(50), limit=3)]
    assert got == list(range(50)) and len(asked) == 50 and 2 <= peak[0] <= 3
    assert 'waiting_for_meshes' in phases
