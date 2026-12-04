"""Less waiting. LOD density starts while the grass assets are still staged, the
proxies are built while the atlas is written, and the render tasks time the render itself.
The output stays byte for byte that of 0.2.9.38."""

from __future__ import annotations

import threading

from fo4grasslod import atlas, pipeline, visual, workers
from test_live_panels import _full_build
from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)


def _files(out):
    """What a build ships or hands to xLODGen (paths relative to the output folder)."""
    keep = ('.dds', '.ba2', '.gid')
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob('*')) if p.suffix.lower() in keep}


def _thin_runs(monkeypatch):
    runs = []
    real = pipeline.thin_cache

    def thin(gid_dir, out_dir, radii, *a, **k):
        runs.append(sorted(radii))
        return real(gid_dir, out_dir, radii, *a, **k)

    monkeypatch.setattr(pipeline, 'thin_cache', thin)
    return runs


def _without_seconds(report: dict) -> dict:
    return {k: v for k, v in report.items() if k not in ('seconds', 'phases')}


def test_lod_density_starts_while_the_assets_are_staged(tmp_path, monkeypatch):
    runs = _thin_runs(monkeypatch)
    early, _ = _full_build(tmp_path / 'a', monkeypatch, visual=visual.shipped(), meshes_seen=lambda st: dict(st.meshes))
    assert early.timings['lod_density_early'] == 1.0 and len(runs) == 1
    late, _ = _full_build(tmp_path / 'b', monkeypatch, visual=visual.shipped())
    assert late.timings['lod_density_early'] == 0.0 and len(runs) == 2
    assert _without_seconds(early.lod_thinning) == _without_seconds(late.lod_thinning)
    assert early.lod_thinning['kept'] < early.lod_thinning['cards']
    a, b = _files(tmp_path / 'a' / 'out'), _files(tmp_path / 'b' / 'out')
    assert a == b and any(k.endswith('.ba2') for k in a) and any('LodGrass' in k for k in a)


def test_an_early_run_with_other_footprints_starts_lod_density_again(tmp_path, monkeypatch):
    """The early run is the build's only if the models the cache places have the build's
    footprints (a model left out later, or another mesh): otherwise it starts again."""
    import dataclasses

    runs = _thin_runs(monkeypatch)

    def another_mesh(st):
        return {m: dataclasses.replace(mesh, vertices=mesh.vertices * 2.0) for m, mesh in st.meshes.items()}

    lines = []
    again, _ = _full_build(
        tmp_path / 'a',
        monkeypatch,
        visual=visual.shipped(),
        meshes_seen=another_mesh,
        status=lambda _p, m: lines.append(m),
    )
    assert again.timings['lod_density_early'] == 0.0 and len(runs) == 2 and runs[0] == runs[1]
    assert 'LOD density: a grass model was left out, so it starts again' in lines
    plain, _ = _full_build(tmp_path / 'b', monkeypatch, visual=visual.shipped())
    assert _without_seconds(again.lod_thinning) == _without_seconds(plain.lod_thinning)
    assert _files(tmp_path / 'a' / 'out') == _files(tmp_path / 'b' / 'out')


def test_proxies_are_built_while_the_atlas_is_written(tmp_path, monkeypatch):
    order = []
    started = threading.Event()
    real_proxies, real_compose, real_atlas = pipeline.build_commonwealth, atlas.compose_levels, pipeline.build_atlas

    def proxies(*a, **k):
        order.append('proxies')
        started.set()
        return real_proxies(*a, **k)

    def compose(*a, **k):
        order.append(('compose', started.wait(60)))
        return real_compose(*a, **k)

    monkeypatch.setattr(pipeline, 'build_commonwealth', proxies)
    monkeypatch.setattr(atlas, 'compose_levels', compose)
    lines = []
    summary, _ = _full_build(
        tmp_path / 'a',
        monkeypatch,
        visual=visual.shipped(),
        status=lambda _p, m: lines.append(m),
        worker_status=lambda selection, phase='proxies': lines.append(f'{phase} workers'),
    )
    assert order[:2] == ['proxies', ('compose', True)]
    assert summary.timings['proxies_alongside_atlas'] > 0
    # The log keeps its order: what the billboards say last, then the proxies.
    built = next(i for i, m in enumerate(lines) if m.startswith('Built the grass texture atlas'))
    assert built < lines.index('proxies workers')
    # The same files as with the proxies after the atlas.
    monkeypatch.setattr(pipeline, 'build_atlas', lambda *a, on_cards=None, **k: real_atlas(*a, **k))
    after, _ = _full_build(tmp_path / 'b', monkeypatch, visual=visual.shipped())
    assert 'proxies_alongside_atlas' not in after.timings
    a, b = _files(tmp_path / 'a' / 'out'), _files(tmp_path / 'b' / 'out')
    assert a == b and any(k.endswith('.ba2') for k in a)
    assert (summary.vertices, summary.triangles, summary.instances) == (
        after.vertices,
        after.triangles,
        after.instances,
    )


def test_an_error_in_the_atlas_waits_for_the_proxies_and_is_raised(tmp_path, monkeypatch):
    import pytest

    done = []
    real_proxies = pipeline.build_commonwealth

    def proxies(*a, **k):
        out = real_proxies(*a, **k)
        done.append(True)
        return out

    def broken(*a, **k):
        raise OSError('disk full')

    monkeypatch.setattr(pipeline, 'build_commonwealth', proxies)
    monkeypatch.setattr(atlas, 'compose_levels', broken)
    with pytest.raises(OSError, match='disk full'):
        _full_build(tmp_path, monkeypatch, visual=visual.shipped())
    assert done == [True]  # (finished, not left running)


def test_proxy_workers_leave_room_for_the_atlas(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(workers, '_physical_memory_info_bytes', lambda: (32 * gib, 10 * gib))
    monkeypatch.setattr(workers.os, 'cpu_count', lambda: 64)
    free = workers.choose_worker_count('auto', [6000], reserve_fraction=0.2)
    held = workers.choose_worker_count('auto', [6000], reserve_fraction=0.2, held_bytes=2 * gib)
    assert held.chosen < free.chosen
    assert held.reason.endswith('2.0 GiB left for the atlas written meanwhile')
    # A number asked for is used as it is.
    assert workers.choose_worker_count(12, [6000], held_bytes=2 * gib).chosen == 12


def test_timings_line_has_the_new_parts():
    text = pipeline.timings_text(
        {
            'billboards': 150,
            'billboards_render_tasks': 346,
            'billboards_render_task_seconds': 863.5,
            'billboards_render_task_longest': 7.7,
            'billboards_render_raster_task_seconds': 207.6,
            'lod_density': 60,
            'lod_density_early': 1.0,
            'proxies': 32,
            'proxies_alongside_atlas': 20,
            'total': 300,
        }
    )
    assert text == (
        'Times: billboards 150 s; renders: 346 of 2.5 s on average, the longest 7.7 s (0.6 s of it the render'
        ' itself); LOD density 60 s started ahead of the renders; proxies 32 s (20 s of it alongside the atlas);'
        ' total 300 s'
    )


def test_render_tasks_time_the_render(tmp_path):
    from test_pipeline_bake import _stage

    staged = _stage(tmp_path / 'stage')
    timings = {}
    pipeline.bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=2, quality='high', visual=visual.shipped(), timings=timings
    )
    n = timings['render_tasks']
    assert timings['render_raster_tasks'] == n
    assert 0 < timings['render_raster_task_seconds'] < timings['render_task_seconds']


def test_the_bake_workers_start_once_stagings_workers_have_ended(tmp_path, monkeypatch):
    """0.2.9.77: the bake's workers start when staging says its workers have ended (before the
    grass meshes are read); with a staging that does not say so, once the meshes are read."""
    from pathlib import Path

    from fo4grasslod import staging
    from test_live_panels import MODEL, _stage, _write_gid

    seen = []
    real = pipeline._EarlyBakePool.start_beside

    def start_beside(self, workers_, renderer):
        seen.append('bake workers')
        return real(self, workers_, renderer)

    monkeypatch.setattr(pipeline._EarlyBakePool, 'start_beside', start_beside)
    for tell in (True, False):
        seen.clear()
        gids = tmp_path / str(tell) / 'gids'
        gids.mkdir(parents=True)
        _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 300, seed=1)

        def fake_stage(
            _exe, _script, gid_dir, staging_root, *, on_meshes=None, on_workers_free=None, tell=tell, **_more
        ):
            staged = _stage(Path(staging_root))
            if tell:
                seen.append('workers free')
                on_workers_free()
            seen.append('meshes')
            on_meshes(gid_dir, dict(staged.meshes))
            staging.inventory_gid_models(gid_dir)
            return staged

        monkeypatch.setattr(pipeline, 'stage_active_assets', fake_stage)
        pipeline.run_full_build('fake.exe', 'fake.pas', gids, tmp_path / str(tell) / 'out', workers=1)
        assert seen == (['workers free', 'bake workers', 'meshes'] if tell else ['meshes', 'bake workers'])
