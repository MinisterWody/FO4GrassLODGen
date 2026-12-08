"""Where a render task's time goes (its steps in the worker, and the hand-over each
way), and FO4GRASSLOD_BILLBOARD_CPUS for measuring other billboard worker counts."""

from __future__ import annotations
from fo4grasslod import pipeline, visual, workers


def test_render_tasks_report_their_parts(tmp_path):
    from test_pipeline_bake import _stage

    staged = _stage(tmp_path / 'stage')
    timings = {}
    pipeline.bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=2,
        quality='high',
        visual=visual.VisualSettings(),
        timings=timings,
    )
    n = timings['render_tasks']
    work = timings['render_work_seconds']
    assert 0 < work <= timings['render_task_seconds'] + 0.05 * n
    for key in ('render_send_seconds', 'render_return_seconds', 'finish_work_seconds'):
        assert timings[key] >= 0
    names = [k[len('render_part_') : -len('_seconds')] for k in timings if k.startswith('render_part_')]
    for name in ('raster', 'resolve', 'material_maps', 'card', 'look'):
        assert name in names
    steps = sum(v for k, v in timings.items() if k.startswith('render_part_'))
    assert steps <= work + 0.05 * n
    assert abs(timings['render_part_raster_seconds'] - timings['render_raster_task_seconds']) < 0.05 * n
    text = pipeline.timings_text({'billboards': 1.0, **{f'billboards_{k}': v for k, v in timings.items()}})
    assert 's in the worker' in text


def test_billboard_cpus_can_be_set_for_measuring(monkeypatch):
    monkeypatch.delenv('FO4GRASSLOD_BILLBOARD_CPUS', raising=False)
    assert workers.billboard_cpu_limit(28) == 14
    monkeypatch.setenv('FO4GRASSLOD_BILLBOARD_CPUS', '24')
    assert workers.billboard_cpu_limit(28) == 24 and workers.billboard_cpu_limit(8) == 8
    monkeypatch.setenv('FO4GRASSLOD_BILLBOARD_CPUS', 'many')
    assert workers.billboard_cpu_limit(28) == 14
