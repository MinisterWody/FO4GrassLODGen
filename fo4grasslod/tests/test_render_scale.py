"""Render scale (Advanced > Performance): Full / Half / Quarter render resolution."""

import argparse
import hashlib

import pytest

import fo4grasslod.pipeline as pipeline
from fo4grasslod import visual
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings

from test_pipeline_bake import MATERIAL, MODEL, _stage


def test_render_scale_setting():
    assert VisualSettings().render_scale == 'full' and VisualSettings().render_divisor == 1
    assert visual.from_mapping({'render_scale': 'HALF'}, strict=True).render_divisor == 2
    assert visual.from_mapping({'render_scale': 'quarter'}, strict=True).render_divisor == 4
    assert visual.from_mapping({'render_scale': 'eighth'}, strict=False).render_scale == 'full'
    with pytest.raises(ValueError, match='Render scale'):
        visual.from_mapping({'render_scale': 'eighth'}, strict=True)
    args = visual.cli_arguments(VisualSettings(render_scale='quarter'))
    assert args[args.index('--render-scale') + 1] == 'quarter'
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    assert visual.from_args(ap.parse_args([])).render_scale == 'full'
    assert visual.from_args(ap.parse_args(['--render-scale', 'half'])).render_scale == 'half'


def test_render_scale_divides_the_raster(tmp_path):
    staged = _stage(tmp_path / 'stage')
    mesh = staged.meshes[MODEL]
    mat = staged.resolved_materials[MATERIAL]

    def size(base, divisor):
        return pipeline._raster_size(mesh, mat, str(tmp_path / 'stage'), 'Y', base, divisor)[0]

    assert [size(64, d) for d in (1, 2, 4)] == [1024, 512, 256]
    assert [size(256, d) for d in (1, 2, 4)] == [2048, 1024, 512]
    assert [size(512, d) for d in (1, 2, 4)] == [2048, 1024, 512]  # 510 px of content: still 512


def test_render_is_never_smaller_than_its_texture(tmp_path, monkeypatch):
    staged = _stage(tmp_path / 'stage')
    mesh = staged.meshes[MODEL]
    mat = staged.resolved_materials[MATERIAL]
    real = pipeline.select_analysis_render_size
    monkeypatch.setattr(pipeline, 'select_analysis_render_size', lambda *a: (256, *real(*a)[1:]))
    monkeypatch.setattr(pipeline, 'ANALYSIS_RENDER_MAX', 256)

    def size(base, divisor):
        return pipeline._raster_size(mesh, mat, str(tmp_path / 'stage'), 'Y', base, divisor)[0]

    assert [size(64, d) for d in (1, 2, 4)] == [256, 128, 64]  # 62 px of content
    assert [size(128, d) for d in (1, 2, 4)] == [256, 128, 128]  # 126 px of content
    assert [size(256, d) for d in (1, 2, 4)] == [256, 256, 256]  # 254 px of content


def _digest(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob('*.dds')):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def test_bake_at_each_scale(tmp_path):
    staged = _stage(tmp_path / 'stage')
    out = {}
    for scale in (None, 'full', 'half', 'quarter'):
        root = tmp_path / str(scale)
        look = VisualSettings() if scale is None else VisualSettings(render_scale=scale)
        _cards, bakes = bake_runtime_textures(staged, tmp_path / 'stage', root, workers=1, visual=look)
        views = bakes[MODEL].views
        out[scale] = (_digest(root), [(v.canvas_width, v.canvas_height) for v in views], [v.raster_size for v in views])
    assert out['full'] == out[None]  # Full is the bake as it was
    # The same textures and layout, rendered at half and a quarter of the resolution.
    assert out['half'][1] == out['quarter'][1] == out['full'][1]
    assert [s // 2 for s in out['full'][2]] == out['half'][2]
    assert [s // 4 for s in out['full'][2]] == out['quarter'][2]
    assert len({out[s][0] for s in ('full', 'half', 'quarter')}) == 3


def test_memory_plan_follows_the_scale(tmp_path):
    staged = _stage(tmp_path / 'stage')
    full, half, quarter = (
        pipeline._estimate_model_bytes(MODEL, staged, tmp_path / 'stage', 'high', 64, d) for d in (1, 2, 4)
    )
    assert full > half > quarter
