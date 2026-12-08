"""Texture look settings in the lit 3D preview: a LOD texture made again, by the
build's own code, from what the build saved (viewerdata.rebake_diffuse)."""

import importlib.util
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import fo4grasslod.dds as dds
from fo4grasslod import terrain, viewerdata
from fo4grasslod.pipeline import bake_runtime_textures

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
import plain_look

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def compressed(monkeypatch):
    """What every build in the test hands to the texture compressor: file name -> mip levels."""
    seen = {}
    real = dds.write_dxt5_levels

    def capture(path, mips, **kw):
        seen[Path(path).name] = [np.array(m, copy=True) for m in mips]
        return real(path, mips, **kw)

    monkeypatch.setattr(dds, 'write_dxt5_levels', capture)
    return seen


def _staged(root, *, terrain_brightness=False):
    staged = _stage(root)
    if terrain_brightness:
        staged.meshes[MODEL] = replace(staged.meshes[MODEL], shader_vertex_colors=True)
        staged.brightness[MODEL] = terrain.brightness_histogram(np.linspace(0.3, 0.8, 500))
    return staged


def _build(tmp_path, name, staged, look, *, detail=1.0, brightness=110.0, quality='high', viewer=True):
    events = []
    bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / name / 'rt',
        workers=1,
        quality=quality,
        visual=look,
        detail_strength=detail,
        lod_grass_brightness=brightness,
        viewer_root=(tmp_path / name / 'pv') if viewer else None,
        events=events.append,
    )
    return events


def _same(mine, theirs):
    assert len(mine) == len(theirs)
    for a, b in zip(mine, theirs):
        assert a.shape == b.shape and np.array_equal(a, b)


def _look(visual, detail=1.0, brightness=110.0):
    return viewerdata.TextureLook(
        detail,
        brightness,
        visual.tint,
        visual.base_darkening,
        visual.darkening_height,
        visual.alpha_threshold,
        visual.terrain_brightness,
        visual.alpha_boost,
        visual.brightness_reference,
        visual.ambient_occlusion,
        visual.middle_darkening,
        visual.middle_width,
    )


@pytest.mark.parametrize(
    'quality, look',
    [
        ('high', dict(billboard_variants=3.0)),
        (
            'ultra',
            dict(
                billboard_variants=2.0,
                card_trim='strong',
                tint_r=1.2,
                base_darkening=30.0,
                alpha_cutoff=100.0,
                middle_darkening=40.0,
                middle_width=50.0,
            ),
        ),
        ('low', dict(billboard_variants=1.0, card_trim='off', build_atlas=True)),
    ],
)
def test_at_the_builds_settings_it_is_what_the_build_compressed(tmp_path, compressed, quality, look):
    visual = plain_look.plain(**look)
    events = _build(tmp_path, 'a', _staged(tmp_path / 'stage'), visual, detail=1.4, brightness=95.0, quality=quality)
    names = [e['file'] for e in events if e['type'] == 'texture']
    assert names
    for name in names:
        _same(viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(visual, 1.4, 95.0)), compressed[name])
    model = next(e for e in events if e['type'] == 'model')
    assert model['look']['detail_strength'] == 1.4 and model['look']['brightness'] == 95.0
    assert model['look']['tint'] == list(visual.tint) and model['look']['alpha_cutoff'] == visual.alpha_threshold


def test_with_other_settings_it_is_the_texture_a_build_with_them_compresses(tmp_path, compressed):
    staged = _staged(tmp_path / 'stage', terrain_brightness=True)
    base = plain_look.plain(billboard_variants=3.0)
    _build(tmp_path, 'a', staged, base)
    built = {k: v for k, v in compressed.items()}
    compressed.clear()
    other = plain_look.plain(
        billboard_variants=3.0,
        tint_r=1.15,
        tint_g=0.9,
        tint_b=0.7,
        base_darkening=35.0,
        darkening_height=65.0,
        terrain_brightness=60.0,
        middle_darkening=30.0,
        middle_width=35.0,
    )
    # A build with the other settings, without preview data: it only has to say what it compresses.
    _build(tmp_path, 'b', staged, other, detail=2.2, brightness=135.0, viewer=False)
    assert set(compressed) == set(built) and len(built) == 2
    for name, levels in compressed.items():
        again = viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(other, 2.2, 135.0))
        _same(again, levels)
        # (and these settings do change the texture)
        assert not np.array_equal(levels[0][..., :3], built[name][0][..., :3])
        assert np.array_equal(levels[0][..., 3], built[name][0][..., 3])
    # Terrain shading alone: the texture gets the gain that keeps the average blade as it was.
    name = next(iter(built))
    plain = viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(base))
    lit = viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(replace(base, terrain_brightness=100.0)))
    seen = plain[0][..., 3] > 0
    assert lit[0][seen][:, :3].astype(int).sum() > plain[0][seen][:, :3].astype(int).sum() * 1.1


def test_terrain_brightness_needs_a_model_that_can_have_it(tmp_path, compressed):
    # Without vertex colours in the model's shader the setting changes nothing, as in a build.
    base = plain_look.plain()
    events = _build(tmp_path, 'a', _staged(tmp_path / 'stage'), base, quality='medium')
    name = next(e['file'] for e in events if e['type'] == 'texture')
    _same(
        viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(replace(base, terrain_brightness=100.0))),
        compressed[name],
    )
    assert viewerdata.read_model_data(tmp_path / 'a' / 'pv', MODEL)['terrain_reference'] is None
    staged = _staged(tmp_path / 'stage', terrain_brightness=True)
    _build(tmp_path, 'b', staged, base, quality='medium')
    ref = viewerdata.read_model_data(tmp_path / 'b' / 'pv', MODEL)['terrain_reference']
    assert ref == pytest.approx(0.8, abs=2 / terrain.HIST_BINS)
    assert ref == terrain.plan(staged.brightness[MODEL], 50.0).reference


def test_alpha_cutoff_keeps_the_cards_and_the_coverage(tmp_path, compressed):
    base = plain_look.plain(billboard_variants=2.0)
    events = _build(tmp_path, 'a', _staged(tmp_path / 'stage'), base)
    name = next(e['file'] for e in events if e['type'] == 'texture')
    for cutoff in (80, 170):
        levels = viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(replace(base, alpha_cutoff=cutoff)))
        # The base level is the build's (the cards and what they gave up stay as built) ...
        assert np.array_equal(levels[0], compressed[name][0])
        # ... and the mip levels keep the share of texels that pass the new cutoff.
        want = (levels[0][..., 3] >= cutoff).mean()
        for lv in levels[1:3]:
            assert abs((lv[..., 3] >= cutoff).mean() - want) < 0.03
    low, high = (
        viewerdata.rebake_diffuse(tmp_path / 'a' / 'pv', name, _look(replace(base, alpha_cutoff=c)))[2]
        for c in (80, 170)
    )
    assert not np.array_equal(low[..., 3], high[..., 3])


def test_the_saved_alpha_is_the_finished_textures(tmp_path, compressed):
    # Strong trim erases texels: the saved alpha has them at 0, the saved colour is from before.
    look = plain_look.plain(billboard_variants=2.0, card_trim='strong')
    events = _build(tmp_path, 'a', _staged(tmp_path / 'stage', terrain_brightness=True), look)
    for name in (e['file'] for e in events if e['type'] == 'texture'):
        with np.load(viewerdata.look_path(tmp_path / 'a' / 'pv', name)) as src:
            assert np.array_equal(src['alpha'], compressed[name][0][..., 3])
            assert src['raw'].shape == compressed[name][0].shape
            assert (src['raw'][..., 3] >= src['alpha']).all()
            assert len(src['offsets']) == 2 and len(src['poly_n']) >= 2 and len(src['hist']) == terrain.HIST_BINS


def test_server_hands_out_the_levels_and_checks_the_settings(tmp_path, compressed):
    look = plain_look.plain(billboard_variants=2.0)
    events = _build(tmp_path, 'Output', _staged(tmp_path / 'stage'), look)
    # (the server reads <Output>/_staging/Preview)
    (tmp_path / 'Output' / '_staging').mkdir()
    (tmp_path / 'Output' / 'pv').rename(tmp_path / 'Output' / '_staging' / 'Preview')
    spec = importlib.util.spec_from_file_location('fo4grasslod_webui_look', ROOT / 'webui.py')
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    webui.OUTPUT_DIR = tmp_path / 'Output'
    name = next(e['file'] for e in events if e['type'] == 'texture')
    query = {
        k: [v]
        for k, v in dict(
            ds='1',
            br='110',
            tr='1',
            tg='1',
            tb='1',
            bd='0',
            dh='40',
            ac='128',
            te='0',
            ab='100',
            rf='source',
            ao='0',
            md='0',
            mw='30',
        ).items()
    }
    with pytest.raises(FileNotFoundError):
        webui._viewer_look(name, webui._texture_look(query))  # only textures the current job reported
    webui.JOB.textures[name] = tmp_path / 'Output' / 'rt' / name
    body = webui._viewer_look(name, webui._texture_look(query))
    assert body[:4] == b'FGLK'
    count = struct.unpack_from('<I', body, 4)[0]
    sizes = [struct.unpack_from('<II', body, 8 + 8 * i) for i in range(count)]
    assert sizes == [(lv.shape[1], lv.shape[0]) for lv in compressed[name]] and sizes[-1] == (1, 1)
    at = 8 + 8 * count
    for (w, h), want in zip(sizes, compressed[name]):
        assert np.array_equal(np.frombuffer(body, np.uint8, w * h * 4, at).reshape(h, w, 4), want)
        at += w * h * 4
    assert at == len(body)
    assert webui._viewer_look(name, webui._texture_look(query)) is body  # kept for the next request
    tinted = webui._viewer_look(name, webui._texture_look({**query, 'tr': ['1.3'], 'ds': ['0.5']}))
    assert tinted != body and len(tinted) == len(body)
    for bad in (
        {'tr': ['9']},
        {'ds': ['-1']},
        {'br': ['5']},
        {'ab': ['101']},
        {'rf': ['sun']},
        {'ac': ['abc']},
        {'te': ['']},
        {'md': ['61']},
        {'mw': ['5']},
    ):
        with pytest.raises(ValueError):
            webui._texture_look({**query, **bad})
    missing = dict(query)
    del missing['dh']
    with pytest.raises(ValueError):
        webui._texture_look(missing)
