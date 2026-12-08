"""A build of several worldspaces renders each grass model once: the renders and the
brightness calibration's views of a model are kept for the later worldspaces that bake it with the
same terrain shading, and every file is the same as rendering again. And the WebUI's Mesh
statistics at the end of a build: each model's meshes once, the triangles of LOD4 and LOD8
together."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fo4grasslod import calibration as cal
from fo4grasslod import naming, pipeline
from fo4grasslod.terrain import TerrainBrightness

from test_calibration import calibrate
from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)
from plain_look import plain

WORLDS = ('Commonwealth', 'DLC03FarHarbor')


@pytest.fixture(autouse=True)
def commonwealth_files():
    yield
    naming.use_world('Commonwealth')


def _files(out: Path, part: str) -> dict:
    """The files under ``out / part`` (the options files' archive path with ``out`` left out)."""
    root, here = out / part, str(out.resolve()).encode()
    return {str(p.relative_to(root)): p.read_bytes().replace(here, b'<out>') for p in root.rglob('*') if p.is_file()}


def _analysis(out: Path) -> list:
    rows = json.loads((out / 'billboard_analysis.json').read_text(encoding='utf-8'))
    for row in rows:
        (row.get('calibration') or {}).pop('seconds', None)
    return rows


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('atlas', [False, True])
def test_a_model_of_two_worldspaces_is_rendered_once(tmp_path, monkeypatch, workers, atlas):
    from test_worldspaces import _two_world_build

    real = pipeline._SharedRenders.plan.__func__
    sharing = [False]
    plans = []

    def plan(cls, *args, **kwargs):
        got = real(cls, *args, **kwargs) if sharing[0] else None
        plans.append(got)
        return got

    monkeypatch.setattr(pipeline._SharedRenders, 'plan', classmethod(plan))
    look = plain(brightness_reference='calibrated', billboard_variants=2.0, build_atlas=atlas)
    alone, out0 = _two_world_build(tmp_path / 'alone', monkeypatch, WORLDS, workers=workers, visual=look)
    sharing[0] = True
    said: list = []
    shared, out1 = _two_world_build(
        tmp_path / 'shared',
        monkeypatch,
        WORLDS,
        workers=workers,
        visual=look,
        status=lambda _phase, text: said.append(text),
    )
    assert plans[0] is None and isinstance(plans[1], pipeline._SharedRenders)
    # Far Harbor took the Commonwealth's renders and calibration views of the model they share
    reused = [t for t in said if 'from the worldspaces before' in t]
    assert len(reused) == 1 and reused[0].startswith('Far Harbor: Reused ')
    assert reused[0].endswith('(and the brightness calibration views of 1)'), reused[0]
    kept = [t for t in said if 'kept for the later worldspaces' in t]
    assert len(kept) == 1 and kept[0].endswith('GB in Output\\_staging, now removed'), kept
    fh = {e['worldspace']: e for e in shared.worldspaces}['DLC03FarHarbor']['timings']
    assert fh['billboards_shared_models'] == 1 and fh['billboards_shared_calibrations'] == 1
    assert fh['billboards_shared_renders'] >= 2
    if workers > 1 and atlas:
        # (the Commonwealth rendered it, Far Harbor did not; the bake with Build atlas counts its tasks)
        cw = {e['worldspace']: e for e in shared.worldspaces}['Commonwealth']['timings']
        assert cw['billboards_render_tasks'] > 0 and 'billboards_render_tasks' not in fh
        assert fh['billboards_calibrate_tasks'] == 1  # (the gain is worked out again, from the views)
    # ... and every file is the same as rendering again
    for part in ('Runtime', '_generation', '_staging/Preview'):
        a, b = _files(out0, part), _files(out1, part)
        assert a and a.keys() == b.keys() and a == b, part
    assert _analysis(out0) == _analysis(out1)
    assert (shared.instances, shared.triangles, shared.vertices) == (alone.instances, alone.triangles, alone.vertices)
    # the kept renders are gone with the build's other caches
    assert not (out1 / '_staging' / pipeline.SHARED_RENDERS_DIR).exists()


def _job(model, terrain=None):
    return SimpleNamespace(model=model, terrain=terrain)


def _rendered(angles, views=2, seed=0):
    rng = np.random.default_rng(seed)
    tiles = [[rng.integers(0, 255, (4, 4, 4), np.uint8) for _ in range(views)] for _ in angles]
    return pipeline._Rendered(
        tuple(angles), tiles, {i: (4, 4) for i in range(views)}, {i: 'quad' for i in range(views)}
    )


def test_what_is_kept_for_whom(tmp_path):
    shade = TerrainBrightness(0.5, 0.5, 1.2, 0.8)
    plans = [{'a': None, 'b': None, 'c': None}, {'a': None, 'b': shade}, {'a': shade, 'c': None}]
    share = pipeline._SharedRenders(tmp_path / 'kept', plans)
    share.begin(0)
    ra, rb, rc = _rendered((0.0, 90.0), seed=1), _rendered((0.0,), seed=2), _rendered((0.0, 45.0), seed=3)
    assert share.wants(_job('a')) and not share.wants(_job('b')) and share.wants(_job('c'))
    share.keep(_job('a'), ra)
    share.keep(_job('b'), rb)  # (the worldspace after renders it with other terrain shading)
    share.keep(_job('c'), rc)
    share.keep(_job('a'), ra)  # (once kept, not again)
    share.keep_measured(_job('a'), {'views': 'of a'})
    assert sorted(share.entries) == ['a', 'c'] and len(share.entries['a'].rows) == 2
    assert share.rendered(_job('a')) is None and share.measured(_job('a')) is None  # (its own: in its bake)

    share.begin(1)
    assert share.rendered(_job('b', shade)) is None and share.rendered(_job('a', shade)) is None
    got = share.rendered(_job('a'))
    assert np.array_equal(got.tile(90.0, 1), ra.tiles[1][1]) and got.tile(45.0, 0) is None
    assert got.canvas == ra.canvas and got.shape == ra.shape
    both = pipeline._Given.of(_rendered((0.0, 45.0), seed=4), got)
    assert np.array_equal(both.tile(90.0, 0), ra.tiles[1][0]) and both.tile(45.0, 0) is not None
    assert share.measured(_job('a')) == {'views': 'of a'}
    assert share.reused == {'a': 2} and share.reused_views == 1
    assert share.text() == (
        'Reused 2 billboard renders of 1 grass type from the worldspaces before '
        '(and the brightness calibration views of 1)'
    )
    # a's two variations and its calibration views, c's two variations: a file each
    assert len(list((tmp_path / 'kept').glob('*.pkl'))) == 5

    share.begin(2)
    # nothing after this worldspace renders 'a' without terrain shading: its files are gone
    assert sorted(share.entries) == ['c'] and len(list((tmp_path / 'kept').glob('*.pkl'))) == 2
    assert share.reused == {} and share.text() == ''
    assert np.array_equal(share.rendered(_job('c')).tile(45.0, 1), rc.tiles[1][1])
    assert not share.wants(_job('c'))
    share.close()
    assert not (tmp_path / 'kept').exists() and share.entries == {}


def test_a_render_that_cannot_be_read_is_made_again(tmp_path):
    share = pipeline._SharedRenders(tmp_path / 'kept', [{'a': None}, {'a': None}])
    share.begin(0)
    r = _rendered((0.0, 90.0))
    share.keep(_job('a'), r)
    share.begin(1)
    share.entries['a'].rows[90.0][0].write_bytes(b'not a render')
    got = share.rendered(_job('a'))
    assert got.tile(90.0, 0) is None and share.failed == 1  # (rendered again)
    assert np.array_equal(got.tile(0.0, 0), r.tiles[0][0])
    share.entries['a'].rows[0.0][0].unlink()
    with pytest.raises(pipeline._SharedUnreadable):
        # (the first variation decided the canvas and card shape: the model is rendered again, whole)
        share.rendered(_job('a')).tile(0.0, 1)
    own = _rendered((0.0,), seed=9)
    assert pipeline._own_part(share.rendered(_job('a'))) is None
    assert pipeline._own_part(pipeline._Given.of(own, share.rendered(_job('a')))) is own
    assert pipeline._own_part(own) is own
    share.close()


@pytest.mark.parametrize('workers', [1, 2])
def test_a_build_whose_kept_renders_cannot_be_read_renders_them_again(tmp_path, monkeypatch, workers):
    from test_worldspaces import _two_world_build

    look = plain(brightness_reference='calibrated', billboard_variants=2.0, build_atlas=True)
    real = pipeline._SharedRenders.plan.__func__
    sharing = [False]
    monkeypatch.setattr(
        pipeline._SharedRenders, 'plan', classmethod(lambda cls, *a: real(cls, *a) if sharing[0] else None)
    )
    _alone, out0 = _two_world_build(tmp_path / 'alone', monkeypatch, WORLDS, workers=workers, visual=look)
    sharing[0] = True

    def unreadable(self, path):
        self.failed += 1
        return None

    monkeypatch.setattr(pipeline._SharedRenders, 'read', unreadable)
    said: list = []
    shared, out1 = _two_world_build(
        tmp_path / 'shared', monkeypatch, WORLDS, workers=workers, visual=look, status=lambda _p, t: said.append(t)
    )
    fh = {e['worldspace']: e for e in shared.worldspaces}['DLC03FarHarbor']['timings']
    assert 'billboards_shared_renders' not in fh
    if workers > 1:
        assert fh['billboards_render_tasks'] > 0
    assert not [t for t in said if 'from the worldspaces before' in t]
    for part in ('Runtime', '_generation', '_staging/Preview'):
        a, b = _files(out0, part), _files(out1, part)
        assert a and a == b, part


def test_a_planned_build_shares_only_what_two_worldspaces_have():
    from fo4grasslod.staging import StagedAssets

    meshes = {'m1': SimpleNamespace(shader_vertex_colors=False), 'm2': SimpleNamespace(shader_vertex_colors=False)}
    worlds = {
        'A': SimpleNamespace(placements={'m1': 5}, brightness={}, densest_cells={}),
        'B': SimpleNamespace(placements={'m2': 5}, brightness={}, densest_cells={}),
        'C': SimpleNamespace(placements={'m1': 7, 'm2': 1}, brightness={}, densest_cells={}),
    }
    staged = StagedAssets(meshes, {}, {}, (), worlds=worlds)
    look = plain()
    # (worldspaces of a model each: nothing to share)
    assert pipeline._SharedRenders.plan('x', staged, ['A', 'B'], look) is None
    share = pipeline._SharedRenders.plan('x', staged, ['A', 'B', 'C'], look)
    assert share.plans == [{'m1': None}, {'m2': None}, {'m1': None, 'm2': None}]


def _bake(shapes):
    views = tuple(SimpleNamespace(shape=s) for s in shapes)
    return SimpleNamespace(views=views)


def test_mesh_statistics_count_each_model_once_and_every_lod_level():
    summary = pipeline.BuildSummary(gid_cells=2, instances=10, proxy_shapes=4, vertices=600, triangles=200)
    parts = [
        ('Commonwealth', None, {'grass\\a.nif': _bake(('triangle', 'quad')), 'grass\\b.nif': _bake(('quad',) * 2)}),
        ('DLC03FarHarbor', None, {'GRASS\\A.nif': _bake(('triangle', 'quad'))}),
    ]
    got = pipeline._totals_event(summary, parts)
    assert (got['triangle_meshes'], got['quad_meshes']) == (1, 3)  # (not 2 and 4: a once)
    assert (got['triangles'], got['vertices'], got['lod_levels']) == (200, 600, '4')
    summary.lod8 = {'cells': 1, 'instances': 3, 'proxy_shapes': 4, 'vertices': 180, 'triangles': 60}
    got = pipeline._totals_event(summary, parts)
    assert (got['triangles'], got['vertices'], got['lod_levels']) == (260, 780, '4+8')
    assert got['instances'] == 10


class _Flat:
    """The calibration's full grass or LOD: the whole view, flat, with one albedo (test_calibration._Field)."""

    def __init__(self, albedo, blade=1.0):
        self.albedo, self.blade = np.asarray(albedo), blade

    top = 40.0

    def gbuffer(self, pts, yaw, s, rows, to_cam, bounds, W, H, keep=None):
        py, px = np.nonzero(np.ones((H, W), bool))
        k = len(py)
        return {
            'py': py,
            'px': px,
            'pos': np.broadcast_to(-1e6 * np.asarray(rows[2], np.float64), (k, 3)),
            'albedo': np.broadcast_to(self.albedo, (k, 3)).copy(),
            'n': np.broadcast_to(np.array([0.0, 0.0, 1.0]), (k, 3)).copy(),
            'gloss': np.ones(k),
            'spec': np.zeros(k),
            'back': np.zeros(k),
            'wrap': np.zeros(k),
        }


def test_calibration_views_drawn_once_give_each_blade_brightness_its_gain():
    grass = (0.15, 0.17, 0.08)
    lod32 = np.asarray((0.1, 0.12, 0.05), np.float32)  # (the cards' albedo is sampled in float32)
    measured = cal.measure(_Flat(grass), _Flat(lod32))
    for blade, lod_blade in ((1.0, 1.0), (0.53, 1.0), (0.78, 0.7634), (1.4, 1.2)):
        once = cal.solve(measured, blade, lod_blade)
        again = calibrate(_Flat(grass, blade), _Flat(lod32, lod_blade))
        assert (once.gain, once.luminance, once.cover_full, once.blade_factor) == (
            again.gain,
            again.luminance,
            again.cover_full,
            again.blade_factor,
        )
    # the blade brightness is on the full grass's albedo: half of it, about half the gain
    assert cal.solve(measured, 0.5).gain == pytest.approx(0.5 * cal.solve(measured, 1.0).gain, rel=0.05)
