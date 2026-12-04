"""Ambient occlusion bake: how much sky each point of a grass model sees, baked
into the texture's colour with the average kept where Brightness puts it."""

import numpy as np
import pytest

from fo4grasslod import ao, shading, viewerdata, visual
from fo4grasslod.billboard import rasterize_material_maps
from fo4grasslod.variants import rotate_mesh
from fo4grasslod.visual import VisualSettings

from test_pipeline_bake import MATERIAL, MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
from test_texture_look import _build, _same, _staged, compressed  # noqa: F401  (fixture)


def test_sky_directions_cover_the_upper_half_evenly():
    d = ao.sky_directions()
    assert d.shape == (ao.DIRECTIONS, 3) and np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert (d[:, 2] > 0).all() and abs(d[:, 2].mean() - 0.5) < 0.01  # even in solid angle
    assert np.abs(d[:, :2].mean(axis=0)).max() < 0.05  # no side favoured


def _occluder(tmp_path):
    staged = _stage(tmp_path / 'stage')
    mesh, mat = staged.meshes[MODEL], staged.resolved_materials[MATERIAL]
    return mesh, mat, ao.occluder(mesh, mat, tmp_path / 'stage')


def test_openness_of_a_crossed_card(tmp_path):
    mesh, mat, occ = _occluder(tmp_path)
    # The test tuft: two crossed upright cards, 100 x 40 x 50, grass widest at the bottom.
    top = occ.openness(np.array([[0.0, 0.0, 49.0], [20.0, 0.0, 49.0]]))
    assert (top > 0.95).all()  # nothing above the tips
    # Low down beside the crossing the other card and this one's own width hide part of the sky.
    low = occ.openness(np.array([[2.0, 3.0, 4.0], [-2.0, -3.0, 4.0]]))
    assert (low < 0.8).all() and (low > 0.2).all()
    # Far outside the model: open.
    assert occ.openness(np.array([[400.0, 0.0, 10.0]]))[0] == 1.0
    # A point on a card is not hidden by its own card.
    assert occ.openness(np.array([[30.0, 0.0, 30.0]]))[0] > 0.6
    # The depth renders are kept beside the staged files and read back.
    files = list((tmp_path / 'stage' / ao.CACHE_DIR).glob('*.npy'))
    assert len(files) == 1
    ao._MEMORY.clear()
    again = ao.occluder(mesh, mat, tmp_path / 'stage')
    assert np.array_equal(again.depth, occ.depth) and len(list((tmp_path / 'stage' / ao.CACHE_DIR).iterdir())) == 1


def test_a_variation_reads_the_models_occluder(tmp_path):
    mesh, mat, occ = _occluder(tmp_path)
    rng = np.random.default_rng(2)
    pts = rng.uniform((-45, -18, 1), (45, 18, 48), (200, 3))
    turned = rotate_mesh(mesh, 37.0)
    a = np.radians(37.0)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.allclose(turned.vertices, mesh.vertices @ r.T, atol=1e-4)
    assert np.array_equal(ao.TurnedOccluder(occ, 37.0).openness(pts @ r.T), occ.openness(pts))


def test_the_render_reports_openness_and_stays_the_same_render(tmp_path):
    mesh, mat, occ = _occluder(tmp_path)
    plain = rasterize_material_maps(mesh, mat, tmp_path / 'stage', 256, view_axis='Y')
    extra = {}
    with_ao = rasterize_material_maps(mesh, mat, tmp_path / 'stage', 256, view_axis='Y', occluder=occ, extra=extra)
    for a, b in zip(plain[:3], with_ao[:3]):
        assert np.array_equal(a, b)
    amb, seen = extra['ao'], plain[0][..., 3] > 0
    assert amb.shape == (256, 256) and (amb[~seen] == 255).all()
    rows = np.flatnonzero(seen.any(axis=1))
    third = (rows[-1] - rows[0]) // 3
    upper = amb[rows[0] : rows[0] + third][seen[rows[0] : rows[0] + third]].mean()
    lower = amb[rows[-1] - third : rows[-1]][seen[rows[-1] - third : rows[-1]]].mean()
    assert upper > lower + 5  # the foot sees less sky than the tips


def test_factor():
    m = np.array([[255, 128, 0]], np.uint8)
    assert ao.factor(m, 0.0) is None and ao.factor(None, 1.0) is None
    assert np.allclose(ao.factor(m, 1.0), [[1.0, 128 / 255, 0.0]])
    assert np.allclose(ao.factor(m, 0.5), [[1.0, 0.5 + 64 / 255, 0.5]])


def _linear(x):
    return shading._srgb_to_linear(np.asarray(x, np.float32) / 255.0)


def test_a_build_with_ambient_occlusion(tmp_path, compressed):  # noqa: F811
    staged = _staged(tmp_path / 'stage')
    off = VisualSettings(billboard_variants=2.0)
    _build(tmp_path, 'off', staged, off)
    plain = {k: v for k, v in compressed.items()}
    compressed.clear()
    on = VisualSettings(billboard_variants=2.0, ambient_occlusion=80.0)
    _build(tmp_path, 'on', staged, on, viewer=False)
    assert set(compressed) == set(plain)
    for name, levels in compressed.items():
        a, b = plain[name][0], levels[0]
        assert np.array_equal(a[..., 3], b[..., 3])  # the same grass, the same cards
        seen = a[..., 3] > 0
        assert not np.array_equal(a[..., :3], b[..., :3])
        # Brightness still sets the average colour (per render; both renders share the texture) ...
        assert np.allclose(_linear(b[..., :3])[seen].mean(0), _linear(a[..., :3])[seen].mean(0), rtol=0.03)
        # ... while the foot gets darker and the tips lighter.
        rows = np.flatnonzero(seen.any(axis=1))
        third = max(1, (rows[-1] - rows[0]) // 3)
        top, foot = slice(rows[0], rows[0] + third), slice(rows[-1] - third + 1, rows[-1] + 1)

        def mean(img, part, seen=seen):
            return _linear(img[part][..., :3])[seen[part]].mean()

        assert mean(b, foot) < mean(a, foot) and mean(b, top) > mean(a, top)
        # The preview makes this texture from the build without AO: it has the bake either way.
        again = viewerdata.rebake_diffuse(tmp_path / 'off' / 'pv', name, viewerdata.TextureLook(ambient_occlusion=80.0))
        _same(again, levels)
    with np.load(viewerdata.look_path(tmp_path / 'off' / 'pv', next(iter(plain)))) as src:
        assert src['occlusion'].shape == src['alpha'].shape and src['occlusion'].min() < 250


def test_settings():
    assert VisualSettings().ambient_occlusion == 0.0
    assert visual.from_mapping({'ambient_occlusion': '45'}, strict=True).ambient_occlusion == 45.0
    with pytest.raises(ValueError):
        visual.from_mapping({'ambient_occlusion': 120}, strict=True)
    assert viewerdata.look(VisualSettings(ambient_occlusion=30.0))['ambient_occlusion'] == 30.0
    assert '--ambient-occlusion' in visual.cli_arguments(VisualSettings())
