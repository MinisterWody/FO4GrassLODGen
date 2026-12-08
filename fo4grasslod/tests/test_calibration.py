"""Brightness reference Calibrated: every grass type's gain matched to its full grass, grass to grass,
looking toward the sun (calibration.py), the parts of the full grass and the LOD as the
game draws them, and a build with it (which keeps the settings it is given)."""

from dataclasses import replace

import math

import numpy as np
import pytest

from fo4grasslod import calibration as cal
from fo4grasslod import dds, gamelight as gl, nif_proxy, shading, viewerdata
from fo4grasslod.geometry import CellProxyGeometry, ProxyShape
from fo4grasslod.materials import MaterialRecord
from fo4grasslod.pipeline import bake_runtime_textures, calibration_lines
from fo4grasslod.source_nif import read_source_mesh

from test_pipeline_bake import MODEL, small_view_raster  # noqa: F401  (autouse fixture)
from test_texture_look import _look, _same, _staged, compressed  # noqa: F401  (fixture)
import plain_look


def calibrate(full, lod, *, lod_density=cal.LOD_DENSITY):
    """The calibration of one grass type as the build runs it: measure, then solve."""
    return cal.solve(cal.measure(full, lod, lod_density=lod_density), full.blade, lod.blade)


def _linear(x):
    return shading._srgb_to_linear(np.asarray(x, np.float32) / 255.0)


# ---------------------------------------------------------------- the parts


def test_blade_factor():
    hist = np.zeros(64)
    hist[-1] = 10
    assert cal.blade_factor(hist, True) == pytest.approx((63.5 / 64) ** 2.2)
    hist[31] = 10  # half of them at about 0.5
    assert cal.blade_factor(hist, True) == pytest.approx(((63.5 / 64) ** 2.2 + (31.5 / 64) ** 2.2) / 2)
    # without the shader's vertex colours, or without a histogram, the game does not darken it
    assert cal.blade_factor(hist, False) == 1.0
    assert cal.blade_factor(None, True) == 1.0
    assert cal.blade_factor(np.zeros(64), True) == 1.0


def test_lod_material():
    mat = MaterialRecord(
        'm', 'bgsm', '', 'd.dds', 0.0, 0.0, 1.0, 1.0, 1.0, True, 128, True, False, False, backlight_power=0.4
    )
    plain = cal.lod_material(plain_look.plain(lod_specular=50.0), mat)
    # without Light wrap: the build's own LOD shader and its smooth/spec maps
    assert (plain['spec_factor'], plain['gloss_factor'], plain['shared_gloss']) == (1.0, 1.0, None)
    assert plain['cutoff'] == plain_look.plain().alpha_threshold and plain['wrap'] == 0.0
    wrapped = plain_look.plain(light_wrap=100.0, game_gloss=True, backlight_reference='material')
    got = cal.lod_material(wrapped, mat)
    # Light wrap: xLODGen keeps the proxies' shader with specular colour 0 and smoothness 80, and
    # every card samples the one shared smooth/spec map
    assert (got['spec_factor'], got['gloss_factor']) == (0.0, cal.PASSTHRU_GLOSS)
    assert got['shared_gloss'] == pytest.approx(1 / 255.0)
    assert got['backlight'] == pytest.approx(float(gl.stored_backlight(0.4)), abs=1e-3)


def test_rescale_brightness():
    rng = np.random.default_rng(5)
    rgba = np.zeros((40, 50, 4), np.uint8)
    rgba[..., :3] = rng.integers(20, 230, (40, 50, 3))
    rgba[5:, 3:47, 3] = rng.integers(1, 256, (35, 44))
    seen = rgba[..., 3] > 0
    src = _linear(rgba[..., :3])[seen].mean(0)
    for factor in (0.45, 1.0, 1.6):
        out = shading.rescale_brightness(rgba, factor)
        assert np.array_equal(out[..., 3], rgba[..., 3])
        got = _linear(out[..., :3])[seen].mean(0)
        assert np.allclose(got, src * factor, rtol=0.01, atol=0.002)
    # per channel; nothing visible: unchanged
    out = shading.rescale_brightness(rgba, (0.5, 1.0, 1.0))
    got = _linear(out[..., :3])[seen].mean(0)
    assert np.allclose(got, src * (0.5, 1.0, 1.0), rtol=0.01, atol=0.002)
    clear = rgba.copy()
    clear[..., 3] = 0
    assert np.array_equal(shading.rescale_brightness(clear, 2.0), clear)


def test_the_full_grass_alpha_test_is_its_materials():
    # the game's grass alpha test: alpha above the BGSM's AlphaTestRef, whatever the NIF says (the
    # game captures: dried grass long 71 and beach grass 97 of 255, their NIFs 128)
    class Mesh:
        nif_alpha_threshold = 128

    tested = MaterialRecord('m', 'bgsm', '', 'd.dds', 0.0, 0.0, 1.0, 1.0, 1.0, True, 70, True, False, False)
    assert cal.full_grass_alpha_threshold(Mesh(), tested) == 71
    # without an alpha test, as the billboard bake takes it (the NIF's)
    plain = replace(tested, alpha_test=False)
    assert cal.full_grass_alpha_threshold(Mesh(), plain) == 128


def test_the_game_picks_the_mip_level():
    # D3D11's anisotropic filter: the texel steps along the screen's axes, up to 16 probes along the
    # longer one; a 100 x 100 unit card with a 1024 texture
    P = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 0.0, 100.0], [0.0, 0.0, 100.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    rows = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    bounds = ((-10.0, 110.0), (-10.0, 110.0))
    pixel = 2.0  # game units across a screen pixel

    def level(points, W=120):
        return cal._levels_for(points, tris, UV, rows, bounds, W, W, 1024, 1024, pixel)

    square = np.log2(1024 / 100 * pixel)
    # seen square on, however many pixels the patch is drawn with
    for W in (60, 240):
        assert np.allclose(level(P, W), square)
    # squeezed 4 x along the screen's height: 4 probes keep it as sharp
    flat = P * np.array([1.0, 1.0, 0.25])
    assert np.allclose(level(flat), square)
    # 32 x: at most 16 probes, one level blurrier
    flatter = P * np.array([1.0, 1.0, 1.0 / 32])
    assert np.allclose(level(flatter), square + 1.0)
    # the screen pixel at the two distances, with the samplers' bias
    assert cal.FULL_GRASS_PIXEL == pytest.approx(cal.PIXEL_ANGLE * 4000.0 * 2.0**-1.3)
    assert cal.FULL_GRASS_PIXEL == pytest.approx(0.710, abs=0.001)
    assert cal.LOD_PIXEL == pytest.approx(cal.PIXEL_ANGLE * 10000.0)


def test_colour_is_filtered_in_linear_light():
    # black and white texels: half way between them is half the light, not half the bytes
    tex = np.zeros((1, 2, 4), np.uint8)
    tex[0, 1, :3] = 255
    tex[..., 3] = 255
    chain = cal.Chain(levels=[tex])
    uv = np.array([[0.5, 0.5]])
    assert chain.sample_linear_rgb(uv, np.zeros(1))[0] == pytest.approx([0.5, 0.5, 0.5], abs=1e-3)
    assert chain.sample(uv, np.zeros(1), slice(0, 3))[0] == pytest.approx([127.5, 127.5, 127.5], abs=0.01)
    # alpha and the other channels as stored
    assert chain.sample(uv, np.zeros(1), slice(3, 4))[0, 0] == pytest.approx(255.0)


def test_the_wind_bends_the_grass():
    # a blade from the root (weight 0) up (the vanilla grass's 0.39): as the grass vertex shader
    # bends it, along the wind, by (gust x (Ex.y - Ex.x) / 2 + Ex.x) x weight^2 / 2
    grass = cal.FullGrass.__new__(cal.FullGrass)
    grass.P = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    grass.weights = np.array([0.0, 100 / 255])
    grass.wind = cal.wind()
    pts = np.zeros((3, 2))
    d = grass.bent(pts)
    (wx, wy), ex0, ex1 = cal.wind()
    phase = np.random.default_rng(cal.WIND_SEED).uniform(0, 2 * np.pi, 3)
    sweep = (cal._gust(phase) * (ex1 - ex0) / 2 + ex0) * (100 / 255) ** 2 / 2
    assert np.allclose(d[0::2], 0.0)  # the roots stay
    assert np.allclose(d[1::2], np.stack([wx * sweep, wy * sweep, np.zeros(3)], 1))
    assert 9.0 < np.linalg.norm(d[1]) < 12.0  # (the game captures' wind: 9 to 11.5 units)
    grass.wind = None  # still air
    assert grass.bent(pts) is None


def _proxy_shape(colors):
    v = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 10]], np.float32)
    return ProxyShape(
        MODEL,
        r'textures\terrain\commonwealth\objects\a.dds',
        0,
        v,
        np.zeros((3, 2), np.float32),
        np.tile([0, 1, 0], (3, 1)).astype(np.float32),
        np.tile([1, 0, 0], (3, 1)).astype(np.float32),
        np.tile([0, 0, -1], (3, 1)).astype(np.float32),
        np.array([[0, 1, 2]], np.uint16),
        3,
        'y',
        'triangle',
        True,
        colors,
    )


def test_the_wind_weights_are_the_vertex_colours_alpha(tmp_path):
    p = tmp_path / 'source.nif'
    colours = np.full((3, 4), 255, np.uint8)
    colours[:, 3] = (0, 100, 255)
    p.write_bytes(nif_proxy.build_proxy_nif(CellProxyGeometry(0, 0, [_proxy_shape(colours)]))[0])
    assert np.allclose(read_source_mesh(p).wind_weights, [0.0, 100 / 255, 1.0])
    # no colours: the grass does not move
    p.write_bytes(nif_proxy.build_proxy_nif(CellProxyGeometry(0, 0, [_proxy_shape(None)]))[0])
    assert read_source_mesh(p).wind_weights is None


def test_the_lod_is_sampled_through_the_levels_the_build_writes():
    rng = np.random.default_rng(3)
    rgba = rng.integers(0, 256, (16, 8, 4)).astype(np.uint8)
    normal = rng.integers(0, 256, (16, 8, 3)).astype(np.uint8)
    plane = cal.Plane(*(np.zeros((3, 3)) for _ in range(5)), np.zeros((1, 3), np.int64), rgba, normal)
    lod = cal.LodCards([plane], {'cutoff': 96})
    ((d, n),) = lod.chains()
    want = dds.mip_chain(rgba, threshold=96)
    assert len(d.levels) == len(want) and all(np.array_equal(a, b) for a, b in zip(d.levels, want))
    assert n is not None and len(n.levels) == len(want)
    assert lod.pixel == cal.LOD_PIXEL


def test_the_views_look_toward_the_sun_with_the_wind_across():
    (wx, wy), _ex0, _ex1 = cal.wind()
    lean = np.degrees(np.arctan2(wx, wy))
    got = cal.views()
    assert len(got) == 2 * len(cal.VIEWS) * len(cal.FRAME) and 0.0 in cal.FRAME
    assert sorted({(f, lod) for f, lod, _c, _s in got}) == sorted(cal.VIEWS)
    sides = set()
    rays = {}
    for _full, _lod, camera_az, sun_az in got:
        # the sun is across the wind on one side or the other
        across = (sun_az - lean + 180.0) % 360.0 - 180.0
        assert abs(across) == pytest.approx(cal.CROSSWIND)
        sides.add(np.sign(across))
        # and the camera looks back at the patch along each ray of the middle of the screen
        heading = (camera_az + 180.0) % 360.0
        rays.setdefault(sun_az, []).append(round((heading - sun_az + 180.0) % 360.0 - 180.0, 6))
    assert sides == {-1.0, 1.0}  # the wind from either side
    for found in rays.values():
        assert sorted(found) == sorted(list(cal.FRAME) * len(cal.VIEWS))  # with the sun straight ahead too


def test_the_distances_and_views_keep_the_camera_heights():
    # the near full grass at 4,000 units and the LOD where it begins in game, 10,000
    assert (cal.FULL_GRASS_DISTANCE, cal.LOD_DISTANCE) == (4000.0, 10000.0)
    assert cal.CAMERA_HEIGHTS == pytest.approx((1834.4, 3464.1), abs=0.1)
    assert len(cal.VIEWS) == len(cal.CAMERA_HEIGHTS)
    for (full, lod), h in zip(cal.VIEWS, cal.CAMERA_HEIGHTS, strict=True):
        # one camera: the full grass and the LOD below it, each at its distance
        assert math.tan(math.radians(full)) * cal.FULL_GRASS_DISTANCE == pytest.approx(h)
        assert math.tan(math.radians(lod)) * cal.LOD_DISTANCE == pytest.approx(h)


def _view_size(rows, top):
    bounds = cal._bounds(rows, top)
    W = cal.WIDTH
    return bounds, W, max(8, int(round(W * (bounds[1][1] - bounds[1][0]) / (bounds[0][1] - bounds[0][0]))))


def test_the_window_is_sampled():
    # More grass pixels in the window than are lit: the sample is drawn from the window's own pixels
    # and spread over it (not the first pixels of the whole view: the far edge of the patch)
    field = _Field([0.2, 0.2, 0.2], 1.0)
    pts, yaw, s = cal.placements()
    elev, _lod, cam, _sun = cal.views()[0]
    g, idx, _to_cam, cover = cal._view(field, pts, yaw, s, elev, cam, field.top)
    rows, _ = cal.camera(elev, cam)
    bounds, W, H = _view_size(rows, field.top)
    _t, win = cal._window(rows, bounds, W, H)
    assert win.sum() > cal.MAX_PIXELS and cover == pytest.approx(1.0)
    assert len(idx) == cal.MAX_PIXELS == len(np.unique(idx))
    assert win[g['py'][idx], g['px'][idx]].all()
    used, window_rows = g['py'][idx], np.flatnonzero(win.any(1))
    assert used.min() <= window_rows[0] + 2 and used.max() >= window_rows[-1] - 2


def test_only_the_window_is_drawn_and_drawn_the_same():
    rng = np.random.default_rng(5)
    n = 400
    P = rng.uniform(-200.0, 200.0, (3 * n, 3))
    P[:, 2] = rng.uniform(0.0, 60.0, 3 * n)
    tris = np.arange(3 * n).reshape(n, 3)
    rows, _ = cal.camera(20.0, 30.0)
    bounds = cal._bounds(rows, 60.0)
    W, H = 160, 90
    keep = np.zeros((H, W), bool)
    keep[20:70, 30:120] = True
    keep[25, 10] = True  # (a lone pixel too)

    def alpha(tid, w0, w1):  # some fragments fail the test
        return (tid % 3 != 0) | (w0 > 0.3)

    for fn in (None, alpha):
        whole_t, whole_w = cal._raster(P, tris, rows, bounds, W, H, fn)
        assert (whole_t[keep] >= 0).any() and (whole_t[~keep] >= 0).any()
        for chunk in (1_500_000, 3_000):
            part_t, part_w = cal._raster(P, tris, rows, bounds, W, H, fn, chunk=chunk, keep=keep)
            assert np.array_equal(part_t[keep], whole_t[keep])
            assert np.array_equal(part_w[keep], whole_w[keep])
            assert (part_t[~keep] == -1).all()
    nothing, _w = cal._raster(P, tris, rows, bounds, W, H, keep=np.zeros((H, W), bool))
    assert (nothing == -1).all()


class _Field:
    """A stand-in for FullGrass and LodCards: ``cover`` of the pixels, every k-th, lying flat
    with one albedo and a material whose light does not depend on where it is seen from (gloss 1:
    no Oren-Nayar or back-scatter terms; no specular), so the full grass's view and the LOD's light
    it alike."""

    def __init__(self, albedo, cover, blade=1.0):
        self.albedo, self.cover, self.blade = np.asarray(albedo, np.float64), float(cover), blade

    @property
    def top(self):
        return 40.0

    def gbuffer(self, pts, yaw, s, rows, to_cam, bounds, W, H, keep=None):
        # (draws the whole view whatever ``keep`` asks: only the window's pixels may be used)
        py, px = np.nonzero(np.ones((H, W), bool))
        keep = (np.arange(len(py)) * self.cover) % 1.0 + self.cover >= 1.0 - 1e-9
        py, px = py[keep], px[keep]
        k = len(py)
        return {
            'py': py,
            'px': px,
            'pos': np.broadcast_to(-1e6 * np.asarray(rows[2], np.float64), (k, 3)),  # in front of the ground
            'albedo': np.broadcast_to(self.albedo, (k, 3)).copy(),
            'n': np.broadcast_to(np.array([0.0, 0.0, 1.0]), (k, 3)).copy(),
            'gloss': np.ones(k),
            'spec': np.zeros(k),
            'back': np.zeros(k),
            'wrap': np.zeros(k),
        }


def test_calibrate_matches_the_light_given_off():
    # the same pixels: half the albedo needs twice the gain; the nearer full grass is the more
    # occluded (the game's ambient occlusion at the two distances)
    ao = cal.occlusion_ratio()
    assert ao == pytest.approx(gl.lighting_occlusion(4000.0) / gl.lighting_occlusion(10000.0))
    assert 0.7 < ao < 0.8
    got = calibrate(_Field((0.2, 0.25, 0.1), 1.0), _Field((0.1, 0.125, 0.05), 1.0))
    assert got.gain == pytest.approx(2.0 * ao, rel=1e-4) and got.note == ''
    assert got.cover_full == pytest.approx(1.0) and got.cover_lod == pytest.approx(1.0)
    assert set(got.to_dict()) == {
        'gain',
        'percent_of_source',
        'blade_factor',
        'cover_full',
        'cover_lod',
        'seconds',
        'note',
    }
    assert got.luminance['full'] == pytest.approx(got.luminance['lod'] * 2.0 * ao, rel=1e-6)
    again = calibrate(_Field((0.2, 0.25, 0.1), 1.0), _Field((0.1, 0.125, 0.05), 1.0))
    assert again.gain == got.gain  # (the same for the same input)


def test_grass_is_matched_to_grass():
    grass = (0.15, 0.17, 0.08)
    ao = cal.occlusion_ratio()
    # The full grass covers half the window, its LOD all of it: what shows between the blades is
    # not compared, so the same grass needs no gain but the occlusion's
    got = calibrate(_Field(grass, 0.5), _Field(grass, 1.0))
    assert got.cover_full == pytest.approx(0.5, abs=0.01) and got.cover_lod == pytest.approx(1.0)
    assert got.gain == pytest.approx(ao, rel=1e-4)
    half = calibrate(_Field(grass, 0.5), _Field(np.multiply(grass, 0.5), 1.0))
    assert half.gain == pytest.approx(2.0 * ao, rel=1e-4)


def test_what_cannot_be_matched():
    grass = (0.15, 0.17, 0.08)
    assert calibrate(_Field(grass, 0.0), _Field(grass, 1.0)).to_dict()['note'] == 'no usable view'
    dim = calibrate(_Field(grass, 1.0), _Field((1e-4, 1e-4, 1e-4), 1.0))
    assert (dim.gain, dim.note) == (cal.GAIN_RANGE[1], 'above the highest gain tried')
    bright = calibrate(_Field((1e-4, 1e-4, 1e-4), 1.0), _Field(grass, 1.0))
    assert (bright.gain, bright.note) == (cal.GAIN_RANGE[0], 'below the lowest gain tried')


# ---------------------------------------------------------------- a build


def test_a_calibrated_build(tmp_path, compressed):  # noqa: F811
    staged = _staged(tmp_path / 'stage')
    look = plain_look.plain(billboard_variants=2.0, brightness_reference='calibrated')
    # the source colour at the same settings: Calibrated colour keeps the ones it is given
    bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'src' / 'rt',
        workers=1,
        quality='high',
        visual=replace(look, brightness_reference='source'),
        detail_strength=1.0,
        lod_grass_brightness=100.0,
        viewer_root=tmp_path / 'src' / 'pv',
    )
    source = {k: v for k, v in compressed.items()}
    compressed.clear()
    _cards, results = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'cal' / 'rt',
        workers=1,
        quality='high',
        visual=look,
        detail_strength=1.0,
        lod_grass_brightness=80.0,
        viewer_root=tmp_path / 'cal' / 'pv',
    )
    got = results[MODEL].calibration
    assert got is not None and got['gain'] > 0.05 and got['blade_factor'] == 1.0 and 'ground' not in got
    assert got['note'] == ''
    assert set(compressed) == set(source)
    for name, levels in compressed.items():
        mine, theirs = levels[0], source[name][0]
        # the cards and their alpha are those of the source colour; the colour is 80 % x the gain
        assert np.array_equal(mine[..., 3], theirs[..., 3])
        seen = theirs[..., 3] > 0
        ratio = _linear(mine[..., :3])[seen].mean(0) / _linear(theirs[..., :3])[seen].mean(0)
        assert np.allclose(ratio, 0.8 * got['gain'], rtol=0.03)
        # the preview makes it again as the build did
        again = viewerdata.rebake_diffuse(
            tmp_path / 'cal' / 'pv', name, replace(_look(look, 1.0, 80.0), brightness_reference='calibrated')
        )
        _same(again, levels)
    lines = calibration_lines([{'model': MODEL, 'calibration': got}], 80.0)
    assert lines[0].startswith('Calibrated brightness (1 grass types, Brightness 80 %)')
    assert f"{0.8 * got['percent_of_source']:.0f} % of the source colour, blade factor 1.00" in lines[1]
    # without Calibrated there is nothing to say
    assert calibration_lines([{'model': MODEL, 'calibration': None}], 100.0) == []


def test_a_grass_type_that_cannot_be_calibrated_keeps_its_source_colour(tmp_path, monkeypatch, compressed):  # noqa: F811
    import fo4grasslod.pipeline as pipeline

    def broken(job, row0, *args):
        raise ValueError('no grass here')

    monkeypatch.setattr(pipeline, '_calibrated_gain', broken)
    staged = _staged(tmp_path / 'stage')
    look = plain_look.plain(brightness_reference='calibrated')
    _cards, results = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high', visual=look, lod_grass_brightness=100.0
    )
    got = results[MODEL].calibration
    assert got['gain'] == 1.0 and got['note'] == 'not calibrated (ValueError: no grass here); the source colour'
    assert (
        '(not calibrated (ValueError: no grass here); the source colour)'
        in calibration_lines([{'model': MODEL, 'calibration': got}], 100.0)[1]
    )


def _bake(tmp_path, name, staged, look, detail):
    _cards, results = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / name / 'rt',
        workers=1,
        quality='high',
        visual=look,
        detail_strength=detail,
        lod_grass_brightness=100.0,
    )
    return results[MODEL].calibration


def test_the_calibration_measures_the_lod_the_settings_make(tmp_path, compressed):  # noqa: F811
    # Calibrated colour keeps the light settings given: the LOD they make is
    # what it matches, so other settings give another gain
    staged = _staged(tmp_path / 'stage')
    look = plain_look.plain(billboard_variants=2.0, brightness_reference='calibrated', backlight=100.0)
    bright = _bake(tmp_path, 'bright', staged, look, 1.0)
    dim = _bake(tmp_path, 'dim', staged, replace(look, backlight=10.0), 1.0)
    assert bright['note'] == dim['note'] == ''
    assert bright['gain'] != dim['gain']


def test_lod_density_does_not_change_the_calibration(tmp_path, compressed):  # noqa: F811
    # LOD density is a performance setting: the brightness does not follow it
    staged = _staged(tmp_path / 'stage')
    look = plain_look.plain(billboard_variants=2.0, brightness_reference='calibrated')
    dense = _bake(tmp_path, 'dense', staged, replace(look, lod_density=100.0), 0.0)
    sparse = _bake(tmp_path, 'sparse', staged, replace(look, lod_density=40.0), 0.0)
    assert dense['gain'] == sparse['gain'] and dense['cover_lod'] == sparse['cover_lod']


def test_a_calibrated_build_keeps_the_settings_given(tmp_path, monkeypatch):
    import json

    from test_live_panels import _full_build

    told = []
    look = plain_look.plain(brightness_reference='calibrated', light_wrap=0.0, terrain_brightness=20.0)
    summary, _events = _full_build(
        tmp_path / 'cal',
        monkeypatch,
        visual=look,
        detail_strength=0.5,
        status=lambda _phase, message: told.append(message),
    )
    assert summary.visual == look.to_dict() and summary.detail_strength == 0.5
    assert not any(t.startswith('Calibrated colour sets') for t in told)
    saved = json.loads((tmp_path / 'cal' / 'out' / 'build_summary.json').read_text())
    assert 'calibrated_settings' not in saved and saved['detail_strength'] == 0.5


def test_gains_are_worked_out_while_the_workers_are_free(tmp_path):
    """With Build atlas and several workers the gains are worked out from the first renders on
    (pipeline._SpareCalibrations) and the last stage takes them: the same files and gains as
    working every one out there."""
    from fo4grasslod import pipeline
    from test_atlas import _two_models

    staged = _two_models(tmp_path / 'stage')
    look = plain_look.plain(billboard_variants=2.0, brightness_reference='calibrated', build_atlas=True)
    taken = []

    class Early(pipeline._SpareCalibrations):
        def close(self):
            with self.cond:  # (every gain handed out before the last stage)
                while self.todo:
                    self.cond.wait(0.05)
            super().close()

        def take(self, model):
            got = super().take(model)
            taken.append(got is not None)
            return got

    class Late(pipeline._SpareCalibrations):
        def __init__(self, pool, tasks, *args):
            super().__init__(pool, [], *args)

    out = {}
    for name, spare in (('early', Early), ('late', Late)):
        old = pipeline._SpareCalibrations
        pipeline._SpareCalibrations = spare
        try:
            timings: dict = {}
            _cards, results = bake_runtime_textures(
                staged,
                tmp_path / 'stage',
                tmp_path / name / 'rt',
                workers=2,
                quality='high',
                visual=look,
                lod_grass_brightness=100.0,
                preview_root=tmp_path / name / 'pv',
                timings=timings,
            )
        finally:
            pipeline._SpareCalibrations = old
        gains = {m: {k: v for k, v in b.calibration.items() if k != 'seconds'} for m, b in sorted(results.items())}
        files = {p.relative_to(tmp_path / name): p.read_bytes() for p in (tmp_path / name).rglob('*') if p.is_file()}
        out[name] = gains, files, timings
    assert len(taken) == 2 and all(taken)
    assert out['early'][0] == out['late'][0] and len(out['early'][0]) == 2
    assert all(g['note'] == '' for g in out['early'][0].values())
    assert out['early'][1].keys() == out['late'][1].keys() and out['early'][1] == out['late'][1]
    for _gains, _files, timings in out.values():
        assert timings['calibrate_tasks'] == 2.0  # (counted where they were worked out)
