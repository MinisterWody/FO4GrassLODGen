"""Settings exposed that were fixed values before: Alpha boost, Brightness reference,
Contour tilt, Specular coverage and Gloss limit. At their defaults a build is unchanged."""

import argparse
import math

import numpy as np
import pytest

from fo4grasslod import dds, shading, viewerdata, visual
from fo4grasslod.geometry import REFERENCE_ANCHOR_OFFSET, GrassGroup, _card_planes, _cards_for_instances
from fo4grasslod.visual import DEFAULT_CONTOUR_TILT, VisualSettings

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
from test_texture_look import _build, _same, _staged, compressed  # noqa: F401  (fixture)


# ---------------------------------------------------------------- Alpha boost


def test_boost_curve():
    a = np.arange(256, dtype=np.uint8)
    # 100%: the four-layer response the reduction has always used, to the bit.
    old = np.clip(np.floor((1.0 - np.power(1.0 - a.astype(np.float32) / 255.0, 4.0)) * 255.0 + 0.5), 0, 255)
    assert np.array_equal(dds.boost_alpha(a, 1.0), old.astype(np.uint8))
    assert np.array_equal(dds.boost_alpha(a, 0.0), a)  # 0%: no boost
    half = dds.boost_alpha(a, 0.5).astype(int)
    assert (half >= a).all() and (half <= old).all() and (np.diff(half) >= 0).all()
    # Where a texel starts to show at the cutoff of 128: half grass without boost, about 16% at 100%.
    assert int(np.argmax(dds.boost_alpha(a, 0.0) >= 128)) == 128
    assert int(np.argmax(dds.boost_alpha(a, 1.0) >= 128)) == 41
    # Zero stays zero and anything above it stays above it (the visible texels do not change).
    for b in (0.0, 0.3, 1.0):
        out = dds.boost_alpha(a, b)
        assert out[0] == 0 and (out[1:] > 0).all()


def test_no_boost_covers_what_the_render_covers():
    rng = np.random.default_rng(3)
    hi = np.zeros((512, 512, 4), np.uint8)
    hi[..., :3] = 90
    blades = rng.random((512, 512)) < 0.18
    hi[..., 3] = np.where(blades, 255, 0)
    render = (hi[..., 3] >= 128).mean()
    cover = {}
    for b in (0.0, 0.5, 1.0):
        out = dds.resolve_fant_keep_coverage_x4_any(hi, 61, 47, boost=b)
        cover[b] = (out[..., 3] >= 128).mean()
    assert abs(cover[0.0] - render) < 0.02
    assert cover[0.0] < cover[0.5] < cover[1.0] and cover[1.0] > 2 * render


def test_a_build_with_less_boost(tmp_path, compressed):  # noqa: F811
    staged = _staged(tmp_path / 'stage')
    full = VisualSettings(billboard_variants=2.0)
    full_events = _build(tmp_path, 'full', staged, full)
    a = {k: v for k, v in compressed.items()}
    compressed.clear()
    none = VisualSettings(billboard_variants=2.0, alpha_boost=0.0)
    events = _build(tmp_path, 'none', staged, none)
    assert set(compressed) == set(a)
    for name in a:
        lo, hi = compressed[name][0], a[name][0]
        assert (lo[..., 3] >= 128).sum() < (hi[..., 3] >= 128).sum()
        # Colour is the same where both have grass (brightness is measured on visible texels).
        both = (lo[..., 3] > 0) & (hi[..., 3] > 0)
        assert both.any()

    # The cards are fitted to the new alpha: smaller than with the full boost.
    def areas(evs):
        out = {}
        for e in evs:
            if e['type'] == 'mesh':
                p = np.asarray(e['texture_uv'], float) * (e['width'], e['height'])
                out[e['file']] = 0.5 * abs(
                    np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))
                )
        return out

    small, large = areas(events), areas(full_events)
    assert set(small) == set(large) and sum(small.values()) < sum(large.values())
    # The preview makes the build's texture again from the saved alpha before the boost.
    for name, levels in compressed.items():
        again = viewerdata.rebake_diffuse(
            tmp_path / 'none' / 'pv', name, viewerdata.TextureLook(alpha_cutoff=128, alpha_boost=0.0)
        )
        _same(again, levels)


# ---------------------------------------------------------------- Brightness reference


def _linear(x):
    return shading._srgb_to_linear(np.asarray(x, np.float32) / 255.0)


def test_source_reference_keeps_the_textures_own_colour():
    rng = np.random.default_rng(5)
    rgba = np.zeros((32, 48, 4), np.uint8)
    rgba[..., :3] = rng.integers(40, 200, (32, 48, 3))
    rgba[..., 0] //= 2  # a green-ish grass
    rgba[6:, 4:44, 3] = 255
    normal = np.empty((32, 48, 3), np.uint8)
    normal[...] = (128, 128, 255)
    normal[..., 0] = rng.integers(90, 166, (32, 48))
    seen = rgba[..., 3] > 0
    src = _linear(rgba[..., :3])[seen].mean(0)
    for pct in (10.0, 60.0, 100.0):
        out = shading.apply_a8_diffuse(rgba, normal, detail_strength=1.0, brightness_percent=pct, reference='source')
        got = _linear(out[..., :3])[seen].mean(0)
        assert np.allclose(got, src * pct / 100.0, rtol=0.02, atol=0.002)
        assert np.array_equal(out[..., 3], rgba[..., 3])
    # Legacy (the pipeline's own default; Calibrated before 0.2.9.84) is darker than the source
    # and darkens blue the most.
    cal = _linear(shading.apply_a8_diffuse(rgba, normal, brightness_percent=100.0)[..., :3])[seen].mean(0)
    assert (cal < src).all() and cal[2] / src[2] < cal[0] / src[0]
    assert np.array_equal(
        shading.apply_a8_diffuse(rgba, normal), shading.apply_a8_diffuse(rgba, normal, reference='legacy')
    )
    # Calibrated makes the texture at the source colour (the grass type's gain comes after)
    assert np.array_equal(
        shading.apply_a8_diffuse(rgba, normal, reference='source'),
        shading.apply_a8_diffuse(rgba, normal, reference='calibrated'),
    )
    with pytest.raises(ValueError):
        shading.apply_a8_diffuse(rgba, normal, reference='sun')
    with pytest.raises(ValueError):
        shading.apply_a8_diffuse(rgba, normal, brightness_percent=9.0)


def test_brightness_reference_in_a_build_and_in_the_preview(tmp_path, compressed):  # noqa: F811
    staged = _staged(tmp_path / 'stage')
    _build(tmp_path, 'a', staged, VisualSettings(billboard_variants=2.0))
    built = {k: v for k, v in compressed.items()}
    compressed.clear()
    look = VisualSettings(billboard_variants=2.0, brightness_reference='source')
    _build(tmp_path, 'b', staged, look, brightness=30.0, viewer=False)
    for name, levels in compressed.items():
        assert not np.array_equal(levels[0][..., :3], built[name][0][..., :3])
        assert np.array_equal(levels[0][..., 3], built[name][0][..., 3])
        again = viewerdata.rebake_diffuse(
            tmp_path / 'a' / 'pv', name, viewerdata.TextureLook(brightness=30.0, brightness_reference='source')
        )
        _same(again, levels)


# ---------------------------------------------------------------- Contour tilt


def _frame(card, key, *up):
    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:2] = REFERENCE_ANCHOR_OFFSET
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    group = GrassGroup(MODEL, 0, 0.0, False, True, False, inst)
    return _cards_for_instances(group, inst, card, key, None, 0.0, True, *up)


def test_contour_tilt(tmp_path):
    assert DEFAULT_CONTOUR_TILT == 47.2 and VisualSettings().contour_up == shading.V_BASE_UP
    assert visual.contour_up(30.0) == pytest.approx(math.cos(math.radians(30.0)))
    from fo4grasslod.pipeline import bake_runtime_textures

    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high')
    card = cards[MODEL]
    up = np.array([0.0, 0.0, 1.0])
    for plane in _card_planes(card):
        # The default tilt is the frame the bake has always made, to the bit.
        legacy, default = _frame(card, plane.key), _frame(card, plane.key, visual.contour_up(DEFAULT_CONTOUR_TILT))
        assert default[3].tobytes() == legacy[3].tobytes() and default[4].tobytes() == legacy[4].tobytes()
        tilt = []
        for deg in (0.0, 20.0, 47.2, 70.0, 85.0):
            b = _frame(card, plane.key, visual.contour_up(deg))[4]
            tilt.append(np.degrees(np.arccos(np.clip(-b @ up, -1, 1))).max())
        assert tilt[0] < 0.5  # every corner straight up
        assert all(x < y for x, y in zip(tilt, tilt[1:]))  # more tilt, more lean at the edges


# ---------------------------------------------------------------- Specular coverage and gloss


def test_specular_spread_and_gloss():
    rng = np.random.default_rng(8)
    spec = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    normal = rng.integers(70, 190, (40, 40, 3), dtype=np.uint8)
    normal[..., 2] = 230
    base = shading.apply_lod_specular(spec, normal, 60.0)
    assert np.array_equal(shading.apply_lod_specular(spec, normal, 60.0, 0.0, shading.SPEC_GLOSS_RANGE), base)
    # Full strength, whole card, no cap: the source map as it is.
    raw = shading.apply_lod_specular(spec, normal, 100.0, 1.0, 0.7)
    assert np.array_equal(raw[..., :2], spec[..., :2])
    # Spread: specular off the ridges rises; ridges keep theirs.
    mask = shading.specular_ridge_mask(normal)
    wide = shading.apply_lod_specular(spec, normal, 60.0, 0.5)
    off = mask < 0.05
    assert off.any() and (wide[..., 0][off] >= base[..., 0][off]).all()
    assert wide[..., 0][off].astype(int).sum() > 2 * base[..., 0][off].astype(int).sum()
    # Gloss: the cap moves; 0 keeps every texel at the reflection threshold (76.5 of 255, stored
    # as 77: 0.302, as it always was) or below.
    flat = shading.apply_lod_specular(spec, normal, 100.0, 1.0, 0.0)
    assert flat[..., 1].max() == 77
    high = shading.apply_lod_specular(spec, normal, 100.0, 1.0, 0.4)
    assert high[..., 1].max() == 179 and high[..., 1].max() > flat[..., 1].max()  # 255 * 0.70, rounded up
    # 0% Specular strength is still all zero.
    assert not shading.apply_lod_specular(spec, normal, 0.0, 1.0, 0.7)[..., :2].any()


# ---------------------------------------------------------------- settings


def test_settings():
    v = VisualSettings()
    assert (v.alpha_boost, v.brightness_reference, v.contour_tilt, v.specular_spread, v.specular_gloss) == (
        100.0,
        'legacy',
        47.2,
        0.0,
        0.12,
    )
    got = visual.from_mapping(
        {
            'alpha_boost': '35',
            'brightness_reference': 'Source',
            'contour_tilt': '30.25',
            'specular_spread': 40,
            'specular_gloss': '0.7',
        },
        strict=True,
    )
    assert (got.boost, got.brightness_reference, got.contour_tilt, got.spread, got.specular_gloss) == (
        0.35,
        'source',
        30.2,
        0.4,
        0.7,
    )
    for bad in (
        {'alpha_boost': 101},
        {'brightness_reference': 'sun'},
        {'contour_tilt': 90},
        {'specular_spread': -1},
        {'specular_gloss': 0.8},
    ):
        with pytest.raises(ValueError):
            visual.from_mapping(bad, strict=True)
    # (saved settings that cannot be read fall back to the shipped defaults)
    assert visual.from_mapping({'alpha_boost': 'x', 'specular_gloss': 2}, strict=False) == visual.shipped()
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    args = ap.parse_args(
        ['--alpha-boost', '0', '--brightness-reference', 'source', '--contour-tilt', '60', '--specular-gloss', '0.3']
    )
    got = visual.from_args(args)
    assert (got.alpha_boost, got.brightness_reference, got.contour_tilt, got.specular_gloss) == (
        0.0,
        'source',
        60.0,
        0.3,
    )
    assert visual.from_args(ap.parse_args([str(x) for x in visual.cli_arguments(got)])) == got
    look = viewerdata.look(got)
    assert (look['alpha_boost'], look['brightness_reference'], look['contour_tilt']) == (0.0, 'source', 60.0)
    assert look['contour']['default_tilt'] == 47.2 and look['specular_gloss'] == 0.3
