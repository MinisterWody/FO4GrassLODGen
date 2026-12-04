import numpy as np

from fo4grasslod.shading import (
    DEFAULT_DETAIL_STRENGTH,
    DEFAULT_LOD_GRASS_BRIGHTNESS,
    analyze_v_macro_field,
    apply_a8_diffuse,
)


def _fixture():
    h = w = 24
    yy, xx = np.mgrid[:h, :w]
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0] = np.clip(65 + xx * 5 + yy, 0, 255)
    rgba[..., 1] = np.clip(90 + xx * 3 + yy * 2, 0, 255)
    rgba[..., 2] = np.clip(45 + xx * 2 + yy, 0, 255)
    # deliberately non-binary alpha so byte preservation is meaningful
    rgba[..., 3] = np.clip((xx - 2) * 18 + (20 - yy) * 4, 0, 255)

    normal = np.empty((h, w, 3), np.uint8)
    nx = 0.45 * np.sin(xx / 2.5)
    ny = 0.40 * np.cos(yy / 3.0) + 0.12 * np.sin((xx + yy) / 2.2)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    normal[..., 0] = np.clip(np.rint((nx + 1.0) * 127.5), 0, 255).astype(np.uint8)
    normal[..., 1] = np.clip(np.rint((ny + 1.0) * 127.5), 0, 255).astype(np.uint8)
    normal[..., 2] = np.clip(np.rint((nz + 1.0) * 127.5), 0, 255).astype(np.uint8)
    return rgba, normal


def test_a8_preserves_alpha_byte_for_byte():
    rgba, normal = _fixture()
    out = apply_a8_diffuse(rgba, normal)
    assert np.array_equal(out[..., 3], rgba[..., 3])


def test_a8_detail_strength_changes_rgb_not_alpha():
    rgba, normal = _fixture()
    plain = apply_a8_diffuse(rgba, normal, detail_strength=0.0)
    detailed = apply_a8_diffuse(rgba, normal, detail_strength=1.0)
    assert not np.array_equal(plain[..., :3], detailed[..., :3])
    assert np.array_equal(plain[..., 3], detailed[..., 3])
    assert np.array_equal(detailed[..., 3], rgba[..., 3])


def test_a8_brightness_control_raises_visible_mean():
    rgba, normal = _fixture()
    low = apply_a8_diffuse(rgba, normal, brightness_percent=100.0)
    high = apply_a8_diffuse(rgba, normal, brightness_percent=120.0)
    visible = rgba[..., 3] > 0
    assert high[..., :3][visible].mean() > low[..., :3][visible].mean()
    assert np.array_equal(high[..., 3], rgba[..., 3])


def test_v_macro_field_tracks_alpha_silhouette_shape():
    rgba = np.zeros((48, 48, 4), np.uint8)
    # Wide lower crown and narrow upper crown: V should see a non-spherical global
    # field and a changing width profile.
    rgba[30:44, 5:43, 3] = 255
    rgba[18:30, 14:34, 3] = 255
    rgba[6:18, 20:28, 3] = 255
    field = analyze_v_macro_field(rgba)
    assert abs(field.silhouette_aspect - 1.0) > 0.02
    assert len(field.profile) == 48
    assert np.ptp(np.asarray(field.profile)) > 0.1


def test_selected_defaults_are_v_a8_tuning_values():
    assert DEFAULT_DETAIL_STRENGTH == 1.0
    assert DEFAULT_LOD_GRASS_BRIGHTNESS == 110.0
