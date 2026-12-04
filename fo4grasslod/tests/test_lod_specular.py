"""Matte-biased Specular strength: ridge mask from the authored normal map."""

from __future__ import annotations

import numpy as np

from fo4grasslod import shading


def ridged_normal(h=48, w=48):
    """Blades: a cylinder-like ridge every 8 px across, flat elsewhere."""
    x = np.arange(w)
    phase = (x % 8) / 7.0 * 2 - 1
    nx = np.where((x // 8) % 2 == 0, 0.7 * phase, 0.0)
    n = np.zeros((h, w, 3), np.float32)
    n[..., 0] = nx[None, :]
    n[..., 2] = np.sqrt(1 - n[..., 0] ** 2)
    return np.clip(np.floor((n + 1) * 127.5 + 0.5), 0, 255).astype(np.uint8)


def test_zero_strength_is_fully_matte():
    spec = np.full((48, 48, 3), 200, np.uint8)
    out = shading.apply_lod_specular(spec, ridged_normal(), 0.0)
    assert out[..., :2].max() == 0 and np.array_equal(out[..., 2], spec[..., 2])


def test_gloss_stays_below_threshold_off_ridges_and_specular_is_matte_biased():
    spec = np.full((48, 48, 3), 200, np.uint8)
    n = ridged_normal()
    m = shading.specular_ridge_mask(n)
    assert m.min() == 0.0 and m.max() > 0.5
    out = shading.apply_lod_specular(spec, n, 35.0).astype(np.float32)
    thr = 255 * shading.SPEC_GLOSS_THRESHOLD
    flat = m == 0
    assert out[..., 1][flat].max() <= thr + 0.5
    assert out[..., 1].max() <= 255 * (shading.SPEC_GLOSS_THRESHOLD + shading.SPEC_GLOSS_RANGE) + 0.5
    assert out[..., 0].max() <= 200 * 0.35 + 0.5
    assert out[..., 0][flat].max() <= 200 * 0.35 * shading.SPEC_MATTE_FLOOR + 0.5
    assert out[..., 0][m > 0.9].mean() > 3 * out[..., 0][flat].mean()


def test_gloss_never_increases():
    spec = np.zeros((48, 48, 3), np.uint8)
    spec[..., 1] = 40
    out = shading.apply_lod_specular(spec, ridged_normal(), 100.0)
    assert out[..., 1].max() <= 40
