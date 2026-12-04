from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

# V: O's stable azimuth-balanced field, then silhouette ellipsoid + vertical profile.
V_BASE_UP = 0.68
V_BASE_HORIZONTAL = math.sqrt(1.0 - V_BASE_UP * V_BASE_UP)
V_PROFILE_STRENGTH = 0.35
V_PROFILE_MIN = 0.2
V_PROFILE_MAX = 5.0

# A8: normal-derived signed-curvature detail plus a broader positive ridge shoulder.
A8_CURVATURE_GAIN = 0.33
A8_SHOULDER_GAIN = 0.17
A8_SHOULDER_SIGMA = 0.8
A8_CLIP_STD = 2.75
DEFAULT_DETAIL_STRENGTH = 1.0
DEFAULT_LOD_GRASS_BRIGHTNESS = 110.0
# Brightness range (%). The lower end was 50 before 0.2.9.24; it reaches 10 so that Brightness
# reference Source can come down to the legacy look (about 20-35% of the source).
BRIGHTNESS_MIN = 10.0
BRIGHTNESS_MAX = 160.0
# Brightness reference: what Brightness is a percentage of.
#   calibrated  each grass type's own match to its full grass (calibration.py, 0.2.9.84): the
#               texture is made at 100 % of the source colour, then rescale_brightness scales
#               it by Brightness x the grass type's gain
#   source      the texture's own colour before A8 (the source as rendered into the view)
#   legacy      the R-derived colour (_r_reference_multiplier), "calibrated" before 0.2.9.84;
#               the pipeline's own default (VisualSettings()), so its plain look stays the same
BRIGHTNESS_REFERENCES = ('calibrated', 'source', 'legacy')

# Test R's validated mip-0 calibration showed that the correction depends strongly on
# both source colour level and how steep the authored billboard normals are.  This small
# empirical model is the production/general-purpose continuation of R: coefficients are
# a least-squares fit over the nine independently renderer-calibrated Test-R grasses.
# The result is an sRGB multiplier and is deliberately clamped outside that calibration
# range so unusual mod textures cannot produce extreme values.
_R_COEFF = np.asarray(
    [
        [0.48483312, 0.33672107, -0.18456050],
        [0.42282594, 0.35592802, -0.15082325],
        [0.42436726, 0.35980454, -0.25020971],
    ],
    dtype=np.float32,
)
_R_K_MIN = 0.35
_R_K_MAX = 0.72


@dataclass(slots=True, frozen=True)
class MacroNormalField:
    """V's low-frequency normal-volume description for one billboard view."""

    silhouette_aspect: float = 1.0
    profile: tuple[float, ...] = (1.0,)


def _gaussian_kernel(sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-3)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _smooth_1d(values: np.ndarray, sigma: float) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.size <= 1:
        return a.copy()
    k = _gaussian_kernel(sigma)
    radius = len(k) // 2
    padded = np.pad(a, (radius, radius), mode='edge')
    return np.convolve(padded, k, mode='valid')


def _gaussian_2d(values: np.ndarray, sigma: float) -> np.ndarray:
    a = np.asarray(values, dtype=np.float32)
    if min(a.shape[:2]) <= 1:
        return a.copy()
    k = _gaussian_kernel(sigma).astype(np.float32)
    radius = len(k) // 2
    padded = np.pad(a, ((0, 0), (radius, radius)), mode='edge')
    horiz = np.empty_like(a, dtype=np.float32)
    for y in range(a.shape[0]):
        horiz[y] = np.convolve(padded[y], k, mode='valid')
    padded = np.pad(horiz, ((radius, radius), (0, 0)), mode='edge')
    out = np.empty_like(a, dtype=np.float32)
    for x in range(a.shape[1]):
        out[:, x] = np.convolve(padded[:, x], k, mode='valid')
    return out


def analyze_v_macro_field(rgba: np.ndarray) -> MacroNormalField:
    """Derive Test V's global ellipsoid + smoothed width-vs-height profile.

    V intentionally uses alpha^2 here: alpha describes the represented plant silhouette,
    and this is mesh-normal generation rather than diffuse colour processing.
    """
    src = np.asarray(rgba, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] < 4:
        raise ValueError('V macro-normal analysis needs RGBA')
    h, w = src.shape[:2]
    alpha = src[..., 3].astype(np.float64) / 255.0
    weights = alpha * alpha
    total = float(weights.sum())
    if total <= 1e-12 or w <= 1 or h <= 1:
        return MacroNormalField(1.0, tuple([1.0] * max(1, h)))

    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    center_x = float((weights * xs[None, :]).sum() / total)
    center_y = float((weights * ys[:, None]).sum() / total)
    sigma_x = math.sqrt(max(float((weights * (xs[None, :] - center_x) ** 2).sum() / total), 1e-12))
    sigma_y = math.sqrt(max(float((weights * (ys[:, None] - center_y) ** 2).sum() / total), 1e-12))
    aspect = sigma_x / sigma_y if sigma_y > 1e-8 else 1.0
    if not math.isfinite(aspect) or aspect <= 0:
        aspect = 1.0

    row_mass = weights.sum(axis=1)
    row_m2 = (weights * (xs[None, :] - center_x) ** 2).sum(axis=1)
    sigma = max(2.0, h / 8.0)
    mass_s = _smooth_1d(row_mass, sigma)
    m2_s = _smooth_1d(row_m2, sigma)
    radius = np.sqrt(np.divide(m2_s, mass_s, out=np.full_like(m2_s, sigma_x * sigma_x), where=mass_s > 1e-12))
    profile = np.divide(radius, sigma_x, out=np.ones_like(radius), where=sigma_x > 1e-8)
    profile = np.clip(profile, V_PROFILE_MIN, V_PROFILE_MAX)
    return MacroNormalField(float(aspect), tuple(float(x) for x in profile))


def _central_diff_x(a: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a, dtype=np.float32)
    if a.shape[1] <= 1:
        return out
    out[:, 1:-1] = (a[:, 2:] - a[:, :-2]) * np.float32(0.5)
    out[:, 0] = a[:, 1] - a[:, 0]
    out[:, -1] = a[:, -1] - a[:, -2]
    return out


def _central_diff_y(a: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a, dtype=np.float32)
    if a.shape[0] <= 1:
        return out
    out[1:-1, :] = (a[2:, :] - a[:-2, :]) * np.float32(0.5)
    out[0, :] = a[1, :] - a[0, :]
    out[-1, :] = a[-1, :] - a[-2, :]
    return out


def _standardized(a: np.ndarray, clip: float = A8_CLIP_STD) -> np.ndarray:
    f = np.asarray(a, dtype=np.float32)
    mean = np.float32(f.mean(dtype=np.float64))
    std = np.float32(f.std(dtype=np.float64))
    if not np.isfinite(std) or std <= 1e-7:
        return np.zeros_like(f)
    return np.clip((f - mean) / std, -float(clip), float(clip)).astype(np.float32)


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    f = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    f = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(f <= 0.0031308, f * 12.92, 1.055 * np.power(f, 1.0 / 2.4) - 0.055).astype(np.float32)


def _srgb_bytes(x: np.ndarray) -> np.ndarray:
    """``np.clip(np.floor(_linear_to_srgb(x) * 255.0 + 0.5), 0, 255).astype(np.uint8)``.
    Rust code: the Rust twin (rust.srgb_bytes), checked in check mode."""
    from . import rust

    x = np.ascontiguousarray(x, np.float32)
    return rust.twin('srgb_bytes', lambda: rust.srgb_bytes(x), lambda: rust._srgb_python(x))


_BYTE_LINEAR: list = []


def _byte_to_linear(rgb: np.ndarray) -> np.ndarray:
    """``_srgb_to_linear(rgb.astype(np.float32) / 255.0)`` of bytes, from a table of the 256
    answers made by that same call: the same numbers without a power per texel."""
    if not _BYTE_LINEAR:
        _BYTE_LINEAR.append(_srgb_to_linear(np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0))
    return _BYTE_LINEAR[0][np.asarray(rgb, np.uint8)]


def _visible_mean_rgb(rgb: np.ndarray, visible: np.ndarray) -> np.ndarray:
    if visible.any():
        return np.asarray(rgb[visible].mean(axis=0, dtype=np.float64), dtype=np.float32)
    return np.asarray(rgb.mean(axis=(0, 1), dtype=np.float64), dtype=np.float32)


def _r_reference_multiplier(rgb_srgb: np.ndarray, normal_map: np.ndarray, visible: np.ndarray) -> np.ndarray:
    mean_rgb = _visible_mean_rgb(rgb_srgb, visible)
    luminance = float(np.dot(mean_rgb, np.asarray((0.2126, 0.7152, 0.0722), dtype=np.float32)))

    n = np.asarray(normal_map, dtype=np.float32)[..., :3] / 127.5 - 1.0
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 1e-8)
    slope = np.sqrt(np.clip(n[..., 0] * n[..., 0] + n[..., 1] * n[..., 1], 0.0, 1.0))
    mean_slope = float(slope[visible].mean(dtype=np.float64)) if visible.any() else float(slope.mean(dtype=np.float64))

    features = np.asarray((1.0, luminance, mean_slope), dtype=np.float32)
    k = _R_COEFF @ features
    return np.clip(k, _R_K_MIN, _R_K_MAX).astype(np.float32)


def apply_a8_diffuse(
    rgba: np.ndarray,
    authored_normal: np.ndarray,
    *,
    detail_strength: float = DEFAULT_DETAIL_STRENGTH,
    brightness_percent: float = DEFAULT_LOD_GRASS_BRIGHTNESS,
    reference: str = 'legacy',
    occlusion: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the selected A8 normal-derived diffuse treatment; alpha is immutable.

    Local detail is derived solely from the authored/baked normal RGB. Alpha participates
    only as a binary visible-texel set for the global mean-colour target: Brightness percent
    of the R-like colour of 0.2.9.12 (``reference`` 'legacy') or of the texture's own
    mean colour before A8 ('source'), in linear light. 'calibrated' is 'source' here: the
    grass type's own factor is applied to the finished texture (rescale_brightness).

    ``occlusion`` (ao.factor, H x W, optional): what ambient occlusion multiplies each
    texel's light by. It is applied before the mean is set, so it moves light around within
    the texture and the average stays what Brightness says.
    """
    src = np.asarray(rgba, dtype=np.uint8)
    normal = np.asarray(authored_normal, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 4 or normal.shape[:2] != src.shape[:2] or normal.shape[2] < 3:
        raise ValueError('A8 needs same-size RGBA diffuse and RGB normal maps')
    strength = float(detail_strength)
    brightness = float(brightness_percent)
    if not 0.0 <= strength <= 3.0:
        raise ValueError(f'detail strength must be between 0.0 and 3.0, got {strength}')
    if not BRIGHTNESS_MIN <= brightness <= BRIGHTNESS_MAX:
        raise ValueError(f'Brightness must be between {BRIGHTNESS_MIN:g}% and {BRIGHTNESS_MAX:g}%, got {brightness}')
    if reference not in BRIGHTNESS_REFERENCES:
        raise ValueError(f'unknown brightness reference: {reference!r}')

    rgb_srgb = src[..., :3].astype(np.float32) / 255.0
    rgb_linear = _byte_to_linear(src[..., :3])
    visible = src[..., 3] > 0

    n = normal[..., :3].astype(np.float32) / 127.5 - 1.0
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 1e-8)
    n[length[..., 0] <= 1e-8] = (0.0, 0.0, 1.0)

    curvature = _central_diff_x(n[..., 0]) + _central_diff_y(n[..., 1])
    cz = _standardized(curvature)
    positive = np.maximum(curvature, 0.0)
    shoulder = _standardized(_gaussian_2d(positive, A8_SHOULDER_SIGMA))
    detail = strength * (A8_CURVATURE_GAIN * cz + A8_SHOULDER_GAIN * np.maximum(shoulder, 0.0))
    out_linear = np.clip(rgb_linear * np.exp(detail[..., None]), 0.0, 1.0)
    if occlusion is not None:
        out_linear = out_linear * np.asarray(occlusion, np.float32)[..., None]

    # R-like colour/brightness target, with the user brightness as a simple percentage
    # around R (100 = R; selected A8 test = 110).
    if reference in ('source', 'calibrated'):
        reference_linear = rgb_linear
    else:
        k = _r_reference_multiplier(rgb_srgb, normal, visible)
        reference_linear = _srgb_to_linear(np.clip(rgb_srgb * k[None, None, :], 0.0, 1.0))
    target_mean = _visible_mean_rgb(reference_linear, visible) * np.float32(brightness / 100.0)
    target_mean = np.clip(target_mean, 0.0, 1.0)

    # Preserve A8's spatial detail while making the final mean colour deterministic.
    if visible.any():
        # the visible texels gathered once, in their order, so each round's mean is
        # the same sum as _visible_mean_rgb's without gathering them again; every texel gets
        # the same multiplications and clips as before, in place.
        # Rust code: the Rust twin of the rounds (rust.a8_rounds), checked in check mode.
        out_linear = np.ascontiguousarray(out_linear, np.float32)
        shown, hidden = out_linear[visible], out_linear[~visible]
        from . import rust

        def in_rust():
            s, h = shown.copy(), hidden.copy()
            rust.a8_rounds(s, h, target_mean, 12)
            return s, h

        shown, hidden = rust.twin('a8_rounds', in_rust, lambda: _a8_rounds(shown, hidden, target_mean, 12))
        out_linear[visible] = shown
        out_linear[~visible] = hidden
    else:
        for _ in range(12):
            current = _visible_mean_rgb(out_linear, visible)
            scale = np.divide(target_mean, current, out=np.ones(3, np.float32), where=current > 1e-8)
            out_linear = np.clip(out_linear * scale[None, None, :], 0.0, 1.0)

    out = src.copy()
    out[..., :3] = _srgb_bytes(out_linear)
    # Deliberately no assignment to out[..., 3]: source alpha stays byte-identical.
    return out


def rescale_brightness(rgba: np.ndarray, factor) -> np.ndarray:
    """A finished texture (RGBA bytes) with its visible texels' mean colour, in linear light,
    times ``factor`` (one for all channels, or per channel); alpha unchanged. The same rounds as
    apply_a8_diffuse: texels that reach 1 are made up for by the others (Brightness reference
    Calibrated, 0.2.9.84)."""
    src = np.asarray(rgba, np.uint8)
    visible = src[..., 3] > 0
    out = src.copy()
    if not visible.any():
        return out
    lin = np.ascontiguousarray(_byte_to_linear(src[..., :3]), np.float32)
    shown, hidden = lin[visible], lin[~visible]
    f = np.broadcast_to(np.asarray(factor, np.float64), (3,))
    target = np.clip(np.asarray(shown.mean(axis=0, dtype=np.float64) * f, np.float32), 0.0, 1.0)
    from . import rust

    def in_rust():
        a, b = shown.copy(), hidden.copy()
        rust.a8_rounds(a, b, target, 12)
        return a, b

    shown, hidden = rust.twin('a8_rounds', in_rust, lambda: _a8_rounds(shown, hidden, target, 12))
    lin[visible] = shown
    lin[~visible] = hidden
    out[..., :3] = _srgb_bytes(lin)
    return out


def _a8_rounds(shown: np.ndarray, hidden: np.ndarray, target_mean: np.ndarray, rounds: int):
    """apply_a8_diffuse's brightness rounds on the visible texels (n x 3, the order
    ``out_linear[visible]`` gives) and the others: copies, as numpy does them."""
    shown, hidden = shown.copy(), hidden.copy()
    for _ in range(rounds):
        current = np.asarray(shown.mean(axis=0, dtype=np.float64), dtype=np.float32)
        scale = np.divide(target_mean, current, out=np.ones(3, np.float32), where=current > 1e-8)
        for part in (shown, hidden):
            np.multiply(part, scale[None, :], out=part)
            np.clip(part, 0.0, 1.0, out=part)
    return shown, hidden


# Specular strength: sky reflection on LOD cards is far more coherent than on
# real blades (one near-uniform normal per card region), so the source smooth/spec map is
# reduced toward matte and kept only where the authored normal map shows blade ridges.
SPEC_MATTE_FLOOR = 0.10  # share of specular kept away from ridges
SPEC_GLOSS_THRESHOLD = 0.30  # FO4 composite: reflection grows with sqrt(gloss - 0.3)
SPEC_GLOSS_RANGE = 0.12  # gloss above the threshold allowed on full ridges
SPEC_RIDGE_LOW = 0.10  # A8 detail value where the ridge mask starts
SPEC_RIDGE_HIGH = 0.60  # ... and where it is full


def specular_ridge_mask(authored_normal: np.ndarray) -> np.ndarray:
    """0..1 blade-ridge mask from the same curvature + ridge-shoulder signal as A8."""
    n = np.asarray(authored_normal, dtype=np.uint8)[..., :3].astype(np.float32) / 127.5 - 1.0
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 1e-8)
    n[length[..., 0] <= 1e-8] = (0.0, 0.0, 1.0)
    curvature = _central_diff_x(n[..., 0]) + _central_diff_y(n[..., 1])
    cz = _standardized(curvature)
    shoulder = _standardized(_gaussian_2d(np.maximum(curvature, 0.0), A8_SHOULDER_SIGMA))
    detail = A8_CURVATURE_GAIN * cz + A8_SHOULDER_GAIN * np.maximum(shoulder, 0.0)
    return np.clip((detail - SPEC_RIDGE_LOW) / (SPEC_RIDGE_HIGH - SPEC_RIDGE_LOW), 0.0, 1.0).astype(np.float32)


def spread_mask(mask: np.ndarray, spread: float) -> np.ndarray:
    """The ridge mask widened by Specular coverage (0..1): 0 ridges only, 1 the whole card."""
    s = min(max(float(spread), 0.0), 1.0)
    if s <= 0.0:
        return mask
    return (mask + np.float32(s) * (np.float32(1.0) - mask)).astype(np.float32)


def game_gloss_fold(material) -> tuple[float, float]:
    """(specular, gloss) factors that take a smooth/spec map with the material's specular
    multiplier and smoothness folded in once to what the game uses for the real grass.

    Seen in captured frames: for a material with wetness values the game's G-buffer
    shader multiplies smoothness and the specular multiplier by themselves when it is dry. The
    LOD shader has no wetness values and uses its map as written, so the second multiplication
    has to be in the map (Gloss matching)."""
    spec = max(0.0, float(material.specular_multiplier)) if float(material.wetness_spec_scale) >= 0.0 else 1.0
    gloss = max(0.0, float(material.smoothness)) if float(material.wetness_spec_power_scale) >= 0.0 else 1.0
    return spec, gloss


def apply_lod_specular(
    specular: np.ndarray,
    authored_normal: np.ndarray,
    percent: float,
    spread: float = 0.0,
    gloss_range: float = SPEC_GLOSS_RANGE,
    fold: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Matte-biased smooth/spec map: R (specular) scaled by strength and the ridge mask,
    G (gloss) capped just above the reflection threshold on ridges and at it elsewhere.

    ``spread`` (Specular coverage, 0..1) widens the mask toward the whole card; ``gloss_range``
    (Gloss limit) is how far above the threshold gloss may rise where the mask is full.
    At strength 1, spread 1 and range 0.7 the map is the source's (the cap reaches 1).
    ``fold`` (:func:`game_gloss_fold`) multiplies the source's R and G first."""
    spec = np.asarray(specular, dtype=np.uint8)
    out = spec.copy()
    strength = min(max(float(percent), 0.0), 100.0) / 100.0
    if strength <= 0.0:
        out[..., :2] = 0
        return out
    m = spread_mask(specular_ridge_mask(authored_normal), spread)
    src_r = spec[..., 0].astype(np.float32)
    src_g = spec[..., 1].astype(np.float32)
    if tuple(fold) != (1.0, 1.0):
        src_r = np.minimum(src_r * np.float32(fold[0]), 255.0)
        src_g = np.minimum(src_g * np.float32(fold[1]), 255.0)
    r = src_r * strength * (SPEC_MATTE_FLOOR + (1.0 - SPEC_MATTE_FLOOR) * m)
    cap = 255.0 * (SPEC_GLOSS_THRESHOLD + float(gloss_range) * m * strength)
    g = np.minimum(src_g, cap)
    out[..., 0] = np.clip(np.floor(r + 0.5), 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(np.floor(g + 0.5), 0, 255).astype(np.uint8)
    return out


def middle_profile(width: int, crossing: tuple[float, float], width_percent: float) -> np.ndarray:
    """Weight of Core darkening per texel column: 1 on the arms' crossing, falling (smoothstep)
    to 0 at ``width_percent`` of the tuft's half-width from it. ``crossing``: (column of the
    crossing, half the tuft's width), both in texels (crossing_columns)."""
    centre, half = float(crossing[0]), max(float(crossing[1]), 1e-6)
    reach = max(float(width_percent), 1.0) / 100.0
    r = np.abs(np.arange(int(width), dtype=np.float32) + 0.5 - np.float32(centre)) / np.float32(half)
    x = np.clip(1.0 - r / np.float32(reach), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def crossing_columns(mapping) -> tuple[float, float]:
    """(column of the arms' crossing, half the tuft's width) in a render's texels: the middle of
    the view (the crossed planes stand on the mesh bounds' centre, geometry._plane_vertices),
    through its TextureMapping."""
    return 0.5 * float(mapping.scale_u) - float(mapping.offset_u), 0.5 * float(mapping.scale_u)


def apply_tint_and_darkening(
    rgba: np.ndarray,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    darkening_percent: float = 0.0,
    height_percent: float = 40.0,
    middle_percent: float = 0.0,
    middle_width: float = 30.0,
    crossing: tuple[float, float] | None = None,
) -> np.ndarray:
    """Colour tint and fake ground shadow on the finished diffuse; alpha is immutable.

    Works in linear light after A8's brightness calibration, so both are real adjustments
    on top of it. The darkening ramps from ``darkening_percent`` at the lowest visible row
    of the billboard to nothing at ``height_percent`` of the visible height (smoothstep).

    Core darkening darkens by ``middle_percent`` on the arms' crossing, over the
    whole height, to nothing at ``middle_width`` % of the tuft's half-width from it
    (middle_profile): the real tuft's core is darker than its outer blades. ``crossing`` comes
    from crossing_columns; without it the middle of the visible columns is taken.
    """
    src = np.asarray(rgba, dtype=np.uint8)
    t = np.asarray(tint, dtype=np.float32)
    dark = min(max(float(darkening_percent), 0.0), 100.0) / 100.0
    mid = min(max(float(middle_percent), 0.0), 100.0) / 100.0
    if np.allclose(t, 1.0) and dark <= 0.0 and mid <= 0.0:
        return src.copy()
    lin = _byte_to_linear(src[..., :3]) * t[None, None, :]
    if dark > 0.0:
        rows = np.flatnonzero((src[..., 3] > 0).any(axis=1))
        if rows.size:
            top, bottom = int(rows[0]), int(rows[-1])
            span = max(bottom - top + 1, 1)
            reach = max(float(height_percent), 1.0) / 100.0
            above_base = (bottom - np.arange(src.shape[0], dtype=np.float32)) / span  # 0 at base
            x = np.clip(1.0 - above_base / reach, 0.0, 1.0)
            ramp = x * x * (3.0 - 2.0 * x)
            lin = lin * (1.0 - dark * ramp)[:, None, None]
    if mid > 0.0:
        if crossing is None:
            cols = np.flatnonzero((src[..., 3] > 0).any(axis=0))
            crossing = (
                ((cols[0] + cols[-1] + 1) * 0.5, (cols[-1] - cols[0] + 1) * 0.5)
                if cols.size
                else (src.shape[1] * 0.5, src.shape[1] * 0.5)
            )
        lin = lin * (1.0 - mid * middle_profile(src.shape[1], crossing, middle_width))[None, :, None]
    out = src.copy()
    out[..., :3] = _srgb_bytes(np.clip(lin, 0.0, 1.0))
    return out
