"""The passes of Fallout 4's lighting after the light pass, and the whole of it for one surface
(``shade``): the reference the lit 3D preview's shader (LIT_FS in app.js, test_viewer_lit_browser.py)
and the captured frames (test_gamelight.py) are held against. The light pass and the rest of what
the build uses are ``fo4grasslod.gamelight``, whose names this module also gives.
"""

from __future__ import annotations

import base64

import numpy as np

from fo4grasslod.gamelight import *  # noqa: F403  (the light pass and what the build uses)
from fo4grasslod.gamelight import ambient, lighting_occlusion, load_lighting, sat, sun_pass  # noqa: F401

LUMA = np.array([0.2125, 0.7154, 0.0721])  # the tone map's own weights
HABLE_WHITE = 11.2


def lut_values() -> np.ndarray:
    """The grading table of lighting.json as (16, 16, 16, 3) floats in 0..1."""
    data = load_lighting()
    n = int(data['lut']['size'])
    raw = np.frombuffer(base64.b64decode(data['lut']['rgb']), np.uint8)
    if raw.size != n * n * n * 3:
        raise ValueError('lighting.json: grading table has the wrong size')
    return raw.reshape(n, n, n, 3).astype(np.float64) / 255.0


def gloss_spec_factors(smoothness, specular_multiplier, wet_spec_power_scale=-1.0, wet_spec_scale=-1.0):
    """What the G-buffer shader multiplies the smooth/spec map's G and R by, in dry weather.

    With wetness values in the material (every material that inherits a ``*_wet`` template has
    them) the shader computes ``value * mix(value, wet value, wetness)``: the value squared when
    it is dry. LOD shaders written by xLODGen carry -1 (no wetness) and use the value itself."""
    g = smoothness * (smoothness if wet_spec_power_scale >= 0.0 else 1.0)
    s = specular_multiplier * (specular_multiplier if wet_spec_scale >= 0.0 else 1.0)
    return g, s


def composite(albedo, diffuse_light, specular_light, occlusion=1.0):
    """Light buffers to colour, with the ambient occlusion pass's factor on all of it."""
    o = np.asarray(occlusion, np.float64)
    o = o[..., None] if o.ndim else o
    return (np.asarray(albedo, np.float64) * diffuse_light + specular_light) * o


def fog_factors(fog: dict, distance: float) -> dict:
    """The parts of the fog pass that depend only on how far the surface is and how high it lies."""
    d = float(distance)
    td_raw = d * fog['distance'][0] - fog['distance'][1]
    td = min(max(td_raw, 0.0), 1.0)
    h = fog['ground_height']
    hx = min(max(h * fog['height'][0] - fog['height'][2], 0.0), 1.0)
    hy = min(max(h * fog['height'][1] - fog['height'][3], 0.0), 1.0)
    hf = hx + td * (hy - hx)
    cap = fog['cap']
    if td_raw > 0.75:
        cap = min(max((td - 0.75) * 4.0 * (1.0 - fog['cap']) + fog['cap'], 0.0), 1.0)
    near = td * 66.6666717529296875 if td_raw < 0.015 else 1.0
    f = min(cap, td ** fog['power'] if td > 0.0 else 0.0)
    hs = (1.0 - hf) + hf * fog['height_scale']
    low = np.asarray(fog['near_low']) + f * (np.asarray(fog['far_low']) - np.asarray(fog['near_low']))
    high = np.asarray(fog['near_high']) + f * (np.asarray(fog['far_high']) - np.asarray(fog['near_high']))
    return {
        'colour': low + hf * (high - low),
        'amount': hs * f * near,
        # Thin fog takes some of the surface's own brightness.
        'thin': bool(hs * f < fog['cap']),
    }


def apply_fog(colour, lit, view_to_surface, L, fog: dict, factors: dict):
    """Blend the fog over ``colour``. ``lit``: albedo times diffuse light (no highlight, no
    occlusion); ``view_to_surface``: unit vectors from the camera."""
    c = np.asarray(factors['colour'], np.float64)
    g = np.maximum((np.asarray(view_to_surface, np.float64) * L).sum(-1), 0.0) ** fog['glare_power'] * fog['glare']
    c = c + g[..., None] * (np.asarray(fog['glare_colour']) - c)
    if factors['thin']:
        lum = np.asarray(lit, np.float64).mean(-1)[..., None]
        c = c + lum * (lum - c)
    return colour + factors['amount'] * (c - colour)


def haze(haze_: dict, distance: float, cos_view_sun):
    """Light the air adds between the camera and the surface (the game's volumetric light),
    as measured in the captured frame."""
    c = np.clip(np.asarray(cos_view_sun, np.float64), haze_['cos_range'][0], haze_['cos_range'][1])
    p = haze_['phase'][0] + haze_['phase'][1] * c + haze_['phase'][2] * c * c
    k = 1.0 - np.exp(-float(distance) / haze_['scale_distance'])
    return (p * k)[..., None] * np.asarray(haze_['tint'])


def hable(x, toe):
    return (x * (0.15 * x + 0.05) + 0.2 * toe) / (x * (0.15 * x + 0.5) + 0.06) - toe / 0.3


def exposure(tone: dict) -> float:
    e = tone['key'] / (tone['adapted_luminance'] + 0.001)
    return float(min(max(e, tone['min_exposure']), tone['max_exposure']))


def tone_map(colour, tone: dict):
    x = np.asarray(colour, np.float64) * exposure(tone)
    c = hable(2.0 * x, tone['toe']) / hable(HABLE_WHITE, tone['toe'])
    lum = (c @ LUMA)[..., None]
    c = lum + tone['saturation'] * (c - lum)
    c = c + tone['tint_amount'] * (lum * np.asarray(tone['tint']) - c)
    a = tone['adapted_luminance']
    return tone['contrast'] * (tone['brightness'] * c - a) + a


def sample_lut(lut, c):
    """Trilinear lookup. ``lut``: (n, n, n, 3) indexed blue, green, red; ``c`` in 0..1."""
    lut = np.asarray(lut, np.float64)
    n = lut.shape[0]
    p = sat(np.asarray(c, np.float64)) * (n - 1)
    i0 = np.clip(np.floor(p).astype(int), 0, n - 2)
    f = p - i0
    out = 0.0
    for db in (0, 1):
        for dg in (0, 1):
            for dr in (0, 1):
                w = (
                    (f[..., 0] if dr else 1 - f[..., 0])
                    * (f[..., 1] if dg else 1 - f[..., 1])
                    * (f[..., 2] if db else 1 - f[..., 2])
                )
                out = out + w[..., None] * lut[i0[..., 2] + db, i0[..., 1] + dg, i0[..., 0] + dr]
    return out


def grade(colour, lut):
    """Gamma 1 / 2.2, then the game's colour lookup table. The result is the screen's colour (0..1)."""
    return sample_lut(lut, np.maximum(np.asarray(colour, np.float64), 0.0) ** (1.0 / 2.2))


def shade(albedo, backlight, n, V, gloss, spec, wrap, L, lighting: dict, lut, distance, occlusion=None, shadow=1.0):
    """One surface from material to screen colour, lit by a captured lighting (an entry of
    ``load_lighting()['presets']``) and seen from ``distance`` game units. Vectors in world space.
    ``L``: the sun's direction, the preset's own unless the sun is moved."""
    albedo = np.asarray(albedo, np.float64)
    V = np.asarray(V, np.float64)
    L = np.asarray(L, np.float64)
    light, spec_light = sun_pass(
        albedo, backlight, n, V, gloss, spec, wrap, L, lighting['sun']['colour'], lighting['ambient'], shadow
    )
    ao = lighting_occlusion(distance) if occlusion is None else occlusion
    c = composite(albedo, light, spec_light, ao)
    c = apply_fog(c, albedo * light, -V, L, lighting['fog'], fog_factors(lighting['fog'], distance))
    c = c + haze(lighting['haze'], distance, (-V * L).sum(-1))
    return grade(tone_map(c, lighting['tone']), lut)
