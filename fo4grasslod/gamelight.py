"""Fallout 4's lighting of an opaque surface, from the G-buffer to the screen.

Read from the shaders the game ran in frames captured with the GrassLODCapture plugin (Fallout 4
1.11.240; entries of ``Shaders011.fxp`` in brackets) and checked pixel by pixel against the buffers
of those frames (``tests/test_gamelight.py``):

* sun and ambient light                      [3185]  ``sun_pass``
* light buffers times albedo                 [3418]  ``composite``
* ambient occlusion on the result            [3493]  (the reflection part is zero for grass and LOD)
* distance fog                               [3532]  ``fog_factors`` / ``apply_fog``
* tone map                                   [3700]  ``tone_map``
* colour grading                             [3648]  ``grade``

Two steps of a frame are not shader maths that can be repeated here, and are measured from the
captures instead (``data/lighting.json``): the ambient occlusion pass (HBAO+), as its mean on
grass by distance, and the volumetric light (god rays), as light added by distance and by the
angle between the view and the sun.

The lit 3D preview's shader (``LIT_FS`` in ``webui_static/app.js``) is this module in GLSL.
Colours are linear until ``grade``, whose result is what the screen shows.

The build uses only what the preview needs from here. ``shade`` (a surface from material to
screen), ``sun_direction``, ``srgb_to_linear``, ``stored_backlight``, ``stored_wrap`` and
``gloss_spec_factors`` are kept as the reference the tests hold the preview's shader and the
captured frames against.
"""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

LIGHTING_FILE = Path(__file__).resolve().parent / 'data' / 'lighting.json'
LUMA = np.array([0.2125, 0.7154, 0.0721])  # the tone map's own weights
HABLE_WHITE = 11.2
SUN_SPEC_MAX = 15.0
NV_FLOOR = 1e-4


def sat(x):
    return np.clip(x, 0.0, 1.0)


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.0) + 0.055) / 1.055) ** 2.4)


def quantise(value, levels=255.0):
    """What an 8-bit G-buffer channel keeps of a value in 0..1."""
    return np.floor(sat(np.asarray(value, np.float64)) * levels + 0.5) / levels


def stored_backlight(power):
    """Backlight power as the G-buffer holds it: the alpha of the albedo target (8 bits, at most 1)."""
    return quantise(power)


def stored_wrap(rolloff):
    """Subsurface rolloff as the light pass reads it back (stored as rolloff / 100 in 8 bits)."""
    return quantise(np.asarray(rolloff, np.float64) * 0.01) * 100.0


def gloss_spec_factors(smoothness, specular_multiplier, wet_spec_power_scale=-1.0, wet_spec_scale=-1.0):
    """What the G-buffer shader multiplies the smooth/spec map's G and R by, in dry weather.

    With wetness values in the material (every material that inherits a ``*_wet`` template has
    them) the shader computes ``value * mix(value, wet value, wetness)``: the value squared when
    it is dry. LOD shaders written by xLODGen carry -1 (no wetness) and use the value itself."""
    g = smoothness * (smoothness if wet_spec_power_scale >= 0.0 else 1.0)
    s = specular_multiplier * (specular_multiplier if wet_spec_scale >= 0.0 else 1.0)
    return g, s


def ambient(rows, v):
    """Directional ambient light: ``(rows . (v, 1)) ^ 2.2``; rows 3 x 4, in the space of ``v``."""
    rows = np.asarray(rows, np.float64)
    a = np.asarray(v, np.float64) @ rows[:, :3].T + rows[:, 3]
    return np.maximum(a, 0.0) ** 2.2


def sun_pass(albedo, backlight, n, V, gloss, spec, wrap, L, sun, amb_rows, shadow=1.0):
    """The game's sun-and-ambient pass for dry weather.

    ``albedo`` linear rgb; ``backlight`` the albedo target's alpha; ``n``, ``V`` (to the camera),
    ``L`` (to the sun) unit vectors in one space, the space of ``amb_rows``; ``gloss`` and ``spec``
    the two material channels; ``wrap`` the subsurface rolloff as stored. Returns the diffuse and
    the specular light buffer; the diffuse one is the light itself (the engine stores a third of
    it and multiplies by three when it uses it)."""
    albedo = np.asarray(albedo, np.float64)
    n, V, L = (np.asarray(x, np.float64) for x in (n, V, L))
    sun = np.asarray(sun, np.float64)
    gloss = np.asarray(gloss, np.float64)
    spec = np.asarray(spec, np.float64)
    wrap = np.asarray(wrap, np.float64)
    backlight = np.asarray(backlight, np.float64)
    NV = (n * V).sum(-1)
    NL = (n * L).sum(-1)
    sNV, sNL = sat(NV), sat(NL)
    VL = (V * L).sum(-1)
    amb = ambient(amb_rows, n)
    # Ambient light mirrored at the surface.
    R = 2.0 * NV[..., None] * n - V
    amb_spec = (spec * 0.25 * (1.0 - sNV) ** (3.0 - gloss))[..., None] * ambient(amb_rows, R)
    # Oren-Nayar.
    sig = 1.0 - gloss
    s2 = sig * sig
    A = 1.0 - 0.5 * s2 / (s2 + 0.57)
    B = 0.45 * s2 / (s2 + 0.09)
    cphi = np.maximum(((V - n * NV[..., None]) * (L - n * NL[..., None])).sum(-1), 0.0)
    ss = np.sqrt(sat((1.0 - NV * NV) * (1.0 - NL * NL)))
    diff = np.where(NL > 0.0, (cphi * B * ss / np.maximum(np.maximum(NV, NL), 1e-6) + A) * NL, 0.0)
    # Sun highlight: normalised Blinn-Phong, Cook-Torrance masking, Schlick with F0 = 0.2.
    p = np.exp2(gloss * 10.0 + 1.0)
    H = L + V
    H = H / np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-6)
    VH = sat((V * H).sum(-1))
    NH = sat((n * H).sum(-1))
    D = (p + 2.0) * 0.15915494 * NH**p
    VHm = np.maximum(VH, 1.1920929e-07)
    nv = np.maximum(sNV, NV_FLOOR)
    mn = np.minimum(sNV, sNL)
    ratio = np.where(sNV <= sNL, 1.0, sNL / nv)
    G = np.where(VHm >= 2.0 * NH * mn, 2.0 * NH * ratio / VHm, 1.0 / nv)
    f5 = (1.0 - VH) ** 5
    F = sat((1.0 - f5) * 0.2 + f5)
    sun_spec = (np.minimum(G * F * D * 0.25, SUN_SPEC_MAX) * spec * np.pi * sNL)[..., None] * sun
    # Light the surface scatters back toward a viewer facing the sun, light through the surface,
    # and light wrapped round it (both of the last two take the surface's colour here already).
    back_view = sig * sNL * sat(-VL) * (1.0 - sNV) ** 0.01
    light = sun * (diff + back_view)[..., None]
    light = light + sun * albedo * (backlight * sat(-NL))[..., None]
    light = light + sun * albedo * np.maximum(sat((NL + wrap) / (wrap + 1.0)) - sNL, 0.0)[..., None]
    sh = np.asarray(shadow, np.float64)
    sh = sh[..., None] if sh.ndim else sh
    return light * sh + amb, sun_spec * sh + amb_spec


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


def occlusion_at(table: dict, distance: float) -> float:
    return float(np.interp(float(distance), table['distance'], table['value']))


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


@lru_cache(maxsize=1)
def load_lighting() -> dict:
    """``data/lighting.json``: the captured lightings ('presets'), the grading table ('lut', decoded
    to (16, 16, 16, 3) floats under 'lut_values') and the ambient occlusion by distance."""
    data = json.loads(LIGHTING_FILE.read_text(encoding='utf-8'))
    n = int(data['lut']['size'])
    raw = np.frombuffer(base64.b64decode(data['lut']['rgb']), np.uint8)
    if raw.size != n * n * n * 3:
        raise ValueError('lighting.json: grading table has the wrong size')
    data['lut_values'] = raw.reshape(n, n, n, 3).astype(np.float64) / 255.0
    return data


def lighting_occlusion(distance: float) -> float:
    return occlusion_at(load_lighting()['occlusion'], distance)


def sun_direction(height_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector to the sun: x east, y north, z up; azimuth clockwise from north."""
    e, a = np.radians(height_deg), np.radians(azimuth_deg)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
