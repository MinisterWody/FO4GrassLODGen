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

The build (calibration.py) uses the light pass. The passes after it, from ``composite`` to
``grade``, are the tests' (tests/reference_gamelight.py): the lit 3D preview's shader (``LIT_FS``
in ``webui_static/app.js``) does all of them in GLSL, and the tests hold it and the captured frames
against them. Colours are linear until ``grade``, whose result is what the screen shows.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

LIGHTING_FILE = Path(__file__).resolve().parent / 'data' / 'lighting.json'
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


def occlusion_at(table: dict, distance: float) -> float:
    return float(np.interp(float(distance), table['distance'], table['value']))


@lru_cache(maxsize=1)
def load_lighting() -> dict:
    """``data/lighting.json``: the captured lightings ('presets'), the grading table ('lut') and
    the ambient occlusion by distance."""
    return json.loads(LIGHTING_FILE.read_text(encoding='utf-8'))


def lighting_occlusion(distance: float) -> float:
    return occlusion_at(load_lighting()['occlusion'], distance)


def sun_direction(height_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector to the sun: x east, y north, z up; azimuth clockwise from north."""
    e, a = np.radians(height_deg), np.radians(azimuth_deg)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
