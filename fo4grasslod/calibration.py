"""Calibrated brightness (0.2.9.88): each grass type's LOD brightness matched to its full grass, both
drawn and lit as the game draws and lights them, looking toward the sun.

Brightness reference Calibrated makes every LOD texture ``Brightness % x gain`` of its source
colour, where ``gain`` is found here for the grass type on its own. Brightness is then a master
for all grass, 100 % the match. The build's own settings decide how the LOD reacts to light; the
calibration measures the LOD they make. (0.2.9.86 set those settings itself; that is gone.)

How the gain is found. A patch of the grass type is drawn twice, as the game draws it:

* the full grass: FULL_TUFTS tufts on the PATCH (about as dense as the real fields), at
  FULL_GRASS_DISTANCE. Its own textures at the mip level the game picks (the D3D11 anisotropic
  rule with the grass sampler's bias, FULL_GRASS_MIP_BIAS), their colour filtered in linear light
  as the game filters its sRGB textures. The alpha test its material gives it (the BGSM's
  AlphaTestRef: the game uses it, not the NIF's). Bent by the wind as the grass vertex shader
  bends it (WIND; the vertex colours' alpha weights the bend). Its material as the game lights it,
  and the blade brightness the grass cache gives it (blade_factor).
* the LOD: LOD_DENSITY's share of those tufts as the build's cards (their geometry, frames,
  textures, normal maps and LOD material) at LOD_DISTANCE, sampled through the mip levels the
  build writes, at the level the game picks (LOD_MIP_BIAS).

Both are seen as a player sees them: from one camera height (VIEWS: the full grass at the first
angle, the LOD at the second), looking toward the sun with the wind across the view, from either
side (CROSSWIND), along rays across the middle of the screen (FRAME), the sun at SUN_HEIGHTS, in
the clear lighting. The gain is where the LOD's grass gives off as much light as the full
grass's, pixel for pixel: their lit colour before fog and haze (the eye looks through those),
each times the game's ambient occlusion at its distance (the nearer full grass is the more
occluded); the mean log ratio over the views and sun heights is 0. Only grass in the middle of
the patch is compared (WINDOW, an even sample of it), and only there is the patch drawn; whatever
shows between the blades is not compared.

The distances are the pair that gives back the user's eye picks in game (dried grass long 66 % of
its source colour, at most 68; beach grass about 115 %): the near full grass at 4,000 units and the
LOD where it begins in game, 10,000 (with uGridsToLoad 5 the loaded cells end 8,192 to 12,288 units
away), seen from the same two camera heights as before. On the user's build that gives dried grass
long 67 / 62 % and beach grass 119 / 105 % (project doc audit-0.2.9.87: the distance sweep).

Why toward the sun with the wind across: the full grass bends in the wind and its look changes
with where the wind and the sun are against the view; the LOD does not change, so one gain can
only match one way of looking (dried grass long: about 64 % of its source colour toward the sun,
79 % away from it). The user's eye picks were made toward the sun, with the wind across the view
(the game's sun crosses the sky in one fixed plane, and in the Commonwealth that plane lies
across the prevailing wind), and this gives them back. Across the screen some types' full grass
changes a lot while their LOD does not (fern: 133 % on the ray straight at the sun, 78 and 87 %
on rays 15 degrees to either side, the bent fronds seen from another side), so the gain is the one
for the middle of the screen, not for one ray. The model of the full grass matches the
game's own captures within about 7 % at every distance (project doc
grass-lod-research-2026-11-30: sections 1 and 2, the parts; section 9, the way of looking).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import dds as _dds
from . import gamelight as gl
from . import normalmap as _normalmap
from .billboard import _bilinear, _bilinear_setup, source_alpha_threshold
from .dds import dds_layout, decode_dds_level
from .materials import staged_path

# radians across one pixel of a 4K screen with an 80 degree field of view
PIXEL_ANGLE = 2 * 0.839 / 3840
# where the full grass and the LOD are matched (game units): the near full grass, and the LOD where
# it begins in game (uGridsToLoad 5); the pair that gives back the user's eye picks (see above)
FULL_GRASS_DISTANCE = 4000.0
LOD_DISTANCE = 10000.0
# the samplers' mip bias: the grass shader's (-1.3, sharper than the screen), the LOD's (none)
FULL_GRASS_MIP_BIAS = -1.3
LOD_MIP_BIAS = 0.0
# game units across a screen pixel there, with the bias (the texel footprint of the mip choice)
FULL_GRASS_PIXEL = PIXEL_ANGLE * FULL_GRASS_DISTANCE * 2.0**FULL_GRASS_MIP_BIAS
LOD_PIXEL = PIXEL_ANGLE * LOD_DISTANCE * 2.0**LOD_MIP_BIAS
# full grass tufts on the patch (the real fields in the captures and the grass cache: about 70 per
# 512 x 512 units, half of the PLACEMENTS grid)
FULL_TUFTS = 70
# The share of the full grass's tufts the LOD keeps, whatever LOD density the build uses: LOD
# density is a performance setting, and the brightness does not follow it (the shipped LOD density)
LOD_DENSITY = 75.0
# the camera's heights above the grass, in game units: about 1,834 and 3,464 (the full grass seen
# 17 and 30 degrees from above at 6,000 units, as up to 0.2.9.87)
CAMERA_HEIGHTS = (6000.0 * math.tan(math.radians(17.0)), 6000.0 * math.tan(math.radians(30.0)))
# (full grass, LOD) heights of the view above the horizon, in degrees: from each camera height, the
# full grass at FULL_GRASS_DISTANCE and the LOD at LOD_DISTANCE
VIEWS = tuple(
    (math.degrees(math.atan(h / FULL_GRASS_DISTANCE)), math.degrees(math.atan(h / LOD_DISTANCE)))
    for h in CAMERA_HEIGHTS
)
# the angle between the sun's direction (the middle ray of the view) and the way the wind bends
# the grass, on either side, in degrees: the game captures looking toward the sun (the sun's plane
# against the Commonwealth's wind)
CROSSWIND = 77.4
# the rays the eye compares the grass along: across the middle half of the screen (80 degree field
# of view), in degrees from the sun's azimuth (the sun stays where it is; 0 looks straight at it)
FRAME = (-15.0, 0.0, 15.0)
# the sun's heights above the horizon (straight ahead of the middle ray), in degrees
SUN_HEIGHTS = (20.0, 37.0, 60.0)
# The wind in the patch: the way it bends the grass (degrees from +x toward +y; only the view's
# angle to it matters) and WindVectorEx.xy of the Commonwealth's clear weather (Fallout4.esm:
# speed 36, turbulence 48 of 255: (1 - t) and (1 + t / 2) times the speed, x 1000 / 255).
WIND_ANGLE = 25.0
WIND_EX = (114.6021, 154.4637)
WIND_SEED = 3
PATCH = 512.0
PLACEMENTS = 140
SEED = 7
# the window: the middle of the patch (half-size as a share of the patch), away from its edges; only
# its pixels are drawn and compared
WINDOW = 0.3
# pixels across the patch
WIDTH = 320
# at most this many of a view's grass pixels in the window are lit (an even sample of them)
MAX_PIXELS = 3000
SAMPLE_SEED = 11
# the gains the answer is looked for between, and the halvings of that range (log scale) it is
# found in
GAIN_RANGE = (0.1, 8.0)
BISECTIONS = 24
GROUND_Z = -0.5  # the flat ground, just under the grass roots (the WebUI's Compare)
Y709 = np.array([0.2126, 0.7152, 0.0722])
# xLODGen's LOD shader with Light wrap (the proxies' own shader kept): specular colour 0,
# smoothness 80 (seen in a BTO)
PASSTHRU_GLOSS = 80.0


def wind() -> tuple:
    """The wind the full grass is drawn in: (the way it bends the grass (x, y), Ex.x, Ex.y)."""
    a = np.radians(WIND_ANGLE)
    return (float(np.cos(a)), float(np.sin(a))), WIND_EX[0], WIND_EX[1]


@dataclass(slots=True)
class Plane:
    """One card plane of a placement at the cell reference point (pipeline: _cards_for_instances)
    with its texture: positions, uvs, the frame, triangles; the finished diffuse (RGBA bytes),
    its normal map (RGB bytes, None: flat on the card) and smooth/spec map (None: constant)."""

    pos: np.ndarray
    uv: np.ndarray
    n: np.ndarray
    t: np.ndarray
    b: np.ndarray
    tri: np.ndarray
    diffuse: np.ndarray
    normal: np.ndarray | None = None
    spec: np.ndarray | None = None


@dataclass(slots=True)
class Result:
    """The gain (of the textures as made, Brightness 100 % of the source colour) at which the
    LOD's grass matches the full grass, and what it was found from."""

    gain: float
    blade_factor: float
    cover_full: float  # share of the window the full grass covers
    cover_lod: float
    seconds: float
    note: str = ''
    # mean lit luminance of a grass pixel, with the ambient occlusion: the full grass's, the LOD's
    # at gain 1
    luminance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            'gain': round(float(self.gain), 4),
            'percent_of_source': round(100.0 * float(self.gain), 1),
            'blade_factor': round(float(self.blade_factor), 4),
            'cover_full': round(float(self.cover_full), 3),
            'cover_lod': round(float(self.cover_lod), 3),
            'seconds': round(float(self.seconds), 2),
            'note': self.note,
        }


def blade_factor(hist, shader_vertex_colors: bool) -> float:
    """The mean of the grass cache's blade brightness ^ 2.2 (terrain.brightness_histogram bins):
    what the game multiplies full grass by when its shader has vertex colours; 1 otherwise or
    without a histogram."""
    if not shader_vertex_colors or hist is None:
        return 1.0
    h = np.asarray(hist, np.float64)
    if h.sum() <= 0:
        return 1.0
    centres = (np.arange(len(h)) + 0.5) / len(h)
    return float((h * centres**2.2).sum() / h.sum())


def lod_material(visual, mat) -> dict:
    """The LOD shader's lighting values for this grass alone, as the WebUI's litLodLight,
    litLodMaterial and litSharedSpecLevel give them: backlight and rolloff as stored, and the
    factors of the smooth/spec map's R (specular) and G (gloss)."""
    backlight = min(max(float(mat.backlight_power), 0.0), 1.0)
    rolloff = max(float(mat.subsurface_rolloff), 0.0) if mat.subsurface else 0.0
    scale = float(visual.backlight) / 100.0
    if visual.backlight_reference != 'material' and not visual.lod_passthru:
        back, wrap = scale, 0.0
    else:
        b = scale * (backlight if visual.backlight_reference == 'material' else 1.0)
        back = min(max(round(b * 1000.0) / 1000.0, 0.001), 0.999)
        wrap = round(rolloff * float(visual.light_wrap) / 100.0 * 1000.0) / 1000.0
    if visual.lod_passthru:
        spec_factor, gloss_factor = 0.0, PASSTHRU_GLOSS
    else:
        spec_factor, gloss_factor = 1.0, 1.0
    return {
        'backlight': float(gl.stored_backlight(back)),
        'wrap': float(gl.stored_wrap(wrap)),
        'spec_factor': spec_factor,
        'gloss_factor': gloss_factor,
        # the one constant smooth/spec map every card samples (atlas.write_shared_specular)
        'shared_gloss': (float(visual.shared_gloss_level) / 255.0) if visual.shared_specular else None,
        'cutoff': int(visual.alpha_threshold),
        # the normal maps' mip rule (Normal map filtering, normalmap.mip_chain)
        'smooth_normals': bool(getattr(visual, 'smooth_distant_normals', False)),
    }


def real_material(mat) -> dict:
    """The full grass's material as the game lights it (the WebUI's litRealMaterial)."""
    back = max(0.0, float(mat.backlight_power))
    roll = max(0.0, float(mat.subsurface_rolloff)) if mat.subsurface else 0.0
    sm, sp = float(mat.smoothness), float(mat.specular_multiplier)
    return {
        'backlight': float(gl.stored_backlight(back)),
        'wrap': float(gl.stored_wrap(roll)),
        'spec_factor': sp * (sp if float(mat.wetness_spec_scale) >= 0.0 else 1.0),
        'gloss_factor': sm * (sm if float(mat.wetness_spec_power_scale) >= 0.0 else 1.0),
    }


def full_grass_alpha_threshold(mesh, mat) -> int | None:
    """The alpha the game's grass alpha test lets through, as the byte it must reach: with an
    alpha-tested material, alpha above the BGSM's AlphaTestRef (the game captures: dried grass long
    71 and beach grass 97 of 255, though their NIFs say 128); otherwise as the billboard bake takes
    it (billboard.source_alpha_threshold). The LOD keeps its own Alpha cutoff."""
    if getattr(mat, 'alpha_test', False):
        return int(mat.alpha_ref) + 1
    return source_alpha_threshold(mesh, mat)


# ------------------------------------------------------------------ geometry and rasterising


def placements(n: int = PLACEMENTS, size: float = PATCH, seed: int = SEED):
    """Tufts on a jittered grid: (x, y), turn about z, uniform scale."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(np.sqrt(n)))
    g = (np.arange(k) + 0.5) / k * size - size / 2
    gx, gy = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    pts = pts + rng.uniform(-0.5, 0.5, pts.shape) * size / k
    pts = pts[rng.permutation(len(pts))[:n]]
    yaw = rng.uniform(0, 2 * np.pi, n)
    s = rng.uniform(0.9, 1.1, n)
    return pts, yaw, s


def _subset(n: int, keep: int) -> np.ndarray:
    """``keep`` of the ``n`` placements (all of them when keep >= n), the same ones every time."""
    if keep >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(SEED + 1).choice(n, max(1, keep), replace=False))


def _place(P, vecs, tris, pts, yaw, s):
    c, sn = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x, y, z = P[None, :, 0], P[None, :, 1], P[None, :, 2]
    Pw = np.stack(
        [(x * c - y * sn) * s[:, None] + pts[:, 0:1], (x * sn + y * c) * s[:, None] + pts[:, 1:2], z * s[:, None]], -1
    )
    out = []
    for v in vecs:
        vx, vy, vz = v[None, :, 0], v[None, :, 1], v[None, :, 2]
        out.append(
            np.stack([vx * c - vy * sn, vx * sn + vy * c, np.broadcast_to(vz, (len(pts), len(v)))], -1).reshape(-1, 3)
        )
    V = len(P)
    T = (tris[None] + V * np.arange(len(pts))[:, None, None]).reshape(-1, 3)
    return Pw.reshape(-1, 3), out, T, np.repeat(np.arange(len(pts)), V)


def camera(elevation: float, azimuth: float):
    """View rows (right, up, forward) looking from ``elevation`` / ``azimuth`` at the origin, and
    the unit vector to the camera."""
    to_cam = gl.sun_direction(elevation, azimuth)
    f = -to_cam
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(r, f), f]), to_cam


def _bounds(rows, top: float, pad: float = 2.0):
    c = np.array([[x, y, z] for x in (-PATCH / 2, PATCH / 2) for y in (-PATCH / 2, PATCH / 2) for z in (-1.0, top)])
    a, b = c @ rows[0], c @ rows[1]
    return (a.min() - pad, a.max() + pad), (b.min() - pad, b.max() + pad)


def _raster(P, tris, rows, bounds, W, H, alpha_fn=None, chunk=1_500_000, keep=None):
    """Orthographic z-buffer over all triangles at once (in chunks): per pixel the nearest
    fragment ``alpha_fn(tid, w0, w1)`` keeps. Pixel centres at +0.5. ``keep`` (H x W booleans):
    only those pixels are drawn, each exactly as without it; the others stay empty."""
    r, u, f = rows
    (x0, x1), (y0, y1) = bounds
    sx = (P @ r - x0) / (x1 - x0) * W
    sy = (y1 - P @ u) / (y1 - y0) * H
    dep = P @ f
    X, Y, D = sx[tris], sy[tris], dep[tris]
    if keep is None:
        cx0, cx1, cy0, cy1 = 0, W - 1, 0, H - 1
        kept = None
    else:
        ys, xs = np.flatnonzero(keep.any(1)), np.flatnonzero(keep.any(0))
        if not len(ys):
            return np.full((H, W), -1, np.int64), np.zeros((H, W, 2))
        cx0, cx1, cy0, cy1 = int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])
        kept = keep.reshape(-1)
    minx = np.clip(np.ceil(X.min(1) - 0.5), cx0, cx1 + 1).astype(np.int64)
    maxx = np.clip(np.floor(X.max(1) - 0.5), cx0 - 1, cx1).astype(np.int64)
    miny = np.clip(np.ceil(Y.min(1) - 0.5), cy0, cy1 + 1).astype(np.int64)
    maxy = np.clip(np.floor(Y.max(1) - 0.5), cy0 - 1, cy1).astype(np.int64)
    bw, bh = maxx - minx + 1, maxy - miny + 1
    den = (Y[:, 1] - Y[:, 2]) * (X[:, 0] - X[:, 2]) + (X[:, 2] - X[:, 1]) * (Y[:, 0] - Y[:, 2])
    area = np.where((bw > 0) & (bh > 0) & (np.abs(den) > 1e-12), bw * bh, 0)
    best = np.full(W * H, np.inf)
    bt = np.full(W * H, -1, np.int64)
    bwt = np.zeros((W * H, 2))
    cum = np.cumsum(area)
    a = 0
    while a < len(tris):
        base = cum[a - 1] if a > 0 else 0
        b = max(a + 1, int(np.searchsorted(cum, base + chunk, side='right')))
        b = min(b, len(tris))
        ar = area[a:b]
        tot = int(ar.sum())
        if tot:
            tid = np.repeat(np.arange(a, b), ar)
            off = np.arange(tot) - np.repeat(np.cumsum(ar) - ar, ar)
            wc = bw[tid]
            px = minx[tid] + off % wc
            py = miny[tid] + off // wc
            if kept is not None:
                inside = kept[py * W + px]
                tid, px, py = tid[inside], px[inside], py[inside]
            gx, gy = px + 0.5, py + 0.5
            Xt, Yt, dn = X[tid], Y[tid], den[tid]
            w0 = ((Yt[:, 1] - Yt[:, 2]) * (gx - Xt[:, 2]) + (Xt[:, 2] - Xt[:, 1]) * (gy - Yt[:, 2])) / dn
            w1 = ((Yt[:, 2] - Yt[:, 0]) * (gx - Xt[:, 2]) + (Xt[:, 0] - Xt[:, 2]) * (gy - Yt[:, 2])) / dn
            w2 = 1.0 - w0 - w1
            m = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
            tid, px, py, w0, w1, w2 = tid[m], px[m], py[m], w0[m], w1[m], w2[m]
            Dt = D[tid]
            z = w0 * Dt[:, 0] + w1 * Dt[:, 1] + w2 * Dt[:, 2]
            pix = py * W + px
            k = z < best[pix]
            tid, pix, w0, w1, z = tid[k], pix[k], w0[k], w1[k], z[k]
            if alpha_fn is not None and len(tid):
                ok = alpha_fn(tid, w0, w1)
                tid, pix, w0, w1, z = tid[ok], pix[ok], w0[ok], w1[ok], z[ok]
            if len(tid):
                o = np.lexsort((z, pix))
                po = pix[o]
                sel = o[np.r_[True, po[1:] != po[:-1]]]
                ps, zs = pix[sel], z[sel]
                upd = zs < best[ps]
                ps, sel = ps[upd], sel[upd]
                best[ps] = zs[upd]
                bt[ps] = tid[sel]
                bwt[ps, 0] = w0[sel]
                bwt[ps, 1] = w1[sel]
        a = b
    return bt.reshape(H, W), bwt.reshape(H, W, 2)


def _interp(attr, tris, tid, w0, w1):
    t = tris[tid]
    w2 = 1.0 - w0 - w1
    return w0[:, None] * attr[t[:, 0]] + w1[:, None] * attr[t[:, 1]] + w2[:, None] * attr[t[:, 2]]


def _game_normal(T, B, N, nt, rows):
    """The G-buffer normal (the WebUI's LIT_FS, the game's grass shader): each view-space row of
    the frame normalised on its own, dotted with the map's normal, z clamped toward the camera."""
    tv, bv, nv = T @ rows.T, B @ rows.T, N @ rows.T
    n = np.empty_like(tv)
    for i in range(3):
        row = np.stack([tv[:, i], bv[:, i], nv[:, i]], 1)
        row /= np.maximum(np.linalg.norm(row, axis=1, keepdims=True), 1e-6)
        n[:, i] = (row * nt).sum(1)
    n[:, 2] = np.minimum(n[:, 2], 0.0)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    return n @ rows


def _front(P, tris, to_cam):
    g = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    return np.where(g @ to_cam > 0, 1.0, -1.0)


def _tangent_normal(rg, face):
    x, y = rg[:, 0] / 127.5 - 1.0, rg[:, 1] / 127.5 - 1.0
    return np.stack([x, y, np.sqrt(np.maximum(1.0 - x * x - y * y, 0.0)) * face], 1)


def _gust(angle):
    """The grass vertex shader's gust factor for a tuft's wind phase."""
    s, c = np.sin(angle), np.cos(angle)
    return (np.sin(np.pi * s) + np.sin(2 * np.pi * s)) * 0.3 + 0.2 * np.cos(np.pi * c) + 1.0


class Chain:
    """A texture's mip levels (RGBA or RGB bytes), sampled trilinearly, a level per sample. Colour
    can be sampled in linear light (the game's diffuse textures and the LOD atlas are sRGB
    formats, so the hardware filters them in linear light)."""

    def __init__(self, path=None, tile=(False, False), *, levels=None):
        if levels is None:
            data = path.read_bytes()
            lay = dds_layout(data)
            levels = []
            for lv in lay.levels:
                levels.append(np.asarray(decode_dds_level(data, lv.level, lay).convert('RGBA'), np.uint8))
                if lv.width <= 1 and lv.height <= 1:
                    break
        self.levels = [np.ascontiguousarray(x) for x in levels]
        self.tile = tile
        self.w, self.h = self.levels[0].shape[1], self.levels[0].shape[0]
        self._linear = None

    def sample(self, uv, lam, channels):
        """The bytes as stored (0-255), filtered."""
        return self._trilinear(self.levels, uv, lam, channels)

    def sample_linear_rgb(self, uv, lam):
        """The colour (0-1, linear light), filtered in linear light."""
        if self._linear is None:
            self._linear = [
                gl.srgb_to_linear(lv[..., :3].astype(np.float32) / 255.0).astype(np.float32) for lv in self.levels
            ]
        return self._trilinear(self._linear, uv, lam, slice(0, 3))

    def _trilinear(self, levels, uv, lam, channels):
        lam = np.clip(lam, 0.0, len(levels) - 1.0)
        l0 = np.floor(lam).astype(int)
        t = (lam - l0)[:, None]
        out = np.zeros((len(uv), channels.stop - channels.start), np.float32)
        for k in np.unique(l0):
            m = l0 == k
            a = self._at(levels, k, uv[m], channels)
            out[m] = a if k + 1 >= len(levels) else a * (1 - t[m]) + self._at(levels, k + 1, uv[m], channels) * t[m]
        return out

    def _at(self, levels, k, uv, channels):
        tex = levels[k]
        return _bilinear(tex, channels, _bilinear_setup(uv[:, 0], uv[:, 1], tex.shape[1], tex.shape[0], *self.tile))


def _levels_for(P, tris, UV, rows, bounds, W, H, tex_w, tex_h, pixel):
    """Per triangle the mip level the game samples, as D3D11's anisotropic filter picks it (16x):
    the texel steps along the screen's two axes, P_max and P_min, a probe count N = min(ceil(P_max
    / P_min), 16), level log2(P_max / N), for a screen pixel ``pixel`` game units across (the
    sampler's bias folded in). Orthographic: constant over a triangle."""
    r, u, _f = rows
    (x0, x1), (y0, y1) = bounds
    S = np.stack([(P @ r - x0) / (x1 - x0) * W, (y1 - P @ u) / (y1 - y0) * H], 1)[tris]
    T = UV[tris] * np.array([tex_w, tex_h])
    e1, e2 = S[:, 1] - S[:, 0], S[:, 2] - S[:, 0]
    f1, f2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    inv = np.stack([np.stack([e2[:, 1], -e2[:, 0]], 1), np.stack([-e1[:, 1], e1[:, 0]], 1)], 1) / det[:, None, None]
    J = np.stack([f1, f2], 2) @ inv
    px = np.linalg.norm(J[:, :, 0], axis=1)
    py = np.linalg.norm(J[:, :, 1], axis=1)
    pmax, pmin = np.maximum(px, py), np.maximum(np.minimum(px, py), 1e-12)
    probes = np.minimum(np.ceil(pmax / pmin), 16.0)
    rho = pmax / probes * pixel / ((x1 - x0) / W)
    return np.log2(np.maximum(rho, 1e-6))


class FullGrass:
    """The full grass model as the game draws it: its textures at the game's mip level for a
    screen pixel ``pixel`` units across, its material's alpha test, bent by the wind (wind(); not
    with ``still_air``) by the vertex colours' alpha."""

    def __init__(
        self, mesh, mat, staging_root, blade: float = 1.0, *, still_air: bool = False, pixel: float = FULL_GRASS_PIXEL
    ):
        self.mesh, self.mat = mesh, mat
        self.P = np.asarray(mesh.vertices, np.float64)
        self.tris = np.asarray(mesh.triangles, np.int64)
        uv = np.asarray(mesh.uvs, np.float64).copy()
        uv[:, 0] = uv[:, 0] * mat.u_scale + mat.u_offset
        uv[:, 1] = uv[:, 1] * mat.v_scale + mat.v_offset
        self.uv = uv
        n = len(self.P)

        def frame(a, fallback):
            return (
                np.asarray(a, np.float64)
                if a is not None
                else np.broadcast_to(np.asarray(fallback, np.float64), (n, 3))
            )

        self.N = frame(mesh.normals, (0, 0, 1))
        self.T = frame(mesh.tangents, (1, 0, 0))
        self.B = frame(mesh.bitangents, (0, 1, 0))
        vc = getattr(mesh, 'vertex_colors', None)
        vc = np.ones((n, 3)) if vc is None else np.asarray(vc, np.float64)[:, :3]
        # the game: pow(vertex colour x blade brightness, 2.2) with Vertex_Colors; the blade
        # brightness is applied as its mean factor (blade_factor) on the albedo
        self.vc = np.clip(vc, 0.0, 1.0) ** 2.2 if getattr(mesh, 'shader_vertex_colors', False) else np.ones((n, 3))
        weights = getattr(mesh, 'wind_weights', None)
        self.weights = np.zeros(n) if weights is None else np.asarray(weights, np.float64)
        self.wind = None if still_air else wind()
        self.pixel = float(pixel)
        self.blade = float(blade)
        self.tile = (bool(mat.tile_u), bool(mat.tile_v))
        self.thr = full_grass_alpha_threshold(mesh, mat)
        self.amul = float(np.clip(mat.alpha, 0, 1))
        self.material = real_material(mat)

        def chain(res):
            p = staged_path(staging_root, res) if res else None
            return Chain(p, self.tile) if p is not None and p.exists() else None

        self.cd = chain(mat.diffuse)
        if self.cd is None:
            raise FileNotFoundError(f'diffuse texture not staged: {mat.diffuse}')
        self.cn = chain(mat.normal)
        self.cs = chain(mat.specular) if mat.specular and mat.specular_enabled else None

    @property
    def top(self) -> float:
        return float(self.P[:, 2].max())

    def bent(self, pts):
        """The tufts' vertices and frames bent by the wind as the grass vertex shader bends them:
        sweep = (gust x (Ex.y - Ex.x) / 2 + Ex.x) x weight^2 / 2 along the wind; each of the three
        frame vectors plus the same, normalised. A random wind phase per tuft."""
        V = len(self.P)
        if self.wind is None:
            return None
        (wx, wy), ex0, ex1 = self.wind
        phase = np.random.default_rng(WIND_SEED).uniform(0, 2 * np.pi, len(pts))
        g = _gust(phase) * (ex1 - ex0) / 2 + ex0
        sweep = np.repeat(g, V) * np.tile(self.weights, len(pts)) ** 2 / 2
        return np.stack([wx * sweep, wy * sweep, np.zeros_like(sweep)], 1)

    def gbuffer(self, pts, yaw, s, rows, to_cam, bounds, W, H, keep=None):
        P, (N, T, B), tris, _owner = _place(self.P, [self.N, self.T, self.B], self.tris, pts, yaw, s)
        d = self.bent(pts)
        if d is not None:
            P = P + d

            def bend(v):
                v = v + d
                return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

            N, T, B = bend(N), bend(T), bend(B)
        UV = np.tile(self.uv, (len(pts), 1))
        vc = np.tile(self.vc, (len(pts), 1))
        lam = _levels_for(P, tris, UV, rows, bounds, W, H, self.cd.w, self.cd.h, self.pixel)
        cd, thr, amul = self.cd, self.thr, self.amul

        def alpha(tid, w0, w1):
            if thr is None:
                return np.ones(len(tid), bool)
            uv = _interp(UV, tris, tid, w0, w1)
            return cd.sample(uv, lam[tid], slice(3, 4))[:, 0] * amul >= thr

        tb, wb = _raster(P, tris, rows, bounds, W, H, alpha, keep=keep)
        py, px = np.nonzero(tb >= 0)
        tid = tb[py, px]
        w0, w1 = wb[py, px, 0], wb[py, px, 1]
        uv = _interp(UV, tris, tid, w0, w1)
        # (without the blade brightness: calibrate() puts ``self.blade`` on it, _terms)
        albedo = cd.sample_linear_rgb(uv, lam[tid]) * _interp(vc, tris, tid, w0, w1)
        face = _front(P, tris, to_cam)[tid]
        Ni, Ti, Bi = (_interp(a, tris, tid, w0, w1) for a in (N, T, B))
        if self.cn is not None:
            nt = _tangent_normal(self.cn.sample(uv, lam[tid] + np.log2(self.cn.w / cd.w), slice(0, 2)), face)
        else:
            nt = np.stack([np.zeros_like(face), np.zeros_like(face), face], 1)
        if self.cs is not None:
            sp = self.cs.sample(uv, lam[tid] + np.log2(self.cs.w / cd.w), slice(0, 2)) / 255.0
        else:
            sp = np.zeros((len(tid), 2))
        m = self.material
        k = len(tid)
        return {
            'py': py,
            'px': px,
            'pos': _interp(P, tris, tid, w0, w1),
            'albedo': albedo,
            'n': _game_normal(Ti, Bi, Ni, nt, rows),
            'gloss': sp[:, 1] * m['gloss_factor'],
            'spec': sp[:, 0] * m['spec_factor'],
            'back': np.full(k, m['backlight']),
            'wrap': np.full(k, m['wrap']),
        }


class LodCards:
    """The LOD cards of one placement (``planes``) with the LOD material, sampled through the mip
    levels the build writes for them (dds.mip_chain at the Alpha cutoff; the normal maps' own
    chain from the bled map), at the game's level for a screen pixel ``pixel`` units across.
    ``blade``: the mean factor of the cards' vertex colours on the albedo (Terrain shading),
    else 1."""

    def __init__(self, planes: list[Plane], material: dict, blade: float = 1.0, *, pixel: float = LOD_PIXEL):
        self.planes = planes
        self.material = material
        self.blade = float(blade)
        self.pixel = float(pixel)
        self._chains = None

    @property
    def top(self) -> float:
        return float(max(p.pos[:, 2].max() for p in self.planes))

    def chains(self):
        """Per plane (diffuse chain, normal-map chain or None)."""
        if self._chains is None:
            cutoff = int(self.material.get('cutoff', 128))
            out = []
            for p in self.planes:
                rgba = np.ascontiguousarray(np.asarray(p.diffuse, np.uint8))
                d = Chain(levels=_dds.mip_chain(rgba, threshold=cutoff))
                n = None
                if p.normal is not None:
                    rgb = np.ascontiguousarray(np.asarray(p.normal, np.uint8)[..., :3])
                    n = Chain(
                        levels=_normalmap.mip_chain(
                            _dds.bleed_rgb(rgb, rgba[..., 3] > 0),
                            smooth=bool(self.material.get('smooth_normals', False)),
                        )
                    )
                out.append((d, n))
            self._chains = out
        return self._chains

    def gbuffer(self, pts, yaw, s, rows, to_cam, bounds, W, H, keep=None):
        Ps, Ns, Ts, Bs, UVs, tris, arm = [], [], [], [], [], [], []
        base = 0
        for i, p in enumerate(self.planes):
            P, (N, T, B), tri, _own = _place(p.pos, [p.n, p.t, p.b], p.tri, pts, yaw, s)
            Ps.append(P)
            Ns.append(N)
            Ts.append(T)
            Bs.append(B)
            UVs.append(np.tile(p.uv, (len(pts), 1)))
            tris.append(tri + base)
            arm.append(np.full(len(tri), i))
            base += len(P)
        P, N, T, B = (np.concatenate(x) for x in (Ps, Ns, Ts, Bs))
        UV, tris, arm = np.concatenate(UVs), np.concatenate(tris), np.concatenate(arm)
        ch = self.chains()
        lam = np.zeros(len(tris))
        for i, (d, _n) in enumerate(ch):
            m = arm == i
            lam[m] = _levels_for(P, tris[m], UV, rows, bounds, W, H, d.w, d.h, self.pixel)
        cutoff = self.material.get('cutoff', 128)

        def alpha(tid, w0, w1):
            uv = _interp(UV, tris, tid, w0, w1)
            ok = np.zeros(len(tid), bool)
            a_of = arm[tid]
            for i, (d, _n) in enumerate(ch):
                m = a_of == i
                if m.any():
                    ok[m] = d.sample(uv[m], lam[tid[m]], slice(3, 4))[:, 0] >= cutoff
            return ok

        tb, wb = _raster(P, tris, rows, bounds, W, H, alpha, keep=keep)
        py, px = np.nonzero(tb >= 0)
        tid = tb[py, px]
        w0, w1 = wb[py, px, 0], wb[py, px, 1]
        uv = _interp(UV, tris, tid, w0, w1)
        a_of = arm[tid]
        lev = lam[tid]
        k = len(tid)
        # (the albedo as sampled, in float32: calibrate() puts ``self.blade`` on it there, _terms)
        albedo, nt, sp = np.zeros((k, 3), np.float32), np.zeros((k, 3)), np.zeros((k, 2))
        face = _front(P, tris, to_cam)[tid]
        mat = self.material
        for i, (p, (d, n)) in enumerate(zip(self.planes, ch)):
            m = a_of == i
            if not m.any():
                continue
            albedo[m] = d.sample_linear_rgb(uv[m], lev[m])
            if n is not None:
                nt[m] = _tangent_normal(n.sample(uv[m], lev[m] + np.log2(n.w / d.w), slice(0, 2)), face[m])
            else:
                nt[m] = np.stack([np.zeros(m.sum()), np.zeros(m.sum()), face[m]], 1)
            if mat['shared_gloss'] is not None:
                sp[m] = (0.0, mat['shared_gloss'])
            elif p.spec is not None:
                setup = _bilinear_setup(uv[m][:, 0], uv[m][:, 1], p.spec.shape[1], p.spec.shape[0], False, False)
                sp[m] = _bilinear(p.spec, slice(0, 2), setup) / 255.0
        n = _game_normal(
            _interp(T, tris, tid, w0, w1), _interp(B, tris, tid, w0, w1), _interp(N, tris, tid, w0, w1), nt, rows
        )
        return {
            'py': py,
            'px': px,
            'pos': _interp(P, tris, tid, w0, w1),
            'albedo': albedo,
            'n': n,
            'gloss': sp[:, 1] * mat['gloss_factor'],
            'spec': sp[:, 0] * mat['spec_factor'],
            'back': np.full(k, mat['backlight']),
            'wrap': np.full(k, mat['wrap']),
        }


# ------------------------------------------------------------------ views and lighting


def views() -> list[tuple[float, float, float, float]]:
    """Every view: (the full grass's elevation, the LOD's, the camera's azimuth, the sun's
    azimuth), in degrees, azimuths clockwise from north (gamelight.sun_direction). The player
    looks toward the sun, which is CROSSWIND degrees from the way the wind bends the grass, on one
    side and the other, from each of VIEWS' heights; each FRAME ray looks that many degrees to the
    side of the sun (the camera looks back at the patch along it)."""
    (wx, wy), _ex0, _ex1 = wind()
    lean = float(np.degrees(np.arctan2(wx, wy)))  # the way the wind bends the grass, as an azimuth
    out = []
    for full_elev, lod_elev in VIEWS:
        for side in (1.0, -1.0):
            sun = (lean + side * CROSSWIND) % 360.0
            for ray in FRAME:
                out.append((full_elev, lod_elev, (sun + ray + 180.0) % 360.0, sun))
    return out


def _window(rows, bounds, W, H):
    """Per pixel the depth of the flat ground and whether its point lies in the window."""
    r, u, f = rows
    (x0, x1), (y0, y1) = bounds
    A, B = np.meshgrid(x0 + (np.arange(W) + 0.5) / W * (x1 - x0), y1 - (np.arange(H) + 0.5) / H * (y1 - y0))
    t = (GROUND_Z - A * r[2] - B * u[2]) / f[2]
    X = A * r[0] + B * u[0] + t * f[0]
    Y = A * r[1] + B * u[1] + t * f[1]
    return t, (np.abs(X) < WINDOW * PATCH) & (np.abs(Y) < WINDOW * PATCH)


def _in_window(g, rows, t, win):
    dep = g['pos'] @ rows[2]
    return np.flatnonzero(win[g['py'], g['px']] & (dep < t[g['py'], g['px']]))


def _view(obj, pts, yaw, s, elevation, azimuth, top):
    """One view of ``obj``: its G-buffer (drawn in the window only), the grass pixels in the window
    (at most MAX_PIXELS, an even sample of them), the unit vector to the camera and the share of the
    window it covers."""
    rows, to_cam = camera(elevation, azimuth)
    bounds = _bounds(rows, top)
    W = WIDTH
    H = max(8, int(round(W * (bounds[1][1] - bounds[1][0]) / (bounds[0][1] - bounds[0][0]))))
    t, win = _window(rows, bounds, W, H)
    n_win = int(win.sum())
    if n_win == 0:
        return None, np.zeros(0, np.int64), to_cam, 0.0
    g = obj.gbuffer(pts, yaw, s, rows, to_cam, bounds, W, H, keep=win)
    idx = _in_window(g, rows, t, win)
    cover = len(idx) / n_win
    if len(idx) > MAX_PIXELS:
        idx = idx[np.sort(np.random.default_rng(SAMPLE_SEED).choice(len(idx), MAX_PIXELS, replace=False))]
    return g, idx, to_cam, cover


@dataclass(slots=True)
class Pixels:
    """The pixels of one view that calibrate() compares (an even sample of the grass in the
    window): their G-buffer values without the blade brightness, and the unit vector to the
    camera."""

    albedo: np.ndarray
    n: np.ndarray
    back: np.ndarray
    gloss: np.ndarray
    spec: np.ndarray
    wrap: np.ndarray
    to_cam: np.ndarray

    @classmethod
    def of(cls, g, idx, to_cam) -> Pixels:
        return cls(*(g[k][idx] for k in ('albedo', 'n', 'back', 'gloss', 'spec', 'wrap')), to_cam)


def _terms(px: Pixels, blade: float, L, preset) -> tuple[float, float, float]:
    """The mean lit luminance of the pixels as S + gain A + gain^2 B (gain on the albedo, which
    has the blade brightness ``blade`` on it): the specular light, the diffuse light, and the
    backlight and wrap, which take the albedo twice."""
    a = np.asarray(px.albedo * float(blade), np.float64)  # (in the albedo's own precision, then on)
    n = px.n
    V = np.broadcast_to(px.to_cam, n.shape)
    args = (px.back, n, V, px.gloss, px.spec, px.wrap, L, preset['sun']['colour'], preset['ambient'])
    l0, sp = gl.sun_pass(np.zeros_like(a), *args)
    l1, _ = gl.sun_pass(np.ones_like(a), *args)
    return (
        float(sp.mean(0) @ Y709),
        float((a * l0).mean(0) @ Y709),
        float((a * a * (l1 - l0)).mean(0) @ Y709),
    )


def occlusion_ratio() -> float:
    """The game's ambient occlusion on the full grass at FULL_GRASS_DISTANCE over the LOD's at
    LOD_DISTANCE (gamelight's table, from the game captures): the nearer grass is darker by it."""
    return float(gl.lighting_occlusion(FULL_GRASS_DISTANCE) / gl.lighting_occlusion(LOD_DISTANCE))


@dataclass(slots=True)
class Measured:
    """What calibrate() compares, drawn once (measure): per view the pixels of the full grass and
    of the LOD (None: the view shows no grass of one of them), and the share of the window each
    covers. Without the blade brightness, so the gain can be worked out again for another one
    (solve): a build of several worldspaces draws a grass type once (0.2.9.93), and each
    worldspace's grass cache gives it its own blade brightness."""

    views: list
    cover_full: list
    cover_lod: list
    seconds: float = 0.0


def measure(full: FullGrass, lod: LodCards, *, lod_density: float = LOD_DENSITY) -> Measured:
    """Draw every view of calibrate() (its module text) and keep the pixels it compares."""
    t0 = time.perf_counter()
    pts, yaw, s = placements()
    fsel = _subset(len(pts), FULL_TUFTS)
    lsel = _subset(len(pts), int(round(FULL_TUFTS * min(max(lod_density, 0.0), 100.0) / 100.0)))
    top_full = full.top * 1.15 + 2.0
    top_lod = max(full.top, lod.top) * 1.15 + 2.0
    out = Measured([], [], [])
    for full_elev, lod_elev, cam_az, sun_az in views():
        gF, iF, vF, cF = _view(full, pts[fsel], yaw[fsel], s[fsel], full_elev, cam_az, top_full)
        gL, iL, vL, cL = _view(lod, pts[lsel], yaw[lsel], s[lsel], lod_elev, cam_az, top_lod)
        out.cover_full.append(cF)
        out.cover_lod.append(cL)
        usable = bool(len(iF) and len(iL))
        out.views.append((sun_az, Pixels.of(gF, iF, vF) if usable else None, Pixels.of(gL, iL, vL) if usable else None))
    out.seconds = time.perf_counter() - t0
    return out


def solve(m: Measured, full_blade: float = 1.0, lod_blade: float = 1.0) -> Result:
    """The gain from measured views, with the full grass's blade brightness ``full_blade`` and
    the LOD cards' ``lod_blade`` on their albedo (calibrate)."""
    t0 = time.perf_counter()
    preset = gl.load_lighting()['presets'][0]  # the clear lighting
    ao = occlusion_ratio()
    conds = []  # (the full grass's lit luminance x the occlusion ratio, the LOD's S, A, B)
    for sun_az, pF, pL in m.views:
        if pF is None:
            continue
        for height in SUN_HEIGHTS:
            L = gl.sun_direction(height, sun_az)
            target = sum(_terms(pF, full_blade, L, preset)) * ao
            conds.append((target, *_terms(pL, lod_blade, L, preset)))

    def log_ratio(gain: float) -> float:
        return float(np.mean([np.log(max(S + gain * A + gain * gain * B, 1e-12) / T) for T, S, A, B in conds]))

    note = ''
    luminance = {}
    gain = 1.0
    if not conds or not all(np.isfinite(c).all() and c[0] > 0 for c in map(np.asarray, conds)):
        note = 'no usable view'
    else:
        luminance = {
            'full': float(np.mean([c[0] for c in conds])),
            'lod': float(np.mean([c[1] + c[2] + c[3] for c in conds])),
        }
        lo, hi = np.log(GAIN_RANGE[0]), np.log(GAIN_RANGE[1])
        f_lo, f_hi = log_ratio(GAIN_RANGE[0]), log_ratio(GAIN_RANGE[1])
        if f_hi <= f_lo:
            note = 'no usable view'
        elif f_lo >= 0.0:
            gain, note = float(GAIN_RANGE[0]), 'below the lowest gain tried'
        elif f_hi <= 0.0:
            gain, note = float(GAIN_RANGE[1]), 'above the highest gain tried'
        else:
            # (the LOD's light never falls as its gain rises)
            for _ in range(BISECTIONS):
                mid = 0.5 * (lo + hi)
                if log_ratio(float(np.exp(mid))) < 0.0:
                    lo = mid
                else:
                    hi = mid
            gain = float(np.exp(0.5 * (lo + hi)))
    return Result(
        gain,
        float(full_blade),
        float(np.mean(m.cover_full)) if m.cover_full else 0.0,
        float(np.mean(m.cover_lod)) if m.cover_lod else 0.0,
        m.seconds + time.perf_counter() - t0,
        note,
        luminance,
    )


def calibrate(full: FullGrass, lod: LodCards, *, lod_density: float = LOD_DENSITY) -> Result:
    """The gain at which the LOD's grass (``lod``'s textures as made) gives off as much light,
    pixel for pixel, as the full grass's, looking toward the sun (the module text), each with its
    blade brightness (``blade``) on its albedo."""
    return solve(measure(full, lod, lod_density=lod_density), full.blade, lod.blade)
