"""Terrain shading: the grass cache's per-blade brightness on LOD cards.

Every cache blade stores a brightness (half-float 3). The game computes it from the land's
vertex colour (VCLR) under the blade and the GRAS colour range. The full grass vertex shader
(Shaders011.fxp, instanced lighting VS such as blob 2183) multiplies the model's vertex colour
by it and converts the product to linear light:

    o_color = pow(vertexColor.rgb * brightness, 2.2)

Only variants with a COLOR0 input do this, so a model gets it only when it has vertex colours
and its shader has Vertex_Colors on. The LOD lighting VS converts vertex colour the same way
(pow 2.2), so a grey vertex colour of ``brightness`` reproduces the full grass's factor.

The billboard textures are calibrated by eye (Brightness 110%) without that factor. To keep
that calibration, each model's blades are divided by the model's reference brightness (99th
percentile over the whole cache), so vertex colours stay at or below 1 and carry the
variation. The texture then gets a linear gain of 1 / mean(factor), so the average blade
keeps the calibrated look and the darker and brighter ones spread around it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HIST_BINS = 256
REFERENCE_PERCENTILE = 0.99
# Gamma of the vertex colour in both the grass VS and the LOD lighting VS.
VERTEX_GAMMA = 2.2
# Highest texture gain; a model whose blades are mostly far below its reference keeps
# some of the darkening rather than blowing its highlights out.
MAX_GAIN = 2.0
# Below this reference the cache has no usable brightness for the model.
MIN_REFERENCE = 0.02

_CENTRES = (np.arange(HIST_BINS, dtype=np.float64) + 0.5) / HIST_BINS


def brightness_histogram(values: np.ndarray) -> np.ndarray:
    """Counts of blade brightness over [0, 1] in HIST_BINS bins."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    idx = np.clip((v * HIST_BINS).astype(np.int64), 0, HIST_BINS - 1)
    return np.bincount(idx, minlength=HIST_BINS).astype(np.int64)


@dataclass(frozen=True, slots=True)
class TerrainBrightness:
    """One model's terrain shading: vertex colour = factor(b), texture gain = ``gain``."""

    reference: float
    strength: float
    gain: float
    mean_factor: float

    def factor(self, brightness: np.ndarray) -> np.ndarray:
        """Vertex colour (0..1, sRGB-encoded like the game's) of each blade."""
        return vertex_factor(brightness, self.reference, self.strength)


def vertex_factor(brightness: np.ndarray, reference: float, strength: float) -> np.ndarray:
    rel = np.clip(np.asarray(brightness, dtype=np.float32) / np.float32(reference), 0.0, 1.0)
    return (1.0 - np.float32(strength) * (1.0 - rel)).astype(np.float32)


def reference_brightness(hist: np.ndarray) -> float:
    """The REFERENCE_PERCENTILE brightness (bin upper edge), 0 without blades."""
    h = np.asarray(hist, dtype=np.float64)
    total = h.sum()
    if total <= 0:
        return 0.0
    i = int(np.searchsorted(np.cumsum(h), REFERENCE_PERCENTILE * total))
    return float(min(i + 1, HIST_BINS)) / HIST_BINS


def plan(hist: np.ndarray | None, strength_percent: float) -> TerrainBrightness | None:
    """The model's settings, or None when it gets no terrain shading."""
    strength = min(max(float(strength_percent), 0.0), 100.0) / 100.0
    if hist is None or strength <= 0.0:
        return None
    h = np.asarray(hist, dtype=np.float64)
    total = h.sum()
    ref = reference_brightness(h)
    if total <= 0 or ref < MIN_REFERENCE:
        return None
    c = vertex_factor(_CENTRES, ref, strength).astype(np.float64)
    c8 = np.floor(c * 255.0 + 0.5) / 255.0
    mean = float((h * c8**VERTEX_GAMMA).sum() / total)
    gain = min(MAX_GAIN, 1.0 / mean) if mean > 0 else MAX_GAIN
    return TerrainBrightness(ref, strength, gain, mean)


def vertex_colors(brightness: np.ndarray, terrain: TerrainBrightness, vertices_per_instance: int) -> np.ndarray:
    """N x 4 uint8 grey vertex colours, ``vertices_per_instance`` per blade, alpha 255."""
    c = np.floor(terrain.factor(brightness) * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
    out = np.empty((len(c), int(vertices_per_instance), 4), np.uint8)
    out[..., :3] = c[:, None, None]
    out[..., 3] = 255
    return out.reshape(-1, 4)
