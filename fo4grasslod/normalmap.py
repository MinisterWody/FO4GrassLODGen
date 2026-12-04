"""Per-texture normal maps for the grass cards (Advanced > Normal map).

How the game turns a card's normal map into a normal (G-buffer shader, see the shading
research): with the map's two channels x, y and the vertex frame T, B, N of the proxy,

    n = x * T + y * B + z * N,      z = sqrt(1 - x^2 - y^2), always on the viewer's side

The proxies' frame is not the usual one. -B is the direction the Normal bake chose for the
vertex (Contour or Lean, with Up blend), T runs sideways along the card and N is the card's
face. The shared flat map holds (0, -1), so every texel gets exactly the bake's direction.

A map written here is relative to that same frame. Per texel it holds two numbers:

    a = x   sideways, along the card (toward +U)
    b = -y  along the bake's direction
    and what is left of the unit length points out of the card, toward the viewer.

(a, b) = (0, 1) is the flat map, so a map can only turn the normal away from what the
Normal bake gives: sideways, or out of the card toward the viewer. It never points to the
far side of the card.

Maps:
    detail  the grass's own normal map (as baked into the card: x sideways, y down the card,
            z out of its face), with "flat" turned from the card's face to the bake's
            direction: a = x, b = z, and |y| goes toward the viewer.
    dome    a ball over the model's view: a grows from the middle to the sides, b from the
            ground to the top, the rest faces the viewer. The foot of a tuft is lit like a
            wall facing the viewer, its top like the bake's direction.
    both    the dome, bent by the detail.

Normal map strength (0..1) turns any of them back toward the flat map: at 0.5 a texel is turned
about half as far from the bake's direction.

Each arm of a card reads its own texture, so the two arms differ where they cross (a seam),
with either Normal bake.

Normal bake off (``plain``): the proxies keep the card's own frame, T sideways, B
down the card, N its face, and the maps are ordinary normal maps of the card. The flat map
is (0, 0): every texel gets the card's face, on the viewer's side. The two numbers keep
their axes (a sideways, b up the card, stored the same way), but nothing is turned onto a
bake direction:

    detail  the grass's normal as baked into the card, unchanged: a = x, b = -y.
    dome    the same ball: sideways at the sides, up at the top, toward the viewer at the foot.
    both    the dome, bent by what the detail adds to a flat texel.

Normal map strength turns them back toward the card's face. With no bake to even them out, the
two arms of a card are lit as the two different faces they are.

Mip levels: the average of two directions is shorter than either, and here any missing
length turns the normal toward the viewer. The LOD is only ever seen through the smaller levels
(about level 4 at 8,000 units, 5 at 14,000), so how they are made is what the player sees.

    Normal map filtering off (0.2.9.88 and earlier): each level averages the directions and
        gives the result the average length of the texels it came from. Where blades leaning
        left and right meet, the average points to whichever side wins, at full tilt: texel by
        texel the side changes, and at a distance the LOD looks speckled, with more contrast
        than the real grass.
    Normal map filtering on: the sideways part is averaged without the two sides cancelling
        (the mean of its size, with the sign of its mean), the other two parts (along the bake's
        direction or up the card, and toward the viewer) are plain means, and the result is
        made unit length. Lit by the grass shader with its backlight, a blade facing left and
        one facing right look nearly alike, so they should not cancel to "facing the viewer"
        (as texconv's and the game's own averaged mips do), nor be stretched to one side.
        Against the full grass at 8,000-14,000 units (TAA-like, seven grass types): the
        texel-to-texel contrast with the sun behind the viewer falls from 124-268 % of the
        real grass's to 91-190 %, and the two arms stay as alike as before.
"""

from __future__ import annotations

import numpy as np

from . import rust

MODES = ('off', 'detail', 'dome', 'both')
FLAT = (128, 0, 128)  # (a, b) = (0, 1); the third channel is not stored (BC5)
FLAT_PLAIN = (128, 128, 128)  # (a, b) = (0, 0): the card's face (Normal bake off)
# The dome reaches this share of a quarter turn at the edge of the view: its outermost
# texels still lean a little toward the viewer instead of lying flat in the card.
DOME_REACH = 0.9
_MAX_IN_PLANE = 1.0


def flat(plain: bool = False) -> tuple[int, int, int]:
    """The texel that leaves a card as the Normal bake made it (``plain``: as its face)."""
    return FLAT_PLAIN if plain else FLAT


def _limit(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) no longer than a unit vector can be."""
    length = np.sqrt(a * a + b * b)
    scale = np.where(length > _MAX_IN_PLANE, _MAX_IN_PLANE / np.maximum(length, 1e-12), 1.0)
    return a * scale, b * scale


def _detail(normal_rgb: np.ndarray) -> np.ndarray:
    """Unit normals of a baked card normal map: x sideways, y down the card, z out of its face."""
    d = np.asarray(normal_rgb, np.float64)[..., :3] / 127.5 - 1.0
    length = np.linalg.norm(d, axis=2, keepdims=True)
    d = np.divide(d, length, out=np.zeros_like(d), where=length > 1e-8)
    d[length[..., 0] <= 1e-8] = (0.0, 0.0, 1.0)
    return d


def _dome(mapping, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) of the dome for every texel of a view's texture (``mapping``: texture -> view)."""
    ys, xs = np.mgrid[0:height, 0:width]
    uv = np.stack([(xs.ravel() + 0.5) / width, (ys.ravel() + 0.5) / height], axis=1)
    view = np.asarray(mapping.to_view(uv), np.float64).reshape(height, width, 2)
    a = DOME_REACH * (2.0 * view[..., 0] - 1.0)  # -1 at the left edge of the view, 1 at the right
    b = DOME_REACH * (1.0 - view[..., 1])  # 0 at the ground, 1 at the top
    return _limit(a, b)


# Normal map strength above 100%: up to 4 times the map's own turn away from the flat texel.
MAX_STRENGTH = 4.0


def _weaken(a: np.ndarray, b: np.ndarray, strength: float, plain: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) turned toward the flat map: ``strength`` 1 leaves it, 0 gives the flat map
    (the bake's direction, or with ``plain`` the card's face).

    Above 1 the texel is turned further from the flat map: the parts of the unit
    vector that are not the flat direction are multiplied by ``strength``, then it is made unit
    length again. With the bake off that is the sideways and up-the-card part; a texel that faces
    straight out of the card stays so."""
    if strength == 1.0:
        return a, b
    c = np.sqrt(np.maximum(1.0 - a * a - b * b, 0.0))
    if strength > 1.0:
        k = min(float(strength), MAX_STRENGTH)
        if plain:
            a, b = k * a, k * b
        else:
            a, c = k * a, k * c
        length = np.maximum(np.sqrt(a * a + b * b + c * c), 1e-12)
        return _limit(a / length, b / length)
    s = max(float(strength), 0.0)
    if plain:
        a, b, c = s * a, s * b, (1.0 - s) + s * c
    else:
        a, b, c = s * a, (1.0 - s) + s * b, s * c
    length = np.maximum(np.sqrt(a * a + b * b + c * c), 1e-12)
    return a / length, b / length


def relative_map(
    mode: str, normal_rgb: np.ndarray, mapping, strength: float = 1.0, *, plain: bool = False
) -> np.ndarray:
    """The normal map of one baked view (H x W x 3 uint8, see ``encode``).

    ``normal_rgb`` is the view's baked card normal map (canvas_opt.bake_material_maps) and
    ``mapping`` its texture mapping (texture UV -> view UV). ``strength`` (0..1): Normal map strength.
    ``plain``: the map for Normal bake off, an ordinary normal map of the card."""
    a, b = (_plain if plain else _relative)(mode, normal_rgb, mapping)
    return encode(*_weaken(a, b, strength, plain))


def _plain(mode: str, normal_rgb: np.ndarray, mapping) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) for Normal bake off: sideways and up the card, the rest toward the viewer."""
    if mode not in MODES or mode == 'off':
        raise ValueError(f'no normal map for mode {mode!r}')
    h, w = np.asarray(normal_rgb).shape[:2]
    if mode == 'dome':
        return _dome(mapping, h, w)
    d = _detail(normal_rgb)
    if mode == 'detail':
        return _limit(d[..., 0], -d[..., 1])
    # both: the dome as a unit vector (sideways, up the card, toward the viewer), plus what
    # the detail adds to a flat texel (one that points out of the card's face).
    a, b = _dome(mapping, h, w)
    c = np.sqrt(np.maximum(1.0 - a * a - b * b, 0.0))
    a = a + d[..., 0]
    b = b - d[..., 1]
    c = np.maximum(c + d[..., 2] - 1.0, 0.0)  # never to the far side of the card
    length = np.maximum(np.sqrt(a * a + b * b + c * c), 1e-12)
    return _limit(a / length, b / length)


def _relative(mode: str, normal_rgb: np.ndarray, mapping) -> tuple[np.ndarray, np.ndarray]:
    if mode not in MODES or mode == 'off':
        raise ValueError(f'no normal map for mode {mode!r}')
    h, w = np.asarray(normal_rgb).shape[:2]
    if mode == 'dome':
        return _dome(mapping, h, w)
    d = _detail(normal_rgb)
    if mode == 'detail':
        return _limit(d[..., 0], d[..., 2])
    # both: the dome as a unit vector (sideways, bake direction, toward the viewer), plus
    # what the detail adds to a flat texel.
    a, b = _dome(mapping, h, w)
    c = np.sqrt(np.maximum(1.0 - a * a - b * b, 0.0))
    a = a + d[..., 0]
    b = np.maximum(b + d[..., 2] - 1.0, 0.0)  # never against the bake's direction
    c = c + np.abs(d[..., 1])
    length = np.maximum(np.sqrt(a * a + b * b + c * c), 1e-12)
    return _limit(a / length, b / length)


def encode(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a, b) -> H x W x 3 uint8 as stored: R = x = a, G = y = -b."""
    out = np.empty(np.shape(a) + (3,), np.uint8)
    out[..., 0] = np.clip(np.floor((np.asarray(a) + 1.0) * 127.5 + 0.5), 0, 255)
    out[..., 1] = np.clip(np.floor((1.0 - np.asarray(b)) * 127.5 + 0.5), 0, 255)
    out[..., 2] = FLAT[2]
    return out


def decode(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stored texels -> (a, b)."""
    x = np.asarray(rgb, np.float64)
    return x[..., 0] / 127.5 - 1.0, 1.0 - x[..., 1] / 127.5


def game_normal(rgb, tangent, bitangent, normal, toward_viewer) -> np.ndarray:
    """The normal the game shades one texel with (before its camera clamp), for a vertex
    frame as the proxies store it. ``toward_viewer``: 1 on the face ``normal`` points out
    of, -1 on the other. For tests and for reasoning about a map."""
    x, y = (float(np.asarray(rgb)[i]) / 127.5 - 1.0 for i in (0, 1))
    z = float(np.sqrt(max(1.0 - x * x - y * y, 0.0))) * (1.0 if toward_viewer >= 0 else -1.0)
    n = x * np.asarray(tangent, float) + y * np.asarray(bitangent, float) + z * np.asarray(normal, float)
    return n / max(float(np.linalg.norm(n)), 1e-12)


def mip_chain(base: np.ndarray, smooth: bool = False) -> list[np.ndarray]:
    """Mip levels of a normal map (see the module text): directions averaged, lengths kept, or
    with ``smooth`` (Normal map filtering) the sideways part averaged without cancelling.
    Rust code: the Rust twin, checked against this one in check mode."""
    src = np.asarray(base, np.uint8)
    if src.ndim != 3 or src.shape[2] < 2:
        raise ValueError('normal map needs two channels')
    if smooth:
        return rust.twin(
            'normal_chain_smooth', lambda: rust.data_chain(src, normal=True, smooth=True), lambda: _smooth_chain(src)
        )
    return rust.twin('normal_chain', lambda: rust.data_chain(src, normal=True), lambda: _mip_chain(src))


def base_level(src: np.ndarray) -> np.ndarray:
    """The first level of mip_chain: the two stored channels and the flat third."""
    level = np.empty(src.shape[:2] + (3,), np.uint8)
    level[..., :2] = src[..., :2]
    level[..., 2] = FLAT[2]
    return level


def _mip_chain(src: np.ndarray) -> list[np.ndarray]:
    level = base_level(src)
    out = [level]
    a, b = decode(level)
    while a.shape[0] > 1 or a.shape[1] > 1:
        h, w = a.shape
        # Direct3D mip sizes: max(1, side >> 1), the unpaired last row/column of an odd side
        # left out (as dds._quads; textures in the Build atlas need not be powers of two).
        nh, nw = max(1, h // 2), max(1, w // 2)
        kh, kw = (1 if h == 1 else 2), (1 if w == 1 else 2)
        a, b = a[: nh * kh, : nw * kw], b[: nh * kh, : nw * kw]
        ys = [slice(dy, None, kh) for dy in range(kh)]
        xs = [slice(dx, None, kw) for dx in range(kw)]
        parts = [(a[y, x], b[y, x]) for y in ys for x in xs]
        mean_a = sum(p[0] for p in parts) / len(parts)
        mean_b = sum(p[1] for p in parts) / len(parts)
        mean_len = sum(np.sqrt(p[0] ** 2 + p[1] ** 2) for p in parts) / len(parts)
        got = np.sqrt(mean_a**2 + mean_b**2)
        scale = np.divide(mean_len, got, out=np.ones_like(got), where=got > 1e-6)
        a, b = _limit(mean_a * scale, mean_b * scale)
        out.append(encode(a, b))
    return out


def _smooth_chain(src: np.ndarray) -> list[np.ndarray]:
    """mip_chain with Normal map filtering: per 2 x 2 (as _mip_chain), the sideways part the mean
    of its size with the sign of its mean, the other two parts their means, made unit length."""
    level = base_level(src)
    out = [level]
    a, b = decode(level)
    c = np.sqrt(np.maximum(1.0 - a * a - b * b, 0.0))
    while a.shape[0] > 1 or a.shape[1] > 1:
        h, w = a.shape
        nh, nw = max(1, h // 2), max(1, w // 2)
        kh, kw = (1 if h == 1 else 2), (1 if w == 1 else 2)
        a, b, c = a[: nh * kh, : nw * kw], b[: nh * kh, : nw * kw], c[: nh * kh, : nw * kw]
        ys = [slice(dy, None, kh) for dy in range(kh)]
        xs = [slice(dx, None, kw) for dx in range(kw)]
        parts = [(a[y, x], b[y, x], c[y, x]) for y in ys for x in xs]
        mean_a = sum(p[0] for p in parts) / len(parts)
        mean_b = sum(p[1] for p in parts) / len(parts)
        mean_c = sum(p[2] for p in parts) / len(parts)
        size = sum(np.abs(p[0]) for p in parts) / len(parts)
        side = np.where(mean_a < 0.0, -size, size)
        length = np.maximum(np.sqrt(side * side + mean_b * mean_b + mean_c * mean_c), 1e-12)
        a, b, c = side / length, mean_b / length, mean_c / length
        out.append(encode(a, b))
    return out
