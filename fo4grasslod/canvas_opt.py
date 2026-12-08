"""Billboard canvas sizing, baking and card fitting.

Replaces the scored/knapsack optimizer in ``texture_opt``. Independent steps, none of
which feeds back into another:

1. ``plan_canvas``   visible proportions + base size -> POT canvas.
2. ``bake_view``     supersampled raster -> runtime texture for that canvas.
3. ``choose_shape``  silhouette -> 'quad' or 'triangle' (adaptive geometry, card trim off).
4. ``fit_card``      runtime texture + shape -> card polygon (card trim off).
   ``trim_card``     runtime texture -> shape, card polygon and the texture with the texels
                     the card gives up erased (card trim on; see cardfit.py).

Rules
-----
* One quality setting: the base size S (16..512). Every texture holds between S*S/2
  and S*S texels, in whichever power-of-two shape wastes the least for that view.
  Base 64 therefore allows 64x64, 128x32, 256x16, ... and 64x32, 128x16, ...
* Content is scaled uniformly, never stretched, and keeps a 1 px transparent border
  on all four sides of the base level. For a triangle reaching outside the texture
  that makes every clamped UV transparent; between the variations of a row it keeps
  bilinear filtering from mixing in the neighbour's edge texels (the reason quads have
  it too). Mip levels erase only the edge texels a card reads from outside
  (cardfit.clamp_footprint): nothing at all for quads.
* Every view has its own texture and is planned on its own.
* The canvas depends only on the view's visible proportions. Placement counts, other
  models, image content and card shape never change it.
* With card trim off the card shape depends only on the silhouette, so the base size
  never changes a mesh's vertex count. With card trim the shape is chosen from the two
  trimmed cards on the finished texture (variation 1 of each view).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image

from . import cardfit, rust, normalmap
from .billboard import _dilate, _dxt5_roundtrip_rgba, _order_for_mesh, _support_fit
from .dds import bleed_rgb, resolve_fant_keep_coverage_x4_any, write_bc5_levels, write_bc5_mipped, write_dxt5_mipped
from .defaults import BASE_SIZE as DEFAULT_BASE_SIZE, TRIANGLE_ALLOWANCE

BASE_SIZES = (16, 32, 64, 128, 256, 512)
BORDER = 1  # transparent clamp border, texels per side
MIN_SIDE = 4  # one BC3 block
ALPHA_THRESHOLD = 128
ALPHA_SAFETY_TEXELS = 1  # card polygons enclose opaque texels grown by this much
# (defaults.TRIANGLE_ALLOWANCE: a triangle replaces the tight quad when its area is at most this
# multiple of the quad's. Raising it gives more triangles and more overdraw; it never changes a texture.)

SHAPE_RECT = 'rect'  # axis-aligned rectangle around the visible texels
SHAPE_QUAD = 'quad'  # tight convex quad
SHAPE_TRIANGLE = 'triangle'
SHAPE_AUTO = 'auto'  # trim_card: quad or triangle, whichever trimmed card the allowance picks
TRIM_ROUNDS = 4  # re-checks of the compressed texture after erasing texels
SHAPE_GRID = 128  # silhouette resolution used to choose quad or triangle


@dataclass(slots=True, frozen=True)
class ViewContent:
    """Visible content of one rendered view."""

    crop: tuple[int, int, int, int]  # x0, y0, x1, y1 in raster pixels
    raster_width: int
    raster_height: int
    world_width: float  # visible size in world units
    world_height: float


@dataclass(slots=True, frozen=True)
class CanvasPlan:
    width: int
    height: int
    content_width: int
    content_height: int
    left: int
    top: int
    density: float  # content texels per world unit

    @property
    def content_fraction(self) -> float:
        return self.content_width * self.content_height / (self.width * self.height)

    @property
    def wasted_fraction(self) -> float:
        return 1.0 - self.content_fraction


@dataclass(slots=True, frozen=True)
class TextureMapping:
    """Normalized view coordinate -> normalized texture coordinate.

    tex_u = (view_u * scale_u - offset_u) / width, and the same for v.
    """

    scale_u: float
    scale_v: float
    offset_u: float
    offset_v: float
    width: int
    height: int

    def to_view(self, texture_uv: np.ndarray) -> np.ndarray:
        p = np.asarray(texture_uv, dtype=np.float64)
        out = np.empty_like(p)
        out[..., 0] = (p[..., 0] * self.width + self.offset_u) / self.scale_u
        out[..., 1] = (p[..., 1] * self.height + self.offset_v) / self.scale_v
        return out


@dataclass(slots=True, frozen=True)
class ViewCard:
    shape: str  # 'rect', 'quad' or 'triangle'
    position_uv: tuple[tuple[float, float], ...]  # normalized over the mesh bounds of the view
    texture_uv: tuple[tuple[float, float], ...]
    area_texels: float  # card area measured on the texture


@dataclass(slots=True)
class BakedView:
    content: ViewContent
    plan: CanvasPlan
    mapping: TextureMapping
    rgba: np.ndarray  # runtime diffuse, before BC3
    # Alpha after the coverage match and before Alpha boost, in the canvas (bake_view only).
    matched_alpha: np.ndarray | None = None


# --------------------------------------------------------------------------- planning


def visible_content(raster: np.ndarray, world_width: float, world_height: float) -> ViewContent:
    """Measure the visible part of a view raster that spans ``world_width`` x ``world_height``."""
    raster = np.asarray(raster)
    h, w = raster.shape[:2]
    found = _alpha_bounds(raster)
    if found is not None:
        # One raster pixel of safety so the area filter never starts on a cut edge.
        x0, y0 = max(0, found[0] - 1), max(0, found[1] - 1)
        x1, y1 = min(w, found[2] + 2), min(h, found[3] + 2)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    if world_width <= 0 or world_height <= 0:
        raise ValueError('degenerate view extent')
    return ViewContent((x0, y0, x1, y1), w, h, (x1 - x0) / w * float(world_width), (y1 - y0) / h * float(world_height))


def _alpha_bounds(raster: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x min, y min, x max, y max) of the texels with alpha above 0 (inclusive), or None.
    Rust code: the Rust twin, checked against this one in check mode."""
    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = perf_counter()
        try:
            got = rust.alpha_bounds(raster)
            err = ''
        except rust.Unavailable as e:
            got, err = False, str(e)
        tn = perf_counter() - t
        if use == 'on' and got is not False:
            rust.tally('visible_bounds', 'used', rust_seconds=tn)
            return got
    t = perf_counter()
    ys, xs = np.nonzero(raster[..., 3] > 0)
    found = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None
    if use != 'off':
        tp = perf_counter() - t
        if got is False:
            rust.tally('visible_bounds', 'python', tp, tn, err)
        else:
            detail = f'{got} for {found}' if got != found else ''
            rust.tally('visible_bounds', 'different' if detail else 'same', tp, tn, detail)
    return found


def canvas_shapes(base_size: int) -> list[tuple[int, int]]:
    """Every POT (width, height) holding between base*base/2 and base*base texels."""
    if base_size not in BASE_SIZES:
        raise ValueError(f'base size must be one of {BASE_SIZES}, got {base_size}')
    most = base_size * base_size
    out = []
    w = MIN_SIDE
    while w * MIN_SIDE <= most:
        for texels in (most // 2, most):
            h = texels // w
            if h >= MIN_SIDE and w * h == texels:
                out.append((w, h))
        w *= 2
    return out


def plan_canvas(
    world_width: float,
    world_height: float,
    base_size: int = DEFAULT_BASE_SIZE,
    shape: tuple[int, int] | None = None,
) -> CanvasPlan:
    """The allowed canvas that wastes the least for content of the given proportions.

    The content is fitted uniformly inside the 1 px border of each allowed canvas; the
    canvas with the largest share of content texels wins, the smaller one on a tie.
    ``shape`` (width, height) fixes the canvas instead (billboard variants share one).
    """
    if world_width <= 0 or world_height <= 0:
        raise ValueError('content size must be positive')
    best = None
    for w, h in [shape] if shape is not None else canvas_shapes(base_size):
        density = min((w - 2 * BORDER) / world_width, (h - 2 * BORDER) / world_height)
        filled = world_width * world_height * density * density / (w * h)
        key = (-round(filled, 9), w * h, -w)
        if best is None or key < best[0]:
            best = (key, w, h, density)
    _, w, h, density = best
    cw = int(min(w - 2 * BORDER, max(1, round(world_width * density))))
    ch = int(min(h - 2 * BORDER, max(1, round(world_height * density))))
    return CanvasPlan(w, h, cw, ch, (w - cw) // 2, (h - ch) // 2, float(density))


# ----------------------------------------------------------------------------- baking


def _mapping(content: ViewContent, plan: CanvasPlan) -> TextureMapping:
    x0, y0, x1, y1 = content.crop
    u0, u1 = x0 / content.raster_width, x1 / content.raster_width
    v0, v1 = y0 / content.raster_height, y1 / content.raster_height
    scale_u = plan.content_width / (u1 - u0)
    scale_v = plan.content_height / (v1 - v0)
    return TextureMapping(scale_u, scale_v, u0 * scale_u - plan.left, v0 * scale_v - plan.top, plan.width, plan.height)


def bake_view(raster: np.ndarray, content: ViewContent, plan: CanvasPlan, boost: float = 1.0) -> BakedView:
    """Resolve the visible crop of a supersampled view raster into its planned canvas.
    ``boost``: Alpha boost, 0..1 (dds.boost_alpha)."""
    x0, y0, x1, y1 = content.crop
    crop = np.asarray(raster[y0:y1, x0:x1], dtype=np.uint8)
    matched = []
    resolved = resolve_fant_keep_coverage_x4_any(
        crop, plan.content_width, plan.content_height, threshold=ALPHA_THRESHOLD, boost=boost, matched=matched
    )
    canvas = np.zeros((plan.height, plan.width, 4), dtype=np.uint8)
    rows = slice(plan.top, plan.top + plan.content_height)
    cols = slice(plan.left, plan.left + plan.content_width)
    canvas[rows, cols] = resolved
    alpha = np.zeros((plan.height, plan.width), dtype=np.uint8)
    alpha[rows, cols] = matched[0]
    return BakedView(content, plan, _mapping(content, plan), canvas, alpha)


def decode_runtime(rgba: np.ndarray, threshold: int = ALPHA_THRESHOLD) -> np.ndarray:
    """The texture as the game samples its base level (after BC3). Its transparent border
    must stay under ``threshold``, the in-game alpha cutoff."""
    decoded = _dxt5_roundtrip_rgba(rgba)
    edge = np.concatenate([decoded[0, :, 3], decoded[-1, :, 3], decoded[:, 0, 3], decoded[:, -1, 3]])
    if int(edge.max()) >= int(threshold):
        raise ValueError(f'transparent clamp border failed after BC3: alpha {int(edge.max())}')
    return decoded


# ----------------------------------------------------------------------- card fitting


def _box_resize(channel: np.ndarray, width: int, height: int, box: tuple[float, float, float, float]) -> np.ndarray:
    im = Image.fromarray(np.asarray(channel, dtype=np.float32), mode='F')
    return np.asarray(im.resize((width, height), Image.Resampling.BOX, box=box), dtype=np.float32)


def _polygon_area(poly: np.ndarray) -> float:
    p = np.asarray(poly, dtype=np.float64)
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) * 0.5)


def choose_shape(raster: np.ndarray, content: ViewContent, *, triangle_allowance: float = TRIANGLE_ALLOWANCE) -> str:
    """Quad or triangle for adaptive geometry, decided from the silhouette alone.

    The visible crop is reduced to a fixed grid at its world aspect, so the answer is
    the same at every base size. Returns the triangle when its area is at most
    ``triangle_allowance`` times the tight quad's.
    """
    x0, y0, x1, y1 = content.crop
    longest = max(content.world_width, content.world_height)
    gw = max(MIN_SIDE, int(round(SHAPE_GRID * content.world_width / longest)))
    gh = max(MIN_SIDE, int(round(SHAPE_GRID * content.world_height / longest)))
    visible = np.asarray(raster[y0:y1, x0:x1, 3] > 0, dtype=np.float32)
    covered = _box_resize(visible, gw, gh, (0.0, 0.0, float(x1 - x0), float(y1 - y0))) > 0
    safe = _dilate(np.pad(covered, ALPHA_SAFETY_TEXELS), ALPHA_SAFETY_TEXELS)
    _, quad_area = _support_fit(safe, 4, 32)
    _, triangle_area = _support_fit(safe, 3, 64, allow_outside=True)
    if quad_area is None or triangle_area is None:
        return SHAPE_QUAD
    return SHAPE_TRIANGLE if triangle_area <= quad_area * triangle_allowance else SHAPE_QUAD


def fit_card(
    decoded: np.ndarray, mapping: TextureMapping, shape: str = SHAPE_RECT, *, threshold: int = ALPHA_THRESHOLD
) -> ViewCard:
    """Fit a card of the given shape around the opaque texels of a runtime texture.

    The polygon encloses every opaque texel grown by one texel, so no visible texel
    can be cut. Triangles may reach outside the texture: the edge texels they read
    from out there are transparent (the base level's border, cardfit.clamp_footprint
    for the mip levels).
    """
    if shape not in (SHAPE_RECT, SHAPE_QUAD, SHAPE_TRIANGLE):
        raise ValueError(f'unknown card shape: {shape}')
    h, w = decoded.shape[:2]
    safe = _dilate(np.asarray(decoded[..., 3] >= int(threshold), dtype=bool), ALPHA_SAFETY_TEXELS)
    ys, xs = np.nonzero(safe)
    if len(xs):
        bx0, by0, bx1, by1 = xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h
    else:
        bx0, by0, bx1, by1 = 0.0, 0.0, 1.0, 1.0
    polygon = np.array([[bx0, by1], [bx1, by1], [bx1, by0], [bx0, by0]], dtype=np.float64)
    fitted = SHAPE_RECT
    if shape == SHAPE_TRIANGLE:
        tight, _ = _support_fit(safe, 3, 64, allow_outside=True)
        if tight is not None:
            polygon, fitted = tight, SHAPE_TRIANGLE
    elif shape == SHAPE_QUAD:
        tight, _ = _support_fit(safe, 4, 32)
        if tight is not None:
            polygon, fitted = tight, SHAPE_QUAD
    return _view_card(fitted, polygon, mapping, w, h)


def _view_card(shape: str, polygon: np.ndarray, mapping: TextureMapping, w: int, h: int) -> ViewCard:
    texture_uv = _order_for_mesh(np.asarray(polygon, dtype=np.float64))
    position_uv = mapping.to_view(texture_uv)
    return ViewCard(
        shape,
        tuple((float(u), float(v)) for u, v in position_uv),
        tuple((float(u), float(v)) for u, v in texture_uv),
        _polygon_area(texture_uv) * float(w * h),
    )


def _plain_shape(opaque: np.ndarray, triangle_allowance: float) -> str:
    safe = _dilate(opaque, ALPHA_SAFETY_TEXELS)
    _, quad_area = _support_fit(safe, 4, 32)
    _, triangle_area = _support_fit(safe, 3, 64, allow_outside=True)
    if quad_area is None or triangle_area is None:
        return SHAPE_QUAD
    return SHAPE_TRIANGLE if triangle_area <= quad_area * triangle_allowance else SHAPE_QUAD


def trim_card(
    rgba: np.ndarray,
    mapping: TextureMapping,
    shape: str = SHAPE_RECT,
    *,
    trim: str | float | None = None,
    threshold: int = ALPHA_THRESHOLD,
    triangle_allowance: float = TRIANGLE_ALLOWANCE,
) -> tuple[np.ndarray, np.ndarray, ViewCard, int]:
    """Fit the card of a finished texture, with card trim.

    Returns the texture (texels the card gives up erased), the texture as the game
    samples its base level, the card, and how many opaque texels were erased.

    ``trim`` is 'off' / 'light' / 'medium' / 'strong' (cardfit.TRIM_LEVELS). With trim the
    card may give up stray texels for a smaller card; those are erased, and the result is
    checked on the compressed texture: every texel still opaque lies inside the card with
    half a texel to spare, so a card edge only ever crosses transparent texels. ``shape`` SHAPE_AUTO picks the
    triangle when its trimmed card is at most ``triangle_allowance`` times the trimmed
    quad's. Without trim this is ``fit_card`` (SHAPE_AUTO is then decided on the texture
    with the plain fits)."""
    threshold = int(threshold)
    decoded = decode_runtime(rgba, threshold)
    h, w = decoded.shape[:2]
    opaque = decoded[..., 3] >= threshold
    lam = cardfit.trim_value(trim)
    fit = None
    if lam is not None:
        if shape == SHAPE_AUTO:
            tri = cardfit.trimmed_fit(opaque, SHAPE_TRIANGLE, lam, threshold=threshold)
            quad = cardfit.trimmed_fit(opaque, SHAPE_QUAD, lam, threshold=threshold)
            if tri is not None and quad is not None:
                fit = tri if tri.area <= quad.area * triangle_allowance else quad
        else:
            fit = cardfit.trimmed_fit(opaque, shape, lam, threshold=threshold)
    if fit is None:
        if shape == SHAPE_AUTO:
            shape = _plain_shape(opaque, triangle_allowance)
        return rgba, decoded, fit_card(decoded, mapping, shape, threshold=threshold), 0
    erased = 0
    if fit.drop.any():
        rgba = np.array(rgba, dtype=np.uint8, copy=True)
        cut = fit.drop
        for _ in range(TRIM_ROUNDS):
            rgba[cut] = 0
            erased += int(cut.sum())
            # Erasing changes how the blocks around those texels compress.
            decoded = decode_runtime(rgba, threshold)
            cut = (decoded[..., 3] >= threshold) & ~cardfit.shown(fit.polygon, h, w)
            if not cut.any():
                break
        else:
            # Compression keeps bringing texels back outside the card: enclose them all.
            return rgba, decoded, fit_card(decoded, mapping, fit.shape, threshold=threshold), erased
    return rgba, decoded, _view_card(fit.shape, fit.polygon, mapping, w, h), erased


# ------------------------------------------------------------------- texture writing


def bake_material_maps(
    view: BakedView, diffuse_raster: np.ndarray, normal_raster: np.ndarray, specular_raster: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normal and smooth/spec maps in exactly the diffuse view's layout.

    Averages are weighted by visible coverage so empty raster pixels neither flatten
    edge normals nor darken smooth/spec.
    """
    plan = view.plan
    cw, ch = plan.content_width, plan.content_height
    box = tuple(float(x) for x in view.content.crop)
    # Rust code: the Rust twin, checked against this one in check mode.
    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = perf_counter()
        try:
            got = rust.material_maps(diffuse_raster, normal_raster, specular_raster, box, cw, ch)
        except rust.Unavailable as e:
            err = str(e)
        tn = perf_counter() - t
        if use == 'on' and got is not None:
            rust.tally('material_maps', 'used', rust_seconds=tn)
            return _material_canvas(plan, *got)
    t = perf_counter()
    maps = _material_maps(diffuse_raster, normal_raster, specular_raster, box, cw, ch)
    if use != 'off':
        tp = perf_counter() - t
        if got is None:
            rust.tally('material_maps', 'python', tp, tn, err)
        else:
            differ = sum(int(np.count_nonzero(a != b)) for a, b in zip(maps, got))
            detail = f'{differ} of {2 * maps[0].size} values ({cw}x{ch})' if differ else ''
            rust.tally('material_maps', 'different' if differ else 'same', tp, tn, detail)
    return _material_canvas(plan, *maps)


def _material_canvas(plan: CanvasPlan, normal_content: np.ndarray, specular_content: np.ndarray):
    """The content's normal and smooth/spec maps placed in their canvas (flat normal and no
    smooth/spec around them)."""
    normal = np.empty((plan.height, plan.width, 3), np.uint8)
    normal[...] = (128, 128, 255)
    specular = np.zeros((plan.height, plan.width, 3), np.uint8)
    rows = slice(plan.top, plan.top + plan.content_height)
    cols = slice(plan.left, plan.left + plan.content_width)
    normal[rows, cols] = normal_content
    specular[rows, cols] = specular_content
    return normal, specular


def _material_maps(diffuse_raster, normal_raster, specular_raster, box, cw: int, ch: int):
    """The content's normal and smooth/spec maps (ch x cw x 3 uint8) of ``bake_material_maps``."""
    coverage = diffuse_raster[..., 3].astype(np.float32) / 255.0
    weight = _box_resize(coverage, cw, ch, box)
    valid = weight > 1e-6

    def weighted(channels: np.ndarray) -> np.ndarray:
        out = np.zeros((ch, cw, channels.shape[2]), np.float32)
        for i in range(channels.shape[2]):
            num = _box_resize(channels[..., i] * coverage, cw, ch, box)
            out[..., i] = np.divide(num, weight, out=np.zeros_like(num), where=valid)
        return out

    n = weighted(normal_raster[..., :3].astype(np.float32) / 127.5 - 1.0)
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 1e-8)
    n[~valid] = (0.0, 0.0, 1.0)
    s = weighted(specular_raster[..., :3].astype(np.float32))
    return (
        np.clip(np.floor((n + 1.0) * 127.5 + 0.5), 0, 255).astype(np.uint8),
        np.clip(np.floor(s + 0.5), 0, 255).astype(np.uint8),
    )


def write_view_textures(
    diffuse_path: str | Path,
    view: BakedView,
    *,
    specular: np.ndarray | None = None,
    normal: np.ndarray | None = None,
    threshold: int = ALPHA_THRESHOLD,
    polygons=None,
    smooth_normals: bool = False,
) -> list[float]:
    """Write ``<name>.dds`` and, when given, ``<name>_s.dds`` and ``<name>_n.dds`` (without a
    normal map the cards use the shared one, atlas.write_shared_normal).

    ``normal`` is a map of normalmap.relative_map, in the texture's layout; ``smooth_normals``
    picks its mip rule (Normal map filtering, normalmap.mip_chain).

    ``threshold`` is the in-game alpha cutoff the mip chain preserves coverage at.
    ``polygons`` are the card polygons drawn from this texture, in its UV space: each mip
    level then erases only the edge texels those cards read from outside the texture
    (nothing when no card leaves it). Without them every level keeps a transparent frame."""
    path = Path(diffuse_path)
    if polygons is None:
        coverage = write_dxt5_mipped(path, view.rgba, threshold=int(threshold), transparent_border=True)
    else:
        erase = cardfit.footprint_eraser(polygons, threshold=int(threshold))
        coverage = write_dxt5_mipped(path, view.rgba, threshold=int(threshold), erase=erase)
    # Empty texels of the smooth/spec map take the values of the visible edge (edge padding),
    # so filtering and its mips keep the edge values instead of fading to black.
    if specular is not None:
        visible = view.rgba[..., 3] > 0
        write_bc5_mipped(path.with_name(path.stem + '_s' + path.suffix), bleed_rgb(specular, visible))
    if normal is not None:
        # Empty texels take the directions of the visible edge too, for the same reason.
        seen = view.rgba[..., 3] > 0
        write_bc5_levels(
            path.with_name(path.stem + '_n' + path.suffix),
            normalmap.mip_chain(bleed_rgb(normal, seen), smooth=smooth_normals),
        )
    return coverage
