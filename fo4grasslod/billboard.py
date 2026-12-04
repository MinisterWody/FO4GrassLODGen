from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import io
import functools
import itertools
import numpy as np
from PIL import Image

from .source_nif import SourceMesh
from .materials import MaterialRecord, staged_path
from .quality import DIAGONAL_VIEWS, VIEW_FRAMES

ANALYSIS_RENDER_MIN = 1024
ANALYSIS_RENDER_MAX = 2048
# The game's textures are DDS files, and no other Pillow decoder is let near the bytes a mod
# supplies: a file that is not DDS fails as unreadable (the game would not show it either).
GAME_TEXTURE_FORMATS = ('DDS',)


def default_view(mesh: SourceMesh) -> str:
    """The view that shows the model's wider side: 'Y' unless the model is deeper than wide."""
    ext = mesh.bounds_max - mesh.bounds_min
    return 'Y' if ext[0] >= ext[1] else 'X'


# Split blades by arm: a triangle within this angle of horizontal faces no arm in
# particular and is drawn on all of them, as before.
SORT_FLAT_DEGREES = 3.0


def blades_for_view(mesh: SourceMesh, view: str, views) -> SourceMesh:
    """The model with only the triangles that face ``view``'s way more than any other of ``views``.

    Split blades by arm: every card arm renders the blades (source triangles) most nearly parallel
    to it, judged by the horizontal part of the triangle's normal against each arm's normal (both
    sides of a blade count the same). A blade halfway between two arms is drawn on both, a blade
    lying flat on all. Vertices are kept, so the view's bounds and the card are where they were.
    With nothing left for the view the model is returned whole.

    Why: a vanilla grass model is itself 7 to 16 alpha-tested planes, and in the game each plane's
    lit and backlit sides change over at that plane's angle to the viewer. With every blade on
    both arms the whole arm changes over at once, at the arm's angle; that is the step between
    the two arms. With the blades sorted, each changes over near its own angle, and the two arms'
    blades lie among each other on screen as the real planes do (see normal-layout-bench)."""
    names = [str(v).upper() for v in views]
    if len(names) < 2 or str(view).upper() not in names:
        return mesh
    P = np.asarray(mesh.vertices, np.float64)
    T = np.asarray(mesh.triangles, np.int64)
    if len(T) == 0:
        return mesh
    g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    full = np.linalg.norm(g, axis=1)
    gh = g[:, :2]
    flat = np.linalg.norm(gh, axis=1) <= np.sin(np.radians(SORT_FLAT_DEGREES)) * full
    normals = np.array([VIEW_FRAMES[v].normal for v in names], np.float64)
    facing = np.abs(gh @ normals.T)  # triangles x views
    best = facing.max(axis=1)
    mine = facing[:, names.index(str(view).upper())]
    keep = flat | (full <= 0) | (mine >= best - 1e-6 * np.maximum(full, 1e-12))
    if keep.all() or not (keep & ~flat).any():
        return mesh
    return replace(mesh, triangles=np.asarray(mesh.triangles)[keep])


def project_view(mesh: SourceMesh, view: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Per-vertex horizontal and depth coordinates of a view, and the horizontal bounds.

    The view image spans ``hmin..hmax`` left to right; of two fragments the one with
    the larger depth coordinate is in front. 'Y' and 'X' read the mesh axes directly.
    The diagonal views project onto their own directions and take their bounds from
    the projected vertices, which is tighter than projecting the axis-aligned box.
    """
    v = mesh.vertices
    if view == 'Y':
        return v[:, 0], v[:, 1], float(mesh.bounds_min[0]), float(mesh.bounds_max[0])
    if view == 'X':
        return v[:, 1], v[:, 0], float(mesh.bounds_min[1]), float(mesh.bounds_max[1])
    if view in DIAGONAL_VIEWS:
        frame = VIEW_FRAMES[view]
        # Projected in double precision, then kept in single like the mesh axes are.
        xy = np.asarray(v[:, :2], dtype=np.float64)
        horiz = (xy @ np.asarray(frame.tangent, dtype=np.float64)).astype(np.float32)
        depth = (xy @ np.asarray(frame.toward, dtype=np.float64)).astype(np.float32)
        return horiz, depth, float(horiz.min()), float(horiz.max())
    raise ValueError(f'unsupported billboard view axis: {view}')


def view_plane(mesh: SourceMesh, view: str) -> tuple[float, float, float]:
    """Where the card plane of a view stands: (center_x, center_y, width).

    The plane spans the view's horizontal bounds and sits at the middle of the model's
    depth in that view. For 'Y' and 'X' the centre is the centre of the bounding box.
    """
    horiz, depth, hmin, hmax = project_view(mesh, view)
    frame = VIEW_FRAMES[view]
    along = (hmin + hmax) * 0.5
    back = (float(depth.min()) + float(depth.max())) * 0.5
    return (
        along * frame.tangent[0] + back * frame.toward[0],
        along * frame.tangent[1] + back * frame.toward[1],
        hmax - hmin,
    )


def effective_source_texel_footprint(
    mesh: SourceMesh, material: MaterialRecord, tex_width: int, tex_height: int
) -> float:
    """Estimate the highest authored texture detail frequency actually used by the mesh.

    The metric is the largest transformed UV span of any source triangle, measured in
    source texels. Clamp semantics are applied before measuring non-tiled axes; tiled
    axes retain spans beyond 0..1 because repeated texture periods increase frequency.
    """
    if tex_width <= 0 or tex_height <= 0 or len(mesh.triangles) == 0:
        return 0.0
    uv = np.asarray(mesh.uvs, dtype=np.float64).copy()
    uv[:, 0] = uv[:, 0] * material.u_scale + material.u_offset
    uv[:, 1] = uv[:, 1] * material.v_scale + material.v_offset
    if not material.tile_u:
        uv[:, 0] = np.clip(uv[:, 0], 0.0, 1.0)
    if not material.tile_v:
        uv[:, 1] = np.clip(uv[:, 1], 0.0, 1.0)
    tuv = uv[np.asarray(mesh.triangles, dtype=np.int64)]
    spans = tuv.max(axis=1) - tuv.min(axis=1)
    eff_u = float(spans[:, 0].max(initial=0.0) * tex_width)
    eff_v = float(spans[:, 1].max(initial=0.0) * tex_height)
    return max(eff_u, eff_v)


def select_analysis_render_size(
    mesh: SourceMesh, material: MaterialRecord, staging_root: str | Path
) -> tuple[int, int, int, float]:
    """Choose a deterministic high-resolution analysis raster from effective source detail.

    1024 is the quality floor; meshes using more than 1024 source texels across any
    source triangle render at 2048. The cap prevents large atlas textures from making
    billboard generation unbounded.
    """
    if not material.diffuse:
        raise ValueError(f'no diffuse for {material.resource}')
    tex_path = staged_path(staging_root, material.diffuse)
    if not tex_path.exists():
        raise FileNotFoundError(tex_path)
    with Image.open(tex_path, formats=GAME_TEXTURE_FORMATS) as im:
        tw, th = map(int, im.size)
    effective = effective_source_texel_footprint(mesh, material, tw, th)
    size = ANALYSIS_RENDER_MIN if effective <= ANALYSIS_RENDER_MIN else ANALYSIS_RENDER_MAX
    return int(size), tw, th, float(effective)


BLEND_COVERAGE_THRESHOLD = 128
# Rows of a triangle's bounding box rasterised at a time (bounds the size of temporaries).
RASTER_BAND_ROWS = 256


def source_alpha_threshold(mesh: SourceMesh, material: MaterialRecord) -> int | None:
    """Alpha threshold that decides which source fragments are visible, or None for opaque.

    Alpha-tested sources use their threshold (the NIF's NiAlphaProperty, else the BGSM's
    AlphaTestRef). An alpha-blended source without an alpha test is drawn by the game with
    soft edges; LOD cards are alpha-tested, so its coverage is taken where alpha reaches the
    material's AlphaTestRef (128 when that is unset). Only an opaque source covers every
    fragment it draws.
    """
    if mesh.nif_alpha_threshold is not None:
        return int(mesh.nif_alpha_threshold)
    if material.alpha_test:
        return int(material.alpha_ref)
    if getattr(material, 'alpha_blend', False):
        ref = int(material.alpha_ref)
        return ref if 0 < ref < 255 else BLEND_COVERAGE_THRESHOLD
    return None


def _dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        p = np.pad(out, 1, mode='constant', constant_values=False)
        h, w = out.shape
        nxt = np.zeros_like(out)
        for dy in range(3):
            for dx in range(3):
                nxt |= p[dy : dy + h, dx : dx + w]
        out = nxt
    return out


def _mask_corner_points(mask: np.ndarray) -> np.ndarray:
    """Return full texel-corner points for every protected texel in normalized UV space."""
    ys, xs = np.where(mask)
    if not len(xs):
        return np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float64)
    h, w = mask.shape
    pts = np.empty((len(xs) * 4, 2), np.float64)
    pts[0::4] = np.column_stack([xs / w, ys / h])
    pts[1::4] = np.column_stack([(xs + 1) / w, ys / h])
    pts[2::4] = np.column_stack([(xs + 1) / w, (ys + 1) / h])
    pts[3::4] = np.column_stack([xs / w, (ys + 1) / h])
    return pts


@functools.cache
def _support_fit_tables(vertex_count: int, directions: int):
    if vertex_count not in (3, 4):
        raise ValueError(vertex_count)
    if directions % 4:
        raise ValueError('support direction count must be divisible by four')
    angles = np.arange(directions, dtype=np.float64) * (2.0 * np.pi / directions)
    normals = np.column_stack([np.cos(angles), np.sin(angles)])
    combos = []
    for c in itertools.combinations(range(directions), vertex_count):
        gaps = [c[i + 1] - c[i] for i in range(vertex_count - 1)] + [c[0] + directions - c[-1]]
        # A bounded convex polygon requires no gap of 180 degrees or more between
        # successive outward support normals.
        if max(gaps) < directions / 2:
            combos.append(c)
    C = np.asarray(combos, dtype=np.int16)
    A = C
    B = np.roll(C, -1, axis=1)
    ni = normals[A]
    nj = normals[B]
    det = ni[..., 0] * nj[..., 1] - ni[..., 1] * nj[..., 0]
    ax = nj[..., 1] / det
    bx = -ni[..., 1] / det
    ay = -nj[..., 0] / det
    by = ni[..., 0] / det
    return normals, C, A, B, ax, bx, ay, by


def _support_fit(
    mask: np.ndarray, vertex_count: int, directions: int, *, allow_outside: bool = False
) -> tuple[np.ndarray | None, float | None]:
    """Fit a convex enclosing triangle/quad from sampled support-line directions.

    Every selected side is a support line of the protected texel-corner set, so the
    resulting polygon is conservative by construction: it cannot clip a protected texel.
    The search is vectorized and dependency-free; 32 directions for quads and 64 for
    triangles are much finer than needed for a 64x64 source mask while keeping bake time tiny.
    """
    points = _mask_corner_points(mask)
    normals, C, A, B, ax, bx, ay, by = _support_fit_tables(vertex_count, directions)
    support = (points @ normals.T).max(axis=0)
    hi = support[A]
    hj = support[B]
    x = ax * hi + bx * hj
    y = ay * hi + by * hj

    if allow_outside:
        idx = np.arange(len(C), dtype=np.int64)
    else:
        # Quads remain inside the source raster so their lossless crop is ordinary.
        valid = (
            (x >= -1e-8).all(axis=1)
            & (x <= 1.0 + 1e-8).all(axis=1)
            & (y >= -1e-8).all(axis=1)
            & (y <= 1.0 + 1e-8).all(axis=1)
        )
        idx = np.flatnonzero(valid)
    if not len(idx):
        return None, None

    # Some support lines can be redundant. Reject an adjacent-line intersection if
    # another selected half-plane clips it; otherwise it is not the intended k-gon.
    xv = x[idx]
    yv = y[idx]
    cv = C[idx]
    nsel = normals[cv]
    vals = xv[:, :, None] * nsel[:, None, :, 0] + yv[:, :, None] * nsel[:, None, :, 1]
    lim = support[cv][:, None, :] + 1e-7
    ok = (vals <= lim).all(axis=(1, 2))
    idx = idx[ok]
    if not len(idx):
        return None, None

    xv = x[idx]
    yv = y[idx]
    areas = 0.5 * np.abs((xv * np.roll(yv, -1, axis=1) - yv * np.roll(xv, -1, axis=1)).sum(axis=1))
    j_local = int(np.argmin(areas))
    j = int(idx[j_local])
    poly = np.column_stack([x[j], y[j]])
    if not allow_outside:
        poly = np.clip(poly, 0.0, 1.0)
    return poly, float(areas[j_local])


def _order_for_mesh(poly: np.ndarray) -> np.ndarray:
    # Sort cyclically, then rotate to a stable lower-left-ish starting vertex.
    c = poly.mean(axis=0)
    ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
    cyc = poly[np.argsort(ang)]
    start = max(range(len(cyc)), key=lambda i: (cyc[i, 1], -cyc[i, 0]))
    return np.roll(cyc, -start, axis=0)


def _dxt5_roundtrip_rgba(rgba: np.ndarray) -> np.ndarray:
    """Encode/decode one DXT5 base level so silhouette fitting sees the alpha mask
    the current runtime texture actually presents after block compression."""
    bio = io.BytesIO()
    Image.fromarray(np.asarray(rgba, dtype=np.uint8), 'RGBA').save(bio, format='DDS', pixel_format='DXT5')
    bio.seek(0)
    with Image.open(bio, formats=['DDS']) as im:
        return np.array(im.convert('RGBA'), dtype=np.uint8, copy=True)


def _normalize_field(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    ln = np.linalg.norm(a, axis=-1, keepdims=True)
    out = np.divide(a, ln, out=np.zeros_like(a), where=ln > 1e-8)
    if fallback is not None:
        bad = ln[..., 0] <= 1e-8
        if bad.any():
            out[bad] = np.asarray(fallback, dtype=np.float32)
    return out


# Decoded source textures, by file. Every view and variation of a model renders from the
# same three files; decoding them once per render was about 8% of the bake.
TEXTURE_CACHE_FILES = 6


def _file_key(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return (str(path), st.st_mtime_ns, st.st_size)


# Decoded textures shared between the bake's processes: a worker that decodes a
# texture writes its bytes here, and the others read them back instead of decoding the DDS
# again (a 2048 x 2048 BC3 takes about 120 ms to decode and 3 ms to read). The folder is in the
# staging folder, so it goes with it. None: every process decodes for itself.
_SPILL: dict = {'dir': None}


def spill_textures(directory) -> None:
    """Share decoded textures through ``directory`` (None: do not)."""
    _SPILL['dir'] = Path(directory) if directory else None


def _spill_file(key: tuple[str, int, int], mode: str) -> Path | None:
    d = _SPILL['dir']
    if d is None:
        return None
    import hashlib

    return d / f'{hashlib.sha1(repr((key, mode)).encode()).hexdigest()}.npy'


def rgb_to_rgbx(rgb: np.ndarray) -> np.ndarray:
    """RGB bytes (h, w, 3) as (h, w, 4) with a fourth byte of 255.

    One pass: every texel's four bytes are read as one little-endian word starting
    at its red byte (the next texel's red rides in the top byte) and the top byte set. A
    strided copy into an (h, w, 4) array took about four times as long (20 ms for 2048 x 2048),
    and the GPU renderer made one for every normal and specular map it sent."""
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w = rgb.shape[:2]
    n = h * w
    out = np.empty((h, w, 4), np.uint8)
    if n == 0:
        return out
    words = out.reshape(n, 4).view('<u4').reshape(n)
    if n > 1:
        # the last texel's word would read a byte past the end, so it is done by itself
        np.bitwise_or(
            np.ndarray((n - 1,), dtype='<u4', buffer=rgb, strides=(3,)), np.uint32(0xFF000000), out=words[:-1]
        )
    out[-1, -1, :3] = rgb[-1, -1]
    out[-1, -1, 3] = 255
    return out


@functools.lru_cache(maxsize=TEXTURE_CACHE_FILES)
def _cached_texture(key: tuple[str, int, int], mode: str) -> np.ndarray:
    spill = _spill_file(key, mode)
    if spill is not None:
        try:
            out = np.load(spill, allow_pickle=False)
            if out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == len(mode):
                out.setflags(write=False)
                return out
        except (OSError, ValueError, EOFError):
            pass
    with Image.open(key[0], formats=GAME_TEXTURE_FORMATS) as im:
        if mode == 'RGBX':
            out = rgb_to_rgbx(np.asarray(im.convert('RGB'), dtype=np.uint8))
        else:
            out = np.asarray(im.convert(mode), dtype=np.uint8)
    if spill is not None:
        import os

        try:
            spill.parent.mkdir(parents=True, exist_ok=True)
            tmp = spill.with_name(f'{spill.stem}.{os.getpid()}.tmp')
            with open(tmp, 'wb') as f:
                np.save(f, np.ascontiguousarray(out), allow_pickle=False)
            os.replace(tmp, spill)
        except OSError:
            pass  # (another process wrote it, or the disk is full: this only saves time)
    out.setflags(write=False)
    return out


def _load_texture(path: Path, mode: str) -> np.ndarray:
    """A source texture as RGBA, RGB or RGBX (RGB with a fourth byte of 255) bytes (shared,
    read-only)."""
    return _cached_texture(_file_key(path), mode)


@functools.lru_cache(maxsize=2)
def _cached_alpha_planes(key: tuple[str, int, int], alpha_mul: float, threshold: float):
    a = _cached_texture(key, 'RGBA')[..., 3]
    # The largest alpha among the four texels of the bilinear sample whose top-left texel
    # this is. A sample cannot reach the threshold where even that does not.
    m = a.copy()
    m[:, :-1] = np.maximum(m[:, :-1], a[:, 1:])
    m2 = m.copy()
    m2[:-1] = np.maximum(m2[:-1], m[1:])
    could = m2.astype(np.float64) * alpha_mul >= threshold
    return np.ascontiguousarray(a, dtype=np.float32).ravel(), could.ravel()


def _wrap(u: np.ndarray, tile: bool) -> np.ndarray:
    # u - floor(u) is np.mod(u, 1.0) for these values and several times faster.
    return (u - np.floor(u)) if tile else np.clip(u, 0.0, 1.0)


def _bilinear_setup(u: np.ndarray, v: np.ndarray, w: int, h: int, tile_u: bool, tile_v: bool):
    """Flat texel index of the top-left texel of each sample, the steps to its right and lower
    neighbours, and the two weights. Shared by every texture of that size."""
    x = _wrap(u, tile_u) * (w - 1)
    y = _wrap(v, tile_v) * (h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    i00 = y0.astype(np.int64) * w + x0
    dx = (np.minimum(x0 + 1, w - 1) - x0).astype(np.int64)
    dy = (np.minimum(y0 + 1, h - 1) - y0).astype(np.int64) * w
    return i00, dx, dy, x - x0, y - y0


def _bilinear(tex: np.ndarray, channels: slice, setup) -> np.ndarray:
    i00, dx, dy, fx, fy = setup
    fx, fy = fx[:, None], fy[:, None]
    t = tex.reshape(-1, tex.shape[2])[:, channels]
    a = t[i00].astype(np.float32) * (1 - fx) + t[i00 + dx].astype(np.float32) * fx
    b = t[i00 + dy].astype(np.float32) * (1 - fx) + t[i00 + dy + dx].astype(np.float32) * fx
    return a * (1 - fy) + b * fy


def _alpha_test(planes, w: int, h: int, u, v, tile_u: bool, tile_v: bool, alpha_mul: float, threshold) -> np.ndarray:
    """Bilinear alpha * alpha_mul >= threshold, reading texels only where that can be true
    (most samples of a grass texture fall on fully transparent texels)."""
    alpha_flat, could = planes
    x = _wrap(u, tile_u) * (w - 1)
    y = _wrap(v, tile_v) * (h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    i00 = y0.astype(np.int64) * w + x0
    cand = could[i00]
    out = np.zeros(len(u), bool)
    if not cand.any():
        return out
    # The same arithmetic as _bilinear_setup and _bilinear, for the candidates only.
    x, y, x0, y0, i00 = x[cand], y[cand], x0[cand], y0[cand], i00[cand]
    dx = (np.minimum(x0 + 1, w - 1) - x0).astype(np.int64)
    dy = (np.minimum(y0 + 1, h - 1) - y0).astype(np.int64) * w
    fx = x - x0
    fy = y - y0
    a = alpha_flat[i00] * (1 - fx) + alpha_flat[i00 + dx] * fx
    b = alpha_flat[i00 + dy] * (1 - fx) + alpha_flat[i00 + dy + dx] * fx
    alpha = a * (1 - fy) + b * fy
    alpha *= alpha_mul
    out[cand] = alpha >= threshold
    return out


SHADE_CHUNK = 1 << 17  # visible pixels shaded at a time: bounds the float temporaries


def rasterize_material_maps(
    mesh: SourceMesh,
    material: MaterialRecord,
    staging_root: str | Path,
    size: int = 512,
    view_axis: str | None = None,
    occluder=None,
    extra: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Render diffuse coverage plus billboard-space FO4 normal/specular maps.

    Source `_n` samples are decoded in the source vertex tangent basis, transformed
    into model space, then re-expressed in the selected billboard plane's tangent
    basis. Missing normal maps fall back to the authored interpolated vertex normal.
    FO4's source lighting shader interprets smooth/spec as packed masks combined
    with BGSM scalars: R *= SpecularMult and G *= Smoothness. xLODGen's final object
    LOD material normalizes both corresponding shader scalars to 1, so this stage
    compiles the effective dry material values into R/G before any resize/mip work.
    Visibility/alpha testing and depth selection are shared by all three outputs.

    Two passes (the output is byte for byte that of the one-pass rasteriser,
    tests/reference_raster.py). Visibility: for every triangle, depth then alpha test, keeping
    per pixel the triangle and two barycentric weights of the fragment that wins. Shading:
    every visible pixel once, from those.

    ``occluder`` (ao.py, optional): ``extra['ao']`` then receives the openness of every
    visible pixel's point on the model (size x size uint8, 255 = open, also where nothing
    is drawn). The three maps do not depend on it.
    """
    if not material.diffuse:
        raise ValueError(f'no diffuse for {material.resource}')
    dpath = staged_path(staging_root, material.diffuse)
    if not dpath.exists():
        raise FileNotFoundError(dpath)
    diffuse = _load_texture(dpath, 'RGBA')

    normal_tex = None
    if material.normal:
        p = staged_path(staging_root, material.normal)
        if p.exists():
            normal_tex = _load_texture(p, 'RGB')
    spec_tex = None
    if material.specular and material.specular_enabled:
        p = staged_path(staging_root, material.specular)
        if p.exists():
            spec_tex = _load_texture(p, 'RGB')

    v = mesh.vertices
    uv = mesh.uvs
    axis = (view_axis or default_view(mesh)).upper()
    horiz, depth, hmin, hmax = project_view(mesh, axis)
    # Canonical billboard basis: +U, +V (image-down), front normal, with T x B = N.
    #   Y view: +X x -Z = +Y.   X view: +U is +Y, so the matching front normal is -X.
    #   D1 and D2 are those two bases turned 45 degrees about Z.
    frame = VIEW_FRAMES[axis]
    target_t = np.array([frame.tangent[0], frame.tangent[1], 0], np.float32)
    target_b = np.array([0, 0, -1], np.float32)
    target_n = np.array([frame.normal[0], frame.normal[1], 0], np.float32)
    zmin, zmax = float(mesh.bounds_min[2]), float(mesh.bounds_max[2])
    if hmax <= hmin or zmax <= zmin:
        raise ValueError('degenerate projection')
    px = (horiz - hmin) / (hmax - hmin) * (size - 1)
    py = (zmax - v[:, 2]) / (zmax - zmin) * (size - 1)
    screen = np.column_stack([px, py]).astype(np.float32)

    threshold = source_alpha_threshold(mesh, material)
    source_alpha_test = threshold is not None
    tint = getattr(mesh, 'vertex_colors', None)
    alpha_mul = float(np.clip(material.alpha, 0, 1))
    uv2 = uv.copy()
    uv2[:, 0] = uv2[:, 0] * material.u_scale + material.u_offset
    uv2[:, 1] = uv2[:, 1] * material.v_scale + material.v_offset
    th, tw = diffuse.shape[:2]
    planes = _cached_alpha_planes(_file_key(dpath), alpha_mul, float(threshold)) if source_alpha_test else None

    # ---- visibility: the winning fragment of every pixel
    zbuf = np.full((size, size), -np.inf, np.float32)
    tri_buf = np.full((size, size), -1, np.int32)
    w0_buf = np.zeros((size, size), np.float32)
    w1_buf = np.zeros((size, size), np.float32)
    tris = mesh.triangles.astype(np.int64)
    for ti, ids in enumerate(tris):
        p = screen[ids]
        tuv = uv2[ids]
        dep = depth[ids]
        minx = max(0, int(np.floor(p[:, 0].min())))
        maxx = min(size - 1, int(np.ceil(p[:, 0].max())))
        miny = max(0, int(np.floor(p[:, 1].min())))
        maxy = min(size - 1, int(np.ceil(p[:, 1].max())))
        if minx > maxx or miny > maxy:
            continue
        x0, y0 = p[0]
        x1, y1 = p[1]
        x2, y2 = p[2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(float(den)) < 1e-8:
            continue
        fx = (np.arange(minx, maxx + 1, dtype=np.int64).astype(np.float32) + 0.5)[None, :]
        # The bounding box is walked in bands of rows (bounds the size of temporaries);
        # everything after the inside test is computed for the pixels that need it only.
        for band in range(miny, maxy + 1, RASTER_BAND_ROWS):
            band_end = min(maxy, band + RASTER_BAND_ROWS - 1)
            fy = (np.arange(band, band_end + 1, dtype=np.int64).astype(np.float32) + 0.5)[:, None]
            w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den
            w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            if not inside.any():
                continue
            iy, ix = np.nonzero(inside)
            w0 = w0[iy, ix]
            w1 = w1[iy, ix]
            w2 = w2[iy, ix]
            gy = iy + band
            gx = ix + minx
            idepth = w0 * dep[0] + w1 * dep[1] + w2 * dep[2]
            keep = idepth >= zbuf[gy, gx]
            if not keep.any():
                continue
            if not keep.all():
                w0, w1, w2, gy, gx, idepth = (x[keep] for x in (w0, w1, w2, gy, gx, idepth))
            if source_alpha_test:
                # Alpha alone decides visibility; colour is sampled for visible pixels only.
                uu = w0 * tuv[0, 0] + w1 * tuv[1, 0] + w2 * tuv[2, 0]
                vv = w0 * tuv[0, 1] + w1 * tuv[1, 1] + w2 * tuv[2, 1]
                keep = _alpha_test(planes, tw, th, uu, vv, material.tile_u, material.tile_v, alpha_mul, threshold)
                if not keep.any():
                    continue
                if not keep.all():
                    w0, w1, gy, gx, idepth = (x[keep] for x in (w0, w1, gy, gx, idepth))
            zbuf[gy, gx] = idepth
            tri_buf[gy, gx] = ti
            w0_buf[gy, gx] = w0
            w1_buf[gy, gx] = w1

    # ---- shading: every visible pixel once
    dout = np.zeros((size, size, 4), np.uint8)
    nout = np.empty((size, size, 3), np.uint8)
    nout[...] = [128, 128, 255]
    sout = np.zeros((size, size, 3), np.uint8)
    aout = np.full((size, size), 255, np.uint8) if occluder is not None else None
    all_y, all_x = np.nonzero(tri_buf >= 0)
    for first in range(0, len(all_y), SHADE_CHUNK):
        gy, gx = all_y[first : first + SHADE_CHUNK], all_x[first : first + SHADE_CHUNK]
        ids = tris[tri_buf[gy, gx]]
        a, b, c = ids[:, 0], ids[:, 1], ids[:, 2]
        w0 = w0_buf[gy, gx]
        w1 = w1_buf[gy, gx]
        w2 = 1.0 - w0 - w1
        uu = w0 * uv2[a, 0] + w1 * uv2[b, 0] + w2 * uv2[c, 0]
        vv = w0 * uv2[a, 1] + w1 * uv2[b, 1] + w2 * uv2[c, 1]
        setups: dict[tuple[int, int], tuple] = {}

        def sample(tex, channels=slice(0, 3), uu=uu, vv=vv, setups=setups):
            size_key = tex.shape[:2]
            if size_key not in setups:
                setups[size_key] = _bilinear_setup(uu, vv, tex.shape[1], tex.shape[0], material.tile_u, material.tile_v)
            return _bilinear(tex, channels, setups[size_key])

        if aout is not None:
            points = w0[..., None] * v[a] + w1[..., None] * v[b] + w2[..., None] * v[c]
            aout[gy, gx] = np.clip(np.floor(occluder.openness(points) * 255.0 + 0.5), 0, 255).astype(np.uint8)
        rgb = sample(diffuse)
        if tint is not None:
            # Vertex colours tint the diffuse RGB (the shader's Vertex_Colors path).
            rgb *= w0[..., None] * tint[a] + w1[..., None] * tint[b] + w2[..., None] * tint[c]
        q = np.empty(rgb.shape[:-1] + (4,), np.uint8)
        q[..., :3] = np.clip(np.floor(rgb + 0.5), 0, 255).astype(np.uint8)
        q[..., 3] = 255
        dout[gy, gx] = q

        # Interpolate the authored renderer-space source basis. SourceMesh has
        # already converted FO4's swapped wire fields to conventional T=+U, B=+V.
        N = _normalize_field(
            w0[..., None] * mesh.normals[a] + w1[..., None] * mesh.normals[b] + w2[..., None] * mesh.normals[c],
            np.array([0, 0, 1], np.float32),
        )
        if normal_tex is not None:
            ns = sample(normal_tex).astype(np.float32)
            if material.model_space_normals:
                model_n = _normalize_field(ns / 127.5 - 1.0, N)
            else:
                T = _normalize_field(
                    w0[..., None] * mesh.tangents[a]
                    + w1[..., None] * mesh.tangents[b]
                    + w2[..., None] * mesh.tangents[c],
                    np.array([1, 0, 0], np.float32),
                )
                B = _normalize_field(
                    w0[..., None] * mesh.bitangents[a]
                    + w1[..., None] * mesh.bitangents[b]
                    + w2[..., None] * mesh.bitangents[c],
                    np.array([0, 1, 0], np.float32),
                )
                nx = ns[..., 0] / 127.5 - 1.0
                ny = ns[..., 1] / 127.5 - 1.0
                nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
                model_n = _normalize_field(T * nx[..., None] + B * ny[..., None] + N * nz[..., None], N)
        else:
            model_n = N
        tx = np.sum(model_n * target_t, axis=-1)
        ty = np.sum(model_n * target_b, axis=-1)
        tz = np.sum(model_n * target_n, axis=-1)
        # BC5 reconstructs a positive tangent-space Z. Grass is two-sided, so fold
        # source normals into the billboard front hemisphere before encoding.
        flip = tz < 0
        tx = np.where(flip, -tx, tx)
        ty = np.where(flip, -ty, ty)
        tz = np.where(flip, -tz, tz)
        tvec = _normalize_field(np.stack([tx, ty, tz], axis=-1), np.array([0, 0, 1], np.float32))
        nout[gy, gx] = np.clip(np.floor((tvec + 1.0) * 127.5 + 0.5), 0, 255).astype(np.uint8)

        if spec_tex is not None:
            ss = sample(spec_tex).astype(np.float32)
            # Compile the BGSM dry material into xLODGen's normalized LOD material.
            # Keep B untouched for diagnostic fidelity even though runtime BC5 stores R/G.
            ss[..., 0] *= max(0.0, float(material.specular_multiplier))
            ss[..., 1] *= max(0.0, float(material.smoothness))
            sout[gy, gx] = np.clip(np.floor(ss + 0.5), 0, 255).astype(np.uint8)
    if extra is not None and aout is not None:
        extra['ao'] = aout
    return dout, nout, sout, axis
