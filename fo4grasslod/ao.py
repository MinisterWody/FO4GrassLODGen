"""Ambient occlusion bake (Advanced > Ambient occlusion).

How much of the sky each point of a grass model can see, with the model's own blades in the
way. The model is rendered depth-only (same alpha test as the billboard render) from
DIRECTIONS directions spread evenly over the sky; a point is open toward a direction when
nothing of the model lies above it there. Its openness is the share of open directions.

Openness belongs to the model, not to a view: every view and billboard variation of a model
reads the same depth renders (a variation's points are turned back to the model first). They
are computed once per model and kept in ``<staging>/_ao_cache`` under a hash of what they
were made from.

What it does not know: other tufts around this one, and the ground (a flat ground hides the
same half of the surroundings from every point, so it changes nothing).

Applied by shading.apply_a8_diffuse before the Brightness target, so AO moves light around
within a texture and the average colour stays what Brightness says.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import time
from pathlib import Path
from time import perf_counter

import numpy as np

from . import rust
from .billboard import _alpha_test, _cached_alpha_planes, _file_key, source_alpha_threshold
from .materials import MaterialRecord, staged_path
from .source_nif import SourceMesh

DIRECTIONS = 64
RESOLUTION = 192  # texels across each depth render
BIAS_TEXELS = 2.0  # a point is not hidden by what lies this close above it (its own blade)
CACHE_DIR = '_ao_cache'
_QUERY_CHUNK = 1 << 15
# Depth renders a process keeps (9.4 MB each): a worker's renders come
# from many models, and each miss reads the file again.
MEMORY_ENTRIES = 8
_MEMORY: dict[str, np.ndarray] = {}


def sky_directions(count: int = DIRECTIONS) -> np.ndarray:
    """``count`` unit vectors spread evenly over the upper hemisphere (a Fibonacci spiral)."""
    i = np.arange(count, dtype=np.float64) + 0.5
    z = i / count  # even in height = even in solid angle
    phi = i * (math.pi * (3.0 - math.sqrt(5.0)))
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _bases(dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors across each direction."""
    ref = np.where(np.abs(dirs[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(ref, dirs)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u, np.cross(dirs, u)


class Occluder:
    """The depth renders of one model and the openness of points against them."""

    def __init__(self, depth: np.ndarray, centre: np.ndarray, radius: float):
        self.depth = depth  # (directions, N, N) float32: highest surface along each direction
        self.centre = np.asarray(centre, np.float64)
        self.radius = float(radius)
        self.dirs = sky_directions(len(depth))
        self.u, self.v = _bases(self.dirs)

    def openness(self, points: np.ndarray) -> np.ndarray:
        """Share of the sky directions open above each point (n x 3, model space): 0..1."""
        p = (np.asarray(points, np.float64) - self.centre).astype(np.float32)
        n_dir, size, _ = self.depth.shape
        scale = np.float32(size / (2.0 * self.radius))
        bias = np.float32(BIAS_TEXELS / float(scale))
        flat = self.depth.reshape(-1)
        # One matrix product gives every point's place and height in every depth render.
        m = np.concatenate([self.u, self.v, self.dirs], axis=0).astype(np.float32).T  # 3 x 3n
        first_texel = (np.arange(n_dir, dtype=np.int32) * (size * size))[None, :]
        offset = np.float32(self.radius) * scale
        out = np.empty(len(p), np.float32)
        for first in range(0, len(p), _QUERY_CHUNK):
            q = p[first : first + _QUERY_CHUNK] @ m
            x = (q[:, :n_dir] * scale + offset).astype(np.int32)
            y = (q[:, n_dir : 2 * n_dir] * scale + offset).astype(np.int32)
            np.clip(x, 0, size - 1, out=x)
            np.clip(y, 0, size - 1, out=y)
            y *= size
            y += x
            y += first_texel
            above = flat[y]
            out[first : first + _QUERY_CHUNK] = (above <= q[:, 2 * n_dir :] + bias).mean(axis=1, dtype=np.float32)
        return out


def _render_depths(mesh: SourceMesh, material: MaterialRecord, staging_root, centre, radius) -> np.ndarray:
    size = RESOLUTION
    dirs = sky_directions()
    us, vs = _bases(dirs)
    verts = np.asarray(mesh.vertices, np.float64) - centre
    tris = np.asarray(mesh.triangles, np.int64)
    uv = np.asarray(mesh.uvs, np.float64).copy()
    uv[:, 0] = uv[:, 0] * material.u_scale + material.u_offset
    uv[:, 1] = uv[:, 1] * material.v_scale + material.v_offset
    threshold = source_alpha_threshold(mesh, material)
    planes = None
    tw = th = 1
    alpha_mul = float(np.clip(material.alpha, 0, 1))
    if threshold is not None:
        dpath = staged_path(staging_root, material.diffuse)
        key = _file_key(dpath)
        planes = _cached_alpha_planes(key, alpha_mul, float(threshold))
        from .billboard import _cached_texture

        th, tw = _cached_texture(key, 'RGBA').shape[:2]
    scale = size / (2.0 * radius)
    # Every vertex's place in every render (both twins use these).
    n = len(dirs)
    sx = np.empty((n, len(verts)), np.float64)
    sy = np.empty_like(sx)
    dep = np.empty_like(sx)
    for k in range(n):
        sx[k] = (verts @ us[k] + radius) * scale
        sy[k] = (verts @ vs[k] + radius) * scale
        dep[k] = verts @ dirs[k]
    test = rust_test = None
    if planes is not None:
        rest = (tw, th, uv, material.tile_u, material.tile_v, alpha_mul, threshold)
        test = (planes[0], planes[1], *rest)
        rust_test = lambda: (*_rust_planes(key, alpha_mul, float(threshold)), *rest)  # noqa: E731
    # Rust code: the Rust twin of the loop, checked against this one in check mode.
    return rust.twin(
        'ao_depths',
        lambda: rust.ao_depths(sx, sy, dep, tris, size, rust_test() if rust_test else None),
        lambda: _depth_loop(sx, sy, dep, tris, size, test),
    )


@functools.lru_cache(maxsize=2)
def _rust_planes(key, alpha_mul: float, threshold: float):
    """The alpha test's planes as the Rust twin reads them: the alpha as bytes (the numbers of
    the float32 plane) and the texels that could pass as bits (bit i of 64-bit word i // 64)."""
    from .billboard import _cached_texture

    alpha = np.ascontiguousarray(_cached_texture(key, 'RGBA')[..., 3])
    could = _cached_alpha_planes(key, alpha_mul, threshold)[1]
    packed = np.packbits(could, bitorder='little')
    words = np.zeros((len(packed) + 7) // 8 * 8, np.uint8)
    words[: len(packed)] = packed
    return alpha, words.view('<u8')


def _depth_loop(sx, sy, dep, tris, size: int, test) -> np.ndarray:
    """The depth renders from the vertices' places (``_render_depths``; the Python twin)."""
    planes = None
    if test is not None:
        alpha, could, tw, th, uv, tile_u, tile_v, alpha_mul, threshold = test
        planes = (alpha, could)
    out = np.full((len(sx), size, size), -np.inf, np.float32)
    for k in range(len(sx)):
        sxk, syk, depk = sx[k], sy[k], dep[k]
        z = out[k]
        for ids in tris:
            x0, x1, x2 = sxk[ids]
            y0, y1, y2 = syk[ids]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9:
                continue
            minx, maxx = max(0, int(math.floor(min(x0, x1, x2)))), min(size - 1, int(math.ceil(max(x0, x1, x2))))
            miny, maxy = max(0, int(math.floor(min(y0, y1, y2)))), min(size - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue
            fx = (np.arange(minx, maxx + 1) + 0.5)[None, :]
            fy = (np.arange(miny, maxy + 1) + 0.5)[:, None]
            w0 = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) / den
            w1 = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) / den
            w2 = 1.0 - w0 - w1
            iy, ix = np.nonzero((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6))
            if not len(iy):
                continue
            w0, w1, w2 = w0[iy, ix], w1[iy, ix], w2[iy, ix]
            gy, gx = iy + miny, ix + minx
            d = (w0 * depk[ids[0]] + w1 * depk[ids[1]] + w2 * depk[ids[2]]).astype(np.float32)
            keep = d > z[gy, gx]
            if planes is not None and keep.any():
                w0, w1, w2, gy, gx, d = (a[keep] for a in (w0, w1, w2, gy, gx, d))
                t = uv[ids]
                keep = _alpha_test(
                    planes,
                    tw,
                    th,
                    (w0 * t[0, 0] + w1 * t[1, 0] + w2 * t[2, 0]).astype(np.float32),
                    (w0 * t[0, 1] + w1 * t[1, 1] + w2 * t[2, 1]).astype(np.float32),
                    tile_u,
                    tile_v,
                    alpha_mul,
                    threshold,
                )
            z[gy[keep], gx[keep]] = d[keep]
    return out


def _key(mesh: SourceMesh, material: MaterialRecord, staging_root) -> str:
    h = hashlib.sha256()
    for a in (mesh.vertices, mesh.triangles, mesh.uvs):
        h.update(np.ascontiguousarray(a).tobytes())
    dpath = staged_path(staging_root, material.diffuse)
    stat = dpath.stat()
    h.update(
        repr(
            (
                material.diffuse.lower(),
                stat.st_size,
                stat.st_mtime_ns,
                material.u_scale,
                material.v_scale,
                material.u_offset,
                material.v_offset,
                material.tile_u,
                material.tile_v,
                material.alpha,
                source_alpha_threshold(mesh, material),
                DIRECTIONS,
                RESOLUTION,
            )
        ).encode()
    )
    return h.hexdigest()[:24]


def occluder(mesh: SourceMesh, material: MaterialRecord, staging_root: str | Path) -> Occluder:
    """The model's occluder (``mesh``: the model as staged, not turned for a variation)."""
    v = np.asarray(mesh.vertices, np.float64)
    centre = (v.min(axis=0) + v.max(axis=0)) / 2.0
    radius = float(np.linalg.norm(v - centre, axis=1).max()) * 1.02 + 1e-3
    key = _key(mesh, material, staging_root)
    depth = _MEMORY.get(key)
    if depth is None:
        path = Path(staging_root) / CACHE_DIR / f'{key}.npy'
        depth = _load(path)
        if depth is None:
            # One worker makes a model's renders; another that wants them meanwhile
            # (the views of a model start together) waits for its file instead of making them
            # too.
            mine = _claim(path)
            depth = _load(path) if mine else _wait_for(path)  # (it may have just been written)
            if depth is None:
                try:
                    depth = _render_depths(mesh, material, staging_root, centre, radius)
                    _save(path, depth)
                finally:
                    if mine:
                        _unclaim(path)
        if len(_MEMORY) >= MEMORY_ENTRIES:
            _MEMORY.pop(next(iter(_MEMORY)))
        _MEMORY[key] = depth
    return Occluder(depth, centre, radius)


WAIT_SECONDS = 60.0  # how long a worker waits for another's renders (then makes its own)


def _load(path: Path):
    try:
        depth = np.load(path)
        if depth.shape != (DIRECTIONS, RESOLUTION, RESOLUTION):
            raise ValueError(depth.shape)
        return depth
    except (OSError, ValueError, EOFError):
        return None


def _save(path: Path, depth: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.stem}.{os.getpid()}.tmp')
        with open(tmp, 'wb') as f:
            np.save(f, depth)
        os.replace(tmp, path)
    except OSError:
        pass  # (the cache only saves time)


def _lock(path: Path) -> Path:
    return path.with_name(f'{path.stem}.making')


def _claim(path: Path) -> bool:
    """True when this process is the one to make the renders of ``path`` (or cannot tell)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(_lock(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False
    except OSError:
        return True


def _unclaim(path: Path) -> None:
    try:
        os.unlink(_lock(path))
    except OSError:
        pass


def _wait_for(path: Path):
    """The renders another process is making, once written; None when it gave up or is too
    slow."""
    lock = _lock(path)
    end = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < end:
        try:
            if time.time() - lock.stat().st_mtime > WAIT_SECONDS:
                return None  # left by a process that stopped
        except OSError:
            return _load(path)  # (the claim is gone: written, or given up)
        time.sleep(0.01)
    return None


class TurnedOccluder:
    """An occluder for a variation: the model turned by ``degrees`` about the vertical axis."""

    def __init__(self, base: Occluder, degrees: float):
        a = math.radians(-degrees)
        c, s = math.cos(a), math.sin(a)
        self.base = base
        self.back = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def openness(self, points: np.ndarray) -> np.ndarray:
        return self.base.openness(np.asarray(points, np.float64) @ self.back.T)


def reduce(view, diffuse_raster: np.ndarray, ao_raster: np.ndarray) -> np.ndarray:
    """The openness of a render (uint8, 255 = open) in its texture's layout (H x W uint8),
    averaged over the grass in each texel; texels without grass are 255."""
    plan = view.plan
    cw, ch = plan.content_width, plan.content_height
    box = tuple(float(x) for x in view.content.crop)
    # Rust code: the Rust twin, checked against this one in check mode.
    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = perf_counter()
        try:
            got = rust.occlusion(diffuse_raster, ao_raster, box, cw, ch)
        except rust.Unavailable as e:
            err = str(e)
        tn = perf_counter() - t
        if use == 'on' and got is not None:
            rust.tally('occlusion', 'used', rust_seconds=tn)
            return _occlusion_canvas(plan, got)
    t = perf_counter()
    content = _openness(diffuse_raster, ao_raster, box, cw, ch)
    if use != 'off':
        tp = perf_counter() - t
        if got is None:
            rust.tally('occlusion', 'python', tp, tn, err)
        else:
            differ = int(np.count_nonzero(content != got))
            detail = f'{differ} of {content.size} texels ({cw}x{ch})' if differ else ''
            rust.tally('occlusion', 'different' if differ else 'same', tp, tn, detail)
    return _occlusion_canvas(plan, content)


def _occlusion_canvas(plan, content: np.ndarray) -> np.ndarray:
    out = np.full((plan.height, plan.width), 255, np.uint8)
    out[plan.top : plan.top + plan.content_height, plan.left : plan.left + plan.content_width] = content
    return out


def _openness(diffuse_raster: np.ndarray, ao_raster: np.ndarray, box, cw: int, ch: int) -> np.ndarray:
    """The content's openness (ch x cw uint8) of ``reduce``."""
    from .canvas_opt import _box_resize

    coverage = diffuse_raster[..., 3].astype(np.float32) / 255.0
    weight = _box_resize(coverage, cw, ch, box)
    num = _box_resize(ao_raster.astype(np.float32) * coverage, cw, ch, box)
    value = np.divide(num, weight, out=np.full_like(num, 255.0), where=weight > 1e-6)
    return np.clip(np.floor(value + 0.5), 0, 255).astype(np.uint8)


def factor(ao_map: np.ndarray, strength: float) -> np.ndarray | None:
    """What AO multiplies a texel's light by, for a strength of 0..1; None when it does nothing."""
    s = min(max(float(strength), 0.0), 1.0)
    if s <= 0.0 or ao_map is None:
        return None
    return (1.0 - np.float32(s) * (1.0 - np.asarray(ao_map, np.float32) / np.float32(255.0))).astype(np.float32)
