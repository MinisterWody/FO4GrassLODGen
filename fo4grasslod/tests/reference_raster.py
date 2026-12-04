"""The 0.2.9.19 rasteriser, kept verbatim as the reference the current one must match byte for byte."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fo4grasslod.billboard import (
    RASTER_BAND_ROWS,
    _normalize_field,
    default_view,
    project_view,
    source_alpha_threshold,
)
from fo4grasslod.materials import MaterialRecord, staged_path
from fo4grasslod.quality import VIEW_FRAMES
from fo4grasslod.source_nif import SourceMesh


def _sample_channels(
    tex: np.ndarray, u: np.ndarray, v: np.ndarray, tile_u: bool, tile_v: bool, channels: slice
) -> np.ndarray:
    """``_sample_rgba`` for some channels only (same arithmetic, so the same values)."""
    if tile_u:
        u = np.mod(u, 1.0)
    else:
        u = np.clip(u, 0.0, 1.0)
    if tile_v:
        v = np.mod(v, 1.0)
    else:
        v = np.clip(v, 0.0, 1.0)
    h, w, _ = tex.shape
    x = u * (w - 1)
    y = v * (h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    t = tex[..., channels]
    a = t[y0, x0].astype(np.float32) * (1 - fx) + t[y0, x1].astype(np.float32) * fx
    b = t[y1, x0].astype(np.float32) * (1 - fx) + t[y1, x1].astype(np.float32) * fx
    return a * (1 - fy) + b * fy


def _sample_rgba(tex: np.ndarray, u: np.ndarray, v: np.ndarray, tile_u: bool, tile_v: bool) -> np.ndarray:
    if tile_u:
        u = np.mod(u, 1.0)
    else:
        u = np.clip(u, 0.0, 1.0)
    if tile_v:
        v = np.mod(v, 1.0)
    else:
        v = np.clip(v, 0.0, 1.0)
    h, w, _ = tex.shape
    x = u * (w - 1)
    y = v * (h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a = tex[y0, x0].astype(np.float32) * (1 - fx) + tex[y0, x1].astype(np.float32) * fx
    b = tex[y1, x0].astype(np.float32) * (1 - fx) + tex[y1, x1].astype(np.float32) * fx
    return a * (1 - fy) + b * fy


def rasterize_material_maps(
    mesh: SourceMesh, material: MaterialRecord, staging_root: str | Path, size: int = 512, view_axis: str | None = None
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
    """
    if not material.diffuse:
        raise ValueError(f'no diffuse for {material.resource}')
    dpath = staged_path(staging_root, material.diffuse)
    if not dpath.exists():
        raise FileNotFoundError(dpath)
    with Image.open(dpath) as im:
        diffuse = np.asarray(im.convert('RGBA'), dtype=np.uint8)

    normal_tex = None
    if material.normal:
        p = staged_path(staging_root, material.normal)
        if p.exists():
            with Image.open(p) as im:
                normal_tex = np.asarray(im.convert('RGB'), dtype=np.uint8)
    spec_tex = None
    if material.specular and material.specular_enabled:
        p = staged_path(staging_root, material.specular)
        if p.exists():
            with Image.open(p) as im:
                spec_tex = np.asarray(im.convert('RGB'), dtype=np.uint8)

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
    dout = np.zeros((size, size, 4), np.uint8)
    nout = np.empty((size, size, 3), np.uint8)
    nout[...] = [128, 128, 255]
    sout = np.zeros((size, size, 3), np.uint8)
    zbuf = np.full((size, size), -np.inf, np.float32)

    threshold = source_alpha_threshold(mesh, material)
    source_alpha_test = threshold is not None
    tint = getattr(mesh, 'vertex_colors', None)
    alpha_mul = float(np.clip(material.alpha, 0, 1))
    uv2 = uv.copy()
    uv2[:, 0] = uv2[:, 0] * material.u_scale + material.u_offset
    uv2[:, 1] = uv2[:, 1] * material.v_scale + material.v_offset

    for tri in mesh.triangles:
        ids = tri.astype(np.int64)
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
        # The bounding box is walked in bands of rows, and everything after the inside test
        # is computed only for the pixels that need it (inside, then visible). Values are the
        # same element by element as computing the whole box at once; memory and time follow
        # the covered pixels instead of the box (a thin diagonal blade covers little of it).
        for band in range(miny, maxy + 1, RASTER_BAND_ROWS):
            band_end = min(maxy, band + RASTER_BAND_ROWS - 1)
            yy, xx = np.mgrid[band : band_end + 1, minx : maxx + 1]
            fx = xx.astype(np.float32) + 0.5
            fy = yy.astype(np.float32) + 0.5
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
            uu = w0 * tuv[0, 0] + w1 * tuv[1, 0] + w2 * tuv[2, 0]
            vv = w0 * tuv[0, 1] + w1 * tuv[1, 1] + w2 * tuv[2, 1]
            idepth = w0 * dep[0] + w1 * dep[1] + w2 * dep[2]
            visible = idepth >= zbuf[gy, gx]
            if source_alpha_test:
                # Alpha alone decides visibility; colour is sampled for visible pixels only.
                alpha = _sample_channels(diffuse, uu, vv, material.tile_u, material.tile_v, slice(3, 4))[..., 0]
                alpha *= alpha_mul
                visible &= alpha >= threshold
            if not visible.any():
                continue
            if not visible.all():
                w0 = w0[visible]
                w1 = w1[visible]
                w2 = w2[visible]
                gy = gy[visible]
                gx = gx[visible]
                uu = uu[visible]
                vv = vv[visible]
                idepth = idepth[visible]
            rgb = _sample_channels(diffuse, uu, vv, material.tile_u, material.tile_v, slice(0, 3))
            if tint is not None:
                # Vertex colours tint the diffuse RGB (the shader's Vertex_Colors path).
                rgb *= w0[..., None] * tint[ids[0]] + w1[..., None] * tint[ids[1]] + w2[..., None] * tint[ids[2]]
            q = np.empty(rgb.shape[:-1] + (4,), np.uint8)
            q[..., :3] = np.clip(np.floor(rgb + 0.5), 0, 255).astype(np.uint8)
            q[..., 3] = 255
            dout[gy, gx] = q

            # Interpolate the authored renderer-space source basis. SourceMesh has
            # already converted FO4's swapped wire fields to conventional T=+U, B=+V.
            N = _normalize_field(
                w0[..., None] * mesh.normals[ids[0]]
                + w1[..., None] * mesh.normals[ids[1]]
                + w2[..., None] * mesh.normals[ids[2]],
                np.array([0, 0, 1], np.float32),
            )
            T = _normalize_field(
                w0[..., None] * mesh.tangents[ids[0]]
                + w1[..., None] * mesh.tangents[ids[1]]
                + w2[..., None] * mesh.tangents[ids[2]],
                np.array([1, 0, 0], np.float32),
            )
            B = _normalize_field(
                w0[..., None] * mesh.bitangents[ids[0]]
                + w1[..., None] * mesh.bitangents[ids[1]]
                + w2[..., None] * mesh.bitangents[ids[2]],
                np.array([0, 1, 0], np.float32),
            )
            if normal_tex is not None:
                ns = _sample_rgba(normal_tex, uu, vv, material.tile_u, material.tile_v).astype(np.float32)
                if material.model_space_normals:
                    model_n = _normalize_field(ns / 127.5 - 1.0, N)
                else:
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
                ss = _sample_rgba(spec_tex, uu, vv, material.tile_u, material.tile_v).astype(np.float32)
                # Compile the BGSM dry material into xLODGen's normalized LOD material.
                # Keep B untouched for diagnostic fidelity even though runtime BC5 stores R/G.
                ss[..., 0] *= max(0.0, float(material.specular_multiplier))
                ss[..., 1] *= max(0.0, float(material.smoothness))
                sout[gy, gx] = np.clip(np.floor(ss + 0.5), 0, 255).astype(np.uint8)
            zbuf[gy, gx] = idepth
    return dout, nout, sout, axis
