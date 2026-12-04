"""The proxy geometry of 0.2.9.19, verbatim: every variation of a model built on its own.

builds the variations of a model in one pass (geometry._cards_for_chunk). This is
the reference its output is compared with, value for value (test_proxy_one_pass.py).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping

import numpy as np

from fo4grasslod.filters import bypass_model
from fo4grasslod.geometry import (
    CELL_SIZE,
    PLANE_ROOT_SEPARATION,
    REFERENCE_ANCHOR_OFFSET,
    V_BASE_HORIZONTAL,
    V_BASE_UP,
    V_PROFILE_MAX,
    V_PROFILE_MIN,
    V_PROFILE_STRENGTH,
    VIEW_FRAMES,
    CardSpec,
    CellProxyGeometry,
    ProxyShape,
    _arms,
    _card_planes,
    _normalize_vectors,
    _oriented_triangles,
    _Plane,
    _profile_at_v,
    _topology,
    variant_indices,
    vertex_colors,
)
from fo4grasslod.gid import GidCell, GrassGroup
from fo4grasslod.shading import MacroNormalField


def _lean_basis(
    verts: np.ndarray,
    position_u: np.ndarray,
    geom_normals: np.ndarray,
    geom_tangents: np.ndarray,
    field: MacroNormalField,
    lean_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Seam-free macro normals for one plane and a chunk of placements (no extra vertices).

    Fallout 4 interpolates the per-vertex frame linearly and its G-buffer shader then
    normalizes each view-space row of that frame separately. Two rules make both arms of a
    crossed card produce the identical normal along the crossing line (position u = 0.5):

    * sin(lean) is proportional to the signed distance from the crossing (s = 2u - 1), with
      one factor per arm, so interpolation gives exactly zero sideways lean on the crossing;
    * the tangent slot (unused by the constant (0,-1,0) normal map except through those row
      norms) stays the arm's constant in-plane direction, so the row norms match across arms.

    The silhouette aspect still widens or narrows the edge lean per view. The bitangent is
    the negative shading normal, as for V.
    """
    up = np.array([0.0, 0.0, 1.0], np.float32)
    side = geom_tangents[:, 0, :].copy()
    side[:, 2] = 0.0
    side = _normalize_vectors(side, np.array([1.0, 0.0, 0.0], np.float32))
    # Lean outward: orient ``side`` toward increasing position u.
    u = np.asarray(position_u, np.float32)
    i_lo, i_hi = int(np.argmin(u)), int(np.argmax(u))
    if u[i_hi] - u[i_lo] > 1e-6:
        du = verts[:, i_hi, :] - verts[:, i_lo, :]
        flip = np.einsum('nj,nj->n', du, side) < 0
        side[flip] *= -1.0

    aspect = max(float(field.silhouette_aspect), 1e-6)
    edge = math.atan(aspect * math.tan(math.radians(lean_deg)))
    kappa = min(math.sin(edge), 0.999)
    x = np.clip(2.0 * u - 1.0, -1.0, 1.0) * np.float32(kappa)
    z = np.sqrt(np.maximum(1.0 - x * x, 0.0))
    target = x[None, :, None] * side[:, None, :] + z[None, :, None] * up[None, None, :]
    target -= np.sum(target * geom_normals, axis=2, keepdims=True) * geom_normals
    target = _normalize_vectors(target, np.broadcast_to(up, target.shape))
    bitangent = -target
    tangent = np.broadcast_to(geom_tangents[:, :1, :], target.shape).copy()
    return tangent.astype(np.float32), bitangent.astype(np.float32)


def _v_macro_basis(
    verts: np.ndarray,
    texture_uv: np.ndarray,
    geom_normals: np.ndarray,
    geom_tangents: np.ndarray,
    local_tri: np.ndarray,
    field: MacroNormalField,
) -> tuple[np.ndarray, np.ndarray]:
    """Test V renderer U/V basis for one plane and a chunk of placements.

    Geometric normals remain untouched.  A constant tangent-space normal (0,-1,0)
    samples world ``-B``; therefore the returned bitangent is the negative of V's
    macro target and tangent/U is rebuilt as normalize(cross(B,N)).
    """
    ninst, nv, _ = verts.shape
    rows = np.arange(ninst)

    # O's per-triangle side is the card tangent projected onto world XY.  Placement
    # yaw changes it as expected; using the final world-space basis avoids the old
    # partition bias from deriving an azimuth from placement orientation alone.
    side = geom_tangents[:, 0, :].copy()
    side[:, 2] = 0.0
    side = _normalize_vectors(side, np.array([1.0, 0.0, 0.0], np.float32))
    up = np.array([0.0, 0.0, 1.0], np.float32)

    accum = np.zeros((ninst, nv, 3), np.float32)
    counts = np.zeros(nv, np.float32)
    for tri in np.asarray(local_tri, dtype=np.int32):
        p = verts[:, tri, :]
        proj = np.einsum('nij,nj->ni', p, side)
        order = np.argsort(proj, axis=1)

        left = V_BASE_UP * up[None, :] - V_BASE_HORIZONTAL * side
        middle = np.broadcast_to(up, left.shape)
        right = V_BASE_UP * up[None, :] + V_BASE_HORIZONTAL * side
        contrib = np.stack([left, middle, right], axis=1)
        for rank in range(3):
            vid = tri[order[:, rank]]
            accum[rows, vid] += contrib[:, rank]
        counts[tri] += 1.0

    target = np.divide(accum, counts[None, :, None], out=accum, where=counts[None, :, None] > 0)
    target = _normalize_vectors(target, np.broadcast_to(up, target.shape))

    # U: alpha-silhouette ellipsoid.
    aspect = max(float(field.silhouette_aspect), 1e-6)
    hs = math.sqrt(aspect)
    vs = 1.0 / hs
    target[..., :2] *= np.float32(hs)
    target[..., 2] *= np.float32(vs)
    target = _normalize_vectors(target, np.broadcast_to(up, target.shape))

    # V: heavily smoothed width-vs-height profile, conservatively blended by
    # exponentiating the profile by 0.35 before the area-neutral deformation.
    p = np.clip(_profile_at_v(field, texture_uv[:, 1]), V_PROFILE_MIN, V_PROFILE_MAX)
    p_eff = np.power(p, V_PROFILE_STRENGTH).astype(np.float32)
    ph = np.sqrt(p_eff).astype(np.float32)
    pv = np.divide(1.0, ph, out=np.ones_like(ph), where=ph > 1e-8)
    target[..., :2] *= ph[None, :, None]
    target[..., 2] *= pv[None, :]

    # Keep the packed renderer basis orthogonal even for slope-fitted placements.
    target -= np.sum(target * geom_normals, axis=2, keepdims=True) * geom_normals
    target = _normalize_vectors(target, -geom_tangents)
    bitangent = -target
    tangent = _normalize_vectors(np.cross(bitangent, geom_normals), geom_tangents)
    return tangent.astype(np.float32), bitangent.astype(np.float32)


def _plane_vertices(
    card: CardSpec, plane: _Plane, inst: np.ndarray, ws: np.ndarray, hs: np.ndarray, lean_deg: float | None = None
):
    """World positions, UVs, basis and local triangles of one plane for a chunk of instances."""
    ninst = len(inst)
    n = len(plane.pos)
    u = plane.pos[:, 0]
    frame = VIEW_FRAMES[plane.key.upper()]

    # Position UVs address the projected bounds of the plane's view, so cropped and
    # irregular card edges land where the view saw them. Legacy CardSpecs store
    # width/center only; adaptive ones add the true X/Y widths.
    local = np.zeros((ninst, n, 3), np.float32)
    # Uniform grass scaling applies about the authored source origin. Non-uniform
    # scaling keeps horizontal coordinates unchanged and changes only height/Z.
    if plane.key == 'y':
        wx = card.effective_width_x
        x_local = (card.center_x - wx * 0.5) + u * wx
        local[:, :, 0] = x_local[None, :] * ws[:, None]
        local[:, :, 1] = card.center_y * ws[:, None]
    elif plane.key == 'x':
        wy = card.effective_width_y
        y_local = (card.center_y - wy * 0.5) + u * wy
        local[:, :, 0] = card.center_x * ws[:, None]
        local[:, :, 1] = y_local[None, :] * ws[:, None]
    else:
        extra = plane.extra
        along = (u - 0.5) * float(extra.width)
        x_local = float(extra.center_x) + along * frame.tangent[0]
        y_local = float(extra.center_y) + along * frame.tangent[1]
        local[:, :, 0] = x_local[None, :] * ws[:, None]
        local[:, :, 1] = y_local[None, :] * ws[:, None]
    z_local = card.shift_z + (1.0 - plane.pos[:, 1]) * card.height
    separation = -PLANE_ROOT_SEPARATION if plane.key in ('y', 'd1') else PLANE_ROOT_SEPARATION
    local[:, :, 2] = z_local[None, :] * hs[:, None] + separation

    # Macro basis of the plane: +U along it, +V down, and N = T x B. The 'y' plane is
    # X/Z with a +Y normal; the 'x' plane is Y/Z with a -X normal.
    normal = np.array([frame.normal[0], frame.normal[1], 0.0], np.float32)
    tangent = np.array([frame.tangent[0], frame.tangent[1], 0.0], np.float32)
    bitangent = np.array([0.0, 0.0, -1.0], np.float32)

    # Winding is derived from the actual first-instance adaptive polygon rather
    # than assumed from UV order. Grass scale is positive and placement matrices
    # are proper rotations/slope fits, so this orientation is shared by the chunk.
    local_tri = _oriented_triangles(local[0], normal)

    M = inst[:, 4:13].reshape(ninst, 3, 3)
    verts = np.einsum('nij,nkj->nki', M, local)
    anchor_shift = np.stack(
        [inst[:, 0] - REFERENCE_ANCHOR_OFFSET, inst[:, 1] - REFERENCE_ANCHOR_OFFSET, inst[:, 2]], axis=1
    )
    verts += anchor_shift[:, None, :]

    def basis(vector):
        a = np.einsum('nij,kj->nki', M, np.tile(vector[None, :], (n, 1)))
        lens = np.linalg.norm(a, axis=2, keepdims=True)
        return np.divide(a, lens, out=np.zeros_like(a), where=lens > 1e-12)

    geom_normals = basis(normal)
    tangents = basis(tangent)
    bitangents = basis(bitangent)
    if plane.normal_field is not None:
        if lean_deg is not None:
            tangents, bitangents = _lean_basis(
                verts, plane.pos[:, 0], geom_normals, tangents, plane.normal_field, lean_deg
            )
        else:
            tangents, bitangents = _v_macro_basis(
                verts, plane.tex, geom_normals, tangents, local_tri, plane.normal_field
            )
    uv = plane.tex
    if plane.uv_transform is not None:
        su, sv, ou, ov = plane.uv_transform
        uv = (plane.tex * np.array([su, sv], np.float32) + np.array([ou, ov], np.float32)).astype(np.float32)
    return verts, uv, geom_normals, tangents, bitangents, local_tri


def _cards_for_instances(
    group: GrassGroup, inst: np.ndarray, card: CardSpec, arm: str = 'both', lean_deg: float | None = None
):
    """Vertex data for a chunk of instances.

    ``arm`` 'both' builds every plane of the card, one after the other per instance.
    'y', 'x', 'd1' or 'd2' builds that one plane only.
    """
    planes = _card_planes(card)
    if arm != 'both':
        planes = [p for p in planes if p.key == arm]
        if not planes:
            raise ValueError(f'unknown card arm: {arm}')
    ninst = len(inst)
    s = 1.0 + inst[:, 13]
    ws = s if group.uniform_scaling else np.ones(ninst, np.float32)
    hs = s

    parts = [_plane_vertices(card, plane, inst, ws, hs, lean_deg) for plane in planes]
    first = 0
    tris = []
    for part in parts:
        tris.append(part[5].astype(np.uint16) + np.uint16(first))
        first += part[0].shape[1]
    vpi = first
    local_tri = np.concatenate(tris, axis=0)
    tpi = len(local_tri)

    def joined(i):
        return parts[0][i] if len(parts) == 1 else np.concatenate([part[i] for part in parts], axis=1)

    verts, normals, tangents, bitangents = joined(0), joined(2), joined(3), joined(4)
    one_uv = np.vstack([part[1] for part in parts]).astype(np.float32)
    uvs = np.broadcast_to(one_uv, (ninst, vpi, 2)).copy()
    tri = np.broadcast_to(local_tri, (ninst, tpi, 3)).astype(np.uint32).copy()
    tri += (np.arange(ninst, dtype=np.uint32) * vpi)[:, None, None]

    return (
        verts.reshape(-1, 3).astype(np.float32),
        uvs.reshape(-1, 2),
        normals.reshape(-1, 3).astype(np.float32),
        tangents.reshape(-1, 3).astype(np.float32),
        bitangents.reshape(-1, 3).astype(np.float32),
        tri.reshape(-1, 3).astype(np.uint16),
    )


def _join_parts(parts):
    """Concatenate _cards_for_instances results, offsetting the triangle indices."""
    if len(parts) == 1:
        return parts[0]
    first = 0
    tris = []
    for part in parts:
        tris.append(part[5].astype(np.uint32) + np.uint32(first))
        first += len(part[0])
    if first > 65536:
        raise ValueError('proxy shape exceeds 16-bit indices')
    joined = [np.concatenate([part[i] for part in parts], axis=0) for i in range(5)]
    colors = None if parts[0][6] is None else np.concatenate([part[6] for part in parts], axis=0)
    return (*joined, np.concatenate(tris, axis=0).astype(np.uint16), colors)


def build_proxy(
    cell: GidCell, cards: Mapping[str, CardSpec], excluded: Collection[str] = (), *, lean_deg: float | None = None
) -> CellProxyGeometry:
    """Proxy geometry of one cell. Models skipped by keyword, and ``excluded`` models
    (lower-case keys of models left out of the build), count as skipped placements.

    ``lean_deg`` selects the seam-free lean normal bake with that edge lean (None = V).

    A card with ``variants`` gives every placement the variant its position picks
    (variants.variant_indices). Variants with the same vertex counts share shapes."""
    # Group by model path across possible repeated GRAS groups.
    grouped: dict[str, list[GrassGroup]] = {}
    for g in cell.groups:
        grouped.setdefault(g.model_path.lower(), []).append(g)

    shapes = []
    skipped = 0
    for key, glist in grouped.items():
        model_path = glist[0].model_path
        if bypass_model(model_path) or key in excluded:
            skipped += sum(len(g.instances) for g in glist)
            continue
        card = cards.get(model_path) or cards.get(key)
        if card is None:
            raise KeyError(f'No card for {model_path}')
        variants = card.variants or (card,)
        # Variants whose placements have the same layout can share a shape.
        layouts: dict[tuple, list[int]] = {}
        for k, vc in enumerate(variants):
            layouts.setdefault(_arms(model_path, vc), []).append(k)
        arm_count = len(_arms(model_path, card))

        # Retain group flags when same model is used by records with different scaling flags.
        by_flags: dict[tuple[bool, bool, bool], list[GrassGroup]] = {}
        for g in glist:
            by_flags.setdefault((g.uniform_scaling, g.fit_to_slope, g.vertex_lighting), []).append(g)
        part = 0
        placed = [0] * arm_count
        for _, gs in by_flags.items():
            merged = np.concatenate([g.instances for g in gs], axis=0) if len(gs) > 1 else gs[0].instances
            proto = gs[0]
            pick = variant_indices(cell.cell_x, cell.cell_y, merged, len(variants), CELL_SIZE)
            for arms, ks in layouts.items():
                if len(arms) != arm_count:
                    raise ValueError(f'card variants of {model_path} differ in their number of shapes')
                if len(variants) > 1:
                    take = np.flatnonzero(np.isin(pick, ks))
                    take = take[np.argsort(pick[take], kind='stable')]
                    insts, which = merged[take], pick[take]
                else:
                    insts, which = merged, pick
                if not len(insts):
                    continue
                for index, (arm, tex, arm_vertices) in enumerate(arms):
                    # 16-bit indices: at most 65535 vertices per shape. A triangle is one
                    # face per 3 vertices and a quad two per 4, so vertices are the limit.
                    chunk_size = 65535 // arm_vertices
                    for first in range(0, len(insts), chunk_size):
                        chunk = insts[first : first + chunk_size]
                        cw = which[first : first + chunk_size]
                        parts = []
                        for k in np.unique(cw):
                            vc = variants[int(k)]
                            run = chunk if len(variants) == 1 else chunk[cw == k]
                            out = _cards_for_instances(proto, run, vc, arm, lean_deg)
                            colors = None if vc.terrain is None else vertex_colors(run[:, 3], vc.terrain, arm_vertices)
                            parts.append((*out, colors))
                        v, u, n, t, b, tr, colors = _join_parts(parts)
                        shapes.append(
                            ProxyShape(
                                model_path,
                                tex,
                                part,
                                v,
                                u,
                                n,
                                t,
                                b,
                                tr,
                                arm_vertices,
                                arm,
                                card.instance_topology if len(variants) == 1 else _topology(variants, ks),
                                index == 0,
                                colors,
                            )
                        )
                        placed[index] += len(chunk)
                        part += 1
        if len(set(placed)) != 1:
            raise ValueError('Proxy arm instance mismatch')

    proxy = CellProxyGeometry(cell.cell_x, cell.cell_y, shapes, skipped)
    if proxy.source_instance_count != cell.instance_count:
        raise ValueError(f'Proxy instance mismatch {proxy.source_instance_count} != {cell.instance_count}')
    return proxy
