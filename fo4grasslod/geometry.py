from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Collection, Mapping
import math
import numpy as np
from .gid import GidCell, GrassGroup, CELL_SIZE
from .naming import runtime_texture_path
from .filters import bypass_model
from .terrain import TerrainBrightness, vertex_colors
from .variants import variant_indices
from .quality import DIAGONAL_KEYS, VIEW_FRAMES
from .shading import MacroNormalField, V_BASE_HORIZONTAL, V_BASE_UP, V_PROFILE_MAX, V_PROFILE_MIN, V_PROFILE_STRENGTH

PLANE_ROOT_SEPARATION = 0.0
REFERENCE_ANCHOR_OFFSET = CELL_SIZE * 0.5

# Position UVs are normalized over the full source-model projection:
#   u=0..1 maps source horizontal min..max
#   v=0..1 maps source Z max..min (image/top-down V convention)
# The default polygon reproduces the legacy rectangular card, ordered
# bottom-left, bottom-right, top-right, top-left.
_DEFAULT_POSITION_UV = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
_DEFAULT_TEXTURE_UV = _DEFAULT_POSITION_UV


@dataclass(slots=True, frozen=True)
class CardPlane:
    """A further card plane with its own view and texture: one arm of Ultra's second X.

    The plane is vertical, runs along its view's direction and is ``width`` wide about
    the point (center_x, center_y). Its polygon is given like a CardSpec's.
    """

    view: str  # 'd1' or 'd2'
    center_x: float
    center_y: float
    width: float
    position_uv: tuple[tuple[float, float], ...]
    texture_uv: tuple[tuple[float, float], ...]
    normal_field: MacroNormalField | None = None


@dataclass(slots=True, frozen=True)
class CardSpec:
    width: float
    height: float
    shift_z: float
    center_x: float = 0.0
    center_y: float = 0.0
    # Adaptive cards may give each crossed arm its true source-axis width.
    # None retains legacy behavior: both arms use ``width``.
    width_x: float | None = None
    width_y: float | None = None
    # Primary arm polygon. Three points = one triangle; four = two triangles.
    # Orthogonal-view mode may fit the second arm independently.
    position_uv: tuple[tuple[float, float], ...] = _DEFAULT_POSITION_UV
    texture_uv: tuple[tuple[float, float], ...] = _DEFAULT_TEXTURE_UV
    # Diagnostics only; not required for generation.
    topology: str = 'quad'
    card_area_ratio: float = 1.0
    # Optional second view for the Y/Z arm (orthogonal views). When omitted, both arms
    # reuse the primary view and its texture. When present, the primary arm samples
    # the model's "_y" texture and this arm its "_x" texture, each in its own shape.
    # The second arm may independently use 3 or 4 vertices.
    secondary_position_uv: tuple[tuple[float, float], ...] | None = None
    secondary_texture_uv: tuple[tuple[float, float], ...] | None = None
    # Low quality: only this arm is built ('y' = the X/Z arm, 'x' = the Y/Z arm), with
    # the primary polygon and the model's one texture. None builds both arms.
    single_arm: str | None = None
    # Ultra quality: the arms of a second X turned 45 degrees, each with its own view
    # and texture ("_d1", "_d2"). Requires the second view above.
    extra_planes: tuple[CardPlane, ...] = ()
    # Test V macro-normal field for each rendered view. Medium reuses normal_field on
    # both crossed arms; High/Ultra carry one field per view.
    normal_field: MacroNormalField | None = None
    secondary_normal_field: MacroNormalField | None = None
    # Terrain shading (terrain.py): when set, every plane gets grey vertex colours from
    # the cache's blade brightness. None = no vertex colours (the pre-0.2.9.18 proxies).
    terrain: TerrainBrightness | None = None
    # Billboard variants (variants.py): per plane in build order, texture UV -> atlas UV as
    # (scale_u, scale_v, offset_u, offset_v). Empty = the texture holds this card alone.
    uv_transforms: tuple[tuple[float, float, float, float], ...] = ()
    # Every variant of the model (this card first) when the textures hold several; each
    # blade picks one by its position. Empty = one variant.
    variants: tuple[CardSpec, ...] = ()
    # Build atlas (atlas.py): every plane samples this texture instead of the model's own.
    texture_path: str | None = None
    # The grass material's light values as the game uses them (see gamelight.py):
    # backlight power, at most 1, and subsurface rolloff (0 with Subsurface off). The proxy
    # shader gets them, averaged per LOD block, with Backlight source Material / Light wrap.
    material_backlight: float = 0.0
    material_rolloff: float = 0.0

    def __post_init__(self):
        if self.single_arm not in (None, 'y', 'x'):
            raise ValueError(f'unknown single card arm: {self.single_arm!r}')
        if self.single_arm is not None and (self.secondary_position_uv is not None or self.extra_planes):
            raise ValueError('a single-plane card has one view only')
        if self.extra_planes:
            if self.secondary_position_uv is None:
                raise ValueError('extra card planes need a view per plane (secondary_position_uv)')
            views = [p.view for p in self.extra_planes]
            if len(set(views)) != len(views) or any(v not in DIAGONAL_KEYS for v in views):
                raise ValueError(f'extra card planes must be distinct views from {DIAGONAL_KEYS}, got {views}')

    @property
    def plane_vertex_counts(self) -> tuple[int, ...]:
        """Vertices of each plane a placement builds, in build order."""
        if self.single_arm is not None:
            counts = (len(self.position_uv),)
        else:
            counts = (
                len(self.position_uv),
                len(self.secondary_position_uv or self.position_uv),
                *(len(p.position_uv) for p in self.extra_planes),
            )
        if any(n not in (3, 4) for n in counts):
            raise ValueError('unsupported adaptive card vertex counts: ' + '+'.join(str(n) for n in counts))
        return counts

    @property
    def vertices_per_instance(self) -> int:
        return sum(self.plane_vertex_counts)

    @property
    def triangles_per_instance(self) -> int:
        return sum(1 if n == 3 else 2 for n in self.plane_vertex_counts)

    @property
    def separate_arm_textures(self) -> bool:
        return self.secondary_position_uv is not None

    @property
    def instance_topology(self) -> str:
        counts = set(self.plane_vertex_counts)
        return 'triangle' if counts == {3} else 'quad' if counts == {4} else 'mixed'

    @property
    def effective_width_x(self) -> float:
        return float(self.width if self.width_x is None else self.width_x)

    @property
    def effective_width_y(self) -> float:
        return float(self.width if self.width_y is None else self.width_y)


@dataclass(slots=True)
class ProxyShape:
    model_path: str
    texture_path: str
    part_index: int
    vertices: np.ndarray  # Nx3 float32
    uvs: np.ndarray  # Nx2 float32
    normals: np.ndarray  # Nx3 float32
    tangents: np.ndarray  # Nx3 float32
    bitangents: np.ndarray  # Nx3 float32
    triangles: np.ndarray  # Mx3 uint16
    vertices_per_instance: int = 8
    # 'both' = one shape holds both crossed arms. 'y' / 'x' / 'd1' / 'd2' = one plane
    # only: the single plane of a Low card, or one plane of a card whose planes each
    # have their own texture. The shapes of such a card describe the same instances.
    arm: str = 'both'
    instance_topology: str = 'quad'  # 'triangle', 'quad' or 'mixed' for the whole card
    # False for the second and later plane shapes of a card: they repeat the instances
    # of its first, so only lead shapes are counted.
    lead: bool = True
    # Optional per-vertex RGBA (N x 4 uint8). When set, the proxy NIF writes vertex colours and
    # its shader asks for them (SLSF2 Vertex_Colors).
    colors: np.ndarray | None = None

    @property
    def instance_count(self):
        if self.vertices_per_instance <= 0 or len(self.vertices) % self.vertices_per_instance:
            raise ValueError('proxy shape vertex count is not divisible by per-instance topology')
        return len(self.vertices) // self.vertices_per_instance


@dataclass(slots=True)
class CellProxyGeometry:
    cell_x: int
    cell_y: int
    shapes: list[ProxyShape]
    skipped_instances: int = 0

    @property
    def instance_count(self):
        return sum(x.instance_count for x in self.shapes if x.lead)

    @property
    def source_instance_count(self):
        return self.instance_count + self.skipped_instances


@dataclass(slots=True)
class _Plane:
    """One card plane, resolved for building."""

    key: str  # 'y', 'x', 'd1' or 'd2'
    pos: np.ndarray  # (n, 2) position UVs
    tex: np.ndarray  # (n, 2) texture UVs
    extra: CardPlane | None  # set for the planes of the second X
    normal_field: MacroNormalField | None = None
    uv_transform: tuple[float, float, float, float] | None = None


def _plane_arrays(position_uv, texture_uv) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(position_uv, dtype=np.float32)
    tuv = np.asarray(texture_uv, dtype=np.float32)
    if pos.shape != tuv.shape or pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError('card position/texture UV topology mismatch')
    n = len(pos)
    if n not in (3, 4):
        raise ValueError(f'card topology must use 3 or 4 vertices per plane, got {n}')
    if not np.isfinite(pos).all() or not np.isfinite(tuv).all():
        raise ValueError('non-finite card topology')
    # Triangle cards may extend outside 0..1 and rely on clamp: every runtime
    # texture has a transparent border.
    if (np.abs(pos) > 8.0).any() or (np.abs(tuv) > 16.0).any():
        raise ValueError('card topology exceeds sane clamp-coordinate bounds')
    return pos, tuv


def _card_planes(card: CardSpec) -> list[_Plane]:
    """The planes a placement of this card builds, in build order."""
    pos0, tex0 = _plane_arrays(card.position_uv, card.texture_uv)
    if card.single_arm is not None:
        return _with_uv_transforms(card, [_Plane(card.single_arm, pos0, tex0, None, card.normal_field)])
    pos1, tex1 = _plane_arrays(
        card.secondary_position_uv or card.position_uv, card.secondary_texture_uv or card.texture_uv
    )
    planes = [
        _Plane('y', pos0, tex0, None, card.normal_field),
        _Plane('x', pos1, tex1, None, card.secondary_normal_field or card.normal_field),
    ]
    for extra in card.extra_planes:
        planes.append(
            _Plane(extra.view, *_plane_arrays(extra.position_uv, extra.texture_uv), extra, extra.normal_field)
        )
    return _with_uv_transforms(card, planes)


def _with_uv_transforms(card: CardSpec, planes: list[_Plane]) -> list[_Plane]:
    if not card.uv_transforms:
        return planes
    if len(card.uv_transforms) != len(planes):
        raise ValueError(f'card has {len(planes)} planes but {len(card.uv_transforms)} atlas transforms')
    for plane, t in zip(planes, card.uv_transforms):
        plane.uv_transform = tuple(float(x) for x in t)
    return planes


def _oriented_triangles(local_positions: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Triangles of one fitted plane (a triangle or a quad), wound to face ``normal``."""
    n = len(local_positions)
    if n == 3:
        rows = [[0, 1, 2]]
    elif n == 4:
        rows = [[0, 1, 2], [2, 3, 0]]
    else:
        raise ValueError(n)
    tri = np.asarray(rows, dtype=np.uint16)
    for i, t in enumerate(tri):
        p0, p1, p2 = local_positions[t]
        face = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(face))
        if ln <= 1e-8:
            raise ValueError('degenerate adaptive billboard triangle')
        if float(np.dot(face, normal)) < 0.0:
            tri[i, 1], tri[i, 2] = tri[i, 2], tri[i, 1]
    return tri


def _normalize_vectors(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    ln = np.linalg.norm(a, axis=-1, keepdims=True)
    out = np.divide(a, ln, out=np.zeros_like(a), where=ln > 1e-8)
    if fallback is not None:
        bad = ln[..., 0] <= 1e-8
        if bad.any():
            fb = np.asarray(fallback, dtype=np.float32)
            out[bad] = np.broadcast_to(fb, out.shape)[bad]
    return out


def _profile_at_v(field: MacroNormalField, v: np.ndarray) -> np.ndarray:
    profile = np.asarray(field.profile, dtype=np.float32)
    if profile.size <= 1:
        return np.ones_like(v, dtype=np.float32) * float(profile[0] if profile.size else 1.0)
    t = np.clip(np.asarray(v, dtype=np.float32), 0.0, 1.0) * np.float32(profile.size - 1)
    i0 = np.floor(t).astype(np.int32)
    i1 = np.minimum(i0 + 1, profile.size - 1)
    f = t - i0
    return profile[i0] * (1.0 - f) + profile[i1] * f


def _lean_basis(
    verts: np.ndarray,
    geom_normals: np.ndarray,
    geom_tangents: np.ndarray,
    planes: list[_Plane],
    slot: np.ndarray,
    lean_deg: float,
    up_blend: float = 0.0,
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
    the negative shading normal, as for V. ``planes[k]`` is the plane of variation k and
    ``slot`` gives every placement its k (see _plane_vertices).

    ``up_blend`` (0..1) scales the lean toward none: the rule stays exact, 1 is straight up.
    """
    rows = np.arange(len(verts))
    up = np.array([0.0, 0.0, 1.0], np.float32)
    side = geom_tangents[:, 0, :].copy()
    side[:, 2] = 0.0
    side = _normalize_vectors(side, np.array([1.0, 0.0, 0.0], np.float32))
    # Per variation: the vertices at the two ends of position u, and the lean of every vertex.
    lo, hi, spans, xs, zs = [], [], [], [], []
    for plane in planes:
        u = np.asarray(plane.pos[:, 0], np.float32)
        i_lo, i_hi = int(np.argmin(u)), int(np.argmax(u))
        lo.append(i_lo)
        hi.append(i_hi)
        spans.append(bool(u[i_hi] - u[i_lo] > 1e-6))
        aspect = max(float(plane.normal_field.silhouette_aspect), 1e-6)
        edge = math.atan(aspect * math.tan(math.radians(lean_deg)))
        kappa = min(math.sin(edge), 0.999)
        if up_blend > 0.0:
            kappa *= 1.0 - min(float(up_blend), 1.0)
        x = np.clip(2.0 * u - 1.0, -1.0, 1.0) * np.float32(kappa)
        xs.append(x)
        zs.append(np.sqrt(np.maximum(1.0 - x * x, 0.0)))
    # Lean outward: orient ``side`` toward increasing position u.
    du = verts[rows, np.asarray(hi)[slot], :] - verts[rows, np.asarray(lo)[slot], :]
    flip = (np.einsum('nj,nj->n', du, side) < 0) & np.asarray(spans)[slot]
    side[flip] *= -1.0

    x = np.stack(xs)[slot]
    z = np.stack(zs)[slot]
    target = x[:, :, None] * side[:, None, :] + z[:, :, None] * up[None, None, :]
    target -= np.sum(target * geom_normals, axis=2, keepdims=True) * geom_normals
    target = _normalize_vectors(target, np.broadcast_to(up, target.shape))
    bitangent = -target
    tangent = np.broadcast_to(geom_tangents[:, :1, :], target.shape).copy()
    return tangent.astype(np.float32), bitangent.astype(np.float32)


def _v_macro_basis(
    verts: np.ndarray,
    geom_normals: np.ndarray,
    geom_tangents: np.ndarray,
    tri_table: np.ndarray,
    planes: list[_Plane],
    slot: np.ndarray,
    up_blend: float = 0.0,
    base_up: float = V_BASE_UP,
) -> tuple[np.ndarray, np.ndarray]:
    """Contour: renderer U/V basis for one plane and a chunk of placements.

    Geometric normals remain untouched.  A constant tangent-space normal (0,-1,0)
    samples world ``-B``; therefore the returned bitangent is the negative of V's
    macro target and tangent/U is rebuilt as normalize(cross(B,N)).

    ``planes[k]`` and ``tri_table[k]`` are the plane and its local triangles for variation
    k, and ``slot`` gives every placement its k (see _plane_vertices).

    ``up_blend`` (0..1) mixes the finished direction with straight up; 1 is straight up.
    ``base_up`` (Contour tilt): up component of the outer corners' direction.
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
    counts = np.zeros((len(planes), nv), np.float32)
    if base_up == V_BASE_UP:
        up_c, side_c = V_BASE_UP, V_BASE_HORIZONTAL  # (the long-standing pair, to the bit)
    else:
        up_c = float(min(max(base_up, 0.0), 1.0))
        side_c = math.sqrt(1.0 - up_c * up_c)
    left = up_c * up[None, :] - side_c * side
    middle = np.broadcast_to(up, left.shape)
    right = up_c * up[None, :] + side_c * side
    contrib = np.stack([left, middle, right], axis=1)
    for j in range(tri_table.shape[1]):
        tri = tri_table[:, j, :].astype(np.intp)[slot]  # every placement's own triangle j
        p = verts[rows[:, None], tri, :]
        proj = np.einsum('nij,nj->ni', p, side)
        order = np.argsort(proj, axis=1)
        for rank in range(3):
            vid = tri[rows, order[:, rank]]
            accum[rows, vid] += contrib[:, rank]
        for k in range(len(planes)):
            counts[k, tri_table[k, j]] += 1.0

    used = counts[slot][:, :, None]
    target = np.divide(accum, used, out=accum, where=used > 0)
    target = _normalize_vectors(target, np.broadcast_to(up, target.shape))

    # U: alpha-silhouette ellipsoid.
    hs = [math.sqrt(max(float(plane.normal_field.silhouette_aspect), 1e-6)) for plane in planes]
    target[..., :2] *= np.array([np.float32(h) for h in hs], np.float32)[slot][:, None, None]
    target[..., 2] *= np.array([np.float32(1.0 / h) for h in hs], np.float32)[slot][:, None]
    target = _normalize_vectors(target, np.broadcast_to(up, target.shape))

    # V: heavily smoothed width-vs-height profile, conservatively blended by
    # exponentiating the profile by 0.35 before the area-neutral deformation.
    phs, pvs = [], []
    for plane in planes:
        p = np.clip(_profile_at_v(plane.normal_field, plane.tex[:, 1]), V_PROFILE_MIN, V_PROFILE_MAX)
        p_eff = np.power(p, V_PROFILE_STRENGTH).astype(np.float32)
        ph = np.sqrt(p_eff).astype(np.float32)
        phs.append(ph)
        pvs.append(np.divide(1.0, ph, out=np.ones_like(ph), where=ph > 1e-8))
    target[..., :2] *= np.stack(phs)[slot][:, :, None]
    target[..., 2] *= np.stack(pvs)[slot]

    if up_blend > 0.0:
        t = np.float32(min(float(up_blend), 1.0))
        # (the direction is of unit length before the mix, so the blend is the same for every grass)
        target = _normalize_vectors(target, np.broadcast_to(up, target.shape))
        target = _normalize_vectors(target * (np.float32(1.0) - t) + up * t, np.broadcast_to(up, target.shape))

    # Keep the packed renderer basis orthogonal even for slope-fitted placements.
    target -= np.sum(target * geom_normals, axis=2, keepdims=True) * geom_normals
    target = _normalize_vectors(target, -geom_tangents)
    bitangent = -target
    tangent = _normalize_vectors(np.cross(bitangent, geom_normals), geom_tangents)
    return tangent.astype(np.float32), bitangent.astype(np.float32)


_ONE = np.ones(1, np.float32)


def _plane_vertices(
    cards: list[CardSpec],
    planes: list[_Plane],
    slot: np.ndarray,
    inst: np.ndarray,
    ws: np.ndarray,
    hs: np.ndarray,
    lean_deg: float | None = None,
    up_blend: float = 0.0,
    bake: bool = True,
    contour_up: float = V_BASE_UP,
):
    """World positions, UVs, basis and local triangles of one plane for a chunk of instances.

    The variations of a model are built in one pass: ``cards[k]`` and ``planes[k]`` are the
    card and this plane for variation k (the same view and vertex count for every k), and
    ``slot`` gives every instance its k. An instance gets exactly the numbers it would get
    if its variation were built on its own (tests/reference_geometry.py).
    """
    ninst = len(inst)
    n = len(planes[0].pos)
    key = planes[0].key

    xs, ys, zs = zip(*(_plane_local(card, plane) for card, plane in zip(cards, planes)))
    local = np.zeros((ninst, n, 3), np.float32)
    local[:, :, 0] = np.stack(xs)[slot] * ws[:, None]
    local[:, :, 1] = np.stack(ys)[slot] * ws[:, None]
    separation = _plane_separation(key)
    local[:, :, 2] = np.stack(zs)[slot] * hs[:, None] + separation

    normal, tangent, bitangent = _plane_frame(key)

    # Winding is derived from the actual first-instance adaptive polygon of every variation
    # rather than assumed from UV order. Grass scale is positive and placement matrices
    # are proper rotations/slope fits, so this orientation is shared by the chunk.
    tri_table = np.zeros((len(planes), n - 2, 3), np.uint16)
    present, first = np.unique(slot, return_index=True)
    for k, i in zip(present, first):
        tri_table[k] = _oriented_triangles(local[i], normal)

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
    # Normal bake off (``bake`` False) keeps the plane's own basis: +U along it, +V down it, its face.
    if bake and planes[0].normal_field is not None:
        if lean_deg is not None:
            tangents, bitangents = _lean_basis(verts, geom_normals, tangents, planes, slot, lean_deg, up_blend)
        else:
            tangents, bitangents = _v_macro_basis(
                verts, geom_normals, tangents, tri_table, planes, slot, up_blend, contour_up
            )
    uv = np.stack([_plane_uv(plane) for plane in planes]).astype(np.float32)[slot]
    return verts, uv, geom_normals, tangents, bitangents, tri_table[slot]


def _plane_local(card: CardSpec, plane: _Plane) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local x, y and z of a plane's vertices before the placement's scale (_plane_vertices; the
    Rust proxies are given these).

    Position UVs address the projected bounds of the plane's view, so cropped and irregular card
    edges land where the view saw them. Legacy CardSpecs store width/center only; adaptive ones
    add the true X/Y widths. Uniform grass scaling applies about the authored source origin.
    Non-uniform scaling keeps horizontal coordinates unchanged and changes only height/Z."""
    n = len(plane.pos)
    key = plane.key
    frame = VIEW_FRAMES[key.upper()]
    u = plane.pos[:, 0]
    if key == 'y':
        wx = card.effective_width_x
        x = (card.center_x - wx * 0.5) + u * wx
        y = np.broadcast_to(card.center_y * _ONE, (n,))
    elif key == 'x':
        wy = card.effective_width_y
        x = np.broadcast_to(card.center_x * _ONE, (n,))
        y = (card.center_y - wy * 0.5) + u * wy
    else:
        extra = plane.extra
        along = (u - 0.5) * float(extra.width)
        x = float(extra.center_x) + along * frame.tangent[0]
        y = float(extra.center_y) + along * frame.tangent[1]
    z = card.shift_z + (1.0 - plane.pos[:, 1]) * card.height
    return x, y, z


def _plane_separation(key: str) -> float:
    return -PLANE_ROOT_SEPARATION if key in ('y', 'd1') else PLANE_ROOT_SEPARATION


def _plane_frame(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Macro basis of a plane: +U along it, +V down, and N = T x B. The 'y' plane is X/Z with a +Y
    normal; the 'x' plane is Y/Z with a -X normal."""
    frame = VIEW_FRAMES[key.upper()]
    normal = np.array([frame.normal[0], frame.normal[1], 0.0], np.float32)
    tangent = np.array([frame.tangent[0], frame.tangent[1], 0.0], np.float32)
    bitangent = np.array([0.0, 0.0, -1.0], np.float32)
    return normal, tangent, bitangent


def _plane_uv(plane: _Plane) -> np.ndarray:
    """A plane's texture UVs, moved into the atlas when it has a transform."""
    uv = plane.tex
    if plane.uv_transform is not None:
        su, sv, ou, ov = plane.uv_transform
        uv = (plane.tex * np.array([su, sv], np.float32) + np.array([ou, ov], np.float32)).astype(np.float32)
    return uv


def _arm_planes(card: CardSpec, arm: str) -> list[_Plane]:
    """The planes of ``card`` that a shape of ``arm`` holds ('both': all of them)."""
    planes = _card_planes(card)
    if arm != 'both':
        planes = [p for p in planes if p.key == arm]
        if not planes:
            raise ValueError(f'unknown card arm: {arm}')
    return planes


def _cards_for_variations(
    group: GrassGroup,
    inst: np.ndarray,
    cards: list[CardSpec],
    slot: np.ndarray,
    arm: str = 'both',
    lean_deg: float | None = None,
    up_blend: float = 0.0,
    bake: bool = True,
    contour_up: float = V_BASE_UP,
):
    """Vertex data for a chunk of instances: instance i is drawn with ``cards[slot[i]]``.

    ``arm`` 'both' builds every plane of the card, one after the other per instance.
    'y', 'x', 'd1' or 'd2' builds that one plane only. The cards must agree, plane by
    plane, in view and vertex count (_cards_for_chunk sees to that).
    """
    per_card = [_arm_planes(card, arm) for card in cards]
    if len({tuple((p.key, len(p.pos)) for p in planes) for planes in per_card}) != 1:
        raise ValueError('card variants built together differ in their planes')
    ninst = len(inst)
    s = 1.0 + inst[:, 13]
    ws = s if group.uniform_scaling else np.ones(ninst, np.float32)
    hs = s

    parts = [
        _plane_vertices(
            cards, [planes[j] for planes in per_card], slot, inst, ws, hs, lean_deg, up_blend, bake, contour_up
        )
        for j in range(len(per_card[0]))
    ]
    first = 0
    tris = []
    for part in parts:
        tris.append(part[5].astype(np.uint16) + np.uint16(first))
        first += part[0].shape[1]
    vpi = first
    if ninst * vpi > 65536:
        raise ValueError('proxy shape exceeds 16-bit indices')

    def joined(i):
        return parts[0][i] if len(parts) == 1 else np.concatenate([part[i] for part in parts], axis=1)

    verts, uvs, normals, tangents, bitangents = joined(0), joined(1), joined(2), joined(3), joined(4)
    tri = (tris[0] if len(tris) == 1 else np.concatenate(tris, axis=1)).astype(np.uint32)
    tri += (np.arange(ninst, dtype=np.uint32) * vpi)[:, None, None]

    return (
        verts.reshape(-1, 3).astype(np.float32),
        uvs.reshape(-1, 2).astype(np.float32),
        normals.reshape(-1, 3).astype(np.float32),
        tangents.reshape(-1, 3).astype(np.float32),
        bitangents.reshape(-1, 3).astype(np.float32),
        tri.reshape(-1, 3).astype(np.uint16),
    )


def _cards_for_instances(
    group: GrassGroup,
    inst: np.ndarray,
    card: CardSpec,
    arm: str = 'both',
    lean_deg: float | None = None,
    up_blend: float = 0.0,
    bake: bool = True,
    contour_up: float = V_BASE_UP,
):
    """Vertex data for a chunk of instances that all use one card."""
    return _cards_for_variations(
        group, inst, [card], np.zeros(len(inst), np.intp), arm, lean_deg, up_blend, bake, contour_up
    )


def card_preview(model_path: str, card: CardSpec) -> list[dict]:
    """One placement of a card exactly as the proxy builder makes it, for the 3D preview.

    The placement sits at the cell reference point with no rotation and no scaling, so the
    positions are the card in model space (game units, Z up). One entry per plane, in build
    order: 'plane' ('y', 'x', 'd1' or 'd2'), 'texture' (runtime diffuse path), 'positions',
    'uvs', 'normals' and 'triangles' (indices into this plane's vertices).

    For the lit preview, which computes the Normal bake itself (so the bake, Lean angle and
    Up blend can be changed without a build), every plane also carries what the bake reads:
    'tangent' (the plane's +U direction), 'position_uv' (over the view's bounds), 'tile_uvs'
    (texture UVs within the variation's own render), 'tile' (that render's place in the
    texture: u offset, v offset, u size, v size) and 'field' (silhouette aspect and width
    profile), or None for a card without a normal field.
    """
    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:2] = REFERENCE_ANCHOR_OFFSET
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    group = GrassGroup(model_path, 0, 0.0, False, True, False, inst)
    out = []
    for plane in _card_planes(card):
        v, uv, n, _t, _b, tri = _cards_for_instances(group, inst, card, plane.key)
        frame = VIEW_FRAMES[plane.key.upper()]
        su, sv, ou, ov = plane.uv_transform or (1.0, 1.0, 0.0, 0.0)
        field = plane.normal_field
        out.append(
            {
                'plane': plane.key,
                'texture': card.texture_path
                or runtime_texture_path(model_path, plane.key if card.separate_arm_textures else None),
                'positions': v.astype(np.float64).tolist(),
                'uvs': uv.astype(np.float64).tolist(),
                'normals': n.astype(np.float64).tolist(),
                'triangles': tri.astype(np.int64).tolist(),
                'tangent': [float(frame.tangent[0]), float(frame.tangent[1]), 0.0],
                'position_uv': plane.pos.astype(np.float64).tolist(),
                'tile_uvs': plane.tex.astype(np.float64).tolist(),
                'tile': [float(ou), float(ov), float(su), float(sv)],
                'field': None
                if field is None
                else {'aspect': float(field.silhouette_aspect), 'profile': [float(x) for x in field.profile]},
            }
        )
    return out


def _arms(model_path: str, card: CardSpec) -> tuple[tuple[str, str, int], ...]:
    """(arm, texture, vertices per placement) of every shape a placement of this card adds.

    One shape per texture. When every plane has its own view, every plane has its own
    texture and therefore its own shapes; otherwise the planes share one shape.
    """
    counts = card.plane_vertex_counts
    own = card.texture_path
    if card.separate_arm_textures:
        return tuple(
            (plane.key, own or runtime_texture_path(model_path, plane.key), n)
            for plane, n in zip(_card_planes(card), counts)
        )
    if card.single_arm is not None:
        return ((card.single_arm, own or runtime_texture_path(model_path), counts[0]),)
    return (('both', own or runtime_texture_path(model_path), card.vertices_per_instance),)


def build_proxy(
    cell: GidCell,
    cards: Mapping[str, CardSpec],
    excluded: Collection[str] = (),
    *,
    lean_deg: float | None = None,
    up_blend: float = 0.0,
    bake: bool = True,
    contour_up: float = V_BASE_UP,
) -> CellProxyGeometry:
    """Proxy geometry of one cell. Models skipped by keyword, and ``excluded`` models
    (lower-case keys of models left out of the build), count as skipped placements.

    ``lean_deg`` selects the seam-free Lean normal bake with that edge lean (None = Contour).
    ``up_blend`` (0..1) turns either bake toward straight up (1: every card lit like the ground).
    ``bake`` False is Normal bake off: every plane keeps its own basis (sideways, down the
    card, face), so the normal map alone says where a texel's normal points.
    ``contour_up`` (Contour tilt): up component of a Contour card's outer corner direction.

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
                        # Every variation in the chunk in one pass (they share the layout, so
                        # their planes have the same views and vertex counts).
                        used = [int(k) for k in np.unique(cw)]
                        v, u, n, t, b, tr = _cards_for_variations(
                            proto,
                            chunk,
                            [variants[k] for k in used],
                            np.searchsorted(used, cw),
                            arm,
                            lean_deg,
                            up_blend,
                            bake,
                            contour_up,
                        )
                        terrains = [variants[k].terrain for k in used]
                        if terrains[0] is None:
                            colors = None
                        elif all(x == terrains[0] for x in terrains):
                            colors = vertex_colors(chunk[:, 3], terrains[0], arm_vertices)
                        else:
                            # (cw is sorted: one run of instances per variation)
                            colors = np.concatenate(
                                [vertex_colors(chunk[cw == k, 3], variants[k].terrain, arm_vertices) for k in used],
                                axis=0,
                            )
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


def _topology(variants, ks) -> str:
    tops = {variants[k].instance_topology for k in ks}
    return tops.pop() if len(tops) == 1 else 'mixed'
