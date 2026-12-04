"""Collision of a Fallout 4 mesh in model space: what NGIO's ``ModelCache`` holds for Skyrim.

NGIO walks the loaded model (``VisitModel``), and for every object with a collision object
keeps the Havok shape, the object's transform inside the model and the collision layer. This
module does the same from the NIF file: nifly's block layouts for the scene graph
(NiObjectNET, NiAVObject, NiNode, bhkNPCollisionObject) and ``hknp`` for the shapes.

As in NGIO, the root's own transform is left out: a reference's placement replaces it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from . import hknp
from .nif_header import split_blocks

MAX_OBJECTS = 8192
MAX_DEPTH = 128

# Block types that begin with the NiNode layout (children follow the NiAVObject part).
NODE_TYPES = frozenset(
    {
        'NiNode',
        'BSFadeNode',
        'BSLeafAnimNode',
        'BSTreeNode',
        'BSMultiBoundNode',
        'BSValueNode',
        'BSOrderedNode',
        'BSRangeNode',
        'BSBlastNode',
        'BSDamageStage',
        'BSDebrisNode',
        'BSMasterParticleSystem',
        'NiSwitchNode',
        'NiLODNode',
        'NiBillboardNode',
        'NiBSParticleNode',
        'NiSortAdjustNode',
        'BSFaceGenNiNode',
    }
)
# Other NiAVObject blocks that can carry a collision object.
AV_TYPES = frozenset({'BSTriShape', 'BSSubIndexTriShape', 'BSMeshLODTriShape', 'BSDynamicTriShape'})


@dataclass(slots=True)
class CollisionModel:
    """Every collision body of a model, in model space and game units."""

    triangles: np.ndarray = field(default_factory=lambda: np.empty((0, 3, 3), np.float32))
    triangle_radius: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    triangle_layer: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))
    segments: np.ndarray = field(default_factory=lambda: np.empty((0, 2, 3), np.float32))
    segment_radius: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    segment_layer: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint8))
    # Per convex shape: (planes (P, 4) float64, radius, layer, first triangle, triangle count).
    # A point p is inside where planes[:, :3] @ p + planes[:, 3] <= radius for every plane.
    solids: list[tuple[np.ndarray, float, int, int, int]] = field(default_factory=list)
    bodies: int = 0
    layers: tuple[int, ...] = ()
    unsupported: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not len(self.triangles) and not len(self.segments)

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        pts = []
        if len(self.triangles):
            r = self.triangle_radius.max()
            p = self.triangles.reshape(-1, 3)
            pts += [p.min(0) - r, p.max(0) + r]
        if len(self.segments):
            r = self.segment_radius.max()
            p = self.segments.reshape(-1, 3)
            pts += [p.min(0) - r, p.max(0) + r]
        if not pts:
            return None
        a = np.stack(pts)
        return a.min(0), a.max(0)


@dataclass(slots=True)
class _Av:
    translation: np.ndarray
    rotation: np.ndarray
    scale: float
    collision: int
    children: tuple[int, ...]


def _read_av(block: bytes, is_node: bool) -> _Av | None:
    """NiObjectNET + NiAVObject (+ NiNode children) of an FO4 block; None if it does not fit."""
    n = len(block)
    if n < 8:
        return None
    (extra,) = struct.unpack_from('<I', block, 4)
    o = 8 + 4 * extra + 4  # name, extra data list, controller
    if extra > 4096 or o + 4 + 12 + 36 + 4 + 4 > n:
        return None
    o += 4  # flags
    f = struct.unpack_from('<13f', block, o)
    o += 52
    (collision,) = struct.unpack_from('<i', block, o)
    o += 4
    children: tuple[int, ...] = ()
    if is_node:
        if o + 4 > n:
            return None
        (count,) = struct.unpack_from('<I', block, o)
        if count > MAX_OBJECTS or o + 4 + 4 * count > n:
            return None
        children = struct.unpack_from(f'<{count}i', block, o + 4) if count else ()
    t = np.array(f[0:3], np.float64)
    r = np.array(f[3:12], np.float64).reshape(3, 3)
    s = float(f[12])
    if not (np.isfinite(t).all() and np.isfinite(r).all() and np.isfinite(s)):
        return None
    return _Av(t, r, s, collision, children)


def _roots(data: bytes, end: int, count: int) -> tuple[int, ...]:
    if end + 4 <= len(data):
        (n,) = struct.unpack_from('<I', data, end)
        if 0 < n <= 64 and end + 4 + 4 * n <= len(data):
            roots = tuple(r for r in struct.unpack_from(f'<{n}i', data, end + 4) if 0 <= r < count)
            if roots:
                return roots
    return (0,) if count else ()


def read_collision_model(data: bytes) -> CollisionModel:
    """Parse a NIF and return its collision. A mesh without collision gives an empty model.

    Raises ValueError for a file that is not a readable Fallout 4 mesh.
    """
    try:
        header, blocks, end = split_blocks(data)
    except (struct.error, IndexError, UnicodeDecodeError) as e:
        raise ValueError(f'not a readable NIF: {e}') from None
    if header.bsver < 130 or header.bsver > 139:
        raise ValueError(f'not a Fallout 4 mesh (BS version {header.bsver})')
    types = [t for _i, t, _o, _b in blocks]
    if 'bhkNPCollisionObject' not in types:
        return CollisionModel()
    systems: dict[int, list[hknp.Body] | None] = {}
    model = CollisionModel()
    tris, tri_r, tri_l, segs, seg_r, seg_l = [], [], [], [], [], []
    unsupported: list[str] = []
    layers: set[int] = set()

    def bodies_of(index: int) -> list[hknp.Body] | None:
        if index not in systems:
            systems[index] = None
            if 0 <= index < len(blocks) and types[index] == 'bhkPhysicsSystem':
                try:
                    systems[index] = hknp.read_bodies(hknp.physics_system_bytes(blocks[index][3]))
                except hknp.HknpError as e:
                    unsupported.append(f'bhkPhysicsSystem: {e}')
        return systems[index]

    def add(collision: int, rot: np.ndarray, trans: np.ndarray, scale: float) -> None:
        if not 0 <= collision < len(blocks) or types[collision] != 'bhkNPCollisionObject':
            return
        block = blocks[collision][3]
        if len(block) < 14:
            return
        _target, _flags, system, body_id = struct.unpack_from('<iHiI', block, 0)
        bodies = bodies_of(system)
        if not bodies or body_id >= len(bodies):
            return
        body = bodies[body_id]
        unsupported.extend(body.unsupported)
        if body.empty:
            return
        model.bodies += 1
        layers.add(body.layer)
        k = hknp.HAVOK_TO_GAME * scale
        m = rot * k
        first = sum(len(x) for x in tris)
        if len(body.triangles):
            t = body.triangles.reshape(-1, 3).astype(np.float64) @ m.T + trans
            tris.append(t.reshape(-1, 3, 3))
            tri_r.append(body.triangle_radius * abs(k))
            tri_l.append(np.full(len(body.triangles), body.layer, np.uint8))
        if len(body.segments):
            s = body.segments.reshape(-1, 3).astype(np.float64) @ m.T + trans
            segs.append(s.reshape(-1, 2, 3))
            seg_r.append(body.segment_radius * abs(k))
            seg_l.append(np.full(len(body.segments), body.layer, np.uint8))
        for solid in body.solids:
            # p_model = m @ p + trans; a plane n.p + d <= r becomes (n @ m^-1).p' + d' <= r'
            try:
                inv = np.linalg.inv(m)
            except np.linalg.LinAlgError:
                continue
            nrm = solid.planes[:, :3] @ inv
            d = solid.planes[:, 3] - nrm @ trans
            ln = np.linalg.norm(nrm, axis=1)
            ok = ln > 1e-12
            if ok.sum() < 4:
                continue
            planes = np.empty((int(ok.sum()), 4), np.float64)
            planes[:, :3] = nrm[ok] / ln[ok, None]
            planes[:, 3] = d[ok] / ln[ok]
            model.solids.append(
                (planes, float(solid.radius * abs(k)), body.layer, first + solid.first_triangle, solid.triangle_count)
            )

    stack = [(r, np.eye(3), np.zeros(3), 1.0, 0, True) for r in reversed(_roots(data, end, len(blocks)))]
    seen: set[int] = set()
    visited = 0
    while stack and visited < MAX_OBJECTS:
        index, rot, trans, scale, depth, is_root = stack.pop()
        if index in seen or not 0 <= index < len(blocks):
            continue
        seen.add(index)
        visited += 1
        typ = types[index]
        is_node = typ in NODE_TYPES
        if not is_node and typ not in AV_TYPES:
            continue
        av = _read_av(blocks[index][3], is_node)
        if av is None:
            continue
        if not is_root:
            # world = parent * local
            trans = rot @ (av.translation * scale) + trans
            rot = rot @ av.rotation
            scale = scale * av.scale
        if av.collision >= 0:
            add(av.collision, rot, trans, scale)
        if is_node and depth < MAX_DEPTH:
            for child in reversed(av.children):
                if child >= 0:
                    stack.append((child, rot, trans, scale, depth + 1, False))

    if tris:
        model.triangles = np.concatenate(tris).astype(np.float32)
        model.triangle_radius = np.concatenate(tri_r).astype(np.float32)
        model.triangle_layer = np.concatenate(tri_l)
    if segs:
        model.segments = np.concatenate(segs).astype(np.float32)
        model.segment_radius = np.concatenate(seg_r).astype(np.float32)
        model.segment_layer = np.concatenate(seg_l)
    model.layers = tuple(sorted(layers))
    model.unsupported = tuple(dict.fromkeys(unsupported))
    return model
