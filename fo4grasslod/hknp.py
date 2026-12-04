"""Fallout 4 collision shapes: the Havok packfile inside a NIF's ``bhkPhysicsSystem`` block.

Fallout 4 stores collision as one ``hk_2014.1.0-r1`` packfile per physics system (64-bit
pointers, little-endian). nifly, like the game's own NIF loader, hands these bytes on as an
opaque array; this module decodes the part grass culling needs: the bodies of the
``hknpPhysicsSystemData`` and the geometry of their shapes.

Class layouts are those of Fallout4.exe 1.11.240's Havok reflection tables (``hkClassMember``
name / type / offset), cross-checked on real FO4 meshes:

- hknpPhysicsSystemData: bodyCinfos hkArray +0x40
- hknpBodyCinfo (0x60): shape +0x00, motionId +0x0C, collisionFilterInfo +0x14,
  position +0x30, orientation +0x40
- hknpShape: convexRadius +0x14
- hknpConvexShape: vertices hkRelArray +0x30; hknpConvexPolytopeShape: planes +0x40,
  faces +0x44, indices +0x48; hknpCapsuleShape: a +0x50, b +0x60
- hknpScaledConvexShape: child +0x30, scale +0x40, translation +0x50
- hknpCompoundShape: instances (hkFreeListArray) +0x60; hknpShapeInstance (0x80):
  transform +0x00, scale +0x40, shape +0x50
- hknpCompressedMeshShape: data +0x60, numTriangles +0x98, numConvexShapes +0x9C
- hknpCompressedMeshShapeData: mesh tree +0x10 = domain AABB +0x20/+0x30, sections +0x50,
  primitives +0x60, sharedVerticesIndex +0x70, packedVertices +0x80, sharedVertices +0x90
- hkcdStaticMeshTreeBase::Section (0x60): codecParms[6] +0x30, firstPackedVertex +0x48,
  sharedVertices +0x4C, primitives +0x50 (both ``first << 8 | count``), numPackedVertices +0x58
- Primitive: 4 x u8 vertex index; triangle when [2] == [3], otherwise a quad (two triangles)

Everything is returned in Havok units, in the body's own space. One Havok unit is
``HAVOK_TO_GAME`` game units.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = bytes((0x57, 0xE0, 0xE0, 0x57, 0x10, 0xC0, 0xC0, 0x10))
# bhkWorld scale, the same constant NGIO uses for Skyrim (1 / 0.0142875).
HAVOK_TO_GAME = 69.99125
MAX_DEPTH = 16
# The low seven bits of collisionFilterInfo are the collision layer (COLL record index).
LAYER_MASK = 0x7F
MOTION_STATIC = 0x7FFFFFFF


class HknpError(ValueError):
    pass


@dataclass(slots=True)
class ConvexSolid:
    """A convex shape as half-spaces: inside where ``planes[:, :3] @ p + planes[:, 3] <= radius``."""

    planes: np.ndarray  # (P, 4) float64
    radius: float
    # The solid's surface: ``Body.triangles[first : first + count]``.
    first_triangle: int = 0
    triangle_count: int = 0


@dataclass(slots=True)
class Body:
    index: int
    filter_info: int
    motion_id: int
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]  # x, y, z, w
    # Surface triangles, each with the convex radius of its shape (0 for mesh triangles).
    triangles: np.ndarray = field(default_factory=lambda: np.empty((0, 3, 3), np.float32))
    triangle_radius: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    # Capsule and sphere cores (a sphere is a segment of length zero), with their radius.
    segments: np.ndarray = field(default_factory=lambda: np.empty((0, 2, 3), np.float32))
    segment_radius: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    solids: list[ConvexSolid] = field(default_factory=list)
    shape_classes: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()

    @property
    def layer(self) -> int:
        return self.filter_info & LAYER_MASK

    @property
    def empty(self) -> bool:
        return not len(self.triangles) and not len(self.segments)


class _Affine:
    """p -> m @ p + t, with m = rotation @ diag(scale)."""

    __slots__ = ('m', 't')

    def __init__(self, m=None, t=None):
        self.m = np.eye(3) if m is None else m
        self.t = np.zeros(3) if t is None else t

    def then(self, m, t) -> _Affine:
        """The transform that applies (m, t) first, then this one."""
        return _Affine(self.m @ m, self.m @ t + self.t)

    @property
    def identity(self) -> bool:
        return bool(np.array_equal(self.m, np.eye(3)) and not self.t.any())

    def points(self, p: np.ndarray) -> np.ndarray:
        return p if self.identity else p @ self.m.T + self.t

    def length_scale(self) -> float:
        return 1.0 if self.identity else float(np.abs(np.linalg.svd(self.m, compute_uv=False)).max())

    def planes(self, planes: np.ndarray) -> np.ndarray | None:
        if self.identity:
            return planes
        try:
            inv = np.linalg.inv(self.m)
        except np.linalg.LinAlgError:
            return None
        n = planes[:, :3] @ inv
        d = planes[:, 3] - n @ self.t
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-12
        out = np.empty((int(ok.sum()), 4))
        out[:, :3] = n[ok] / ln[ok, None]
        out[:, 3] = d[ok] / ln[ok]
        return out


class _Out:
    def __init__(self):
        self.tris: list[np.ndarray] = []
        self.tri_r: list[np.ndarray] = []
        self.segs: list[np.ndarray] = []
        self.seg_r: list[float] = []
        self.solids: list[ConvexSolid] = []
        self.classes: list[str] = []
        self.unsupported: list[str] = []


def convex_hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Convex hull of a point set (incremental): outward triangles (T, 3, 3) and face planes (T, 4).

    Planes are ``n . p + d = 0`` with outward unit ``n``. A flat point set gives its polygon as
    triangles and no planes (it has no inside); fewer than three distinct points give nothing.
    """
    p = np.unique(np.asarray(points, np.float64).reshape(-1, 3), axis=0)
    empty = np.empty((0, 3, 3))
    if len(p) < 3:
        return empty, None
    scale = float(np.abs(p).max()) or 1.0
    eps = 1e-9 * scale
    # starting simplex: extreme points
    a = int(np.argmin(p[:, 0]))
    b = int(np.argmax(np.linalg.norm(p - p[a], axis=1)))
    ab = p[b] - p[a]
    if np.linalg.norm(ab) <= eps:
        return empty, None
    d_line = np.linalg.norm(np.cross(p - p[a], ab), axis=1) / np.linalg.norm(ab)
    c = int(np.argmax(d_line))
    if d_line[c] <= eps:
        return empty, None  # collinear
    n0 = np.cross(p[b] - p[a], p[c] - p[a])
    n0 /= np.linalg.norm(n0)
    h = (p - p[a]) @ n0
    d = int(np.argmax(np.abs(h)))
    if abs(h[d]) <= eps:
        # flat: fan over the polygon of the points, ordered by angle around the centroid
        centre = p.mean(axis=0)
        u = (p[b] - p[a]) / np.linalg.norm(p[b] - p[a])
        v = np.cross(n0, u)
        q = p - centre
        ang = np.arctan2(q @ v, q @ u)
        ring = []
        for i in np.argsort(ang):
            ring.append(p[i])
            while len(ring) >= 3 and np.cross(ring[-2] - ring[-3], ring[-1] - ring[-2]) @ n0 <= eps:
                ring.pop(-2)
        ring = np.array(ring)
        tris = np.stack([np.broadcast_to(ring[0], (len(ring) - 2, 3)), ring[1:-1], ring[2:]], 1)
        return tris, None

    faces: list[tuple[int, int, int]] = []
    normal: dict[tuple[int, int, int], np.ndarray] = {}

    def add(i, j, k):
        n = np.cross(p[j] - p[i], p[k] - p[i])
        ln = np.linalg.norm(n)
        if ln <= eps * eps:
            return
        f = (i, j, k)
        faces.append(f)
        normal[f] = (n / ln, float(n @ p[i] / ln))

    inner = (p[a] + p[b] + p[c] + p[d]) / 4
    for f in ((a, b, c), (a, c, d), (a, d, b), (b, d, c)):
        i, j, k = f
        if np.cross(p[j] - p[i], p[k] - p[i]) @ (inner - p[i]) > 0:
            i, j = j, i
        add(i, j, k)
    used = {a, b, c, d}
    order = np.argsort(-np.linalg.norm(p - inner, axis=1))
    for i in order.tolist():
        if i in used:
            continue
        x = p[i]
        visible = [f for f in faces if normal[f][0] @ x - normal[f][1] > eps]
        if not visible:
            continue
        edges = set()
        for f in visible:
            edges.update(((f[0], f[1]), (f[1], f[2]), (f[2], f[0])))
        horizon = [e for e in edges if (e[1], e[0]) not in edges]
        vis = set(visible)
        faces = [f for f in faces if f not in vis]
        for f in visible:
            del normal[f]
        for e0, e1 in horizon:
            add(e0, e1, i)
        used.add(i)
    if len(faces) < 4:
        return empty, None
    idx = np.array(faces, np.int64)
    planes = np.array([[*normal[f][0], -normal[f][1]] for f in faces])
    return p[idx], planes


class Packfile:
    """The ``__data__`` section of one packfile, with its fixup tables."""

    def __init__(self, data: bytes):
        if len(data) < 0x100 or data[:8] != MAGIC:
            raise HknpError('not a Havok packfile')
        (version,) = struct.unpack_from('<I', data, 0x0C)
        ptr_size, little = data[0x10], data[0x11]
        (sections,) = struct.unpack_from('<i', data, 0x14)
        if ptr_size != 8 or little != 1:
            raise HknpError(f'unsupported packfile layout (pointer size {ptr_size}, little-endian {little})')
        if not 1 <= sections <= 8:
            raise HknpError(f'unsupported packfile section count {sections}')
        self.version = data[0x28:0x38].split(b'\0', 1)[0].decode('ascii', 'replace')
        base = 0x40
        if version >= 11:
            (extra,) = struct.unpack_from('<H', data, 0x3E)
            if extra != 0xFFFF:
                base += extra
        heads = {}
        for i in range(sections):
            o = base + i * 0x40
            if o + 0x30 > len(data):
                raise HknpError('truncated section headers')
            name = data[o : o + 19].split(b'\0', 1)[0].decode('ascii', 'replace')
            heads[name] = struct.unpack_from('<7I', data, o + 0x14)
        if '__data__' not in heads or '__classnames__' not in heads:
            raise HknpError('packfile has no __data__ / __classnames__ section')
        names_start = heads['__classnames__'][0]
        start, local, glob, virt, exports, _imports, _end = heads['__data__']
        if start + exports > len(data) or not local <= glob <= virt <= exports:
            raise HknpError('packfile data section exceeds the block')
        self.d = memoryview(data)[start : start + local]
        self.size = local
        self.local: dict[int, int] = {}
        for o in range(start + local, start + glob - 7, 8):
            src, dst = struct.unpack_from('<II', data, o)
            if src != 0xFFFFFFFF:
                self.local[src] = dst
        self.glob: dict[int, int] = {}
        for o in range(start + glob, start + virt - 11, 12):
            src, _sec, dst = struct.unpack_from('<III', data, o)
            if src != 0xFFFFFFFF:
                self.glob[src] = dst
        self.classes: dict[int, str] = {}
        for o in range(start + virt, start + exports - 11, 12):
            src, _sec, name_off = struct.unpack_from('<III', data, o)
            if src == 0xFFFFFFFF:
                continue
            a = names_start + name_off
            e = data.find(b'\0', a, a + 128)
            self.classes[src] = data[a:e].decode('ascii', 'replace') if e > a else ''

    # -- raw access ----------------------------------------------------------
    def need(self, off: int, size: int) -> None:
        if off < 0 or size < 0 or off + size > self.size:
            raise HknpError(f'read of {size} bytes at {off:#x} is outside the data section')

    def unpack(self, fmt: str, off: int):
        self.need(off, struct.calcsize(fmt))
        return struct.unpack_from(fmt, self.d, off)

    def array(self, off: int, stride: int) -> tuple[int, int]:
        """(data offset, element count) of the hkArray at ``off``; (0, 0) when empty."""
        count = self.unpack('<I', off + 8)[0] & 0x3FFFFFFF
        target = self.local.get(off)
        if not count or target is None:
            return 0, 0
        self.need(target, count * stride)
        return target, count

    def rel_array(self, off: int, stride: int) -> tuple[int, int]:
        """(data offset, element count) of the hkRelArray at ``off`` (offset is relative to itself)."""
        count, rel = self.unpack('<HH', off)
        if not count:
            return 0, 0
        self.need(off + rel, count * stride)
        return off + rel, count

    def floats(self, off: int, rows: int, cols: int) -> np.ndarray:
        """``rows`` x ``cols`` float32 values as float64.

        Havok keeps integers in unused vector lanes (the w of vertices and transforms); some of
        those bit patterns are signalling NaNs, which raise "invalid" when cast. Callers use only
        the lanes that hold floats and check those.
        """
        self.need(off, rows * cols * 4)
        with np.errstate(invalid='ignore'):
            return np.frombuffer(self.d, '<f4', rows * cols, off).reshape(rows, cols).astype(np.float64)

    def vectors(self, off: int, count: int) -> np.ndarray:
        """``count`` hkVector4 as (count, 3) float64: x, y, z only."""
        return self.floats(off, count, 4)[:, :3]

    # -- shapes ---------------------------------------------------------------
    def shape(self, off: int, xf: _Affine, out: _Out, depth: int = 0) -> None:
        cls = self.classes.get(off, '')
        out.classes.append(cls)
        if depth > MAX_DEPTH:
            out.unsupported.append(cls + ' (nesting too deep)')
        elif cls == 'hknpCompressedMeshShape':
            self._mesh(off, xf, out)
        elif cls in ('hknpDynamicCompoundShape', 'hknpStaticCompoundShape'):
            self._compound(off, xf, out, depth)
        elif cls == 'hknpCapsuleShape':
            self._capsule(off, xf, out)
        elif cls == 'hknpSphereShape':
            self._sphere(off, xf, out)
        elif cls == 'hknpConvexPolytopeShape':
            self._polytope(off, xf, out)
        elif cls == 'hknpConvexShape':
            self._convex(off, xf, out)
        elif cls == 'hknpScaledConvexShape':
            self._scaled(off, xf, out, depth)
        else:
            out.unsupported.append(cls or f'object at {off:#x} without a class')

    def _radius(self, off: int) -> float:
        r = self.unpack('<f', off + 0x14)[0]
        return float(r) if np.isfinite(r) and 0.0 < r < 1e4 else 0.0

    def _polytope(self, off: int, xf: _Affine, out: _Out) -> None:
        v_off, v_n = self.rel_array(off + 0x30, 16)
        p_off, p_n = self.rel_array(off + 0x40, 16)
        f_off, f_n = self.rel_array(off + 0x44, 4)
        i_off, i_n = self.rel_array(off + 0x48, 1)
        if v_n < 3 or not f_n or not i_n:
            out.unsupported.append('hknpConvexPolytopeShape (no faces)')
            return
        verts = xf.points(self.vectors(v_off, v_n))
        if not np.isfinite(verts).all():
            out.unsupported.append('hknpConvexPolytopeShape (non-finite vertices)')
            return
        faces = np.frombuffer(self.d, np.dtype([('first', '<u2'), ('count', 'u1'), ('angle', 'u1')]), f_n, f_off)
        index = np.frombuffer(self.d, np.uint8, i_n, i_off)
        tris = []
        for first, count in zip(faces['first'].tolist(), faces['count'].tolist()):
            if count < 3 or first + count > i_n:
                continue
            poly = index[first : first + count]
            if int(poly.max()) >= v_n:
                continue
            for k in range(1, count - 1):
                tris.append((poly[0], poly[k], poly[k + 1]))
        if not tris:
            out.unsupported.append('hknpConvexPolytopeShape (no valid faces)')
            return
        radius = self._radius(off) * xf.length_scale()
        t = verts[np.asarray(tris, np.int64)]
        first = sum(len(x) for x in out.tris)
        out.tris.append(t)
        out.tri_r.append(np.full(len(t), radius))
        if p_n >= 4:
            planes = xf.planes(self.floats(p_off, p_n, 4))
            if planes is not None and len(planes) >= 4:
                out.solids.append(ConvexSolid(planes, radius, first, len(t)))

    def _convex(self, off: int, xf: _Affine, out: _Out) -> None:
        """hknpConvexShape: vertices only (+0x30); the shape is their convex hull plus the radius."""
        v_off, v_n = self.rel_array(off + 0x30, 16)
        verts = self.vectors(v_off, v_n) if v_n else np.empty((0, 3))
        if not len(verts) or not np.isfinite(verts).all():
            out.unsupported.append('hknpConvexShape (no usable vertices)')
            return
        verts = xf.points(verts)
        radius = self._radius(off) * xf.length_scale()
        tris, planes = convex_hull(verts)
        if not len(tris):
            # Fewer than three distinct points: a sphere or capsule around them.
            u = np.unique(verts, axis=0)
            ends = u[[0, -1]] if len(u) else verts[:1].repeat(2, 0)
            out.segs.append(ends)
            out.seg_r.append(radius)
            return
        first = sum(len(x) for x in out.tris)
        out.tris.append(tris)
        out.tri_r.append(np.full(len(tris), radius))
        if planes is not None:
            out.solids.append(ConvexSolid(planes, radius, first, len(tris)))

    def _capsule(self, off: int, xf: _Affine, out: _Out) -> None:
        ends = xf.points(self.vectors(off + 0x50, 2))
        out.segs.append(ends)
        out.seg_r.append(self._radius(off) * xf.length_scale())

    def _sphere(self, off: int, xf: _Affine, out: _Out) -> None:
        v_off, v_n = self.rel_array(off + 0x30, 16)
        centre = self.vectors(v_off, 1)[0] if v_n else np.zeros(3)
        c = xf.points(centre[None, :])[0]
        out.segs.append(np.stack([c, c]))
        out.seg_r.append(self._radius(off) * xf.length_scale())

    def _scaled(self, off: int, xf: _Affine, out: _Out, depth: int) -> None:
        child = self.glob.get(off + 0x30)
        if child is None:
            out.unsupported.append('hknpScaledConvexShape (no child)')
            return
        scale = self.vectors(off + 0x40, 1)[0]
        translation = self.vectors(off + 0x50, 1)[0]
        self.shape(child, xf.then(np.diag(scale), translation), out, depth + 1)

    def _compound(self, off: int, xf: _Affine, out: _Out, depth: int) -> None:
        base, count = self.array(off + 0x60, 0x80)
        for i in range(count):
            o = base + i * 0x80
            child = self.glob.get(o + 0x50)
            if child is None:
                continue  # a free slot of the hkFreeListArray
            # transform: three rotation columns and the translation; their w lanes hold packed
            # integers, not floats. Then the scale.
            f = self.vectors(o, 5)
            rot = f[:3].T
            scale = f[4]
            if not np.isfinite(f).all() or not scale.any():
                out.unsupported.append('hknpShapeInstance (unusable transform)')
                continue
            self.shape(child, xf.then(rot @ np.diag(scale), f[3]), out, depth + 1)

    def _mesh(self, off: int, xf: _Affine, out: _Out) -> None:
        data = self.glob.get(off + 0x60)
        if data is None or self.classes.get(data) != 'hknpCompressedMeshShapeData':
            out.unsupported.append('hknpCompressedMeshShape (no data)')
            return
        tris = self.mesh_triangles(data)
        if len(tris):
            t = xf.points(tris.reshape(-1, 3)).reshape(-1, 3, 3)
            out.tris.append(t)
            out.tri_r.append(np.zeros(len(t)))

    def mesh_triangles(self, data: int) -> np.ndarray:
        """All triangles of an hknpCompressedMeshShapeData, (T, 3, 3) float64."""
        lo = self.vectors(data + 0x20, 1)[0]
        hi = self.vectors(data + 0x30, 1)[0]
        s_off, s_n = self.array(data + 0x50, 0x60)
        p_off, p_n = self.array(data + 0x60, 4)
        x_off, x_n = self.array(data + 0x70, 2)
        v_off, v_n = self.array(data + 0x80, 4)
        w_off, w_n = self.array(data + 0x90, 8)
        if not s_n or not p_n:
            return np.empty((0, 3, 3))
        prims = np.frombuffer(self.d, np.uint8, p_n * 4, p_off).reshape(p_n, 4)
        packed = np.frombuffer(self.d, '<u4', v_n, v_off) if v_n else np.empty(0, np.uint32)
        shared_index = np.frombuffer(self.d, '<u2', x_n, x_off) if x_n else np.empty(0, np.uint16)
        if w_n:
            raw = np.frombuffer(self.d, '<u8', w_n, w_off)
            q = np.stack(
                [raw & 0x1FFFFF, (raw >> np.uint64(21)) & 0x1FFFFF, (raw >> np.uint64(42)) & 0x3FFFFF], 1
            ).astype(np.float64)
            shared = lo + q * ((hi - lo) / np.array([0x1FFFFF, 0x1FFFFF, 0x3FFFFF], np.float64))
        else:
            shared = np.empty((0, 3))
        out = []
        for i in range(s_n):
            o = s_off + i * 0x60
            codec = self.floats(o + 0x30, 1, 6)[0]
            first_vertex, shared_ref, prim_ref = self.unpack('<III', o + 0x48)
            n_packed, n_shared = self.unpack('<BB', o + 0x58)
            # Vertex indices below numPackedVertices are section-local packed vertices; the
            # rest index sharedVerticesIndex from the section's first entry.
            first_shared = shared_ref >> 8
            n_prims, first_prim = prim_ref & 0xFF, prim_ref >> 8
            if not n_prims:
                continue
            if first_prim + n_prims > p_n or first_vertex + n_packed > v_n or first_shared + n_shared > x_n:
                raise HknpError('compressed mesh section points outside its arrays')
            pv = packed[first_vertex : first_vertex + n_packed]
            q = np.stack([pv & 0x7FF, (pv >> 11) & 0x7FF, pv >> 22], 1).astype(np.float64)
            verts = codec[:3] + q * codec[3:]
            if n_shared:
                idx = shared_index[first_shared : first_shared + n_shared]
                if int(idx.max()) >= w_n:
                    raise HknpError('compressed mesh shared vertex index out of range')
                verts = np.concatenate([verts, shared[idx]])
            p = prims[first_prim : first_prim + n_prims]
            # 0xDE 0xAD 0xDE 0xAD marks an unused primitive slot.
            valid = ~((p[:, 0] == 0xDE) & (p[:, 1] == 0xAD) & (p[:, 2] == 0xDE) & (p[:, 3] == 0xAD))
            valid &= p.max(axis=1) < len(verts)
            p = p[valid]
            if not len(p):
                continue
            quad = p[:, 2] != p[:, 3]
            tri_idx = np.concatenate([p[:, :3], p[quad][:, (0, 2, 3)]]).astype(np.int64)
            out.append(verts[tri_idx])
        return np.concatenate(out) if out else np.empty((0, 3, 3))

    # -- bodies ----------------------------------------------------------------
    def bodies(self) -> list[Body]:
        roots = [o for o, c in self.classes.items() if c == 'hknpPhysicsSystemData']
        if not roots:
            raise HknpError('packfile has no hknpPhysicsSystemData')
        base, count = self.array(min(roots) + 0x40, 0x60)
        result = []
        for i in range(count):
            o = base + i * 0x60
            motion, _quality, _material, filter_info = self.unpack('<IBxHI', o + 0x0C)
            pos = self.unpack('<3f', o + 0x30)
            rot = self.unpack('<4f', o + 0x40)
            body = Body(i, filter_info, motion, pos, rot)
            shape = self.glob.get(o)
            if shape is not None:
                out = _Out()
                self.shape(shape, _Affine(), out)
                if out.tris:
                    body.triangles = np.concatenate(out.tris).astype(np.float32)
                    body.triangle_radius = np.concatenate(out.tri_r).astype(np.float32)
                if out.segs:
                    body.segments = np.stack(out.segs).astype(np.float32)
                    body.segment_radius = np.asarray(out.seg_r, np.float32)
                body.solids = out.solids
                body.shape_classes = tuple(dict.fromkeys(out.classes))
                body.unsupported = tuple(dict.fromkeys(out.unsupported))
            result.append(body)
        return result


def physics_system_bytes(block: bytes) -> bytes:
    """The packfile inside a ``bhkPhysicsSystem`` block (a u32 length, then the bytes)."""
    if len(block) < 4:
        raise HknpError('short bhkPhysicsSystem block')
    (n,) = struct.unpack_from('<I', block, 0)
    if 4 + n > len(block):
        raise HknpError('bhkPhysicsSystem byte array exceeds the block')
    return bytes(block[4 : 4 + n])


def read_bodies(packfile: bytes) -> list[Body]:
    """Every body of a physics system, in body-ID order."""
    try:
        return Packfile(packfile).bodies()
    except (struct.error, IndexError) as e:
        raise HknpError(f'malformed packfile: {e}') from None
