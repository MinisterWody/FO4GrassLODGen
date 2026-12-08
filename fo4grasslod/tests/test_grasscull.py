"""Grass cache culling: Havok shapes, NIF collision, placements,
cell queries, cache rewrite, settings, staging hook.

Everything here is synthetic: packfiles, meshes, plugins and caches are built by the helpers
below. ``FO4_GRASS_TEST_COLLISION_NIFS`` (a folder of real Fallout 4 meshes) enables one more
test that decodes each mesh and checks its collision against its render geometry.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import collisiongrid as cg
from fo4grasslod import gid as G
from fo4grasslod import grasscull as gc
from fo4grasslod import grassgen, hknp, nifcollision
from fo4grasslod import placements as pl
from fo4grasslod.materials import staged_path

H = hknp.HAVOK_TO_GAME


# ----------------------------------------------------------------------------- packfile builder
class Pack:
    """A minimal hk_2014 packfile writer: objects, hkArrays and the three fixup tables."""

    def __init__(self):
        self.d = bytearray()
        self.local: list[tuple[int, int]] = []
        self.glob: list[tuple[int, int]] = []
        self.virt: list[tuple[int, str]] = []

    def align(self, n=16):
        self.d += b'\0' * (-len(self.d) % n)

    def obj(self, cls: str | None, size: int) -> int:
        self.align()
        off = len(self.d)
        self.d += b'\0' * size
        if cls:
            self.virt.append((off, cls))
        return off

    def put(self, off: int, fmt: str, *values):
        struct.pack_into(fmt, self.d, off, *values)

    def array(self, field: int, payload: bytes, count: int):
        """Point the hkArray at ``field`` to ``payload`` appended to the data section."""
        self.align()
        dst = len(self.d)
        self.d += payload
        self.local.append((field, dst))
        self.put(field + 8, '<II', count, count | 0x80000000)

    def bytes(self) -> bytes:
        names = b''
        where = {}
        for cls in dict.fromkeys(c for _o, c in self.virt):
            where[cls] = len(names) + 5
            names += struct.pack('<IB', 0x12345678, 9) + cls.encode() + b'\0'
        names += b'\xff' * (-len(names) % 16)
        self.align()
        data = bytes(self.d)
        local = b''.join(struct.pack('<II', s, t) for s, t in self.local)
        local += b'\xff' * (-len(local) % 16)
        glob = b''.join(struct.pack('<III', s, 2, t) for s, t in self.glob)
        glob += b'\xff' * (-len(glob) % 16)
        virt = b''.join(struct.pack('<III', o, 0, where[c]) for o, c in self.virt)
        virt += b'\xff' * (-len(virt) % 16)

        def section(name: str, start: int, body: int, tables=(0, 0, 0)):
            a = body
            b = a + tables[0]
            c = b + tables[1]
            e = c + tables[2]
            return (
                (name.encode() + b'\0').ljust(20, b'\xff') + struct.pack('<7I', start, a, b, c, e, e, e) + b'\xff' * 16
            )

        names_start = 0x100
        data_start = names_start + len(names)
        head = bytearray(hknp.MAGIC + struct.pack('<II', 0, 11) + bytes((8, 1, 0, 1)))
        head += struct.pack('<iiiii', 3, 2, 0, 0, where['hknpPhysicsSystemData'])
        head += b'hk_2014.1.0-r1\0\xff' + struct.pack('<IHH', 0, 21, 0)
        assert len(head) == 0x40
        head += section('__classnames__', names_start, len(names))
        head += section('__types__', data_start, 0)
        head += section('__data__', data_start, len(data), (len(local), len(glob), len(virt)))
        return bytes(head) + names + data + local + glob + virt


def box_polytope(p: Pack, half, centre=(0.0, 0.0, 0.0), radius=0.0) -> int:
    """An hknpConvexPolytopeShape box, in Havok units."""
    hx, hy, hz = half
    cx, cy, cz = centre
    verts = [(cx + sx * hx, cy + sy * hy, cz + sz * hz) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    normals = [(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0)]
    planes = [
        (n[0], n[1], n[2], -(n[0] * cx + n[1] * cy + n[2] * cz) - (abs(n[0]) * hx + abs(n[1]) * hy + abs(n[2]) * hz))
        for n in normals
    ]
    size = 0x50 + 8 * 16 + 6 * 16 + 6 * 4 + 24
    o = p.obj('hknpConvexPolytopeShape', size)
    p.put(o + 0x14, '<f', radius)
    v_at, p_at = o + 0x50, o + 0x50 + 8 * 16
    f_at, i_at = p_at + 6 * 16, p_at + 6 * 16 + 24
    p.put(o + 0x30, '<HH', 8, v_at - (o + 0x30))
    p.put(o + 0x40, '<HH', 6, p_at - (o + 0x40))
    p.put(o + 0x44, '<HH', 6, f_at - (o + 0x44))
    p.put(o + 0x48, '<HH', 24, i_at - (o + 0x48))
    for k, v in enumerate(verts):
        p.put(v_at + 16 * k, '<4f', *v, 0.0)
    for k, pln in enumerate(planes):
        p.put(p_at + 16 * k, '<4f', *pln)
    for k, f in enumerate(faces):
        p.put(f_at + 4 * k, '<HBB', 4 * k, 4, 0)
        p.put(i_at + 4 * k, '<4B', *f)
    return o


def packfile(build) -> bytes:
    """``build(pack)`` returns [(shape offset, filter info, motion id)]; the root goes first in the file."""
    p = Pack()
    root = p.obj('hknpPhysicsSystemData', 0x80)
    bodies = build(p)
    p.align()
    arr = len(p.d)
    payload = bytearray(0x60 * len(bodies))
    for k, (shape, info, motion) in enumerate(bodies):
        struct.pack_into('<I', payload, k * 0x60 + 0x0C, motion)
        struct.pack_into('<I', payload, k * 0x60 + 0x14, info)
        struct.pack_into('<4f', payload, k * 0x60 + 0x40, 0, 0, 0, 1)
        p.glob.append((arr + k * 0x60, shape))
    p.array(root + 0x40, bytes(payload), len(bodies))
    return p.bytes()


STATIC = 0x7FFFFFFF  # a body's motion id when it does not move


# ----------------------------------------------------------------------------- NIF builder
def nif(blocks: list[tuple[str, bytes]], roots=(0,)) -> bytes:
    types = list(dict.fromkeys(t for t, _b in blocks))
    out = bytearray(b'Gamebryo File Format, Version 20.2.0.7\n')
    out += struct.pack('<IBIII', 0x14020007, 1, 12, len(blocks), 130)
    for s in (b'test\0', b'\0', b'\0', b'\0'):  # author, process script, export script, max file path
        out += bytes([len(s)]) + s
    out += struct.pack('<H', len(types))
    for t in types:
        out += struct.pack('<I', len(t)) + t.encode()
    out += b''.join(struct.pack('<H', types.index(t)) for t, _b in blocks)
    out += b''.join(struct.pack('<I', len(b)) for _t, b in blocks)
    out += struct.pack('<III', 0, 0, 0)  # strings, max string length, groups
    out += b''.join(b for _t, b in blocks)
    out += struct.pack('<I', len(roots)) + b''.join(struct.pack('<i', r) for r in roots)
    return bytes(out)


def node(children=(), collision=-1, translation=(0, 0, 0), rotation=None, scale=1.0) -> bytes:
    r = np.eye(3) if rotation is None else np.asarray(rotation, float)
    b = struct.pack('<IIiI', 0xFFFFFFFF, 0, -1, 14)
    b += struct.pack('<3f9ffi', *translation, *r.reshape(-1), scale, collision)
    return b + struct.pack('<I', len(children)) + b''.join(struct.pack('<i', c) for c in children)


def collision_object(target: int, system: int, body: int = 0) -> bytes:
    return struct.pack('<iHiI', target, 0x80, system, body)


def physics_block(pack: bytes) -> bytes:
    return struct.pack('<I', len(pack)) + pack


def box_nif(half=(64.0, 32.0, 50.0), centre=(0.0, 0.0, 50.0), layer=1, radius=0.0) -> bytes:
    """A mesh whose root carries one box body; sizes in game units."""
    pack = packfile(
        lambda p: [(box_polytope(p, [v / H for v in half], [v / H for v in centre], radius / H), layer, STATIC)]
    )
    return nif(
        [
            ('NiNode', node(collision=1)),
            ('bhkNPCollisionObject', collision_object(0, 2)),
            ('bhkPhysicsSystem', physics_block(pack)),
        ]
    )


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


# ----------------------------------------------------------------------------- hknp
def test_polytope_box_becomes_triangles_and_a_solid():
    pack = packfile(lambda p: [(box_polytope(p, (1.0, 2.0, 3.0), (10.0, 0.0, 0.0), 0.05), 0x00020001, STATIC)])
    (body,) = hknp.read_bodies(pack)
    assert body.layer == 1 and body.motion_id == STATIC
    assert body.shape_classes == ('hknpConvexPolytopeShape',)
    assert body.triangles.shape == (12, 3, 3) and np.allclose(body.triangle_radius, 0.05)
    pts = body.triangles.reshape(-1, 3)
    assert np.allclose(pts.min(0), (9, -2, -3)) and np.allclose(pts.max(0), (11, 2, 3))
    (solid,) = body.solids
    assert solid.planes.shape == (6, 4) and (solid.first_triangle, solid.triangle_count) == (0, 12)
    inside = solid.planes[:, :3] @ np.array([10.5, 1.0, -2.0]) + solid.planes[:, 3]
    outside = solid.planes[:, :3] @ np.array([11.5, 0.0, 0.0]) + solid.planes[:, 3]
    assert inside.max() < 0 < outside.max()


def test_compressed_mesh_sections_packed_and_shared_vertices():
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([4.0, 4.0, 8.0])
    shared_q = (1 << 20, 1 << 19, 3 << 20)

    def build(p: Pack):
        shape = p.obj('hknpCompressedMeshShape', 0xC0)
        data = p.obj('hknpCompressedMeshShapeData', 0xA0)
        p.glob.append((shape + 0x60, data))
        p.put(data + 0x20, '<4f', *lo, 0)
        p.put(data + 0x30, '<4f', *hi, 0)
        section = bytearray(0x60)
        struct.pack_into('<6f', section, 0x30, 1.0, 2.0, 3.0, 0.01, 0.01, 0.02)  # origin, scale
        # 4 packed vertices from index 0; shared indices from entry 1; 3 primitives from 2
        struct.pack_into('<III', section, 0x48, 0, (1 << 8) | 4, (2 << 8) | 3)
        struct.pack_into('<BB', section, 0x58, 4, 1)
        p.array(data + 0x50, bytes(section), 1)
        prims = (
            bytes([9, 9, 9, 9, 9, 9, 9, 9])
            + bytes([0, 1, 2, 3])
            + bytes([0, 1, 4, 4])
            + bytes([0xDE, 0xAD, 0xDE, 0xAD])
        )
        p.array(data + 0x60, prims, 5)
        p.array(data + 0x70, struct.pack('<2H', 7, 0), 2)  # the section uses entry 1 -> shared vertex 0
        quant = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 50)]
        p.array(data + 0x80, b''.join(struct.pack('<I', x | y << 11 | z << 22) for x, y, z in quant), 4)
        p.array(data + 0x90, struct.pack('<Q', shared_q[0] | shared_q[1] << 21 | shared_q[2] << 42), 1)
        return [(shape, 1, STATIC)]

    (body,) = hknp.read_bodies(packfile(build))
    v = [np.array(x) for x in ((1, 2, 3), (2, 2, 3), (2, 3, 3), (1, 3, 4))]
    apex = lo + np.array(shared_q) / np.array([0x1FFFFF, 0x1FFFFF, 0x3FFFFF]) * (hi - lo)
    # quad -> (0, 1, 2) and (0, 2, 3), then the triangle with the shared vertex; the unused slot is skipped
    want = np.array([[v[0], v[1], v[2]], [v[0], v[1], apex], [v[0], v[2], v[3]]])
    assert body.triangles.shape == (3, 3, 3) and not body.solids and not body.unsupported
    assert np.allclose(body.triangles, want, atol=1e-6) and not body.triangle_radius.any()


def test_compound_instances_place_scale_and_capsule_sphere():
    def build(p: Pack):
        box = box_polytope(p, (1.0, 0.5, 0.25))
        capsule = p.obj('hknpCapsuleShape', 0x70)
        p.put(capsule + 0x14, '<f', 0.3)
        p.put(capsule + 0x50, '<4f4f', 0, 0, 0, 0, 0, 0, 2, 0)
        sphere = p.obj('hknpSphereShape', 0x50)
        p.put(sphere + 0x14, '<f', 0.7)
        compound = p.obj('hknpDynamicCompoundShape', 0xD0)
        inst = bytearray(0x80 * 3)
        r = rot_z(90)
        for k, (scale, t) in enumerate(((2.0, (10, 0, 0)), (1.0, (0, 5, 0)), (1.0, (0, 0, 0)))):
            o = k * 0x80
            for c in range(3):
                struct.pack_into('<4f', inst, o + 16 * c, *r[:, c], 0)  # columns
            struct.pack_into('<4f', inst, o + 0x30, *t, 0)
            struct.pack_into('<4f', inst, o + 0x40, scale, scale, scale, 1)
        p.align()
        base = len(p.d)
        p.glob += [(base + 0x50, box), (base + 0x80 + 0x50, capsule)]  # the third slot is free
        p.array(compound + 0x60, bytes(inst), 3)
        return [(compound, 2, 0), (sphere, 4, 0)]

    compound, sphere = hknp.read_bodies(packfile(build))
    assert compound.layer == 2 and compound.motion_id != STATIC
    pts = compound.triangles.reshape(-1, 3)
    # the box, doubled, turned a quarter and moved: x extent 2 * 0.5, y extent 2 * 1
    assert np.allclose(pts.min(0), (9, -2, -0.5), atol=1e-6) and np.allclose(pts.max(0), (11, 2, 0.5), atol=1e-6)
    assert np.allclose(compound.segments, [[[0, 5, 0], [0, 5, 2]]]) and np.allclose(compound.segment_radius, 0.3)
    (solid,) = compound.solids
    assert (solid.planes[:, :3] @ np.array([10.9, 1.9, 0.4]) + solid.planes[:, 3]).max() < 0
    assert (solid.planes[:, :3] @ np.array([10.0, 2.1, 0.0]) + solid.planes[:, 3]).max() > 0
    assert sphere.layer == 4 and np.allclose(sphere.segment_radius, 0.7) and not len(sphere.triangles)


def convex_vertices(p: Pack, points, radius=0.0) -> int:
    """An hknpConvexShape: vertices only (+0x30 hkRelArray), w lanes holding integers."""
    o = p.obj('hknpConvexShape', 0x40 + 16 * len(points))
    p.put(o + 0x14, '<f', radius)
    p.put(o + 0x30, '<HH', len(points), 0x40 - 0x30)
    for k, v in enumerate(points):
        p.put(o + 0x40 + 16 * k, '<3fI', *v, 0x3F000000 | k)
    return o


def test_vertex_only_convex_shape_becomes_its_hull():
    corners = [(x, y, z) for x in (-1.0, 1.0) for y in (-2.0, 2.0) for z in (0.0, 3.0)]
    pts = corners + [(0.0, 0.0, 1.0), (0.5, -1.0, 2.0)]  # inside points are not part of the hull
    (body,) = hknp.read_bodies(packfile(lambda p: [(convex_vertices(p, pts, 0.02), 1, STATIC)]))
    assert body.shape_classes == ('hknpConvexShape',) and not body.unsupported
    t = body.triangles.astype(np.float64)
    assert t.shape == (12, 3, 3) and np.allclose(body.triangle_radius, 0.02)
    assert abs(np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6 - 24.0) < 1e-4
    (solid,) = body.solids
    assert (solid.planes[:, :3] @ np.array([0.9, 1.9, 2.9]) + solid.planes[:, 3]).max() < 0
    assert (solid.planes[:, :3] @ np.array([0.0, 2.1, 1.0]) + solid.planes[:, 3]).max() > 0
    # two distinct points: a capsule between them
    (thin,) = hknp.read_bodies(
        packfile(lambda p: [(convex_vertices(p, [(0, 0, 0), (0, 0, 1), (0, 0, 0)], 0.1), 1, STATIC)])
    )
    assert not len(thin.triangles) and np.allclose(thin.segments, [[[0, 0, 0], [0, 0, 1]]])


def test_compound_children_survive_integers_packed_in_w_lanes():
    import warnings

    def build(p: Pack):
        box = box_polytope(p, (1.0, 1.0, 1.0))
        compound = p.obj('hknpDynamicCompoundShape', 0xD0)
        inst = bytearray(0x80 * 2)
        for k in range(2):
            o = k * 0x80
            for c in range(3):
                struct.pack_into('<3fI', inst, o + 16 * c, *np.eye(3)[:, c], 0x7F800001 + c)  # signalling NaNs
            struct.pack_into('<3fI', inst, o + 0x30, 10.0 * k, 0, 0, 0xFFA00000)
            struct.pack_into('<4f', inst, o + 0x40, 1, 1, 1, 1)
        p.align()
        base = len(p.d)
        p.glob += [(base + 0x50, box), (base + 0x80 + 0x50, box)]
        p.array(compound + 0x60, bytes(inst), 2)
        return [(compound, 1, STATIC)]

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with np.errstate(all='raise'):
            (body,) = hknp.read_bodies(packfile(build))
    assert not body.unsupported and len(body.triangles) == 24 and len(body.solids) == 2
    pts = body.triangles.reshape(-1, 3)
    assert np.allclose(pts.min(0), (-1, -1, -1)) and np.allclose(pts.max(0), (11, 1, 1))


def test_packfile_errors_are_reported_not_raised_as_something_else():
    with pytest.raises(hknp.HknpError):
        hknp.read_bodies(b'not a packfile')
    good = packfile(lambda p: [(box_polytope(p, (1, 1, 1)), 1, STATIC)])
    with pytest.raises(hknp.HknpError):
        hknp.read_bodies(good[: len(good) // 2])
    # an unknown shape class is named, and the body is simply empty
    odd = packfile(lambda p: [(p.obj('hknpHeightFieldShape', 0x40), 1, STATIC)])
    (body,) = hknp.read_bodies(odd)
    assert body.empty and body.unsupported == ('hknpHeightFieldShape',)


# ----------------------------------------------------------------------------- nifcollision
def test_node_transforms_reach_the_collision_and_the_root_is_ignored():
    pack = packfile(
        lambda p: [(box_polytope(p, (1.0, 0.5, 0.25)), 1, STATIC), (box_polytope(p, (0.1, 0.1, 0.1)), 4, 0)]
    )
    data = nif(
        [
            ('BSFadeNode', node(children=(1, 5), translation=(500, 0, 0), scale=3.0)),  # root: not applied
            ('NiNode', node(children=(2,), translation=(100, 0, 0), rotation=rot_z(90), scale=2.0)),
            ('NiNode', node(collision=3, translation=(0, 10, 0))),
            ('bhkNPCollisionObject', collision_object(2, 4, 0)),
            ('bhkPhysicsSystem', physics_block(pack)),
            ('NiNode', node(collision=6)),
            ('bhkNPCollisionObject', collision_object(5, 4, 1)),
        ]
    )
    m = nifcollision.read_collision_model(data)
    assert m.bodies == 2 and m.layers == (1, 4) and not m.unsupported
    big = m.triangles[m.triangle_layer == 1].reshape(-1, 3)
    # body -> node 2 (+10 y) -> node 1 (x2, quarter turn, +100 x): centre (100 - 20, 0, 0)
    assert np.allclose(big.mean(0), (80, 0, 0), atol=1e-3)
    assert np.allclose(big.max(0) - big.min(0), (2 * 0.5 * 2 * H, 2 * 1.0 * 2 * H, 2 * 0.25 * 2 * H), rtol=1e-5)
    small = m.triangles[m.triangle_layer == 4].reshape(-1, 3)
    assert np.allclose(small.mean(0), 0, atol=1e-4)
    planes, radius, layer, first, count = m.solids[0]
    assert layer == 1 and count == 12 and (planes[:, :3] @ np.array([80.0, 0, 0]) + planes[:, 3]).max() < 0
    lo, hi = m.bounds()
    assert lo[0] < 80 - 60 and hi[1] > 130


def test_mesh_without_collision_and_other_games():
    assert nifcollision.read_collision_model(nif([('NiNode', node())])).empty
    other = bytearray(nif([('NiNode', node())]))
    struct.pack_into('<I', other, other.index(b'\n') + 14, 100)  # Skyrim's BS version
    for data in (bytes(other), b'Gamebryo File Format, Version 20.2.0.7\n' + b'\0' * 9, b'junk'):
        with pytest.raises(ValueError):
            nifcollision.read_collision_model(data)


# ----------------------------------------------------------------------------- placements
def test_rotation_is_the_engines_clockwise_z_then_y_then_x():
    z90 = pl.euler_matrix(0, 0, np.pi / 2)
    assert np.allclose(z90 @ [0, 1, 0], [1, 0, 0])  # north turns east
    rx, ry, rz = 0.3, -0.5, 1.1

    def axis(a, i):
        j, k = (i + 1) % 3, (i + 2) % 3
        m = np.eye(3)
        m[j, j] = m[k, k] = np.cos(a)
        m[j, k], m[k, j] = -np.sin(a), np.sin(a)
        return m

    want = axis(-rx, 0) @ axis(-ry, 1) @ axis(-rz, 2)
    assert np.allclose(pl.euler_matrix(rx, ry, rz), want)
    assert np.allclose(pl.euler_matrices([[rx, ry, rz], [0, 0, np.pi / 2]]), [want, z90])


def sub(typ: bytes, data: bytes) -> bytes:
    return typ + struct.pack('<H', len(data)) + data


def record(typ: bytes, fid: int, data: bytes, flags: int = 0) -> bytes:
    return typ + struct.pack('<IIIIHH', len(data), flags, fid, 0, 131, 0) + data


def group(label: bytes | int, gtype: int, body: bytes) -> bytes:
    lab = label if isinstance(label, bytes) else struct.pack('<I', label)
    return b'GRUP' + struct.pack('<I', 24 + len(body)) + lab + struct.pack('<iHHHH', gtype, 0, 0, 0, 0) + body


def tes4(masters=(), flags: int = 0) -> bytes:
    data = sub(b'HEDR', struct.pack('<fiI', 1.0, 0, 0x800))
    for m in masters:
        data += sub(b'MAST', m.encode() + b'\0') + sub(b'DATA', b'\0' * 8)
    return record(b'TES4', 0, data, flags)


def stat(fid: int, model: str, bounds=(-64, -32, 0, 64, 32, 100)) -> bytes:
    return record(
        b'STAT',
        fid,
        sub(b'EDID', b'S\0') + sub(b'OBND', struct.pack('<6h', *bounds)) + sub(b'MODL', model.encode() + b'\0'),
    )


def refr(fid: int, base: int, pos, rot=(0, 0, 0), scale=None, flags=0, parent=None) -> bytes:
    d = sub(b'NAME', struct.pack('<I', base))
    if parent is not None:
        d += sub(b'XESP', struct.pack('<IB3x', parent[0], parent[1]))
    if scale is not None:
        d += sub(b'XSCL', struct.pack('<f', scale))
    d += sub(b'DATA', struct.pack('<6f', *pos, *rot))
    return record(b'REFR', fid, d, flags)


WORLD, BOX, SCOL, GRASS = 0x3C, 0x900, 0x901, 0x800


def world_plugin(temporary: bytes, persistent: bytes = b'') -> bytes:
    body = tes4()
    body += group(
        b'GRAS',
        0,
        record(
            b'GRAS',
            GRASS,
            sub(b'OBND', struct.pack('<6h', -20, -10, 0, 20, 10, 30))
            + sub(b'MODL', b'Landscape\\Grass\\TestGrass.nif\0'),
        ),
    )
    body += group(b'STAT', 0, stat(BOX, 'Test\\Box.nif'))
    part = sub(b'ONAM', struct.pack('<I', BOX)) + sub(
        b'DATA', struct.pack('<7f', 100, 0, 0, 0, 0, 0, 1.0) + struct.pack('<7f', 0, 200, 10, 0, 0, np.pi / 2, 2.0)
    )
    body += group(b'SCOL', 0, record(b'SCOL', SCOL, sub(b'MODL', b'SCOL\\x.nif\0') + part))
    world = record(b'WRLD', WORLD, sub(b'EDID', b'Commonwealth\0'))
    pcell = record(b'CELL', 0x10, sub(b'DATA', b'\2\0'))
    cell = record(b'CELL', 0x11, sub(b'XCLC', struct.pack('<iiI', 0, 0, 0)))
    other = record(b'WRLD', 0x99, sub(b'EDID', b'Other\0')) + group(
        0x99, 1, record(b'CELL', 0x98, b'') + group(0x98, 6, group(0x98, 9, refr(0x97, BOX, (5, 5, 5))))
    )
    children = pcell + group(0x10, 6, group(0x10, 8, persistent))
    children += group(0, 4, group(0, 5, cell + group(0x11, 6, group(0x11, 9, temporary))))
    return body + group(b'WRLD', 0, other + world + group(WORLD, 1, children))


def test_references_overrides_collections_and_enable_parents(tmp_path):
    temp = (
        refr(0xA1, BOX, (1000, 2010, 0), (0, 0, np.pi / 2))
        + refr(0xA2, BOX, (0, 0, 0), flags=pl.INITIALLY_DISABLED)
        + refr(0xA3, BOX, (10, 10, 0), parent=(0xA2, 0))  # parent starts disabled
        + refr(0xA4, BOX, (20, 20, 0), parent=(0xA2, 1))  # opposite of its parent: enabled
        + refr(0xA5, SCOL, (3000, 3000, 0), (0, 0, np.pi / 2), 2.0)
        + refr(0xA6, 0x555, (1, 1, 1))  # base that is not a placeable model
        + refr(0xA7, BOX, (40, 40, 0))
    )
    persistent = refr(0xB1, BOX, (2000, 500, 0), scale=0.5)
    (tmp_path / 'Test.esm').write_bytes(world_plugin(temp, persistent))
    # an override moves A1 and deletes A7
    over = tes4(('Test.esm',)) + group(
        b'WRLD',
        0,
        record(b'WRLD', WORLD, b'')
        + group(
            WORLD,
            1,
            group(
                0,
                4,
                group(
                    0,
                    5,
                    record(b'CELL', 0x11, b'')
                    + group(
                        0x11,
                        6,
                        group(
                            0x11,
                            9,
                            refr(0xA1, BOX, (1500, 2010, 0)) + refr(0xA7, BOX, (0, 0, 0), flags=grassgen.DELETED),
                        ),
                    ),
                ),
            ),
        ),
    )
    (tmp_path / 'Patch.esp').write_bytes(over)
    names = ['Test.esm', 'Patch.esp']
    state = pl.read_placement_data(names, {n.lower(): str(tmp_path / n) for n in names})
    assert state.world_id == WORLD and state.plugins == [('Test.esm', '00'), ('Patch.esp', '01')]
    assert state.grass_bounds[GRASS] == (-20, -10, 0, 20, 10, 30)
    assert state.grass_models[GRASS] == 'meshes\\landscape\\grass\\testgrass.nif'
    assert sorted(state.refs) == [0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xB1] and 0x97 not in state.refs
    placed = pl.flatten(state)
    assert placed.models == ('meshes\\test\\box.nif',)
    by_ref = {}
    for i in range(len(placed)):
        by_ref.setdefault(int(placed.reference[i]), []).append(i)
    assert sorted(by_ref) == [0xA1, 0xA4, 0xA5, 0xB1]  # A2 and A3 start disabled, A6 has no model
    (i,) = by_ref[0xA1]
    assert np.allclose(placed.position[i], (1500, 2010, 0)) and np.allclose(placed.rotation[i], np.eye(3))
    (i,) = by_ref[0xB1]
    assert (
        placed.scale[i] == 0.5
        and np.allclose(placed.box_min[i], (1968, 484, 0))
        and np.allclose(placed.box_max[i], (2032, 516, 50))
    )
    # the collection: scale 2, quarter turn (model x -> world -y)
    a, b = by_ref[0xA5]
    assert np.allclose(placed.position[a], (3000, 2800, 0)) and placed.scale[a] == 2.0
    assert np.allclose(placed.position[b], (3400, 3000, 20)) and placed.scale[b] == 4.0
    assert np.allclose(placed.rotation[b], pl.euler_matrix(0, 0, np.pi), atol=1e-6)
    assert set(placed.reference_base[[a, b]].tolist()) == {SCOL} and set(placed.base[[a, b]].tolist()) == {BOX}
    assert placed.counts['disabled'] == 2 and placed.counts['scol_parts'] == 2 and placed.counts['no_base'] == 1


# ----------------------------------------------------------------------------- cell queries
def _closest_on_triangle(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    den = 1 / (va + vb + vc)
    return a + ab * (vb * den) + ac * (vc * den)


def _reference_distance(x, y, z0, length, tri):
    def f(t):
        p = np.array([x, y, z0 + t * length])
        return np.linalg.norm(p - _closest_on_triangle(p, *tri))

    a, b = 0.0, 1.0  # the distance to a convex set is convex along the segment
    for _ in range(90):
        m1, m2 = a + (b - a) / 3, b - (b - a) / 3
        if f(m1) < f(m2):
            b = m2
        else:
            a = m1
    return f((a + b) / 2)


def test_vertical_segment_to_triangle_distance_matches_a_reference():
    rng = np.random.default_rng(7)
    n = 160
    tri = rng.uniform(-60, 60, (n, 3, 3))
    tri[:20] *= 0.1
    tri[20:40, 2] = tri[20:40, 1]  # degenerate: an edge
    tri[40:50] = tri[40:50, :1]  # degenerate: a point
    x, y, z0 = rng.uniform(-40, 40, n), rng.uniform(-40, 40, n), rng.uniform(-80, 20, n)
    got = np.sqrt(cg.vertical_segment_triangle_d2(x, y, z0, 155.0, tri))
    want = np.array([_reference_distance(x[i], y[i], z0[i], 155.0, tri[i]) for i in range(n)])
    assert np.abs(got - want).max() < 1e-5 and (got == 0).any()


def _random_geometry(rng) -> cg.CellGeometry:
    nt = 500
    c = rng.uniform(-300, 4400, (nt, 1, 3))
    c[:, :, 2] = rng.uniform(-100, 400, (nt, 1))
    g = cg.CellGeometry(2, -3)
    g.triangles = c + rng.normal(0, 1, (nt, 3, 3)) * rng.choice([8, 40, 160, 600], (nt, 1, 1))
    g.triangle_radius = np.where(rng.random(nt) < 0.2, rng.uniform(0, 6, nt), 0.0)
    g.triangle_owner = rng.integers(0, 100, nt)
    sc = rng.uniform(0, 4096, (12, 1, 3))
    sc[:, :, 2] = rng.uniform(-50, 200, (12, 1))
    g.segments = sc + rng.normal(0, 30, (12, 2, 3))
    g.segment_radius = rng.uniform(2, 40, 12)
    g.segment_owner = rng.integers(100, 200, 12)
    planes, starts, lo, hi = [], [0], [], []
    for _ in range(20):
        ctr = np.array([rng.uniform(0, 4096), rng.uniform(0, 4096), rng.uniform(0, 150)])
        h = rng.uniform(20, 400, 3)
        r = rot_z(rng.uniform(0, 180))
        n = np.concatenate([r.T, -r.T])
        planes.append(np.column_stack([n, -(n @ ctr) - np.tile(h, 2)]))
        starts.append(starts[-1] + 6)
        ext = np.abs(r) @ h
        lo.append(ctr - ext)
        hi.append(ctr + ext)
    g.planes, g.solid_start = np.concatenate(planes), np.array(starts)
    g.solid_radius, g.solid_owner = np.zeros(20), rng.integers(200, 300, 20)
    g.solid_min, g.solid_max = np.stack(lo), np.stack(hi)
    return g


def _brute_cast(g, pts, height, depth, mode, radius, hx, hy):
    p = pts - g.origin
    length = height + depth
    none = np.iinfo(np.int64).max
    owner = np.full(len(p), none)
    for i in range(len(p)):
        nt = len(g.triangles)
        x, y, z0 = np.full(nt, p[i, 0]), np.full(nt, p[i, 1]), np.full(nt, p[i, 2] - depth)
        if mode == cg.MODE_BOX:
            half = np.tile([hx[i], hy[i], length / 2], (nt, 1)) + g.triangle_radius[:, None]
            hit = cg.box_triangle_overlap(np.stack([x, y, z0 + length / 2], 1), half, g.triangles)
        else:
            reach = (radius[i] if mode == cg.MODE_CAPSULE else 0.0) + g.triangle_radius
            hit = cg.vertical_segment_triangle_d2(x, y, z0, length, g.triangles) <= reach**2
        if hit.any():
            owner[i] = min(owner[i], g.triangle_owner[hit].min())
        ns = len(g.segments)
        p0 = np.tile([p[i, 0], p[i, 1], p[i, 2] - depth], (ns, 1))
        d = np.zeros((ns, 3))
        d[:, 2] = length
        wide = max(hx[i], hy[i]) if mode == cg.MODE_BOX else (radius[i] if mode == cg.MODE_CAPSULE else 0.0)
        hit = (
            cg.segment_segment_d2(p0, d, g.segments[:, 0], g.segments[:, 1] - g.segments[:, 0])
            <= (wide + g.segment_radius) ** 2
        )
        if mode == cg.MODE_BOX:  # the box must also overlap the collider's bounding box
            lo = g.segments.min(1) - g.segment_radius[:, None] - [hx[i], hy[i], length]
            hi = g.segments.max(1) + g.segment_radius[:, None] + [hx[i], hy[i], 0]
            hit &= ((p0 >= lo) & (p0 <= hi)).all(1)
        if hit.any():
            owner[i] = min(owner[i], g.segment_owner[hit].min())
        if mode != cg.MODE_LINE:
            mid = np.array([p[i, 0], p[i, 1], p[i, 2] - depth + length / 2])
            for k in range(len(g.solid_radius)):
                pln = g.planes[g.solid_start[k] : g.solid_start[k + 1]]
                if (pln[:, :3] @ mid + pln[:, 3]).max() <= g.solid_radius[k]:
                    owner[i] = min(owner[i], g.solid_owner[k])
    return np.where(owner == none, -1, owner)


@pytest.mark.parametrize('mode', [cg.MODE_LINE, cg.MODE_CAPSULE, cg.MODE_BOX])
def test_binned_cast_equals_testing_every_pair(mode, monkeypatch):
    rng = np.random.default_rng(3)
    g = _random_geometry(rng)
    n = 250
    pts = np.column_stack([rng.uniform(0, 4096, n), rng.uniform(0, 4096, n), rng.uniform(-50, 300, n)]) + g.origin
    radius, hx, hy = rng.uniform(2, 30, n), rng.uniform(2, 40, n), rng.uniform(2, 40, n)
    want = _brute_cast(g, pts, 150, 5, mode, radius, hx, hy)
    got = g.cast(pts, height=150, depth=5, mode=mode, radius=radius, half_x=hx, half_y=hy)
    assert (got == want).all() and 0 < (got >= 0).sum() < n
    monkeypatch.setattr(cg, 'PAIR_CHUNK', 300)  # many small chunks
    assert (g.cast(pts, height=150, depth=5, mode=mode, radius=radius, half_x=hx, half_y=hy) == want).all()


def test_box_overlap_never_misses_a_sampled_contact():
    rng = np.random.default_rng(5)
    c, h, t = rng.uniform(-30, 30, (300, 3)), rng.uniform(2, 30, (300, 3)), rng.uniform(-70, 70, (300, 3, 3))
    got = cg.box_triangle_overlap(c, h, t)
    u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    k = u + v <= 1
    for i in range(300):
        pts = t[i, 0] + u[k][:, None] * (t[i, 1] - t[i, 0]) + v[k][:, None] * (t[i, 2] - t[i, 0])
        if (np.abs(pts - c[i]) <= h[i]).all(1).any():
            assert got[i]
    assert 0 < got.sum() < 300


# ----------------------------------------------------------------------------- cache files
def lattice_cache(folder: Path, cx: int, cy: int, form=GRASS, step=32, z=0.0) -> Path:
    """One cell with a blade every ``step`` units (positions exact in half floats near the origin)."""
    xs = np.arange(step / 2, 4096, step)
    gx, gy = np.meshgrid(xs, xs)
    rows = np.zeros((gx.size, 16), np.float32)
    bx, by = int(cx / 12) * 12 * 4096, int(cy / 12) * 12 * 4096
    rows[:, 0], rows[:, 1], rows[:, 2] = gx.ravel() + cx * 4096 - bx, gy.ravel() + cy * 4096 - by, z
    rows[:, 3] = 0.5
    rows[:, 4] = rows[:, 9] = rows[:, 11] = 1.0
    grass = grassgen.Grass(form, 'Landscape\\Grass\\TestGrass.nif')
    half = len(rows) // 2
    data = grassgen.encode_cell(
        cx,
        cy,
        {form: (grass, [rows[:half].tolist(), rows[half:].tolist(), [], []])},
        {'landscape\\grass\\testgrass.nif': 5000},
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / grassgen.cell_file_name(cx, cy)
    path.write_bytes(data)
    return path


def test_raw_cache_round_trip_and_block_filter(tmp_path):
    path = lattice_cache(tmp_path, 0, 0)
    data = path.read_bytes()
    raw = G.read_gid_raw(path)
    assert G.encode_gid_raw(raw) == data and raw.blade_count == 128 * 128
    block = raw.groups[0].blocks[0]
    assert G.filter_block(raw, block, np.ones(len(block.words), bool)) is block
    assert G.filter_block(raw, block, np.zeros(len(block.words), bool)) is None
    keep = np.zeros(len(block.words), bool)
    keep[10:14] = True
    part = G.filter_block(raw, block, keep)
    pts = G.block_positions(raw, part)
    assert part.modified and len(pts) == 4 and np.array_equal(pts, G.block_positions(raw, block)[10:14])
    c = np.array(struct.unpack_from('<6f', part.header))
    assert np.allclose(c[:3] - c[3:], pts.min(0) - 30) and np.allclose(c[:3] + c[3:], pts.max(0) + 30)
    assert struct.unpack_from('<3I', part.header, 24) == (0, 4, 16)
    with pytest.raises(ValueError):
        G.parse_gid_raw(data[:-7], path.name)


def placed(models, rows) -> pl.Placements:
    """rows: (base form, model index, position, rz degrees, scale)."""
    n = len(rows)
    return pl.Placements(
        np.array([r[0] for r in rows], np.uint32),
        np.arange(1, n + 1, dtype=np.uint32),
        np.array([r[0] for r in rows], np.uint32),
        np.array([r[2] for r in rows], np.float64).reshape(n, 3),
        np.array([pl.euler_matrix(0, 0, np.radians(r[3])) for r in rows]).reshape(n, 3, 3),
        np.array([r[4] for r in rows], np.float64),
        np.array([r[1] for r in rows], np.int32),
        tuple(models),
        np.full((n, 3), np.nan),
        np.full((n, 3), np.nan),
        {'references': n},
    )


@pytest.fixture()
def scene(tmp_path):
    stage = tmp_path / 'stage'
    for res, data in (
        ('meshes\\test\\box.nif', box_nif()),
        ('meshes\\test\\clutter.nif', box_nif(layer=4)),
        ('meshes\\test\\broken.nif', b'Gamebryo File Format, Version 20.2.0.7\n' + b'\0' * 9),
    ):
        p = staged_path(stage, res)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    gids = tmp_path / 'gid'
    lattice_cache(gids, 0, 0)
    lattice_cache(gids, 3, 0)  # nothing stands here
    models = (
        'meshes\\test\\box.nif',
        'meshes\\test\\clutter.nif',
        'meshes\\test\\broken.nif',
        'meshes\\test\\absent.nif',
    )
    return stage, gids, models


def culled_xy(folder: Path, cx=0, cy=0) -> set[tuple[int, int]]:
    """Lattice positions missing from the culled cell."""
    raw = G.read_gid_raw(folder / grassgen.cell_file_name(cx, cy))
    G.validate_cell(G.read_gid(folder / grassgen.cell_file_name(cx, cy)))
    kept = {(int(x), int(y)) for g in raw.groups for b in g.blocks for x, y, _z in G.block_positions(raw, b)}
    xs = range(16, 4096, 32)
    return {(x + cx * 4096, y + cy * 4096) for x in xs for y in xs} - kept


def run(scene, rows, out, **settings):
    stage, gids, models = scene
    st = gc.RaycastSettings(width=8.0, **settings)  # capsule radius 4, box half width 4
    report = gc.cull_cache(
        gids,
        out,
        placed(models, rows),
        {GRASS: (-20, -10, 0, 20, 10, 30)},
        [('Test.esm', '00')],
        st,
        model_root=stage,
        log=lambda m: None,
    )
    return report


# The box model is 128 x 64 x 100 (x, y, z). Turned a quarter it covers x 968..1032, y 1946..2074.
BOX_ROW = (BOX, 0, (1000, 2010, 0), 90, 1.0)
BOX_BLADES = {(x, y) for x in (976, 1008) for y in (1968, 2000, 2032, 2064)}


@pytest.mark.parametrize('mode', [cg.MODE_LINE, cg.MODE_CAPSULE, cg.MODE_BOX])
def test_cull_removes_exactly_the_blades_under_the_object(scene, tmp_path, mode):
    out = tmp_path / 'out'
    report = run(scene, [BOX_ROW], out, mode=mode)
    assert culled_xy(out) == BOX_BLADES
    assert report.culled == 8 and report.blades == 2 * 128 * 128 and report.cells == 2 and report.cells_changed == 1
    assert report.by_grass == {GRASS: 8} and report.by_object == {BOX: 8} and report.models_needed == 1
    # the cell nothing stands in is copied bit for bit
    name = grassgen.cell_file_name(3, 0)
    assert (out / name).read_bytes() == (scene[1] / name).read_bytes()
    gc.write_report(report, out / gc.REPORT_NAME, object_names={BOX: 'meshes\\test\\box.nif'})
    saved = json.loads((out / gc.REPORT_NAME).read_text(encoding='utf-8'))
    assert (
        saved['by_object'] == {f'{BOX:08X}': {'culled': 8, 'model': 'meshes\\test\\box.nif'}} and saved['culled'] == 8
    )


def test_capsule_width_reaches_past_the_edge_and_inside_counts(scene, tmp_path):
    # radius 12 reaches the lattice line 8 units east of the box (x 1040) and the one 10 units
    # south of it (y 1936), but not the corner between them (12.8 units away)
    stage, gids, models = scene
    st = gc.RaycastSettings(width=24.0)
    gc.cull_cache(gids, tmp_path / 'a', placed(models, [BOX_ROW]), {}, [], st, model_root=stage, log=lambda m: None)
    want = {(x, y) for x in (976, 1008, 1040) for y in (1936, 1968, 2000, 2032, 2064)} - {(1040, 1936)}
    assert culled_xy(tmp_path / 'a') == want
    # a box 600 tall whose walls are far from the probe: only "inside the convex shape" can block
    p = staged_path(stage, 'meshes\\test\\hall.nif')
    p.write_bytes(box_nif(half=(200, 200, 600), centre=(0, 0, 0)))
    rows = [(0x950, 4, (2000, 2000, 300), 0, 1.0)]
    tall = models + ('meshes\\test\\hall.nif',)
    for mode, expect in ((cg.MODE_CAPSULE, 13 * 13), (cg.MODE_BOX, 13 * 13), (cg.MODE_LINE, 0)):
        out = tmp_path / f'hall{mode}'
        st = gc.RaycastSettings(width=8.0, mode=mode)
        r = gc.cull_cache(gids, out, placed(tall, rows), {}, [], st, model_root=stage, log=lambda m: None)
        assert r.culled == expect, mode


def test_what_does_not_block(scene, tmp_path):
    # a clutter-layer body, an object far above the grass, a damaged mesh and a missing one
    rows = [
        (0x910, 1, (506, 510, 0), 0, 1.0),
        (BOX, 0, (2500, 2500, 400), 0, 1.0),
        (0x911, 2, (3000, 500, 0), 0, 1.0),
        (0x912, 3, (3500, 500, 0), 0, 1.0),
    ]
    report = run(scene, rows, tmp_path / 'a')
    assert report.culled == 0 and report.models_missing == ['meshes\\test\\absent.nif']
    assert list(report.models_with_collision_problems) == ['meshes\\test\\broken.nif']
    # the same clutter body blocks once its layer is asked for
    assert run(scene, rows[:1], tmp_path / 'b', layers=(1, 4)).culled == 8
    # just below the top of the probe it blocks: bottom of the box at z = 149
    assert run(scene, [(BOX, 0, (2500, 2500, 149), 0, 1.0)], tmp_path / 'c').culled == 8
    assert run(scene, [(BOX, 0, (2500, 2500, 160), 0, 1.0)], tmp_path / 'd').culled == 0
    # ignored objects and exempt grass
    assert run(scene, [BOX_ROW], tmp_path / 'e', ignore_forms=f'{BOX:X}:Test.esm').culled == 0
    assert run(scene, [BOX_ROW], tmp_path / 'f', ignore_grass_forms=f'{GRASS:X}:test.ESM').culled == 0


def test_collision_store_gives_back_the_models_as_decoded(tmp_path):
    """The collision store writes a decoded model's arrays at aligned offsets and
    gives back the same model, in place; an unusable model keeps its problem."""
    rng = np.random.default_rng(3)
    full = nifcollision.CollisionModel(
        triangles=rng.random((5, 3, 3), dtype=np.float32),
        triangle_radius=rng.random(5, dtype=np.float32),
        triangle_layer=np.array([1, 2, 13, 1, 4], np.uint8),
        segments=rng.random((2, 2, 3), dtype=np.float32),
        segment_radius=rng.random(2, dtype=np.float32),
        segment_layer=np.array([4, 31], np.uint8),
        solids=[(rng.random((6, 4)), np.float32(0.25), 13, 1, 3), (rng.random((4, 4)), 0.0, 1, 4, 1)],
        bodies=3,
        layers=(1, 4, 13),
        unsupported=('hknpCompressedMeshShape (not read)',),
    )
    file = str(tmp_path / 'collision_1.bin')
    with open(file, 'wb') as f:
        entries = {
            'meshes\\a.nif': (file, gc._write_model(f, full, 'unsupported: x')),
            'meshes\\empty.nif': (file, gc._write_model(f, nifcollision.CollisionModel(), None)),
            'meshes\\gone.nif': (file, gc._write_model(f, None, 'missing')),
        }
    refs = [r for name in gc._ARRAYS for r in [entries['meshes\\a.nif'][1]['model']['arrays'][name]]]
    assert all(at % gc.STORE_ALIGN == 0 for at, _d, _s in refs)
    gc._STORE.clear()
    try:
        gc._STORE.update(parts=('index',), entries=entries)
        got, problem = gc._stored_model('Meshes/A.nif')
        assert problem == 'unsupported: x'
        for name in gc._ARRAYS:
            a, b = getattr(full, name), getattr(got, name)
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), name
            assert b.flags.c_contiguous
        assert len(got.solids) == 2
        for (pa, *ra), (pb, *rb) in zip(full.solids, got.solids):
            assert pa.dtype == pb.dtype and np.array_equal(pa, pb) and ra == rb
            assert [type(x) for x in ra] == [type(x) for x in rb]
        assert (got.bodies, got.layers, got.unsupported) == (full.bodies, full.layers, full.unsupported)
        empty, none = gc._stored_model('meshes\\empty.nif')
        assert empty.empty and none is None and not empty.solids
        assert gc._stored_model('meshes\\gone.nif') == (None, 'missing')
        assert gc._stored_model('meshes\\other.nif') is None  # (decoded by the worker itself)
    finally:
        gc._STORE.clear()


def test_workers_load_each_part_of_the_store_index_once(tmp_path):
    """A worker loads only the index parts it has not loaded (a later worldspace's
    culling published the whole index again, and every worker read all of it); what it loaded
    stays across each worldspace's _init_worker; another store's parts start it afresh."""
    store = gc.CollisionStore(tmp_path / 'store')
    assert store.publish() == ()
    store.add({'meshes\\a.nif': ('f1', {'problem': 'missing', 'model': None})})
    one = store.publish()
    assert store.publish() == one and len(one) == 1  # (nothing new: no new part)
    store.add({'meshes\\b.nif': ('f1', {'problem': None, 'model': None})})
    two = store.publish()
    assert two[:1] == one and len(two) == 2 and len(store.entries) == 2
    gc._STORE.clear()
    try:
        gc._use_store(one)
        Path(one[0]).unlink()  # (read again, it would fail)
        gc._init_worker(gc.RaycastSettings(), {}, frozenset(), str(tmp_path), ('meshes\\a.nif',))
        gc._use_store(two)
        assert gc._stored_model('meshes\\a.nif') == (None, 'missing')
        assert gc._stored_model('meshes\\b.nif') == (None, None)
        other = gc.CollisionStore(tmp_path / 'other')
        other.add({'meshes\\c.nif': ('f2', {'problem': 'unreadable: x', 'model': None})})
        gc._use_store(other.publish())
        assert gc._stored_model('meshes\\a.nif') is None
        assert gc._stored_model('meshes\\c.nif') == (None, 'unreadable: x')
    finally:
        gc._STORE.clear()


def test_culling_on_workers_decodes_each_model_once(scene, tmp_path):
    """On a pool the models are decoded once into the collision store, and the
    culled cache and the report are the same as from one process. A second worldspace's culling
    on the same pool decodes nothing it needs again."""
    from fo4grasslod.stagepool import StagingPool

    stage, gids, models = scene
    rows = [
        BOX_ROW,
        (0x911, 1, (3000, 500, 0), 0, 1.0),
        (0x912, 2, (3100, 500, 0), 0, 1.0),
        (0x913, 3, (3200, 500, 0), 0, 1.0),
    ]

    def cull(out, **kw):
        return gc.cull_cache(
            gids,
            out,
            placed(models, rows),
            {GRASS: (-20, -10, 0, 20, 10, 30)},
            [('Test.esm', '00')],
            gc.RaycastSettings(width=8.0, layers=(1, 4)),
            model_root=stage,
            log=lambda m: None,
            **kw,
        )

    def same(a, b):
        files = sorted(p.name for p in a.glob('*.gid'))
        assert files == sorted(p.name for p in b.glob('*.gid')) and files
        assert all((a / n).read_bytes() == (b / n).read_bytes() for n in files)

    alone = cull(tmp_path / 'alone')
    pool = StagingPool(2)
    try:
        first = cull(tmp_path / 'first', pool=pool, workers=2)
        again = cull(tmp_path / 'again', pool=pool, workers=2)
        store = pool.collision_store
    finally:
        pool.close()
    assert alone.culled == first.culled == again.culled > 8  # (the box and the clutter)
    for r in (first, again):
        same(tmp_path / 'alone', tmp_path / ('first' if r is first else 'again'))
        assert (r.by_grass, r.by_object) == (alone.by_grass, alone.by_object)
        assert r.models_missing == alone.models_missing == ['meshes\\test\\absent.nif']
        assert r.models_with_collision_problems == alone.models_with_collision_problems
        assert list(r.models_with_collision_problems) == ['meshes\\test\\broken.nif']
    assert alone.models_decoded == 0 and first.models_decoded == first.models_needed == 4
    assert again.models_decoded == 0 and store.decoded == 4 and not store.folder.exists()
    assert len(store.parts) == 1  # (the second culling added no part to the index)
    # (without a staging pool: a store of the culling's own, gone afterwards)
    own = cull(tmp_path / 'own', workers=2)
    same(tmp_path / 'alone', tmp_path / 'own')
    assert own.models_decoded == 4 and own.culled == alone.culled


def test_survey_keeps_only_objects_near_grass(scene, tmp_path):
    stage, gids, models = scene
    p = placed(
        models,
        [
            BOX_ROW,
            (BOX, 0, (1000, 2010, 2000), 0, 1.0),
            (BOX, 0, (9000, 9000, 0), 0, 1.0),
            (0x913, 3, (100, 100, 0), 0, 1.0),
        ],
    )
    # object bounds: the second is high above the grass, the third outside every cell with grass
    p.box_min[:3] = p.position[:3] - (64, 64, 0)
    p.box_max[:3] = p.position[:3] + (64, 64, 100)
    fetched = []
    report = gc.cull_cache(
        gids,
        tmp_path / 'out',
        p,
        {},
        [],
        gc.RaycastSettings(width=8.0),
        model_root=stage,
        fetch=fetched.extend,
        workers=2,
        log=lambda m: None,
    )
    # the model without bounds (index 3) is always a candidate
    assert sorted(fetched) == ['meshes\\test\\absent.nif', 'meshes\\test\\box.nif']
    assert report.candidate_instances == 2 and report.culled == 8 and culled_xy(tmp_path / 'out') == BOX_BLADES


# ----------------------------------------------------------------------------- settings
def test_settings_file_form_lists_and_probe_sizes(tmp_path):
    ini = tmp_path / 'GrassCull.ini'
    ini.write_text(
        '[RayCastConfig]\n; comment\nRay-cast-height = 200.0\nRay-cast-depth=10\n'
        'Ray-cast-collision-layers = "1 2, 13+20 99 x"\nRay-cast-mode = 2\nRay-cast-width-multiplier = 0.5 ; half\n'
        'Ray-cast-ignore-forms = "1812A:Skyrim.esm;1812D:Skyrim.esm"\nRay-cast-width = abc\nUnknown-key = 1\n',
        encoding='utf-8',
    )
    notes = []
    st = gc.read_settings(ini, log=notes.append)
    assert (st.height, st.depth, st.layers, st.mode, st.width_multiplier) == (200.0, 10.0, (1, 2, 13, 20), 2, 0.5)
    assert st.width == 0.0 and len(notes) == 1 and not st.problems()
    assert gc.read_settings(None) == gc.RaycastSettings() == gc.read_settings(tmp_path / 'absent.ini')
    assert gc.RaycastSettings().layers == (1, 2, 13, 20, 31)
    assert gc.RaycastSettings(mode=3, height=0, depth=0, width_multiplier=0, layers=()).problems()

    plugins = [('Fallout4.esm', '00'), ('Mod.esp', '13'), ('Light.esl', 'FE002')]
    notes = []
    forms = gc.parse_form_list(
        '1812A:fallout4.ESM; 0A0801:Mod.esp;12345ABC:Light.esl;zz:Mod.esp;1:Gone.esp;',
        plugins,
        name='x',
        log=notes.append,
    )
    assert forms == {0x0001812A, 0x130A0801, 0xFE002ABC} and len(notes) == 2

    # PhysicsRaycast::GetVolumeSize
    st = gc.RaycastSettings()
    assert gc.volume_size(st, None) == (20.0, 20.0, 20.0)
    assert gc.volume_size(st, (-50, -10, 0, 50, 30, 80)) == pytest.approx((15.0, 6.0, 7.5))
    assert gc.volume_size(st, (0, 0, 0, 0, 0, 0)) == pytest.approx((6.0, 6.0, 6.0))
    assert gc.volume_size(st, (0, -8, 0, 0, 8, 0)) == pytest.approx((6.0, 2.4, 3.0))
    assert gc.volume_size(gc.RaycastSettings(width=30.0), (-50, -10, 0, 50, 30, 80)) == (15.0, 15.0, 15.0)


# ----------------------------------------------------------------------------- staging, CLI, WebUI
def test_staging_hook_culls_into_staging_and_cleans_up(tmp_path):
    from fo4grasslod import staging
    from fo4grasslod.xedit_stage import CopyResult

    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    (data_dir / 'Test.esm').write_bytes(world_plugin(refr(0xA1, BOX, (1000, 2010, 0), (0, 0, np.pi / 2))))
    stage = tmp_path / 'stage'
    gids = tmp_path / 'gid'
    lattice_cache(gids, 0, 0)
    ini = tmp_path / 'GrassCull.ini'
    ini.write_text('Ray-cast-width = 8\n', encoding='utf-8')

    class Session:
        def __init__(self):
            self.copied = []

        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data_dir))

        def copy(self, resources, allow_missing=False):
            self.copied += list(resources)
            for res in resources:
                if res == 'meshes\\test\\box.nif':
                    p = staged_path(stage, res)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(box_nif())
            return CopyResult(tuple(resources), ())

    s = Session()
    out, report = staging.cull_grass_cache(s, stage, gids, staging.CullRequest(str(ini), workers=1))
    assert out == stage / 'CulledGrass' and culled_xy(out) == BOX_BLADES
    assert s.copied == ['meshes\\test\\box.nif'] and not staged_path(stage, 'meshes\\test\\box.nif').exists()
    assert report['culled'] == 8 and report['settings']['width'] == 8.0
    saved = json.loads((out / gc.REPORT_NAME).read_text(encoding='utf-8'))
    assert saved['by_object'][f'{BOX:08X}']['model'] == 'meshes\\test\\box.nif'
    assert list(saved)[:2] == ['level', 'settings'] and saved['level'] == report['level'] == 'light'
    assert saved['by_grass'] == {f'{GRASS:08X}': {'culled': 8, 'model': 'meshes\\landscape\\grass\\testgrass.nif'}}
    # The build's form: culled cache in Runtime\Grass holding only .gid files, report elsewhere.
    runtime_grass, reports = tmp_path / 'Runtime' / 'Grass', tmp_path / 'reports'
    runtime_grass.mkdir(parents=True)
    (runtime_grass / 'Commonwealthx0099y0099.gid').write_bytes(b'stale')
    req = staging.CullRequest(str(ini), workers=1, target_dir=str(runtime_grass), report_dir=str(reports))
    out2, _ = staging.cull_grass_cache(s, stage, gids, req)
    assert out2 == runtime_grass and culled_xy(out2) == BOX_BLADES
    assert all(p.suffix == '.gid' for p in out2.iterdir()) and not (out2 / 'Commonwealthx0099y0099.gid').exists()
    assert (reports / gc.REPORT_NAME).is_file()
    with pytest.raises(ValueError, match='original grass cache'):
        staging.cull_grass_cache(s, stage, runtime_grass, req)


def test_webui_and_cli_options(tmp_path, monkeypatch, capsys):
    """Grass cache culling: on by default (Strong), and only with a generated cache."""
    import webui
    from fo4grasslod import cli

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    gids = tmp_path / 'gid'
    lattice_cache(gids, 0, 0)
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    # A cache of the user's own: never culled, whatever the level says.
    cmd, _ = webui._validate_payload({'fo4edit': str(fo4), 'gids': str(gids), 'cull_grass': 'strong'})
    assert '--cull-grass' not in cmd
    # A generated cache: culled unless the level is off.
    cmd, _ = webui._validate_payload({'fo4edit': str(fo4), 'generate_gid': True})
    assert '--generate-gid' in cmd and '--cull-grass' in cmd
    cmd, _ = webui._validate_payload({'fo4edit': str(fo4), 'generate_gid': True, 'cull_grass': 'off'})
    assert cmd[cmd.index('--cull-grass') + 1] == 'off'
    page = (
        webui.HTML
        if hasattr(webui, 'HTML')
        else ''.join(
            p.read_text(encoding='utf-8') for p in Path(webui.__file__).parent.glob('fo4grasslod/webui_static/*.*')
        )
    )
    assert 'id="cull_grass"' in page and "cull_grass: $('cull_grass').value" in page
    assert "setOff('cull_grass', !$('generate_gid').checked, 'no_generation')" in page

    seen = {}
    monkeypatch.setattr(cli, 'run_full_build', lambda *a, **k: seen.update(k) or (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setattr(cli, 'cleanup_xedit_artifacts', lambda exe: [])
    bad = tmp_path / 'bad.ini'
    bad.write_text('Ray-cast-mode = 7\n', encoding='utf-8')
    gen = ['--fo4edit', str(fo4), '--generate-gid']
    assert cli.main([*gen, '--cull-config', str(bad)]) == 2
    assert cli.main([*gen, '--cull-config', str(tmp_path / 'no.ini')]) == 2
    good = tmp_path / 'good.ini'
    good.write_text('Ray-cast-mode = 0\n', encoding='utf-8')
    with pytest.raises(SystemExit):
        cli.main([*gen, '--cull-config', str(good)])
    assert seen['cull_grass'] is True and Path(seen['cull_config']) == good
    assert 'Grass cache culling: Strong' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main([*gen, '--cull-grass', 'off'])
    assert seen['cull_grass'] is False and seen['cull_config'] is None
    with pytest.raises(SystemExit):
        cli.main(['--fo4edit', str(fo4), '--gids', str(gids), '--cull-grass', 'light'])
    assert seen['cull_grass'] is False and seen['cull_config'] is None
    assert 'Grass cache culling: off; it runs only with --generate-gid' in capsys.readouterr().out


def test_stage_active_assets_builds_from_the_culled_cache(tmp_path, monkeypatch):
    from fo4grasslod import staging
    from fo4grasslod.xedit_stage import CopyResult

    data_dir = tmp_path / 'Data'
    data_dir.mkdir()
    (data_dir / 'Test.esm').write_bytes(world_plugin(refr(0xA1, BOX, (1000, 2010, 0), (0, 0, np.pi / 2))))
    gids = tmp_path / 'gid'
    lattice_cache(gids, 0, 0)
    stage = tmp_path / 'stage'
    order = []

    class FakeSession:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            order.append('start')

        def load_order(self):
            order.append('load order')
            return CopyResult((), (), ('Test.esm',), str(data_dir))

        def copy(self, requested, **_kw):
            order.append(('copy', tuple(requested)))
            for res in requested:
                if res == 'meshes\\test\\box.nif':
                    p = staged_path(stage, res)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(box_nif())
            return CopyResult((), tuple(requested))

    monkeypatch.setattr(staging, 'open_copy_session', FakeSession)
    seen = []
    staged = staging.stage_active_assets(
        'fake.exe', 'fake.pas', gids, stage, on_inventory=seen.append, cull=staging.CullRequest(workers=1)
    )
    assert Path(staged.gid_dir) == stage / 'CulledGrass' and staged.cull_report['blades'] == 128 * 128
    # default settings: radius from the grass bounds (40 x 20 -> 20 / 2 * 0.3 = 3), still the 8 blades
    assert staged.cull_report['culled'] == 8 and culled_xy(stage / 'CulledGrass') == BOX_BLADES
    # the build's inventory is taken from the culled cache, after the collision meshes were fetched
    assert seen == [{'landscape\\grass\\testgrass.nif': ('Landscape\\Grass\\TestGrass.nif', 128 * 128 - 8)}]
    assert order[:3] == ['start', 'load order', ('copy', ('meshes\\test\\box.nif',))]
    # without the request nothing changes
    plain = staging.stage_active_assets('fake.exe', 'fake.pas', gids, tmp_path / 'stage2')
    assert Path(plain.gid_dir) == gids and plain.cull_report is None


def test_full_build_passes_the_cull_request(tmp_path, monkeypatch):
    from fo4grasslod import pipeline, staging

    seen = {}

    class Stop(Exception):
        pass

    def fake_stage(_exe, _script, _gids, _stage, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(pipeline, 'stage_active_assets', fake_stage)
    with pytest.raises(Stop):
        pipeline.run_full_build(
            'fake.exe',
            'fake.pas',
            tmp_path,
            tmp_path / 'out',
            workers=3,
            cull_grass=True,
            cull_config='x.ini',
            quality='medium',
        )
    out = tmp_path / 'out'
    # the culled cache ships in Runtime\Grass; reports go to the output folder.
    expected = dict(target_dir=str(out / 'Runtime' / 'Grass'), report_dir=str(out))
    assert seen['cull'] == staging.CullRequest('x.ini', 3, **expected) and 'generate' not in seen
    seen.clear()
    with pytest.raises(Stop):
        pipeline.run_full_build(
            'fake.exe', 'fake.pas', tmp_path, out, generate_gid=True, cull_grass=True, quality='medium'
        )
    assert seen['cull'] == staging.CullRequest('', 'auto', **expected)
    assert seen['generate'].report_dir == str(out)
    seen.clear()
    with pytest.raises(Stop):
        pipeline.run_full_build('fake.exe', 'fake.pas', tmp_path, tmp_path / 'out', quality='medium')
    assert 'cull' not in seen
    assert pipeline.BuildSummary().grass_cull is False


def test_cache_folders_hold_only_gid_files_and_stale_culls_are_removed(tmp_path, monkeypatch):
    from fo4grasslod import pipeline, staging

    out = tmp_path / 'out'
    grass = out / 'Runtime' / 'Grass'
    grass.mkdir(parents=True)
    (grass / 'Commonwealthx0001y0001.gid').write_bytes(b'old')
    (grass / 'keep.txt').write_text('not a cache file')

    class Stop(Exception):
        pass

    def fake_stage(*_a, **_k):
        raise Stop

    monkeypatch.setattr(pipeline, 'stage_active_assets', fake_stage)
    with pytest.raises(Stop):
        pipeline.run_full_build('fake.exe', 'fake.pas', tmp_path, out, quality='medium')  # a build without culling
    # (0.3: a build empties Output\Runtime, the culled cache with it)
    assert (out / 'Runtime').is_dir() and not any((out / 'Runtime').iterdir())
    staging.wait_for_removals()
    # Clearing a cache folder takes only its grass-cache files.
    (grass).mkdir()
    (grass / 'Commonwealthx0001y0001.gid').write_bytes(b'old')
    (grass / 'Commonwealthx0001y0002.gid.tmp').write_bytes(b'old')
    (grass / 'keep.txt').write_text('not a cache file')
    assert staging.clear_gid_folder(grass) == 2
    assert [p.name for p in grass.iterdir()] == ['keep.txt']
    assert staging.clear_gid_folder(tmp_path / 'missing') == 0
