"""Grass culling in Rust against the Python reference.

- ``collision.rs`` + ``collision_rust``: the file read in Rust, the arithmetic in numpy; the
  models must equal ``nifcollision.read_collision_model``'s, also for damaged files (or the
  Rust side gives up and the reference reads the file).
- ``cull.rs``: ``build_cell_geometry`` and ``CellGeometry.cast`` per cell, the BLAS products
  through numpy's own BLAS; the owners must equal the Python ones bit for bit.
- The culled cache is the same in every Rust code setting.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
import test_grasscull as TC

from fo4grasslod import collision_rust as cn
from fo4grasslod import collisiongrid as cg
from fo4grasslod import grasscull as gc
from fo4grasslod import hknp, rust, nifcollision
from fo4grasslod import placements as pl

pytestmark = pytest.mark.skipif(rust.load() is None, reason='the Rust library is not built here')
H = hknp.HAVOK_TO_GAME
STATIC = 0x7FFFFFFF  # a body's motion id when it does not move


def _blas():
    try:
        return rust.blas()
    except rust.Unavailable as e:
        pytest.skip(f"numpy's BLAS cannot be called here: {e}")


# ----------------------------------------------------------------------------- meshes
def _mesh_shape(p: TC.Pack, broken: bool = False) -> int:
    """An hknpCompressedMeshShape with packed and shared vertices (test_grasscull's)."""
    lo, hi = (0.0, 0.0, 0.0), (4.0, 4.0, 8.0)
    shape = p.obj('hknpCompressedMeshShape', 0xC0)
    data = p.obj('hknpCompressedMeshShapeData', 0xA0)
    p.glob.append((shape + 0x60, data))
    p.put(data + 0x20, '<4f', *lo, 0)
    p.put(data + 0x30, '<4f', *hi, 0)
    section = bytearray(0x60 * 2)
    for k in range(2):
        struct.pack_into('<6f', section, 0x60 * k + 0x30, 1.0 + k, 2.0, 3.0, 0.01, 0.01 * (k + 1), 0.02)
        struct.pack_into('<III', section, 0x60 * k + 0x48, 0, (1 << 8) | 4, ((2 if k == 0 else 0) << 8) | 3)
        struct.pack_into('<BB', section, 0x60 * k + 0x58, 4 if not broken else 40, 1)
    p.array(data + 0x50, bytes(section), 2)
    prims = bytes([9] * 8) + bytes([0, 1, 2, 3]) + bytes([0, 1, 4, 4]) + bytes([0xDE, 0xAD, 0xDE, 0xAD])
    p.array(data + 0x60, prims, 5)
    p.array(data + 0x70, struct.pack('<2H', 7, 0), 2)
    quant = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 50)]
    p.array(data + 0x80, b''.join(struct.pack('<I', x | y << 11 | z << 22) for x, y, z in quant), 4)
    p.array(data + 0x90, struct.pack('<Q', (1 << 20) | (1 << 19) << 21 | (3 << 20) << 42), 1)
    return shape


def _compound(p: TC.Pack, children, transforms) -> int:
    """An hknpDynamicCompoundShape; ``children`` offsets (None: a free slot), ``transforms``
    (rotation 3x3, translation, scale 3) each."""
    compound = p.obj('hknpDynamicCompoundShape', 0xD0)
    inst = bytearray(0x80 * len(children))
    for k, (rot, t, s) in enumerate(transforms):
        o = k * 0x80
        for c in range(3):
            struct.pack_into('<3fI', inst, o + 16 * c, *np.asarray(rot, float)[:, c], 0x7F800001 + c)
        struct.pack_into('<3fI', inst, o + 0x30, *t, 0xFFA00000)
        struct.pack_into('<4f', inst, o + 0x40, *s, 1)
    p.align()
    base = len(p.d)
    p.glob += [(base + 0x80 * k + 0x50, c) for k, c in enumerate(children) if c is not None]
    p.array(compound + 0x60, bytes(inst), len(children))
    return compound


def _scaled(p: TC.Pack, child: int, scale, translation) -> int:
    o = p.obj('hknpScaledConvexShape', 0x60)
    p.glob.append((o + 0x30, child))
    p.put(o + 0x40, '<4f', *scale, 0)
    p.put(o + 0x50, '<4f', *translation, 0)
    return o


def _capsule(p: TC.Pack, a, b, radius) -> int:
    o = p.obj('hknpCapsuleShape', 0x70)
    p.put(o + 0x14, '<f', radius)
    p.put(o + 0x50, '<4f4f', *a, 0, *b, 0)
    return o


def _sphere(p: TC.Pack, radius, centre=None) -> int:
    o = p.obj('hknpSphereShape', 0x60)
    p.put(o + 0x14, '<f', radius)
    if centre is not None:
        p.put(o + 0x30, '<HH', 1, 0x40 - 0x30)
        p.put(o + 0x40, '<4f', *centre, 0)
    return o


def _odd_polytope(p: TC.Pack, kind: str) -> int:
    """A box polytope made odd: 'few planes', 'bad faces' or 'no vertices'."""
    o = TC.box_polytope(p, (1.0, 2.0, 0.5), (0.3, 0.0, 0.0), 0.02)
    if kind == 'few planes':
        p.put(o + 0x40, '<H', 3)
    elif kind == 'bad faces':
        f_rel = struct.unpack_from('<H', p.d, o + 0x46)[0]
        for k in range(6):
            p.put(o + 0x44 + f_rel + 4 * k, '<HBB', 4 * k, 2 if k % 2 else 4, 0)
    elif kind == 'no vertices':
        p.put(o + 0x30, '<H', 2)
    return o


def _self_compound(p: TC.Pack) -> int:
    """A compound whose one instance is itself: nested until too deep."""
    compound = p.obj('hknpStaticCompoundShape', 0xD0)
    inst = bytearray(0x80)
    for c in range(3):
        struct.pack_into('<4f', inst, 16 * c, *np.eye(3)[:, c], 0)
    struct.pack_into('<4f', inst, 0x40, 1, 1, 1, 1)
    p.align()
    base = len(p.d)
    p.glob.append((base + 0x50, compound))
    p.array(compound + 0x60, bytes(inst), 1)
    return compound


def _one_body(make, layer=1, motion=STATIC) -> bytes:
    pack = TC.packfile(lambda p: [(make(p), layer, motion)])
    return TC.nif(
        [
            ('BSFadeNode', TC.node(collision=1)),
            ('bhkNPCollisionObject', TC.collision_object(0, 2)),
            ('bhkPhysicsSystem', TC.physics_block(pack)),
        ]
    )


def corpus() -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    out['box'] = TC.box_nif()
    out['box radius layer 4'] = TC.box_nif(half=(10, 80, 5), centre=(3, -4, 2), layer=4, radius=3.0)
    out['mesh'] = _one_body(_mesh_shape)
    out['mesh outside its arrays'] = _one_body(lambda p: _mesh_shape(p, broken=True))
    r = TC.rot_z(30) @ pl.euler_matrix(0.2, -0.4, 0.0)

    def compound(p):
        box = TC.box_polytope(p, (1.0, 0.5, 0.25), (0, 0, 0.1), 0.01)
        mesh = _mesh_shape(p)
        cap = _capsule(p, (0, 0, 0), (0, 0, 2), 0.3)
        return _compound(
            p,
            [box, mesh, None, cap, box],
            [
                (TC.rot_z(90), (10, 0, 0), (2, 2, 2)),
                (r, (1, 2, 3), (1, 1, 1)),
                (np.eye(3), (0, 0, 0), (1, 1, 1)),
                (r, (0, 5, 0), (1.5, 1.5, 1.5)),
                (np.eye(3), (0, 0, 0), (0, 0, 0)),  # no scale: unusable
            ],
        )

    out['compound'] = _one_body(compound, layer=2, motion=0)
    out['compound diagonal'] = _one_body(
        lambda p: _compound(p, [TC.box_polytope(p, (1, 1, 1))], [(np.eye(3), (3, 0, 0), (1, 2, 3))])
    )

    def nan_instance(p):
        box = TC.box_polytope(p, (1, 1, 1))
        return _compound(
            p, [box, box], [(np.full((3, 3), np.nan), (0, 0, 0), (1, 1, 1)), (np.eye(3), (5, 0, 0), (1, 1, 1))]
        )

    out['compound non-finite'] = _one_body(nan_instance)
    out['too deep'] = _one_body(_self_compound)
    corners = [(x, y, z) for x in (-1.0, 1.0) for y in (-2.0, 2.0) for z in (0.0, 3.0)]
    out['convex hull'] = _one_body(lambda p: TC.convex_vertices(p, corners + [(0.0, 0.0, 1.0)], 0.02))
    out['convex thin'] = _one_body(lambda p: TC.convex_vertices(p, [(0, 0, 0), (0, 0, 1), (0, 0, 0)], 0.1))
    out['convex flat'] = _one_body(lambda p: TC.convex_vertices(p, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], 0.1))
    out['scaled'] = _one_body(lambda p: _scaled(p, TC.box_polytope(p, (1, 1, 1)), (2, 1, 0.5), (0, 0, 4)))
    out['scaled rotated child'] = _one_body(
        lambda p: _scaled(
            p, _compound(p, [TC.box_polytope(p, (1, 1, 1))], [(r, (1, 0, 0), (1, 1, 1))]), (1, 3, 1), (1, 1, 1)
        )
    )
    out['capsule'] = _one_body(lambda p: _capsule(p, (0, 0, 0), (1, 2, 3), 0.4))
    out['sphere'] = _one_body(lambda p: _sphere(p, 0.7, (1, 2, 3)))
    out['sphere at origin'] = _one_body(lambda p: _sphere(p, 0.7))
    for kind in ('few planes', 'bad faces', 'no vertices'):
        out[f'polytope {kind}'] = _one_body(lambda p, k=kind: _odd_polytope(p, k))
    out['unknown class'] = _one_body(lambda p: p.obj('hknpHeightFieldShape', 0x40))
    out['mesh without data'] = _one_body(lambda p: p.obj('hknpCompressedMeshShape', 0xC0))
    # scene graphs
    pack = TC.packfile(
        lambda p: [(TC.box_polytope(p, (1.0, 0.5, 0.25)), 1, STATIC), (TC.box_polytope(p, (0.1, 0.1, 0.1)), 4, 0)]
    )
    out['nodes'] = TC.nif(
        [
            ('BSFadeNode', TC.node(children=(1, 5, 7), translation=(500, 0, 0), scale=3.0)),
            ('NiNode', TC.node(children=(2,), translation=(100, 0, 0), rotation=TC.rot_z(90), scale=2.0)),
            ('NiNode', TC.node(collision=3, translation=(0, 10, 0), rotation=r)),
            ('bhkNPCollisionObject', TC.collision_object(2, 4, 0)),
            ('bhkPhysicsSystem', TC.physics_block(pack)),
            ('NiNode', TC.node(collision=6, scale=-1.5)),
            ('bhkNPCollisionObject', TC.collision_object(5, 4, 1)),
            ('NiNode', TC.node(children=(8, 0, 7, 99), collision=9, translation=(1, 2, 3))),  # cycle, bad child
            ('BSTriShape', TC.node(collision=10)),
            ('bhkNPCollisionObject', TC.collision_object(8, 4, 7)),  # no such body
            ('bhkNPCollisionObject', b'\0' * 10),  # too short
        ]
    )
    half = TC.physics_block(pack[: len(pack) // 2])
    out['broken system'] = TC.nif(
        [
            ('NiNode', TC.node(children=(3,), collision=1)),
            ('bhkNPCollisionObject', TC.collision_object(0, 2)),
            ('bhkPhysicsSystem', half),
            ('NiNode', TC.node(collision=4)),
            ('bhkNPCollisionObject', TC.collision_object(3, 0)),  # "system" is a node
        ]
    )
    out['no collision'] = TC.nif([('NiNode', TC.node())])
    other = bytearray(TC.box_nif())
    struct.pack_into('<I', other, other.index(b'\n') + 14, 100)
    out['skyrim'] = bytes(other)
    # a real Skyrim SE header: BS version 100 has no max file path string
    sse = bytearray(TC.box_nif())
    nl = sse.index(b'\n')
    struct.pack_into('<I', sse, nl + 14, 100)
    del sse[nl + 28 : nl + 30]
    out['skyrim layout'] = bytes(sse)
    out['junk'] = b'Gamebryo File Format, Version 20.2.0.7\n' + b'\0' * 9
    return out


def _outcome(fn, data):
    try:
        return 'model', fn(data)
    except rust.Unavailable:
        return 'python', None
    except Exception as e:  # noqa: BLE001 - compared by message
        return 'error', f'{"ValueError" if isinstance(e, ValueError) else type(e).__name__}: {e}'


def _same(ref, got) -> str:
    if got[0] == 'python':
        return ''
    if ref[0] != got[0]:
        return f'{ref[0]} / {got[0]}: {ref[1] if ref[0] == "error" else got[1]}'
    if ref[0] == 'error':
        return '' if ref[1] == got[1] else f'{ref[1]} / {got[1]}'
    return rust.first_difference(ref[1], got[1]) or ''


def test_collision_records_give_the_reference_models():
    rust_read = 0
    for name, data in corpus().items():
        ref = _outcome(nifcollision.read_collision_model, data)
        got = _outcome(cn.rust_model, data)
        assert not _same(ref, got), (name, _same(ref, got))
        rust_read += got[0] != 'python'
    # all but the two files Python cannot split either ('junk'; 'skyrim' keeps FO4's header layout)
    assert rust_read == len(corpus()) - 2


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_collision_records_of_damaged_files():
    rng = np.random.default_rng(47)
    handled = total = 0
    for name, data in corpus().items():
        for k in range(60):
            b = bytearray(data)
            what = k % 4
            if what == 0:
                b = b[: int(rng.integers(0, len(b)))]
            elif what == 1:
                for _ in range(int(rng.integers(1, 5))):
                    b[int(rng.integers(0, len(b)))] = int(rng.integers(0, 256))
            elif what == 2:
                at = int(rng.integers(0, max(1, len(b) - 4)))
                b[at : at + 4] = struct.pack('<I', int(rng.choice([0, 1, 3, 255, 0xFFFF, 0x7FFFFFFF, 0xFFFFFFFF])))
            else:
                at = int(rng.integers(0, max(1, len(b) - 4)))
                b[at : at + 4] = struct.pack('<f', float(rng.choice([np.nan, np.inf, -0.0, 1e30, 3.5])))
            ref = _outcome(nifcollision.read_collision_model, bytes(b))
            got = _outcome(cn.rust_model, bytes(b))
            assert not _same(ref, got), (name, k, _same(ref, got))
            handled += got[0] != 'python'
            total += 1
    assert handled > 0.6 * total


def test_collision_read_under_each_setting():
    data = corpus()['compound']
    ref = nifcollision.read_collision_model(data)
    try:
        for mode in ('off', 'on', 'check'):
            rust.configure(mode)
            rust.parity_reset()
            got = cn.read_collision_model(data)
            assert not rust.first_difference(ref, got)
            verdict = rust.parity().get('cull_collision', {}).get('verdict')
            assert verdict == {'off': None, 'on': 'used', 'check': 'same'}[mode]
        rust.configure('check')
        rust.parity_reset()
        with pytest.raises(ValueError, match='BS version 100'):
            cn.read_collision_model(corpus()['skyrim layout'])
        assert rust.parity()['cull_collision']['verdict'] == 'same'
    finally:
        rust.configure(rust.DEFAULT_MODE)
        rust.parity_reset()


# ----------------------------------------------------------------------------- cells
def _random_model(rng, n_tri: int, layer_choices=(1, 2, 4)) -> nifcollision.CollisionModel:
    m = nifcollision.CollisionModel()
    c = rng.uniform(-200, 200, (n_tri, 1, 3))
    m.triangles = (c + rng.normal(0, 1, (n_tri, 3, 3)) * rng.choice([4, 30, 120], (n_tri, 1, 1))).astype(np.float32)
    m.triangle_radius = np.where(rng.random(n_tri) < 0.3, rng.uniform(0, 5, n_tri), 0).astype(np.float32)
    m.triangle_layer = rng.choice(layer_choices, n_tri).astype(np.uint8)
    ns = int(rng.integers(0, 4))
    m.segments = (rng.uniform(-100, 100, (ns, 1, 3)) + rng.normal(0, 30, (ns, 2, 3))).astype(np.float32)
    m.segment_radius = rng.uniform(1, 20, ns).astype(np.float32)
    m.segment_layer = rng.choice(layer_choices, ns).astype(np.uint8)
    for _ in range(int(rng.integers(0, 3))):
        first = int(rng.integers(0, n_tri))
        count = int(rng.integers(1, 13))
        k = int(rng.integers(3, 9))
        n = rng.normal(0, 1, (k, 3))
        n /= np.linalg.norm(n, axis=1)[:, None]
        planes = np.column_stack([n, -rng.uniform(5, 80, k)])
        m.solids.append((planes, float(rng.uniform(0, 3)), int(rng.choice(layer_choices)), first, count))
    return m


def _cell(rng, mode: int):
    models = [_random_model(rng, int(rng.integers(1, 120))) for _ in range(8)] + [None, nifcollision.CollisionModel()]
    n = 60
    cx, cy = -2, 5
    origin = np.array([cx * 4096.0, cy * 4096.0, 0.0])
    rot = np.array([pl.euler_matrix(*rng.uniform(-np.pi, np.pi, 3)) for _ in range(n)])
    pos = origin + np.column_stack([rng.uniform(-300, 4400, n), rng.uniform(-300, 4400, n), rng.uniform(-50, 100, n)])
    scale = rng.choice([1.0, 0.7, 2.5, -1.2, 0.0, 1.0], n)
    which = rng.integers(0, len(models), n)
    m = 3000
    pts = origin + np.column_stack([rng.uniform(0, 4096, m), rng.uniform(0, 4096, m), rng.uniform(-60, 120, m)])
    radius, hx, hy = rng.uniform(1, 30, m), rng.uniform(1, 40, m), rng.uniform(1, 40, m)
    return models, cx, cy, rot, pos, scale, which, pts, radius, hx, hy


@pytest.mark.parametrize('mode', [cg.MODE_LINE, cg.MODE_CAPSULE, cg.MODE_BOX])
@pytest.mark.parametrize('layers', [(1, 2, 4), (2,)])
def test_cell_cull_gives_the_python_owners(mode, layers):
    dgemm, _dgemv = _blas()
    assert dgemm
    rng = np.random.default_rng(100 + mode + 10 * len(layers))
    for _trial in range(4):
        models, cx, cy, rot, pos, scale, which, pts, radius, hx, hy = _cell(rng, mode)
        inst = [
            cg.Instance(models[w], rot[i], pos[i], float(scale[i]), i)
            for i, w in enumerate(which)
            if models[w] is not None and not models[w].empty
        ]
        g = cg.build_cell_geometry(cx, cy, inst, layers)
        want = g.cast(pts, height=150.0, depth=5.0, mode=mode, radius=radius, half_x=hx, half_y=hy)
        handles = {}
        for k, mdl in enumerate(models):
            if mdl is not None and not mdl.empty:
                handles[k] = rust.cull_model(mdl)
        try:
            h = np.array([handles.get(int(w), -1) for w in which], np.int64)
            mask = cg.layer_mask(layers)
            allowed = np.array([bool(mask >> i & 1) for i in range(256)])
            got, info = rust.cull_cell(cx, cy, h, rot, pos, scale, allowed, pts, radius, hx, hy, 150.0, 5.0, mode)
        finally:
            for hd in handles.values():
                rust.cull_model_free(hd)
        assert info['triangles'] == len(g.triangles) and info['segments'] == len(g.segments)
        assert info['solids'] == len(g.solid_radius)
        assert got.tobytes() == want.tobytes()
        assert 0 < (got >= 0).sum() < len(got) or g.empty


def test_cell_cull_edges():
    _blas()
    rng = np.random.default_rng(9)
    m = _random_model(rng, 50)
    h = rust.cull_model(m)
    try:
        allowed = np.ones(256, bool)
        one = dict(rotation=np.eye(3)[None], position=[[100.0, 100.0, 0.0]], scale=[1.0])

        def args(pts):
            return (
                0,
                0,
                [h],
                one['rotation'],
                one['position'],
                one['scale'],
                allowed,
                pts,
                5.0,
                5.0,
                5.0,
                150.0,
                5.0,
                1,
            )

        owner, info = rust.cull_cell(*args(np.empty((0, 3))))
        assert len(owner) == 0 and info['triangles'] > 0
        with pytest.raises(rust.Unavailable, match='not a number'):
            rust.cull_cell(*args([[100.0, np.nan, 0.0]]))
        # nothing reaches the cell: a NaN position is never binned (numpy does not fail either)
        far = (
            0,
            0,
            [h],
            one['rotation'],
            [[90000.0, 0.0, 0.0]],
            one['scale'],
            allowed,
            [[100.0, np.nan, 0]],
            5.0,
            5.0,
            5.0,
            150.0,
            5.0,
            1,
        )
        owner, info = rust.cull_cell(*far)
        assert owner.tolist() == [-1] and info['triangles'] == 0
        with pytest.raises(rust.Unavailable, match='handle'):
            rust.cull_cell(0, 0, [h + 1000], *args(np.zeros((1, 3)))[3:])
        bad = nifcollision.CollisionModel()
        bad.triangles = np.zeros((2, 3, 3))  # float64: the Python code would use these numbers as they are
        bad.triangle_radius = np.zeros(2, np.float32)
        bad.triangle_layer = np.ones(2, np.uint8)
        with pytest.raises(rust.Unavailable):
            rust.cull_model(bad)
    finally:
        rust.cull_model_free(h)


# ----------------------------------------------------------------------------- whole cache
@pytest.mark.parametrize('mode', [cg.MODE_LINE, cg.MODE_CAPSULE, cg.MODE_BOX])
def test_culled_cache_is_the_same_in_every_setting(scene, tmp_path, mode):
    _blas()
    stage, gids, models = scene
    p = TC.staged_path(stage, 'meshes\\test\\nodes.nif')
    p.write_bytes(corpus()['nodes'])
    q = TC.staged_path(stage, 'meshes\\test\\compound.nif')
    q.write_bytes(corpus()['compound'])
    models = models + ('meshes\\test\\nodes.nif', 'meshes\\test\\compound.nif')
    rows = [
        TC.BOX_ROW,
        (0x920, 4, (2000, 1000, 10), 33, 1.4),
        (0x921, 5, (3000, 3000, 0), 70, 30.0),
        (0x922, 1, (506, 510, 0), 0, 1.0),
        (0x923, 2, (3000, 500, 0), 0, 1.0),
        (0x924, 3, (100, 100, 0), 0, 1.0),
    ]
    lib = rust.load()
    before = lib.fo4gl_cull_models()
    outs = {}
    try:
        for setting in ('off', 'on', 'check'):
            rust.configure(setting)
            rust.parity_reset()
            out = tmp_path / setting
            report = TC.run((stage, gids, models), rows, out, mode=mode)
            outs[setting] = (out, report)
            got = rust.parity()
            if setting == 'off':
                assert 'cull_cells' not in got
            else:
                want = 'used' if setting == 'on' else 'same'
                assert got['cull_cells']['verdict'] == want and got['cull_collision']['verdict'].startswith(want)
            assert lib.fo4gl_cull_models() == before  # every model handed back
    finally:
        rust.configure(rust.DEFAULT_MODE)
        rust.parity_reset()
    (o0, r0) = outs['off']
    assert r0.culled > 0
    for setting in ('on', 'check'):
        o1, r1 = outs[setting]
        names = sorted(f.name for f in o0.iterdir())
        assert names == sorted(f.name for f in o1.iterdir())
        assert all((o0 / n).read_bytes() == (o1 / n).read_bytes() for n in names)
        a, b = gc.asdict(r0), gc.asdict(r1)
        for k in ('seconds', 'phases', 'output'):
            a.pop(k), b.pop(k)
        assert a == b


@pytest.fixture()
def scene(tmp_path):
    return _scene(tmp_path)


def _scene(tmp_path):
    stage = tmp_path / 'stage'
    for res, data in (
        ('meshes\\test\\box.nif', TC.box_nif()),
        ('meshes\\test\\clutter.nif', TC.box_nif(layer=4)),
        ('meshes\\test\\broken.nif', b'Gamebryo File Format, Version 20.2.0.7\n' + b'\0' * 9),
    ):
        p = TC.staged_path(stage, res)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    TC.lattice_cache(gids, 3, 0)
    models = (
        'meshes\\test\\box.nif',
        'meshes\\test\\clutter.nif',
        'meshes\\test\\broken.nif',
        'meshes\\test\\absent.nif',
    )
    return stage, gids, models


def test_blas_is_numpys_own():
    a, b = _blas()
    assert a and b and rust._blas.get('library') is not None
    assert rust._blas_self_test(a, b) == ''


# ----------------------------------------------------------------------------- LOD density's read
def _cache_file(folder, cx, cy, rng, groups):
    """A raw cache file: ``groups`` (model path bytes, blocks), each block (blades, stride);
    random half-float words (every bit pattern: NaNs, infinities and subnormals too)."""
    from fo4grasslod import gid as G

    raw = []
    for name, blocks in groups:
        bl = []
        for blades, stride in blocks:
            words = rng.integers(0, 1 << 16, (blades, stride), dtype=np.uint16)
            header = struct.pack('<6f3I', 0, 0, 0, 1, 1, 1, 0, blades, stride)
            bl.append(G.RawBlock(header, words))
        raw.append(G.RawGroup(name + b'\0', 1.0, 0x1234, b'\x01\x00\x01', bl))
    data = G.encode_gid_raw(G.RawGid('x', cx, cy, raw))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'Commonwealthx{cx:03d}y{cy:03d}.gid'
    path.write_bytes(data)
    return path


def _python_read(files, kinds):
    from fo4grasslod.gid import block_positions, read_gid_raw

    kind_of = {k: i for i, k in enumerate(kinds)}
    layout, xs, ys, ks = [], [], [], []
    for f in files:
        g = read_gid_raw(f)
        layout.append([(kind_of.get(grp.model_path.lower()), grp.blade_count) for grp in g.groups])
        for grp in g.groups:
            k = kind_of.get(grp.model_path.lower())
            if k is None:
                continue
            for b in grp.blocks:
                if len(b.words):
                    p = block_positions(g, b)
                    xs.append(p[:, 0])
                    ys.append(p[:, 1])
                    ks.append(np.full(len(p), k, np.int64))
    cat = lambda v, t: np.concatenate(v) if v else np.empty(0, t)  # noqa: E731
    return layout, cat(xs, np.float64), cat(ys, np.float64), cat(ks, np.int64)


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_lod_read_is_the_python_read(tmp_path):
    assert rust.halves_same()
    rng = np.random.default_rng(11)
    names = [
        b'Landscape\\Grass\\A.nif',
        b'meshes/landscape/grass/B.NIF',
        b'\\Meshes\\Landscape\\Grass\\c.nif',
        b'other.nif',
    ]
    files = []
    for i, (cx, cy) in enumerate(((0, 0), (-1, 5), (13, -25), (-12, -12), (30, 0))):
        groups = [
            (names[(i + k) % 4], [(int(rng.integers(0, 40)), 16 + 4 * (k % 2)) for _ in range(k + 1)]) for k in range(3)
        ]
        files.append(_cache_file(tmp_path, cx, cy, rng, groups))
    files.append(_cache_file(tmp_path, 2, 2, rng, []))
    kinds = ['landscape\\grass\\a.nif', 'landscape\\grass\\b.nif', 'landscape\\grass\\c.nif', 'nothing.nif']
    want = _python_read(files, kinds)
    for threads in (1, 3):
        got = rust.lod_read(files, kinds, threads)
        assert got[0] == want[0]
        for a, b in zip(got[1:], want[1:]):
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    # files Python would reject (and say why) are not read here
    bad = tmp_path / 'bad'
    bad.mkdir()
    cut = bad / files[0].name
    cut.write_bytes(files[0].read_bytes()[:-3])
    odd = _cache_file(bad, 4, 4, rng, [('Grass\\é.nif'.encode(), [(3, 16)])])
    for f in (cut, odd):
        with pytest.raises(rust.Unavailable):
            rust.lod_read([f], kinds, 2)


def test_lod_density_read_under_each_setting(tmp_path):
    from fo4grasslod import thinning as th
    from fo4grasslod import visual

    rng = np.random.default_rng(12)
    src = tmp_path / 'in'
    for cx in range(4):
        rows = []
        for _k in range(2):
            n = 400
            xy = np.column_stack([rng.uniform(0, 4096, n) + cx * 4096, rng.uniform(0, 4096, n), np.zeros(n)])
            rows.append(xy)
        from fo4grasslod import gid as G

        bx = int(cx / 12) * 12 * 4096
        groups = []
        for k, xy in enumerate(rows):
            words = np.zeros((len(xy), 16), np.uint16)
            words[:, 0] = (xy[:, 0] - bx).astype(np.float16).view(np.uint16)
            words[:, 1] = xy[:, 1].astype(np.float16).view(np.uint16)
            header = struct.pack('<6f3I', 0, 0, 0, 1, 1, 1, 0, len(xy), 16)
            groups.append(
                G.RawGroup(
                    f'Landscape\\Grass\\G{k}.nif\0'.encode(),
                    1.0,
                    0x100 + k,
                    b'\x01\x00\x01',
                    [G.RawBlock(header, words)],
                )
            )
        src.mkdir(exist_ok=True)
        (src / f'Commonwealthx{cx:03d}y000.gid').write_bytes(G.encode_gid_raw(G.RawGid('x', cx, 0, groups)))
    radii = {'landscape\\grass\\g0.nif': 60.0}
    s = th.ThinSettings.from_visual(visual.VisualSettings())
    outs = {}
    try:
        for mode in ('off', 'on', 'check'):
            rust.configure(mode)
            rust.parity_reset()
            rep, masks = th.thin_cache(src, tmp_path / mode, radii, s, log=None)
            for part in ('lod_density_read', 'lod_density_write'):
                verdict = rust.parity().get(part, {}).get('verdict')
                assert verdict == {'off': None, 'on': 'used', 'check': 'same'}[mode], part
            outs[mode] = (rep, masks)
    finally:
        rust.configure(rust.DEFAULT_MODE)
        rust.parity_reset()
    r0, m0 = outs['off']
    assert 0 < r0.kept < r0.cards
    for mode in ('on', 'check'):
        r1, m1 = outs[mode]
        assert r1.kept == r0.kept and m1.keys() == m0.keys()
        assert all(all(np.array_equal(a, b) for a, b in zip(m0[k], m1[k])) for k in m0)
        for f in (tmp_path / 'off').iterdir():
            assert (tmp_path / mode / f.name).read_bytes() == f.read_bytes()


# ----------------------------------------------------------------------------- LOD density's write
def _python_write(src, keep):
    """thin_cache's write of one file in Python: every block filtered with ``keep`` (a value per
    blade of the file, in its order), then encoded."""
    from fo4grasslod import gid as G

    g = G.read_gid_raw(src)
    at = 0
    for grp in g.groups:
        kept = []
        for b in grp.blocks:
            n = len(b.words)
            nb = G.filter_block(g, b, keep[at : at + n])
            at += n
            if nb is not None:
                kept.append(nb)
        grp.blocks = kept
    assert at == len(keep)
    return G.encode_gid_raw(g)


def _finite_words(rng, blades, stride):
    """Random half-float words with every finite bit pattern (zeros of both signs, subnormals,
    the largest halves): a NaN's or infinity's exponent loses its lowest bit."""
    w = rng.integers(0, 1 << 16, (blades, stride), dtype=np.uint16)
    bad = (w & 0x7C00) == 0x7C00
    w[bad] &= np.uint16(0xFBFF)
    return w


def _block_mask(rng, blades, mode):
    m = {
        'all': np.ones(blades, bool),
        'none': np.zeros(blades, bool),
        'some': rng.random(blades) < 0.5,
        'one': np.arange(blades) == (blades // 2),
        'all but one': np.arange(blades) != (blades // 3),
    }[mode]
    return m


def _write_case(path, cx, cy, groups):
    """A cache file of ``groups`` [(name, wave period, [(header, words)])]."""
    from fo4grasslod import gid as G

    raw = [
        G.RawGroup(name + b'\0', wave, 0x100 + k, b'\x01\x00\x01', [G.RawBlock(h, w) for h, w in blocks])
        for k, (name, wave, blocks) in enumerate(groups)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(G.encode_gid_raw(G.RawGid('x', cx, cy, raw)))
    return path


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_lod_write_is_the_python_write(tmp_path):
    """LOD density's write in Rust writes each file as the Python does: a block that
    keeps every blade (or has none) as read, one that keeps none left out, the others with
    gid._block_header's bounds; a file kept whole as it is. What the Python would not write back
    the same way (a NaN wave period, a NaN or infinity among a rewritten block's kept blades), a
    file it rejects and a mask that is not the file's blades are left to it."""
    rng = np.random.default_rng(21)
    src, dst = tmp_path / 'in', tmp_path / 'out'
    dst.mkdir()
    modes = ('all', 'none', 'some', 'one', 'all but one')
    items, want = [], {}
    cells = ((0, 0), (-1, 5), (13, -25), (-12, -12), (30, 0), (-25, 26), (7, 7), (2, -3), (11, 12))
    for i, (cx, cy) in enumerate(cells):
        groups, keep = [], []
        for k in range(1 + i % 3):
            blocks = []
            for b in range(int(rng.integers(1, 7))):
                blades = 0 if b == 3 else int(rng.integers(1, 80))
                stride = 16 + 4 * ((i + b) % 2)
                header = struct.pack('<6f3I', *rng.standard_normal(6).astype(np.float32), 0, blades, stride)
                blocks.append((header, _finite_words(rng, blades, stride)))
                keep.append(_block_mask(rng, blades, modes[(i + k + b) % len(modes)]))
            groups.append((f'Landscape\\Grass\\G{k}.nif'.encode(), float(np.float32(rng.standard_normal())), blocks))
        path = _write_case(src / f'Commonwealthx{cx:03d}y{cy:03d}.gid', cx, cy, groups)
        mask = np.concatenate(keep) if keep else np.zeros(0, bool)
        items.append((path, dst / path.name, mask))
        want[path.name] = _python_write(path, mask)
    # a file kept whole is written as it is
    items[1] = (items[1][0], items[1][1], None)
    want[items[1][0].name] = items[1][0].read_bytes()
    for threads in (1, 4):
        for f in dst.iterdir():
            f.unlink()
        left, why = rust.lod_write(items, threads)
        assert (left, why) == ([], '')
        for path, out, _mask in items:
            assert out.read_bytes() == want[path.name], path.name
        assert sorted(p.name for p in dst.iterdir()) == sorted(want)  # (no temporary files)

    # left to Python
    odd = tmp_path / 'odd'
    w = _finite_words(rng, 6, 16)
    h = struct.pack('<6f3I', 0, 0, 0, 1, 1, 1, 0, 6, 16)
    inf = w.copy()
    inf[2, 1] = 0x7C00
    nan = w.copy()
    nan[4, 2] = 0x7E01
    some = np.array([1, 0, 1, 1, 1, 1], bool)
    name = b'Landscape\\Grass\\G0.nif'
    cases = [
        # (file, mask, left)
        (_write_case(odd / 'Commonwealthx001y001.gid', 1, 1, [(name, float('nan'), [(h, w)])]), some, True),
        (_write_case(odd / 'Commonwealthx001y002.gid', 1, 2, [(name, 1.0, [(h, inf)])]), some, True),
        (_write_case(odd / 'Commonwealthx001y003.gid', 1, 3, [(name, 1.0, [(h, nan)])]), some, True),
        # (the same blades dropped, or kept with the block as it is: written here)
        (odd / 'Commonwealthx001y002.gid', np.array([1, 1, 0, 1, 1, 1], bool), False),
        (odd / 'Commonwealthx001y003.gid', np.ones(6, bool), False),
        (_write_case(odd / 'Commonwealthx001y004.gid', 1, 4, [(name, 1.0, [(h, w)])]), some[:5], True),
        (odd / 'Commonwealthx001y004.gid', np.ones(7, bool), True),
    ]
    cut = odd / 'Commonwealthx001y005.gid'
    cut.write_bytes((odd / 'Commonwealthx001y004.gid').read_bytes()[:-3])
    cases.append((cut, some, True))
    cases.append((cut, None, False))  # (copied as it is, as the Python copies it, unread)
    out = tmp_path / 'odd_out'
    out.mkdir()
    for k, (path, mask, is_left) in enumerate(cases):
        written = out / f'case{k}' / path.name
        written.parent.mkdir()
        got_left, why = rust.lod_write([(path, written, mask)], 2)
        assert got_left == ([0] if is_left else []), (k, why)
        if is_left:
            assert why and not written.exists()
        elif mask is None:
            assert written.read_bytes() == path.read_bytes()
        else:
            assert written.read_bytes() == _python_write(path, mask), k


# ----------------------------------------------------------------------------- the asset staging's inventory
def _inventory_cache(folder, rng):
    """Cache files with every half float as brightness (NaNs, infinities, subnormals, both
    zeros), names that are one model spelled two ways or have bytes after their NUL, groups
    without blades or blocks, and a file without groups."""
    names = [
        b'Landscape\\Grass\\A.nif',
        b'meshes/landscape/grass/a.NIF',
        b'Landscape\\Grass\\B.nif\0after the end',
        b'Landscape\\Grass\\C.nif',
    ]
    cells = ((0, 0), (-1, 5), (13, -25), (-12, -12), (30, 0), (4, 4), (-7, 2))
    files = []
    for i, (cx, cy) in enumerate(cells):
        groups = []
        for k in range(1 + i % 3):
            blocks = [(0 if (i + b) % 4 == 3 else int(rng.integers(1, 60)), 16 + 4 * (b % 2)) for b in range(i % 4)]
            groups.append((names[(i + k) % 4], blocks))
        files.append(_cache_file(folder, cx, cy, rng, groups))
    files.append(_cache_file(folder, 2, 2, rng, []))
    return files


def _inventory(folder, extras: bool, start=None):
    from fo4grasslod import staging

    b = {k: v.copy() for k, v in (start or {}).items()} if extras else None
    d = {} if extras else None
    calls = []
    got = staging.inventory_gid_models(folder, b, d, progress=lambda i, n: calls.append((i, n)))
    return got, b, d, calls


def _same_inventory(a, b):
    assert a[0] == b[0] and a[2] == b[2] and a[3] == b[3]
    if a[1] is None:
        assert b[1] is None
    else:
        assert a[1].keys() == b[1].keys()
        for k in a[1]:
            assert a[1][k].dtype == b[1][k].dtype == np.int64 and np.array_equal(a[1][k], b[1][k]), k


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_inventory_read_is_the_python_read(tmp_path, monkeypatch):
    """The asset staging's inventory read in Rust adds up the same models, placements,
    densest cells and brightness histograms as the Python read, a chunk of files at a time (the
    progress called at the same files), under each setting."""
    from fo4grasslod import staging

    assert rust.halves_same()
    rng = np.random.default_rng(31)
    folder = tmp_path / 'cache'
    files = _inventory_cache(folder, rng)
    start = {'landscape\\grass\\a.nif': np.arange(256, dtype=np.int64)}
    monkeypatch.setattr(staging, 'INVENTORY_CHUNK', 3)
    try:
        for extras in (True, False):
            rust.configure('off')
            want = _inventory(folder, extras, start)
            assert len(want[0]) == 3 and want[3] == [(len(files), len(files))]
            if extras:
                assert want[1]['landscape\\grass\\a.nif'].sum() > 256 * 255 / 2  # (added to)
            for mode in ('on', 'check'):
                rust.configure(mode)
                rust.parity_reset()
                _same_inventory(_inventory(folder, extras, start), want)
                assert rust.parity()['cache_inventory']['verdict'] == {'on': 'used', 'check': 'same'}[mode]
        # one thread, and the histograms of the groups a name has
        layout, raw, hists = rust.inventory_read(files[:4], 1, 256)
        assert raw[0].startswith(b'Landscape') and b'\0' not in b''.join(raw)
        assert [len(g) for g in layout] == [len(staging.read_gid_raw(f).groups) for f in files[:4]]
        assert rust.inventory_read(files[:4], 3, 256)[:2] == (layout, raw)
        assert all(h is None for h in rust.inventory_read(files, 2, 0)[2])
    finally:
        rust.configure(rust.DEFAULT_MODE)
        rust.parity_reset()


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_inventory_read_stops_where_the_python_says_why(tmp_path, monkeypatch):
    """A file the Rust read stops at is read in Python from there on: the same sums, or the
    Python's error for a file it rejects too."""
    from fo4grasslod import staging

    rng = np.random.default_rng(32)
    folder = tmp_path / 'cache'
    files = _inventory_cache(folder, rng)
    monkeypatch.setattr(staging, 'INVENTORY_CHUNK', 2)
    try:
        rust.configure('off')
        want = _inventory(folder, True)
        real, calls = rust.inventory_read, []

        def second_fails(paths, threads, bins):
            calls.append(len(paths))
            if len(calls) == 2:
                raise rust.Unavailable('a test')
            return real(paths, threads, bins)

        monkeypatch.setattr(rust, 'inventory_read', second_fails)
        rust.configure('on')
        rust.parity_reset()
        _same_inventory(_inventory(folder, True), want)
        assert calls == [2, 2] and rust.parity()['cache_inventory']['verdict'] == 'python: a test'
        monkeypatch.setattr(rust, 'inventory_read', real)
        # a file cut short: the Python's error, whatever the setting
        files[3].write_bytes(files[3].read_bytes()[:-3])
        for mode in ('off', 'on', 'check'):
            rust.configure(mode)
            with pytest.raises(ValueError, match='GID file ends inside a record'):
                _inventory(folder, True)
    finally:
        rust.configure(rust.DEFAULT_MODE)
        rust.parity_reset()
