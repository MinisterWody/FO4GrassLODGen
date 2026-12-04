"""The collision of a mesh with the file read in Rust.

``nifcollision.read_collision_model`` and ``hknp`` stay the reference. ``collision.rs`` reads
what they read from the NIF and its Havok packfile, in the same order, and writes it down: the
scene-graph nodes that lead to a collision body (pruned), and per body the events of its shape
tree (classes, messages, vertices, faces, planes, radii, instance transforms). The arithmetic is
done here, line for line as the reference does it, so every matrix product still goes to
numpy's BLAS and LAPACK (``@``, ``np.linalg.inv``, ``np.linalg.svd``) with the same arguments.

Keep the two in step. The Rust code setting's check mode runs both and compares the models
(``tally('cull_collision', ...)``).
"""

from __future__ import annotations

import struct
import time

import numpy as np

from . import hknp, rust, nifcollision
from .nifcollision import CollisionModel

PARSED, NO_COLLISION, NOT_FO4 = 0, 1, 2
EV_CLASS, EV_UNSUPPORTED, EV_MESH, EV_POLYTOPE, EV_CONVEX = 1, 2, 3, 4, 5
EV_CAPSULE, EV_SPHERE, EV_COMPOUND, EV_SCALED, EV_LEAVE = 6, 7, 8, 9, 10
_U32 = struct.Struct('<I')
_F64 = struct.Struct('<d')
_VISIT = struct.Struct('<iBiI52s')
_BODY = struct.Struct('<II3f4f')


class NotFallout4(ValueError):
    """The reference's error for a mesh of another game (same message)."""


def _floats(raw, rows: int, cols: int) -> np.ndarray:
    """``Packfile.floats`` (``model_from_record`` ignores numpy's "invalid" warning throughout, as
    the reference does here: the w lanes of Havok vectors may hold signalling NaNs)."""
    return np.frombuffer(raw, '<f4', rows * cols).reshape(rows, cols).astype(np.float64)


def _vectors(raw, count: int) -> np.ndarray:
    """``Packfile.vectors``."""
    return _floats(raw, count, 4)[:, :3]


# One identity and one zero vector for every root node and shape tree (numpy's calls never write
# to their inputs; read-only all the same).
_EYE = np.eye(3)
_ZERO = np.zeros(3)
_EYE.setflags(write=False)
_ZERO.setflags(write=False)


class _Xf(hknp._Affine):
    """``hknp._Affine`` with ``identity`` worked out once (its m and t never change)."""

    __slots__ = ('_identity',)

    def __init__(self, m=None, t=None):
        if m is None and t is None:
            self.m, self.t, self._identity = _EYE, _ZERO, True
            return
        super().__init__(m, t)
        self._identity = bool(np.array_equal(self.m, _EYE) and not self.t.any())

    def then(self, m, t) -> _Xf:
        return _Xf(self.m @ m, self.m @ t + self.t)

    @property
    def identity(self) -> bool:
        return self._identity


def _shapes(ev: memoryview, out: hknp._Out) -> None:
    """``Packfile.shape`` and the shape readers, with the record's numbers."""
    stack = [_Xf()]
    o, n = 0, len(ev)
    while o < n:
        tag = ev[o]
        o += 1
        xf = stack[-1]
        if tag == EV_CLASS or tag == EV_UNSUPPORTED:
            (k,) = _U32.unpack_from(ev, o)
            text = bytes(ev[o + 4 : o + 4 + k]).decode('utf-8')
            o += 4 + k
            (out.classes if tag == EV_CLASS else out.unsupported).append(text)
        elif tag == EV_MESH:
            # _mesh
            (t_n,) = _U32.unpack_from(ev, o)
            tris = np.frombuffer(ev, '<f8', 9 * t_n, o + 4).reshape(t_n, 3, 3).copy()
            o += 4 + 72 * t_n
            t = xf.points(tris.reshape(-1, 3)).reshape(-1, 3, 3)
            out.tris.append(t)
            out.tri_r.append(np.zeros(len(t)))
        elif tag == EV_POLYTOPE:
            # _polytope
            (v_n,) = _U32.unpack_from(ev, o)
            verts_raw = ev[o + 4 : o + 4 + 16 * v_n]
            o += 4 + 16 * v_n
            (k,) = _U32.unpack_from(ev, o)
            tri_idx = np.frombuffer(ev, '<i8', 3 * k, o + 4).reshape(k, 3)
            o += 4 + 24 * k
            (p_n,) = _U32.unpack_from(ev, o)
            planes_raw = ev[o + 4 : o + 4 + 16 * p_n]
            o += 4 + 16 * p_n
            (radius_raw,) = _F64.unpack_from(ev, o)
            o += 8
            verts = xf.points(_vectors(verts_raw, v_n))
            if not np.isfinite(verts).all():
                out.unsupported.append('hknpConvexPolytopeShape (non-finite vertices)')
                continue
            if not k:
                out.unsupported.append('hknpConvexPolytopeShape (no valid faces)')
                continue
            radius = radius_raw * xf.length_scale()
            t = verts[np.asarray(tri_idx, np.int64)]
            first = sum(len(x) for x in out.tris)
            out.tris.append(t)
            out.tri_r.append(np.full(len(t), radius))
            if p_n >= 4:
                planes = xf.planes(_floats(planes_raw, p_n, 4))
                if planes is not None and len(planes) >= 4:
                    out.solids.append(hknp.ConvexSolid(planes, radius, first, len(t)))
        elif tag == EV_CONVEX:
            # _convex (the vertices are there and finite)
            (v_n,) = _U32.unpack_from(ev, o)
            raw = ev[o + 4 : o + 4 + 16 * v_n]
            o += 4 + 16 * v_n
            (radius_raw,) = _F64.unpack_from(ev, o)
            o += 8
            verts = xf.points(_vectors(raw, v_n))
            radius = radius_raw * xf.length_scale()
            tris, planes = hknp.convex_hull(verts)
            if not len(tris):
                u = np.unique(verts, axis=0)
                ends = u[[0, -1]] if len(u) else verts[:1].repeat(2, 0)
                out.segs.append(ends)
                out.seg_r.append(radius)
                continue
            first = sum(len(x) for x in out.tris)
            out.tris.append(tris)
            out.tri_r.append(np.full(len(tris), radius))
            if planes is not None:
                out.solids.append(hknp.ConvexSolid(planes, radius, first, len(tris)))
        elif tag == EV_CAPSULE:
            ends = xf.points(_vectors(ev[o : o + 32], 2))
            (radius_raw,) = _F64.unpack_from(ev, o + 32)
            o += 40
            out.segs.append(ends)
            out.seg_r.append(radius_raw * xf.length_scale())
        elif tag == EV_SPHERE:
            has = ev[o]
            o += 1
            centre = _vectors(ev[o : o + 16], 1)[0] if has else np.zeros(3)
            o += 16 if has else 0
            (radius_raw,) = _F64.unpack_from(ev, o)
            o += 8
            c = xf.points(centre[None, :])[0]
            out.segs.append(np.stack([c, c]))
            out.seg_r.append(radius_raw * xf.length_scale())
        elif tag == EV_COMPOUND:
            # _compound: one instance (its transform was checked)
            f = _vectors(ev[o : o + 80], 5)
            o += 80
            rot = f[:3].T
            scale = f[4]
            stack.append(xf.then(rot @ np.diag(scale), f[3]))
        elif tag == EV_SCALED:
            scale = _vectors(ev[o : o + 16], 1)[0]
            translation = _vectors(ev[o + 16 : o + 32], 1)[0]
            o += 32
            stack.append(xf.then(np.diag(scale), translation))
        elif tag == EV_LEAVE:
            stack.pop()
        else:
            raise rust.Unavailable(f'collision record: event {tag}')


def _bodies(rec: memoryview) -> list[hknp.Body]:
    """``Packfile.bodies`` with the record's numbers."""
    (count,) = _U32.unpack_from(rec, 0)
    o = 4
    result = []
    for i in range(count):
        filter_info, motion, *place = _BODY.unpack_from(rec, o)
        o += _BODY.size
        body = hknp.Body(i, filter_info, motion, tuple(place[:3]), tuple(place[3:]))
        has = rec[o]
        o += 1
        if has:
            (k,) = _U32.unpack_from(rec, o)
            ev = rec[o + 4 : o + 4 + k]
            o += 4 + k
            out = hknp._Out()
            _shapes(ev, out)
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


def model_from_record(rec) -> CollisionModel:
    """``read_collision_model`` with the record of ``collision.rs``."""
    with np.errstate(invalid='ignore'):
        return _model_from_record(memoryview(rec))


def _model_from_record(m: memoryview) -> CollisionModel:
    (status,) = _U32.unpack_from(m, 0)
    if status == NOT_FO4:
        (bsver,) = _U32.unpack_from(m, 4)
        raise NotFallout4(f'not a Fallout 4 mesh (BS version {bsver})')
    if status == NO_COLLISION:
        return CollisionModel()
    if status != PARSED:
        raise rust.Unavailable(f'collision record: status {status}')
    (n_visits,) = _U32.unpack_from(m, 4)
    o = 8
    visits = []
    for _ in range(n_visits):
        visits.append(_VISIT.unpack_from(m, o))
        o += _VISIT.size
    (n_systems,) = _U32.unpack_from(m, o)
    o += 4
    records: dict[int, tuple[int, memoryview]] = {}
    for _ in range(n_systems):
        index, kind = struct.unpack_from('<iI', m, o)
        o += 8
        if kind == 1:
            (k,) = _U32.unpack_from(m, o)
            records[index] = (kind, m[o + 4 : o + 4 + k])
            o += 4 + k
        elif kind == 2:
            start = o
            (count,) = _U32.unpack_from(m, o)
            o += 4
            for _b in range(count):
                o += _BODY.size
                has = m[o]
                o += 1
                if has:
                    (k,) = _U32.unpack_from(m, o)
                    o += 4 + k
            records[index] = (kind, m[start:o])
        else:
            records[index] = (0, m[o:o])

    # ---- nifcollision.read_collision_model from here on, with the record's numbers
    systems: dict[int, list[hknp.Body] | None] = {}
    model = CollisionModel()
    tris, tri_r, tri_l, segs, seg_r, seg_l = [], [], [], [], [], []
    unsupported: list[str] = []
    layers: set[int] = set()

    def bodies_of(index: int) -> list[hknp.Body] | None:
        if index not in systems:
            systems[index] = None
            kind, payload = records[index]
            if kind == 1:
                unsupported.append(f"bhkPhysicsSystem: {bytes(payload).decode('utf-8')}")
            elif kind == 2:
                systems[index] = _bodies(payload)
        return systems[index]

    def add(system: int, body_id: int, rot: np.ndarray, trans: np.ndarray, scale: float) -> None:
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
        inv = None  # (the same m for every solid of the body: worked out once)
        for solid in body.solids:
            if inv is None:
                try:
                    inv = np.linalg.inv(m)
                except np.linalg.LinAlgError:
                    break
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

    state: list[tuple[np.ndarray, np.ndarray, float]] = []
    for parent, has_body, system, body_id, raw in visits:
        if parent < 0:
            rot, trans, scale = _EYE, _ZERO, 1.0
        else:
            prot, ptrans, pscale = state[parent]
            f = struct.unpack('<13f', raw)
            t = np.array(f[0:3], np.float64)
            r = np.array(f[3:12], np.float64).reshape(3, 3)
            s = float(f[12])
            # world = parent * local
            trans = prot @ (t * pscale) + ptrans
            rot = prot @ r
            scale = pscale * s
        state.append((rot, trans, scale))
        if has_body:
            add(system, body_id, rot, trans, scale)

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


def rust_model(data: bytes) -> CollisionModel:
    """The model from Rust's record. Raises rust.Unavailable, or NotFallout4 as the reference."""
    try:
        return model_from_record(rust.collision_parse(data))
    except (rust.Unavailable, NotFallout4):
        raise
    except Exception as e:  # a record this code cannot follow: the reference decides
        raise rust.Unavailable(f'collision record: {e!r}') from None


def read_collision_model(data: bytes) -> CollisionModel:
    """``nifcollision.read_collision_model`` under the Rust code setting: 'on' uses Rust's
    record, 'check' runs both and compares, 'off' is the reference alone."""
    use = rust.mode()
    if use == 'off':
        return nifcollision.read_collision_model(data)
    t = time.perf_counter()
    got, err, why = None, None, ''
    try:
        got = rust_model(data)
    except rust.Unavailable as e:
        why = str(e)
    except NotFallout4 as e:
        err = e
    tn = time.perf_counter() - t
    if use == 'on' and not why:
        rust.tally('cull_collision', 'used', rust_seconds=tn)
        if err is not None:
            raise err
        return got
    t = time.perf_counter()
    ref, ref_err = None, None
    try:
        with rust.python_only():
            ref = nifcollision.read_collision_model(data)
    except Exception as e:  # noqa: BLE001 - compared, then raised again
        ref_err = e
    tp = time.perf_counter() - t
    if why:
        rust.tally('cull_collision', 'python', tp, tn, why)
    else:
        if ref_err is not None or err is not None:
            same = ref_err is not None and err is not None and str(ref_err) == str(err)
            diff = '' if same else f'raised {ref_err!r} / {err!r}'
        else:
            diff = rust.first_difference(ref, got) or ''
        rust.tally('cull_collision', 'different' if diff else 'same', tp, tn, diff)
    if ref_err is not None:
        raise ref_err
    return ref
