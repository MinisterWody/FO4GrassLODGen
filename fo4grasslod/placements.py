"""Object placements of a worldspace, read from the plugins: NGIO's ``PlacementReader`` offline.

NGIO reads every REFR of a cell from each plugin that touches it (later plugins replace
earlier records), drops deleted and initially disabled references, and adds the worldspace's
persistent references by position. This module does the same for the whole worldspace in one
pass over the load order, with three Fallout 4 additions:

- static collections (SCOL) are expanded into their parts, so no combined mesh is needed;
- pack-ins (PKIN) are expanded into the references of their cell;
- a reference whose enable parent starts disabled (XESP) starts disabled too, as it would be
  in the running game NGIO generates its cache in.

Rotation is the engine's ``NiMatrix3::SetEulerAnglesXYZ``, the same function NGIO applies to
placements: clockwise angles, Z applied first, then Y, then X.
"""

from __future__ import annotations

import mmap
import os
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from .grassgen import COMPRESSED, DELETED, WORLDSPACE, _header, _subrecords, plugin_slots, remap

INITIALLY_DISABLED = 0x00000800
# Base records with a model that can stand in the world. Inventory items (weapons, armour,
# junk, ...) are left out: their collision is on clutter layers the ray cast never asks for.
BASE_TYPES = (b'STAT', b'SCOL', b'MSTT', b'FURN', b'ACTI', b'CONT', b'DOOR', b'TERM', b'FLOR', b'TREE', b'PKIN')
MAX_EXPANSION_DEPTH = 4
MAX_PACKIN_REFS = 4096


@dataclass(slots=True)
class BaseObject:
    form_id: int
    record: str
    model: str = ''  # Data-relative, lower case, 'meshes\\...'; '' when the record has none
    bounds: tuple[int, int, int, int, int, int] | None = None  # OBND min xyz, max xyz
    # SCOL: (part base form, (N, 7) float32 of x y z rx ry rz scale)
    parts: tuple[tuple[int, np.ndarray], ...] = ()
    cell: int = 0  # PKIN: the cell holding its contents


@dataclass(slots=True)
class PlacementData:
    plugins: list[tuple[str, str]] = field(default_factory=list)
    world_id: int | None = None
    bases: dict[int, BaseObject] = field(default_factory=dict)
    # reference form -> (base, x, y, z, rx, ry, rz, scale, flags, enable parent, parent flags)
    refs: dict[int, tuple] = field(default_factory=dict)
    # pack-in cells: cell form -> {reference form: same tuple}
    packin_refs: dict[int, dict[int, tuple]] = field(default_factory=dict)
    deleted: set[int] = field(default_factory=set)
    # GRAS form -> object bounds (the ray cast's capsule and box are sized from them)
    grass_bounds: dict[int, tuple[int, int, int, int, int, int]] = field(default_factory=dict)
    grass_models: dict[int, str] = field(default_factory=dict)  # GRAS form -> model, for reports


@dataclass(slots=True)
class Placements:
    """Every enabled object with a model, flattened: one row per mesh instance."""

    base: np.ndarray  # (N,) uint32 base form of the mesh
    reference: np.ndarray  # (N,) uint32 the placed reference it came from
    reference_base: np.ndarray  # (N,) uint32 that reference's own base (differs for SCOL / pack-in parts)
    position: np.ndarray  # (N, 3) float64
    rotation: np.ndarray  # (N, 3, 3) float64, world = rotation @ (scale * p) + position
    scale: np.ndarray  # (N,) float64
    model: np.ndarray  # (N,) int32 index into ``models``
    models: tuple[str, ...]
    # World-space box of the base record's object bounds, (N, 3) each; NaN where unknown.
    box_min: np.ndarray
    box_max: np.ndarray
    counts: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.base)


def model_resource(path: str) -> str:
    s = path.replace('/', '\\').strip().strip('\0').lstrip('\\').lower()
    if not s:
        return ''
    return s if s.startswith('meshes\\') else 'meshes\\' + s


def euler_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """NiMatrix3::SetEulerAnglesXYZ; a model point p goes to ``m @ p``."""
    sx, sy, sz = np.sin(rx), np.sin(ry), np.sin(rz)
    cx, cy, cz = np.cos(rx), np.cos(ry), np.cos(rz)
    return np.array(
        [
            [cy * cz, cy * sz, -sy],
            [sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy],
            [cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy],
        ],
        np.float64,
    )


def euler_matrices(angles: np.ndarray) -> np.ndarray:
    """``euler_matrix`` for (N, 3) angles -> (N, 3, 3)."""
    a = np.asarray(angles, np.float64).reshape(-1, 3)
    sx, sy, sz = np.sin(a[:, 0]), np.sin(a[:, 1]), np.sin(a[:, 2])
    cx, cy, cz = np.cos(a[:, 0]), np.cos(a[:, 1]), np.cos(a[:, 2])
    m = np.empty((len(a), 3, 3), np.float64)
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = cy * cz, cy * sz, -sy
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy
    return m


# ----------------------------------------------------------------------------- plugin reading
def _base(rt: bytes, data: bytes, fid: int, table) -> BaseObject:
    b = BaseObject(fid, rt.decode('ascii'))
    parts: list[tuple[int, np.ndarray]] = []
    part = None
    for t, d in _subrecords(data):
        if t == b'MODL' and not b.model:
            b.model = model_resource(d.split(b'\0', 1)[0].decode('latin-1'))
        elif t == b'OBND' and len(d) >= 12:
            b.bounds = struct.unpack_from('<6h', d)
        elif rt == b'SCOL':
            if t == b'ONAM' and len(d) >= 4:
                part = remap(struct.unpack_from('<I', d)[0], table)
            elif t == b'DATA' and part is not None:
                n = len(d) // 28
                if n:
                    parts.append((part, np.frombuffer(d, '<f4', n * 7).reshape(n, 7).copy()))
                part = None
        elif rt == b'PKIN' and t == b'CNAM' and len(d) >= 4:
            b.cell = remap(struct.unpack_from('<I', d)[0], table)
    b.parts = tuple(parts)
    return b


def _ref(data: bytes, flags: int, table) -> tuple | None:
    base = parent = 0
    pflags = 0
    scale = 1.0
    pos = None
    for t, d in _subrecords(data):
        if t == b'NAME' and len(d) >= 4:
            base = remap(struct.unpack_from('<I', d)[0], table)
        elif t == b'DATA' and len(d) >= 24:
            pos = struct.unpack_from('<6f', d)
        elif t == b'XSCL' and len(d) >= 4:
            scale = struct.unpack_from('<f', d)[0]
        elif t == b'XESP' and len(d) >= 5:
            parent = remap(struct.unpack_from('<I', d)[0], table)
            pflags = d[4]
    if not base or pos is None:
        return None
    return (base, *pos, scale, flags, parent, pflags)


def _read_mapped(mm, table, state: PlacementData, world_edid: str, packin_cells: set[int] | None) -> None:
    n = len(mm)

    def data_of(pos, size, flags):
        raw = mm[pos + 24 : pos + 24 + size]
        return zlib.decompress(raw[4:]) if flags & COMPRESSED else raw

    def refs_of(pos, end, into: dict[int, tuple]):
        """REFR records of a cell-children group (types 8 and 9 nested inside)."""
        while pos + 24 <= end:
            if mm[pos : pos + 4] == b'GRUP':
                pos += 24
                continue
            size, flags, fid = struct.unpack_from('<III', mm, pos + 4)
            if mm[pos : pos + 4] == b'REFR':
                fid = remap(fid, table)
                r = None if flags & DELETED else _ref(data_of(pos, size, flags), flags, table)
                if r is None:
                    into.pop(fid, None)
                    if flags & DELETED:
                        state.deleted.add(fid)
                else:
                    into[fid] = r
                    state.deleted.discard(fid)
            pos += 24 + size

    off = 24 + struct.unpack_from('<I', mm, 4)[0]
    while off + 24 <= n:
        if mm[off : off + 4] != b'GRUP':
            break
        gsize = struct.unpack_from('<I', mm, off + 4)[0]
        if gsize < 24:
            break
        label = mm[off + 8 : off + 12]
        end = min(off + gsize, n)
        if packin_cells is None and label in BASE_TYPES:
            pos = off + 24
            while pos + 24 <= end:
                rt = mm[pos : pos + 4]
                if rt == b'GRUP':
                    pos += 24
                    continue
                size, flags, fid = struct.unpack_from('<III', mm, pos + 4)
                fid = remap(fid, table)
                if flags & DELETED:
                    state.bases.pop(fid, None)
                else:
                    state.bases[fid] = _base(rt, data_of(pos, size, flags), fid, table)
                pos += 24 + size
        elif packin_cells is None and label == b'GRAS':
            pos = off + 24
            while pos + 24 <= end:
                if mm[pos : pos + 4] == b'GRUP':
                    pos += 24
                    continue
                size, flags, fid = struct.unpack_from('<III', mm, pos + 4)
                fid = remap(fid, table)
                state.grass_bounds.pop(fid, None)
                state.grass_models.pop(fid, None)
                if not flags & DELETED:
                    for t, d in _subrecords(data_of(pos, size, flags)):
                        if t == b'OBND' and len(d) >= 12:
                            state.grass_bounds[fid] = struct.unpack_from('<6h', d)
                        elif t == b'MODL':
                            state.grass_models[fid] = model_resource(d.split(b'\0', 1)[0].decode('latin-1'))
                pos += 24 + size
        elif packin_cells is None and label == b'WRLD':
            pos = off + 24
            while pos + 24 <= end:
                rt = mm[pos : pos + 4]
                if rt == b'GRUP':
                    gs, glabel, gtype = struct.unpack_from('<IIi', mm, pos + 4)
                    if gtype == 1 and (state.world_id is None or remap(glabel, table) != state.world_id):
                        pos += max(gs, 24)  # children of another worldspace
                    elif gtype == 6:
                        refs_of(pos + 24, min(pos + gs, end), state.refs)
                        pos += max(gs, 24)
                    else:
                        pos += 24
                    continue
                size, flags, fid = struct.unpack_from('<III', mm, pos + 4)
                if rt == b'WRLD' and state.world_id is None:
                    for t, d in _subrecords(data_of(pos, size, flags)):
                        if t == b'EDID':
                            if d.rstrip(b'\0').decode('latin-1').lower() == world_edid.lower():
                                state.world_id = remap(fid, table)
                            break
                pos += 24 + size
        elif packin_cells is not None and label == b'CELL':
            # Interior cells: only the children of pack-in cells are wanted.
            pos = off + 24
            while pos + 24 <= end:
                if mm[pos : pos + 4] == b'GRUP':
                    gs, glabel, gtype = struct.unpack_from('<IIi', mm, pos + 4)
                    if gtype == 6:
                        cell = remap(glabel, table)
                        if cell in packin_cells:
                            refs_of(pos + 24, min(pos + gs, end), state.packin_refs.setdefault(cell, {}))
                        pos += max(gs, 24)
                    else:
                        pos += 24
                    continue
                pos += 24 + struct.unpack_from('<I', mm, pos + 4)[0]
        off = end


def _read_plugin(path: str, table, state: PlacementData, world_edid: str, packin_cells=None) -> None:
    with open(path, 'rb') as f:
        if os.fstat(f.fileno()).st_size < 24:
            return
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            _read_mapped(mm, table, state, world_edid, packin_cells)
        finally:
            mm.close()


def read_placement_data(names: list[str], paths: dict[str, str], *, world: str = WORLDSPACE) -> PlacementData:
    """Read base objects and the worldspace's references from ``names`` (load order), later plugins winning."""
    state = PlacementData()
    slots = plugin_slots(names, paths)
    plugins = []
    for name in names:
        path = paths[name.lower()]
        _flags, masters = _header(path)
        table = [slots.get(m.lower(), (False, 0xFE)) for m in masters] + [slots[name.lower()]]
        light, idx = slots[name.lower()]
        state.plugins.append((name, f'FE{idx:03X}' if light else f'{idx:02X}'))
        plugins.append((path, table))
    _read_plugins(state, plugins, world)
    return state


def _python_read(state: PlacementData, plugins, world: str) -> None:
    for path, table in plugins:
        _read_plugin(path, table, state, world)
    # Pack-in cells are interior cells; read their references only if a pack-in is placed.
    placed = {r[0] for r in state.refs.values()}
    cells = {b.cell for fid, b in state.bases.items() if b.record == 'PKIN' and b.cell and fid in placed}
    if cells:
        for path, table in plugins:
            _read_plugin(path, table, state, world, cells)


def _from_rust(state: PlacementData, got: dict) -> None:
    """The Rust read's result (rust.placements_result) into ``state``."""
    state.world_id = got['world_id']
    bases = {}
    for fid, (record, models, bounds, parts, cell) in got['bases'].items():
        b = BaseObject(fid, record.decode('ascii'))
        for m in models:
            if not b.model:
                b.model = model_resource(m.decode('latin-1'))
        b.bounds, b.parts, b.cell = bounds, parts, cell
        bases[fid] = b
    state.bases = bases
    state.refs = got['refs']
    state.packin_refs = got['packin_refs']
    state.deleted = got['deleted']
    state.grass_bounds = got['grass_bounds']
    state.grass_models = {fid: model_resource(m.decode('latin-1')) for fid, m in got['grass_models'].items()}


def _read_plugins(state: PlacementData, plugins, world: str) -> None:
    """Every plugin's records into ``state``: with the Rust code (the Rust code
    setting) or this module's reader, the reference."""
    import time

    from . import rust
    from .grassgen import read_threads

    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            got = rust.placements_result(rust.plugin_read(rust.READ_PLACEMENTS, plugins, world, read_threads()))
        except rust.Unavailable as e:
            err = str(e)
        tn = time.perf_counter() - t
    if got is not None and use == 'on':
        _from_rust(state, got)
        rust.record('culling_plugins', verdict='used', rust_seconds=tn, plugins=len(plugins))
        return
    t = time.perf_counter()
    _python_read(state, plugins, world)
    tp = time.perf_counter() - t
    if use == 'off':
        return
    if got is None:
        rust.record('culling_plugins', verdict=f'python: {err}', python_seconds=tp, plugins=len(plugins))
        return
    other = PlacementData(plugins=list(state.plugins))
    _from_rust(other, got)
    diff = rust.first_difference(state, other)
    rust.record(
        'culling_plugins',
        verdict='same' if diff is None else 'DIFFERENT',
        python_seconds=tp,
        rust_seconds=tn,
        plugins=len(plugins),
        references=len(state.refs),
        first_difference=diff or '',
    )


# ----------------------------------------------------------------------------- flattening
def _disabled(state: PlacementData, refs: dict[int, tuple]) -> set[int]:
    """References that start disabled: their own flag, or an enable parent that starts disabled."""
    memo: dict[int, bool] = {}

    def off(fid: int, depth: int = 0) -> bool:
        if fid in memo:
            return memo[fid]
        r = refs.get(fid) or state.refs.get(fid)
        if r is None:
            # A parent outside what was read (another worldspace, an actor): assume enabled,
            # unless a plugin deleted it.
            return fid in state.deleted
        memo[fid] = result = bool(r[8] & INITIALLY_DISABLED)
        if not result and r[9] and depth < 16:
            parent_off = off(r[9], depth + 1)
            result = (not parent_off) if r[10] & 1 else parent_off
        memo[fid] = result
        return result

    return {fid for fid in refs if off(fid)}


def flatten(state: PlacementData) -> Placements:
    """Expand references into mesh instances (SCOL parts, pack-in contents) with world transforms."""
    models: dict[str, int] = {}
    counts = {
        'references': len(state.refs),
        'disabled': 0,
        'no_base': 0,
        'no_model': 0,
        'scol_parts': 0,
        'packin_contents': 0,
    }
    # Each chunk of mesh instances: its geometry (position, rotation, scale) and, for the chunks
    # of one base each, the four numbers its rows share (base, reference, reference base,
    # model) and its length; the first chunk may be the plain references, with arrays of those
    # instead (the shared numbers become arrays once, at the end).
    geometry: list[tuple] = []
    shared: list[tuple] = []
    plain_ids: list[tuple] = []
    packin_disabled = {cell: _disabled(state, refs) for cell, refs in state.packin_refs.items()}
    part_rotations: dict[int, tuple] = {}

    def emit(ref: int, top: int, base_id: int, pos: np.ndarray, rot: np.ndarray, scale: float, depth: int) -> None:
        """One instance (or its expansion) of a SCOL / pack-in / nested base."""
        base = state.bases.get(base_id)
        if base is None:
            counts['no_base'] += 1
            return
        if base.record == 'SCOL' and base.parts:
            if depth >= MAX_EXPANSION_DEPTH:
                return
            if base_id not in part_rotations:
                part_rotations[base_id] = tuple(
                    (euler_matrices(rows[:, 3:6]), rows[:, :3].astype(np.float64), rows[:, 6].astype(np.float64))
                    for _p, rows in base.parts
                )
            for (part, rows), (rots, xyz, size) in zip(base.parts, part_rotations[base_id]):
                n = len(rows)
                counts['scol_parts'] += n
                child = state.bases.get(part)
                if child is None:
                    counts['no_base'] += n
                    continue
                if child.record not in ('SCOL', 'PKIN') and not child.model:
                    counts['no_model'] += n
                    continue
                p = (xyz * scale) @ rot.T + pos
                r = rot @ rots
                sc = scale * size
                if child.record in ('SCOL', 'PKIN'):
                    for k in range(n):
                        emit(ref, top, part, p[k], r[k], float(sc[k]), depth + 1)
                else:
                    m = models.setdefault(child.model, len(models))
                    geometry.append((p, r, sc))
                    shared.append((part, ref, top, m, n))
            return
        if base.record == 'PKIN':
            contents = state.packin_refs.get(base.cell)
            if not contents or depth >= MAX_EXPANSION_DEPTH or len(contents) > MAX_PACKIN_REFS:
                return
            skip = packin_disabled.get(base.cell, ())
            for fid, r in contents.items():
                if fid in skip or not r[7] or not all(np.isfinite(r[1:8])):
                    continue
                counts['packin_contents'] += 1
                emit(
                    ref,
                    top,
                    r[0],
                    rot @ (np.array(r[1:4], np.float64) * scale) + pos,
                    rot @ euler_matrix(*r[4:7]),
                    scale * float(r[7]),
                    depth + 1,
                )
            return
        if not base.model:
            counts['no_model'] += 1
            return
        m = models.setdefault(base.model, len(models))
        geometry.append((pos[None, :], rot[None, :, :], np.array([scale])))
        shared.append((base_id, ref, top, m, 1))

    disabled = _disabled(state, state.refs)
    counts['disabled'] = len(disabled)
    if state.refs:
        fids = np.fromiter(state.refs.keys(), np.uint32, len(state.refs))
        rows = np.array(list(state.refs.values()), np.float64)  # form ids are exact in float64
        live = np.isfinite(rows[:, 1:8]).all(axis=1) & (rows[:, 7] != 0)
        if disabled:
            live &= ~np.isin(fids, np.fromiter(disabled, np.uint32, len(disabled)))
        fids, rows = fids[live], rows[live]
        bases = rows[:, 0].astype(np.uint32)
        # Plain bases (one mesh each) in one go; collections and pack-ins one reference at a time.
        uniq, inverse = np.unique(bases, return_inverse=True)
        kind_of = np.zeros(len(uniq), np.int8)  # 0 unknown base, 1 plain, 2 no model, 3 expand
        model_of = np.full(len(uniq), -1, np.int32)
        for k, b in enumerate(uniq.tolist()):
            base = state.bases.get(b)
            if base is None:
                continue
            if base.record in ('SCOL', 'PKIN') and (base.parts or base.record == 'PKIN'):
                kind_of[k] = 3
            elif not base.model:
                kind_of[k] = 2
            else:
                kind_of[k] = 1
                model_of[k] = models.setdefault(base.model, len(models))
        kind, model = kind_of[inverse], model_of[inverse]
        counts['no_base'] += int((kind == 0).sum())
        counts['no_model'] += int((kind == 2).sum())
        plain = kind == 1
        if plain.any():
            r = rows[plain]
            plain_ids.append((bases[plain], fids[plain], bases[plain], model[plain]))
            geometry.append((r[:, 1:4].copy(), euler_matrices(r[:, 4:7]), r[:, 7].copy()))
        for i in np.flatnonzero(kind == 3).tolist():
            r = rows[i]
            emit(int(fids[i]), int(bases[i]), int(bases[i]), r[1:4].copy(), euler_matrix(*r[4:7]), float(r[7]), 0)

    if geometry:
        position, rotation, scale = (np.concatenate([c[k] for c in geometry]) for k in range(3))
        sizes = np.array([c[4] for c in shared], np.int64)
        ids = []
        for k, dtype in enumerate((np.uint32, np.uint32, np.uint32, np.int32)):
            one = np.repeat(np.array([c[k] for c in shared], dtype), sizes) if shared else np.empty(0, dtype)
            ids.append(np.concatenate([plain_ids[0][k], one]) if plain_ids else one)
        base, reference, top, model_index = ids
    else:
        base = reference = top = np.empty(0, np.uint32)
        position, rotation, scale = np.empty((0, 3)), np.empty((0, 3, 3)), np.empty(0)
        model_index = np.empty(0, np.int32)
    n = len(base)
    box_min = np.full((n, 3), np.nan)
    box_max = np.full((n, 3), np.nan)
    if n:
        # Object bounds, rotated: |R| @ half extent around the transformed centre.
        lo = np.zeros((n, 3))
        hi = np.zeros((n, 3))
        known = np.zeros(n, bool)
        uniq, inverse = np.unique(base, return_inverse=True)
        table = np.zeros((len(uniq), 7))
        for k, b in enumerate(uniq.tolist()):
            ob = state.bases[b].bounds
            if ob is not None and any(ob):
                table[k, :6], table[k, 6] = ob, 1.0
        lo, hi, known = table[inverse, :3], table[inverse, 3:6], table[inverse, 6] > 0
        centre = (lo + hi) * 0.5 * scale[:, None]
        half = (hi - lo) * 0.5 * np.abs(scale)[:, None]
        wc = np.einsum('nij,nj->ni', rotation, centre) + position
        wh = np.einsum('nij,nj->ni', np.abs(rotation), half)
        box_min[known] = (wc - wh)[known]
        box_max[known] = (wc + wh)[known]
    counts['instances'] = n
    counts['models'] = len(models)
    return Placements(
        base, reference, top, position, rotation, scale, model_index, tuple(models), box_min, box_max, counts
    )
