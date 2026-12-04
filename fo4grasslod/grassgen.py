"""Generate a worldspace's grass cache from the load order (the Commonwealth by default).

Reimplements Fallout4.exe 1.11.240's cell grass creation (FUN_14033a690 and callees), as
reverse engineered and checked against 3,485 GrassCache Breaker caches:

- per quadrant, a 256-unit patch around every second vertex; per patch the grass types of the
  base texture and of the alpha layers, with a 3x3 density grid;
- per grass type an N x N lattice, N = min(256 / position range, 256 / iMinGrassSize);
- acceptance against the bilinear density, then jitter, brightness, rotation and height offset
  from a 512-value random table read from cellX * cellY onward;
- height on the land triangle, normal (slope test, fit to slope) and colour from the triangle's
  nearest vertex (VNML, VCLR), the GRAS water rule against the cell's water height;
- files in the layout the engine reads, payload included (the vanilla writer omits it).

The engine decides acceptance with its global random generator, which cannot be reproduced,
so files are statistically identical to the game's, not byte-identical.

xEdit supplies the load order; this module reads the plugins itself (GRAS, LTEX, WRLD,
exterior CELL and LAND) and applies override order: later plugins replace earlier records.
"""

from __future__ import annotations

import math
import mmap
import os
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WORLDSPACE = 'Commonwealth'
CELL = 4096
QUAD_VERTS = 17
PATCH_HALF = 128
PATCH = 256
BLOCK_CELLS = 12
BOUND_PAD = 30.0
COMPRESSED = 0x00040000
DELETED = 0x00000020
LIGHT_FLAG = 0x00000200
FLT_MAX_LIMIT = 1e30


# ----------------------------------------------------------------------------- random numbers
class MT19937:
    def __init__(self, seed: int):
        self.mt = [0] * 624
        self.mt[0] = seed & 0xFFFFFFFF
        for i in range(1, 624):
            self.mt[i] = (1812433253 * (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
        self.idx = 624

    def _twist(self):
        mt = self.mt
        for i in range(624):
            y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
            mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
        self.idx = 0

    def u32(self) -> int:
        if self.idx >= 624:
            self._twist()
        y = self.mt[self.idx]
        self.idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF


class _Draws:
    """The same stream as MT19937, drawn many at a time (numpy's MT19937 seeded the classic
    way gives the very same numbers; checked when the module loads, else MT19937 is used)."""

    def __init__(self, seed: int):
        self.seed = seed & 0xFFFFFFFF
        if _NUMPY_MT:
            self.bits = np.random.MT19937()
            self.bits._legacy_seeding(self.seed)
            self.slow = None
        else:
            self.bits = None
            self.slow = MT19937(self.seed)

    def take(self, n: int) -> np.ndarray:
        if self.bits is not None:
            return self.bits.random_raw(n)
        return np.array([self.slow.u32() for _ in range(n)], np.uint64)


def _numpy_mt_matches() -> bool:
    try:
        bits = np.random.MT19937()
        bits._legacy_seeding(5489)
        got = bits.random_raw(1300).tolist()
    except Exception:
        return False
    mt = MT19937(5489)
    return got == [mt.u32() for _ in range(1300)]


def _random_table() -> list[float]:
    """FUN_14165b160: 512 draws of MT19937(1), generate_canonical<float> scaled to [0, 0.99999)."""
    mt = MT19937(1)
    hi = np.frombuffer(bytes.fromhex('58ff7f3f'), '<f4')[0]
    out = []
    for _ in range(512):
        canon = np.float32(np.float32(mt.u32()) / np.float32(4294967296.0))
        out.append(float(np.float32(canon * hi)))
    return out


TABLE = _random_table()
_NUMPY_MT = _numpy_mt_matches()
_COS = [float(v) for v in np.cos(np.arange(512) * (2 * math.pi / 512)).astype(np.float32)]


# ----------------------------------------------------------------------------- records
@dataclass(slots=True)
class Grass:
    form_id: int
    model: str
    density: int = 0
    min_slope: int = 0
    max_slope: int = 90
    units_from_water: int = 0
    water_type: int = 0
    position_range: float = 0.0
    height_range: float = 0.0
    color_range: float = 0.0
    wave_period: float = 0.0
    vertex_lighting: bool = False
    uniform_scaling: bool = False
    fit_to_slope: bool = False


@dataclass(slots=True)
class GrassSettings:
    min_grass_size: int = 20
    max_types_per_texture: int = 2
    texture_pct_threshold: float = 0.005
    sources: tuple[str, ...] = ()


@dataclass(slots=True)
class LandRef:
    """Where the winning LAND record is: decoded later, in a worker."""

    path: str
    offset: int
    size: int
    flags: int
    table: tuple[tuple[bool, int], ...]


@dataclass(slots=True)
class CellInfo:
    form_id: int
    water: float | None = None
    land: LandRef | None = None
    textures: frozenset[int] = frozenset()


@dataclass(slots=True)
class LoadOrderData:
    plugins: list[tuple[str, str]] = field(default_factory=list)  # (name, runtime prefix)
    grass: dict[int, Grass] = field(default_factory=dict)
    ltex: dict[int, list[int]] = field(default_factory=dict)
    world_id: int | None = None
    default_water: float = 0.0
    cells: dict[tuple[int, int], CellInfo] = field(default_factory=dict)
    # the worldspace read (its editor ID), which also names the cache files
    world: str = WORLDSPACE


def _subrecords(data: bytes, only: bytes | None = None):
    """A record's subrecords (type, data), XXXX giving the next one's size; with ``only``, just
    the subrecords of that type (the others are walked over, not copied)."""
    off, n, big = 0, len(data), None
    while off + 6 <= n:
        typ = data[off : off + 4]
        size = struct.unpack_from('<H', data, off + 4)[0]
        off += 6
        if typ == b'XXXX':
            big = struct.unpack_from('<I', data, off)[0]
            off += size
            continue
        if big is not None:
            size, big = big, None
        if only is None or typ == only:
            yield typ, data[off : off + size]
        off += size


def remap(fid: int, table) -> int:
    """File form ID -> runtime form ID. The top byte indexes the MAST list; past it is the plugin itself."""
    hi = fid >> 24
    light, idx = table[hi] if hi < len(table) else table[-1]
    if light:
        return 0xFE000000 | (idx << 12) | (fid & 0xFFF)
    return (idx << 24) | (fid & 0xFFFFFF)


def _header(path: str) -> tuple[int, list[str]]:
    with open(path, 'rb') as f:
        head = f.read(24)
        if head[:4] != b'TES4':
            raise ValueError(f'{path} is not a Fallout 4 plugin')
        size, flags = struct.unpack_from('<II', head, 4)
        data = f.read(size)
    masters = [d.rstrip(b'\0').decode('latin-1') for t, d in _subrecords(data) if t == b'MAST']
    return flags, masters


def is_light(path: str, flags: int) -> bool:
    return path.lower().endswith('.esl') or bool(flags & LIGHT_FLAG)


def plugin_slots(names: list[str], paths: dict[str, str]) -> dict[str, tuple[bool, int]]:
    """Runtime slot of every plugin, in load order: full plugins 00, 01 ..., light plugins FE 000, 001 ..."""
    slots: dict[str, tuple[bool, int]] = {}
    full = light = 0
    for name in names:
        flags, _m = _header(paths[name.lower()])
        if is_light(name, flags):
            slots[name.lower()] = (True, light)
            light += 1
        else:
            slots[name.lower()] = (False, full)
            full += 1
    return slots


def _grass_of(fid: int, model: bytes, d: bytes) -> Grass:
    """A GRAS record from its MODL (NULs at the end cut) and DATA (29 bytes or more)."""
    dens, mn, mx, _u, ufw, _u2, wt, pr, hr, cr, wp, fl = struct.unpack_from('<BBBBHHIffffB', d)
    m = model.decode('latin-1').replace('/', '\\').lstrip('\\')
    if m.lower().startswith('meshes\\'):
        m = m[7:]
    return Grass(fid, m, dens, mn, mx, ufw, wt, pr, hr, cr, wp, bool(fl & 1), bool(fl & 2), bool(fl & 4))


def _gras(data: bytes, fid: int) -> Grass | None:
    model, d = None, None
    for t, s in _subrecords(data):
        if t == b'MODL':
            model = s.rstrip(b'\0')
        elif t == b'DATA':
            d = s
    if d is None or model is None or len(d) < 29:
        return None
    return _grass_of(fid, model, d)


def _land_textures(data: bytes, table) -> frozenset[int]:
    out = set()
    for t, d in _subrecords(data):
        if t in (b'BTXT', b'ATXT') and len(d) >= 4:
            out.add(remap(struct.unpack_from('<I', d)[0], table))
    return frozenset(out)


def read_plugin(path: str, table, state: LoadOrderData, world_edid: str = WORLDSPACE) -> None:
    """Fold one plugin's GRAS, LTEX, WRLD, exterior CELL and LAND records into ``state``."""
    with open(path, 'rb') as f:
        if os.fstat(f.fileno()).st_size == 0:
            return
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            _read_mapped(mm, path, table, state, world_edid)
        finally:
            mm.close()


def _read_mapped(mm, path, table, state: LoadOrderData, world_edid: str) -> None:
    n = len(mm)

    def data_of(off, size, flags):
        raw = mm[off + 24 : off + 24 + size]
        if flags & COMPRESSED:
            raw = zlib.decompress(raw[4:])
        return raw

    off = 24 + struct.unpack_from('<I', mm, 4)[0]
    while off + 24 <= n:
        gsize = struct.unpack_from('<I', mm, off + 4)[0]
        label = mm[off + 8 : off + 12]
        end = off + gsize
        if mm[off : off + 4] != b'GRUP' or gsize < 24:
            break
        if label in (b'GRAS', b'LTEX', b'WRLD'):
            pos = off + 24
            cell = None
            while pos < end:
                rt = mm[pos : pos + 4]
                if rt == b'GRUP':
                    gs = struct.unpack_from('<I', mm, pos + 4)[0]
                    glabel = struct.unpack_from('<I', mm, pos + 8)[0]
                    gtype = struct.unpack_from('<i', mm, pos + 12)[0]
                    # children of another worldspace, and persistent cell children (no LAND): skip
                    if (
                        gtype == 1 and state.world_id is not None and remap(glabel, table) != state.world_id
                    ) or gtype == 8:
                        pos += gs
                        continue
                    pos += 24
                    continue
                size, flags, fid = struct.unpack_from('<III', mm, pos + 4)
                fid = remap(fid, table)
                if rt == b'GRAS':
                    g = None if flags & DELETED else _gras(data_of(pos, size, flags), fid)
                    if g is None:
                        state.grass.pop(fid, None)
                    else:
                        state.grass[fid] = g
                elif rt == b'LTEX':
                    lst = []
                    if not flags & DELETED:
                        for t, d in _subrecords(data_of(pos, size, flags)):
                            if t == b'GNAM':
                                lst += [remap(v, table) for v in struct.unpack_from(f'<{len(d) // 4}I', d)]
                    state.ltex[fid] = lst
                elif rt == b'WRLD':
                    edid = None
                    dnam = None
                    for t, d in _subrecords(data_of(pos, size, flags)):
                        if t == b'EDID':
                            edid = d.rstrip(b'\0').decode('latin-1')
                        elif t == b'DNAM' and len(d) >= 8:
                            dnam = struct.unpack_from('<ff', d)
                    if state.world_id is None and edid == world_edid:
                        state.world_id = fid
                    if fid == state.world_id and dnam is not None:
                        state.default_water = dnam[1]
                    cell = None
                elif rt == b'CELL':
                    cell = None
                    if state.world_id is not None and not flags & DELETED:
                        xy = water = None
                        for t, d in _subrecords(data_of(pos, size, flags)):
                            if t == b'XCLC' and len(d) >= 8:
                                xy = struct.unpack_from('<ii', d)
                            elif t == b'XCLW' and len(d) >= 4:
                                water = struct.unpack_from('<f', d)[0]
                        if xy is not None:
                            prev = state.cells.get(xy)
                            cell = CellInfo(fid, water if water is not None and water < FLT_MAX_LIMIT else None)
                            if prev is not None:
                                # a CELL override keeps the LAND the cell already had
                                cell.land, cell.textures = prev.land, prev.textures
                            state.cells[xy] = cell
                elif rt == b'LAND' and cell is not None:
                    if flags & DELETED:
                        cell.land, cell.textures = None, frozenset()
                    else:
                        cell.land = LandRef(path, pos, size, flags, tuple(table))
                        cell.textures = _land_textures(data_of(pos, size, flags), table)
                pos += 24 + size
        off = end


def read_load_order(names: list[str], paths: dict[str, str], *, log=print, world: str = WORLDSPACE) -> LoadOrderData:
    """Read ``names`` (load order) from ``paths`` ({lower-case name: file}), later plugins winning:
    the grass types, the land textures, and the cells and land of the worldspace ``world``
    (editor ID)."""
    state = LoadOrderData(world=world)
    slots = plugin_slots(names, paths)
    plugins = []
    for name in names:
        path = paths[name.lower()]
        _flags, masters = _header(path)
        missing = [m for m in masters if m.lower() not in slots]
        if missing:
            log(f'[grass cache] WARNING: {name} needs masters that are not loaded: {", ".join(missing)}')
        table = [slots.get(m.lower(), (False, 0xFE)) for m in masters] + [slots[name.lower()]]
        light, idx = slots[name.lower()]
        state.plugins.append((name, f'FE{idx:03X}' if light else f'{idx:02X}'))
        plugins.append((path, table))
    _read_plugins(state, plugins)
    return state


def _from_rust(state: LoadOrderData, got: dict, plugins) -> None:
    """The Rust read's result (rust.generation_result) into ``state``."""
    state.grass = {fid: _grass_of(fid, m, d) for fid, (m, d) in got['grass'].items()}
    state.ltex = dict(got['ltex'])
    state.world_id = got['world_id']
    state.default_water = got['default_water']
    cells = {}
    for xy, (fid, water, land, textures) in got['cells'].items():
        ref = None
        if land is not None:
            i, offset, size, flags = land
            ref = LandRef(plugins[i][0], offset, size, flags, tuple(plugins[i][1]))
        cells[xy] = CellInfo(fid, water, ref, textures)
    state.cells = cells


def read_threads() -> int:
    """Threads for a Rust plugin read (the files are read and inflated side by side)."""
    return max(1, min(8, os.cpu_count() or 1))


def _read_plugins(state: LoadOrderData, plugins) -> None:
    """Every plugin's records into ``state``: with the Rust code (the Rust code
    setting) or this module's reader, the reference."""
    from . import rust

    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            got = rust.generation_result(rust.plugin_read(rust.READ_GENERATION, plugins, state.world, read_threads()))
        except rust.Unavailable as e:
            err = str(e)
        tn = time.perf_counter() - t
    if got is not None and use == 'on':
        _from_rust(state, got, plugins)
        rust.record('generation_plugins', verdict='used', rust_seconds=tn, plugins=len(plugins))
        return
    t = time.perf_counter()
    for path, table in plugins:
        read_plugin(path, table, state, state.world)
    tp = time.perf_counter() - t
    if use == 'off':
        return
    if got is None:
        rust.record('generation_plugins', verdict=f'python: {err}', python_seconds=tp, plugins=len(plugins))
        return
    other = LoadOrderData(plugins=list(state.plugins), world=state.world)
    _from_rust(other, got, plugins)
    diff = rust.first_difference(state, other)
    rust.record(
        'generation_plugins',
        verdict='same' if diff is None else 'DIFFERENT',
        python_seconds=tp,
        rust_seconds=tn,
        plugins=len(plugins),
        cells=len(state.cells),
        first_difference=diff or '',
    )


# ----------------------------------------------------------------------------- land and placement
@dataclass(slots=True)
class Land:
    heights: np.ndarray
    normals: np.ndarray | None
    colors: np.ndarray | None
    base: list[int | None]
    layers: list[list[tuple[int, np.ndarray]]]


def _vhgt(d: bytes) -> np.ndarray:
    """A VHGT subrecord's heights, 33 x 33 float32: its offset, then the deltas summed down the
    first column and along each row, in steps of 8 units."""
    off = struct.unpack_from('<f', d)[0]
    delta = np.frombuffer(d, np.int8, 33 * 33, 4).reshape(33, 33).astype(np.float64)
    colsum = np.cumsum(delta[:, 0])
    rows = np.cumsum(np.concatenate([colsum[:, None], delta[:, 1:]], 1), 1)
    return ((rows + off) * 8.0).astype(np.float32)


def land_heights(data: bytes) -> np.ndarray:
    """decode_land's heights alone (33 x 33 float32), for the culling's sealed-space test
    (0.2.9.83): the last full VHGT, or flat at 0 without one."""
    heights = None
    for _typ, d in _subrecords(data, b'VHGT'):
        if len(d) >= 4 + 33 * 33:
            heights = _vhgt(d)
    return np.zeros((33, 33), np.float32) if heights is None else heights


def decode_land(data: bytes, table) -> Land:
    heights = colors = normals = None
    base: list[int | None] = [None] * 4
    layers: list[dict[int, tuple[int, np.ndarray]]] = [dict() for _ in range(4)]
    cur = None
    for typ, d in _subrecords(data):
        if typ == b'VHGT' and len(d) >= 4 + 33 * 33:
            heights = _vhgt(d)
        elif typ == b'VNML' and len(d) >= 33 * 33 * 3:
            normals = np.frombuffer(d, np.int8, 33 * 33 * 3).reshape(33, 33, 3).copy()
        elif typ == b'VCLR' and len(d) >= 33 * 33 * 3:
            colors = np.frombuffer(d, np.uint8, 33 * 33 * 3).reshape(33, 33, 3).copy()
        elif typ == b'BTXT' and len(d) >= 5:
            fid, quad = struct.unpack_from('<IB', d)
            if quad < 4:
                base[quad] = remap(fid, table)
        elif typ == b'ATXT' and len(d) >= 8:
            fid, quad, _u, layer = struct.unpack_from('<IBBH', d)
            cur = None
            if quad < 4:
                cur = (quad, layer)
                layers[quad][layer] = (remap(fid, table), np.zeros((17, 17), np.uint8))
        elif typ == b'VTXT' and cur is not None:
            a = layers[cur[0]][cur[1]][1]
            for k in range(len(d) // 8):
                pos, _u, op = struct.unpack_from('<HHf', d, k * 8)
                if pos < 289:
                    a[pos // 17, pos % 17] = int(max(0.0, min(1.0, op)) * 255.0 + 0.5)
            cur = None
    if heights is None:
        # A LAND with textures but no height data (Far Harbor's open sea): the game lays it flat
        # at height 0, facing up, without vertex colours, and grows its grass there.
        heights = np.zeros((33, 33), np.float32)
    return Land(heights, normals, colors, base, [[v for _l, v in sorted(layers[q].items())][:12] for q in range(4)])


def _f32(v):
    return np.float32(v)


def _half(v) -> float:
    return float(np.float32(np.float16(np.float32(v))))


def patch_grass_types(land: Land, q: int, idx: int, ltex: dict, grass: dict, st: GrassSettings):
    """FUN_1404b9700: up to 16 (grass, 3x3 weights) for the patch centred on quadrant vertex idx."""
    thr = st.texture_pct_threshold
    thr = 0.0 if thr <= 0 else (0.9 if thr > 1.0 else thr)
    offs = (-18, -17, -16, -1, 0, 1, 16, 17, 18)
    lay = land.layers[q]

    def alpha(layer, i):
        return int(lay[layer][1][i // QUAD_VERTS, i % QUAD_VERTS])

    out = []
    base = land.base[q]
    if base is not None:
        n = 0
        for gid in ltex.get(base, ()):
            g = grass.get(gid)
            if g is None:
                continue
            if len(out) >= 16 or n > st.max_types_per_texture:
                break
            n += 1
            dens = g.density * 0.01
            w = []
            for o in offs:
                tot = sum(alpha(li, idx + o) for li in range(len(lay)))
                w.append(dens if 1.0 - tot * 0.003921569 > thr else 0.0)
            if sum(w) / 9.0 < thr:
                w = [0.0] * 9
            out.append((g, w))
    cut = int(thr * 255.0)
    for li, (tex, _a) in enumerate(lay):
        if not any(alpha(li, idx + o) > 0x19 for o in offs):
            continue
        n = 0
        for gid in ltex.get(tex, ()):
            g = grass.get(gid)
            if g is None:
                continue
            if len(out) >= 16 or n > st.max_types_per_texture:
                break
            n += 1
            dens = g.density * 0.01
            w = [dens if alpha(li, idx + o) > cut else 0.0 for o in offs]
            if sum(w) / 9.0 < thr:
                w = [0.0] * 9
            out.append((g, w))
    return out


def _cell_index(v: float, size: int) -> int:
    i = int(v / size)
    if v != 0 and float(int(v)) == v and int(v) % size == 0:
        i -= 1
    return i


def sample_land(land: Land, cx: int, cy: int, x: float, y: float):
    """Height on the land triangle (checkerboard diagonals); normal and colour of its nearest vertex."""
    lx, ly = x - cx * CELL, y - cy * CELL
    if not (0 <= lx <= CELL and 0 <= ly <= CELL):
        return None
    qx, qy = _cell_index(lx, 2048), _cell_index(ly, 2048)
    ux, uy = lx - qx * 2048, ly - qy * 2048
    ix, iy = _cell_index(ux, 128), _cell_index(uy, 128)
    px, py = ux - ix * 128, uy - iy * 128
    v = iy * QUAD_VERTS + ix
    if ((ix + iy) & 1) == 0:
        order = (v + 17 if px <= py else v + 1, v, v + 18)
    else:
        order = (v + 18 if px + py > 128.0 else v, v + 1, v + 17)
    H = land.heights
    pts = [(qv % QUAD_VERTS + 16 * qx, qv // QUAD_VERTS + 16 * qy) for qv in order]
    (ac, ar), (bc, br), (cc_, cr) = pts
    a0, a1, a2 = ac * 128.0, ar * 128.0, float(H[ar, ac])
    # np.cross(b - a, c - a), written out: the same float64 products and differences.
    u0, u1, u2 = bc * 128.0 - a0, br * 128.0 - a1, float(H[br, bc]) - a2
    v0, v1, v2 = cc_ * 128.0 - a0, cr * 128.0 - a1, float(H[cr, cc_]) - a2
    n = np.array([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0])
    if n[2] < 0:
        n = -n
    n = n / (np.linalg.norm(n) or 1.0)
    a = (a0, a1, a2)
    z = a[2] - (n[0] * (lx - a[0]) + n[1] * (ly - a[1])) / n[2]
    if float(lx) % 128 == 0 and float(ly) % 128 == 0:
        vc, vr = int(lx) // 128, int(ly) // 128
    else:
        best = None
        for cc, rr in pts:
            d = np.float32((rr * 128.0 - ly) ** 2 + (cc * 128.0 - lx) ** 2)
            if best is None or d < best[0]:
                best = (d, (cc, rr))
        vc, vr = best[1]
    col = (1.0, 1.0, 1.0) if land.colors is None else tuple(float(x) / 255.0 for x in land.colors[vr, vc])
    if land.normals is not None:
        vn = land.normals[vr, vc].astype(np.float64)
        ln = float(np.linalg.norm(vn))
        if ln > 0:
            n = vn / ln
    return float(z), n.astype(np.float32), col


def _water_ok(g: Grass, h: float, water: float) -> bool:
    r = float(g.units_from_water)
    t = g.water_type
    if t == 0:
        return h >= water - r
    if t == 1:
        return water <= h <= water + r
    if t == 2:
        return h <= water - r
    if t == 3:
        return water - r <= h <= water
    if t == 4:
        return h >= water + r or h <= water - r
    if t == 5:
        return water - r <= h <= water + r
    return True


def _rotation(g: Grass, r: float, n: np.ndarray) -> list[float]:
    c = _f32(r) * _f32(2.0) - _f32(1.0)
    s = _f32(math.sqrt(max(0.0, 1.0 - float(c) * float(c))))
    A = np.array([c, s, 0.0], np.float32)
    B = np.array([-s, c, 0.0], np.float32)
    C = np.array([0.0, 0.0, 1.0], np.float32)
    if g.fit_to_slope:
        ax = np.abs(n)
        if ax[0] <= ax[1] and ax[0] <= ax[2]:
            t = np.array([0.0, -n[2], n[1]], np.float32)
        elif ax[1] <= ax[0] and ax[1] <= ax[2]:
            t = np.array([-n[2], 0.0, n[0]], np.float32)
        else:
            t = np.array([-n[1], n[0], 0.0], np.float32)
        ln = float(np.linalg.norm(t))
        t = t / ln if ln > 1e-6 else np.zeros(3, np.float32)
        n32 = n.astype(np.float32)
        # np.cross(t, n) in float32, written out (the same float32 products and differences).
        t0, t1, t2 = t[0], t[1], t[2]
        n0, n1, n2 = n32[0], n32[1], n32[2]
        side = np.array([t1 * n2 - t2 * n1, t2 * n0 - t0 * n2, t0 * n1 - t1 * n0], np.float32)
        basis = np.array([side, t, n32], np.float32)
        A, B, C = A @ basis, B @ basis, C @ basis
    return [
        float(A[0]),
        float(B[0]),
        float(C[0]),
        float(B[2]),
        float(A[1]),
        float(B[1]),
        float(C[1]),
        float(C[2]),
        float(A[2]),
    ]


_LATTICES: dict[int, tuple] = {}


def _lattice(n: int, inv) -> tuple:
    """For an n x n patch lattice, point (i, j) at i * n + j: the 3 x 3 weight cell and the place
    in it, as the engine works them out (float32), along u (from i) and v (from j)."""
    got = _LATTICES.get(n)
    if got is None:
        half = np.array([_f32(i + 0.5) for i in range(n)], np.float32)
        u = half * (inv + inv)
        iu = u.astype(np.int64)
        fu = u - iu.astype(np.float32)
        got = _LATTICES[n] = (np.repeat(iu, n), np.repeat(fu, n), np.tile(iu, n), np.tile(fu, n))
    return got


def generate_cell_scalar(cx: int, cy: int, land: Land, ltex: dict, grass: dict, water: float, st: GrassSettings):
    """generate_cell one blade at a time, as up to 0.2.9.40: the reference the vectorised
    generate_cell is checked against (tests, and every worker's first cell)."""
    draws = _Draws(cx * cy)
    bx0 = int(cx / BLOCK_CELLS) * BLOCK_CELLS * CELL
    by0 = int(cy / BLOCK_CELLS) * BLOCK_CELLS * CELL
    groups: dict[int, tuple[Grass, list[list[list[float]]]]] = {}
    seed = cx * cy
    accept_scale = 0.9999899864196777 * 32767
    for q in range(4):
        if land.base[q] is None and not land.layers[q]:
            continue
        for col in range(1, 16, 2):
            for row in range(1, 16, 2):
                idx = row * QUAD_VERTS + col
                vc, vr = col + (16 if q & 1 else 0), row + (16 if q & 2 else 0)
                ox = cx * CELL + vc * 128 - PATCH_HALF
                oy = cy * CELL + vr * 128 - PATCH_HALF
                for g, w in patch_grass_types(land, q, idx, ltex, grass, st):
                    out = groups.setdefault(g.form_id, (g, [[], [], [], []]))[1][q]
                    N = min(
                        int(PATCH / g.position_range) if g.position_range > 0 else 0,
                        int(PATCH / st.min_grass_size) if st.min_grass_size > 0 else 0,
                    )
                    if N == 0 or not any(w):
                        continue
                    inv = _f32(1.0) / _f32(N)
                    step = _f32(PATCH) * inv
                    h = step * _f32(0.5)
                    cmax = _COS[int(g.min_slope * 1.4222221) & 0x1FF]
                    cmin = _COS[int(g.max_slope * 1.4222221) & 0x1FF]
                    counter = seed
                    # The lattice's acceptance, every point at once: the same float32
                    # weights, and one draw for each point with a weight, in the same order.
                    lattice = _lattice(N, inv)
                    wk = np.asarray(w, np.float32)
                    iu, fu, iv, fv = lattice
                    k = iu + iv * 3
                    one = np.float32(1.0)
                    pw = ((one - fu) * wk[k + 3] + fu * wk[k + 4]) * fv + (fu * wk[k + 1] + (one - fu) * wk[k]) * (
                        one - fv
                    )
                    thr = (pw * np.float32(32768.0)).astype(np.int64)
                    drawn = np.nonzero(thr)[0]
                    if not len(drawn):
                        continue
                    raw = draws.take(len(drawn)).astype(np.float64)
                    taken = drawn[(raw / 4294967296.0 * accept_scale).astype(np.int64) < thr[drawn]]
                    for at in taken.tolist():
                        i, j = divmod(at, N)
                        x = (TABLE[counter & 0x1FF] * 2 - 1) * h + (ox + step * _f32(i + 0.5)) - bx0
                        counter += 1
                        y = (TABLE[counter & 0x1FF] * 2 - 1) * h + (oy + step * _f32(j + 0.5)) - by0
                        counter += 1
                        xr, yr = _half(x), _half(y)
                        s = sample_land(land, cx, cy, xr + bx0, yr + by0)
                        if s is None:
                            continue
                        z, n, colr = s
                        if not _water_ok(g, z, water) or not (cmin <= n[2] <= cmax):
                            continue
                        lum = colr[0] * 0.31 + colr[1] * 0.37 + colr[2] * 0.32
                        r = TABLE[counter & 0x1FF]
                        counter += 1
                        bright = lum * ((1.0 - g.color_range) + g.color_range * 0.5 * (r - 0.5))
                        bright = 0.99 if bright >= 1.0 else max(0.0, bright)
                        rot = _rotation(g, TABLE[counter & 0x1FF], n)
                        counter += 1
                        hgt = (TABLE[counter & 0x1FF] * 2 - 1) * g.height_range
                        counter += 1
                        out.append([xr, yr, z, bright, *rot, hgt, 0.0, 0.0])
    return groups


# ------------------------------------------------------------------ the cell, all blades at once
# generate_cell works out every blade of a cell at once with numpy, with the very
# operations of the scalar code above: the same float32 and float64 steps, in the same order,
# and the BLAS-backed norm and vector-matrix products through batched matmul, which makes the
# same BLAS calls for each blade (numpy's dot and gemv; their rounding differs from a written
# out formula, so they are not written out).

_TABLE64 = np.array(TABLE, np.float64)
_JITTER = _TABLE64 * 2 - 1  # TABLE[c] * 2 - 1, as the scalar code works it out
_PATCHES = [(col, row) for col in range(1, 16, 2) for row in range(1, 16, 2)]
_ACCEPT: dict = {}  # (N, weights) -> (lattice points with a weight, their thresholds)


def _accept(N: int, inv, w) -> tuple[np.ndarray, np.ndarray]:
    """The lattice points of a patch that get a draw, and their thresholds (as generate_cell_scalar)."""
    key = (N, tuple(w))
    got = _ACCEPT.get(key)
    if got is None:
        iu, fu, iv, fv = _lattice(N, inv)
        wk = np.asarray(w, np.float32)
        k = iu + iv * 3
        one = np.float32(1.0)
        pw = ((one - fu) * wk[k + 3] + fu * wk[k + 4]) * fv + (fu * wk[k + 1] + (one - fu) * wk[k]) * (one - fv)
        thr = (pw * np.float32(32768.0)).astype(np.int64)
        drawn = np.nonzero(thr)[0]
        if len(_ACCEPT) > 50_000:
            _ACCEPT.clear()
        got = _ACCEPT[key] = (drawn, thr[drawn])
    return got


_OFFS = np.array((-18, -17, -16, -1, 0, 1, 16, 17, 18))
_PATCH_IDX = np.array([row * QUAD_VERTS + col for col, row in _PATCHES])


def quadrant_patch_types(land: Land, q: int, ltex: dict, grass: dict, st: GrassSettings) -> list[list]:
    """patch_grass_types of the 64 patches of quadrant ``q`` (in _PATCHES order), with the alpha
    sums and tests of all of them worked out at once (the same numbers: whole-number sums, and
    the same float64 test per weight)."""
    thr = st.texture_pct_threshold
    thr = 0.0 if thr <= 0 else (0.9 if thr > 1.0 else thr)
    lay = land.layers[q]
    at = _PATCH_IDX[:, None] + _OFFS[None, :]  # 64 x 9
    if lay:
        alphas = np.stack([a.ravel() for _t, a in lay]).astype(np.int64)[:, at]  # L x 64 x 9
        tot = alphas.sum(axis=0)
    else:
        alphas = np.zeros((0, 64, 9), np.int64)
        tot = np.zeros((64, 9), np.int64)
    base_ok = (1.0 - tot * 0.003921569 > thr).tolist()
    cut = int(thr * 255.0)
    shown = (alphas > 0x19).any(axis=2).tolist()  # L x 64
    over = (alphas > cut).tolist()  # L x 64 x 9
    base = land.base[q]
    base_grass = []
    if base is not None:
        for gid in ltex.get(base, ()):
            g = grass.get(gid)
            if g is not None:
                base_grass.append(g)
    layer_grass = []
    for tex, _a in lay:
        found = []
        for gid in ltex.get(tex, ()):
            g = grass.get(gid)
            if g is not None:
                found.append(g)
        layer_grass.append(found)
    limit = st.max_types_per_texture
    out_all = []
    for p in range(64):
        out = []
        if base is not None:
            n = 0
            ok = base_ok[p]
            for g in base_grass:
                if len(out) >= 16 or n > limit:
                    break
                n += 1
                dens = g.density * 0.01
                w = [dens if c else 0.0 for c in ok]
                if sum(w) / 9.0 < thr:
                    w = [0.0] * 9
                out.append((g, w))
        for li in range(len(lay)):
            if not shown[li][p]:
                continue
            n = 0
            ok = over[li][p]
            for g in layer_grass[li]:
                if len(out) >= 16 or n > limit:
                    break
                n += 1
                dens = g.density * 0.01
                w = [dens if c else 0.0 for c in ok]
                if sum(w) / 9.0 < thr:
                    w = [0.0] * 9
                out.append((g, w))
        out_all.append(out)
    return out_all


def _batched_norm(v: np.ndarray) -> np.ndarray:
    """np.linalg.norm of every row of ``v`` (M x 3): the same dot (BLAS) and square root."""
    v = np.ascontiguousarray(v)
    return np.sqrt((v[:, None, :] @ v[:, :, None])[:, 0, 0])


def _cell_index_v(v: np.ndarray, size: int) -> np.ndarray:
    """_cell_index of every value (all of them 0 or more)."""
    i = np.trunc(v / size).astype(np.int64)
    whole = np.trunc(v)
    i -= (v != 0) & (whole == v) & (whole.astype(np.int64) % size == 0)
    return i


def sample_land_v(land: Land, cx: int, cy: int, x: np.ndarray, y: np.ndarray):
    """sample_land at every (x, y): (inside, height, normal as float32 M x 3, colour M x 3).
    Values where ``inside`` is False are meaningless."""
    lx, ly = x - cx * CELL, y - cy * CELL
    inside = (lx >= 0) & (lx <= CELL) & (ly >= 0) & (ly <= CELL)
    lx = np.where(inside, lx, 0.0)
    ly = np.where(inside, ly, 0.0)
    qx, qy = _cell_index_v(lx, 2048), _cell_index_v(ly, 2048)
    ux, uy = lx - qx * 2048, ly - qy * 2048
    ix, iy = _cell_index_v(ux, 128), _cell_index_v(uy, 128)
    px, py = ux - ix * 128, uy - iy * 128
    v = iy * QUAD_VERTS + ix
    even = ((ix + iy) & 1) == 0
    o0 = np.where(even, np.where(px <= py, v + 17, v + 1), np.where(px + py > 128.0, v + 18, v))
    o1 = np.where(even, v, v + 1)
    o2 = np.where(even, v + 18, v + 17)
    cols = [o % QUAD_VERTS + 16 * qx for o in (o0, o1, o2)]
    rows = [o // QUAD_VERTS + 16 * qy for o in (o0, o1, o2)]
    H = land.heights
    (ac, bc, cc), (ar, br, cr) = cols, rows
    a0, a1 = ac * 128.0, ar * 128.0
    a2 = H[ar, ac].astype(np.float64)
    u0, u1, u2 = bc * 128.0 - a0, br * 128.0 - a1, H[br, bc].astype(np.float64) - a2
    v0, v1, v2 = cc * 128.0 - a0, cr * 128.0 - a1, H[cr, cc].astype(np.float64) - a2
    n = np.stack([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0], axis=1)
    n = np.where((n[:, 2] < 0)[:, None], -n, n)
    length = _batched_norm(n)
    n = n / np.where(length == 0, 1.0, length)[:, None]
    z = a2 - (n[:, 0] * (lx - a0) + n[:, 1] * (ly - a1)) / n[:, 2]
    # the nearest vertex of the three (the first of equals), or the vertex the point is on
    d = np.stack([((r * 128.0 - ly) ** 2 + (c * 128.0 - lx) ** 2).astype(np.float32) for c, r in zip(cols, rows)], 1)
    best = np.argmin(d, axis=1)
    pick = np.arange(len(x))
    vc = np.stack(cols, 1)[pick, best]
    vr = np.stack(rows, 1)[pick, best]
    on = (np.fmod(lx, 128) == 0) & (np.fmod(ly, 128) == 0)
    vc = np.where(on, lx.astype(np.int64) // 128, vc)
    vr = np.where(on, ly.astype(np.int64) // 128, vr)
    if land.colors is None:
        col = np.ones((len(x), 3))
    else:
        col = land.colors[vr, vc].astype(np.float64) / 255.0
    if land.normals is not None:
        vn = land.normals[vr, vc].astype(np.float64)
        # (small whole numbers: their squares add up exactly in any order, so no BLAS is needed)
        ln = np.sqrt(vn[:, 0] * vn[:, 0] + vn[:, 1] * vn[:, 1] + vn[:, 2] * vn[:, 2])
        use = ln > 0
        n = np.where(use[:, None], vn / np.where(use, ln, 1.0)[:, None], n)
    return inside, z, n.astype(np.float32), col


def _water_ok_v(kind: np.ndarray, r: np.ndarray, h: np.ndarray, water: float) -> np.ndarray:
    return np.select(
        [kind == 0, kind == 1, kind == 2, kind == 3, kind == 4, kind == 5],
        [
            h >= water - r,
            (water <= h) & (h <= water + r),
            h <= water - r,
            (water - r <= h) & (h <= water),
            (h >= water + r) | (h <= water - r),
            (water - r <= h) & (h <= water + r),
        ],
        True,
    )


def _rotation_v(fit: np.ndarray, r: np.ndarray, n: np.ndarray) -> np.ndarray:
    """_rotation of every blade (M x 9, float64 of the float32 values)."""
    m = len(r)
    c = r.astype(np.float32) * np.float32(2.0) - np.float32(1.0)
    left = 1.0 - c.astype(np.float64) * c.astype(np.float64)
    s = np.sqrt(np.where(left > 0.0, left, 0.0)).astype(np.float32)
    zero = np.zeros(m, np.float32)
    out = np.stack([c, -s, zero, zero, s, c, zero, np.ones(m, np.float32), zero], 1).astype(np.float64)
    at = np.flatnonzero(fit)
    if not len(at):
        return out
    n = n[at]
    c, s, zero = c[at], s[at], zero[at]
    ax = np.abs(n)
    first = (ax[:, 0] <= ax[:, 1]) & (ax[:, 0] <= ax[:, 2])
    second = ~first & (ax[:, 1] <= ax[:, 0]) & (ax[:, 1] <= ax[:, 2])
    t = np.where(
        first[:, None],
        np.stack([zero, -n[:, 2], n[:, 1]], 1),
        np.where(second[:, None], np.stack([-n[:, 2], zero, n[:, 0]], 1), np.stack([-n[:, 1], n[:, 0], zero], 1)),
    ).astype(np.float32)
    ln = _batched_norm(t)  # (float32, as np.linalg.norm of a float32 vector)
    big = ln.astype(np.float64) > 1e-6
    t = np.where(big[:, None], t / np.where(big, ln, np.float32(1.0))[:, None], np.float32(0.0)).astype(np.float32)
    t0, t1, t2 = t[:, 0], t[:, 1], t[:, 2]
    n0, n1, n2 = n[:, 0], n[:, 1], n[:, 2]
    side = np.stack([t1 * n2 - t2 * n1, t2 * n0 - t0 * n2, t0 * n1 - t1 * n0], 1)
    basis = np.ascontiguousarray(np.stack([side, t, n], 1), np.float32)  # rows: side, t, n
    one = np.ones(len(at), np.float32)
    abc = np.stack([np.stack([c, s, zero], 1), np.stack([-s, c, zero], 1), np.stack([zero, zero, one], 1)], 1).astype(
        np.float32
    )
    # each of A, B, C times the basis: a vector-matrix product per blade (the same gemv)
    A, B, C = (abc[:, :, None, :] @ basis[:, None])[:, :, 0, :].transpose(1, 0, 2)
    out[at] = np.stack([A[:, 0], B[:, 0], C[:, 0], B[:, 2], A[:, 1], B[:, 1], C[:, 1], C[:, 2], A[:, 2]], 1)
    return out


def generate_cell_arrays(cx: int, cy: int, land: Land, ltex: dict, grass: dict, water: float, st: GrassSettings):
    """generate_cell with every quadrant's blades as an (n, 16) float64 array."""
    draws = _Draws(cx * cy)
    bx0 = int(cx / BLOCK_CELLS) * BLOCK_CELLS * CELL
    by0 = int(cy / BLOCK_CELLS) * BLOCK_CELLS * CELL
    groups: dict[int, tuple] = {}
    seed = cx * cy
    accept_scale = 0.9999899864196777 * 32767
    # The patches and their grass types, in the engine's order: one stream of lattice points
    # each (registering the types in the order the scalar code does).
    kinds: dict[int, int] = {}  # form id -> place in ``used`` (the grass types of this cell)
    used: list = []
    per_type: dict = {}  # form id -> (N, inv, step, h) or None
    sid_parts, at_parts, thr_parts = [], [], []
    s_type, s_quad, s_ox, s_oy, s_n = [], [], [], [], []
    for q in range(4):
        if land.base[q] is None and not land.layers[q]:
            continue
        for (col, row), found in zip(_PATCHES, quadrant_patch_types(land, q, ltex, grass, st)):
            vc, vr = col + (16 if q & 1 else 0), row + (16 if q & 2 else 0)
            ox = cx * CELL + vc * 128 - PATCH_HALF
            oy = cy * CELL + vr * 128 - PATCH_HALF
            for g, w in found:
                fid = g.form_id
                if fid not in groups:
                    groups[fid] = (g, None)
                    kinds[fid] = len(used)
                    used.append(g)
                lat = per_type.get(fid, False)
                if lat is False:
                    N = min(
                        int(PATCH / g.position_range) if g.position_range > 0 else 0,
                        int(PATCH / st.min_grass_size) if st.min_grass_size > 0 else 0,
                    )
                    if N == 0:
                        lat = None
                    else:
                        inv = _f32(1.0) / _f32(N)
                        lat = (N, inv)
                    per_type[fid] = lat
                if lat is None or not any(w):
                    continue
                drawn, thr = _accept(lat[0], lat[1], w)
                if not len(drawn):
                    continue
                sid_parts.append(len(s_type))
                at_parts.append(drawn)
                thr_parts.append(thr)
                s_type.append(kinds[fid])
                s_quad.append(q)
                s_ox.append(ox)
                s_oy.append(oy)
                s_n.append(lat[0])
    out = {fid: (g, [np.empty((0, 16)) for _ in range(4)]) for fid, (g, _q) in groups.items()}
    if not s_type:
        return out
    # One draw per lattice point with a weight, stream after stream.
    sizes = np.array([len(d) for d in at_parts])
    raw = draws.take(int(sizes.sum())).astype(np.float64)
    taken = (raw / 4294967296.0 * accept_scale).astype(np.int64) < np.concatenate(thr_parts)
    sid = np.repeat(np.arange(len(s_type)), sizes)[taken]
    at = np.concatenate(at_parts)[taken]
    if not len(at):
        return out
    s_type = np.array(s_type)
    per = np.array(s_n)
    i, j = at // per[sid], at % per[sid]
    first = np.r_[True, sid[1:] != sid[:-1]]
    starts = np.flatnonzero(first)
    k = np.arange(len(sid)) - np.repeat(starts, np.diff(np.r_[starts, len(sid)]))  # place in its stream
    tid = s_type[sid]  # the grass type of every point

    def by_type(f, dtype):
        return np.array([f(g) for g in used], dtype)[tid]

    def lattice_of(g):
        N, inv = per_type[g.form_id] or (1, _f32(1.0))
        step = _f32(PATCH) * inv
        return step

    step = by_type(lattice_of, np.float32)
    h = by_type(lambda g: lattice_of(g) * _f32(0.5), np.float32)
    cmin = by_type(lambda g: _COS[int(g.max_slope * 1.4222221) & 0x1FF], np.float64)
    cmax = by_type(lambda g: _COS[int(g.min_slope * 1.4222221) & 0x1FF], np.float64)
    kind = by_type(lambda g: g.water_type, np.int64)
    reach = by_type(lambda g: float(g.units_from_water), np.float64)
    ox32 = np.array(s_ox, np.int64)[sid].astype(np.float32)
    oy32 = np.array(s_oy, np.int64)[sid].astype(np.float32)
    bx32, by32 = np.float32(bx0), np.float32(by0)
    gx = ox32 + step * (i + 0.5).astype(np.float32)
    gy = oy32 + step * (j + 0.5).astype(np.float32)

    # The table position of a point depends on how many points before it in its stream were
    # kept (2 draws for every point, 3 more for each kept one). Guess, work out which points
    # are kept, and repeat with what came out until nothing changes: each pass gets at least
    # one more point of every stream right, so this ends, with the scalar code's answer.
    n_pts = len(sid)
    keep = np.ones(n_pts, bool)
    xr = np.empty(n_pts)
    yr = np.empty(n_pts)
    z = np.empty(n_pts)
    nrm = np.empty((n_pts, 3), np.float32)
    colr = np.empty((n_pts, 3))
    todo = np.arange(n_pts)
    counter = None
    while len(todo):
        before = np.cumsum(keep) - keep
        counter = seed + 2 * k + 3 * (before - before[starts][np.searchsorted(starts, np.arange(n_pts), 'right') - 1])
        c = counter[todo]
        x = _JITTER[c & 0x1FF].astype(np.float32) * h[todo] + gx[todo] - bx32
        y = _JITTER[(c + 1) & 0x1FF].astype(np.float32) * h[todo] + gy[todo] - by32
        xr[todo] = x.astype(np.float16).astype(np.float32).astype(np.float64)
        yr[todo] = y.astype(np.float16).astype(np.float32).astype(np.float64)
        inside, zt, nt, ct = sample_land_v(land, cx, cy, xr[todo] + bx0, yr[todo] + by0)
        z[todo], nrm[todo], colr[todo] = zt, nt, ct
        ok = (
            inside
            & _water_ok_v(kind[todo], reach[todo], zt, water)
            & (cmin[todo] <= nt[:, 2])
            & (nt[:, 2] <= cmax[todo])
        )
        changed = np.unique(sid[todo[ok != keep[todo]]])
        keep[todo] = ok
        todo = np.flatnonzero(np.isin(sid, changed)) if len(changed) else todo[:0]
    sel = np.flatnonzero(keep)
    if not len(sel):
        return out
    c = counter[sel]
    s_of = sid[sel]
    cr = by_type(lambda g: g.color_range, np.float64)[sel]
    hr = by_type(lambda g: g.height_range, np.float64)[sel]
    fit = by_type(lambda g: g.fit_to_slope, bool)[sel]
    lum = colr[sel, 0] * 0.31 + colr[sel, 1] * 0.37 + colr[sel, 2] * 0.32
    bright = lum * ((1.0 - cr) + cr * 0.5 * (_TABLE64[(c + 2) & 0x1FF] - 0.5))
    bright = np.where(bright >= 1.0, 0.99, np.where(bright > 0.0, bright, 0.0))
    rows = np.zeros((len(sel), 16))
    rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3] = xr[sel], yr[sel], z[sel], bright
    rows[:, 4:13] = _rotation_v(fit, _TABLE64[(c + 3) & 0x1FF], nrm[sel])
    rows[:, 13] = _JITTER[(c + 4) & 0x1FF] * hr
    # Each grass type's blades per quadrant, in stream order.
    form = np.array([g.form_id for g in used], np.int64)[s_type[s_of]]
    quad = np.array(s_quad, np.int64)[s_of]
    for fid, (_g, quads) in out.items():
        mine = form == fid
        for q in range(4):
            quads[q] = rows[mine & (quad == q)]
    return out


# ----------------------------------------------------------------------------- writer
def group_cap(triangles: int) -> int:
    """Instances per group: the renderer keeps a group's indices within 16 bits."""
    return max(1, 65535 // (3 * max(1, triangles)))


def encode_cell(cx: int, cy: int, groups, caps: dict[str, int]) -> bytes:
    """The cell file in the layout FUN_14033bba0 reads, with the instance payload."""
    bx0 = int(cx / BLOCK_CELLS) * BLOCK_CELLS * CELL
    by0 = int(cy / BLOCK_CELLS) * BLOCK_CELLS * CELL
    buf = bytearray(struct.pack('<I', len(groups)))
    for g, quads in groups.values():
        name = g.model.encode('latin-1', 'replace') + b'\0'
        cap = caps.get(g.model.lower(), group_cap(32))
        chunks = []
        for qi in quads:
            a = np.asarray(qi, np.float32).reshape(-1, 16)
            chunks += [a[k : k + cap] for k in range(0, len(a), cap)]
        buf += struct.pack('<I', len(name)) + name
        buf += struct.pack(
            '<fI3BI',
            g.wave_period,
            g.form_id & 0xFFFFFFFF,
            g.fit_to_slope,
            g.uniform_scaling,
            g.vertex_lighting,
            len(chunks),
        )
        for a in chunks:
            xs, ys, zs = a[:, 0] + bx0, a[:, 1] + by0, a[:, 2]
            lo = np.array([xs.min(), ys.min(), zs.min()], np.float64) - BOUND_PAD
            hi = np.array([xs.max(), ys.max(), zs.max()], np.float64) + BOUND_PAD
            c = (hi - lo) * 0.5 + lo
            buf += struct.pack('<6f3I', *c, *(hi - c), 0, len(a), 16)
            buf += a.astype('<f2').tobytes()
    return bytes(buf)


def cell_file_name(cx: int, cy: int, world: str = WORLDSPACE) -> str:
    return f'{world}x{cx:04d}y{cy:04d}.gid'


# ----------------------------------------------------------------------------- settings
def game_ini_dir() -> Path | None:
    if os.name == 'nt':
        try:
            import ctypes

            buf = ctypes.create_unicode_buffer(260)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:  # CSIDL_PERSONAL
                p = Path(buf.value) / 'My Games' / 'Fallout4'
                if p.is_dir():
                    return p
        except Exception:
            pass
    p = Path.home() / 'Documents' / 'My Games' / 'Fallout4'
    return p if p.is_dir() else None


def read_grass_settings(ini_dir: Path | None) -> GrassSettings:
    """[Grass] iMinGrassSize, iMaxGrassTypesPerTexure, fTexturePctThreshold from Fallout4.ini then Fallout4Custom.ini."""
    st = GrassSettings()
    used = []
    if ini_dir is None:
        return st
    for name in ('Fallout4.ini', 'Fallout4Custom.ini'):
        p = ini_dir / name
        if not p.is_file():
            continue
        section = ''
        try:
            text = p.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        found = False
        for raw in text.splitlines():
            line = raw.split(';', 1)[0].strip()
            if line.startswith('[') and line.endswith(']'):
                section = line[1:-1].strip().lower()
                continue
            if section != 'grass' or '=' not in line:
                continue
            key, val = (x.strip() for x in line.split('=', 1))
            try:
                k = key.lower()
                if k == 'imingrasssize':
                    st.min_grass_size = int(float(val))
                elif k == 'imaxgrasstypespertexure':
                    st.max_types_per_texture = int(float(val))
                elif k == 'ftexturepctthreshold':
                    st.texture_pct_threshold = float(val)
                else:
                    continue
                found = True
            except ValueError:
                continue
        if found:
            used.append(str(p))
    st.sources = tuple(used)
    return st


# ----------------------------------------------------------------------------- workers
_W: dict = {}


def _init_worker(ltex, grass, settings, caps, out_dir, lower_priority=False, world=WORLDSPACE):
    # ``vector``: generate_cell_arrays, checked on the worker's first cell with grass against
    # generate_cell_scalar; False after a difference: the scalar code from there on.
    _W.update(ltex=ltex, grass=grass, settings=settings, caps=caps, out_dir=out_dir, files={}, vector=None, world=world)
    if lower_priority:
        # (the culling's plugin read and xEdit's copying run meanwhile and come first)
        from .workers import lower_process_priority

        lower_process_priority()


def _release_worker() -> None:
    """Close the plugin files a worker mapped (stagepool: its workers go on to the culling)."""
    for mm in _W.get('files', {}).values():
        try:
            mm.close()
        except (BufferError, ValueError):
            pass
    _W.clear()


def _land_bytes(ref: LandRef) -> bytes:
    files = _W.setdefault('files', {})
    mm = files.get(ref.path)
    if mm is None:
        # (the map keeps its own handle: the file can be closed at once)
        with open(ref.path, 'rb') as f:
            mm = files[ref.path] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    raw = mm[ref.offset + 24 : ref.offset + 24 + ref.size]
    return zlib.decompress(raw[4:]) if ref.flags & COMPRESSED else raw


def _generate_one(job):
    """(cx, cy, blades per grass type, bytes written, check): ``check`` is None, or for the
    worker's first cell with grass whether the vectorised and the scalar code wrote the same
    bytes ('same' / 'different')."""
    cx, cy, water, ref = job
    land = decode_land(_land_bytes(ref), ref.table)
    args = (cx, cy, land, _W['ltex'], _W['grass'], water, _W['settings'])
    check = None
    if _W.get('vector') is False:
        groups = generate_cell_scalar(*args)
    else:
        groups = generate_cell_arrays(*args)
    counts = {fid: sum(len(q) for q in quads) for fid, (_g, quads) in groups.items()}
    data = encode_cell(cx, cy, groups, _W['caps']) if groups else b''
    if _W.get('vector') is None and any(counts.values()):
        plain = generate_cell_scalar(*args)
        same = encode_cell(cx, cy, plain, _W['caps']) == data
        _W['vector'] = same
        check = 'same' if same else 'different'
        if not same:
            groups, data = plain, encode_cell(cx, cy, plain, _W['caps'])
            counts = {fid: sum(len(q) for q in quads) for fid, (_g, quads) in groups.items()}
    if not groups:
        return cx, cy, counts, 0, check
    (Path(_W['out_dir']) / cell_file_name(cx, cy, _W.get('world', WORLDSPACE))).write_bytes(data)
    return cx, cy, counts, len(data), check


# WRLD PNAM: what a child worldspace takes from its parent
USE_PARENT_LAND = 0x1
USE_PARENT_WATER = 0x8


def child_state(parent: LoadOrderData, child: LoadOrderData, parent_use: int) -> LoadOrderData:
    """A child worldspace's cells as the game grows grass in them: the child's own cells, on the
    parent's land when the child uses its land data (PNAM ``USE_PARENT_LAND``) and with the
    parent's water when it uses its water data (``USE_PARENT_WATER``). The cache files are
    named after the child."""
    out = LoadOrderData(
        plugins=list(child.plugins),
        grass=child.grass,
        ltex=child.ltex,
        world_id=child.world_id,
        default_water=parent.default_water if parent_use & USE_PARENT_WATER else child.default_water,
        world=child.world,
    )
    for xy, c in sorted(child.cells.items()):
        p = parent.cells.get(xy)
        land, textures = (
            (p.land, p.textures) if parent_use & USE_PARENT_LAND and p is not None else (c.land, c.textures)
        )
        if parent_use & USE_PARENT_LAND and p is None:
            land, textures = None, frozenset()
        water = (p.water if p is not None else None) if parent_use & USE_PARENT_WATER else c.water
        out.cells[xy] = CellInfo(c.form_id, water, land, textures)
    return out


def grass_cells(state: LoadOrderData) -> list[tuple[int, int, float, LandRef]]:
    """Cells whose winning LAND uses a land texture that has grass."""
    with_grass = {t for t, lst in state.ltex.items() if any(g in state.grass for g in lst)}
    jobs = []
    for (cx, cy), c in sorted(state.cells.items()):
        if c.land is None or not (c.textures & with_grass):
            continue
        water = c.water if c.water is not None else state.default_water
        jobs.append((cx, cy, water, c.land))
    return jobs


def generate_cache(
    state: LoadOrderData,
    out_dir: str | Path,
    settings: GrassSettings,
    caps: dict[str, int],
    *,
    workers: int = 1,
    log=print,
    progress=None,
    pool=None,
) -> dict:
    """Write one .gid per grass cell into ``out_dir``. Returns a report. ``pool``: a
    stagepool.StagingPool to run on (its workers), instead of workers of its own."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = grass_cells(state)
    t0 = time.perf_counter()
    totals: dict[int, int] = {}
    files = blades = written = 0
    if pool is not None:
        workers = pool.workers
    where = '' if state.world == WORLDSPACE else f' of {state.world}'
    log(f'[grass cache] generating {len(jobs):,} cells{where} with grass textures on {workers} worker(s)')
    args = (state.ltex, state.grass, settings, caps, str(out))
    if pool is not None:
        # (the pool's workers run at the lower priority already)
        pool = pool.context(__name__, '_init_worker', args + (False, state.world))
        results = pool.map(_generate_one, jobs, chunksize=4)
    elif workers <= 1:
        _init_worker(*args, False, state.world)
        results = map(_generate_one, jobs)
        pool = None
    else:
        import multiprocessing as mp

        # (spawned on every system, as on Windows and as the culling's; a fork of a
        # process with threads can deadlock)
        pool = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=args + (True, state.world),
            mp_context=mp.get_context('spawn'),
        )
        results = pool.map(_generate_one, jobs, chunksize=4)
    checks = {'same': 0, 'different': 0}
    try:
        for i, (_cx, _cy, counts, size, check) in enumerate(results, 1):
            if check:
                checks[check] += 1
            for fid, n in counts.items():
                totals[fid] = totals.get(fid, 0) + n
            blades += sum(counts.values())
            if size:
                files += 1
                written += size
            if progress and (i == len(jobs) or i % 100 == 0):
                progress(i, len(jobs), blades)
    finally:
        if pool is not None:
            pool.shutdown()
    dt = time.perf_counter() - t0
    log(f'[grass cache] {files:,} cell files{where}, {blades:,} blades, {written / 1e6:.1f} MB in {dt:.0f}s')
    if checks['different']:
        log(
            f"[grass cache] WARNING: on {checks['different']} of {sum(checks.values())} workers the fast "
            'generator did not write the very bytes of the plain one; those workers used the plain one'
        )
    return {
        'worldspace': state.world,
        'plugins': [{'name': n, 'index': i} for n, i in state.plugins],
        'settings': {
            'iMinGrassSize': settings.min_grass_size,
            'iMaxGrassTypesPerTexure': settings.max_types_per_texture,
            'fTexturePctThreshold': settings.texture_pct_threshold,
            'ini_files': list(settings.sources),
        },
        'default_water_height': state.default_water,
        'cells_considered': len(jobs),
        'cell_files': files,
        'blades': blades,
        'bytes': written,
        'seconds': round(dt, 1),
        # workers whose first cell was generated both ways: the same bytes / not
        'fast_generator_check': checks,
        'grass_types': {
            f'{fid:08X}': {
                'model': state.grass[fid].model if fid in state.grass else '',
                'blades': n,
                'density': state.grass[fid].density if fid in state.grass else None,
            }
            for fid, n in sorted(totals.items(), key=lambda kv: -kv[1])
        },
    }
