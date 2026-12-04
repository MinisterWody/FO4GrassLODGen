from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import os
import re
import struct
import threading
import time
import numpy as np

CELL_SIZE = 4096.0
CACHE_BLOCK_CELLS = 12
CELL_RE = re.compile(r"x(-?\d+)y(-?\d+)\.gid$", re.I)
# The only worldspace this tool builds. Grass cache files are named
# <worldspace>x<cell x>y<cell y>.gid, e.g. Commonwealthx0016y0033.gid.
WORLDSPACE = 'Commonwealth'


def gid_worldspace(file_name: str) -> str | None:
    """The worldspace part of a grass cache file name, or None if it has no cell coordinates."""
    m = CELL_RE.search(file_name)
    return file_name[: m.start()] if m else None


@dataclass(slots=True, frozen=True)
class GidDiscovery:
    """The grass cache files of one worldspace, and what else was in the folder."""

    root: Path
    worldspace: str
    files: tuple[Path, ...]
    # (worldspace, file count) for every other worldspace found, sorted by name.
    other_worldspaces: tuple[tuple[str, int], ...] = ()
    # .gid files whose name has no x<n>y<n> cell part.
    unrecognised: int = 0
    # each file's size in bytes, as the folder's listing gives it (for estimates)
    sizes: tuple[int, ...] = ()

    def skipped_text(self) -> str:
        """One line for the build log; empty when nothing was skipped."""
        parts = [f'{name or "(no name)"} ({n:,} file{"s" if n != 1 else ""})' for name, n in self.other_worldspaces]
        if self.unrecognised:
            parts.append(f'{self.unrecognised:,} file{"s" if self.unrecognised != 1 else ""} without cell coordinates')
        return ('Skipped grass cache files not in the ' + self.worldspace + ': ' + ', '.join(parts)) if parts else ''


# Names match *.gid and sort as paths do: without case on Windows (as pathlib)
_CASELESS = os.name == 'nt'
# How long the cache folders' listings took, over all threads (0.2.9.76: in build_summary.json)
_LISTED = {'calls': 0, 'seconds': 0.0}
_LISTED_LOCK = threading.Lock()


def listings(reset: bool = False) -> dict:
    """The cache-folder listings so far: {'calls', 'seconds'}; ``reset``: from zero again."""
    with _LISTED_LOCK:
        out = dict(_LISTED)
        if reset:
            _LISTED.update(calls=0, seconds=0.0)
    return out


def _gid_entries(root: Path):
    """The directory entry of every file named *.gid under ``root``, in the order of
    ``sorted(root.rglob('*.gid'))`` (each folder's entries by name, the names compared as paths
    compare them, a subfolder's files where its name falls). The listings tell which entries are
    files: ``Path.is_file()`` is a stat of each, on Windows an open of the file (0.2.9.76: about
    60 us each on a user's PC; the cache folders hold thousands of files and are listed many times
    in a build). Subfolders that are links are not entered, and those that cannot be read are
    skipped, as rglob does."""
    caseless = _CASELESS
    key = (lambda e: e.name.lower()) if caseless else (lambda e: e.name)
    gid = (lambda n: n.lower().endswith('.gid')) if caseless else (lambda n: n.endswith('.gid'))
    stack = [iter(())]
    try:
        with os.scandir(root) as it:
            stack = [iter(sorted(it, key=key))]
    except OSError:
        return
    while stack:
        e = next(stack[-1], None)
        if e is None:
            stack.pop()
            continue
        try:
            if e.is_dir(follow_symlinks=False):
                with os.scandir(e.path) as it:
                    stack.append(iter(sorted(it, key=key)))
            elif gid(e.name) and e.is_file():
                yield e
        except OSError:
            continue


def discover_gid_worlds(root: str | Path, worldspaces) -> dict[str, GidDiscovery]:
    """``discover_gid_files(root, w)`` for each of ``worldspaces``, from one listing of the folder
    (0.2.9.76): keyed by the names as given."""
    t = time.perf_counter()
    root = Path(root)
    names = list(dict.fromkeys(worldspaces))
    files: dict[str, list[Path]] = {w.lower(): [] for w in names}
    sizes: dict[str, list[int]] = {w.lower(): [] for w in names}
    spelled: dict[str, int] = {}  # every worldspace found, as its files spell it, in their order
    unrecognised = 0
    try:
        for e in _gid_entries(root):
            ws = gid_worldspace(e.name)
            if ws is None:
                unrecognised += 1
                continue
            spelled[ws] = spelled.get(ws, 0) + 1
            k = ws.lower()
            if k in files:
                files[k].append(Path(e.path))
                try:
                    sizes[k].append(e.stat().st_size)
                except OSError:
                    sizes[k].append(0)
    finally:
        with _LISTED_LOCK:
            _LISTED['calls'] += 1
            _LISTED['seconds'] += time.perf_counter() - t
    out = {}
    for w in names:
        k = w.lower()
        others = sorted(((ws, n) for ws, n in spelled.items() if ws.lower() != k), key=lambda kv: kv[0].lower())
        out[w] = GidDiscovery(root, w, tuple(files[k]), tuple(others), unrecognised, tuple(sizes[k]))
    return out


def discover_gid_files(root: str | Path, worldspace: str = WORLDSPACE) -> GidDiscovery:
    """Every .gid file under ``root`` that belongs to ``worldspace`` (case-insensitive), sorted.

    Grass caches often hold several worldspaces (Far Harbor, Nuka-World, ...). Their cell
    coordinates overlap the Commonwealth's, so they must never be mixed into its LOD.
    """
    return discover_gid_worlds(root, [worldspace])[worldspace]


@dataclass(slots=True, frozen=True)
class CellRef:
    file_name: str
    cell_x: int
    cell_y: int


@dataclass(slots=True)
class GrassGroup:
    model_path: str
    form_id: int
    wave_period: float
    fit_to_slope: bool
    uniform_scaling: bool
    vertex_lighting: bool
    # Nx14 float32: x,y,z,brightness,m11..m33,scale_offset
    instances: np.ndarray


@dataclass(slots=True)
class GidCell:
    source_path: str
    file_name: str
    cell_x: int
    cell_y: int
    groups: list[GrassGroup]

    @property
    def instance_count(self) -> int:
        return sum(len(g.instances) for g in self.groups)


def normalize_model_path(path: str) -> str:
    s = path.replace('/', '\\').lstrip('\\')
    if s.lower().startswith('meshes\\'):
        s = s[7:]
    return s


def trunc_div(value: int, divisor: int) -> int:
    # C#/C++ integer division truncates toward zero.
    return math.trunc(value / divisor)


def _read_u32(mv: memoryview, off: int) -> tuple[int, int]:
    return struct.unpack_from('<I', mv, off)[0], off + 4


def read_gid(path: str | Path) -> GidCell:
    path = Path(path)
    m = CELL_RE.search(path.name)
    if not m:
        raise ValueError(f'GID filename does not contain cell coordinates: {path}')
    cell_x, cell_y = map(int, m.groups())
    data = path.read_bytes()
    mv = memoryview(data)
    off = 0
    group_count, off = _read_u32(mv, off)
    block_base_x = trunc_div(cell_x, CACHE_BLOCK_CELLS) * CACHE_BLOCK_CELLS * CELL_SIZE
    block_base_y = trunc_div(cell_y, CACHE_BLOCK_CELLS) * CACHE_BLOCK_CELLS * CELL_SIZE
    cell_origin_x = cell_x * CELL_SIZE
    cell_origin_y = cell_y * CELL_SIZE
    groups: list[GrassGroup] = []

    for _gi in range(group_count):
        n, off = _read_u32(mv, off)
        raw = bytes(mv[off : off + n])
        off += n
        model_path = raw.split(b'\0', 1)[0].decode('utf-8')
        wave_period = struct.unpack_from('<f', mv, off)[0]
        off += 4
        form_id, off = _read_u32(mv, off)
        fit_to_slope = mv[off] != 0
        uniform_scaling = mv[off + 1] != 0
        vertex_lighting = mv[off + 2] != 0
        off += 3
        block_count, off = _read_u32(mv, off)
        chunks: list[np.ndarray] = []

        for _bi in range(block_count):
            desc = struct.unpack_from('<9I', mv, off)
            off += 36
            blade_count, stride_words = desc[7], desc[8]
            if stride_words < 16:
                raise ValueError(f'Unsupported GID stride {stride_words} in {path}')
            words = blade_count * stride_words
            byte_count = words * 2
            arr = np.frombuffer(mv[off : off + byte_count], dtype='<f2', count=words)
            off += byte_count
            arr = arr.reshape(blade_count, stride_words)[:, :16].astype(np.float32, copy=False)
            out = np.empty((blade_count, 14), dtype=np.float32)
            out[:, 0] = block_base_x + arr[:, 0] - cell_origin_x
            out[:, 1] = block_base_y + arr[:, 1] - cell_origin_y
            out[:, 2] = arr[:, 2]
            out[:, 3] = arr[:, 3]
            # Matrix rows: (4,5,6), (8,9,10), (12,7,11)
            out[:, 4:7] = arr[:, 4:7]
            out[:, 7:10] = arr[:, 8:11]
            out[:, 10] = arr[:, 12]
            out[:, 11] = arr[:, 7]
            out[:, 12] = arr[:, 11]
            out[:, 13] = arr[:, 13]
            chunks.append(out)

        instances = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 14), np.float32)
        groups.append(
            GrassGroup(
                normalize_model_path(model_path),
                form_id,
                wave_period,
                fit_to_slope,
                uniform_scaling,
                vertex_lighting,
                instances,
            )
        )

    if off != len(data):
        raise ValueError(f'GID parser stopped at {off} of {len(data)}: {path}')
    return GidCell(str(path.resolve()), path.name, cell_x, cell_y, groups)


def validate_cell(cell: GidCell) -> None:
    for g in cell.groups:
        if not g.model_path.strip():
            raise ValueError(f'Empty model path in {cell.file_name}')
        a = g.instances
        if not np.isfinite(a).all():
            raise ValueError(f'Non-finite values in {cell.file_name}')
        eps = 0.5
        if len(a) and (
            (a[:, 0] < -eps).any()
            or (a[:, 0] > CELL_SIZE + eps).any()
            or (a[:, 1] < -eps).any()
            or (a[:, 1] > CELL_SIZE + eps).any()
        ):
            raise ValueError(f'Placement outside cell {cell.cell_x},{cell.cell_y}')


# ----------------------------------------------------------------------------- raw access
# Culling rewrites a cache file without re-encoding anything it keeps: blocks are held as the
# 16-bit words of the file, and an untouched block is written back with its original header.
BLOCK_BOUND_PAD = 30.0


@dataclass(slots=True)
class RawBlock:
    header: bytes  # the 36 bytes as read
    words: np.ndarray  # (blades, stride) uint16: the half floats, bit for bit
    modified: bool = False


@dataclass(slots=True)
class RawGroup:
    name: bytes  # model path bytes as stored (with the terminator)
    wave_period: float
    form_id: int
    flags: bytes  # fit to slope, uniform scaling, vertex lighting
    blocks: list[RawBlock]

    @property
    def model_path(self) -> str:
        return normalize_model_path(self.name.split(b'\0', 1)[0].decode('utf-8', 'replace'))

    @property
    def blade_count(self) -> int:
        return sum(len(b.words) for b in self.blocks)


@dataclass(slots=True)
class RawGid:
    file_name: str
    cell_x: int
    cell_y: int
    groups: list[RawGroup]

    @property
    def blade_count(self) -> int:
        return sum(g.blade_count for g in self.groups)

    @property
    def block_origin(self) -> tuple[float, float]:
        """World position that block-relative x and y are measured from (the 12 x 12 cell block)."""
        return (
            trunc_div(self.cell_x, CACHE_BLOCK_CELLS) * CACHE_BLOCK_CELLS * CELL_SIZE,
            trunc_div(self.cell_y, CACHE_BLOCK_CELLS) * CACHE_BLOCK_CELLS * CELL_SIZE,
        )


def parse_gid_raw(data: bytes, file_name: str) -> RawGid:
    m = CELL_RE.search(file_name)
    if not m:
        raise ValueError(f'GID filename does not contain cell coordinates: {file_name}')
    cell_x, cell_y = map(int, m.groups())
    mv = memoryview(data)
    n = len(data)
    off = 0

    def need(size: int) -> None:
        if off + size > n:
            raise ValueError(f'GID file ends inside a record at {off} of {n}: {file_name}')

    need(4)
    group_count, off = _read_u32(mv, off)
    groups: list[RawGroup] = []
    for _gi in range(group_count):
        need(4)
        name_len, off = _read_u32(mv, off)
        need(name_len + 15)
        name = bytes(mv[off : off + name_len])
        off += name_len
        wave_period = struct.unpack_from('<f', mv, off)[0]
        form_id = struct.unpack_from('<I', mv, off + 4)[0]
        flags = bytes(mv[off + 8 : off + 11])
        block_count = struct.unpack_from('<I', mv, off + 11)[0]
        off += 15
        blocks: list[RawBlock] = []
        for _bi in range(block_count):
            need(36)
            header = bytes(mv[off : off + 36])
            blades, stride = struct.unpack_from('<II', header, 28)
            off += 36
            if stride < 16:
                raise ValueError(f'Unsupported GID stride {stride} in {file_name}')
            need(blades * stride * 2)
            words = np.frombuffer(mv, '<u2', blades * stride, off).reshape(blades, stride)
            off += blades * stride * 2
            blocks.append(RawBlock(header, words))
        groups.append(RawGroup(name, wave_period, form_id, flags, blocks))
    if off != n:
        raise ValueError(f'GID parser stopped at {off} of {n}: {file_name}')
    return RawGid(file_name, cell_x, cell_y, groups)


def read_gid_raw(path: str | Path) -> RawGid:
    path = Path(path)
    return parse_gid_raw(path.read_bytes(), path.name)


def block_positions(gid: RawGid, block: RawBlock) -> np.ndarray:
    """World x, y, z of every blade of a block, (N, 3) float64. z is the land height under the blade."""
    bx, by = gid.block_origin
    p = block.words[:, :3].view('<f2').astype(np.float64)
    p[:, 0] += bx
    p[:, 1] += by
    return p


def _block_header(gid: RawGid, words: np.ndarray, stride: int) -> bytes:
    """Bounds as the game writes them: the blades' box grown by 30 units, as centre and half size."""
    bx, by = gid.block_origin
    p = words[:, :3].view('<f2').astype(np.float32)
    p[:, 0] += np.float32(bx)
    p[:, 1] += np.float32(by)
    lo = p.min(axis=0).astype(np.float64) - BLOCK_BOUND_PAD
    hi = p.max(axis=0).astype(np.float64) + BLOCK_BOUND_PAD
    c = (hi - lo) * 0.5 + lo
    return struct.pack('<6f3I', *c, *(hi - c), 0, len(words), stride)


def filter_block(gid: RawGid, block: RawBlock, keep: np.ndarray) -> RawBlock | None:
    """The block with only the blades where ``keep`` is true; None when none is left."""
    if keep.all():
        return block
    if not keep.any():
        return None
    words = np.ascontiguousarray(block.words[keep])
    return RawBlock(_block_header(gid, words, block.words.shape[1]), words, True)


def encode_gid_raw(gid: RawGid) -> bytes:
    out = bytearray(struct.pack('<I', len(gid.groups)))
    for g in gid.groups:
        out += struct.pack('<I', len(g.name)) + g.name
        out += struct.pack('<fI', g.wave_period, g.form_id) + g.flags + struct.pack('<I', len(g.blocks))
        for b in g.blocks:
            out += b.header
            out += np.ascontiguousarray(b.words).astype('<u2', copy=False).tobytes()
    return bytes(out)
