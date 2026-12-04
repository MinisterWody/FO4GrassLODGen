"""Game resources read the way xEdit reads them.

xEdit keeps one list of resource containers (``ResourceContainerList``): the BA2 archives in
the order it loaded them and the Data folder. A file comes from the last container in that
list that has it: ``TwbContainerHandler.ResourceCopy`` asks every container and takes the
highest. An archive has a file when one of its names matches, ignoring ASCII case, with '/'
read as '\\' (the first such entry of the archive counts); the Data folder has it when the
file exists there.

xEdit finds a name by stepping through every entry of every archive, which costs a few ms per
file with a large load order. Here each archive's names are read once into a dictionary, the
same winners are picked, and the bytes are read and inflated as xEdit does
(``TwbBSArchive.Unpack``). Only general (GNRL) archives of Fallout 4 (versions 1, 7 and 8) and
the Data folder are read; anything else is left to xEdit (``THROUGH_XEDIT``).

The build checks this against xEdit before using it (``staging._CullPrep``).
"""

from __future__ import annotations

import os
import struct
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

# kinds of source, per resource
THROUGH_XEDIT = 0  # Python cannot read it as xEdit does: xEdit copies it
FROM_ARCHIVE = 1
LOOSE = 2
MISSING = 3  # no container has it (xEdit reports it missing)
# the size field of an entry that is a DX10 texture record (a DDS file is built)
TEXTURE = -1

FO4_VERSIONS = (1, 7, 8)
GNRL, DX10, GNMF = b'GNRL', b'DX10', b'GNMF'
# TwbBSArchive.Unpack refuses entries that claim to inflate to more than this many times their size
MAX_EXPANSION = 1032

_RECORD = np.dtype(
    [
        ('name_hash', '<u4'),
        ('ext', 'S4'),
        ('dir_hash', '<u4'),
        ('mod', 'u1'),
        ('chunks', 'u1'),
        ('header_size', '<u2'),
        ('offset', '<i8'),
        ('packed', '<u4'),
        ('size', '<u4'),
        ('sentinel', '<u4'),
    ]
)
assert _RECORD.itemsize == 36


def is_folder(container: str) -> bool:
    """xEdit's own test (``ExtractFileExt(Container.Name) = ''``): no extension after the last
    path delimiter (the Data folder is listed with a trailing one)."""
    return '.' not in container.replace('/', '\\').rsplit('\\', 1)[-1]


def loose_path(folder: str, resource: str) -> str:
    """``TwbFolder``: the folder path (with its trailing delimiter) followed by the name."""
    if os.name == 'nt':
        return (folder if folder.endswith(('\\', '/')) else folder + '\\') + resource
    return os.path.join(folder, *resource.replace('\\', '/').split('/'))


def resource_key(resource: str) -> bytes | None:
    """The lookup key of a Data-relative path (as ``materials.norm_asset`` spells it), or None
    when it is not ASCII (xEdit lower-cases ASCII only; such names are left to xEdit)."""
    try:
        key = resource.encode('ascii')
    except UnicodeEncodeError:
        return None
    return key.replace(b'/', b'\\').lower()


def _names(buf: bytes, count: int, suffixes: tuple[bytes, ...]) -> dict[bytes, int] | None:
    """Entry index of the first entry of each lower-cased name ending with ``suffixes`` (all
    the same length; none: every name); None when the table is cut short (xEdit could not
    have loaded the archive). The Python twin of ``rust.name_table``."""
    out: dict[bytes, int] = {}
    width = len(suffixes[0]) if suffixes else 0
    pos, end = 0, len(buf)
    for i in range(count):
        if pos + 2 > end:
            return None
        n = buf[pos] | (buf[pos + 1] << 8)
        pos += 2
        if pos + n > end:
            return None
        if not width or (n >= width and buf[pos + n - width : pos + n].lower() in suffixes):
            key = buf[pos : pos + n].lower().replace(b'/', b'\\')
            if key not in out:
                out[key] = i
        pos += n
    return out


def _names_rust(buf: bytes, count: int, suffixes: tuple[bytes, ...]) -> dict[bytes, int] | None:
    """``_names`` with the walk done by the Rust library."""
    from . import rust

    got = rust.name_table(buf, count, suffixes)
    if got is None:
        return None
    out: dict[bytes, int] = {}
    for i, s, n in zip(*(a.tolist() for a in got)):
        key = buf[s : s + n].lower().replace(b'/', b'\\')
        if key not in out:
            out[key] = i
    return out


class NameWalk:
    """Walks name tables with the Rust library once its first ``checks`` tables agree with
    the Python twin; with the twin otherwise (the Rust pilot)."""

    checks = 3

    def __init__(self, use_rust: bool = True):
        from . import rust

        base = rust.status() if use_rust else {'loaded': False, 'path': '', 'reason': 'not used', 'abi': rust.ABI}
        self.info = dict(base, checked=0, same=0, different=0, used=0)
        self.rust = bool(self.info['loaded'])

    def __call__(self, buf: bytes, count: int, suffixes: tuple[bytes, ...]) -> dict[bytes, int] | None:
        if not self.rust:
            return _names(buf, count, suffixes)
        try:
            mine = _names_rust(buf, count, suffixes)
        except Exception as e:
            self.rust = False
            self.info['reason'] = f'failed ({e!r})'
            return _names(buf, count, suffixes)
        if self.info['checked'] < self.checks and count:
            ref = _names(buf, count, suffixes)
            self.info['checked'] += 1
            if ref != mine:
                self.info['different'] += 1
                self.rust = False
                self.info['reason'] = 'a name table read differently from the Python code'
                return ref
            self.info['same'] += 1
        self.info['used'] += 1
        return mine


@dataclass
class _Archive:
    kind: str  # 'gnrl', 'dds' (DX10 textures) or 'gnmf' (PlayStation textures)
    names: dict[bytes, int]
    records: np.ndarray | None  # GNRL: the file records; DX10: each texture record's file offset


def _texture_records(f, count: int) -> np.ndarray | None:
    """File offset of each DX10 texture record (24 bytes, then 24 per mip chunk), read from
    just after the header; None when the table runs past the file."""
    at = np.empty(count, np.int64)
    step = 1 << 20
    buf, base, pos = b'', 24, 0
    for i in range(count):
        if pos + 24 > len(buf):
            buf, base, pos = buf[pos:] + f.read(step), base + pos, 0
            if len(buf) < 24:
                return None
        need = 24 + 24 * buf[pos + 13]
        if pos + need > len(buf):
            buf, base, pos = buf[pos:] + f.read(max(step, need)), base + pos, 0
            if len(buf) < need:
                return None
        at[i] = base + pos
        pos += need
    return at


def read_archive(path: str, suffixes: tuple[bytes, ...] = (b'.nif',), walk=None) -> _Archive | str:
    """The names (with ``suffixes``) and records of one archive, or why it cannot be read.
    ``walk`` reads the name table (default: the Python twin)."""
    try:
        with open(path, 'rb') as f:
            head = f.read(24)
            if len(head) < 24:
                return 'too short for an archive'
            magic, version, typ, count, table = struct.unpack('<4sI4sIq', head)
            if magic != b'BTDX':
                return f'not a Fallout 4 archive ({magic!r})'
            if version not in FO4_VERSIONS:
                return f'archive version {version} (not Fallout 4)'
            if typ not in (GNRL, DX10, GNMF):
                return f'archive type {typ!r}'
            size = os.fstat(f.fileno()).st_size
            if count * 24 > size:
                return f'invalid files count {count}'
            records = None
            if typ == GNRL:
                raw = f.read(36 * count)
                if len(raw) != 36 * count:
                    return 'file records cut short'
                records = np.frombuffer(raw, dtype=_RECORD, count=count)
                if count and (records['chunks'] != 1).any():
                    return 'a general entry without exactly one chunk'
            elif typ == DX10:
                records = _texture_records(f, count)
                if records is None:
                    return 'texture records cut short'
            names: dict[bytes, int] = {}
            if 0 < table < size:
                f.seek(table)
                got = (walk or _names)(f.read(), count, suffixes)
                if got is None:
                    return 'name table cut short'
                names = got
            # (without a name table xEdit names the entries by their hashes: nothing a mesh
            # path can match)
            return _Archive({GNRL: 'gnrl', DX10: 'dds', GNMF: 'gnmf'}[typ], names, records)
    except OSError as e:
        return f'cannot be read here ({e.strerror or e})'


@dataclass
class ArchiveIndex:
    """Every container's names with ``suffixes``, merged in xEdit's order."""

    containers: list[str]
    kinds: list[str]  # 'folder', 'gnrl', 'dds', 'gnmf', 'unreadable' or 'dropped'
    problems: dict[int, str] = field(default_factory=dict)  # containers Python cannot read
    # lower-case name -> (container, offset, packed, size) of the last archive that has it;
    # for a DX10 texture: (container, record offset, 0, TEXTURE); PlayStation: offset -1
    entries: dict[bytes, tuple[int, int, int, int]] = field(default_factory=dict)
    # optional containers that could not be read and are left out, as xEdit
    # leaves out a plugin's archive that fails to load: why
    dropped: dict[int, str] = field(default_factory=dict)
    # names in more than one archive: how many archives have them
    shared: dict[bytes, int] = field(default_factory=dict)
    names: int = 0
    seconds: float = 0.0
    # the Rust library's part: rust.status() with how its check went
    rust: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return bool(self.containers) and not self.problems

    def reason(self) -> str:
        if not self.containers:
            return 'xEdit listed no resource containers'
        if self.problems:
            i, why = next(iter(self.problems.items()))
            more = f' (and {len(self.problems) - 1} more)' if len(self.problems) > 1 else ''
            return f'{self.containers[i]}: {why}{more}'
        return ''


def index_archives(
    containers: list[str],
    suffixes: tuple[bytes, ...] = (b'.nif',),
    use_rust: bool = True,
    optional: frozenset[int] | set[int] = frozenset(),
) -> ArchiveIndex:
    """Read the names of every archive in ``containers`` (xEdit's list, in its order); with
    ``suffixes`` empty, every name. An ``optional`` container that cannot be read is left out
    (``dropped``) instead of making the index unusable."""
    t = time.perf_counter()
    suffixes = tuple(s.lower() for s in suffixes)
    if len({len(s) for s in suffixes}) > 1:
        raise ValueError('suffixes of different lengths')
    walk = NameWalk(use_rust)
    index = ArchiveIndex(list(containers), [])
    for ci, name in enumerate(containers):
        if is_folder(name):
            index.kinds.append('folder')
            if not os.path.isdir(name):
                index.problems[ci] = 'folder not visible here'
            continue
        got = read_archive(name, suffixes, walk)
        if isinstance(got, str):
            if ci in optional:
                index.kinds.append('dropped')
                index.dropped[ci] = got
            else:
                index.kinds.append('unreadable')
                index.problems[ci] = got
            continue
        index.kinds.append(got.kind)
        index.names += len(got.names)
        rec = got.records
        entries, shared = index.entries, index.shared
        if got.kind == 'gnrl':
            off, packed, size = rec['offset'].tolist(), rec['packed'].tolist(), rec['size'].tolist()
            for key, i in got.names.items():
                if key in entries:
                    shared[key] = shared.get(key, 1) + 1
                entries[key] = (ci, off[i], packed[i], size[i])
        else:
            at = rec.tolist() if rec is not None else None
            for key, i in got.names.items():
                if key in entries:
                    shared[key] = shared.get(key, 1) + 1
                entries[key] = (ci, at[i] if at is not None else -1, 0, TEXTURE)
    index.rust = walk.info
    index.seconds = time.perf_counter() - t
    return index


@dataclass
class Sources:
    """Where each resource of a list comes from, as xEdit would take it."""

    containers: list[str]
    kind: np.ndarray  # uint8, one of the kinds above
    container: np.ndarray  # int32, -1 when none
    offset: np.ndarray  # int64
    packed: np.ndarray  # int64
    size: np.ndarray  # int64
    loose: dict[int, str]  # resource index -> file
    why: dict[int, str]  # THROUGH_XEDIT: why
    overridden: np.ndarray  # bool: more than one container has it

    def counts(self) -> dict[str, int]:
        k = self.kind
        return {
            'from_archives': int((k == FROM_ARCHIVE).sum()),
            'loose': int((k == LOOSE).sum()),
            'missing': int((k == MISSING).sum()),
            'through_xedit': int((k == THROUGH_XEDIT).sum()),
        }


def resolve(index: ArchiveIndex, resources: list[str]) -> Sources:
    """The winner of every resource (Data-relative, ``norm_asset`` spelling)."""
    n = len(resources)
    out = Sources(
        index.containers,
        np.full(n, THROUGH_XEDIT, np.uint8),
        np.full(n, -1, np.int32),
        np.full(n, -1, np.int64),
        np.zeros(n, np.int64),
        np.zeros(n, np.int64),
        {},
        {},
        np.zeros(n, bool),
    )
    folders = [ci for ci in range(len(index.containers) - 1, -1, -1) if index.kinds[ci] == 'folder']
    for i, res in enumerate(resources):
        key = resource_key(res)
        if key is None:
            out.why[i] = 'name is not ASCII'
            continue
        e = index.entries.get(key)
        top = e[0] if e else -1
        loose = None
        for ci in folders:
            if ci <= top:
                break
            p = loose_path(index.containers[ci], res)
            if os.path.isfile(p):
                loose = (ci, p)
                break
        if loose is not None:
            out.kind[i] = LOOSE
            out.container[i], out.loose[i] = loose
            out.overridden[i] = e is not None
            continue
        if e is None:
            out.kind[i] = MISSING
            continue
        ci, off, packed, size = e
        out.container[i] = ci
        out.overridden[i] = index.shared.get(key, 1) > 1
        if index.kinds[ci] not in ('gnrl', 'dds') or off < 0:
            out.why[i] = 'in a PlayStation texture archive'
            continue
        out.kind[i] = FROM_ARCHIVE
        out.offset[i], out.packed[i], out.size[i] = off, packed, size
    return out


class Reader:
    """Reads resources of a ``Sources`` table; keeps its archives open."""

    def __init__(self, sources: Sources):
        self.sources = sources
        self._files: dict[int, object] = {}

    def close(self) -> None:
        for f in self._files.values():
            try:
                f.close()
            except OSError:
                pass
        self._files.clear()

    def read(self, i: int) -> bytes | None:
        """The bytes xEdit would copy for resource ``i``; None where its copy fails (missing)."""
        s = self.sources
        kind = int(s.kind[i])
        if kind == LOOSE:
            try:
                with open(s.loose[i], 'rb') as f:
                    return f.read()
            except OSError:
                return None
        if kind != FROM_ARCHIVE:
            return None
        ci = int(s.container[i])
        f = self._files.get(ci)
        try:
            if f is None:
                f = self._files[ci] = open(s.containers[ci], 'rb')
            if int(s.size[i]) == TEXTURE:
                from . import archive_dds

                return archive_dds.unpack(f, s.containers[ci], int(s.offset[i]))
            return unpack(f, int(s.offset[i]), int(s.packed[i]), int(s.size[i]))
        except OSError:
            return None


def unpack(f, offset: int, packed: int, size: int) -> bytes | None:
    """One general entry, as ``TwbBSArchive.Unpack`` returns it; None where it raises."""
    stored = packed if packed else size
    end = os.fstat(f.fileno()).st_size
    if offset < 0 or stored > end - offset:
        return None
    if packed and size > packed * MAX_EXPANSION:
        return None
    f.seek(offset)
    buf = f.read(stored)
    if len(buf) != stored:
        return None
    if not packed:
        return buf
    # inflate(Z_FINISH) into exactly ``size`` bytes must reach the end of the stream; input
    # after it is ignored, and a shorter result keeps the zeros of the buffer
    d = zlib.decompressobj()
    try:
        out = d.decompress(buf, size)
        if not d.eof:
            if d.decompress(d.unconsumed_tail, 1) or not d.eof:
                return None
    except zlib.error:
        return None
    if len(out) < size:
        out += bytes(size - len(out))
    return out
