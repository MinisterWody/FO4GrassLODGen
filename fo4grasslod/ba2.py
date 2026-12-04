from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os
import struct
import zlib

HEADER = 24
REC = 36
# Record fields as Bethesda's Archive2 writes them for a GNRL (general) archive.
GNRL_RECORD_FLAGS = 0x00100100
RECORD_SENTINEL = 0xBAADF00D


def norm(p: str) -> str:
    return p.replace('/', '\\').lstrip('\\').lower()


def ba2_hash(text: str) -> int:
    """Fallout 4 BA2 name hash: CRC-32 (polynomial 0xEDB88320) started at 0, no final XOR."""
    return (~zlib.crc32(text.encode('utf-8'), 0xFFFFFFFF)) & 0xFFFFFFFF


def pack_record(archive_path: str, offset: int, size: int) -> bytes:
    """One 36-byte GNRL file record for an uncompressed entry.

    packedSize is 0: in BA2 it is the compressed size, and 0 means stored as is.
    """
    name = norm(archive_path)
    directory, _, file_name = name.rpartition('\\')
    stem, dot, ext = file_name.rpartition('.')
    if not dot:
        stem, ext = file_name, ''
    ext_b = ext.encode('ascii')
    if len(ext_b) > 4:
        raise ValueError('extension too long')
    return struct.pack(
        '<I4sIIQIII',
        ba2_hash(stem),
        ext_b.ljust(4, b'\0'),
        ba2_hash(directory),
        GNRL_RECORD_FLAGS,
        int(offset),
        0,
        int(size),
        RECORD_SENTINEL,
    )


def _stored_size(packed: int, size: int) -> int:
    """Bytes on disk for a record: packedSize 0, stored as is (the tool's own archives)."""
    if packed:
        raise ValueError('compressed BA2 entries are not supported')
    return size


class Ba2Writer:
    """Streams an uncompressed Fallout 4 GNRL BA2 (version 1) to disk.

    The file count is fixed up front so the header and record table can be reserved;
    payloads are then appended in archive order with ``add`` and the name table, header
    and records are written by ``close``. The archive is built as ``<output>.tmp`` and
    moved into place only when complete, so a failed build never leaves a half archive.
    Use as a context manager: an error inside the block removes the temporary file.
    """

    def __init__(self, output: str | Path, count: int):
        if count < 0:
            raise ValueError('negative BA2 entry count')
        self.output = Path(output)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.temp = self.output.with_name(self.output.name + '.tmp')
        self.count = int(count)
        self.records: list[tuple[str, int, int]] = []
        self._names: set[str] = set()
        self._f = self.temp.open('w+b')
        self._f.write(b'\0' * (HEADER + REC * self.count))

    def add(self, archive_path: str, data: bytes | bytearray | memoryview) -> IndexEntry:
        """Append one file; ``archive_path`` must already be normalised (see ``norm``)."""
        if len(self.records) >= self.count:
            raise ValueError('more BA2 entries than reserved')
        if archive_path.lower() in self._names:
            raise ValueError(f'duplicate BA2 path {archive_path}')
        ext = Path(archive_path).suffix[1:].lower().encode('ascii')
        if len(ext) > 4:
            raise ValueError('extension too long')
        off = self._f.tell()
        self._f.write(data)
        size = len(data)
        self._names.add(archive_path.lower())
        self.records.append((archive_path, off, size))
        return IndexEntry(archive_path, off, size)

    def close(self) -> list[IndexEntry]:
        f = self._f
        if len(self.records) != self.count:
            raise ValueError(f'BA2 has {len(self.records)} of {self.count} entries')
        name_off = f.tell()
        for name, _o, _s in self.records:
            b = name.encode('utf-8')
            f.write(struct.pack('<H', len(b)))
            f.write(b)
        f.seek(0)
        f.write(struct.pack('<4sI4sIQ', b'BTDX', 1, b'GNRL', len(self.records), name_off))
        for name, o, size in self.records:
            f.write(pack_record(name, o, size))
        f.close()
        os.replace(self.temp, self.output)
        return [IndexEntry(n, o, s) for n, o, s in self.records]

    def abort(self) -> None:
        if not self._f.closed:
            self._f.close()
        try:
            self.temp.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.abort()
        return False


def read_ba2(path: str | Path):
    """The whole archive as {lower-case name: bytes}: the tests' reader, a check of
    scan_ba2 and extract_ba2_entry, which the build uses."""
    raw = Path(path).read_bytes()
    mv = memoryview(raw)
    magic, ver, typ, count, name_off = struct.unpack_from('<4sI4sIQ', mv, 0)
    if (magic, ver, typ) != (b'BTDX', 1, b'GNRL'):
        raise ValueError('not private BA2 v1 GNRL')
    recs = []
    off = HEADER
    for _ in range(count):
        _, ext, _, _, data_off, packed, size, _ = struct.unpack_from('<I4sIIQIII', mv, off)
        off += REC
        _stored_size(packed, size)
        if data_off + size > len(raw):
            raise ValueError('bad BA2 record')
        recs.append((data_off, size))
    off = name_off
    out = {}
    for data_off, size in recs:
        n = struct.unpack_from('<H', mv, off)[0]
        off += 2
        name = bytes(mv[off : off + n]).decode('utf-8')
        off += n
        if name.lower() in out:
            raise ValueError('duplicate name')
        out[name.lower()] = bytes(mv[data_off : data_off + size])
    return out


@dataclass(frozen=True)
class IndexEntry:
    name: str
    offset: int
    size: int


def scan_ba2(path: str | Path) -> list[IndexEntry]:
    path = Path(path)
    with path.open('rb') as f:
        head = f.read(HEADER)
        if len(head) != HEADER:
            raise ValueError('short BA2')
        magic, ver, typ, count, name_off = struct.unpack('<4sI4sIQ', head)
        if (magic, ver, typ) != (b'BTDX', 1, b'GNRL'):
            raise ValueError('not private BA2 v1 GNRL')
        recs = []
        for _ in range(count):
            b = f.read(REC)
            if len(b) != REC:
                raise ValueError('short BA2 record')
            _, ext, _, _, data_off, packed, size, _ = struct.unpack('<I4sIIQIII', b)
            _stored_size(packed, size)
            recs.append((data_off, size))
        f.seek(name_off)
        out = []
        seen = set()
        for data_off, size in recs:
            b = f.read(2)
            if len(b) != 2:
                raise ValueError('short BA2 name length')
            n = struct.unpack('<H', b)[0]
            name = f.read(n).decode('utf-8')
            key = name.lower()
            if key in seen:
                raise ValueError('duplicate BA2 name')
            seen.add(key)
            out.append(IndexEntry(name, data_off, size))
        file_size = path.stat().st_size
        if any(x.offset + x.size > name_off for x in out):
            raise ValueError('BA2 payload overlaps name table')
        if name_off > file_size:
            raise ValueError('BA2 name table outside file')
        return out


def extract_ba2_entry(path: str | Path, entry: IndexEntry) -> bytes:
    with Path(path).open('rb') as f:
        f.seek(entry.offset)
        b = f.read(entry.size)
    if len(b) != entry.size:
        raise ValueError('short BA2 entry')
    return b
