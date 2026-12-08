"""The tests' BA2 reader."""

from __future__ import annotations

import struct
from pathlib import Path

from fo4grasslod.ba2 import HEADER, REC, _stored_size


def read_ba2(path: str | Path):
    """The whole archive as {lower-case name: bytes}, read on its own: a check of the build's
    scan_ba2 and extract_ba2_entry."""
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
