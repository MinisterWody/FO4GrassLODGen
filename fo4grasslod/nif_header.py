from __future__ import annotations
from dataclasses import dataclass
import struct


@dataclass
class NifHeader:
    header_line: str
    version: int
    endian: int
    user_version: int
    num_blocks: int
    bsver: int
    block_types: list[str]
    type_indices: list[int]
    block_sizes: list[int]
    strings: list[str]
    max_string_length: int
    num_groups: int
    block_data_offset: int
    author: str = ''
    process_script: str = ''
    export_script: str = ''
    max_filepath: str = ''


class Cur:
    def __init__(self, data):
        self.data = memoryview(data)
        self.o = 0

    def u8(self):
        v = self.data[self.o]
        self.o += 1
        return int(v)

    def u16(self):
        v = struct.unpack_from('<H', self.data, self.o)[0]
        self.o += 2
        return v

    def u32(self):
        v = struct.unpack_from('<I', self.data, self.o)[0]
        self.o += 4
        return v

    def bytes(self, n):
        v = bytes(self.data[self.o : self.o + n])
        self.o += n
        return v

    def sized(self):
        n = self.u32()
        return self.bytes(n).decode('utf-8', 'replace')

    def short(self):
        n = self.u8()
        return self.bytes(n).decode('utf-8', 'replace')


def parse_header(data: bytes) -> NifHeader:
    nl = data.index(b'\n')
    line = data[:nl].decode('ascii')
    c = Cur(data)
    c.o = nl + 1
    version = c.u32()
    endian = c.u8()
    user = c.u32()
    nblocks = c.u32()
    bsver = c.u32()
    author = c.short()
    if bsver > 130:
        c.u32()  # unknown field of Starfield-era headers
    process = c.short() if bsver < 131 else ''
    export = c.short()
    maxfp = c.short() if bsver >= 103 else ''
    ntypes = c.u16()
    types = [c.sized() for _ in range(ntypes)]
    idx = [c.u16() for _ in range(nblocks)]
    sizes = [c.u32() for _ in range(nblocks)]
    nstr = c.u32()
    maxlen = c.u32()
    strings = [c.sized() for _ in range(nstr)]
    ng = c.u32()
    for _ in range(ng):
        c.u32()  # groups (unused)
    return NifHeader(
        line,
        version,
        endian,
        user,
        nblocks,
        bsver,
        types,
        idx,
        sizes,
        strings,
        maxlen,
        ng,
        c.o,
        author,
        process,
        export,
        maxfp,
    )


def split_blocks(data: bytes):
    h = parse_header(data)
    out = []
    o = h.block_data_offset
    for i, size in enumerate(h.block_sizes):
        typ = h.block_types[h.type_indices[i]]
        out.append((i, typ, o, data[o : o + size]))
        o += size
    return h, out, o
