"""DDS files from Fallout 4 texture archives (DX10), as xEdit writes them.

A texture archive stores each texture's mip chunks without a file header; the header is
rebuilt on extraction. This follows xEdit's ``TwbBSArchive.Unpack`` (baFO4dds),
``TwbBSFileEntry.DDSHeaderSize`` and ``TwbDDS.SetUpHeader`` (Core/wbBSArchive.pas,
Core/wbDDS.pas), so that the bytes are the ones xEdit copies. The format tables were taken
from wbDDS.pas.
"""

from __future__ import annotations

import os
import struct
import zlib

# DXGI_FORMAT values (TDXGI ordinals)
R8G8B8A8_TYPELESS, R8G8B8A8_UNORM, R8G8B8A8_UNORM_SRGB, R8G8B8A8_UINT, R8G8B8A8_SNORM, R8G8B8A8_SINT = range(27, 33)
R8G8_UNORM, R8G8_UINT, R8G8_SNORM, R8G8_SINT = 49, 50, 51, 52
R8_UNORM, R8_UINT, R8_SNORM, R8_SINT, A8_UNORM = 61, 62, 63, 64, 65
R8G8_B8G8_UNORM, G8R8_G8B8_UNORM = 68, 69
BC1_UNORM, BC1_UNORM_SRGB = 71, 72
BC2_UNORM, BC2_UNORM_SRGB = 74, 75
BC3_UNORM, BC3_UNORM_SRGB = 77, 78
BC4_UNORM, BC4_SNORM = 80, 81
BC5_UNORM, BC5_SNORM = 83, 84
B5G6R5_UNORM, B5G5R5A1_UNORM, B8G8R8A8_UNORM, B8G8R8X8_UNORM = 85, 86, 87, 88
B8G8R8A8_UNORM_SRGB, B8G8R8X8_UNORM_SRGB = 91, 93
BC6H_UF16, BC6H_SF16, BC7_UNORM, BC7_UNORM_SRGB = 95, 96, 98, 99
NV12, P010, P016, OPAQUE_420, YUY2, Y210, Y216, NV11 = 103, 104, 105, 106, 107, 108, 109, 110
MAX_DXGI = 115  # DXGI_FORMAT_B4G4R4A4_UNORM, the last TDXGI value

# formats SetUpHeader writes without the DX10 header (TwbDDS.DXGI_DX9)
DXGI_DX9 = frozenset([28, 49, 61, 65, 71, 74, 77, 80, 81, 83, 84, 85, 86, 87, 88])
# block-compressed formats (TwbDDS.DXGI_COMPRESSED)
DXGI_COMPRESSED = frozenset([70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 94, 95, 96, 97, 98, 99])
# TwbDDS.GetBitsPerPixel (0 for the others)
_BPP = {
    **dict.fromkeys(range(1, 5), 128),
    **dict.fromkeys(range(5, 9), 96),
    **dict.fromkeys(range(9, 23), 64),
    **dict.fromkeys(range(23, 48), 32),
    **dict.fromkeys(range(48, 60), 16),
    **dict.fromkeys(range(60, 66), 8),
    66: 1,
    67: 32,
    68: 32,
    69: 32,
    70: 4,
    71: 4,
    72: 4,
    **dict.fromkeys(range(73, 79), 8),
    79: 4,
    80: 4,
    81: 4,
    82: 8,
    83: 8,
    84: 8,
    85: 16,
    86: 16,
    **dict.fromkeys(range(87, 94), 32),
    **dict.fromkeys(range(94, 100), 8),
    100: 32,
    101: 32,
    102: 64,
    103: 12,
    104: 24,
    105: 24,
    106: 12,
    107: 32,
    108: 64,
    109: 64,
    110: 12,
    111: 8,
    112: 8,
    113: 8,
    114: 16,
    115: 16,
}

DDSD_CAPS, DDSD_HEIGHT, DDSD_WIDTH, DDSD_PITCH = 0x1, 0x2, 0x4, 0x8
DDSD_PIXELFORMAT, DDSD_MIPMAPCOUNT, DDSD_LINEARSIZE = 0x1000, 0x20000, 0x80000
DDSCAPS_COMPLEX, DDSCAPS_TEXTURE, DDSCAPS_MIPMAP = 0x8, 0x1000, 0x400000
DDSCAPS2_CUBEMAP, DDSCAPS2_CUBEMAP_ALLFACES = 0x200, 0xFC00
DDPF_ALPHAPIXELS, DDPF_ALPHA, DDPF_FOURCC, DDPF_RGB, DDPF_LUMINANCE = 0x1, 0x2, 0x4, 0x40, 0x20000
DDS_DIMENSION_TEXTURE2D, DDS_RESOURCE_MISC_TEXTURECUBE = 3, 4
DDS_FLAG_CUBEMAP = 0x01  # in the archive's texture record
HEADER, HEADER_DX10, HEADER_XBOX = 128, 20, 16
MAX_EXPANSION = 1032
_INT32_MAX = 2**31 - 1


def bits_per_pixel(dxgi: int) -> int:
    return _BPP.get(dxgi, 0)


def mip_size(width: int, height: int, dxgi: int, mip: int = 0) -> int:
    """``TwbDDS.GetMipSize``."""
    mip = min(mip, 31)
    w = max(width >> mip, 1)
    h = max(height >> mip, 1)
    if dxgi in (R8G8_B8G8_UNORM, G8R8_G8B8_UNORM, YUY2):
        return ((w + 1) >> 1) * 4 * h
    if dxgi in (Y210, Y216):
        return ((w + 1) >> 1) * 8 * h
    if dxgi in (NV12, OPAQUE_420):
        return ((w + 1) >> 1) * 2 * (h + ((h + 1) >> 1))
    if dxgi in (P010, P016):
        return ((w + 1) >> 1) * 4 * (h + ((h + 1) >> 1))
    if dxgi == NV11:
        return ((w + 3) >> 2) * 4 * h * 2
    if dxgi in DXGI_COMPRESSED:
        return ((w + 3) // 4) * ((h + 3) // 4) * bits_per_pixel(dxgi) * 2
    return ((w * bits_per_pixel(dxgi) + 7) // 8) * h


def is_xbox_name(archive: str) -> bool:
    """``TwbCustomBSArchive.IsXboxName``."""
    return '_xbox.' in archive.replace('/', '\\').rsplit('\\', 1)[-1].lower()


def header_size(dxgi: int, xbox: bool) -> int:
    """``TwbBSFileEntry.DDSHeaderSize`` (PC and Xbox archives)."""
    n = HEADER
    if xbox or dxgi not in DXGI_DX9:
        n += HEADER_DX10
        if xbox:
            n += HEADER_XBOX
    return n


def set_up_header(buf: bytearray, dxgi: int, width: int, height: int, mips: int, cube: bool, xbox: bool) -> None:
    """``TwbDDS.SetUpHeader`` into the zeroed start of ``buf``."""

    def linear_size() -> int:
        return min(mip_size(width, height, dxgi, 0), 0xFFFFFFFF)

    def row_pitch() -> int:
        if dxgi in (NV12, OPAQUE_420):
            return (((width + 1) & 0xFFFFFFFF) >> 1) * 2
        if dxgi in (P010, P016):
            return (((width + 1) & 0xFFFFFFFF) >> 1) * 4
        if dxgi == NV11:
            return (((width + 3) & 0xFFFFFFFF) >> 2) * 4
        return mip_size(width, 1, dxgi, 0)

    flags = DDSD_CAPS | DDSD_PIXELFORMAT | DDSD_WIDTH | DDSD_HEIGHT | DDSD_MIPMAPCOUNT
    caps = DDSCAPS_TEXTURE
    caps2 = 0
    count = mips or 1
    if count > 1:
        caps |= DDSCAPS_MIPMAP | DDSCAPS_COMPLEX
    if cube:
        caps |= DDSCAPS_COMPLEX
        caps2 = DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALLFACES
    pf_flags = fourcc = bits = r = g = b = a = 0
    pitch = 0

    def fcc(s: bytes) -> int:
        return struct.unpack('<I', s)[0]

    dx10 = fcc(b'DX10')
    simple = {
        BC1_UNORM: b'DXT1',
        BC2_UNORM: b'DXT3',
        BC3_UNORM: b'DXT5',
        BC4_SNORM: b'BC4S',
        BC4_UNORM: b'BC4U',
        BC5_SNORM: b'BC5S',
        BC5_UNORM: b'BC5U',
    }
    if dxgi in simple:
        flags |= DDSD_LINEARSIZE
        pf_flags, fourcc, pitch = DDPF_FOURCC, fcc(simple[dxgi]), linear_size()
    elif dxgi in (BC1_UNORM_SRGB, BC2_UNORM_SRGB, BC3_UNORM_SRGB, BC6H_UF16, BC6H_SF16, BC7_UNORM, BC7_UNORM_SRGB):
        flags |= DDSD_LINEARSIZE
        pf_flags, fourcc, pitch = DDPF_FOURCC, dx10, linear_size()
    elif dxgi in (B8G8R8A8_UNORM_SRGB, B8G8R8X8_UNORM_SRGB, R8G8B8A8_UNORM_SRGB, R8G8B8A8_SINT, R8G8B8A8_UINT):
        flags |= DDSD_PITCH
        pf_flags, fourcc, pitch = DDPF_FOURCC, dx10, width * 4
    elif dxgi == R8G8B8A8_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits = DDPF_RGB | DDPF_ALPHAPIXELS, 32
        r, g, b, a = 0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000
        pitch = width * 4
    elif dxgi == B8G8R8A8_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits = DDPF_RGB | DDPF_ALPHAPIXELS, 32
        r, g, b, a = 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000
        pitch = width * 4
    elif dxgi == B8G8R8X8_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits = DDPF_RGB, 32
        r, g, b = 0x00FF0000, 0x0000FF00, 0x000000FF
        pitch = width * 4
    elif dxgi == B5G6R5_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits = DDPF_RGB, 16
        r, g, b = 0x0000F800, 0x000007E0, 0x0000001F
        pitch = width * 2
    elif dxgi == B5G5R5A1_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits = DDPF_RGB | DDPF_ALPHAPIXELS, 16
        r, g, b, a = 0x00007C00, 0x000003E0, 0x0000001F, 0x00008000
        pitch = width * 2
    elif dxgi == R8G8_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits = DDPF_LUMINANCE | DDPF_ALPHAPIXELS, 16
        r, a = 0x000000FF, 0x0000FF00
        pitch = width * 2
    elif dxgi in (R8G8_SINT, R8G8_UINT):
        flags |= DDSD_PITCH
        pf_flags, fourcc, pitch = DDPF_FOURCC, dx10, width * 2
    elif dxgi in (R8_SINT, R8_SNORM, R8_UINT):
        flags |= DDSD_PITCH
        pf_flags, fourcc, pitch = DDPF_FOURCC, dx10, width
    elif dxgi == A8_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits, a = DDPF_ALPHA, 8, 0x000000FF
        pitch = width
    elif dxgi == R8_UNORM:
        flags |= DDSD_PITCH
        pf_flags, bits, r = DDPF_LUMINANCE, 8, 0x000000FF
        pitch = width
    else:
        pf_flags, fourcc = DDPF_FOURCC, dx10
        if dxgi in DXGI_COMPRESSED:
            flags |= DDSD_LINEARSIZE
            pitch = linear_size()
        else:
            flags |= DDSD_PITCH
            pitch = row_pitch()
    write_dx10 = fourcc == dx10 or xbox
    if xbox:
        pf_flags, fourcc = DDPF_FOURCC, fcc(b'XBOX')
        bits = r = g = b = a = 0
    struct.pack_into(
        '<4sIIIIIII',
        buf,
        0,
        b'DDS ',
        124,
        flags,
        height & 0xFFFFFFFF,
        width & 0xFFFFFFFF,
        pitch & 0xFFFFFFFF,
        1,
        count & 0xFFFFFFFF,
    )
    struct.pack_into('<IIIIIIII', buf, 76, 32, pf_flags, fourcc, bits, r, g, b, a)
    struct.pack_into('<II', buf, 108, caps, caps2)
    if write_dx10:
        struct.pack_into(
            '<iIII', buf, HEADER, dxgi, DDS_DIMENSION_TEXTURE2D, DDS_RESOURCE_MISC_TEXTURECUBE if cube else 0, 1
        )
    if xbox:
        struct.pack_into('<I', buf, HEADER + HEADER_DX10 + 12, 10705)


_RECORD = struct.Struct('<I4sIBBHHHBBBB')  # 24 bytes
_CHUNK = struct.Struct('<qIIHHI')  # 24 bytes


def read_record(f, at: int) -> tuple | None:
    """(height, width, mips, dxgi, flags, tile, chunks [(offset, packed, size)]) of the texture
    record at file offset ``at``, or None."""
    f.seek(at)
    head = f.read(24)
    if len(head) != 24:
        return None
    _n, _e, _d, _m, nchunks, _hs, height, width, mips, dxgi, flags, tile = _RECORD.unpack(head)
    raw = f.read(24 * nchunks)
    if len(raw) != 24 * nchunks:
        return None
    chunks = [_CHUNK.unpack_from(raw, 24 * i)[:3] for i in range(nchunks)]
    return height, width, mips, dxgi, flags, tile, chunks


def _inflate(blob: bytes, size: int) -> bytes | None:
    d = zlib.decompressobj()
    try:
        out = d.decompress(blob, size)
        if not d.eof:
            if d.decompress(d.unconsumed_tail, 1) or not d.eof:
                return None
    except zlib.error:
        return None
    return out


def unpack(f, archive: str, at: int) -> bytes | None:
    """The DDS file of the texture record at ``at`` in an open PC (or Xbox) texture archive,
    as ``TwbBSArchive.Unpack`` builds it; None where it raises."""
    rec = read_record(f, at)
    if rec is None:
        return None
    height, width, mips, dxgi, flags, tile, chunks = rec
    # (a format byte past the last DXGI value is handled like any other format xEdit does not
    # list: the else branch of SetUpHeader)
    xbox = is_xbox_name(archive)
    start = header_size(dxgi, xbox)
    total = start + sum(c[2] for c in chunks)
    if total > _INT32_MAX:
        return None
    end = os.fstat(f.fileno()).st_size
    for off, packed, size in chunks:
        stored = packed if packed else size
        if off < 0 or stored > _INT32_MAX or stored > end - off:
            return None
        if packed and size > packed * MAX_EXPANSION:
            return None
    buf = bytearray(total)
    set_up_header(buf, dxgi, width, height, mips, bool(flags & DDS_FLAG_CUBEMAP), xbox)
    if xbox:
        struct.pack_into('<I', buf, HEADER + HEADER_DX10, tile)
    pos = start
    for off, packed, size in chunks:
        f.seek(off)
        if packed:
            data = _inflate(f.read(packed), size)
            if data is None:
                return None
        else:
            data = f.read(size)
            if len(data) != size:
                return None
        buf[pos : pos + len(data)] = data
        pos += size
    return bytes(buf)
