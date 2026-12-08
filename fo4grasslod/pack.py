"""Clean up and pack: the finished LOD as a mod to install.

``Output\\Runtime`` holds this tool's textures, the culled grass cache (``Grass\\``) and, once
xLODGen has run into it, the LOD xLODGen generated (``meshes\\terrain\\...``,
``textures\\terrain\\...``, perhaps ``LODSettings\\...``). ``pack`` turns it into two zips in
``Output\\Packed``:

- ``LODs.zip``: ``FO4GrassLOD.esp``, a plugin with no records (ESL-flagged, so it takes no full
  plugin slot) that makes the game load its two archives: ``FO4GrassLOD - Main.ba2`` (every file
  but the textures and the grass cache) and ``FO4GrassLOD - Textures.ba2`` (every ``.dds``).
  Every texture is **one chunk**: the game reads it whole, like a loose file. (A texture split in
  chunks is a streamed texture that starts from its smaller mip levels; far LOD is never close
  enough for the full level to be added, see "Packing into a BA2 yourself" in README.md.) A file an
  archive cannot hold stays loose in the zip.
- ``Grass Cache.zip``: the grass cache under ``Grass\\``, so both install into Data as they are.

The archives follow Archive2's version 1 layout, which every Fallout 4 version reads (xEdit's
``TwbBSArchive``, Core/wbBSArchive.pas): GNRL and DX10, zlib, the BAADF00D record tails, tile mode 8.
Each archive is read back after it is written and every entry compared with its file.

Run from the WebUI's "Clean up and pack" button, or ``python -m fo4grasslod.pack``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
import time
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .archive_dds import MAX_DXGI, bits_per_pixel, mip_size
from .ba2 import RECORD_SENTINEL, ba2_hash, norm

PLUGIN = 'FO4GrassLOD.esp'
LODS_ZIP = 'LODs.zip'
GRASS_ZIP = 'Grass Cache.zip'
PACKED = 'Packed'
# Bethesda's own texture archives stay below 4096 MB; larger ones are reported as a risk
ARCHIVE_WARN_BYTES = 4000 * 1024 * 1024
# input read and compressed ahead of the writer at most (and at most 2 files per thread)
_AHEAD_BYTES = 256 * 1024 * 1024

DX10_CHUNK_HEADER = 24  # (CHUNK_HEADER_SIZE_DX10)
GNRL_CHUNK_HEADER = 16
TILE_MODE_PC = 8  # (TwbDDS.GetTileMode for a PC texture)
CUBEMAP_FLAG = 0x01
GNRL_RECORD = 36
DX10_RECORD = 48  # 24 + one 24-byte chunk
HEADER = 24

B8G8R8X8_UNORM = 88


class PackError(Exception):
    """Why nothing was packed (shown to the user as it is)."""


# ---- DDS ---------------------------------------------------------------------------------


@dataclass
class TextureInfo:
    width: int
    height: int
    mips: int
    dxgi: int
    cube: bool
    data: bytes | memoryview  # the mip levels, everything after the DDS header


_FOURCC = {
    b'DXT1': 71,
    b'DXT3': 74,
    b'DXT5': 77,
    b'ATI1': 80,
    b'BC4U': 80,
    b'BC4S': 81,
    b'ATI2': 83,
    b'BC5U': 83,
    b'BC5S': 84,
}
# 32/16/8-bit masked formats (bit count, r, g, b, a) -> DXGI, as TwbDDS.GetDXGI reads them
_MASKED = {
    (32, 0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000): 28,
    (32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000): 87,
    (32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0): 88,
    (32, 0x3FF00000, 0x000FFC00, 0x000003FF, 0xC0000000): 24,
    (32, 0x0000FFFF, 0xFFFF0000, 0, 0): 35,
    (16, 0x7C00, 0x03E0, 0x001F, 0x8000): 86,
    (16, 0xF800, 0x07E0, 0x001F, 0): 85,
    (16, 0x0F00, 0x00F0, 0x000F, 0xF000): 115,
    (16, 0x00FF, 0, 0, 0xFF00): 49,
    (8, 0xFF, 0, 0, 0): 61,
}
_DDPF_ALPHA, _DDPF_FOURCC, _DDPF_RGB, _DDPF_LUMINANCE = 0x2, 0x4, 0x40, 0x20000
_CAPS2_CUBEMAP, _CAPS2_VOLUME = 0x200, 0x200000
_MISC_TEXTURECUBE = 0x4
_DIMENSION_TEXTURE2D = 3


@dataclass
class TextureHeader:
    width: int
    height: int
    mips: int
    dxgi: int
    cube: bool
    start: int  # where the mip levels start
    need: int  # bytes of mip levels the header promises (as stored in the file)
    convert24: bool  # 24-bit RGB, stored as 32-bit BGRX


def texture_header(head: bytes, file_size: int) -> TextureHeader | str:
    """What a texture archive record needs from a DDS file (its first 148 bytes and its size),
    or why an archive cannot hold it."""
    if len(head) < 128 or head[:4] != b'DDS ' or struct.unpack_from('<I', head, 4)[0] != 124:
        return 'not a DDS file'
    height, width, _pitch, depth, mips = struct.unpack_from('<5I', head, 12)
    pf_flags, fourcc = struct.unpack_from('<I4s', head, 80)
    bits, r, g, b, a = struct.unpack_from('<5I', head, 88)
    caps2 = struct.unpack_from('<I', head, 112)[0]
    start = 128
    cube = bool(caps2 & _CAPS2_CUBEMAP)
    convert24 = False
    if caps2 & _CAPS2_VOLUME:
        return 'a volume texture'
    if pf_flags & _DDPF_FOURCC and fourcc == b'DX10':
        if len(head) < 148:
            return 'DX10 header cut short'
        dxgi, dimension, misc, array = struct.unpack_from('<4I', head, 128)
        start = 148
        if dimension != _DIMENSION_TEXTURE2D or array > 1:
            return 'not a 2D texture'
        cube = bool(misc & _MISC_TEXTURECUBE)
    elif pf_flags & _DDPF_FOURCC:
        dxgi = _FOURCC.get(fourcc, 0)
    elif pf_flags & (_DDPF_RGB | _DDPF_LUMINANCE):
        if bits == 24 and (r, g, b) == (0xFF0000, 0x00FF00, 0x0000FF) and not a:
            # 24-bit RGB has no DXGI format: stored as 32-bit BGRX, as xEdit and Archive2 do
            dxgi, convert24 = B8G8R8X8_UNORM, True
        else:
            dxgi = _MASKED.get((bits, r, g, b, a), 0)
            if pf_flags & _DDPF_LUMINANCE and bits == 8 and r == 0xFF:
                dxgi = 61
    elif pf_flags & _DDPF_ALPHA and bits == 8:
        dxgi = 65
    else:
        dxgi = 0
    if not 0 < dxgi <= MAX_DXGI or not bits_per_pixel(dxgi):
        return f'a texture format an archive does not hold ({fourcc.decode("latin-1")!r}, {bits} bits)'
    if depth > 1 and not cube:
        return 'a volume texture'
    mips = max(mips, 1)
    if not (0 < width <= 0xFFFF and 0 < height <= 0xFFFF) or mips > 0xFF:
        return f'{width} x {height} with {mips} mip levels does not fit a texture record'
    faces = 6 if cube else 1
    if convert24:
        need = faces * sum(max(width >> i, 1) * max(height >> i, 1) * 3 for i in range(mips))
    else:
        need = faces * sum(mip_size(width, height, dxgi, i) for i in range(mips))
    if file_size - start < need:
        return 'shorter than its mip levels'
    return TextureHeader(width, height, mips, dxgi, cube, start, need, convert24)


def texture_info(data: bytes) -> TextureInfo | str:
    """``texture_header`` with the data the archive stores: everything after the header (24-bit
    RGB as 32-bit BGRX)."""
    h = texture_header(data[:148], len(data))
    if isinstance(h, str):
        return h
    body = memoryview(data)[h.start :]
    if h.convert24:
        rgb = bytes(body[: h.need])
        out = bytearray(h.need // 3 * 4)
        out[0::4], out[1::4], out[2::4] = rgb[0::3], rgb[1::3], rgb[2::3]
        out[3::4] = b'\xff' * (h.need // 3)
        body = memoryview(bytes(out))
    return TextureInfo(h.width, h.height, h.mips, h.dxgi, h.cube, body)


def read_texture_header(path: Path) -> TextureHeader | str:
    with open(path, 'rb') as f:
        head = f.read(148)
        size = os.fstat(f.fileno()).st_size
    return texture_header(head, size)


# ---- archives ----------------------------------------------------------------------------


def _name_fields(name: str) -> tuple[int, bytes, int]:
    """The record's name hash, extension and folder hash (of the name in lower case, as the game
    looks it up)."""
    directory, _, file_name = name.lower().rpartition('\\')
    stem, dot, ext = file_name.rpartition('.')
    if not dot:
        stem, ext = file_name, ''
    return ba2_hash(stem), ext.encode('ascii').ljust(4, b'\0'), ba2_hash(directory)


def archive_name_problem(name: str) -> str | None:
    """Why ``name`` (relative, backslashes) cannot go into an archive, or None."""
    try:
        name.encode('ascii')
    except UnicodeEncodeError:
        return 'a name with letters outside ASCII'
    ext = name.rpartition('\\')[2].rpartition('.')
    if len(ext[2]) > 4 and ext[1]:
        return 'an extension longer than 4 letters'
    if len(name.encode('ascii')) > 0xFFFF:
        return 'a name too long'
    return None


@dataclass
class _Entry:
    name: str  # normalised (lower case, backslashes)
    offset: int
    packed: int  # 0: stored as is
    size: int
    crc: int
    texture: TextureInfo | None = None


def _compress(raw) -> tuple[bytes | None, int]:
    """(zlib stream, or None when it is not smaller, so the entry is stored as is; CRC-32)."""
    crc = zlib.crc32(raw)
    packed = zlib.compress(raw, 6)
    return (packed if len(packed) < len(raw) else None), crc


class ArchiveWriter:
    """Writes a version 1 BA2 (GNRL or DX10) of the files given, each one compressed chunk.

    ``items`` are (archive name, file path); the files are read (a DX10 archive's as DDS files)
    and compressed on threads, in order, and written as they come. The archive is built as
    ``<path>.tmp`` and moved into place when complete and read back."""

    def __init__(self, path: Path, kind: str):
        if kind not in ('GNRL', 'DX10'):
            raise ValueError(kind)
        self.path = Path(path)
        self.kind = kind
        self.entries: list[_Entry] = []

    def write(self, items: list[tuple[str, Path]], progress=None, threads: int | None = None) -> int:
        """Write the archive; returns its size. ``progress(done_bytes)`` after every file (bytes
        of the files read)."""
        rec = DX10_RECORD if self.kind == 'DX10' else GNRL_RECORD
        # (the names keep their case; their hashes are of the lower case)
        names = [n.replace('/', '\\').lstrip('\\') for n, _p in items]
        items = [(n, pth, self.kind == 'DX10') for n, pth in items]
        if len({norm(n) for n in names}) != len(names):
            raise PackError(f'{self.path.name}: two files with the same name')
        tmp = self.path.with_name(self.path.name + '.tmp')
        threads = threads or min(16, os.cpu_count() or 1)
        done = 0

        def job(item):
            _name, src, is_texture = item
            raw = Path(src).read_bytes()
            meta = None
            if is_texture:
                info = texture_info(raw)
                if isinstance(info, str):  # (the file changed since it was planned)
                    raise PackError(f'{src}: {info}')
                raw = info.data
                meta = TextureInfo(info.width, info.height, info.mips, info.dxgi, info.cube, b'')
            packed, crc = _compress(raw)
            return raw, packed, crc, meta

        with open(tmp, 'w+b') as f, ThreadPoolExecutor(max_workers=threads) as pool:
            f.write(b'\0' * (HEADER + rec * len(items)))
            pending: deque = deque()
            ahead = 0
            it = iter(zip(names, items))

            def submit():
                nonlocal ahead
                for name, item in it:
                    size = Path(item[1]).stat().st_size
                    pending.append((name, item, size, pool.submit(job, item)))
                    ahead += size
                    if ahead >= _AHEAD_BYTES or len(pending) >= 2 * threads:
                        return

            submit()
            while pending:
                name, item, size, fut = pending.popleft()
                raw, packed, crc, meta = fut.result()
                ahead -= size
                submit()
                off = f.tell()
                f.write(packed if packed is not None else raw)
                self.entries.append(_Entry(name, off, len(packed) if packed is not None else 0, len(raw), crc, meta))
                del raw, packed
                done += size
                if progress:
                    progress(done)
            table = f.tell()
            for e in self.entries:
                b = e.name.encode('ascii')
                f.write(struct.pack('<H', len(b)) + b)
            end = f.tell()
            f.seek(0)
            f.write(struct.pack('<4sI4sIq', b'BTDX', 1, self.kind.encode(), len(self.entries), table))
            for e in self.entries:
                f.write(self._record(e))
        os.replace(tmp, self.path)
        return end

    def _record(self, e: _Entry) -> bytes:
        name_hash, ext, dir_hash = _name_fields(e.name)
        if self.kind == 'GNRL':
            return struct.pack(
                '<I4sIBBHqIII',
                name_hash,
                ext,
                dir_hash,
                0,
                1,
                GNRL_CHUNK_HEADER,
                e.offset,
                e.packed,
                e.size,
                RECORD_SENTINEL,
            )
        t = e.texture
        assert t is not None
        return struct.pack(
            '<I4sIBBHHHBBBBqIIHHI',
            name_hash,
            ext,
            dir_hash,
            0,
            1,
            DX10_CHUNK_HEADER,
            t.height,
            t.width,
            t.mips,
            t.dxgi,
            CUBEMAP_FLAG if t.cube else 0,
            TILE_MODE_PC,
            e.offset,
            e.packed,
            e.size,
            0,
            t.mips - 1,
            RECORD_SENTINEL,
        )

    def verify(self, progress=None) -> None:
        """Read the archive back: its header, every record and name, and every entry's data."""
        rec = DX10_RECORD if self.kind == 'DX10' else GNRL_RECORD
        done = 0
        with open(self.path, 'rb') as f:
            magic, version, kind, count, table = struct.unpack('<4sI4sIq', f.read(HEADER))
            if (magic, version, kind, count) != (b'BTDX', 1, self.kind.encode(), len(self.entries)):
                raise PackError(f'{self.path.name}: the header did not read back')
            records = f.read(rec * count)
            f.seek(table)
            for i, e in enumerate(self.entries):
                if records[rec * i : rec * (i + 1)] != self._record(e):
                    raise PackError(f'{self.path.name}: the record of {e.name} did not read back')
                (n,) = struct.unpack('<H', f.read(2))
                if f.read(n) != e.name.encode('ascii'):
                    raise PackError(f'{self.path.name}: the name of {e.name} did not read back')
            for e in self.entries:
                f.seek(e.offset)
                blob = f.read(e.packed or e.size)
                data = zlib.decompress(blob) if e.packed else blob
                if len(data) != e.size or zlib.crc32(data) != e.crc:
                    raise PackError(f'{self.path.name}: {e.name} did not read back')
                done += e.size
                if progress:
                    progress(done)


# ---- the plugin --------------------------------------------------------------------------

ESL_FLAG = 0x200
HEDR_VERSION = 0.95  # read by every Fallout 4 version (VR too, which ignores the ESL flag)
FORM_VERSION = 131
FIRST_OBJECT_ID = 0x800


def plugin_bytes(description: str = '') -> bytes:
    """An ESL-flagged plugin with no records: only its TES4 header (no masters needed)."""

    def sub(sig: bytes, payload: bytes) -> bytes:
        return sig + struct.pack('<H', len(payload)) + payload

    body = sub(b'HEDR', struct.pack('<fiI', HEDR_VERSION, 0, FIRST_OBJECT_ID)) + sub(b'CNAM', b'FO4GrassLODGen\0')
    if description:
        body += sub(b'SNAM', description.encode('ascii', 'replace')[:500] + b'\0')
    return b'TES4' + struct.pack('<IIIIHH', len(body), ESL_FLAG, 0, 0, FORM_VERSION, 0) + body


# ---- packing -----------------------------------------------------------------------------


@dataclass
class Plan:
    main: list[tuple[str, Path]] = field(default_factory=list)
    textures: list[tuple[str, Path]] = field(default_factory=list)
    loose: list[tuple[str, Path, str]] = field(default_factory=list)  # (name, file, why)
    grass: list[tuple[str, Path]] = field(default_factory=list)
    grass_from: Path | None = None


def _rel(root: Path, p: Path) -> str:
    return str(p.relative_to(root)).replace('/', '\\')


def plan(runtime: Path, grass_dir: Path | None = None) -> Plan:
    """What goes where. ``Runtime\\Grass`` is the grass cache when it has any ``.gid``; else
    ``grass_dir`` (the cache the build read or generated)."""
    runtime = Path(runtime)
    out = Plan()
    if not runtime.is_dir():
        raise PackError(f'{runtime} does not exist: build the LOD first.')
    for dirpath, dirnames, filenames in os.walk(runtime):
        d = Path(dirpath)
        dirnames.sort()
        if d == runtime:
            dirnames[:] = [x for x in dirnames if x.lower() != 'grass']
        for fn in sorted(filenames):
            p = d / fn
            name = _rel(runtime, p)
            if fn.lower().endswith('.tmp'):
                continue
            if '\\' not in name:
                out.loose.append((name, p, 'not in a folder'))
                continue
            why = archive_name_problem(name)
            if why:
                out.loose.append((name, p, why))
            elif name.lower().startswith('textures\\') and fn.lower().endswith('.dds'):
                out.textures.append((name, p))
            else:
                out.main.append((name, p))
    if not any(n.lower().startswith('meshes\\terrain\\') and n.lower().endswith('.bto') for n, _p in out.main):
        raise PackError(
            f'No object LOD in {runtime}: run xLODGen into it first (meshes\\terrain\\<worldspace>\\objects\\*.bto).'
        )
    for src in (runtime / 'Grass', Path(grass_dir) if grass_dir else None):
        if src is None or not src.is_dir():
            continue
        files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == '.gid')
        if files:
            out.grass = [(f'Grass\\{p.name}', p) for p in files]
            out.grass_from = src
            break
    return out


@dataclass
class PackResult:
    lods_zip: Path
    grass_zip: Path | None
    grass_from: Path | None
    main_files: int
    texture_files: int
    loose: list[tuple[str, str]]
    main_bytes: int
    textures_bytes: int
    lods_zip_bytes: int
    grass_zip_bytes: int
    removed_options: list[Path]
    warnings: list[str]
    seconds: float


def _zip_add(z: zipfile.ZipFile, src: Path, arcname: str, compress: bool, progress=None) -> None:
    info = zipfile.ZipInfo.from_file(src, arcname.replace('\\', '/'))
    info.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    step = 4 << 20
    with open(src, 'rb') as f, z.open(info, 'w', force_zip64=info.file_size > 0x7FFFFFFF) as w:
        while True:
            buf = f.read(step)
            if not buf:
                break
            w.write(buf)
            if progress:
                progress(len(buf))


def pack(
    output: Path,
    grass_dir: Path | None = None,
    xlodgen: str | Path | None = None,
    plugin: str = PLUGIN,
    progress=None,
    log=None,
) -> PackResult:
    """Clean up (the grass options files in xLODGen, when ``xlodgen`` is given) and pack
    ``output\\Runtime`` into ``output\\Packed``. ``progress(percent, message)``, ``log(line)``."""
    t0 = time.perf_counter()
    output = Path(output)
    runtime = output / 'Runtime'
    say = log or (lambda _line: None)
    tell = progress or (lambda _p, _m: None)
    if not plugin.lower().endswith(('.esp', '.esl')) or '\\' in plugin or '/' in plugin:
        raise PackError(f'{plugin}: the plugin must be a file name ending in .esp or .esl.')
    removed: list[Path] = []
    if xlodgen:
        from .postbuild import remove_xlodgen_options

        removed = remove_xlodgen_options(xlodgen)
        say(
            'Clean-up: removed ' + ', '.join(str(p) for p in removed)
            if removed
            else 'Clean-up: no grass options file is installed in xLODGen.'
        )
    else:
        say('Clean-up: no xLODGen chosen, so no options file removed.')
    tell(0.0, 'Reading Output\\Runtime')
    p = plan(runtime, grass_dir)
    warnings: list[str] = []
    textures_list: list[tuple[str, Path]] = []
    for name, path in p.textures:
        head = read_texture_header(path)
        if isinstance(head, str):
            p.loose.append((name, path, head))
        else:
            textures_list.append((name, path))
    for name, _path, why in p.loose:
        say(f'Kept loose: {name} ({why})')
    stem = plugin[:-4]
    staging = output / '_staging' / 'Pack'
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    packed_dir = output / PACKED
    packed_dir.mkdir(parents=True, exist_ok=True)
    main_bytes_in = sum(pth.stat().st_size for _n, pth in p.main)
    tex_bytes_in = sum(pth.stat().st_size for _n, pth in textures_list)
    grass_bytes = sum(pth.stat().st_size for _n, pth in p.grass)
    # progress weights: compressing 1 per byte, reading back 0.25, the LOD zip 0.15, the grass zip 1
    total = (main_bytes_in + tex_bytes_in) * 1.4 + grass_bytes + 1
    state = {'base': 0.0}

    def stage(weight: float, message: str):
        def cb(done: float):
            tell(min(99.0, 100.0 * (state['base'] + done * weight) / total), message)

        return cb

    def finish_stage(bytes_in: int, weight: float):
        state['base'] += bytes_in * weight

    main_path = staging / f'{stem} - Main.ba2'
    tex_path = staging / f'{stem} - Textures.ba2'
    sizes = {}
    for kind, path, items, n_in, label in (
        ('GNRL', main_path, p.main, main_bytes_in, 'meshes and other files'),
        ('DX10', tex_path, textures_list, tex_bytes_in, 'textures'),
    ):
        if not items:
            continue
        w = ArchiveWriter(path, kind)
        sizes[path.name] = w.write(items, stage(1.0, f'Packing {path.name} ({len(items)} {label})'))
        finish_stage(n_in, 1.0)
        say(f'{path.name}: {len(items)} files, {sizes[path.name] / 1048576:.1f} MB')
        w.verify(stage(0.25, f'Reading back {path.name}'))
        finish_stage(n_in, 0.25)
        if sizes[path.name] > ARCHIVE_WARN_BYTES:
            warnings.append(
                f'{path.name} is {sizes[path.name] / 1073741824:.1f} GB: archives above 4 GB may not load in the game.'
            )
    esp = staging / plugin
    esp.write_bytes(plugin_bytes(f'Grass LOD and object LOD archives, packed by FO4GrassLODGen {__version__}'))
    lods = packed_dir / LODS_ZIP
    tmp = lods.with_name(lods.name + '.tmp')
    zip_cb = stage(0.15, f'Writing {LODS_ZIP}')
    zdone = [0]

    def zstep(n):
        zdone[0] += n
        zip_cb(zdone[0] * (main_bytes_in + tex_bytes_in) / max(1, sum(sizes.values())))

    with zipfile.ZipFile(tmp, 'w', allowZip64=True) as z:
        _zip_add(z, esp, plugin, True)
        for name in (main_path.name, tex_path.name):
            if name in sizes:
                _zip_add(z, staging / name, name, False, zstep)
        for name, path, _why in p.loose:
            _zip_add(z, path, name, True)
    os.replace(tmp, lods)
    finish_stage(main_bytes_in + tex_bytes_in, 0.15)
    grass_zip = None
    grass_zip_bytes = 0
    if p.grass:
        grass_zip = packed_dir / GRASS_ZIP
        tmp = grass_zip.with_name(grass_zip.name + '.tmp')
        cb = stage(1.0, f'Writing {GRASS_ZIP} ({len(p.grass)} files)')
        gdone = [0]

        def gstep(n):
            gdone[0] += n
            cb(gdone[0])

        with zipfile.ZipFile(tmp, 'w', allowZip64=True, compresslevel=6) as z:
            for name, path in p.grass:
                _zip_add(z, path, name, True, gstep)
        os.replace(tmp, grass_zip)
        grass_zip_bytes = grass_zip.stat().st_size
        say(f'{GRASS_ZIP}: {len(p.grass)} grass cache files from {p.grass_from}')
    else:
        stale = packed_dir / GRASS_ZIP
        if stale.exists():
            stale.unlink()
        warnings.append(
            'No grass cache found (Output\\Runtime\\Grass or the grass cache folder): Grass Cache.zip not written.'
        )
    shutil.rmtree(staging, ignore_errors=True)
    for line in warnings:
        say('Warning: ' + line)
    return PackResult(
        lods,
        grass_zip,
        p.grass_from,
        len(p.main),
        len(textures_list),
        [(n, why) for n, _p, why in p.loose],
        sizes.get(main_path.name, 0),
        sizes.get(tex_path.name, 0),
        lods.stat().st_size,
        grass_zip_bytes,
        removed,
        warnings,
        time.perf_counter() - t0,
    )


def _mb(n: int) -> str:
    return f'{n / 1048576:.1f} MB'


def main(argv=None) -> int:
    from .cli import _emit_json_progress

    ap = argparse.ArgumentParser(
        prog='python -m fo4grasslod.pack',
        description='Clean up and pack: Output\\Runtime as LODs.zip (plugin and archives) and Grass Cache.zip',
    )
    ap.add_argument('--output', default='Output', help='the build\'s Output folder (default: Output)')
    ap.add_argument('--grass', default=None, help='grass cache folder when Output\\Runtime\\Grass has none')
    ap.add_argument('--xlodgen', default=None, help='xLODGen executable: its grass options files are removed')
    ap.add_argument('--plugin', default=PLUGIN, help=f'plugin file name (default {PLUGIN})')
    ap.add_argument('--json-progress', action='store_true', help='progress as JSON lines (for the WebUI)')
    a = ap.parse_args(argv)
    last = [0.0]

    def progress(percent, message):
        if a.json_progress:
            _emit_json_progress('pack', percent, message)
        elif percent - last[0] >= 5 or percent < last[0]:
            print(f'{percent:5.1f}%  {message}', flush=True)
            last[0] = percent

    try:
        r = pack(
            Path(a.output),
            Path(a.grass) if a.grass else None,
            a.xlodgen,
            a.plugin,
            progress,
            lambda s: print(s, flush=True),
        )
    except (PackError, OSError, ValueError) as e:
        print(f'Packing failed: {e}', flush=True)
        if a.json_progress:
            _emit_json_progress('error', 0, f'Packing failed: {e}')
        return 1
    done = f'Packed {r.lods_zip.name} ({_mb(r.lods_zip_bytes)})'
    if r.grass_zip:
        done += f' and {r.grass_zip.name} ({_mb(r.grass_zip_bytes)})'
    done += f' in {r.lods_zip.parent}'
    if r.warnings:
        done += f'; {len(r.warnings)} warning(s), see the log'
    print(f'{done} ({r.seconds:.1f} s)', flush=True)
    if a.json_progress:
        _emit_json_progress('complete', 100, done)
    return 0


if __name__ == '__main__':
    sys.exit(main())
