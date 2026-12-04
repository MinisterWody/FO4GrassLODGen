"""Optional texconv.exe (DirectXTex) block compression.

Default behaviour is unchanged: the built-in Pillow encoders are used and nothing
here runs.  When a texconv path is configured (WebUI checkbox or --texconv), the
mip chain is still produced by this tool (so the coverage-preserving alpha mips
are kept exactly as they are); only the final block compression of each mip level
is delegated to texconv:

    diffuse  -> BC7_UNORM, ``-bc q`` (the "BC7 Quick" mode xLODGen uses)
    _n / _s  -> BC5_UNORM

Every mip level is handed to texconv as its own single-level uncompressed DDS
(``-m 1``), and the compressed payload is read back and stitched into one file with
a header written by dds.py.  That way texconv never regenerates or reorders mips.
"""

from __future__ import annotations
import os
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
import numpy as np

_LOCK = threading.Lock()
_PATH: str | None = None
_QUALITY = 'q'  # texconv -bc flags: d=dithered, u=uniform, q=quick, x=max
_TIMEOUT = 600  # seconds for a job of up to 16 million texels
_TIMEOUT_PER_MEGATEXEL = 15  # more for each million texels beyond that (a 16384 atlas: about 1.5 hours)
# CPU threads of each texconv run; None: texconv's own choice (every core). Worker processes set
# 1: one texconv per worker runs at a time, and each would otherwise start a thread
# per core for its CPU formats (BC5), all of them at once.
_THREADS: int | None = None


def set_threads(n: int | None) -> None:
    global _THREADS
    _THREADS = None if n is None else max(1, int(n))


def timeout_for(texels: int) -> int:
    """Seconds texconv may take for a job of ``texels`` texels (all levels of all its textures).

    BC7 on the CPU is slow; a fixed limit would stop a very large atlas at the last step of a
    build. The limit only exists to end a texconv that hangs."""
    return int(_TIMEOUT + _TIMEOUT_PER_MEGATEXEL * max(0.0, texels / 1e6 - 16.0))


class TexconvError(RuntimeError):
    pass


def configure(path: str | os.PathLike | None, quality: str = 'q') -> None:
    """Enable (path given) or disable (None/'') texconv compression."""
    global _PATH, _QUALITY
    with _LOCK:
        if not path:
            _PATH = None
            return
        p = Path(str(path)).expanduser()
        if not p.is_file():
            raise TexconvError(f'texconv executable not found: {p}')
        if quality not in ('d', 'u', 'q', 'x'):
            raise TexconvError(f'unsupported BC7 mode: {quality}')
        _PATH = str(p.resolve())
        _QUALITY = quality


def active() -> bool:
    return _PATH is not None


def state() -> tuple[str | None, str]:
    """(path, BC7 mode) as given to :func:`configure`, for worker processes."""
    return _PATH, _QUALITY


def path() -> str | None:
    return _PATH


def self_test(exe: str | os.PathLike) -> str:
    """Compress a tiny image with the given texconv to prove it runs here.

    Returns a short description, raises TexconvError otherwise.
    """
    old = (_PATH, _QUALITY)
    try:
        configure(exe)
        img = np.zeros((8, 8, 4), np.uint8)
        img[..., 0] = np.arange(8, dtype=np.uint8)[None, :] * 30
        img[..., 3] = 255
        out = encode_levels([img], 'bc7')
        if len(out[0]) != 2 * 2 * 16:
            raise TexconvError(f'unexpected BC7 payload size {len(out[0])}')
        out = encode_levels([img], 'bc5')
        if len(out[0]) != 2 * 2 * 16:
            raise TexconvError(f'unexpected BC5 payload size {len(out[0])}')
        return 'texconv OK (BC7 + BC5)'
    finally:
        configure(old[0], old[1]) if old[0] else configure(None)


def rgba(img: np.ndarray) -> np.ndarray:
    """The texels texconv is given for an image of 2, 3 or 4 channels (R8G8B8A8)."""
    a = np.ascontiguousarray(img, dtype=np.uint8)
    h, w, c = a.shape
    if c == 3:
        out = np.empty((h, w, 4), np.uint8)
        out[..., :3] = a
        out[..., 3] = 255
        return out
    if c == 2:
        out = np.zeros((h, w, 4), np.uint8)
        out[..., :2] = a
        out[..., 3] = 255
        return out
    if c != 4:
        raise ValueError(a.shape)
    return a


def _raw_dds(img: np.ndarray) -> bytes:
    """Uncompressed R8G8B8A8 single-level DDS (legacy header)."""
    a = rgba(img)
    h, w, _c = a.shape
    DDSD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8  # caps,height,width,pixelformat,pitch
    DDPF_ALPHAPIXELS, DDPF_RGB = 0x1, 0x40
    hdr = (
        b'DDS '
        + struct.pack('<7I', 124, DDSD, h, w, w * 4, 0, 1)
        + struct.pack('<11I', *([0] * 11))
        + struct.pack('<8I', 32, DDPF_RGB | DDPF_ALPHAPIXELS, 0, 32, 0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000)
        + struct.pack('<5I', 0x1000, 0, 0, 0, 0)
    )
    assert len(hdr) == 128
    return hdr + a.tobytes()


def _payload_of(blob: bytes, w: int, h: int, fmt: str) -> bytes:
    if blob[:4] != b'DDS ':
        raise TexconvError('texconv output is not a DDS file')
    off = 128
    fourcc = blob[84:88]
    if fourcc == b'DX10':
        dxgi = struct.unpack_from('<I', blob, 128)[0]
        want = 98 if fmt == 'bc7' else 83  # BC7_UNORM / BC5_UNORM
        if dxgi != want:
            raise TexconvError(f'texconv wrote DXGI format {dxgi}, expected {want}')
        off = 148
    else:
        want = (b'BC5U', b'ATI2') if fmt == 'bc5' else ()
        if fourcc not in want:
            raise TexconvError(f'texconv wrote legacy FourCC {fourcc!r}, expected {want or "DX10/BC7"}')
    mips = struct.unpack_from('<I', blob, 28)[0]
    if mips not in (0, 1):
        raise TexconvError(f'texconv wrote {mips} mip levels for a single-level input')
    expected = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    payload = blob[off:]
    if len(payload) != expected:
        raise TexconvError(f'texconv payload {len(payload)} bytes, expected {expected} for {w}x{h}')
    return payload


def encode_levels(levels: list[np.ndarray], fmt: str) -> list[bytes]:
    """Compress each mip level of one texture with texconv. fmt is 'bc7' or 'bc5'."""
    return encode_textures([levels], fmt)[0]


def encode_textures(textures: list[list[np.ndarray]], fmt: str) -> list[list[bytes]]:
    """Compress the mip levels of several textures in ONE texconv run.

    texconv takes many input files per call, so a model's textures of one format need
    one process start (and, for BC7, one DirectCompute device) instead of one each.
    Returns the payloads per texture, per level, in the order given.
    """
    if _PATH is None:
        raise TexconvError('texconv is not configured')
    if fmt not in ('bc7', 'bc5'):
        raise ValueError(fmt)
    if not textures:
        return []
    with tempfile.TemporaryDirectory(prefix='fo4grass_texconv_') as td:
        src = Path(td) / 'in'
        dst = Path(td) / 'out'
        src.mkdir()
        dst.mkdir()
        jobs = []
        texels = sum(int(lv.shape[0]) * int(lv.shape[1]) for levels in textures for lv in levels)
        for t, levels in enumerate(textures):
            for i, lv in enumerate(levels):
                n = f't{t:03d}_mip{i:02d}.dds'
                # Tiny/odd mips: pad to whole 4x4 blocks by edge replication, which is
                # exactly what a block holds on the GPU. Avoids texconv rejecting <4px input.
                h0, w0 = lv.shape[:2]
                ph, pw = (-h0) % 4, (-w0) % 4
                if ph or pw:
                    lv = np.pad(lv, ((0, ph), (0, pw), (0, 0)), mode='edge')
                (src / n).write_bytes(_raw_dds(lv))
                jobs.append((t, n, h0, w0))
        cmd = [_PATH, '-nologo', '-y', '-ft', 'dds', '-m', '1', '-f', 'BC7_UNORM' if fmt == 'bc7' else 'BC5_UNORM']
        if fmt == 'bc7':
            cmd += ['-bc', _QUALITY]
        cmd += ['-o', str(dst)] + [n for _t, n, _h, _w in jobs]
        kw = {}
        if sys.platform == 'win32':
            kw['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        if _THREADS is not None:
            kw['env'] = {**os.environ, 'OMP_NUM_THREADS': str(_THREADS)}
        try:
            cp = subprocess.run(
                cmd, cwd=str(src), capture_output=True, text=True, errors='replace', timeout=timeout_for(texels), **kw
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TexconvError(f'could not run texconv: {exc}') from exc
        if cp.returncode != 0:
            tail = (cp.stdout + cp.stderr).strip()[-600:]
            raise TexconvError(f'texconv exited {cp.returncode}: {tail}')
        out: list[list[bytes]] = [[] for _ in textures]
        for t, n, h, w in jobs:
            f = dst / n
            if not f.is_file():
                tail = (cp.stdout + cp.stderr).strip()[-600:]
                raise TexconvError(f'texconv produced no output for {n}: {tail}')
            out[t].append(_payload_of(f.read_bytes(), w + (-w) % 4, h + (-h) % 4, fmt))
        return out
