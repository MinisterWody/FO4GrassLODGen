"""Reusing blocks texconv has already compressed in this build.

texconv compresses each 4 x 4 block on its own. DirectXTex's BC7 compute shaders (BC7Encode.hlsl,
texconv's BC7 on the GPU) give every block its own threads and its own slots of shared memory, and
their only other inputs are the batch's first block and constants that are the same for every
block; its CPU codecs (BC5, and BC7 without DirectCompute) call one encoder per block. So the
bytes of a block depend on its 16 texels alone, wherever it sits in whichever image.

The atlas's base level is the models' own base levels side by side, and texconv compressed each
of those into the model's own file earlier in the build. Those blocks are read back from the
files. Only the blocks whose texels differ from what a file was made from, and the room between
the textures, go to texconv: each distinct block once, side by side in one strip image. When the
BC7 check erases texels of the atlas, the atlas is compressed again the same way: the blocks of
the textures erased in, and the levels past those assembled texture by texture, go to texconv,
and every other block keeps the bytes of the atlas's file (atlas._kept_blocks).

Rust code setting: 'check' compresses the whole texture as before, the strips in the same run,
and compares; 'on' compresses the strips only, with a few of the reused blocks in them again: when
texconv gives other bytes for any of those, the texture is compressed whole after all; 'off'
reuses nothing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

from . import texconv as _texconv

STRIP_BLOCKS = 4096  # blocks in a strip's row: 16384 texels, Direct3D 11's widest texture
SAMPLES = 8  # reused blocks of every model file compressed again in 'on' mode, to confirm them
SAMPLE_ROWS = 4  # block rows of a model texture the samples are chosen from
SAMPLE_CANDIDATES = 4096  # unchanged blocks of a texture written again the samples are chosen from


@dataclass
class Reuse:
    """Known compressed bytes of some blocks of a level."""

    known: np.ndarray  # (H/4, W/4) bool
    blocks: np.ndarray  # (H/4, W/4, 16) uint8: the bytes, where known
    samples: np.ndarray  # (k, 2) block rows and columns of known blocks to compress again


@dataclass
class Plan:
    """What goes to texconv for a level with a Reuse: the strip and where its blocks go."""

    unknown: np.ndarray  # flat block indices of the level that are not known
    inverse: np.ndarray  # strip block of each of them
    distinct: int  # strip blocks for them (the samples follow)
    image: np.ndarray  # the strip (RGBA)


def block_view(level: np.ndarray) -> np.ndarray:
    """(H/4, W/4, 4, 4, C) view of an image whose sides are multiples of 4."""
    h, w, c = level.shape[0], level.shape[1], level.shape[2]
    return level.reshape(h // 4, 4, w // 4, 4, c).swapaxes(1, 2)


def same_blocks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(H/4, W/4) bool: whether the blocks of two images of one size hold the same texels."""
    return (block_view(np.asarray(a)) == block_view(np.asarray(b))).all(axis=(2, 3, 4))


def _texels(blocks: np.ndarray) -> np.ndarray:
    """(n, 64): (n, 4, 4, C) blocks as texconv is given them (R8G8B8A8, texconv.rgba)."""
    n, c = blocks.shape[0], blocks.shape[-1]
    return _texconv.rgba(np.ascontiguousarray(blocks).reshape(n * 4, 4, c)).reshape(n, 64)


# Odd multipliers of the eight 64-bit words of a block, for its key in _distinct.
_KEY = np.array(
    [
        0x9E3779B97F4A7C15,
        0xC2B2AE3D27D4EB4F,
        0x165667B19E3779F9,
        0xD6E8FEB86659FD93,
        0xFF51AFD7ED558CCD,
        0xC4CEB9FE1A85EC53,
        0x94D049BB133111EB,
        0xBF58476D1CE4E5B9,
    ],
    np.uint64,
)


def _distinct(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the distinct rows, which of them each row is) of an (n, 64) uint8 array. Blocks of zeros
    (the room between textures) are found first, then the blocks of one colour that
    the first such block has (the room of a normal map, its flat direction); the rest by a key,
    every match then compared in full (two different blocks with one key: those are all kept)."""
    n = len(rows)
    if n < 2:
        return rows, np.arange(n)
    rows = np.ascontiguousarray(rows)
    words = rows.view(np.uint64)  # (n, 8)
    filled = words.any(axis=1)
    inverse = np.zeros(n, np.intp)  # (the zero block, when there is one, comes first)
    parts = [] if filled.all() else [np.zeros((1, 64), np.uint8)]
    at = np.flatnonzero(filled)
    if len(at):
        texels = rows[at].view(np.uint32)  # (m, 16)
        flat = (texels == texels[:, :1]).all(axis=1)
        if flat.any():
            colour = texels[np.argmax(flat), 0]
            fill = flat & (texels[:, 0] == colour)
            inverse[at[fill]] = len(parts)
            parts.append(rows[at[np.argmax(fill)]][None])
            at = at[~fill]
    if len(at):
        rest = rows[at]
        key = (words[at] * _KEY).sum(axis=1, dtype=np.uint64)
        _keys, first, which = np.unique(key, return_index=True, return_inverse=True)
        which = which.reshape(-1)
        if not (rest[first[which]] == rest).all():
            first, which = np.arange(len(at)), np.arange(len(at))
        inverse[at] = which + len(parts)
        parts.append(rest[first])
    return np.concatenate(parts), inverse


def strip_image(rows: np.ndarray) -> np.ndarray:
    """(n, 64) blocks of RGBA texels as one image at most STRIP_BLOCKS blocks wide, row by row, as
    narrow as that many rows allow (fewer than one row of zero blocks after the last)."""
    n = len(rows)
    lines = max(1, -(-n // STRIP_BLOCKS))
    cols = max(1, -(-n // lines))
    full = np.zeros((lines * cols, 64), np.uint8)
    full[:n] = rows
    return full.reshape(lines, cols, 4, 4, 4).swapaxes(1, 2).reshape(lines * 4, cols * 4, 4)


def _gather(level: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(n, 64): the blocks at block rows ``r`` and columns ``c`` of a level, as texconv is given them."""
    level = np.ascontiguousarray(level, np.uint8)
    h, w, ch = level.shape
    if ch == 4:
        # (a texel as one 32-bit word: the same bytes, gathered faster)
        words = level.view(np.uint32).reshape(h // 4, 4, w // 4, 4).swapaxes(1, 2)
        return np.ascontiguousarray(words[r, c]).reshape(len(r), 16).view(np.uint8)
    return _texels(block_view(level)[r, c])


def plan(level: np.ndarray, reuse: Reuse) -> Plan:
    """The strip for a level: its unknown blocks, each distinct one once, then the samples."""
    w4 = level.shape[1] // 4
    unknown = np.flatnonzero(~reuse.known.ravel())
    r, c = np.divmod(unknown, w4)
    rows, inverse = _distinct(_gather(level, r, c))
    sr, sc = reuse.samples[:, 0], reuse.samples[:, 1]
    strip = np.concatenate([rows, _gather(level, sr, sc)])
    return Plan(unknown, inverse, len(rows), strip_image(strip))


def assemble(reuse: Reuse, p: Plan, payload: bytes) -> tuple[bytes, bool]:
    """A level's compressed bytes from the reused blocks and the strip's, and whether texconv gave
    the samples the bytes that are reused for them."""
    got = np.frombuffer(payload, np.uint8).reshape(-1, 16)
    out = reuse.blocks.reshape(-1, 16).copy()
    out[p.unknown] = got[: p.distinct][p.inverse]
    sr, sc = reuse.samples[:, 0], reuse.samples[:, 1]
    confirmed = bool((got[p.distinct : p.distinct + len(sr)] == reuse.blocks[sr, sc]).all())
    return out.tobytes(), confirmed


def where_different(a: bytes, b: bytes, reuse: Reuse) -> str:
    """Where two levels' bytes first differ, for the parity report."""
    x = np.frombuffer(a, np.uint8).reshape(-1, 16)
    y = np.frombuffer(b, np.uint8).reshape(-1, 16)
    if x.shape != y.shape:
        return f'sizes {len(a)} and {len(b)}'
    bad = np.flatnonzero((x != y).any(axis=1))
    if not len(bad):
        return ''
    w4 = reuse.known.shape[1]
    r, c = divmod(int(bad[0]), w4)
    kind = 'reused' if reuse.known[r, c] else 'strip'
    return f'{len(bad)} blocks differ; the first at block row {r}, column {c} ({kind})'


def pick_samples(region: np.ndarray, ok: np.ndarray, r0: int, c0: int, k: int = SAMPLES) -> list:
    """Up to ``k`` known blocks of a part of a level (a model texture's, or a band of lines) to
    compress again: those with the widest spread of texel values in a few evenly spaced block rows
    (block rows and columns of the level)."""
    view = block_view(np.ascontiguousarray(region, np.uint8))
    h4 = view.shape[0]
    rows = sorted({int(i) for i in np.linspace(0, h4 - 1, min(SAMPLE_ROWS, h4))})
    part = view[rows].astype(np.int16)  # (len(rows), w4, 4, 4, C)
    score = (part.max(axis=(2, 3)) - part.min(axis=(2, 3))).sum(axis=-1)
    score = np.where(ok[rows], score, -1).ravel()
    order = np.argsort(-score, kind='stable')[:k]
    order = order[score[order] >= 0]
    w4 = view.shape[1]
    return [(rows[i // w4] + r0, i % w4 + c0) for i in order.tolist()]


# ----------------------------------------------------------------------------- a texture's levels
def chain_texels(mips: list) -> np.ndarray:
    """(n, 64): every block of every level as texconv is given it (each level padded to whole
    blocks by edge replication, as texconv.encode_textures pads it), level after level."""
    out = []
    for lv in mips:
        lv = np.asarray(lv, np.uint8)
        ph, pw = (-lv.shape[0]) % 4, (-lv.shape[1]) % 4
        if ph or pw:
            lv = np.pad(lv, ((0, ph), (0, pw), (0, 0)), mode='edge')
        view = block_view(lv)
        out.append(_texels(view.reshape(-1, 4, 4, lv.shape[2])))
    return np.concatenate(out) if out else np.zeros((0, 64), np.uint8)


# The probe: a level of every texture compressed as texconv was given it before, and compared
# with the bytes put together for it ('on'): the largest level of at most this many blocks.
PROBE_BLOCKS = 256


@dataclass
class Chain:
    """What texconv is given for a texture's levels: every distinct block once, in a
    strip, except those whose bytes are known from the round before (the BC7 check writes a
    texture again), and one small level as it is (the probe)."""

    sizes: list  # blocks per level
    previous: np.ndarray | None  # (n, 16) the bytes of every block last time, or None
    unknown: np.ndarray  # blocks whose bytes come from the strip
    inverse: np.ndarray
    distinct: int
    samples: np.ndarray  # unchanged blocks compressed again, to confirm them (with ``previous``)
    probe: int  # the level given to texconv as it is
    image: np.ndarray  # the strip

    @property
    def reused(self) -> int:
        """Blocks texconv is not given: repeats, and those of the round before."""
        return sum(self.sizes) - self.distinct


def _probe_level(sizes: list) -> int:
    fit = [i for i, n in enumerate(sizes) if n <= PROBE_BLOCKS]
    return max(fit, key=lambda i: sizes[i]) if fit else len(sizes) - 1


def chain(mips: list, previous_mips: list | None = None, previous_payloads: list | None = None, k: int = SAMPLES):
    """The Chain of a texture's levels; ``previous_*``: what it was and the bytes texconv gave it
    in the round before (None when the levels are not the same sizes: then nothing is kept)."""
    new = chain_texels(mips)
    sizes = [((np.shape(lv)[0] + 3) // 4) * ((np.shape(lv)[1] + 3) // 4) for lv in mips]
    previous = None
    known = np.zeros(len(new), bool)
    if previous_mips is not None and previous_payloads is not None:
        same_sizes = len(mips) == len(previous_mips) and all(
            np.shape(a) == np.shape(b) for a, b in zip(mips, previous_mips)
        )
        before = np.frombuffer(b''.join(previous_payloads), np.uint8).reshape(-1, 16) if same_sizes else None
        if before is not None and len(before) == len(new):
            previous = before
            known = (new == chain_texels(previous_mips)).all(axis=1)
    unknown = np.flatnonzero(~known)
    rows, inverse = _distinct(new[unknown])
    samples = np.zeros(0, np.intp)
    if previous is not None:
        samples = np.flatnonzero(known)
        if len(samples) > k:
            # (the samples come from at most SAMPLE_CANDIDATES evenly spaced unchanged blocks)
            samples = samples[:: max(1, len(samples) // SAMPLE_CANDIDATES)]
            v = new[samples].reshape(-1, 16, 4).astype(np.int16)
            score = (v.max(axis=1) - v.min(axis=1)).sum(axis=1)
            samples = samples[np.argsort(-score, kind='stable')[:k]]
    strip = np.concatenate([rows, new[samples]])
    return Chain(sizes, previous, unknown, inverse, len(rows), samples, _probe_level(sizes), strip_image(strip))


def chain_payloads(c: Chain, strip_payload: bytes, probe_payload: bytes | None) -> tuple[list[bytes], bool]:
    """Every level's bytes from the strip's and the known blocks', and whether they hold up: the
    samples got the bytes they had, and the probe level the bytes put together for it (a probe
    of None is not checked)."""
    got = np.frombuffer(strip_payload, np.uint8).reshape(-1, 16)
    out = c.previous.copy() if c.previous is not None else np.zeros((sum(c.sizes), 16), np.uint8)
    out[c.unknown] = got[: c.distinct][c.inverse]
    confirmed = True
    if len(c.samples):
        confirmed = bool((got[c.distinct : c.distinct + len(c.samples)] == c.previous[c.samples]).all())
    levels, at = [], 0
    for n in c.sizes:
        levels.append(out[at : at + n].tobytes())
        at += n
    if probe_payload is not None and levels[c.probe] != probe_payload:
        confirmed = False
    return levels, confirmed


def file_blocks(path: Path, width: int, height: int, fmt: str) -> np.ndarray | None:
    """(height/4, width/4, 16): the base level's blocks of a file texconv wrote through dds.py (BC7:
    DX10 header, BC7_UNORM; BC5: legacy BC5U header), or None when the file is not that."""
    want = (height // 4) * (width // 4) * 16
    try:
        with open(path, 'rb') as f:
            head = f.read(148)
            if len(head) < 128 or head[:4] != b'DDS ':
                return None
            h, w = struct.unpack_from('<2I', head, 12)
            if (h, w) != (height, width):
                return None
            fourcc = head[84:88]
            if fmt == 'bc7':
                if fourcc != b'DX10' or len(head) < 148 or struct.unpack_from('<I', head, 128)[0] != 98:
                    return None
                f.seek(148)
            elif fmt == 'bc5':
                if fourcc != b'BC5U':
                    return None
                f.seek(128)
            else:
                return None
            data = f.read(want)
    except OSError:
        return None
    if len(data) != want:
        return None
    return np.frombuffer(data, np.uint8).reshape(height // 4, width // 4, 16)
