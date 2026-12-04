"""The proxies in Rust: what ``pipeline.build_commonwealth`` and
``pipeline._write_proxy_ba2`` hand the Rust library (fo4grasslod/rust/src/proxy.rs), and how the results
come back.

The Python code stays the reference. Everything a card needs that does not depend on its
placements is worked out here with the same lines the Python build uses
(``geometry._plane_local``, ``_plane_uv``, ``_plane_frame``, ``_arms``): the library repeats only
what every placement repeats. The Contour and Lean bakes are not in the library; with either of
them the proxies are built in Python.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from . import filters, rust
from .ba2 import extract_ba2_entry, IndexEntry, scan_ba2
from .geometry import CardSpec, _arms, _card_planes, _plane_frame, _plane_local, _plane_separation, _plane_uv, _topology
from .naming import shared_normal_texture, shared_specular_texture

PLANE_KEYS = {'y': 0, 'x': 1, 'd1': 2, 'd2': 3}
ARM_KEYS = {**PLANE_KEYS, 'both': 4}
TOPOLOGIES = {'triangle': 0, 'mixed': 1, 'quad': 2}


def _u32(v: int) -> bytes:
    return struct.pack('<I', int(v))


def _string(s: str) -> bytes:
    b = s.encode('utf-8')
    return _u32(len(b)) + b


def _f32s(a) -> bytes:
    a = np.asarray(a)
    if a.dtype != np.float32:
        raise rust.Unavailable(f'a card value numpy works out as {a.dtype}, not float32')
    return np.ascontiguousarray(a, '<f4').tobytes()


def _plane(card: CardSpec, plane, bake: bool) -> bytes:
    if bake and plane.normal_field is not None:
        raise rust.Unavailable('the Contour and Lean bakes are built in Python')
    x, y, z = _plane_local(card, plane)
    uv = _plane_uv(plane)
    frame = _plane_frame(plane.key)
    n = len(plane.pos)
    if np.shape(x) != (n,) or np.shape(y) != (n,) or np.shape(z) != (n,) or np.shape(uv) != (n, 2):
        raise rust.Unavailable('a card plane of an unexpected shape')
    sep = np.float32(_plane_separation(plane.key))
    return b''.join(
        [
            bytes((PLANE_KEYS[plane.key],)),
            _u32(n),
            _f32s(x),
            _f32s(y),
            _f32s(z),
            _f32s(uv),
            *(_f32s(f) for f in frame),
            _f32s(np.array([sep], np.float32)),
        ]
    )


def _model(key: str, card: CardSpec, bake: bool) -> bytes:
    """One card's table (proxy.rs parse_request). ``key``: the card's key; its textures are those
    of every model path that finds it (runtime_texture_path reads the lower-case path)."""
    variants = card.variants or (card,)
    layouts: dict[tuple, list[int]] = {}
    for k, vc in enumerate(variants):
        layouts.setdefault(_arms(key, vc), []).append(k)
    out = [_u32(len(_arms(key, card))), _u32(len(variants))]
    for vc in variants:
        t = vc.terrain
        out.append(b'\x00' if t is None else b'\x01' + struct.pack('<dd', float(t.reference), float(t.strength)))
        planes = _card_planes(vc)
        out.append(_u32(len(planes)))
        out.extend(_plane(vc, p, bake) for p in planes)
    out.append(_u32(len(layouts)))
    for arms, ks in layouts.items():
        topology = card.instance_topology if len(variants) == 1 else _topology(variants, ks)
        out.append(bytes((TOPOLOGIES[topology],)) + _u32(len(ks)) + b''.join(_u32(k) for k in ks))
        out.append(_u32(len(arms)))
        for arm, tex, nverts in arms:
            out.append(bytes((ARM_KEYS[arm],)) + _u32(nverts) + _string(tex.lower()))
    return b''.join(out)


def request(jobs, cards: dict[str, CardSpec], excluded, look, output: Path, threads: int) -> bytes:
    """What the Rust proxy BA2 is given. ``jobs``: pipeline._CellJob in archive order.
    Raises rust.Unavailable when the library does not build these proxies."""
    if not 0 <= int(look.alpha_threshold) <= 255:
        raise rust.Unavailable(f'alpha threshold {look.alpha_threshold}')
    bake = look.bake_normals
    keys = list(cards)
    try:
        models = [_model(k, cards[k], bake) for k in keys]
        flags = (1 if look.normal_maps else 0) | (2 if look.lod_passthru else 0) | (4 if look.shared_specular else 0)
        parts = [
            _u32(max(1, int(threads))),
            _u32(flags),
            _u32(int(look.alpha_threshold)),
            _u32(len(filters.BYPASS_MODEL_TOKENS)),
            *(_string(t) for t in filters.BYPASS_MODEL_TOKENS),
            _u32(len(excluded)),
            *(_string(k) for k in sorted(excluded)),
            _u32(len(keys)),
            *(_string(k) + _u32(i) for i, k in enumerate(keys)),
            _u32(len(models)),
            *models,
            _u32(len(jobs)),
        ]
        for job in jobs:
            backlight, rolloff = job.light if job.light is not None else (look.backlight / 100.0, 0.0)
            parts.append(_string(job.gid_path) + _string(job.archive_path) + struct.pack('<dd', backlight, rolloff))
        parts += [_string(shared_normal_texture()), _string(shared_specular_texture()), _string(str(output))]
    except UnicodeEncodeError as e:
        raise rust.Unavailable(f'a name the library cannot be given: {e}') from e
    return b''.join(parts)


def build(req: bytes, jobs, progress=None) -> tuple[list[IndexEntry], dict]:
    """The Rust BA2, written; the same (index, counters) as _write_proxy_ba2. ``progress`` is
    called as _write_proxy_ba2 calls it, for every cell in order. Raises rust.Unavailable."""
    counters = {k: 0 for k in rust.PROXY_ROW[1:]}
    index: list[IndexEntry] = []
    offset = [24 + 36 * len(jobs)]

    def on_rows(rows, first):
        for i, row in enumerate(rows):
            size = int(row[0])
            for k, v in zip(rust.PROXY_ROW[1:], row[1:]):
                counters[k] += int(v)
            job = jobs[first + i]
            index.append(IndexEntry(job.archive_path, offset[0], size))
            offset[0] += size
            if progress:
                progress(first + i + 1, len(jobs), job.archive_path, size, counters)

    rust.proxy_build(req, len(jobs), on_rows)
    return index, counters


def first_difference(python_ba2: Path, rust_ba2: Path, py_counters: dict, nat_counters: dict) -> str | None:
    """Where the Rust BA2 first differs from the Python's, or None when they are the same."""
    for k in py_counters:
        if py_counters[k] != nat_counters.get(k):
            return f'counter {k}: {nat_counters.get(k)} for {py_counters[k]}'
    a, b = Path(python_ba2), Path(rust_ba2)
    if a.stat().st_size == b.stat().st_size:
        with a.open('rb') as fa, b.open('rb') as fb:
            while True:
                x, y = fa.read(1 << 24), fb.read(1 << 24)
                if x != y:
                    break
                if not x:
                    return None
    ia, ib = scan_ba2(a), scan_ba2(b)
    if len(ia) != len(ib):
        return f'{len(ib)} files for {len(ia)}'
    for ea, eb in zip(ia, ib):
        if ea.name != eb.name:
            return f'file {eb.name} for {ea.name}'
        da, db = extract_ba2_entry(a, ea), extract_ba2_entry(b, eb)
        if da != db:
            at = next((i for i, (p, q) in enumerate(zip(da, db)) if p != q), min(len(da), len(db)))
            return f'{ea.name}: byte {at} of {len(da)} ({len(db)} bytes)'
    return 'the header or the name table'
