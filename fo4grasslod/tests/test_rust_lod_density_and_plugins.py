"""The Rust code setting, the C runtime comparison, LOD density and the plugin reads
in Rust, each against its Python twin."""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import grassgen, rust, placements, thinning

HERE = Path(__file__).resolve().parent
PACKAGE_PARENT = HERE.parent.parent


@pytest.fixture()
def fresh_rust():
    rust.reset()
    rust.configure('check')
    yield rust
    rust.reset()
    rust.configure(rust.DEFAULT_MODE)


def need_library():
    if not rust.status()['loaded']:
        pytest.skip(f"Rust library not available here: {rust.status()['reason']}")


# ----------------------------------------------------------------------------- the setting
def test_the_setting_and_its_records(fresh_rust, monkeypatch):
    assert rust.DEFAULT_MODE == 'check' and rust.MODES == ('check', 'on', 'off')
    with pytest.raises(ValueError):
        rust.configure('fast')
    rust.configure('OFF')
    assert rust.setting() == 'off' and rust.mode() == 'off'
    rust.configure('on')
    assert rust.mode() == ('on' if rust.status()['loaded'] else 'off')
    # the library turned off: every mode is 'off', and the setting is still reported
    monkeypatch.setenv(rust.ENV, '0')
    rust.reset()
    assert rust.setting() == 'on' and rust.mode() == 'off'
    rust.record('x', verdict='same', python_seconds=1.23456, rust_seconds=0.1)
    rust.merge({'y': {'verdict': 'DIFFERENT'}})
    rep = rust.report()
    assert rep['verdict'] == {'x': 'same', 'y': 'DIFFERENT'} and rep['parts']['x']['python_seconds'] == 1.235
    assert rep['setting'] == 'on' and rep['mode'] == 'off' and rep['library']['loaded'] is False
    assert rust.lines()[0] == '[rust] x: same (Python 1.235 s, Rust 0.1 s)'
    rust.parity_reset()
    assert rust.parity() == {}


def test_first_difference_follows_order_bits_and_arrays():
    assert rust.first_difference({1: 2.0, 3: 4.0}, {1: 2.0, 3: 4.0}) is None
    assert 'order' in rust.first_difference({1: 1, 3: 3}, {3: 3, 1: 1})
    nan = float('nan')
    assert rust.first_difference((nan, 0.0), (nan, 0.0)) is None
    assert rust.first_difference((0.0,), (-0.0,)) is not None
    assert rust.first_difference(np.zeros(3, np.float32), np.zeros(3, np.float32)) is None
    assert rust.first_difference(np.zeros(3, np.float32), np.ones(3, np.float32)) is not None
    assert rust.first_difference(frozenset({1, 2}), frozenset({2, 1})) is None
    s = grassgen.LoadOrderData(world_id=1)
    assert 'world_id' in rust.first_difference(s, grassgen.LoadOrderData(world_id=2))


def test_the_c_runtime_comparison(fresh_rust):
    need_library()
    # numpy's hypot is the C library's everywhere (no SVML version); arccos and powers may not be
    assert rust.libm_same('hypot') is True
    for which, p in (('acos', None), ('power', 1.5), ('power', 2.0)):
        assert rust.libm_same(which, p) in (True, False)
    rep = rust.libm_report()
    # (the report also checks powf, for the sRGB encode)
    assert rep['hypot'] == 'same' and set(rep) - {'powf'} == {'hypot', 'acos', 'power 1.5', 'power 2'}
    # x ** 2 is numpy's square, whatever its pow is
    assert rep['power 2'] == 'same'


def test_the_shipped_windows_library_exports_every_function():
    from test_archive_reader import test_the_shipped_windows_library_exports_the_pilot  # noqa: F401

    dll = Path(rust.__file__).parent / 'bin' / 'fo4grasslod_rust.dll'
    raw = dll.read_bytes()
    for name in ['fo4gl_abi', *rust._SIGNATURES]:
        assert name.encode() + b'\0' in raw, name
    # the C runtime's math comes from ucrtbase.dll at run time, as numpy's does
    assert b'ucrtbase.dll' in raw and b'GetProcAddress' in raw and b'LoadLibraryW' in raw
    assert b'libgcc' not in raw.lower() and b'libwinpthread' not in raw.lower()


# ----------------------------------------------------------------------------- LOD density
def thin_input(seed: int, n: int = 40_000):
    """Grass cards in clumps, of six types, with duplicates, lone cards and a type of its own size."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-20000, 20000, (60, 2))
    which = rng.integers(0, len(centres), n)
    xy = centres[which] + rng.normal(0, rng.uniform(50, 600, len(centres))[which, None], (n, 2))
    kind = rng.integers(0, 6, n).astype(np.int64) * 3 + 2
    dup = rng.random(n) < 0.04
    src = rng.integers(0, n, n)
    xy[dup] = xy[src[dup]]
    kind[dup] = kind[src[dup]]
    # half-float-like positions: many exact ties
    xy = np.round(xy * 2) / 2
    lone = rng.random(n) < 0.002
    xy[lone] += 1e6
    radius = np.array([12.0, 30.0, 55.0, 18.0, 80.0, 25.0])[(kind - 2) // 3]
    salt = (kind * 2654435761) & 0x7FFFFFFF
    return xy[:, 0].copy(), xy[:, 1].copy(), kind, radius, salt


THIN_CASES = {
    'shipped': {},
    'balance': dict(type_balance=0.6),
    'powers': dict(area_density=0.5, cell_density=1.0),
    'pow': dict(area_density=1.5, cell_density=0.0),
    'no_lone_no_duplicates': dict(protect_lone=False, remove_duplicates=False, density=0.4),
    'weight_size': dict(neighbour_weight=0.0, footprint_size=1.4, density=0.9),
    'all_go': dict(density=0.1, type_balance=0.0),
}

THIN_SCRIPT = r'''
import json, sys, dataclasses
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
from fo4grasslod import rust, thinning
import test_rust_lod_density_and_plugins as T
out = {'acos': rust.libm_same('acos'), 'cases': {}}
base = thinning.ThinSettings(density=0.75)
for name, change in T.THIN_CASES.items():
    s = dataclasses.replace(base, **change)
    x, y, kind, radius, salt = T.thin_input(7 if name != 'pow' else 8)
    rust.configure('check'); rust.parity_reset()
    ref, info = thinning.eliminate(x, y, kind, radius, s, salt=salt)
    rec = rust.parity()['lod_density']
    rust.configure('on'); rust.parity_reset()
    got, ginfo = thinning.eliminate(x, y, kind, radius, s, salt=salt)
    used = rust.parity()['lod_density']['verdict']
    out['cases'][name] = {'verdict': rec['verdict'], 'used': used, 'same': bool(np.array_equal(ref, got)),
                          'info': {k: info[k] for k in ('duplicates_removed', 'lone', 'thinned', 'short', 'rounds')} ==
                                  {k: ginfo[k] for k in ('duplicates_removed', 'lone', 'thinned', 'short', 'rounds')},
                          'kept': int(ref.sum()), 'n': len(x)}
print(json.dumps(out))
'''


def _numpy_without_svml_env() -> dict:
    """numpy uses Intel SVML for arccos and pow on Linux with AVX-512, which the C library does
    not match; switched off here, numpy calls the C library as it does on Windows."""
    env = dict(os.environ)
    try:
        from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    except ImportError:  # (older numpy)
        return env
    off = [f for f in __cpu_dispatch__ if __cpu_features__.get(f) and ('AVX512' in f or f == 'X86_V4')]
    if off:
        env['NPY_DISABLE_CPU_FEATURES'] = ' '.join(off)
    return env


def test_lod_density_rust_is_the_python(fresh_rust):
    need_library()
    r = subprocess.run(
        [sys.executable, '-c', THIN_SCRIPT, str(PACKAGE_PARENT), str(HERE)],
        capture_output=True,
        text=True,
        env=_numpy_without_svml_env(),
        timeout=900,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if not out['acos']:
        pytest.skip("this numpy's arccos is not the C library's even without AVX-512")
    for name, c in out['cases'].items():
        assert c['verdict'] == 'same' and c['used'] == 'used', (name, c)
        assert c['same'] and c['info'], (name, c)
        assert 0 < c['kept'] < c['n'], (name, c)


def test_lod_density_uses_python_when_the_c_runtime_differs(fresh_rust, monkeypatch):
    need_library()
    monkeypatch.setattr(rust, 'libm_same', lambda which, power=None: which != 'acos')
    rust._libm[('acos', None)] = (False, '3 of 65536 differ from numpy')
    x, y, kind, radius, salt = thin_input(3, 6000)
    s = thinning.ThinSettings(density=0.7)
    for mode in ('check', 'on'):
        rust.configure(mode)
        rust.parity_reset()
        keep, info = thinning.eliminate(x, y, kind, radius, s, salt=salt)
        rec = rust.parity()['lod_density']
        assert rec['verdict'].startswith('python: the C runtime acos is not numpy') and rec['python_seconds'] >= 0
    rust.configure('off')
    rust.parity_reset()
    plain, _ = thinning.eliminate(x, y, kind, radius, s, salt=salt)
    assert np.array_equal(plain, keep) and rust.parity() == {}


# ----------------------------------------------------------------------------- plugin reads
def sub(typ: bytes, data: bytes) -> bytes:
    if len(data) > 0xFFFF:
        return b'XXXX' + struct.pack('<HI', 4, len(data)) + typ + struct.pack('<H', 0) + data
    return typ + struct.pack('<H', len(data)) + data


def record(typ: bytes, fid: int, data: bytes, flags: int = 0, compress: bool = False, level: int = 6) -> bytes:
    if compress:
        data = struct.pack('<I', len(data)) + zlib.compress(data, level)
        flags |= grassgen.COMPRESSED
    return typ + struct.pack('<IIIIHH', len(data), flags, fid, 0, 131, 0) + data


def group(label: bytes | int, gtype: int, body: bytes) -> bytes:
    lab = label if isinstance(label, bytes) else struct.pack('<I', label)
    return b'GRUP' + struct.pack('<I', 24 + len(body)) + lab + struct.pack('<iHHHH', gtype, 0, 0, 0, 0) + body


def tes4(masters=(), flags: int = 0) -> bytes:
    data = sub(b'HEDR', struct.pack('<fiI', 1.0, 0, 0x800))
    for m in masters:
        data += sub(b'MAST', m.encode() + b'\0') + sub(b'DATA', b'\0' * 8)
    return record(b'TES4', 0, data, flags)


class Gen:
    """A random load order with the records both readers look at, and their awkward cases."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def fid(self, n_masters: int, own: int) -> int:
        r = self.r
        hi = r.randint(0, n_masters) if r.random() < 0.9 else r.randint(0, 3)
        return (hi << 24) | r.choice([own, own + 1, own + 2, r.randint(0x800, 0x900)])

    def flags(self, compress_ok=True) -> tuple[int, bool]:
        r = self.r
        deleted = grassgen.DELETED if r.random() < 0.1 else 0
        extra = grassgen.LIGHT_FLAG if r.random() < 0.05 else 0  # (other flags pass through)
        return deleted | extra | (
            placements.INITIALLY_DISABLED if r.random() < 0.08 else 0
        ), compress_ok and r.random() < 0.4

    def model(self) -> bytes:
        r = self.r
        return r.choice(
            [
                b'Landscape\\Grass\\G%d.nif\0' % r.randint(0, 9),
                b'meshes\\Landscape/Grass/G%d.nif\0\0' % r.randint(0, 9),
                b'/MESHES\\x\\Rock%d.nif\0' % r.randint(0, 9),
                b' Rock%d.nif \0junk' % r.randint(0, 9),
                b'\0',
                b'',
                'Pfl\xe4nze%d.nif\0'.encode('latin-1') % r.randint(0, 3),
            ]
        )

    def subs(self, parts: list[bytes]) -> bytes:
        self.r.shuffle(parts) if self.r.random() < 0.2 else None
        return b''.join(parts)

    def gras(self, fid, nm) -> bytes:
        r = self.r
        parts = [sub(b'EDID', b'G\0')]
        if r.random() < 0.9:
            parts.append(sub(b'MODL', self.model()))
        if r.random() < 0.3:
            parts.append(sub(b'MODL', self.model()))
        if r.random() < 0.8:
            parts.append(sub(b'OBND', struct.pack('<6h', *[r.randint(-200, 200) for _ in range(6)])))
        if r.random() < 0.9:
            d = struct.pack(
                '<BBBBHHIffffB',
                *[r.randint(0, 255) for _ in range(4)],
                r.randint(0, 9),
                0,
                r.randint(0, 3),
                *[r.choice([r.uniform(0, 100), float('nan'), 1e38]) for _ in range(4)],
                r.randint(0, 7),
            )
            parts.append(sub(b'DATA', d + (b'\0' * r.choice([0, 3, 7])) if r.random() < 0.95 else d[:20]))
        f, c = self.flags()
        return record(b'GRAS', fid, self.subs(parts), f, c)

    def ltex(self, fid, nm) -> bytes:
        r = self.r
        g = b''.join(struct.pack('<I', self.fid(nm, 0x800)) for _ in range(r.randint(0, 3)))
        parts = [sub(b'EDID', b'L\0'), sub(b'GNAM', g)]
        if r.random() < 0.3:
            parts.append(sub(b'GNAM', g[:6]))
        f, c = self.flags()
        return record(b'LTEX', fid, self.subs(parts), f, c)

    def land(self, fid, nm) -> bytes:
        r = self.r
        parts = [sub(b'DATA', struct.pack('<I', 0x1F)), sub(b'VNML', bytes(r.randrange(256) for _ in range(3267)))]
        parts.append(sub(b'VHGT', struct.pack('<f', r.uniform(-50, 50)) + bytes(1092)))
        for q in range(r.randint(0, 4)):
            parts.append(sub(b'BTXT', struct.pack('<IBBh', self.fid(nm, 0x801), q, 0, -1)))
            for _layer in range(r.randint(0, 3)):
                parts.append(sub(b'ATXT', struct.pack('<IBBH', self.fid(nm, 0x801), q, 0, _layer)))
                parts.append(sub(b'VTXT', bytes(8 * r.randint(0, 5))))
        if r.random() < 0.1:
            parts.append(sub(b'ATXT', b'\1\2'))
        if r.random() < 0.05:
            parts.append(sub(b'VCLR', bytes(70000)))  # (an XXXX-sized subrecord)
        f, _c = self.flags()
        return record(
            b'LAND', fid, self.subs(parts), f & grassgen.DELETED, compress=r.random() < 0.9, level=r.choice([1, 6, 9])
        )

    def cell(self, fid, nm, x, y) -> bytes:
        r = self.r
        parts = [sub(b'EDID', b'C\0'), sub(b'DATA', b'\2\0')]
        if r.random() < 0.92:
            parts.append(sub(b'XCLC', struct.pack('<iiI', x, y, 0)))
        if r.random() < 0.6:
            parts.append(
                sub(b'XCLW', struct.pack('<f', r.choice([r.uniform(-3000, 3000), 3.4e38, float('nan'), 1e30])))
            )
        if r.random() < 0.1:
            parts.append(sub(b'XCLC', struct.pack('<i', 9)))
        f, c = self.flags()
        return record(b'CELL', fid, self.subs(parts), f & ~placements.INITIALLY_DISABLED, c)

    def refr(self, fid, nm) -> bytes:
        r = self.r
        parts = [sub(b'EDID', b'R\0')]
        if r.random() < 0.95:
            parts.append(sub(b'NAME', struct.pack('<I', self.fid(nm, 0xA00) if r.random() < 0.9 else 0)))
        if r.random() < 0.95:
            parts.append(
                sub(
                    b'DATA',
                    struct.pack(
                        '<6f', *[r.uniform(-4096, 4096) for _ in range(3)], *[r.uniform(-6.3, 6.3) for _ in range(3)]
                    ),
                )
            )
        if r.random() < 0.3:
            parts.append(sub(b'XSCL', struct.pack('<f', r.choice([r.uniform(0.1, 3), 0.0]))))
        if r.random() < 0.15:
            parts.append(sub(b'XESP', struct.pack('<IB3x', self.fid(nm, 0xB00), r.randint(0, 3))))
        if r.random() < 0.03:
            parts.append(sub(b'XESP', b'\1\2'))
        f, c = self.flags()
        return record(b'REFR', fid, self.subs(parts), f, c and r.random() < 0.3)

    def base(self, typ: bytes, fid, nm) -> bytes:
        r = self.r
        parts = [sub(b'EDID', b'B\0')]
        for _ in range(r.choice([0, 1, 1, 1, 2])):
            parts.append(sub(b'MODL', self.model()))
        if r.random() < 0.8:
            parts.append(sub(b'OBND', struct.pack('<6h', *[r.randint(-300, 300) for _ in range(6)])))
        if r.random() < 0.05:
            parts.append(sub(b'OBND', b'\0' * 6))
        if typ == b'SCOL':
            for _ in range(r.randint(0, 3)):
                parts.append(sub(b'ONAM', struct.pack('<I', self.fid(nm, 0xA00))))
                rows = r.randint(0, 4)
                parts.append(
                    sub(
                        b'DATA',
                        struct.pack(f'<{7 * rows}f', *[r.uniform(-100, 100) for _ in range(7 * rows)])
                        + b'\0' * r.choice([0, 0, 5]),
                    )
                )
            if r.random() < 0.2:
                parts.append(sub(b'DATA', b'\0' * 28))
        if typ == b'PKIN':
            parts.append(sub(b'CNAM', struct.pack('<I', self.fid(nm, 0xC00))))
        f, c = self.flags()
        return record(typ, fid, self.subs(parts), f, c)

    def plugin(self, k: int, masters: list[str], world_fid: int, light: bool) -> bytes:
        r = self.r
        nm = len(masters)
        own = 0x800 + 16 * k
        body = tes4(masters, grassgen.LIGHT_FLAG if light else 0)
        if r.random() < 0.8:
            body += group(b'GRAS', 0, b''.join(self.gras(self.fid(nm, 0x800), nm) for _ in range(r.randint(1, 5))))
        if r.random() < 0.6:
            body += group(b'LTEX', 0, b''.join(self.ltex(self.fid(nm, 0x801), nm) for _ in range(r.randint(1, 3))))
        if r.random() < 0.3:
            body += group(b'NPC_', 0, record(b'NPC_', own, sub(b'EDID', b'N\0')))
        for typ in (
            b'STAT',
            b'SCOL',
            b'PKIN',
            b'MSTT',
            b'FURN',
            b'ACTI',
            b'CONT',
            b'DOOR',
            b'TERM',
            b'FLOR',
            b'TREE',
            b'MISC',
        ):
            if r.random() < 0.4:
                body += group(typ, 0, b''.join(self.base(typ, self.fid(nm, 0xA00), nm) for _ in range(r.randint(1, 6))))
        # worldspaces: another one first, then the Commonwealth (or only that, or none)
        worlds = b''
        children = b''
        if r.random() < 0.9:
            other = (k << 24) | 0x900 + k
            worlds += record(b'WRLD', other, sub(b'EDID', b'Other\0') + sub(b'DNAM', struct.pack('<ff', 0, 123.0)))
            worlds += group(other, 1, self.cells(nm, 2))
        if r.random() < 0.85:
            name = r.choice([b'Commonwealth\0', b'Commonwealth\0', b'COMMONWEALTH\0', b'Commonwealth'])
            wd = sub(b'EDID', name) + (
                sub(b'DNAM', struct.pack('<ff', 0, r.uniform(-9000, 0))) if r.random() < 0.7 else b''
            )
            f, c = self.flags()
            worlds += record(b'WRLD', world_fid, wd, f & ~grassgen.DELETED, c)
            children = group(world_fid, 1, self.cells(nm, r.randint(1, 6)))
        if worlds:
            body += group(b'WRLD', 0, worlds + children)
        if r.random() < 0.7:
            # interior cells, among them the pack-in cells (their children groups are labelled
            # with the cell's form)
            inner = b''
            for _ in range(r.randint(1, 3)):
                cfid = self.fid(nm, 0xC00)
                inner += record(b'CELL', cfid, sub(b'EDID', b'I\0'))
                inner += group(
                    cfid,
                    6,
                    group(cfid, 9, b''.join(self.refr(self.fid(nm, 0xD00), nm) for _ in range(r.randint(0, 4)))),
                )
            body += group(b'CELL', 0, group(0, 2, group(0, 3, inner)))
        return body

    def cells(self, nm: int, count: int) -> bytes:
        r = self.r
        out = b''
        for _ in range(count):
            x, y = r.randint(-3, 3), r.randint(-3, 3)
            cfid = self.fid(nm, 0xE00)
            temporary = b''.join(
                self.land(self.fid(nm, 0xE01), nm) if r.random() < 0.4 else self.refr(self.fid(nm, 0xD00), nm)
                for _ in range(r.randint(0, 5))
            )
            persistent = b''.join(self.refr(self.fid(nm, 0xD00), nm) for _ in range(r.randint(0, 2)))
            if r.random() < 0.2:
                persistent += self.land(self.fid(nm, 0xE01), nm)  # (the generation skips persistent children)
            kids = group(
                cfid,
                6,
                (group(cfid, 8, persistent) if persistent else b'') + (group(cfid, 9, temporary) if temporary else b''),
            )
            out += self.cell(cfid, nm, x, y) + (kids if r.random() < 0.95 else b'')
            if r.random() < 0.1:
                out += self.land(self.fid(nm, 0xE01), nm)  # (a LAND straight after a CELL)
        return group(0, 4, group(0, 5, out))

    def load_order(self, folder: Path, count: int):
        names, paths = [], {}
        world_fid = 0x3C
        for k in range(count):
            light = k > 0 and self.r.random() < 0.3
            ext = '.esl' if light and self.r.random() < 0.5 else ('.esm' if k == 0 else '.esp')
            name = f'P{k}{ext}'
            masters = [n for n in names if self.r.random() < 0.7]
            if self.r.random() < 0.1:
                masters.append('Missing.esm')
            data = self.plugin(k, masters, world_fid, light and ext != '.esl')
            (folder / name).write_bytes(data)
            names.append(name)
            paths[name.lower()] = str(folder / name)
        return names, paths


@pytest.mark.parametrize('seed', range(12))
def test_plugin_reads_rust_are_the_python(tmp_path, fresh_rust, seed):
    need_library()
    names, paths = Gen(seed).load_order(tmp_path, 3 + seed % 5)
    for mode in ('check', 'on', 'off'):
        rust.configure(mode)
        rust.parity_reset()
        try:
            gen = grassgen.read_load_order(names, paths, log=lambda m: None)
            place = placements.read_placement_data(names, paths)
        except Exception as e:  # a random plugin the Python stops on: the Rust code must too
            assert mode == 'check' and type(e).__name__ in ('error', 'UnicodeDecodeError', 'IndexError'), e
            rec = rust.parity()
            assert all(v['verdict'].startswith('python:') for v in rec.values()), rec
            return
        rec = rust.parity()
        if mode == 'check':
            assert rec['generation_plugins']['verdict'] == 'same', rec
            assert rec['culling_plugins']['verdict'] == 'same', rec
            ref = (gen, place)
        elif mode == 'on':
            assert rec['generation_plugins']['verdict'] == 'used' and rec['culling_plugins']['verdict'] == 'used'
            assert rust.first_difference(ref[0], gen) is None and rust.first_difference(ref[1], place) is None
        else:
            assert rec == {}
            assert rust.first_difference(ref[0], gen) is None and rust.first_difference(ref[1], place) is None
    # the generation and flatten see the same, so the culling does too
    assert len(gen.cells) > 0 or gen.world_id is None


def test_a_plugin_the_python_stops_on(tmp_path, fresh_rust):
    need_library()
    names, paths = Gen(3).load_order(tmp_path, 2)
    p = Path(paths[names[1].lower()])
    raw = p.read_bytes()
    # a compressed record whose stream is damaged
    at = raw.find(struct.pack('<I', grassgen.COMPRESSED))
    damaged = bytearray(raw)
    for k in range(at + 20, min(len(raw), at + 60)):
        damaged[k] ^= 0x5A
    p.write_bytes(bytes(damaged))
    outcomes = {}
    for mode in ('check', 'on', 'off'):
        rust.configure(mode)
        rust.parity_reset()
        try:
            grassgen.read_load_order(names, paths, log=lambda m: None)
            placements.read_placement_data(names, paths)
            outcomes[mode] = 'read'
        except Exception as e:
            outcomes[mode] = type(e).__name__
    assert len(set(outcomes.values())) == 1, outcomes


def test_vanilla_plugin_reads_when_the_game_is_here(fresh_rust):
    """Fallout4.esm, when the sandbox has it: both reads the same as the Python's."""
    esm = Path('/home/claude/src/resources/Resources/Fallout4.esm')
    if not esm.is_file():
        pytest.skip('no Fallout4.esm here')
    need_library()
    names, paths = ['Fallout4.esm'], {'fallout4.esm': str(esm)}
    grassgen.read_load_order(names, paths, log=lambda m: None)
    placements.read_placement_data(names, paths)
    rec = rust.parity()
    assert rec['generation_plugins']['verdict'] == 'same' and rec['generation_plugins']['cells'] > 30000
    assert rec['culling_plugins']['verdict'] == 'same' and rec['culling_plugins']['references'] > 700000


# ----------------------------------------------------------------------------- the helper and the build
def test_the_helper_process_takes_the_setting_and_hands_its_records_back(tmp_path, fresh_rust):
    need_library()
    from fo4grasslod import staging

    names, paths = Gen(5).load_order(tmp_path, 3)
    state, placed, sec, records = staging._read_placements(names, paths, 'on')
    assert records['culling_plugins']['verdict'] == 'used' and sec >= 0
    rust.configure('check')
    state2, _p, _s, records2 = staging._read_placements(names, paths, 'check')
    assert records2['culling_plugins']['verdict'] == 'same'
    assert rust.first_difference(state, state2) is None
    rust.merge(records2)
    assert rust.parity()['culling_plugins']['verdict'] == 'same'


def test_cli_webui_and_help_carry_the_setting(tmp_path, monkeypatch):
    import webui

    from fo4grasslod import cli

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    base = {'fo4edit': str(fo4), 'generate_gid': True}
    cmd, _ = webui._validate_payload(base)
    assert cmd[cmd.index('--rust') + 1] == 'on'  # the default
    for mode in ('check', 'on', 'off'):
        cmd, _ = webui._validate_payload({**base, 'rust': mode})
        assert cmd[cmd.index('--rust') + 1] == mode
    cmd, _ = webui._validate_payload({**base, 'rust': 'nonsense'})
    assert cmd[cmd.index('--rust') + 1] == 'on'
    assert 'id="rust"' in webui.HTML and 'data-help="rust"' in webui.HTML
    assert '<option value="on" selected>' in webui.HTML
    help_ = json.loads((Path(cli.__file__).parent / 'data' / 'help.json').read_text(encoding='utf-8'))
    assert help_['rust']['default'] == 'on' and 'parity_report.json' in help_['rust']['text']
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(*a, **k):
        seen.update(k)
        raise Stop

    import fo4grasslod.pipeline as P

    monkeypatch.setattr(P, 'run_full_build', fake_build)
    monkeypatch.setattr(cli, 'run_full_build', fake_build, raising=False)
    with pytest.raises((Stop, SystemExit)):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--rust', 'on', '--output', str(tmp_path / 'o')])
    assert seen.get('rust') == 'on'
    seen.clear()  # without the flag: the default
    with pytest.raises((Stop, SystemExit)):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--output', str(tmp_path / 'o')])
    assert seen.get('rust') == 'on'


def test_the_build_reports_the_rust_code(tmp_path, fresh_rust):
    from fo4grasslod import pipeline

    rust.record('lod_density', verdict='same', python_seconds=2.0, rust_seconds=0.5)
    (tmp_path / 'parity_report.json').write_text(json.dumps({'verdict': {'plugins': 'same'}}), encoding='utf-8')
    rep = rust.report()
    pipeline._write_rust_parity(tmp_path, rep)
    d = json.loads((tmp_path / 'parity_report.json').read_text(encoding='utf-8'))
    assert d['verdict'] == {'plugins': 'same'} and d['rust']['verdict'] == {'lod_density': 'same'}
    (tmp_path / 'parity_report.json').unlink()
    pipeline._write_rust_parity(tmp_path, rep)
    assert json.loads((tmp_path / 'parity_report.json').read_text(encoding='utf-8')) == {'rust': rep}
