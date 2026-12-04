"""FO4GrassLODGen's Rust library: the parts of the build ported from Python (the archive name
walk, LOD density, the plugin reads, the CPU work of every billboard render, the proxies, grass
culling and the texture finishing). Parts that run many times are counted per call (``tally``).

The library (``fo4grasslod/bin/fo4grasslod_rust.dll`` on Windows, built from the
``rust`` folder of the release) is optional: every function in it has a Python twin that
stays the reference. Set FO4GRASSLOD_RUST=0 to leave it unused, or to a file to load that one.

How a build uses it is the Rust code setting (``configure``):

- ``check`` (this module's default; builds use ``on`` unless told otherwise): both run, the Python result is
  used, and how they compare goes to ``parity()`` (the build writes it to parity_report.json
  under 'rust' and to build_summary.json).
- ``on``: the Rust result is used; the Python twin runs only when the library fails or a
  check before it says no.
- ``off``: Python only.

The archive name walk keeps its own check (the first tables of every archive) in
every mode but ``off``.

Transcendental functions: numpy works out hypot, arccos and powers with the C runtime of the
process. The library takes the same functions from the same place (ucrtbase.dll on Windows),
and ``libm_same`` compares them with numpy on fixed test values before a port that needs them
runs; when they differ (numpy built with Intel SVML, as on Linux with AVX-512), that port uses
Python.

BLAS: matrix products stay numpy's. Where a port needs one (grass culling's placement
transform), the library calls the BLAS functions numpy itself calls, found in numpy's
own OpenBLAS by ``blas()`` and compared with numpy's ``@`` first.
"""

from __future__ import annotations

import ctypes
import os
import struct
import threading
from pathlib import Path

import numpy as np

ABI = 16
ENV = 'FO4GRASSLOD_RUST'
OLD_ENV = 'FO4GRASSLOD_NATIVE'  # its name before 0.2.9.63, still read
FILE_NAMES = {'nt': 'fo4grasslod_rust.dll'}
DEFAULT_NAME = 'libfo4grasslod_rust.so'
MODES = ('check', 'on', 'off')
DEFAULT_MODE = 'check'
# Error codes of the library (lib.rs).
ERRORS = {-100: 'a panic in the library', -101: 'no C runtime math functions', -102: 'bad arguments', -103: 'too large'}

_state: dict = {}
_mode = [DEFAULT_MODE]
_lock = threading.Lock()
_parity: dict[str, dict] = {}
_tallies: dict[str, dict] = {}  # parts that run many times (one record per kind, added up)
_libm: dict = {}


class Unavailable(RuntimeError):
    """The Rust code cannot do this here (the library, its check, or its answer)."""


def library_path() -> Path | None:
    """The library to load: FO4GRASSLOD_RUST when it names a file, else the shipped one."""
    env = os.environ.get(ENV, os.environ.get(OLD_ENV, '')).strip()
    if env.lower() in ('0', 'off', 'false', 'no'):
        return None
    if env and env.lower() not in ('1', 'on', 'true', 'yes'):
        return Path(env)
    return Path(__file__).parent / 'bin' / FILE_NAMES.get(os.name, DEFAULT_NAME)


_P = ctypes.c_void_p
_SIGNATURES = {
    'fo4gl_name_table': (
        ctypes.c_int64,
        [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            ctypes.c_size_t,
        ],
    ),
    'fo4gl_libm': (ctypes.c_int32, [ctypes.c_uint32, _P, _P, _P, ctypes.c_size_t, ctypes.c_double]),
    'fo4gl_thin': (
        ctypes.c_int32,
        [ctypes.c_size_t, _P, _P, _P, _P, _P, _P, ctypes.c_int64, ctypes.c_uint32, _P, _P],
    ),
    'fo4gl_plugin_read': (ctypes.c_int64, [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t]),
    'fo4gl_plugin_result': (ctypes.c_int64, [ctypes.c_int64, ctypes.c_uint32, _P, ctypes.c_size_t]),
    'fo4gl_plugin_free': (None, [ctypes.c_int64]),
    'fo4gl_trim_fit': (
        ctypes.c_int32,
        [
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            _P,
            ctypes.c_uint32,
            ctypes.c_uint32,
            _P,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_uint32,
            _P,
            _P,
            _P,
        ],
    ),
    'fo4gl_resolve': (
        ctypes.c_int32,
        [
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            _P,
            _P,
            _P,
            ctypes.c_uint32,
        ],
    ),
    'fo4gl_material_maps': (
        ctypes.c_int32,
        [
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            _P,
            ctypes.c_uint32,
        ],
    ),
    'fo4gl_occlusion': (
        ctypes.c_int32,
        [
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_uint32,
        ],
    ),
    'fo4gl_resample': (
        ctypes.c_int32,
        [_P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _P, ctypes.c_uint32, _P],
    ),
    'fo4gl_alpha_bounds': (
        ctypes.c_int32,
        [_P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _P],
    ),
    'fo4gl_ao_depths': (
        ctypes.c_int32,
        [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _P, _P, _P, ctypes.c_size_t, _P, _P, _P]
        + [
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_double,
            _P,
            ctypes.c_size_t,
        ],
    ),
    'fo4gl_a8_rounds': (ctypes.c_int32, [_P, ctypes.c_size_t, _P, ctypes.c_size_t, _P, ctypes.c_size_t]),
    'fo4gl_srgb_bytes': (ctypes.c_int32, [_P, ctypes.c_size_t, _P]),
    'fo4gl_proxy_survey': (ctypes.c_int64, [ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t]),
    'fo4gl_proxy_start': (ctypes.c_int64, [ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t]),
    'fo4gl_proxy_poll': (
        ctypes.c_int64,
        [ctypes.c_int64, ctypes.c_size_t, _P, ctypes.c_size_t, _P, _P, ctypes.c_size_t],
    ),
    'fo4gl_proxy_free': (None, [ctypes.c_int64]),
    'fo4gl_half': (ctypes.c_int32, [ctypes.c_size_t, _P, _P]),
    'fo4gl_mip_chain': (
        ctypes.c_int32,
        [_P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, _P, ctypes.c_size_t, _P],
    ),
    'fo4gl_data_chain': (
        ctypes.c_int32,
        [_P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, _P],
    ),
    'fo4gl_cull_model': (
        ctypes.c_int64,
        [ctypes.c_size_t, _P, _P, _P, ctypes.c_size_t, _P, _P, _P, ctypes.c_size_t, _P, _P, _P, _P, _P, _P],
    ),
    'fo4gl_cull_model_free': (None, [ctypes.c_int64]),
    'fo4gl_lod_read': (ctypes.c_int64, [ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t]),
    'fo4gl_half_to_double': (ctypes.c_int32, [ctypes.c_size_t, _P, _P]),
    'fo4gl_inventory_read': (ctypes.c_int64, [ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t]),
    'fo4gl_lod_write': (
        ctypes.c_int64,
        [ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t, _P, ctypes.c_size_t, _P, ctypes.c_size_t],
    ),
    'fo4gl_collision_parse': (
        ctypes.c_int64,
        [ctypes.c_char_p, ctypes.c_size_t, _P, ctypes.c_size_t, _P, ctypes.c_size_t],
    ),
    'fo4gl_cull_models': (ctypes.c_int64, []),
    'fo4gl_cull_cell': (
        ctypes.c_int32,
        [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            _P,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            ctypes.c_size_t,
        ],
    ),
    'fo4gl_seal_cell': (
        ctypes.c_int32,
        [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.c_size_t,
            _P,
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            _P,
            _P,
            ctypes.c_size_t,
        ],
    ),
    'fo4gl_bleed': (
        ctypes.c_int32,
        [
            _P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _P,
            ctypes.c_size_t,
            _P,
        ],
    ),
}


def load():
    """The loaded library, or None (``status()['reason']`` says why). Loaded once."""
    if 'lib' in _state:
        return _state['lib']
    lib, reason, path = None, '', library_path()
    if path is None:
        reason = f'turned off ({ENV})'
    elif not path.is_file():
        reason = f'not found ({path})'
    else:
        try:
            cand = ctypes.CDLL(str(path))
            cand.fo4gl_abi.restype = ctypes.c_uint32
            cand.fo4gl_abi.argtypes = []
            abi = int(cand.fo4gl_abi())
            if abi != ABI:
                reason = f'ABI {abi}, expected {ABI}'
            else:
                for name, (res, args) in _SIGNATURES.items():
                    f = getattr(cand, name)
                    f.restype = res
                    f.argtypes = args
                lib = cand
        except (OSError, AttributeError) as e:
            reason = f'cannot be loaded ({e})'
    _state.update(lib=lib, reason=reason, path=str(path) if path else '')
    return lib


def status() -> dict:
    load()
    return {'loaded': _state['lib'] is not None, 'path': _state['path'], 'reason': _state['reason'], 'abi': ABI}


def reset() -> None:
    """Forget the loaded library, the C runtime comparisons and the parity records (tests)."""
    _state.clear()
    _libm.clear()
    parity_reset()


# ----------------------------------------------------------------------------- the setting
def configure(mode: str) -> None:
    """The Rust code setting for this process: 'check', 'on' or 'off'."""
    m = str(mode or DEFAULT_MODE).strip().lower()
    if m not in MODES:
        raise ValueError(f'Rust code must be one of {", ".join(MODES)}, got {mode!r}')
    _mode[0] = m


_local = threading.local()


def mode() -> str:
    """The setting, or 'off' when the library is turned off or cannot be loaded, or in the Python
    twin of a ported part (``twin``: the reference is Python throughout)."""
    if _mode[0] == 'off' or getattr(_local, 'python', 0) or load() is None:
        return 'off'
    return _mode[0]


class python_only:
    """Within this block (on this thread) every ported part runs its Python twin alone."""

    def __enter__(self):
        _local.python = getattr(_local, 'python', 0) + 1
        return self

    def __exit__(self, *exc):
        _local.python -= 1
        return False


def twin(name: str, rust_fn, python_fn):
    """A part run under the Rust code setting: ``rust_fn()`` (raises Unavailable)
    and ``python_fn()``, the reference, which runs with the Rust code off (``python_only``).
    'check' runs both and returns the Python's; each run is tallied under ``name``."""
    import time

    use = mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            got = rust_fn()
        except Unavailable as e:
            err = str(e)
        tn = time.perf_counter() - t
        if use == 'on' and got is not None:
            tally(name, 'used', rust_seconds=tn)
            return got
    t = time.perf_counter()
    with python_only():
        out = python_fn()
    if use != 'off':
        tp = time.perf_counter() - t
        if got is None:
            tally(name, 'python', tp, tn, err)
        else:
            d = first_difference(out, got)
            tally(name, 'different' if d else 'same', tp, tn, d or '')
    return out


def setting() -> str:
    """The setting as configured (whether or not the library loads)."""
    return _mode[0]


# ----------------------------------------------------------------------------- parity
def parity_reset() -> None:
    with _lock:
        _parity.clear()
        _tallies.clear()


def record(name: str, **fields) -> None:
    """What one ported part did this build: 'verdict' ('same', 'DIFFERENT', 'used', 'python:
    <why>'), seconds of both, and anything that helps find a difference. A part that runs
    again in the same build (once per worldspace) adds up: see _combine."""
    rec = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fields.items()}
    with _lock:
        _parity[name] = _combine(_parity[name], rec) if name in _parity else rec


def _verdict_rank(verdict: str) -> int:
    v = str(verdict)
    return 3 if v.startswith('DIFFERENT') else 2 if v.startswith('python') else 1 if v.startswith('same') else 0


def _combine(old: dict, new: dict) -> dict:
    """Two runs of a part in one build: ``runs`` counts them, numbers add up (``threads``:
    the most), the worst verdict stays (DIFFERENT, then python, same, used) and texts
    (first_difference, ...) keep the first one given."""
    out = dict(old)
    out['runs'] = int(old.get('runs', 1)) + int(new.get('runs', 1))
    for k, v in new.items():
        if k in ('verdict', 'runs'):
            continue
        have = out.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            if not have:
                out[k] = v
        elif k == 'threads':
            out[k] = max(have or 0, v)
        elif isinstance(have, (int, float)) and not isinstance(have, bool):
            out[k] = round(have + v, 3) if isinstance(have + v, float) else have + v
        else:
            out[k] = v
    if _verdict_rank(new.get('verdict', '')) > _verdict_rank(old.get('verdict', '')):
        out['verdict'] = new['verdict']
    return out


TALLY_COUNTS = ('calls', 'same', 'different', 'used', 'python')


def tally(name: str, outcome: str, python_seconds: float = 0.0, rust_seconds: float = 0.0, detail: str = '') -> None:
    """One run of a part that runs many times (per render). ``outcome``: 'same',
    'different' (``detail`` says where), 'used' (Rust only) or 'python' (the Rust code could
    not run; ``detail`` says why)."""
    with _lock:
        t = _tallies.setdefault(name, {**{k: 0 for k in TALLY_COUNTS}, 'python_seconds': 0.0, 'rust_seconds': 0.0})
        t['calls'] += 1
        t[outcome] += 1
        t['python_seconds'] += python_seconds
        t['rust_seconds'] += rust_seconds
        if detail and outcome == 'different' and 'first_difference' not in t:
            t['first_difference'] = detail
        if detail and outcome == 'python' and 'reason' not in t:
            t['reason'] = detail


def take() -> dict:
    """The tallies made here since the last take (a worker hands them back with each task)."""
    with _lock:
        out = {k: dict(v) for k, v in _tallies.items()}
        _tallies.clear()
        return out


def merge(records: dict | None) -> None:
    """Records made in another process or thread: tallies are added up, the rest as record()
    combines them."""
    if not records:
        return
    with _lock:
        for name, rec in records.items():
            if 'calls' not in rec:
                _parity[name] = _combine(_parity[name], rec) if name in _parity else dict(rec)
                continue
            t = _tallies.setdefault(name, {**{k: 0 for k in TALLY_COUNTS}, 'python_seconds': 0.0, 'rust_seconds': 0.0})
            for k in (*TALLY_COUNTS, 'python_seconds', 'rust_seconds'):
                t[k] += rec.get(k, 0)
            for k in ('first_difference', 'reason'):
                if rec.get(k) and k not in t:
                    t[k] = rec[k]


def _tally_record(t: dict) -> dict:
    if t['different']:
        verdict = f"DIFFERENT ({t['different']} of {t['calls']})"
    elif t['same']:
        verdict = 'same' + (f" ({t['python']} in Python: {t.get('reason', '')})" if t['python'] else '')
    elif t['used']:
        verdict = 'used' + (f" ({t['python']} in Python: {t.get('reason', '')})" if t['python'] else '')
    else:
        verdict = f"python: {t.get('reason', '')}"
    return {'verdict': verdict, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()}}


def parity() -> dict:
    with _lock:
        out = {k: dict(v) for k, v in _parity.items()}
        out.update({k: _tally_record(v) for k, v in _tallies.items()})
        return out


def report() -> dict:
    """The Rust section of parity_report.json and build_summary.json."""
    st = status()
    return {
        'setting': setting(),
        'mode': mode(),
        'library': st,
        'pillow': pillow_report(),
        'parts': parity(),
        'verdict': {k: v.get('verdict', '') for k, v in parity().items()},
    }


def lines() -> list[str]:
    out = []
    for name, d in sorted(parity().items()):
        v = d.get('verdict', '')
        sec = ''
        if 'python_seconds' in d or 'rust_seconds' in d:
            sec = f" (Python {d.get('python_seconds', '-')} s, Rust {d.get('rust_seconds', '-')} s)"
        out.append(f"[rust] {name.replace('_', ' ')}: {v}{sec}")
    return out


# ----------------------------------------------------------------------------- C runtime math
LIBM_FUNCTIONS = {'hypot': 0, 'acos': 1, 'power': 2}
LIBM_SAMPLES = 1 << 16


def _libm_inputs(which: str):
    rng = np.random.default_rng(20261121)
    n = LIBM_SAMPLES
    if which == 'hypot':
        # pair offsets: up to a few hundred units, many small, some exactly on an axis
        a = rng.uniform(-400.0, 400.0, n) * rng.choice([1.0, 0.01, 1e-4], n)
        b = rng.uniform(-400.0, 400.0, n) * rng.choice([1.0, 0.01, 1e-4], n)
        a[:64] = 0.0
        b[64:128] = 0.0
        return a, b
    a = rng.random(n)
    if which == 'acos':
        a[:256] = np.linspace(0.0, 1.0, 256)
        a[256:512] = 1.0 - rng.random(256) * 1e-6
        return a, None
    # coverage over its mean: around 0 to a few
    a = a * rng.choice([4.0, 1.0, 0.01], n)
    a[:16] = 0.0
    return a, None


def libm_same(which: str, power: float | None = None) -> bool:
    """Whether the library's ``which`` (hypot, acos, or numpy's ``x ** power``) gives numpy's
    answers bit for bit on the test values (worked out once per process)."""
    key = (which, None if power is None else float(power))
    if key in _libm:
        return _libm[key][0]
    lib = load()
    same, why = False, ''
    if lib is None:
        why = 'no library'
    else:
        a, b = _libm_inputs(which)
        if which == 'hypot':
            ref = np.hypot(a, b)
        elif which == 'acos':
            ref = np.arccos(a)
        else:
            ref = a ** float(power)
        out = np.empty(len(a))
        bb = b if b is not None else a
        rc = lib.fo4gl_libm(
            LIBM_FUNCTIONS[which], a.ctypes.data, bb.ctypes.data, out.ctypes.data, len(a), float(power or 0.0)
        )
        if rc != 0:
            why = ERRORS.get(int(rc), f'error {rc}')
        else:
            differ = int(np.count_nonzero(out.view(np.int64) != ref.view(np.int64)))
            same = differ == 0
            why = '' if same else f'{differ} of {len(a)} differ from numpy'
    _libm[key] = (same, why)
    return same


def libm_report() -> dict:
    if mode() != 'off' and load() is not None and ('powf', None) not in _libm:
        try:  # (the bake workers checked it in their own processes; the same here)
            srgb_bytes(np.zeros(1, np.float32))
        except Unavailable:
            pass
    return {f'{k[0]}{"" if k[1] is None else " " + format(k[1], "g")}': v[1] or 'same' for k, v in _libm.items()}


def _need_libm(which: str, power: float | None = None) -> None:
    if not libm_same(which, power):
        why = _libm[(which, None if power is None else float(power))][1]
        raise Unavailable(f'the C runtime {which} is not numpy\'s ({why})')


# ----------------------------------------------------------------------------- the archive name walk
def name_table(buf: bytes, count: int, suffixes: tuple[bytes, ...]):
    """``fo4gl_name_table``: (entry index, start, length) arrays of the names in a BA2 name
    table ending with one of ``suffixes`` (lower case, all the same length), or None when the
    table is cut short. Raises RuntimeError without the library."""
    lib = load()
    if lib is None:
        raise RuntimeError('the Rust library is not loaded')
    width = len(suffixes[0]) if suffixes else 0
    if any(len(s) != width for s in suffixes):
        raise ValueError('suffixes of different lengths')
    room = max(int(count), 1)
    index = np.empty(room, np.uint32)
    start = np.empty(room, np.uint64)
    length = np.empty(room, np.uint32)
    n = lib.fo4gl_name_table(
        buf,
        len(buf),
        int(count),
        b''.join(suffixes),
        len(suffixes),
        width,
        index.ctypes.data,
        start.ctypes.data,
        length.ctypes.data,
        room,
    )
    if n == -1:
        return None
    if n < 0:
        raise RuntimeError(f'fo4gl_name_table returned {n}')
    return index[:n], start[:n], length[:n]


# ----------------------------------------------------------------------------- LOD density
FAST_POWERS = (0.0, 0.5, 1.0, 2.0)  # numpy's power answers these without pow (libm.rs)
THIN_INFO = ('duplicates_removed', 'lone', 'thinned', 'short', 'rounds', 'evaluations', 'pairs')


def thin(x, y, kind, radius, settings, salt, target: int, threads: int):
    """``thinning._eliminate`` in Rust: (keep mask, counts). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    _need_libm('hypot')
    _need_libm('acos')
    for p in (settings.area_density, settings.cell_density):
        if float(p) not in FAST_POWERS:
            _need_libm('power', float(p))
    x = np.ascontiguousarray(x, np.float64)
    y = np.ascontiguousarray(y, np.float64)
    kind = np.ascontiguousarray(kind, np.int64)
    radius = np.ascontiguousarray(radius, np.float64)
    salt = None if salt is None else np.ascontiguousarray(salt, np.int64)
    n = len(x)
    st = np.array(
        [
            settings.density,
            settings.area_density,
            settings.cell_density,
            settings.type_balance,
            settings.neighbour_weight,
            settings.footprint_size,
            1.0 if settings.protect_lone else 0.0,
            1.0 if settings.remove_duplicates else 0.0,
        ],
        np.float64,
    )
    keep = np.zeros(n, np.uint8)
    info = np.zeros(len(THIN_INFO), np.int64)
    rc = lib.fo4gl_thin(
        n,
        x.ctypes.data,
        y.ctypes.data,
        kind.ctypes.data,
        radius.ctypes.data,
        None if salt is None else salt.ctypes.data,
        st.ctypes.data,
        int(target),
        max(1, int(threads)),
        keep.ctypes.data,
        info.ctypes.data,
    )
    if rc != 0:
        raise Unavailable(f'fo4gl_thin: {ERRORS.get(int(rc), rc)}')
    return keep.view(bool), dict(zip(THIN_INFO, (int(v) for v in info)))


# ----------------------------------------------------------------------------- plugin reads
READ_GENERATION = 0
READ_PLACEMENTS = 1


def _request(threads: int, world: str, plugins) -> bytes:
    """What fo4gl_plugin_read reads: threads, the worldspace's name, then per plugin its path
    and its table ((light, index) per MAST, then itself)."""
    import struct

    w = world.encode('latin-1')
    out = [struct.pack('<II', max(1, int(threads)), len(w)), w, struct.pack('<I', len(plugins))]
    for path, table in plugins:
        p = str(path).encode('utf-8')
        out.append(struct.pack('<I', len(p)) + p + struct.pack('<I', len(table)))
        out.append(b''.join(struct.pack('<BI', 1 if light else 0, int(idx)) for light, idx in table))
    return b''.join(out)


def plugin_read(kind: int, plugins, world: str, threads: int) -> bytes:
    """``fo4gl_plugin_read``: the result as bytes (plugins.rs lays them out). ``plugins``:
    (path, table) in load order. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    req = _request(threads, world, plugins)
    err = ctypes.create_string_buffer(512)
    h = int(lib.fo4gl_plugin_read(int(kind), req, len(req), ctypes.cast(err, _P), len(err)))
    if h <= 0:
        raise Unavailable(f'fo4gl_plugin_read: {err.value.decode("utf-8", "replace") or ERRORS.get(h, h)}')
    try:
        size = int(lib.fo4gl_plugin_result(h, 0, None, 0))
        if size < 0:
            raise Unavailable(f'fo4gl_plugin_result: {ERRORS.get(size, size)}')
        buf = ctypes.create_string_buffer(max(size, 1))
        lib.fo4gl_plugin_result(h, 0, ctypes.cast(buf, _P), size)
        return buf.raw[:size]
    finally:
        lib.fo4gl_plugin_free(h)


class _Blob:
    """Reads plugins.rs's little-endian layout in order."""

    def __init__(self, data: bytes, magic: bytes):
        if data[:4] != magic:
            raise Unavailable(f'unexpected result {data[:4]!r}')
        self.b, self.at = data, 4

    def take(self, fmt: str):
        import struct

        v = struct.unpack_from('<' + fmt, self.b, self.at)
        self.at += struct.calcsize('<' + fmt)
        return v if len(v) != 1 else v[0]

    def bytes(self) -> bytes:
        n = self.take('I')
        v = self.b[self.at : self.at + n]
        self.at += n
        return v

    def array(self, dtype, count: int):
        a = np.frombuffer(self.b, dtype, count, self.at)
        self.at += a.nbytes
        return a


def generation_result(data: bytes) -> dict:
    """The generation read's state as plain values: world_id, default_water, grass (form ->
    (model bytes, DATA bytes)), ltex (form -> list), cells ((x, y) -> (form, water or None,
    (plugin, offset, size, flags) or None, set of textures)), in the dicts' order."""
    r = _Blob(data, b'FGEN')
    known, world, water = r.take('BQd')
    out = {'world_id': world if known else None, 'default_water': water, 'grass': {}, 'ltex': {}, 'cells': {}}
    for _ in range(r.take('I')):
        fid = r.take('Q')
        model = r.bytes()
        out['grass'][fid] = (model, r.b[r.at : r.at + 29])
        r.at += 29
    for _ in range(r.take('I')):
        fid, n = r.take('QI')
        out['ltex'][fid] = r.array('<u8', n).tolist()
    for _ in range(r.take('I')):
        x, y, fid, has_water, w, has_land, plugin, offset, size, flags, nt = r.take('iiQBfBIQIII')
        tex = frozenset(r.array('<u8', nt).tolist())
        out['cells'][(x, y)] = (fid, w if has_water else None, (plugin, offset, size, flags) if has_land else None, tex)
    return out


REF_DTYPE = np.dtype(
    [
        ('fid', '<u8'),
        ('base', '<u8'),
        ('pos', '<f4', (6,)),
        ('scale', '<f4'),
        ('flags', '<u4'),
        ('parent', '<u8'),
        ('pflags', 'u1'),
        ('pad', 'V3'),
    ]
)


# The tuples the Python reader keeps per reference (placements._ref): numpy makes them in one go.
_REF_TUPLE = np.dtype(
    [
        ('base', '<u8'),
        ('x', '<f8'),
        ('y', '<f8'),
        ('z', '<f8'),
        ('rx', '<f8'),
        ('ry', '<f8'),
        ('rz', '<f8'),
        ('scale', '<f8'),
        ('flags', '<u4'),
        ('parent', '<u8'),
        ('pflags', 'u1'),
    ]
)


def _refs(r: _Blob, n: int) -> dict:
    a = r.array(REF_DTYPE, n)
    t = np.empty(n, _REF_TUPLE)
    t['base'] = a['base']
    for k, name in enumerate(('x', 'y', 'z', 'rx', 'ry', 'rz')):
        t[name] = a['pos'][:, k]
    t['scale'] = a['scale']
    t['flags'] = a['flags']
    t['parent'] = a['parent']
    t['pflags'] = a['pflags']
    return dict(zip(a['fid'].tolist(), t.tolist()))


def placements_result(data: bytes) -> dict:
    """The culling read's state as plain values (strings still bytes, see placements.py)."""
    r = _Blob(data, b'FPLC')
    known, world = r.take('BQ')
    out = {'world_id': world if known else None, 'bases': {}}
    for _ in range(r.take('I')):
        fid = r.take('Q')
        record = r.b[r.at : r.at + 4]
        r.at += 4
        models = [r.bytes() for _ in range(r.take('I'))]
        has_bounds, *bounds = r.take('B6h')
        parts = []
        for _ in range(r.take('I')):
            part, rows = r.take('QI')
            parts.append((part, r.array('<f4', rows * 7).reshape(rows, 7).copy()))
        cell = r.take('Q')
        out['bases'][fid] = (record, models, tuple(bounds) if has_bounds else None, tuple(parts), cell)
    out['refs'] = _refs(r, r.take('I'))
    packin = {}
    for _ in range(r.take('I')):
        cell, n = r.take('QI')
        packin[cell] = _refs(r, n)
    out['packin_refs'] = packin
    out['deleted'] = set(r.array('<u8', r.take('I')).tolist())
    gb = {}
    for _ in range(r.take('I')):
        fid, *b = r.take('Q6h')
        gb[fid] = tuple(b)
    out['grass_bounds'] = gb
    gm = {}
    for _ in range(r.take('I')):
        fid = r.take('Q')
        gm[fid] = r.bytes()
    out['grass_models'] = gm
    if r.at != len(r.b):
        raise Unavailable('unexpected bytes after the result')
    return out


# ----------------------------------------------------------------------------- comparing results
def _float_bits(v: float) -> bytes:
    import struct

    return struct.pack('<d', v)


def first_difference(a, b, path: str = '') -> str | None:
    """Where two results differ first ('' path for the top), or None: dicts in their order,
    floats bit for bit (NaN equals NaN), arrays by their bytes, dataclasses field by field."""
    import dataclasses

    if type(a) is not type(b):
        return f'{path or "result"}: {type(a).__name__} / {type(b).__name__}'
    if isinstance(a, float):
        return None if _float_bits(a) == _float_bits(b) else f'{path}: {a!r} / {b!r}'
    if isinstance(a, np.ndarray):
        same = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        return None if same else f'{path}: arrays differ'
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            d = first_difference(getattr(a, f.name), getattr(b, f.name), f'{path}.{f.name}' if path else f.name)
            if d:
                return d
        return None
    if isinstance(a, dict):
        if len(a) != len(b):
            return f'{path}: {len(a)} / {len(b)} entries'
        for (ka, va), (kb, vb) in zip(a.items(), b.items()):
            if ka != kb:
                return f'{path}: key {ka!r} / {kb!r} (order or content)'
            d = first_difference(va, vb, f'{path}[{ka!r}]')
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f'{path}: length {len(a)} / {len(b)}'
        for i, (va, vb) in enumerate(zip(a, b)):
            d = first_difference(va, vb, f'{path}[{i}]')
            if d:
                return d
        return None
    return None if a == b else f'{path}: {a!r:.80} / {b!r:.80}'


# ----------------------------------------------------------------------------- card trim
def trim_fit(
    opaque,
    k: int,
    normals,
    combos,
    ax,
    bx,
    ay,
    by,
    proj,
    levels,
    lam: float,
    threshold: int,
    erase: bool,
    triangle: bool,
):
    """``cardfit.trimmed_fit`` after its first test, in Rust: (polygon, area, drop, erased, cost),
    or None when no card fits. ``proj``: numpy's ``pts @ normals.T``. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    opaque = np.ascontiguousarray(opaque, np.uint8)
    h, w = opaque.shape
    proj = np.ascontiguousarray(proj, np.float64)
    n, d = proj.shape
    normals = np.ascontiguousarray(normals, np.float64)
    combos = np.ascontiguousarray(combos, np.int64)
    tabs = [np.ascontiguousarray(t, np.float64) for t in (ax, bx, ay, by)]
    levels = np.ascontiguousarray(levels, np.int64)
    polygon = np.empty((k, 2), np.float64)
    drop = np.empty((h, w), np.uint8)
    out = np.empty(3, np.float64)
    rc = lib.fo4gl_trim_fit(
        h,
        w,
        opaque.ctypes.data,
        n,
        proj.ctypes.data,
        k,
        d,
        normals.ctypes.data,
        len(combos),
        combos.ctypes.data,
        *(t.ctypes.data for t in tabs),
        levels.ctypes.data,
        len(levels),
        float(lam),
        int(threshold),
        (1 if erase else 0) | (2 if triangle else 0),
        polygon.ctypes.data,
        drop.ctypes.data,
        out.ctypes.data,
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_trim_fit: {ERRORS.get(int(rc), rc)}')
    if rc == 0:
        return None
    return polygon, float(out[0]), drop.view(bool), float(out[1]), float(out[2])


def _pixels(a: np.ndarray, channels: int) -> np.ndarray:
    """``a`` (rows x columns x at least ``channels`` uint8) as the library reads it: channels next
    to each other, positive strides (a copy only when it is not)."""
    a = np.asarray(a)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] < channels:
        raise Unavailable(f'image layout {a.dtype} {a.shape}')
    if a.strides[2] != 1 or a.strides[1] < a.shape[2] or a.strides[0] < a.strides[1] * a.shape[1]:
        a = np.ascontiguousarray(a)
    return a


def resolve(crop, width: int, height: int, threshold: float, boost_lut):
    """``dds.resolve_fant_keep_coverage_x4_any`` for sizes that do not divide, in Rust: (RGBA,
    matched alpha). ``boost_lut``: ``dds.boost_alpha`` of the 256 alphas. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    rule = resample_rule()
    crop = _pixels(crop, 4)
    if crop.shape[2] != 4:
        raise Unavailable(f'image layout {crop.shape}')
    h, w = crop.shape[:2]
    lut = np.ascontiguousarray(boost_lut, np.uint8)
    if lut.shape != (256,):
        raise Unavailable('boost table')
    out = np.empty((height, width, 4), np.uint8)
    matched = np.empty((height, width), np.uint8)
    rc = lib.fo4gl_resolve(
        crop.ctypes.data,
        crop.strides[0],
        w,
        h,
        width,
        height,
        float(threshold),
        lut.ctypes.data,
        out.ctypes.data,
        matched.ctypes.data,
        rule,
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_resolve: {ERRORS.get(int(rc), rc)}')
    return out, matched


def material_maps(diffuse, normal, specular, box, cw: int, ch: int):
    """``canvas_opt.bake_material_maps`` without the canvas, in Rust: the content's normal and
    smooth/spec maps (ch x cw x 3). ``box``: the crop (Pillow's box). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    rule = resample_rule()
    diffuse, normal, specular = _pixels(diffuse, 4), _pixels(normal, 3), _pixels(specular, 3)
    rh, rw = diffuse.shape[:2]
    if normal.shape[:2] != (rh, rw) or specular.shape[:2] != (rh, rw):
        raise Unavailable('raster sizes')
    b = np.array([float(x) for x in box], np.float32)
    normal_out = np.empty((ch, cw, 3), np.uint8)
    spec_out = np.empty((ch, cw, 3), np.uint8)
    rc = lib.fo4gl_material_maps(
        diffuse.ctypes.data,
        diffuse.strides[0],
        diffuse.strides[1],
        normal.ctypes.data,
        normal.strides[0],
        normal.strides[1],
        specular.ctypes.data,
        specular.strides[0],
        specular.strides[1],
        rw,
        rh,
        b.ctypes.data,
        cw,
        ch,
        normal_out.ctypes.data,
        spec_out.ctypes.data,
        rule,
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_material_maps: {ERRORS.get(int(rc), rc)}')
    return normal_out, spec_out


def occlusion(diffuse, ao, box, cw: int, ch: int):
    """``ao.reduce`` without the canvas, in Rust: the content's openness (ch x cw uint8).
    ``ao``: the render's openness (rows x columns uint8). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    rule = resample_rule()
    diffuse = _pixels(diffuse, 4)
    ao = np.asarray(ao)
    if ao.dtype != np.uint8 or ao.ndim != 2 or ao.shape != diffuse.shape[:2]:
        raise Unavailable(f'openness layout {ao.dtype} {ao.shape}')
    if ao.strides[1] < 1 or ao.strides[0] < ao.strides[1] * ao.shape[1]:
        ao = np.ascontiguousarray(ao)
    rh, rw = ao.shape
    b = np.array([float(x) for x in box], np.float32)
    out = np.empty((ch, cw), np.uint8)
    rc = lib.fo4gl_occlusion(
        diffuse.ctypes.data,
        diffuse.strides[0],
        diffuse.strides[1],
        ao.ctypes.data,
        ao.strides[0],
        ao.strides[1],
        rw,
        rh,
        b.ctypes.data,
        cw,
        ch,
        out.ctypes.data,
        rule,
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_occlusion: {ERRORS.get(int(rc), rc)}')
    return out


def ao_depths(sx, sy, dep, tris, size: int, test=None, threads: int = 1):
    """``ao._render_depths``'s loop in Rust: the depth renders (directions x size x
    size float32). ``sx``, ``sy``, ``dep``: directions x vertices float64, ``tris``: triangles x 3.
    ``test``: None, or (alpha uint8 plane, could as bits (uint64 words, bit i of word i // 64),
    tw, th, uv (vertices x 2 float64), tile_u, tile_v, alpha_mul, threshold) of
    billboard._alpha_test. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    sx, sy, dep = (np.ascontiguousarray(a, np.float64) for a in (sx, sy, dep))
    if sx.ndim != 2 or sx.shape != sy.shape or sx.shape != dep.shape:
        raise Unavailable(f'projections {sx.shape} {sy.shape} {dep.shape}')
    n_dir, n_vert = sx.shape
    tris = np.ascontiguousarray(np.asarray(tris).reshape(-1, 3), np.int64)
    out = np.full((n_dir, size, size), -np.inf, np.float32)
    keep = []
    alpha = could = uv = None
    tw = th = flags = 0
    alpha_mul = threshold = 0.0
    if test is not None:
        a_plane, c_plane, tw, th, uv, tile_u, tile_v, alpha_mul, threshold = test
        alpha = np.ascontiguousarray(a_plane, np.uint8).reshape(-1)
        could = np.ascontiguousarray(c_plane, np.uint64).reshape(-1)
        uv = np.ascontiguousarray(uv, np.float64)
        if alpha.size != tw * th or could.size * 64 < tw * th or uv.shape != (n_vert, 2):
            raise Unavailable(f'alpha test layout {alpha.size} {could.size} {uv.shape} ({tw}x{th})')
        flags = (1 if tile_u else 0) | (2 if tile_v else 0)
        keep = [alpha, could, uv]
    rc = lib.fo4gl_ao_depths(
        n_dir,
        size,
        n_vert,
        sx.ctypes.data,
        sy.ctypes.data,
        dep.ctypes.data,
        len(tris),
        tris.ctypes.data if len(tris) else None,
        alpha.ctypes.data if alpha is not None else None,
        could.ctypes.data if could is not None else None,
        int(tw),
        int(th),
        uv.ctypes.data if uv is not None else None,
        flags,
        float(alpha_mul),
        float(threshold),
        out.ctypes.data,
        max(1, int(threads)),
    )
    del keep
    if rc == 1:
        raise Unavailable('fo4gl_ao_depths: a texture sample outside the texture')
    if rc < 0:
        raise Unavailable(f'fo4gl_ao_depths: {ERRORS.get(int(rc), rc)}')
    return out


def a8_rounds(shown, hidden, target, rounds: int):
    """``shading.apply_a8_diffuse``'s brightness rounds in Rust, in place on ``shown``
    (the visible texels, n x 3 float32) and ``hidden`` (the others). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    for a in (shown, hidden):
        if a.dtype != np.float32 or a.ndim != 2 or a.shape[1] != 3 or not a.flags.c_contiguous or not a.flags.writeable:
            raise Unavailable(f'texels {a.dtype} {a.shape}')
    if not len(shown):
        raise Unavailable('no visible texels')
    t = np.ascontiguousarray(target, np.float32).reshape(3)
    rc = lib.fo4gl_a8_rounds(
        shown.ctypes.data,
        len(shown),
        hidden.ctypes.data if len(hidden) else None,
        len(hidden),
        t.ctypes.data,
        int(rounds),
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_a8_rounds: {ERRORS.get(int(rc), rc)}')


def _srgb_python(x: np.ndarray) -> np.ndarray:
    from .shading import _linear_to_srgb

    return np.clip(np.floor(_linear_to_srgb(x) * 255.0 + 0.5), 0, 255).astype(np.uint8)


def _srgb_inputs() -> np.ndarray:
    """Test numbers for the sRGB encode: random ones, the knee, and those next to every
    byte's edge (where a last-bit difference of powf would change the byte)."""
    rng = np.random.default_rng(20261123)
    edges = (((np.arange(1, 256) - 0.5) / 255.0 + 0.055) / 1.055) ** 2.4
    near = edges.astype(np.float32)[:, None].view(np.int32) + np.arange(-16, 17, dtype=np.int32)[None, :]
    knee = np.float32(0.0031308).view(np.int32) + np.arange(-64, 65, dtype=np.int32)
    parts = [
        rng.random(LIBM_SAMPLES, dtype=np.float32),
        rng.random(4096, dtype=np.float32) * np.float32(0.01),
        near.ravel().view(np.float32),
        knee.view(np.float32),
        np.array([0.0, -0.0, 1.0, -1.0, 2.0, 1e-30, 0.5], np.float32),
    ]
    return np.ascontiguousarray(np.concatenate(parts), np.float32)


def _srgb_call(lib, x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, np.float32)
    out = np.empty(x.shape, np.uint8)
    rc = lib.fo4gl_srgb_bytes(x.ctypes.data, x.size, out.ctypes.data)
    if rc == 1:
        raise Unavailable('fo4gl_srgb_bytes: a NaN')
    if rc != 0:
        raise Unavailable(f'fo4gl_srgb_bytes: {ERRORS.get(int(rc), rc)}')
    return out


def srgb_bytes(x) -> np.ndarray:
    """``shading._srgb_bytes`` in Rust: float32 linear colour to sRGB bytes, with the
    C runtime's powf. Before its first use in a process it is compared with numpy on test
    numbers (``libm_report``: powf); raises Unavailable when they differ."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    key = ('powf', None)
    if key not in _libm:
        try:
            t = _srgb_inputs()
            want = _srgb_python(t)
            got = _srgb_call(lib, t)
            differ = int(np.count_nonzero(got != want))
            _libm[key] = (differ == 0, '' if differ == 0 else f'{differ} of {t.size} sRGB bytes differ from numpy')
        except Unavailable as e:
            _libm[key] = (False, str(e))
    same, why = _libm[key]
    if not same:
        raise Unavailable(f"the C runtime powf is not numpy's ({why})")
    x = np.ascontiguousarray(x, np.float32)
    return _srgb_call(lib, x)


def alpha_bounds(raster):
    """(x min, y min, x max, y max) of the texels with alpha above 0 (inclusive), or None when
    there is none, in Rust. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    raster = _pixels(raster, 4)
    h, w = raster.shape[:2]
    out = np.empty(4, np.int64)
    rc = lib.fo4gl_alpha_bounds(raster.ctypes.data, raster.strides[0], raster.strides[1], w, h, out.ctypes.data)
    if rc < 0:
        raise Unavailable(f'fo4gl_alpha_bounds: {ERRORS.get(int(rc), rc)}')
    return None if rc == 0 else tuple(int(v) for v in out)


# ------------------------------------------------------------------- Pillow's pass order
# The order of the two passes of Pillow's resize changed between releases (the Rust
# copy was made from Pillow 12.0, and Pillow 13.0 resizes vertically first when the height
# shrinks by more than twice as much as the width): 0 always the horizontal pass first (12.0,
# 12.1), 1 the vertical first for images over 100 times as tall as wide (12.2, 12.3), 2 the
# vertical first when the height shrinks by more than twice the width (13).
RESAMPLE_RULES = (
    'horizontal first',
    'vertical first when over 100 times as tall',
    'vertical first when the height shrinks most',
)
# (w, h, out w, out h, box): each tells some rules apart, and the last is horizontal for all
_PROBES = (
    (12, 60, 5, 7, None),
    (2, 250, 1, 9, None),
    (3, 400, 1, 399, None),
    (40, 90, 6, 11, (1.5, 2.25, 37.0, 88.5)),
    (60, 12, 7, 5, None),
)
_rule_lock = threading.Lock()


def _expected_rule() -> int:
    """The rule Pillow's version says (the probe decides between rules that agree with it)."""
    try:
        import PIL

        major, minor = (int(v) for v in PIL.__version__.split('.')[:2])
    except (ImportError, ValueError):
        return 0
    if major >= 13:
        return 2
    if (major, minor) >= (12, 2):
        return 1
    return 0


def resample_rust(src, out_w: int, out_h: int, box=None, rule: int = 0) -> np.ndarray:
    """``Image.fromarray(src, 'F').resize((out_w, out_h), BOX, box=box)`` in Rust, with the passes
    in the order of ``rule``. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    src = np.ascontiguousarray(src, np.float32)
    h, w = src.shape
    b = np.array(box if box is not None else (0.0, 0.0, w, h), np.float32)
    out = np.empty((out_h, out_w), np.float32)
    rc = lib.fo4gl_resample(src.ctypes.data, w, h, out_w, out_h, b.ctypes.data, int(rule), out.ctypes.data)
    if rc < 0:
        raise Unavailable(f'fo4gl_resample: {ERRORS.get(int(rc), rc)}')
    return out


def probe_resample_rules() -> list:
    """The rules under which the Rust resize matches the installed Pillow's on every probe."""
    from PIL import Image

    rng = np.random.default_rng(20261122)
    matches = list(range(len(RESAMPLE_RULES)))
    for w, h, ow, oh, box in _PROBES:
        src = rng.random((h, w), dtype=np.float32)
        want = np.asarray(Image.fromarray(src, 'F').resize((ow, oh), Image.Resampling.BOX, box=box), np.float32)
        matches = [
            r
            for r in matches
            if np.array_equal(resample_rust(src, ow, oh, box, r).view(np.uint32), want.view(np.uint32))
        ]
        if not matches:
            break
    return matches


def pillow_report() -> dict:
    """Pillow's version and the pass order the library found for it."""
    try:
        import PIL

        out = {'version': PIL.__version__}
    except ImportError:
        return {'version': None}
    if load() is None:
        return out
    try:
        out['resize_order'] = RESAMPLE_RULES[resample_rule()]
    except Unavailable as e:
        out['resize_order'] = f'none ({e}): the resolve and the material maps run in Python'
    return out


def resample_rule() -> int:
    """The installed Pillow's pass order (found once a process by resizing the probe images with
    Pillow and in Rust). Raises Unavailable when no rule this library knows matches: the resolve
    and the material maps then run in Python."""
    with _rule_lock:
        if 'resample_rule' not in _state:
            try:
                matches = probe_resample_rules()
            except Unavailable:
                raise
            except Exception as e:  # noqa: BLE001 - any failure means the Python resize
                matches, why = [], f'the probe failed ({e})'
            else:
                why = "Pillow's resize order is not one this library knows"
            expected = _expected_rule()
            rule = expected if expected in matches else (matches[0] if matches else None)
            _state['resample_rule'] = rule
            _state['resample_why'] = why if rule is None else ''
        rule = _state['resample_rule']
    if rule is None:
        raise Unavailable(_state['resample_why'])
    return rule


# ------------------------------------------------------------------------------ proxies
def half(values) -> np.ndarray:
    """float32 -> float16 bits as the proxies round them (for the comparison with numpy)."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    src = np.ascontiguousarray(values, np.float32).view(np.uint32)
    out = np.empty(src.shape, np.uint16)
    rc = lib.fo4gl_half(src.size, src.ctypes.data, out.ctypes.data)
    if rc < 0:
        raise Unavailable(f'fo4gl_half: {ERRORS.get(int(rc), rc)}')
    return out


def _strings(values) -> bytes:
    out = []
    for v in values:
        b = v.encode('utf-8') if isinstance(v, str) else bytes(v)
        out.append(len(b).to_bytes(4, 'little') + b)
    return b''.join(out)


def proxy_survey(paths, threads: int) -> list[tuple[int, int, list[tuple[str, int]]]]:
    """Every grass cache file read and checked on threads (proxy.rs): per file, its cell and every
    group's model path and placements. Raises Unavailable (the Python read says what is wrong)."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    try:
        req = int(threads).to_bytes(4, 'little') + len(paths).to_bytes(4, 'little') + _strings(str(p) for p in paths)
    except UnicodeEncodeError as e:
        raise Unavailable(f'a path the library cannot be given: {e}') from e
    err = ctypes.create_string_buffer(512)
    h = int(lib.fo4gl_proxy_survey(req, len(req), ctypes.cast(err, _P), len(err)))
    if h <= 0:
        raise Unavailable(f'fo4gl_proxy_survey: {err.value.decode("utf-8", "replace") or ERRORS.get(h, h)}')
    try:
        size = int(lib.fo4gl_plugin_result(h, 0, None, 0))
        buf = ctypes.create_string_buffer(max(size, 1))
        lib.fo4gl_plugin_result(h, 0, ctypes.cast(buf, _P), size)
        data = buf.raw[:size]
    finally:
        lib.fo4gl_plugin_free(h)
    out, at = [], 0
    for _ in paths:
        cx = int.from_bytes(data[at : at + 8], 'little', signed=True)
        cy = int.from_bytes(data[at + 8 : at + 16], 'little', signed=True)
        n = int.from_bytes(data[at + 16 : at + 20], 'little')
        at += 20
        groups = []
        for _g in range(n):
            ln = int.from_bytes(data[at : at + 4], 'little')
            path = data[at + 4 : at + 4 + ln].decode('utf-8')
            at += 4 + ln
            groups.append((path, int.from_bytes(data[at : at + 8], 'little')))
            at += 8
        out.append((cx, cy, groups))
    if at != len(data):
        raise Unavailable('fo4gl_proxy_survey: the result does not add up')
    return out


PROXY_ROW = (
    'size',
    'shapes',
    'vertices',
    'triangles',
    'instances',
    'skipped_instances',
    'triangle_instances',
    'mixed_instances',
    'quad_instances',
)


def proxy_build(request: bytes, jobs: int, on_rows=None, poll: float = 0.05) -> np.ndarray:
    """The proxy BA2 written on threads (proxy.rs): ``request`` from pipeline._rust_proxy_request.
    ``on_rows(rows, first)`` gets the rows (PROXY_ROW) of the cells written since the last call, in
    order. Returns every cell's row. Raises Unavailable (nothing is left behind)."""
    import time

    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    err = ctypes.create_string_buffer(1024)
    h = int(lib.fo4gl_proxy_start(request, len(request), ctypes.cast(err, _P), len(err)))
    if h <= 0:
        raise Unavailable(f'fo4gl_proxy_start: {err.value.decode("utf-8", "replace") or ERRORS.get(h, h)}')
    rows = np.zeros((max(jobs, 1), len(PROXY_ROW)), np.uint64)
    got = 0
    state = ctypes.c_int32(0)
    try:
        while True:
            n = int(
                lib.fo4gl_proxy_poll(
                    h, got, rows[got:].ctypes.data, jobs - got, ctypes.addressof(state), ctypes.cast(err, _P), len(err)
                )
            )
            if n < 0:
                raise Unavailable(f'fo4gl_proxy_poll: {ERRORS.get(n, n)}')
            if n and on_rows is not None:
                on_rows(rows[got : got + n], got)
            got += n
            if state.value < 0:
                raise Unavailable(f'the Rust proxies: {err.value.decode("utf-8", "replace")}')
            if state.value == 1 and n == 0:
                break
            if n == 0:
                time.sleep(poll)
    finally:
        lib.fo4gl_proxy_free(h)
    if got != jobs:
        raise Unavailable(f'the Rust proxies wrote {got} of {jobs} cells')
    return rows[:jobs]


# ------------------------------------------------------------------------------- mips
def bleed(rgb, known, steps: int) -> np.ndarray:
    """``dds.bleed_rgb`` in Rust (mips.rs): ``rgb`` h x w x c uint8, ``known`` h x w. Raises
    Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    rgb = np.asarray(rgb)
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.strides[2] != 1
        or rgb.strides[1] < rgb.shape[2]
        or (rgb.strides[0] < rgb.strides[1] * rgb.shape[1])
    ):
        rgb = np.ascontiguousarray(rgb, np.uint8) if rgb.ndim == 3 else None
        if rgb is None:
            raise Unavailable('image layout')
    h, w, c = rgb.shape
    known = np.ascontiguousarray(known, bool).view(np.uint8)
    if known.shape != (h, w):
        raise Unavailable('mask size')
    out = np.empty((h, w, c), np.uint8)
    rc = lib.fo4gl_bleed(
        rgb.ctypes.data, rgb.strides[0], rgb.strides[1], h, w, c, known.ctypes.data, max(0, int(steps)), out.ctypes.data
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_bleed: {ERRORS.get(int(rc), rc)}')
    return out


def chain_sizes(h: int, w: int) -> list[tuple[int, int]]:
    """The level sizes of a mip chain (Direct3D's max(1, side >> 1)) down to 1 x 1."""
    out = [(h, w)]
    while h > 1 or w > 1:
        h, w = max(1, h // 2), max(1, w // 2)
        out.append((h, w))
    return out


def _split(buf: np.ndarray, sizes, channels: int) -> list[np.ndarray]:
    out, at = [], 0
    for h, w in sizes:
        n = h * w * channels
        out.append(buf[at : at + n].reshape(h, w, channels))
        at += n
    return out


def mip_chain(base, threshold: int, border: bool, masks, bleed: bool, steps: int) -> list[np.ndarray]:
    """``dds.mip_chain`` in Rust (mips.rs): ``masks`` the erased texels of every level after the
    first (or None). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    base = np.ascontiguousarray(base, np.uint8)
    if base.ndim != 3 or base.shape[2] != 4:
        raise Unavailable('image layout')
    h, w = base.shape[:2]
    sizes = chain_sizes(h, w)
    flags = (1 if border else 0) | (2 if bleed else 0)
    m = None
    if masks is not None:
        if len(masks) != len(sizes) - 1 or any(np.shape(k) != s for k, s in zip(masks, sizes[1:])):
            raise Unavailable('erase masks')
        m = (
            np.concatenate([np.asarray(k, bool).ravel() for k in masks]).view(np.uint8)
            if masks
            else np.zeros(1, np.uint8)
        )
        flags |= 4
    out = np.empty(sum(a * b for a, b in sizes) * 4, np.uint8)
    rc = lib.fo4gl_mip_chain(
        base.ctypes.data, h, w, int(threshold), flags, None if m is None else m.ctypes.data, int(steps), out.ctypes.data
    )
    if rc < 0:
        raise Unavailable(f'fo4gl_mip_chain: {ERRORS.get(int(rc), rc)}')
    return _split(out, sizes, 4)


def data_chain(base, normal: bool, smooth: bool = False) -> list[np.ndarray]:
    """``dds.bc5_mip_chain`` or (``normal``) ``normalmap.mip_chain`` in Rust (mips.rs), with
    ``smooth`` its Normal map filtering rule. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    base = np.ascontiguousarray(base, np.uint8)
    if base.ndim != 3 or base.shape[2] < 2:
        raise Unavailable('image layout')
    h, w, c = base.shape
    sizes = chain_sizes(h, w)
    out = np.empty(sum(a * b for a, b in sizes) * 3, np.uint8)
    rc = lib.fo4gl_data_chain(base.ctypes.data, h, w, c, (2 if smooth else 1) if normal else 0, out.ctypes.data)
    if rc < 0:
        raise Unavailable(f'fo4gl_data_chain: {ERRORS.get(int(rc), rc)}')
    return _split(out, sizes, 3)


# ----------------------------------------------------------------------------- numpy's BLAS
_blas: dict = {}
# numpy 2's wheels: scipy-openblas64, 64-bit integers, these names.
BLAS_SYMBOLS = ('scipy_cblas_dgemm64_', 'scipy_cblas_dgemv64_')


def _blas_library() -> Path | None:
    """numpy's own OpenBLAS: the library the wheel ships beside numpy (``numpy.libs`` on Linux and
    Windows, ``numpy/.dylibs`` on macOS)."""
    base = Path(np.__file__).resolve().parent
    for folder in (base.parent / 'numpy.libs', base / '.dylibs', base / '_core'):
        try:
            found = sorted(f for f in folder.iterdir() if 'openblas' in f.name.lower() and f.suffix.lower() != '.a')
        except OSError:
            continue
        if found:
            return found[0]
    return None


def _blas_self_test(dgemm, dgemv) -> str:
    """'' when calling the functions as the library does gives numpy's ``@`` bit for bit."""
    i64, dbl, ptr = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
    gemm = ctypes.CFUNCTYPE(
        None, ctypes.c_int, ctypes.c_int, ctypes.c_int, i64, i64, i64, dbl, ptr, i64, ptr, i64, dbl, ptr, i64
    )(dgemm)
    gemv = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, i64, i64, dbl, ptr, i64, ptr, i64, dbl, ptr, i64)(dgemv)
    rng = np.random.default_rng(20261122)
    # (beyond about 37,000 rows OpenBLAS leaves its small-matrix kernel: 150,001 checks that one)
    for m in (*range(2, 41), 63, 64, 65, 255, 256, 257, 1000, 4099, 150_001):
        q = rng.standard_normal(4)
        q /= np.sqrt(q @ q)
        w, x, y, z = q
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        a = rot * rng.uniform(0.3, 3.0)
        # odd offsets too: numpy's arrays are not always aligned the way ours are
        for off in (0, 1):
            buf = rng.standard_normal(3 * m + off) * 700.0
            pts = buf[off:].reshape(m, 3)
            want = pts @ a.T
            got = np.empty((m, 3))
            gemm(101, 111, 112, m, 3, 3, 1.0, pts.ctypes.data, 3, a.ctypes.data, 3, 0.0, got.ctypes.data, 3)
            if want.tobytes() != got.tobytes():
                return f'dgemm differs from numpy (m={m})'
        pl = rng.standard_normal((m, 4))
        want_n = pl[:, :3] @ rot.T
        got_n = np.empty((m, 3))
        gemm(101, 111, 112, m, 3, 3, 1.0, pl.ctypes.data, 4, rot.ctypes.data, 3, 0.0, got_n.ctypes.data, 3)
        if want_n.tobytes() != got_n.tobytes():
            return f'dgemm (planes) differs from numpy (m={m})'
        pos = rng.standard_normal(3) * 2000.0
        want_d = want_n @ pos
        got_d = np.empty(m)
        gemv(102, 112, 3, m, 1.0, want_n.ctypes.data, 3, pos.ctypes.data, 1, 0.0, got_d.ctypes.data, 1)
        if want_d.tobytes() != got_d.tobytes():
            return f'dgemv differs from numpy (m={m})'
    return ''


def blas() -> tuple[int, int]:
    """The addresses of numpy's dgemm and dgemv (the ones its ``@`` calls), checked once against
    numpy. Raises Unavailable."""
    if 'reason' not in _blas:
        reason, found = '', (0, 0)
        try:
            info = np.show_config(mode='dicts').get('Build Dependencies', {}).get('blas', {})
            config = str(info.get('openblas configuration', ''))
            if info.get('name') != 'scipy-openblas' or 'USE64BITINT' not in config:
                reason = f"numpy's BLAS is {info.get('name', 'unknown')} ({config or 'no configuration'})"
            else:
                path = _blas_library()
                if path is None:
                    reason = "numpy's OpenBLAS library was not found"
                else:
                    lib = ctypes.CDLL(str(path))
                    addr = tuple(ctypes.cast(getattr(lib, name), ctypes.c_void_p).value or 0 for name in BLAS_SYMBOLS)
                    if not all(addr):
                        reason = 'no ' + ', '.join(BLAS_SYMBOLS)
                    else:
                        reason = _blas_self_test(*addr)
                        if not reason:
                            found = addr
                            _blas['library'] = path
        except (OSError, AttributeError, ValueError, TypeError) as e:
            reason = f"numpy's BLAS cannot be used ({e})"
        _blas.update(reason=reason, addresses=found)
    if _blas['reason']:
        raise Unavailable(_blas['reason'])
    return _blas['addresses']


# ----------------------------------------------------------------------------- grass culling
_cull_models: dict[int, tuple] = {}


def _need(a, dtype, shape_tail: tuple, what: str) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype != dtype or a.shape[1:] != shape_tail or not a.flags.c_contiguous:
        raise Unavailable(f'{what}: {a.dtype} {a.shape}')
    return a


def cull_model(model) -> int:
    """Hand a ``nifcollision.CollisionModel`` to the library for ``cull_cell`` (by reference: its
    arrays are kept alive here until ``cull_model_free``). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    t = _need(model.triangles, np.float32, (3, 3), 'triangles')
    tr = _need(model.triangle_radius, np.float32, (), 'triangle radius')
    tl = _need(model.triangle_layer, np.uint8, (), 'triangle layer')
    s = _need(model.segments, np.float32, (2, 3), 'segments')
    sr = _need(model.segment_radius, np.float32, (), 'segment radius')
    sl = _need(model.segment_layer, np.uint8, (), 'segment layer')
    if len(tr) != len(t) or len(tl) != len(t) or len(sr) != len(s) or len(sl) != len(s):
        raise Unavailable('model array lengths')
    planes = [_need(pl, np.float64, (4,), 'solid planes') for pl, *_rest in model.solids]
    n = len(planes)
    at = np.array([p.ctypes.data for p in planes] or [0], np.uintp)
    count = np.array([len(p) for p in planes] or [0], np.int64)
    radius = np.array([float(x[1]) for x in model.solids] or [0.0], np.float64)
    layer = np.array([int(x[2]) for x in model.solids] or [0], np.int64)
    first = np.array([int(x[3]) for x in model.solids] or [0], np.int64)
    many = np.array([int(x[4]) for x in model.solids] or [0], np.int64)
    h = int(
        lib.fo4gl_cull_model(
            len(t), t.ctypes.data, tr.ctypes.data, tl.ctypes.data,
            len(s), s.ctypes.data, sr.ctypes.data, sl.ctypes.data,
            n, at.ctypes.data, count.ctypes.data, radius.ctypes.data, layer.ctypes.data, first.ctypes.data, many.ctypes.data,
        )
    )  # fmt: skip
    if h <= 0:
        raise Unavailable(f'fo4gl_cull_model: {ERRORS.get(h, h)}')
    _cull_models[h] = (t, tr, tl, s, sr, sl, planes)
    return h


def cull_model_free(handle: int) -> None:
    lib = load()
    if lib is not None and handle in _cull_models:
        lib.fo4gl_cull_model_free(int(handle))
    _cull_models.pop(handle, None)


CULL_INFO = ('triangles', 'segments', 'solids', 'geometry_seconds', 'cast_seconds')


def cull_cell(
    cell_x: int,
    cell_y: int,
    handles,
    rotation,
    position,
    scale,
    allowed,
    points,
    radius,
    half_x,
    half_y,
    height: float,
    depth: float,
    mode: int,
) -> tuple[np.ndarray, dict]:
    """``build_cell_geometry`` of the placed meshes (``handles`` from ``cull_model``, -1 for none;
    the owner of a mesh is its position in the list) and ``CellGeometry.cast`` of ``points`` in
    Rust (cull.rs). Returns (owner per point, CULL_INFO). Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    dgemm, dgemv = blas()
    handles = np.ascontiguousarray(handles, np.int64)
    n = len(handles)
    rot = np.ascontiguousarray(rotation, np.float64).reshape(n, 9)
    pos = np.ascontiguousarray(position, np.float64).reshape(n, 3)
    sc = np.ascontiguousarray(scale, np.float64).reshape(n)
    allow = np.ascontiguousarray(allowed, bool).view(np.uint8)
    if allow.shape != (256,):
        raise Unavailable('layer table')
    pts = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
    m = len(pts)
    each = [np.ascontiguousarray(np.broadcast_to(np.asarray(v, np.float64), (m,))) for v in (radius, half_x, half_y)]
    owner = np.empty(m, np.int64)
    info = np.zeros(len(CULL_INFO))
    err = ctypes.create_string_buffer(512)
    rc = lib.fo4gl_cull_cell(
        int(cell_x), int(cell_y), n, handles.ctypes.data, rot.ctypes.data, pos.ctypes.data, sc.ctypes.data,
        allow.ctypes.data, m, pts.ctypes.data, each[0].ctypes.data, each[1].ctypes.data, each[2].ctypes.data,
        float(height), float(depth), int(mode), dgemm, dgemv, owner.ctypes.data, info.ctypes.data, err, len(err),
    )  # fmt: skip
    if rc < 0:
        raise Unavailable(f"fo4gl_cull_cell: {err.value.decode('utf-8', 'replace') or ERRORS.get(int(rc), rc)}")
    return owner, dict(zip(CULL_INFO, info.tolist()))


SEAL_INFO = (
    'triangles',
    'segments',
    'solids',
    'geometry_seconds',
    'seal_seconds',
    'layers',
    'columns',
    'runs',
    'visits',
    'sides',
    'hidden',
    'sky_cubes',
    'sky_lines',
    'sky_seconds',
)


def seal_cell(
    cell_x: int, cell_y: int, handles, rotation, position, scale, allowed, ground, points, margins=None, sky=None
):
    """``build_cell_geometry(..., margin=margins)`` of the placed meshes (as for ``cull_cell``)
    and ``sealed.seal`` of ``points`` with the land lattice ``ground`` in the grid reaching
    ``margins`` (west, east, south, north; ``sealed.NARROW`` when not given) past the cell, in
    Rust (seal.rs); with ``sky`` (the sky test's directions, ``sealed.sky_directions()``) the
    sky test as well. Returns (sealed.OPEN, SEALED, UNDECIDED or HIDDEN per point, uint8;
    SEAL_INFO, its 'sides' an int). Raises Unavailable."""
    from .sealed import NARROW, SKY_MIN_RAYS, dims

    margins = NARROW if margins is None else margins
    try:
        nx, ny = dims(margins)
    except ValueError as e:
        raise Unavailable(str(e)) from None
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    dgemm, dgemv = blas()
    handles = np.ascontiguousarray(handles, np.int64)
    n = len(handles)
    rot = np.ascontiguousarray(rotation, np.float64).reshape(n, 9)
    pos = np.ascontiguousarray(position, np.float64).reshape(n, 3)
    sc = np.ascontiguousarray(scale, np.float64).reshape(n)
    allow = np.ascontiguousarray(allowed, bool).view(np.uint8)
    if allow.shape != (256,):
        raise Unavailable('layer table')
    lattice = np.ascontiguousarray(ground, np.float64)
    if lattice.shape != (nx + 1, ny + 1):
        raise Unavailable('land lattice')
    edges = np.ascontiguousarray(margins, np.float64).reshape(4)
    pts = np.ascontiguousarray(points, np.float64).reshape(-1, 3)
    m = len(pts)
    dirs = None if sky is None else np.ascontiguousarray(sky, np.float64).reshape(-1, 3)
    if dirs is not None and not len(dirs):
        raise Unavailable('the sky test without directions')
    out = np.zeros(m, np.uint8)
    info = np.zeros(len(SEAL_INFO))
    err = ctypes.create_string_buffer(512)
    rc = lib.fo4gl_seal_cell(
        int(cell_x), int(cell_y), n, handles.ctypes.data, rot.ctypes.data, pos.ctypes.data, sc.ctypes.data,
        allow.ctypes.data, edges.ctypes.data, lattice.ctypes.data, m, pts.ctypes.data,
        None if dirs is None else dirs.ctypes.data, 0 if dirs is None else len(dirs),
        0 if dirs is None else SKY_MIN_RAYS, dgemm, dgemv,
        out.ctypes.data, info.ctypes.data, err, len(err),
    )  # fmt: skip
    if rc < 0:
        raise Unavailable(f"fo4gl_seal_cell: {err.value.decode('utf-8', 'replace') or ERRORS.get(int(rc), rc)}")
    got = dict(zip(SEAL_INFO, info.tolist()))
    for key in ('sides', 'hidden', 'sky_cubes', 'sky_lines'):
        got[key] = int(got[key])
    return out, got


_parse_buffers = threading.local()


def collision_parse(data: bytes) -> np.ndarray:
    """What ``nifcollision.read_collision_model`` reads from a NIF, read in Rust (collision.rs):
    the record ``collision_rust.model_from_record`` turns into the model. The record lives in
    a buffer of this thread that the next call reuses. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    if not isinstance(data, bytes):
        data = bytes(data)
    b = _parse_buffers
    if not hasattr(b, 'out'):
        b.out = np.empty(1 << 20, np.uint8)
        b.err = ctypes.create_string_buffer(512)
    for _attempt in range(2):
        cap = len(b.out)
        n = int(lib.fo4gl_collision_parse(data, len(data), b.out.ctypes.data, cap, b.err, len(b.err)))
        if n < 0:
            raise Unavailable(f"fo4gl_collision_parse: {b.err.value.decode('utf-8', 'replace') or ERRORS.get(n, n)}")
        if n <= cap:
            return b.out[:n]
        b.out = np.empty(max(n, 2 * cap), np.uint8)
    raise Unavailable('fo4gl_collision_parse: the record keeps growing')


# ----------------------------------------------------------------------------- LOD density's read
_halves: dict = {}


def halves_same() -> bool:
    """Whether the library widens every float16 to float64 as numpy does (all 65,536 of them)."""
    if 'same' not in _halves:
        lib = load()
        same = False
        if lib is not None:
            bits = np.arange(1 << 16, dtype=np.uint16)
            out = np.empty(len(bits))
            if lib.fo4gl_half_to_double(len(bits), bits.ctypes.data, out.ctypes.data) == 0:
                same = out.tobytes() == bits.view(np.float16).astype(np.float64).tobytes()
        _halves['same'] = same
    return _halves['same']


def lod_read(paths, kinds, threads: int):
    """``thin_cache``'s read of every file in Rust (gidread.rs): (per file, per group (kind or
    None, blades)), and x, y (float64) and kind (int64) of every card counted. ``kinds``: the model
    paths counted (lower case), in kind order. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    if not halves_same():
        raise Unavailable("float16 to float64 is not numpy's here")
    request = (
        int(threads).to_bytes(4, 'little')
        + len(kinds).to_bytes(4, 'little')
        + _strings(kinds)
        + len(paths).to_bytes(4, 'little')
        + _strings([str(p) for p in paths])
    )
    err = ctypes.create_string_buffer(512)
    handle = int(lib.fo4gl_lod_read(request, len(request), err, len(err)))
    if handle <= 0:
        raise Unavailable(f"fo4gl_lod_read: {err.value.decode('utf-8', 'replace') or ERRORS.get(handle, handle)}")
    try:
        size = int(lib.fo4gl_plugin_result(handle, 0, None, 0))
        blob = np.empty(max(size, 1), np.uint8)
        lib.fo4gl_plugin_result(handle, 0, blob.ctypes.data, size)
    finally:
        lib.fo4gl_plugin_free(handle)
    mv = memoryview(blob)
    (n_files,) = struct.unpack_from('<I', mv, 0)
    at = 4
    files = []
    for _ in range(n_files):
        (n_groups,) = struct.unpack_from('<I', mv, at)
        at += 4
        rows = struct.unpack_from('<' + 'iQ' * n_groups, mv, at) if n_groups else ()
        at += 12 * n_groups
        files.append([(None if rows[2 * k] < 0 else rows[2 * k], rows[2 * k + 1]) for k in range(n_groups)])
    at += -at % 8
    (cards,) = struct.unpack_from('<Q', mv, at)
    at += 8
    x = blob[at : at + 8 * cards].view(np.float64)
    y = blob[at + 8 * cards : at + 16 * cards].view(np.float64)
    kind = blob[at + 16 * cards : at + 20 * cards].view(np.int32).astype(np.int64)
    return files, x, y, kind


def lod_write(items, threads: int) -> tuple[list[int], str]:
    """``thin_cache``'s write in Rust (gidwrite.rs), without the GIL: ``items`` [(source path,
    target path, the file's keep mask over all its blades, or None to write it as it is)].
    Returns the indices of the items left for Python (a file it would not write as the Python
    does, or cannot read) and the first one's reason. Raises Unavailable."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    if not halves_same():
        raise Unavailable("float16 to float64 is not numpy's here")
    rows, parts, at = [], [], 0
    for src, dst, keep in items:
        if keep is None:
            start, n = 0xFFFF_FFFF_FFFF_FFFF, 0
        else:
            start, n = at, len(keep)
            at += n
            parts.append(keep)
        rows.append(_strings([str(src), str(dst)]) + struct.pack('<QQ', start, n))
    request = int(threads).to_bytes(4, 'little') + len(items).to_bytes(4, 'little') + b''.join(rows)
    mask = np.ascontiguousarray(np.concatenate(parts), np.uint8) if parts else np.zeros(1, np.uint8)
    left = np.zeros(max(len(items), 1), np.uint8)
    err = ctypes.create_string_buffer(512)
    done = int(
        lib.fo4gl_lod_write(request, len(request), mask.ctypes.data, at, left.ctypes.data, len(left), err, len(err))
    )
    if done < 0:
        raise Unavailable(f"fo4gl_lod_write: {err.value.decode('utf-8', 'replace') or ERRORS.get(done, done)}")
    return np.flatnonzero(left[: len(items)]).tolist(), err.value.decode('utf-8', 'replace')


# ----------------------------------------------------------------------------- the asset staging's inventory
def inventory_read(paths, threads: int, bins: int):
    """``inventory_gid_models``'s read of the files in Rust (inventory.rs), without the GIL: (per
    file, per group (name index, blades); the names, each one's bytes before the NUL, in the order
    first read; per name the sum of its groups' brightness histograms (int64, ``bins`` bins), None
    for a name without blades and for ``bins`` 0). Raises Unavailable, also for a file the Python
    would not read (its read then says why)."""
    lib = load()
    if lib is None:
        raise Unavailable(_state.get('reason') or 'no library')
    if bins and not halves_same():
        raise Unavailable("float16 to float64 is not numpy's here")
    request = struct.pack('<III', int(threads), int(bins), len(paths)) + _strings([str(p) for p in paths])
    err = ctypes.create_string_buffer(512)
    handle = int(lib.fo4gl_inventory_read(request, len(request), err, len(err)))
    if handle <= 0:
        raise Unavailable(f"fo4gl_inventory_read: {err.value.decode('utf-8', 'replace') or ERRORS.get(handle, handle)}")
    try:
        size = int(lib.fo4gl_plugin_result(handle, 0, None, 0))
        blob = np.empty(max(size, 1), np.uint8)
        lib.fo4gl_plugin_result(handle, 0, blob.ctypes.data, size)
    finally:
        lib.fo4gl_plugin_free(handle)
    mv = memoryview(blob)
    (n_files,) = struct.unpack_from('<I', mv, 0)
    at = 4
    layout = []
    for _ in range(n_files):
        (n_groups,) = struct.unpack_from('<I', mv, at)
        at += 4
        rows = struct.unpack_from('<' + 'IQ' * n_groups, mv, at) if n_groups else ()
        at += 12 * n_groups
        layout.append([(rows[2 * k], rows[2 * k + 1]) for k in range(n_groups)])
    (n_names,) = struct.unpack_from('<I', mv, at)
    at += 4
    names = []
    for _ in range(n_names):
        (n,) = struct.unpack_from('<I', mv, at)
        names.append(bytes(mv[at + 4 : at + 4 + n]))
        at += 4 + n
    has = blob[at : at + n_names].astype(bool)
    at += n_names
    at += -at % 8
    hists: list = [None] * n_names
    if bins:
        sums = blob[at : at + 8 * bins * int(has.sum())].view('<u8').reshape(-1, bins)
        for row, k in zip(sums, np.flatnonzero(has)):
            hists[int(k)] = np.array(row, np.int64)
    return layout, names, hists
