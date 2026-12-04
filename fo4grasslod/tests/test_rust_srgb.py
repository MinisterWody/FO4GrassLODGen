"""The sRGB byte encode of A8 and tint in Rust, with the C runtime's powf, checked
against numpy before use; and where a GPU render's time goes."""

from __future__ import annotations

import ctypes
import ctypes.util

import numpy as np
import pytest

from fo4grasslod import rust, shading

from test_rust_render_work import need_library


@pytest.fixture()
def fresh_rust():
    rust.reset()
    rust.configure('check')
    yield rust
    rust.reset()
    rust.configure(rust.DEFAULT_MODE)


def _scalar_encode(powf, v: np.float32) -> int:
    """The float32 steps numpy takes, one number at a time, with this C runtime's powf."""
    f = np.float32(min(max(v, np.float32(0.0)), np.float32(1.0)))
    if f <= np.float32(0.0031308):
        s = f * np.float32(12.92)
    else:
        s = np.float32(1.055) * np.float32(powf(float(f), float(np.float32(1.0 / 2.4)))) - np.float32(0.055)
    b = np.floor(s * np.float32(255.0) + np.float32(0.5))
    return int(min(max(b, 0), 255))


def test_the_rust_encode_takes_numpys_float32_steps():
    need_library()
    lib = rust.load()
    name = ctypes.util.find_library('m') or 'libm.so.6'
    try:
        libm = ctypes.CDLL(name)
    except OSError:
        pytest.skip('no C math library to compare with')
    libm.powf.restype = ctypes.c_float
    libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]
    t = rust._srgb_inputs()[::7]
    got = rust._srgb_call(lib, t)
    want = np.array([_scalar_encode(libm.powf, v) for v in t], np.uint8)
    assert np.array_equal(got, want)


def test_the_encode_is_used_only_when_powf_is_numpys(fresh_rust):
    need_library()
    x = np.random.default_rng(3).random((40, 30, 3), dtype=np.float32)
    want = rust._srgb_python(x)
    assert np.array_equal(shading._srgb_bytes(x), want)
    rust.configure('on')
    assert np.array_equal(shading._srgb_bytes(x), want)
    same, why = rust._libm[('powf', None)]
    report = rust.libm_report()['powf']
    if same:
        assert report == 'same' and rust.take()['srgb_bytes']['used'] >= 1
    else:  # numpy's float32 power is its own vector code here (Intel SVML on Linux)
        assert 'differ from numpy' in report and rust.take()['srgb_bytes']['python'] >= 1


def test_a_nan_goes_to_python(fresh_rust):
    need_library()
    lib = rust.load()
    with pytest.raises(rust.Unavailable):
        rust._srgb_call(lib, np.array([0.5, np.nan], np.float32))


def test_the_tint_and_a8_bytes_are_unchanged(fresh_rust):
    need_library()
    rng = np.random.default_rng(4)
    rgba = rng.integers(0, 256, (60, 50, 4), dtype=np.uint8)
    rgba[..., 3] = (rng.random((60, 50)) < 0.5) * 255
    nm = rng.integers(0, 256, (60, 50, 3), dtype=np.uint8)
    outs = []
    for mode in ('off', 'on', 'check'):
        rust.configure(mode)
        a = shading.apply_a8_diffuse(rgba, nm, detail_strength=1.0, brightness_percent=60)
        outs.append((a, shading.apply_tint_and_darkening(a, (0.9, 1.0, 1.1), 5, 20, 20, 20, (25, 25))))
    for a, b in outs[1:]:
        assert np.array_equal(a, outs[0][0]) and np.array_equal(b, outs[0][1])
    t = rust.take()['srgb_bytes']
    assert t['different'] == 0
