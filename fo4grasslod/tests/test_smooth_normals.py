"""Normal map filtering (0.2.9.89): the normal maps' mip levels with the sideways tilt averaged
without left and right cancelling (normalmap._smooth_chain, its Rust twin and the WebUI's copy)."""

import argparse

import numpy as np
import pytest

from fo4grasslod import atlas, calibration, canvas_opt, dds, normalmap, rust, visual
from fo4grasslod.dds import bleed_rgb
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings

from test_atlas import _two_models
from test_pipeline_bake import _stage, small_view_raster  # noqa: F401  (autouse fixture)

LOOK = dict(billboard_variants=2.0)


@pytest.fixture()
def fresh_rust():
    rust.reset()
    rust.configure('check')
    yield rust
    rust.reset()
    rust.configure(rust.DEFAULT_MODE)


def _unit(rng, h, w, flat_share=0.0):
    """A map of random directions on the viewer's side (a sideways, b along the card)."""
    a = rng.uniform(-1, 1, (h, w))
    b = rng.uniform(-1, 1, (h, w)) * np.sqrt(1 - a * a)
    flat = rng.random((h, w)) < flat_share
    a[flat], b[flat] = 0.0, 1.0
    return normalmap.encode(a, b)


def test_left_and_right_do_not_cancel():
    # Blades leaning left and right in turn, 0.6 to the side: the plain average faces the viewer,
    # the 0.2.9.88 rule points along the card (the length kept), the smooth one keeps the tilt.
    a = np.where(np.arange(16) % 2 == 0, 0.6, -0.6) * np.ones((8, 1))
    base = normalmap.encode(a, np.zeros_like(a))
    for level in normalmap.mip_chain(base, smooth=True)[1:]:
        la, lb = normalmap.decode(level)
        assert np.allclose(np.abs(la), 0.6, atol=0.01) and np.allclose(lb, 0.0, atol=0.01)
    # A flat map stays flat, with a bake (along it) and without (the card's face).
    for flat in (normalmap.FLAT, normalmap.FLAT_PLAIN):
        m = np.empty((8, 16, 3), np.uint8)
        m[...] = flat
        assert all((x == flat).all() for x in normalmap.mip_chain(m, smooth=True))
    # Every direction stays on the unit sphere, on the viewer's side.
    rng = np.random.default_rng(3)
    for level in normalmap.mip_chain(_unit(rng, 32, 64, 0.2), smooth=True)[1:]:
        la, lb = normalmap.decode(level)
        assert (la * la + lb * lb <= 1.0 + 0.02).all()
    # Where the texels agree it is a plain average of directions.
    ramp = np.linspace(0.1, 0.5, 16) * np.ones((8, 1))
    half = normalmap.decode(normalmap.mip_chain(normalmap.encode(ramp, np.full_like(ramp, 0.5)), smooth=True)[1])
    want_a = (ramp[0, ::2] + ramp[0, 1::2]) / 2
    c = np.sqrt(1 - ramp**2 - 0.25)
    want_c = (c[0, ::2] + c[0, 1::2]) / 2
    n = np.sqrt(want_a**2 + 0.25 + want_c**2)
    assert np.allclose(half[0][0], want_a / n, atol=0.01) and np.allclose(half[1][0], 0.5 / n, atol=0.01)


def test_the_rule_by_the_numbers():
    # One 2 x 2: sideways 0.6, -0.2, 0.3, -0.4 (mean +0.075, size 0.375), along 0.1 each.
    a = np.array([[0.6, -0.2], [0.3, -0.4]])
    b = np.full((2, 2), 0.1)
    base = normalmap.encode(a, b)
    da, db = normalmap.decode(base)
    dc = np.sqrt(np.maximum(1 - da * da - db * db, 0))
    side = np.abs(da).mean() * np.sign(da.mean())
    v = np.array([side, db.mean(), dc.mean()])
    v /= np.linalg.norm(v)
    got = normalmap.mip_chain(base, smooth=True)[1][0, 0]
    assert tuple(got[:2]) == tuple(normalmap.encode(np.array(v[0]), np.array(v[1]))[:2])
    # off: the 0.2.9.88 rule, unchanged
    assert all(np.array_equal(x, y) for x, y in zip(normalmap.mip_chain(base), normalmap._mip_chain(base)))


def test_odd_sizes_follow_the_direct3d_levels():
    rng = np.random.default_rng(5)
    for h, w in ((1, 1), (1, 7), (5, 1), (3, 5), (17, 6)):
        chain = normalmap._smooth_chain(_unit(rng, h, w))
        want = [(h, w)]
        while want[-1] != (1, 1):
            want.append((max(1, want[-1][0] // 2), max(1, want[-1][1] // 2)))
        assert [x.shape[:2] for x in chain] == want


def test_the_rust_twin_is_the_python(fresh_rust):
    if not rust.status()['loaded']:
        pytest.skip('no Rust library here')
    rng = np.random.default_rng(11)
    for case in range(120):
        h, w = int(rng.integers(1, 60)), int(rng.integers(1, 80))
        c = int(rng.integers(2, 5))
        if case % 2:
            img = rng.integers(0, 256, (h, w, c), dtype=np.uint8)  # any bytes, also off the sphere
        else:
            img = np.concatenate([_unit(rng, h, w, 0.3)[..., :2], np.zeros((h, w, c - 2), np.uint8)], axis=2)
        got = rust.data_chain(img, normal=True, smooth=True)
        with rust.python_only():
            want = normalmap._smooth_chain(img)
        assert len(got) == len(want) and all(np.array_equal(x, y) for x, y in zip(got, want)), (case, h, w, c)
    # in check mode the part is tallied apart from the 0.2.9.88 rule's
    rust.configure('check')
    rust.parity_reset()
    normalmap.mip_chain(_unit(rng, 64, 64), smooth=True)
    normalmap.mip_chain(_unit(rng, 64, 64))
    par = rust.parity()
    assert par['normal_chain_smooth']['verdict'] == 'same' and par['normal_chain']['verdict'] == 'same'


def test_the_setting():
    assert VisualSettings().smooth_distant_normals is False  # the plain pipeline default: 0.2.9.88's mips
    assert visual.shipped().smooth_distant_normals is True  # a new build's
    assert 'smooth_distant_normals' in visual.SWITCHES
    assert visual.BY_NAME['smooth_distant_normals'].label == 'Normal map filtering'
    assert visual.from_mapping({'smooth_distant_normals': 'false'}, strict=True).smooth_distant_normals is False
    with pytest.raises(ValueError):
        visual.from_mapping({'smooth_distant_normals': 'maybe'}, strict=True)
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    assert visual.from_args(ap.parse_args([])).smooth_distant_normals is True
    assert visual.from_args(ap.parse_args(['--no-smooth-distant-normals'])).smooth_distant_normals is False
    v = visual.from_mapping({'smooth_distant_normals': 'off', 'normal_map': 'detail'}, strict=True)
    assert visual.from_args(ap.parse_args(visual.cli_arguments(v))) == v
    # the calibration's LOD cards take their mips the same way
    mat = type('M', (), dict(backlight_power=0.5, subsurface_rolloff=0.0, subsurface=False))()
    assert calibration.lod_material(VisualSettings(), mat)['smooth_normals'] is False
    assert calibration.lod_material(visual.shipped(), mat)['smooth_normals'] is True


def _captured(monkeypatch):
    written = {}
    real = canvas_opt.write_bc5_levels

    def spy(p, levels, **k):
        written[p.name] = [np.asarray(x).copy() for x in levels]
        return real(p, levels, **k)

    monkeypatch.setattr(canvas_opt, 'write_bc5_levels', spy)
    monkeypatch.setattr(dds, 'write_bc5_levels', spy)
    monkeypatch.setattr(atlas, 'write_bc5_levels', spy)
    return written


def test_a_build_writes_the_chosen_levels(tmp_path, monkeypatch):
    written = _captured(monkeypatch)
    staged = _stage(tmp_path / 'stage')
    got = {}
    for smooth in (False, True):
        written.clear()
        look = VisualSettings(
            **LOOK, normal_bake='off', normal_map='detail', normal_map_strength=400.0, smooth_distant_normals=smooth
        )
        bake_runtime_textures(
            staged, tmp_path / 'stage', tmp_path / str(smooth), workers=1, quality='high', visual=look
        )
        got[smooth] = {n: lv for n, lv in written.items() if n.endswith('_n.dds') and len(lv) > 1}
        assert got[smooth]
        for levels in got[smooth].values():
            rule = normalmap._smooth_chain if smooth else normalmap._mip_chain
            want = rule(levels[0])
            assert all(np.array_equal(x, y) for x, y in zip(levels, want))
    # the same first level, other mips
    assert got[False].keys() == got[True].keys()
    for n in got[False]:
        assert np.array_equal(got[False][n][0], got[True][n][0])
        assert not all(np.array_equal(x, y) for x, y in zip(got[False][n][1:], got[True][n][1:]))


def test_the_atlas_takes_the_chosen_levels(tmp_path, monkeypatch):
    written = _captured(monkeypatch)
    staged = _two_models(tmp_path / 'stage')
    out = {}
    for smooth in (False, True):
        written.clear()
        info = {}
        look = VisualSettings(**LOOK, build_atlas=True, normal_map='detail', smooth_distant_normals=smooth)
        bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            tmp_path / f'rt{smooth}',
            workers=1,
            quality='medium',
            visual=look,
            preview_root=tmp_path / f'pv{smooth}',
            atlas_info=info,
        )
        assert info['built']
        out[smooth] = written['commonwealth.grass_n.dds']
    assert np.array_equal(out[False][0], out[True][0])
    assert not np.array_equal(out[False][3], out[True][3])
    # below the textures' own levels the whole atlas is reduced by the same rule
    last = len(out[True]) - 1
    tail = normalmap._smooth_chain(out[True][last - 2])
    assert np.array_equal(tail[-1], out[True][-1])


def test_the_calibration_reads_the_chosen_levels():
    rng = np.random.default_rng(2)
    rgba = np.zeros((32, 32, 4), np.uint8)
    rgba[4:28, 4:28] = 200
    plane = calibration.Plane(
        pos=np.array([[-10.0, 0, 0], [10.0, 0, 0], [0, 0, 20.0]]),
        uv=np.array([[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]]),
        tri=np.array([[0, 1, 2]]),
        n=np.array([[0, 1.0, 0]] * 3),
        t=np.array([[1.0, 0, 0]] * 3),
        b=np.array([[0, 0, -1.0]] * 3),
        diffuse=rgba,
        normal=_unit(rng, 32, 32),
        spec=None,
    )
    for smooth in (False, True):
        mat = dict(
            backlight=1.0,
            wrap=0.0,
            spec_factor=0.0,
            gloss_factor=1.0,
            shared_gloss=0.0,
            cutoff=128,
            smooth_normals=smooth,
        )
        _d, n = calibration.LodCards([plane], mat).chains()[0]
        rule = normalmap._smooth_chain if smooth else normalmap._mip_chain
        want = rule(bleed_rgb(np.asarray(plane.normal)[..., :3], rgba[..., 3] > 0))
        assert all(np.array_equal(x, y) for x, y in zip(n.levels, want))
