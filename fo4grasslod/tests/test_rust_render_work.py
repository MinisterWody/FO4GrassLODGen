"""The render's CPU work in Rust (card trim, the diffuse resolve, the material maps, the
ambient occlusion reduce and the visible bounds), each against its Python twin, and the tallies
the workers hand back."""

from __future__ import annotations

import numpy as np
import pytest

from fo4grasslod import ao, canvas_opt, cardfit, dds, rust, pipeline
from fo4grasslod.visual import VisualSettings

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)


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


# ------------------------------------------------------------------------------ the tallies
def test_tallies_add_up_across_workers(fresh_rust):
    rust.tally('card_trim', 'same', 0.5, 0.1)
    rust.tally('card_trim', 'different', 0.5, 0.1, detail='polygon[0]')
    rust.tally('material_maps', 'python', 0.2, 0.0, detail='image layout')
    handed = rust.take()
    assert rust.take() == {}
    assert handed['card_trim']['calls'] == 2 and handed['card_trim']['first_difference'] == 'polygon[0]'
    rust.tally('card_trim', 'same', 1.0, 0.2)
    rust.merge(handed)
    rust.merge({'card_trim': {'calls': 1, 'used': 1, 'rust_seconds': 0.3}})
    par = rust.parity()
    assert par['card_trim']['verdict'].startswith('DIFFERENT') and '1 of 4' in par['card_trim']['verdict']
    assert par['card_trim']['calls'] == 4 and par['card_trim']['same'] == 2 and par['card_trim']['used'] == 1
    assert par['material_maps']['verdict'].startswith('python') and 'image layout' in par['material_maps']['verdict']
    assert any(line.startswith('[rust] card trim: DIFFERENT') for line in rust.lines())
    rust.parity_reset()
    rust.tally('diffuse_resolve', 'same')
    assert rust.parity()['diffuse_resolve']['verdict'] == 'same'
    rust.parity_reset()
    rust.tally('diffuse_resolve', 'used', rust_seconds=0.1)
    assert rust.parity()['diffuse_resolve']['verdict'] == 'used'


# ------------------------------------------------------------------------------- card trim
def _mask(rng, h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), bool)
    for _ in range(int(rng.integers(1, 5))):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(1, h / 2 + 1), rng.uniform(1, w / 2 + 1)
        m |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
    for _ in range(int(rng.integers(0, 8))):  # blades
        x0, ang, length = rng.uniform(0, w), rng.uniform(-0.6, 0.6), rng.uniform(h / 4, h)
        t = np.linspace(0, 1, 300)
        m[
            np.clip((h - 1 - np.cos(ang) * length * t).astype(int), 0, h - 1),
            np.clip((x0 + np.sin(ang) * length * t).astype(int), 0, w - 1),
        ] = True
    if rng.random() < 0.3:
        m |= rng.random((h, w)) < 0.002  # stray texels
    return m


def _same_fit(a, b):
    if a is None or b is None:
        return a is None and b is None
    return (
        a.shape == b.shape
        and np.array_equal(a.polygon, b.polygon)
        and a.area == b.area
        and np.array_equal(a.drop, b.drop)
        and a.erased == b.erased
        and a.cost == b.cost
    )


@pytest.mark.parametrize('seed', [1, 2])
def test_card_trim_rust_is_the_python(fresh_rust, seed):
    need_library()
    rng = np.random.default_rng(seed)
    sizes = [(64, 64), (128, 64), (256, 128), (256, 256), (512, 256)]
    for i in range(14):
        h, w = sizes[i % len(sizes)]
        opaque = _mask(rng, h, w)
        shape = ('triangle', 'quad', 'rect')[i % 3]
        lam = float(rng.choice([32.0, 16.0, 8.0]))
        threshold = int(rng.choice([96, 128, 200]))
        erase = bool(i % 4)
        rust.configure('on')
        got = cardfit.trimmed_fit(opaque, shape, lam, threshold=threshold, erase=erase)
        rust.configure('off')
        ref = cardfit.trimmed_fit(opaque, shape, lam, threshold=threshold, erase=erase)
        assert _same_fit(ref, got), (seed, i, h, w, shape, lam)
    # check mode runs both and keeps the Python's
    rust.configure('check')
    rust.parity_reset()
    opaque = _mask(rng, 256, 256)
    fit = cardfit.trimmed_fit(opaque, 'triangle', 16.0)
    rust.configure('off')
    assert _same_fit(fit, cardfit.trimmed_fit(opaque, 'triangle', 16.0))
    assert rust.parity()['card_trim']['verdict'] == 'same'


def test_card_trim_falls_back_to_python_without_the_library(fresh_rust, monkeypatch):
    monkeypatch.setenv(rust.ENV, '0')
    rust.reset()
    rust.configure('on')
    opaque = _mask(np.random.default_rng(3), 64, 64)
    fit = cardfit.trimmed_fit(opaque, 'quad', 16.0)
    assert fit is None or fit.shape == 'quad'
    assert 'card_trim' not in rust.parity()  # Rust code off: nothing to compare


# --------------------------------------------------------------- the resolve and the maps
def _rgba(rng, h, w):
    img = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.hypot((yy - h / 2) / (h / 2.2), (xx - w / 2) / (w / 2.5))
    img[..., 3] = np.clip(np.round((1.2 - blob) * 400), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img[..., 3] = np.where(rng.random((h, w)) < 0.2, 0, img[..., 3])
    return img


def test_resolve_rust_is_the_python(fresh_rust):
    need_library()
    rng = np.random.default_rng(5)
    cases = [
        ((300, 200), (77, 51)),
        ((257, 130), (64, 64)),
        ((64, 64), (48, 48)),
        ((90, 33), (90, 11)),
        ((31, 77), (8, 77)),
        ((40, 40), (80, 60)),
        ((1, 5), (1, 2)),
        ((513, 389), (128, 97)),
    ]
    for (h, w), (height, width) in cases:
        big = _rgba(rng, h + 3, w + 5)
        crop = big[2 : 2 + h, 1 : 1 + w]  # a view, as bake_view gives it
        for threshold, boost in ((128, 1.0), (96, 0.0), (200, 0.37), (0, 1.0), (255, 0.5)):
            ref, ref_alpha = dds._resolve_any(crop, width, height, threshold, boost)
            got, got_alpha = rust.resolve(crop, width, height, float(threshold), dds._boost_table(boost))
            assert np.array_equal(ref, got) and np.array_equal(ref_alpha, got_alpha), (
                (h, w),
                (height, width),
                threshold,
            )
    # through the public function, in check mode: the Python's result and a 'same' tally
    crop = _rgba(rng, 200, 150)
    matched = []
    out = dds.resolve_fant_keep_coverage_x4_any(crop, 47, 61, threshold=128, boost=1.0, matched=matched)
    assert np.array_equal(out, dds._resolve_any(crop, 47, 61, 128, 1.0)[0]) and len(matched) == 1
    assert rust.parity()['diffuse_resolve']['verdict'] == 'same'
    # sizes that divide keep the Python's exact average (no Rust call)
    rust.parity_reset()
    dds.resolve_fant_keep_coverage_x4_any(_rgba(rng, 128, 64), 32, 16)
    assert 'diffuse_resolve' not in rust.parity()


def test_material_maps_occlusion_and_bounds_rust_are_the_python(fresh_rust):
    need_library()
    rng = np.random.default_rng(6)
    for rh, rw, box, cw, ch in (
        (256, 256, (10, 20, 240, 200), 57, 45),
        (256, 256, (0, 0, 256, 256), 64, 64),
        (300, 180, (3, 7, 180, 290), 177, 283),  # as large as the box: Pillow crops
        (128, 96, (5, 0, 96, 128), 30, 128),
        (64, 64, (0, 0, 1, 1), 1, 1),
    ):
        diffuse = _rgba(rng, rh, rw)
        normal = rng.integers(0, 256, (rh, rw, 3), dtype=np.uint8)
        specular = rng.integers(0, 256, (rh, rw, 4), dtype=np.uint8)[..., :3]  # a view
        openness = rng.integers(0, 256, (rh, rw), dtype=np.uint8)
        fbox = tuple(float(v) for v in box)
        ref = canvas_opt._material_maps(diffuse, normal, specular, fbox, cw, ch)
        got = rust.material_maps(diffuse, normal, specular, fbox, cw, ch)
        assert all(np.array_equal(a, b) for a, b in zip(ref, got)), (rh, rw, box)
        assert np.array_equal(
            ao._openness(diffuse, openness, fbox, cw, ch), rust.occlusion(diffuse, openness, fbox, cw, ch)
        )
    for alpha in (np.zeros((40, 30), np.uint8), (rng.random((50, 70)) < 0.01).astype(np.uint8) * 9):
        raster = np.zeros(alpha.shape + (4,), np.uint8)
        raster[..., 3] = alpha
        raster[0, 0, :3] = 255  # colour does not count
        rust.configure('off')
        ref = canvas_opt._alpha_bounds(raster)
        rust.configure('check')
        assert rust.alpha_bounds(raster) == ref
        assert canvas_opt.visible_content(raster, 2.0, 3.0) == canvas_opt.visible_content(raster, 2.0, 3.0)
    assert rust.parity()['visible_bounds']['verdict'] == 'same'


# ------------------------------------------------------------------ a bake in check mode
@pytest.mark.real_processes
def test_a_bake_in_check_mode_tallies_every_part_and_agrees(tmp_path, fresh_rust):
    need_library()
    staged = _stage(tmp_path / 'stage')
    look = VisualSettings(billboard_variants=2.0, card_trim='strong', ambient_occlusion=50.0)
    rust.parity_reset()
    out = {}
    for workers in (1, 2):
        cards, bakes = pipeline.bake_runtime_textures(
            staged, tmp_path / 'stage', tmp_path / f'w{workers}' / 'rt', workers=workers, quality='high', visual=look
        )
        out[workers] = (cards, bakes)
    assert out[1] == out[2]
    par = rust.parity()
    for part in ('card_trim', 'diffuse_resolve', 'material_maps', 'occlusion', 'visible_bounds'):
        assert par[part]['verdict'] == 'same', (part, par[part])
        assert par[part]['calls'] >= 2
    # the workers handed theirs back: twice the one-worker count
    assert par['visible_bounds']['calls'] % 2 == 0


def test_the_bake_in_on_mode_is_the_bake_in_off_mode(tmp_path, fresh_rust):
    need_library()
    staged = _stage(tmp_path / 'stage')
    look = VisualSettings(billboard_variants=2.0, card_trim='medium', ambient_occlusion=40.0)
    got = {}
    for mode in ('on', 'off'):
        rust.configure(mode)
        root = tmp_path / mode
        cards, bakes = pipeline.bake_runtime_textures(
            staged, tmp_path / 'stage', root / 'rt', workers=1, quality='high', visual=look
        )
        files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}
        got[mode] = (cards, bakes, files)
    assert got['on'][0] == got['off'][0] and got['on'][1] == got['off'][1]
    assert got['on'][2] == got['off'][2] and got['on'][2]
