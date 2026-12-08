"""The proxies in Rust (the cache read, the geometry, the NIFs and the build BA2), each
against its Python twin."""

from __future__ import annotations

import dataclasses
import struct
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import rust, pipeline
from fo4grasslod.gid import CACHE_BLOCK_CELLS, CELL_RE, CELL_SIZE
from fo4grasslod.terrain import TerrainBrightness

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
from fo4grasslod.visual import VisualSettings
from plain_look import plain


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


# ------------------------------------------------------------------------------ half floats
def test_half_floats_round_as_numpy(fresh_rust):
    need_library()
    rng = np.random.default_rng(1)
    # every float16 boundary, and the float32 values next to it and half way between
    h = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(np.float16)
    f = h[np.isfinite(h)].astype(np.float32)
    mids = (f.astype(np.float64)[:-1] + np.diff(f.astype(np.float64)) / 2).astype(np.float32)
    bits = np.concatenate([f.view(np.uint32), mids.view(np.uint32)])
    near = np.concatenate(
        [bits - 1, bits, bits + 1, rng.integers(0, 1 << 32, 1 << 20, dtype=np.uint64).astype(np.uint32)]
    )
    values = np.concatenate(
        [near.view(np.float32), np.array([0.0, -0.0, np.inf, -np.inf, 65520.0, 65504.0], np.float32)]
    )
    with np.errstate(all='ignore'):
        ref = values.astype(np.float16).view(np.uint16)
    got = rust.half(values)
    finite = ~np.isnan(values)
    assert np.array_equal(ref[finite], got[finite])


# ------------------------------------------------------------------------------ the caches
def _write_cell(path: Path, groups, rng):
    """A cache cell with every placement value set: ``groups`` (model, (fit, uniform, lighting),
    blades, blocks). Rotations are random (slope fits included), scales from -0.3 to 0.8."""
    cell_x, cell_y = map(int, CELL_RE.search(path.name).groups())
    data = struct.pack('<I', len(groups))
    for model, flags, count, blocks in groups:
        w = np.zeros((count, 16), np.float32)
        # (relative to the cache block, whose corner is found by truncating toward zero; the half
        # floats round positions to up to 32 units, so they keep off the cell's edge)
        w[:, 0] = (
            rng.uniform(40, 4056, count) + (cell_x - int(cell_x / CACHE_BLOCK_CELLS) * CACHE_BLOCK_CELLS) * CELL_SIZE
        )
        w[:, 1] = (
            rng.uniform(40, 4056, count) + (cell_y - int(cell_y / CACHE_BLOCK_CELLS) * CACHE_BLOCK_CELLS) * CELL_SIZE
        )
        w[:, 2] = rng.uniform(-3000, 9000, count)
        w[:, 3] = rng.uniform(0.0, 1.0, count)
        a = rng.uniform(0, 2 * np.pi, count)
        tilt = rng.uniform(-0.4, 0.4, (count, 2)) * (rng.random(count) < 0.6)[:, None]
        m = np.zeros((count, 3, 3))
        m[:, 0, 0], m[:, 0, 1] = np.cos(a), -np.sin(a)
        m[:, 1, 0], m[:, 1, 1] = np.sin(a), np.cos(a)
        m[:, 2, 2] = 1.0
        m[:, 0, 2], m[:, 1, 2] = tilt[:, 0], tilt[:, 1]
        if rng.random() < 0.3:
            m[rng.random(count) < 0.2] = 0.0  # zero matrices: degenerate frames, -0.0 sums
        # matrix rows are words (4,5,6), (8,9,10), (12,7,11)
        w[:, 4:7] = m[:, 0]
        w[:, 8:11] = m[:, 1]
        w[:, 12], w[:, 7], w[:, 11] = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
        w[:, 13] = rng.uniform(-0.3, 0.8, count)
        name = model.encode('utf-8') + b'\0'
        data += struct.pack('<I', len(name)) + name
        data += struct.pack('<fI', 0.0, 0x1234) + bytes(int(x) for x in flags) + struct.pack('<I', blocks)
        for part in np.array_split(w.astype(np.float16), blocks):
            data += struct.pack('<9I', 0, 0, 0, 0, 0, 0, 0, len(part), 16) + part.astype('<f2').tobytes()
    path.write_bytes(data)


MODELS = [
    MODEL,
    r'Landscape\Grass\FernTall01.nif',  # mixed case: found by its lower-case key
    r'landscape\grass\weedsmall01.nif',
    r'landscape\grass\rockpile01.nif',  # skipped by keyword
    r'landscape\grass\leftout01.nif',  # excluded
]


def _cache(root: Path, seed: int, cells: int = 6):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for _i in range(cells):
        cx, cy = int(rng.integers(-30, 30)), int(rng.integers(-30, 30))
        groups = []
        for m in rng.permutation(MODELS)[: int(rng.integers(1, len(MODELS) + 1))]:
            for _ in range(int(rng.integers(1, 3))):
                flags = (rng.random() < 0.5, rng.random() < 0.7, rng.random() < 0.5)
                groups.append((str(m), flags, int(rng.choice([1, 37, 400, 9000])), int(rng.integers(1, 4))))
        _write_cell(root / f'Commonwealthx{cx:04d}y{cy:04d}.gid', groups, rng)
    return root


def _cards(base, look_terrain=False):
    """The baked card under every model's key (mixed-case keys stay as they are)."""
    out = {}
    for i, m in enumerate(MODELS):
        card = base
        if look_terrain and i % 2 == 0:
            t = TerrainBrightness(0.25 + 0.1 * i, 0.3 + 0.1 * i, 1.0, 0.9)
            card = dataclasses.replace(
                card, terrain=t, variants=tuple(dataclasses.replace(v, terrain=t) for v in card.variants)
            )
        out[m if i == 1 else m.lower()] = card
    return out


def _summary(s):
    d = dataclasses.asdict(s)
    d.pop('worker_selection')  # (free RAM)
    return d


def _build(tmp_path, gids, cards, look, mode, tag, workers=2, events=None):
    rust.configure(mode)
    out = tmp_path / f'{tag}_{mode}'
    summary = pipeline.build_commonwealth(
        gids,
        cards,
        out,
        workers=workers,
        visual=look,
        excluded={MODELS[4]: 'left out'},
        progress=(lambda *a: events.append((a[0], a[1], a[2], a[3], dict(a[4])))) if events is not None else None,
    )
    return summary, (out / 'FO4GrassLOD_Build.ba2').read_bytes()


LOOKS = {
    'shipped': VisualSettings(),
    'plain': plain(normal_bake='off'),
    'wrap': plain(normal_bake='off', light_wrap=30.0, backlight_reference='material', normal_map='detail'),
}


@pytest.mark.parametrize(
    'quality, look, extra',
    [
        ('high', 'shipped', {}),
        ('low', 'plain', {}),
        ('medium', 'wrap', {'terrain': True}),
        ('ultra', 'plain', {}),
        ('high', 'wrap', {'variants': 3.0, 'atlas': True}),
    ],
)
def test_proxies_rust_are_the_python(tmp_path, fresh_rust, quality, look, extra):
    need_library()
    staged = _stage(tmp_path / 'stage')
    vis = LOOKS[look]
    if extra.get('variants') or extra.get('atlas'):
        vis = dataclasses.replace(
            vis, billboard_variants=extra.get('variants', 1.0), build_atlas=extra.get('atlas', False)
        )
    cards, _ = pipeline.bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality=quality, visual=vis
    )
    gids = _cache(tmp_path / 'gids', seed=len(quality) + len(look))
    base = _cards(cards[MODEL], extra.get('terrain', False))
    ev = {'off': [], 'on': []}
    off, a = _build(tmp_path, gids, base, vis, 'off', 'x', events=ev['off'])
    on, b = _build(tmp_path, gids, base, vis, 'on', 'x', events=ev['on'])
    assert a == b and _summary(off) == _summary(on)
    assert ev['off'] == ev['on'] and ev['on']
    assert rust.parity()['proxies']['verdict'] == 'used'
    assert rust.parity()['proxy_cache_read']['verdict'] == 'used'
    rust.parity_reset()
    check, c = _build(tmp_path, gids, base, vis, 'check', 'x', workers=1)
    assert c == a and _summary(check) == _summary(off)
    par = rust.parity()
    assert par['proxies']['verdict'] == 'same' and par['proxy_cache_read']['verdict'] == 'same'
    assert not list((tmp_path / 'x_check').glob('*.rust'))  # the copy is gone
    assert off.skipped_instances > 0 and off.excluded_instances > 0 and off.instances > 0


def test_proxies_with_the_contour_bake_are_built_in_python(tmp_path, fresh_rust):
    need_library()
    staged = _stage(tmp_path / 'stage')
    look = plain()  # Contour
    cards, _ = pipeline.bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='medium', visual=look
    )
    gids = _cache(tmp_path / 'gids', seed=3, cells=2)
    _build(tmp_path, gids, _cards(cards[MODEL]), look, 'on', 'c')
    assert rust.parity()['proxies']['verdict'].startswith('python: the Contour and Lean bakes')


def test_a_model_without_a_card_stops_the_build_as_before(tmp_path, fresh_rust):
    need_library()
    staged = _stage(tmp_path / 'stage')
    look = LOOKS['plain']
    cards, _ = pipeline.bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='medium', visual=look
    )
    gids = _cache(tmp_path / 'gids', seed=4, cells=3)
    some = {k: v for k, v in _cards(cards[MODEL]).items() if 'weed' not in k}
    errors = {}
    for mode in ('off', 'on'):
        with pytest.raises(KeyError) as e:
            _build(tmp_path, gids, some, look, mode, 'k')
        errors[mode] = str(e.value)
    assert errors['on'] == errors['off'] and 'No card for' in errors['on']
    assert not list((tmp_path / 'k_on').glob('*.tmp'))


def test_a_damaged_cache_file_is_reported_as_before(tmp_path, fresh_rust):
    need_library()
    gids = _cache(tmp_path / 'gids', seed=5, cells=2)
    bad = sorted(gids.glob('*.gid'))[0]
    bad.write_bytes(bad.read_bytes()[:-3])
    errors = {}
    for mode in ('off', 'on'):
        rust.configure(mode)
        with pytest.raises((ValueError, struct.error)) as e:
            pipeline._survey_cells(sorted(gids.glob('*.gid')))
        errors[mode] = (type(e.value), str(e.value))
    assert errors['on'] == errors['off']
    assert rust.parity()['proxy_cache_read']['verdict'].startswith('python:')


# ------------------------------------------------------------------- the mips and the bleed
def _image(rng, h, w, c):
    img = rng.integers(0, 256, (h, w, c), dtype=np.uint8)
    if c == 4:
        yy, xx = np.mgrid[0:h, 0:w]
        kind = int(rng.integers(0, 3))
        if kind == 0:
            img[..., 3] = np.where(np.hypot(yy - h / 2, xx - w / 2) < rng.uniform(1, max(h, w)), img[..., 3], 0)
        elif kind == 1:
            img[..., 3] = (rng.random((h, w)) < rng.random()).astype(np.uint8) * rng.choice([1, 127, 128, 255])
    return img


def _same_levels(a, b):
    return len(a) == len(b) and all(p.dtype == q.dtype and np.array_equal(p, q) for p, q in zip(a, b))


def test_the_bleed_and_the_mip_chains_rust_are_the_python(fresh_rust):
    need_library()
    from fo4grasslod import cardfit, dds, normalmap

    rng = np.random.default_rng(11)
    for i in range(120):
        h = int(rng.choice([1, 2, 3, 5, 8, 17, 64, 100, 256]))
        w = int(rng.choice([1, 2, 4, 7, 16, 31, 64, 128]))
        base = _image(rng, h, w, 4)
        threshold = int(rng.choice([1, 96, 128, 255]))
        border, bleed = bool(i % 3 == 0), bool(i % 5 != 0)
        erase = None
        if not border and i % 2:
            polys = [rng.uniform(-0.3, 1.3, (int(rng.choice([3, 4])), 2)) for _ in range(2)]
            erase = cardfit.footprint_eraser(polys, threshold=threshold)
        ref = dds._mip_chain(base, threshold, border, bleed, erase)
        masks = None if border or erase is None else [erase(a, b) for a, b in rust.chain_sizes(h, w)[1:]]
        assert _same_levels(ref, rust.mip_chain(base, threshold, border, masks, bleed, dds.BLEED_STEPS)), (h, w, i)
        data = _image(rng, h, w, int(rng.choice([2, 3, 4])))
        assert _same_levels(dds._bc5_mip_chain(data), rust.data_chain(data, normal=False))
        assert _same_levels(normalmap._mip_chain(data), rust.data_chain(data, normal=True))
        known = base[..., 3] > 0
        if known.any() and not known.all():
            view = base[..., :3]  # a view of the RGBA: texels 4 bytes apart
            assert np.array_equal(dds._bleed_rgb(view, known, 8), rust.bleed(view, known, 8))
    # through the public functions: the Python's results, every part 'same'
    base = _image(rng, 128, 64, 4)
    with rust.python_only():
        ref = dds._mip_chain(base, 128, False, True, None)
    rust.parity_reset()
    assert _same_levels(dds.mip_chain(base, threshold=128), ref)
    normalmap.mip_chain(_image(rng, 64, 64, 3))
    dds.bc5_mip_chain(_image(rng, 64, 32, 3))
    par = rust.parity()
    for part in ('mip_chain', 'normal_chain', 'bc5_chain'):
        assert par[part]['verdict'] == 'same', (part, par[part])
    # the Python twin of the chain bleeds in Python: no nested Rust call is counted
    assert 'bleed' not in par


def test_a_twin_runs_its_python_with_the_rust_code_off(fresh_rust):
    need_library()
    seen = []

    def python():
        seen.append(rust.mode())
        return 1

    assert rust.twin('x', lambda: 2, python) == 1 and seen == ['off']  # (the reference is Python throughout)
    assert rust.parity()['x']['verdict'].startswith('DIFFERENT')
    rust.configure('on')
    assert rust.twin('y', lambda: 2, python) == 2
    with rust.python_only():
        assert rust.mode() == 'off' and rust.twin('z', lambda: 2, python) == 1
    assert rust.mode() == 'on' and seen[-1] == 'off'
