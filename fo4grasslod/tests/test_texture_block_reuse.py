"""The faster row plan, the atlas's block reuse and the BC7 check's smaller rounds;
every texture's distinct blocks go to texconv once.

- ``variants.plan_row``: the same layouts, orders and counts as 0.2.9.47's code (kept here).
- ``bcreuse``: the atlas's base level is assembled from blocks texconv already compressed into
  the models' own files; a texture's repeated blocks, and those of the BC7 check's round before,
  are not given to texconv again; every Rust code setting writes the same files.
- With the shared smooth/spec map the BC7 check writes no _s file.
"""

from __future__ import annotations

import itertools
import math
import struct
import sys
from dataclasses import replace

import numpy as np
import pytest

from fo4grasslod import atlas, bcreuse, dds, rust, texconv, variants
from fo4grasslod.naming import ATLAS_TEXTURE, SHARED_NORMAL_TEXTURE
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings
from test_atlas import _two_models
from test_grasscull import scene  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(rust.load() is None, reason='the Rust library is not built here')
STANDIN = pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in is a Python script, not an .exe')


# ----------------------------------------------------------------------------- the row plan
def _old_borrowed_matrix(alphas, uvs, threshold=128):
    """The earlier borrowed_matrix (the mask over the whole box)."""
    n = len(alphas)
    h, w = np.asarray(alphas[0]).shape[:2]
    reach = n - 1
    out = np.zeros((n, n, 2 * n - 1), np.int64)
    opaque = [np.asarray(a) >= threshold for a in alphas]
    for k in range(n):
        box = variants._card_box(uvs[k], w, h, reach)
        if box is None:
            m = variants._card_mask(uvs[k], w, h, reach)
            box = (0, (2 * reach + 1) * w, 0, h)
        else:
            m = variants._card_mask_box(uvs[k], w, h, reach, box)
        bx0, bx1, by0, by1 = box
        for d in range(-reach, reach + 1):
            if d == 0:
                continue
            s0 = (reach + d) * w
            lo, hi = max(s0, bx0), min(s0 + w, bx1)
            if lo >= hi or by0 >= by1:
                continue
            part = m[:, lo - bx0 : hi - bx0]
            if not part.any():
                continue
            for j in range(n):
                if j != k:
                    out[k, j, d + reach] = int((part & opaque[j][by0:by1, lo - s0 : hi - s0]).sum())
    return out


def _old_best_order(b):
    """The earlier _best_order (the orders made on every call)."""
    n = b.shape[0]
    reach = n - 1
    orders = np.array(list(itertools.permutations(range(n))), np.int64)
    slots = np.argsort(orders, axis=1)
    k, j = np.nonzero(~np.eye(n, dtype=bool))
    scores = b[k[None, :], j[None, :], slots[:, j] - slots[:, k] + reach].sum(axis=1)
    best = int(np.argmin(scores))
    return int(scores[best]), tuple(int(x) for x in orders[best])


def _row(rng, n, h, w):
    alphas = []
    for _ in range(n):
        a = np.zeros((h, w), np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w * rng.uniform(0.2, 0.8), h * rng.uniform(0.3, 0.8)
        m = ((xx - cx) / (w * rng.uniform(0.1, 0.6))) ** 2 + ((yy - cy) / (h * rng.uniform(0.1, 0.7))) ** 2 < 1
        a[m] = rng.integers(0, 256, int(m.sum()))
        alphas.append(a)
    uvs = []
    for _ in range(n):
        if rng.random() < 0.4:
            uvs.append(tuple((float(rng.uniform(-0.4, 1.4)), float(rng.uniform(-0.1, 1.1))) for _ in range(3)))
        else:
            x0, x1 = rng.uniform(-0.3, 0.2), rng.uniform(0.8, 1.3)
            y0, y1 = rng.uniform(-0.1, 0.2), rng.uniform(0.8, 1.1)
            uvs.append(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    return alphas, uvs


def test_row_plan_is_the_old_one():
    rng = np.random.default_rng(48)
    for trial in range(150):
        n = int(rng.integers(2, 9))
        h, w = int(rng.choice([8, 16, 32])), int(rng.choice([8, 16, 24, 32]))
        alphas, uvs = _row(rng, n, h, w)
        if trial % 7 == 0:
            uvs[0] = ((0.5, 0.5),) * 4  # a card without area: the whole mask
        if trial % 11 == 0:
            uvs[-1] = ((-3.0, 0.0), (4.0, 0.0), (4.0, 1.0), (-3.0, 1.0))  # over several neighbours
        thr = int(rng.choice([1, 128, 255]))
        b = variants.borrowed_matrix(alphas, uvs, thr)
        assert np.array_equal(b, _old_borrowed_matrix(alphas, uvs, thr))
        assert variants._best_order(b) == _old_best_order(b)
        ties = rng.integers(0, 3, b.shape).astype(np.int64)  # many equal scores: the first must win
        ties[np.arange(n), np.arange(n), :] = 0
        assert variants._best_order(ties) == _old_best_order(ties)


def test_order_tables_cover_every_order():
    for n in range(2, variants.MAX_VARIANTS + 1):
        orders, at = variants._order_tables(n)
        assert orders.shape == (math.factorial(n), n) and at.shape == (len(orders), n * (n - 1))
        assert at.dtype == np.int16 and int(at.max()) < n * n * (2 * n - 1)
    assert variants._order_tables(8)[0] is variants._order_tables(8)[0]  # made once


# ----------------------------------------------------------------------------- block reuse
def _block_bytes(texels64: np.ndarray) -> np.ndarray:
    """A stand-in codec: 16 bytes of every block from its 64 texel bytes alone."""
    words = np.ascontiguousarray(texels64).view(np.uint64)
    out = []
    for salt in (0x243F6A8885A308D3, 0x13198A2E03707344):
        k = np.full(len(words), salt, np.uint64)
        for i in range(words.shape[1]):
            k = (k ^ words[:, i]) * np.uint64(0x9E3779B97F4A7C15)
            k ^= k >> np.uint64(31)
        out.append(k)
    return np.stack(out, 1).astype('<u8').view(np.uint8).reshape(-1, 16)


def _encode(level: np.ndarray) -> bytes:
    lv = level
    ph, pw = (-lv.shape[0]) % 4, (-lv.shape[1]) % 4
    if ph or pw:
        lv = np.pad(lv, ((0, ph), (0, pw), (0, 0)), mode='edge')
    view = bcreuse.block_view(texconv.rgba(lv))
    return _block_bytes(np.ascontiguousarray(view).reshape(-1, 64)).tobytes()


class _FakeTexconv:
    """encode_textures with _encode, counting the levels and blocks it was given."""

    def __init__(self, change=None):
        self.runs = []
        self.change = change

    def __call__(self, textures, fmt):
        self.runs.append([lv.shape[:2] for levels in textures for lv in levels])
        out = [[_encode(lv) for lv in levels] for levels in textures]
        if self.change is not None:
            out = self.change(out)
        return out


def _scene(rng, channels=4):
    """A 64 x 96 base level with two 'model textures' at aligned places, and their own files' blocks."""
    level = np.zeros((64, 96, channels), np.uint8)
    a = rng.integers(0, 256, (32, 40, channels), dtype=np.uint8)
    b = rng.integers(0, 256, (16, 32, channels), dtype=np.uint8)
    b[:, :8] = 7  # a few equal blocks
    level[4:36, 8:48] = a
    level[40:56, 60:92] = b
    known = np.zeros((16, 24), bool)
    blocks = np.zeros((16, 24, 16), np.uint8)
    samples = []
    for img, (y, x) in ((a, (4, 8)), (b, (40, 60))):
        h4, w4 = img.shape[0] // 4, img.shape[1] // 4
        known[y // 4 : y // 4 + h4, x // 4 : x // 4 + w4] = True
        blocks[y // 4 : y // 4 + h4, x // 4 : x // 4 + w4] = np.frombuffer(_encode(img), np.uint8).reshape(h4, w4, 16)
        samples += bcreuse.pick_samples(img, np.ones((h4, w4), bool), y // 4, x // 4)
    return level, bcreuse.Reuse(known, blocks, np.array(samples, np.intp).reshape(-1, 2))


def _chain(level):
    out = [level]
    while out[-1].shape[0] > 1 or out[-1].shape[1] > 1:
        lv = out[-1]
        out.append(np.ascontiguousarray(lv[::2, ::2]))
    return out


def test_strip_and_distinct_blocks():
    rng = np.random.default_rng(1)
    rows = rng.integers(0, 256, (5000, 64), dtype=np.uint8)
    rows[::3] = rows[0]  # repeats
    img = bcreuse.strip_image(rows)
    assert img.shape == (8, 4 * 2500, 4)  # two rows of 2,500 blocks (as narrow as they fit)
    assert bcreuse.strip_image(rows[:4097]).shape == (8, 4 * 2049, 4)
    assert bcreuse.strip_image(np.concatenate([rows] * 4)).shape == (20, 4 * 4000, 4)
    back = np.ascontiguousarray(bcreuse.block_view(img)).reshape(-1, 64)
    assert np.array_equal(back[:5000], rows) and not back[5000:].any()
    uniq, inverse = bcreuse._distinct(rows)
    assert np.array_equal(uniq[inverse], rows) and len(uniq) == len({r.tobytes() for r in rows})
    assert bcreuse.strip_image(rows[:0]).shape == (4, 4, 4)
    rows[1::7] = 0  # the room between textures
    uniq, inverse = bcreuse._distinct(rows)
    assert np.array_equal(uniq[inverse], rows) and len(uniq) == len({r.tobytes() for r in rows})
    assert not uniq[0].any()


def test_distinct_keeps_every_block_when_keys_collide(monkeypatch):
    rng = np.random.default_rng(2)
    rows = rng.integers(0, 256, (300, 64), dtype=np.uint8)
    rows[::2] = rows[0]
    rows[5] = 0
    monkeypatch.setattr(bcreuse, '_KEY', np.zeros(8, np.uint64))  # every key the same
    uniq, inverse = bcreuse._distinct(rows)
    assert np.array_equal(uniq[inverse], rows) and len(uniq) == 1 + (len(rows) - 1)


@pytest.mark.parametrize('channels', [4, 3])
@pytest.mark.parametrize('mode', ['check', 'on'])
def test_reuse_gives_the_whole_texture(monkeypatch, mode, channels):
    rng = np.random.default_rng(channels)
    level, reuse = _scene(rng, channels)
    fake = _FakeTexconv()
    monkeypatch.setattr(dds._texconv, 'encode_textures', fake)
    monkeypatch.setattr(dds._texconv, 'encode_levels', lambda mips, fmt: fake([mips], fmt)[0])
    mips = _chain(level)
    rust.configure(mode)
    rust.parity_reset()
    got = dds._encode_reusing(mips, 'bc7' if channels == 4 else 'bc5', reuse)
    assert got == [_encode(lv) for lv in mips]
    t = rust.parity()[dds.REUSE_PART]
    assert t['calls'] == 1 and t['same' if mode == 'check' else 'used'] == 1
    if mode == 'on':
        # (the base level itself never went to texconv: a probe level, the strip of the gaps and
        # samples, and the strip of the smaller levels' distinct blocks)
        assert all(shape != level.shape[:2] for shape in fake.runs[0]) and len(fake.runs[0]) == 3
        h, w = fake.runs[0][1]
        assert h * w // 16 < (~reuse.known).sum()  # each distinct block once
    rust.parity_reset()


def test_reuse_falls_back_when_texconv_gives_other_bytes(monkeypatch):
    rng = np.random.default_rng(3)
    level, reuse = _scene(rng)
    reuse.blocks[reuse.known] ^= 0x5A  # as if the models' files came from another codec
    fake = _FakeTexconv()
    monkeypatch.setattr(dds._texconv, 'encode_textures', fake)
    monkeypatch.setattr(dds._texconv, 'encode_levels', lambda mips, fmt: fake([mips], fmt)[0])
    mips = _chain(level)
    rust.configure('on')
    rust.parity_reset()
    got = dds._encode_reusing(mips, 'bc7', reuse)
    assert got == [_encode(lv) for lv in mips]
    t = rust.parity()[dds.REUSE_PART]
    assert t['python'] == 1 and 'other bytes' in t['reason']
    rust.configure('check')
    rust.parity_reset()
    dds._encode_reusing(mips, 'bc7', reuse)
    t = rust.parity()[dds.REUSE_PART]
    assert t['different'] == 1 and 'reused' in t['first_difference']
    rust.parity_reset()  # (the conftest check: this difference was made on purpose)


def test_file_blocks_reads_only_its_own_kind(tmp_path, monkeypatch):
    fake = _FakeTexconv()
    monkeypatch.setattr(dds._texconv, 'encode_textures', fake)
    monkeypatch.setattr(dds._texconv, 'encode_levels', lambda mips, fmt: fake([mips], fmt)[0])
    monkeypatch.setattr(dds._texconv, '_PATH', 'texconv')
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (16, 24, 4), dtype=np.uint8)
    dds.write_dxt5_levels(tmp_path / 'd.dds', _chain(img))
    dds.write_bc5_levels(tmp_path / 'n.dds', _chain(img[..., :3]))
    got = bcreuse.file_blocks(tmp_path / 'd.dds', 24, 16, 'bc7')
    assert got.shape == (4, 6, 16) and got.tobytes() == _encode(img)
    assert bcreuse.file_blocks(tmp_path / 'n.dds', 24, 16, 'bc5').tobytes() == _encode(img[..., :3])
    assert bcreuse.file_blocks(tmp_path / 'd.dds', 24, 16, 'bc5') is None
    assert bcreuse.file_blocks(tmp_path / 'd.dds', 16, 24, 'bc7') is None
    assert bcreuse.file_blocks(tmp_path / 'missing.dds', 24, 16, 'bc7') is None
    raw = (tmp_path / 'd.dds').read_bytes()
    (tmp_path / 'short.dds').write_bytes(raw[:200])
    assert bcreuse.file_blocks(tmp_path / 'short.dds', 24, 16, 'bc7') is None


def _atlas_bake(tmp_path, monkeypatch, name, mode, lift, **look):
    import bc7_standin

    exe, log = bc7_standin.install(tmp_path, monkeypatch, lift)
    staged = _two_models(tmp_path / 'stage')
    rust.configure(mode)
    rust.parity_reset()
    texconv.configure(str(exe))
    try:
        info = {}
        bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            tmp_path / name / 'rt',
            workers=1,
            quality='high',
            base_size=32,
            visual=VisualSettings(build_atlas=True, card_trim='strong', billboard_variants=2.0, **look),
            preview_root=tmp_path / name / 'pv',
            atlas_info=info,
        )
    finally:
        texconv.configure(None)
    parts = rust.parity()
    files = {p.relative_to(tmp_path / name / 'rt'): p.read_bytes() for p in (tmp_path / name / 'rt').rglob('*.dds')}
    pv = tmp_path / name / 'pv'
    files.update({('preview', p.relative_to(pv)): p.read_bytes() for p in pv.rglob('*.dds')})
    _atlas_bake.again = parts.get(dds.AGAIN_PART)
    return info, files, parts.get(dds.REUSE_PART), pv


@STANDIN
@pytest.mark.parametrize('look', [dict(normal_map='detail', lod_specular=0.0), dict(normal_map='off')])
def test_atlas_is_the_same_in_every_setting(tmp_path, monkeypatch, look):
    # The stand-in brings back texels at alpha 24 and above, so the BC7 check erases texels the
    # normal maps were written with: their files then differ from the atlas in places.
    out, again = {}, {}
    for m in ('off', 'check', 'on'):
        out[m] = _atlas_bake(tmp_path, monkeypatch, m, m, 24, **look)
        again[m] = _atlas_bake.again
    info = out['off'][0]
    # (the models' own textures, written again by the BC7 check with their unchanged blocks kept)
    assert again['off'] is None
    assert again['check']['same'] == again['check']['calls'] > 0 and not again['check']['different']
    assert again['on']['used'] == again['check']['calls']
    assert info['built']
    names = {ATLAS_TEXTURE.split('\\')[-1], SHARED_NORMAL_TEXTURE.split('\\')[-1]}
    assert names <= {p.name for p in out['off'][1] if not isinstance(p, tuple)}
    assert out['check'][1] == out['off'][1] and out['on'][1] == out['off'][1]
    textures = 2  # the diffuse, and the normal map or the atlas's own _s
    assert out['off'][2] is None
    assert out['check'][2]['same'] == textures and out['check'][2]['calls'] == textures
    assert out['on'][2]['used'] == textures
    rust.configure(rust.DEFAULT_MODE)
    rust.parity_reset()


@STANDIN
def test_erased_texels_are_kept_for_the_normal_reuse(tmp_path, monkeypatch):
    _info, _files, _part, pv = _atlas_bake(tmp_path, monkeypatch, 'lift', 'check', 24, normal_map='detail')
    unseen = [np.load(p)['unseen'] for p in pv.rglob('*.npz')]
    assert unseen and any(len(u) for u in unseen)
    rust.configure(rust.DEFAULT_MODE)
    rust.parity_reset()


@STANDIN
def test_bc7_check_writes_no_specular_with_the_shared_map(tmp_path, monkeypatch):
    _info, files, _part, pv = _atlas_bake(tmp_path, monkeypatch, 'shared', 'check', 24, lod_specular=0.0)
    assert not list(pv.rglob('*_s.dds'))  # (before 0.2.9.48: one for every texture compressed again)
    assert any(p.name == 'commonwealth.grass_s.dds' for p in files if not isinstance(p, tuple))  # the shared map
    rust.configure(rust.DEFAULT_MODE)
    rust.parity_reset()


def test_texconv_runs_of_a_batch_overlap(tmp_path, monkeypatch):
    import threading
    import time

    seen, active, peak = [], [0], [0]
    lock = threading.Lock()

    def slow(textures, fmt):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)
        with lock:
            active[0] -= 1
            seen.append(fmt)
        return [[_encode(lv) for lv in levels] for levels in textures]

    monkeypatch.setattr(dds._texconv, 'encode_textures', slow)
    monkeypatch.setattr(dds._texconv, '_PATH', 'texconv')
    img = np.full((8, 8, 4), 200, np.uint8)
    with dds.texconv_batch():
        dds.write_dxt5_levels(tmp_path / 'a.dds', _chain(img))
        dds.write_bc5_levels(tmp_path / 'a_n.dds', _chain(img[..., :3]))
    assert sorted(seen) == ['bc5', 'bc7'] and peak[0] == 2
    assert struct.unpack_from('<I', (tmp_path / 'a.dds').read_bytes(), 128)[0] == 98
    assert (tmp_path / 'a_n.dds').read_bytes()[84:88] == b'BC5U'


def test_reuse_skips_misaligned_or_unknown_files(tmp_path):
    rng = np.random.default_rng(9)
    level = rng.integers(0, 256, (32, 32, 4), dtype=np.uint8)
    plan = atlas.AtlasPlan(32, 32, {'a': (4, 4), 'b': (18, 20)}, {'a': (8, 8), 'b': (8, 8)}, 4)
    tiles = [
        atlas.AtlasTile('a', level[4:12, 4:12].copy(), np.zeros((8, 8, 3), np.uint8), []),
        atlas.AtlasTile('b', level[20:28, 18:26].copy(), np.zeros((8, 8, 3), np.uint8), []),
    ]
    (tmp_path / 'a.dds').write_bytes(b'not a texture')
    got = atlas._base_reuse(plan, tiles, level, lambda t: (tmp_path / f'{t.texture}.dds', 'bc7'))
    assert got is None  # a's file is not a texture and b sits off the block grid
    tiles2 = [replace(tiles[0], unseen=None)]
    assert atlas._model_normal_base(tiles2[0]) is False


# ----------------------------------------------------------------------------- the staging pool
def _report_without_time(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != 'seconds'}


def test_generation_and_culling_on_one_staging_pool(tmp_path, scene):  # noqa: F811
    """Generation, then culling, on the same two workers: the files and reports of workers of
    their own."""
    import test_grasscull as TCU
    from test_grassgen import master_plugin, override_plugin

    from fo4grasslod import grasscull as gc
    from fo4grasslod import grassgen, stagepool

    data = tmp_path / 'Data'
    data.mkdir()
    (data / 'Test.esm').write_bytes(master_plugin())
    (data / 'Override.esp').write_bytes(override_plugin())
    names = ['Test.esm', 'Override.esp']
    state = grassgen.read_load_order(names, {n.lower(): str(data / n) for n in names}, log=lambda m: None)
    st = grassgen.GrassSettings()
    stage, gids, models = scene
    rows = [TCU.BOX_ROW, (TCU.BOX, 0, (2500, 2500, 149), 0, 1.0)]

    def cull(out, **kw):
        return gc.cull_cache(
            gids,
            out,
            TCU.placed(models, rows),
            {},
            [],
            gc.RaycastSettings(width=8.0),
            model_root=stage,
            fetch=lambda r: None,
            log=lambda m: None,
            **kw,
        )

    own_gen = grassgen.generate_cache(state, tmp_path / 'g_own', st, {}, workers=2, log=lambda m: None)
    own_cull = cull(tmp_path / 'c_own', workers=2)
    pool = stagepool.StagingPool(2)
    try:
        gen = grassgen.generate_cache(state, tmp_path / 'g_pool', st, {}, workers=1, log=lambda m: None, pool=pool)
        culled = cull(tmp_path / 'c_pool', workers=1, pool=pool)
        again = cull(tmp_path / 'c_again', workers=1, pool=pool)  # a second context on the same workers
    finally:
        pool.close()
    assert _report_without_time(gen) == _report_without_time(own_gen)
    for a, b in (('g_own', 'g_pool'), ('c_own', 'c_pool'), ('c_own', 'c_again')):
        fa = sorted(p.name for p in (tmp_path / a).glob('*.gid'))
        assert fa and fa == sorted(p.name for p in (tmp_path / b).glob('*.gid'))
        for name in fa:
            assert (tmp_path / a / name).read_bytes() == (tmp_path / b / name).read_bytes()
    for r in (culled, again):
        assert (r.culled, r.blades, r.cells_changed, r.by_grass, r.by_object) == (
            own_cull.culled,
            own_cull.blades,
            own_cull.cells_changed,
            own_cull.by_grass,
            own_cull.by_object,
        )
    assert own_cull.culled > 0


def test_staging_pool_only_with_several_workers(monkeypatch):
    from fo4grasslod import staging

    made = []

    class Fake:
        def __init__(self, n):
            made.append(n)
            self.workers = n

    monkeypatch.setattr('fo4grasslod.stagepool.StagingPool', Fake)
    assert staging._staging_pool(None, None) is None
    assert staging._staging_pool(staging.GenerateRequest(workers=1), None) is None
    assert staging._staging_pool(staging.GenerateRequest(workers=3), staging.CullRequest(workers=2)).workers == 3
    assert staging._staging_pool(None, staging.CullRequest(workers=2)).workers == 2
    assert made == [3, 2]


@pytest.mark.parametrize('mode', ['check', 'on'])
def test_a_texture_written_again_keeps_its_unchanged_blocks(monkeypatch, mode):
    rng = np.random.default_rng(11)
    first = rng.integers(0, 256, (24, 40, 4), dtype=np.uint8)
    second = first.copy()
    second[5, 7] = 0  # the BC7 check erased a texel
    second[20:22, 30:33] = 0
    fake = _FakeTexconv()
    monkeypatch.setattr(dds._texconv, 'encode_textures', fake)
    rust.configure(mode)
    rust.parity_reset()
    with dds.remember_encoded():
        a = dds._encode_batch('bc7', [('t.dds', _chain(first))], dds._BATCH.memory)
        b = dds._encode_batch('bc7', [('t.dds', _chain(second))], dds._BATCH.memory)
    assert a == [[_encode(lv) for lv in _chain(first)]]
    assert b == [[_encode(lv) for lv in _chain(second)]]
    t = rust.parity()[dds.AGAIN_PART]
    # (both writes: every texture's distinct blocks go once)
    assert t['calls'] == 2 and t['same' if mode == 'check' else 'used'] == 2
    if mode == 'on':
        # the second run: the probe level and the strip of changed blocks and samples
        probe = bcreuse._probe_level([((lv.shape[0] + 3) // 4) * ((lv.shape[1] + 3) // 4) for lv in _chain(second)])
        assert fake.runs[1][0] == _chain(second)[probe].shape[:2] and len(fake.runs[1]) == 2
        assert fake.runs[1][1][0] == 4
    rust.parity_reset()


def test_a_texture_written_again_falls_back_when_texconv_changes(monkeypatch):
    rng = np.random.default_rng(12)
    first = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
    second = first.copy()
    second[0, 0] = 1
    calls = [0]

    def change(out):
        calls[0] += 1
        if calls[0] == 2:  # the strip run: as if another codec answered
            return [[bytes(b ^ 0x33 for b in pl) for pl in levels] for levels in out]
        return out

    fake = _FakeTexconv(change)
    monkeypatch.setattr(dds._texconv, 'encode_textures', fake)
    rust.configure('on')
    rust.parity_reset()
    with dds.remember_encoded():
        dds._encode_batch('bc7', [('t.dds', _chain(first))], dds._BATCH.memory)
        b = dds._encode_batch('bc7', [('t.dds', _chain(second))], dds._BATCH.memory)
    assert b == [[_encode(lv) for lv in _chain(second)]]  # compressed whole after all
    t = rust.parity()[dds.AGAIN_PART]
    assert t['python'] == 1 and 'other bytes' in t['reason']
    rust.parity_reset()


def test_the_round_before_needs_the_same_sizes():
    a = [np.zeros((8, 8, 4), np.uint8), np.zeros((4, 4, 4), np.uint8)]
    assert bcreuse.chain(a, a[:1], [bytes(64)]).previous is None
    assert bcreuse.chain(a, [np.zeros((8, 4, 4), np.uint8), a[1]], [bytes(32), bytes(16)]).previous is None
    got = bcreuse.chain(a, a, [bytes(64), bytes(16)])
    assert got.previous is not None and got.reused == 5 and len(got.unknown) == 0
    alone = bcreuse.chain(a)  # (no round before: the five zero blocks go once)
    assert alone.previous is None and alone.distinct == 1 and alone.reused == 4


@pytest.mark.parametrize('mode', ['check', 'on'])
def test_repeated_blocks_go_to_texconv_once(monkeypatch, mode):
    rng = np.random.default_rng(21)
    img = np.zeros((256, 256, 4), np.uint8)
    img[8:72, 8:136] = rng.integers(0, 256, (64, 128, 4), dtype=np.uint8)
    img[160:192] = (90, 140, 60, 0)  # a run of equal blocks
    fake = _FakeTexconv()
    monkeypatch.setattr(dds._texconv, 'encode_textures', fake)
    rust.configure(mode)
    rust.parity_reset()
    got = dds._encode_batch('bc7', [('t.dds', _chain(img))], None)
    assert got == [[_encode(lv) for lv in _chain(img)]]
    t = rust.parity()[dds.AGAIN_PART]
    assert t['calls'] == 1 and t['same' if mode == 'check' else 'used'] == 1
    if mode == 'on':
        sent = sum(h * w // 16 for h, w in fake.runs[0])
        assert sent < sum(((lv.shape[0] + 3) // 4) * ((lv.shape[1] + 3) // 4) for lv in _chain(img)) // 2
    rust.parity_reset()


def test_a_texconv_that_depends_on_the_place_is_caught(monkeypatch):
    # (as if texconv gave a block other bytes in a strip than in its level: the probe level differs)
    rng = np.random.default_rng(22)
    img = rng.integers(0, 256, (32, 32, 4), dtype=np.uint8)
    img[:8] = 0

    def by_place(textures, fmt):
        out = []
        for levels in textures:
            row = []
            for lv in levels:
                b = np.frombuffer(_encode(lv), np.uint8).reshape(-1, 16).copy()
                b[:, 0] ^= np.arange(len(b), dtype=np.uint8)  # the block's place in its image
                row.append(b.tobytes())
            out.append(row)
        return out

    monkeypatch.setattr(dds._texconv, 'encode_textures', by_place)
    rust.configure('on')
    rust.parity_reset()
    got = dds._encode_batch('bc7', [('t.dds', _chain(img))], None)
    assert got == by_place([_chain(img)], 'bc7')  # compressed whole
    t = rust.parity()[dds.AGAIN_PART]
    assert t['python'] == 1
    rust.configure('check')
    rust.parity_reset()
    dds._encode_batch('bc7', [('t.dds', _chain(img))], None)
    assert rust.parity()[dds.AGAIN_PART]['different'] == 1
    rust.parity_reset()
