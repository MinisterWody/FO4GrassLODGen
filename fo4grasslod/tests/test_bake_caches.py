"""The bake's caches in the staging folder: the decoded source textures the workers share (RGB
maps as RGBX), the AO depth renders one worker makes while the others wait, and their removal
once the bake is done."""

from __future__ import annotations
import numpy as np
from PIL import Image
from fo4grasslod import billboard
import pytest
import os
import threading
import time
from fo4grasslod import ao


def _texture(path, seed=1):
    rgba = np.random.default_rng(seed).integers(0, 256, (16, 24, 4), dtype=np.uint8)
    Image.fromarray(rgba, 'RGBA').save(path, format='DDS')  # (uncompressed)
    return rgba


def test_a_decoded_texture_is_written_once_and_read_back(tmp_path, monkeypatch):
    path = tmp_path / 'a.dds'
    rgba = _texture(path)
    billboard._cached_texture.cache_clear()
    billboard.spill_textures(tmp_path / 'spill')
    try:
        first = billboard._load_texture(path, 'RGBA')
        files = list((tmp_path / 'spill').glob('*.npy'))
        assert len(files) == 1 and np.array_equal(first, rgba)
        # another process: no decode, the same bytes
        billboard._cached_texture.cache_clear()
        monkeypatch.setattr(billboard.Image, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError('decoded')))
        again = billboard._load_texture(path, 'RGBA')
        assert np.array_equal(again, rgba) and not again.flags.writeable
        rgb = None
        monkeypatch.undo()
        billboard._cached_texture.cache_clear()
        rgb = billboard._load_texture(path, 'RGB')  # another mode, another file
        assert rgb.shape == (16, 24, 3) and len(list((tmp_path / 'spill').glob('*.npy'))) == 2
    finally:
        billboard.spill_textures(None)
        billboard._cached_texture.cache_clear()


def test_a_changed_texture_is_decoded_again(tmp_path):
    path = tmp_path / 'a.dds'
    _texture(path, 1)
    billboard._cached_texture.cache_clear()
    billboard.spill_textures(tmp_path / 'spill')
    try:
        billboard._load_texture(path, 'RGBA')
        import os
        import time

        time.sleep(0.01)
        rgba = _texture(path, 2)
        os.utime(path, None)
        billboard._cached_texture.cache_clear()
        assert np.array_equal(billboard._load_texture(path, 'RGBA'), rgba)
    finally:
        billboard.spill_textures(None)
        billboard._cached_texture.cache_clear()


def test_a_bad_spill_file_is_ignored(tmp_path):
    path = tmp_path / 'a.dds'
    rgba = _texture(path)
    billboard._cached_texture.cache_clear()
    billboard.spill_textures(tmp_path / 'spill')
    try:
        billboard._load_texture(path, 'RGBA')
        (f,) = (tmp_path / 'spill').glob('*.npy')
        f.write_bytes(b'not an array')
        billboard._cached_texture.cache_clear()
        assert np.array_equal(billboard._load_texture(path, 'RGBA'), rgba)
    finally:
        billboard.spill_textures(None)
        billboard._cached_texture.cache_clear()


# ------------------------------------------------------------------------------ RGBX
@pytest.mark.parametrize('shape', [(1, 1), (1, 2), (2, 1), (3, 5), (64, 48), (257, 129)])
def test_rgbx_is_rgb_with_a_fourth_byte_of_255(shape):
    rgb = np.random.default_rng(sum(shape)).integers(0, 256, (*shape, 3), dtype=np.uint8)
    want = np.concatenate([rgb, np.full((*shape, 1), 255, np.uint8)], axis=2)
    got = billboard.rgb_to_rgbx(rgb)
    assert got.shape == want.shape and got.dtype == np.uint8 and np.array_equal(got, want)
    # not contiguous, and read-only (as the cache's arrays are)
    wide = np.zeros((shape[0], shape[1] * 2, 3), np.uint8)
    wide[:, ::2] = rgb
    view = wide[:, ::2]
    view.setflags(write=False)
    assert np.array_equal(billboard.rgb_to_rgbx(view), want)


def test_an_rgbx_texture_is_decoded_as_rgb_and_shared(tmp_path, monkeypatch):
    rgba = np.random.default_rng(5).integers(0, 256, (16, 24, 4), dtype=np.uint8)
    path = tmp_path / 'n.dds'
    Image.fromarray(rgba, 'RGBA').save(path, format='DDS')  # (uncompressed)
    billboard._cached_texture.cache_clear()
    billboard.spill_textures(tmp_path / 'spill')
    try:
        got = billboard._load_texture(path, 'RGBX')
        rgb = billboard._load_texture(path, 'RGB')
        assert got.shape == (16, 24, 4) and not got.flags.writeable
        assert np.array_equal(got[..., :3], rgb) and (got[..., 3] == 255).all()
        # another process reads the shared copy, without decoding
        billboard._cached_texture.cache_clear()
        monkeypatch.setattr(billboard.Image, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError('decoded')))
        assert np.array_equal(billboard._load_texture(path, 'RGBX'), got)
    finally:
        billboard.spill_textures(None)
        billboard._cached_texture.cache_clear()


def test_a_claimed_render_is_waited_for_not_made_twice(tmp_path, monkeypatch):
    from test_ambient_occlusion import _occluder

    ao._MEMORY.clear()
    made = []
    real = ao._render_depths

    def slow(*a, **k):
        made.append(threading.get_ident())
        time.sleep(0.3)
        return real(*a, **k)

    monkeypatch.setattr(ao, '_render_depths', slow)
    stage = tmp_path / 'stage'
    mesh, mat, _ = _occluder(tmp_path)  # stages the model and makes the renders once
    made.clear()
    for f in (stage / ao.CACHE_DIR).glob('*.npy'):
        f.unlink()
    got = []

    def one():
        got.append(ao.occluder(mesh, mat, stage))

    ao._MEMORY.clear()
    threads = [threading.Thread(target=one) for _ in range(3)]
    for t in threads:
        t.start()
        time.sleep(0.02)
    for t in threads:
        t.join()
    assert len(made) == 1
    assert all(np.array_equal(g.depth, got[0].depth) for g in got)
    assert not list((stage / ao.CACHE_DIR).glob('*.making'))


def test_a_claim_left_behind_is_not_waited_for(tmp_path, monkeypatch):
    path = tmp_path / 'x.npy'
    lock = ao._lock(path)
    lock.write_bytes(b'')
    old = time.time() - 2 * ao.WAIT_SECONDS
    os.utime(lock, (old, old))
    t = time.monotonic()
    assert ao._wait_for(path) is None
    assert time.monotonic() - t < 1.0


def test_a_claim_given_up_lets_the_waiter_make_it(tmp_path):
    path = tmp_path / 'x.npy'
    assert ao._claim(path)
    assert not ao._claim(path)
    threading.Timer(0.1, ao._unclaim, (path,)).start()
    assert ao._wait_for(path) is None  # no file was written: the waiter makes its own
    assert ao._claim(path)


def test_the_bake_caches_are_removed_after_the_bake(tmp_path):
    from fo4grasslod import ao, pipeline

    stage = tmp_path / '_staging'
    keep = stage / 'Preview' / 'a.npz'
    for rel, size in (
        (f'{pipeline.TEXTURE_SPILL_DIR}/x.npy', 1000),
        (f'{pipeline.TEXTURE_SPILL_DIR}/y.npy', 500),
        (f'{ao.CACHE_DIR}/z.npy', 250),
    ):
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'\0' * size)
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b'kept')
    assert pipeline.drop_bake_caches(stage) == 1750
    assert not (stage / pipeline.TEXTURE_SPILL_DIR).exists() and not (stage / ao.CACHE_DIR).exists()
    assert keep.read_bytes() == b'kept'  # (the preview's data stays)
    assert pipeline.drop_bake_caches(stage) == 0  # (nothing left: nothing to do)


def test_a_full_build_leaves_no_bake_caches(tmp_path, monkeypatch, capsys):
    from fo4grasslod import ao, pipeline
    from test_live_panels import _full_build

    seen = []
    real = pipeline.drop_bake_caches

    def spy(stage):
        # (the caches are there when the bake is done)
        seen.append(sorted(p.name for p in stage.iterdir()))
        return real(stage)

    monkeypatch.setattr(pipeline, 'drop_bake_caches', spy)
    _full_build(tmp_path, monkeypatch)
    stage = tmp_path / 'out' / '_staging'
    assert seen and pipeline.TEXTURE_SPILL_DIR in seen[0]
    assert not (stage / pipeline.TEXTURE_SPILL_DIR).exists() and not (stage / ao.CACHE_DIR).exists()
    assert (stage / 'Preview').is_dir()
    assert "removed the bake's caches" in capsys.readouterr().out
