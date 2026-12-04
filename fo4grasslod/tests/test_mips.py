"""Reading mip levels back from the runtime DDS files, for the 3D preview's mip level choice."""

import io
import json
import struct
import urllib.error
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fo4grasslod import dds
from fo4grasslod.dds import dds_layout, decode_dds_level

from test_live_panels import _bc7_solid_block, _get, _load_webui, _serve
from fo4grasslod import rust


def _pillow_dxt5(img):
    """What Pillow decodes for one level encoded on its own."""
    bio = io.BytesIO()
    Image.fromarray(img, 'RGBA').save(bio, format='DDS', pixel_format='DXT5')
    return np.asarray(Image.open(io.BytesIO(bio.getvalue())).convert('RGBA'))


def _sample(h, w, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    img[..., 3] = np.where(rng.random((h, w)) > 0.4, 255, 0)
    return img


@pytest.mark.parametrize('shape', ((32, 64), (64, 16), (4, 128), (8, 8)))
def test_every_dxt5_level_decodes_like_the_level_it_was_written_from(tmp_path, shape):
    base = _sample(*shape)
    path = tmp_path / 't.dds'
    dds.write_dxt5_mipped(path, base, transparent_border=True)
    raw = path.read_bytes()
    layout = dds_layout(raw)
    mips = dds.mip_chain(base, transparent_border=True)
    h, w = shape
    assert layout.format == 'DXT5' and layout.block_bytes == 16
    assert [(lv.width, lv.height) for lv in layout.levels] == [
        (max(1, w >> i), max(1, h >> i)) for i in range(len(mips))
    ]
    assert (layout.levels[-1].width, layout.levels[-1].height) == (1, 1)
    assert layout.levels[-1].offset + layout.levels[-1].size == len(raw)  # every byte belongs to a level
    for i, m in enumerate(mips):
        assert np.array_equal(np.asarray(decode_dds_level(raw, i, layout)), _pillow_dxt5(m)), i
    with Image.open(path) as im:
        assert np.array_equal(np.asarray(decode_dds_level(raw, 0)), np.asarray(im.convert('RGBA')))
    with pytest.raises(ValueError):
        decode_dds_level(raw, len(mips))
    with pytest.raises(ValueError):
        decode_dds_level(raw, -1)


def test_bc7_levels_behind_the_dx10_header(tmp_path, monkeypatch):
    """texconv writes BC7 with a DX10 header; give every level its own colour and read each one back."""
    colours = [(10 * i + 5, 100 - 9 * i, 40 + 7 * i, 127) for i in range(8)]

    def fake_encode(levels, fmt):
        assert fmt == 'bc7'
        return [
            _bc7_solid_block(*colours[i], 1) * (max(1, (lv.shape[1] + 3) // 4) * max(1, (lv.shape[0] + 3) // 4))
            for i, lv in enumerate(levels)
        ]

    monkeypatch.setattr(dds._texconv, 'encode_levels', fake_encode)
    monkeypatch.setattr(dds._texconv, 'active', lambda: True)
    # (a colour per level is not a codec of blocks: with the Rust code the levels' equal blocks
    # would go to it once)
    monkeypatch.setattr(dds.rust, 'mode', lambda: 'off')
    monkeypatch.setattr(dds._texconv, 'encode_textures', lambda textures, fmt: [fake_encode(t, fmt) for t in textures])
    path = tmp_path / 'bc7.dds'
    dds.write_dxt5_mipped(path, np.zeros((16, 64, 4), np.uint8))
    raw = path.read_bytes()
    layout = dds_layout(raw)
    assert layout.format == 'DXGI 98' and len(layout.header) == 148 and len(layout.levels) == 7
    assert layout.levels[-1].offset + layout.levels[-1].size == len(raw)
    for i, lv in enumerate(layout.levels):
        px = np.asarray(decode_dds_level(raw, i, layout))
        r, g, b, a = colours[i]
        assert px.shape == (lv.height, lv.width, 4)
        assert (px == (2 * r + 1, 2 * g + 1, 2 * b + 1, 255)).all(), i


def test_bc5_companion_maps_are_readable_too(tmp_path):
    path = tmp_path / 's.dds'
    dds.write_bc5_mipped(path, _sample(32, 32)[..., :3])
    raw = path.read_bytes()
    layout = dds_layout(raw)
    assert layout.block_bytes == 16 and len(layout.levels) == 6
    for i, lv in enumerate(layout.levels):
        assert np.asarray(decode_dds_level(raw, i, layout)).shape == (lv.height, lv.width, 4)


def test_layout_rejects_what_it_cannot_slice(tmp_path):
    base = _sample(32, 32)
    dds.write_dxt5_mipped(tmp_path / 't.dds', base)
    raw = (tmp_path / 't.dds').read_bytes()
    # A truncated chain keeps its complete levels; a missing first level is an error.
    cut = dds_layout(raw[:-20])
    assert len(cut.levels) == len(dds_layout(raw).levels) - 2
    with pytest.raises(ValueError):
        dds_layout(raw[: 128 + 100])
    with pytest.raises(ValueError):
        dds_layout(b'PNG ' + raw[4:])
    odd = bytearray(raw)
    odd[84:88] = b'ZZZZ'
    with pytest.raises(ValueError):
        dds_layout(bytes(odd))
    cube = bytearray(raw[:128]) + bytearray(20) + raw[128:]
    cube[84:88] = b'DX10'
    struct.pack_into('<4I', cube, 128, 98, 3, 0, 6)
    with pytest.raises(ValueError):
        dds_layout(bytes(cube))
    # Uncompressed 32-bit (legacy RGB flags): every level found.
    hdr = bytearray(raw[:128])
    struct.pack_into('<II4sI', hdr, 76, 32, 0x41, b'\0\0\0\0', 32)
    struct.pack_into('<4I', hdr, 92, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    plain = bytes(hdr) + bytes(sum(max(1, 32 >> i) ** 2 * 4 for i in range(6)))
    layout = dds_layout(plain)
    assert layout.format == 'RGB32' and len(layout.levels) == 6
    assert np.asarray(decode_dds_level(plain, 3, layout)).shape == (4, 4, 4)


def _reported(webui, tmp_path, rel):
    path = webui.OUTPUT_DIR / 'Runtime' / Path(*rel.split('\\'))
    base = _sample(32, 64, seed=3)
    dds.write_dxt5_mipped(path, base, transparent_border=True)
    with webui.JOB.lock:
        webui.JOB.begin_job()
    webui.JOB.add_event({'type': 'texture', 'file': rel.split('\\')[-1], 'texture': rel, 'width': 64, 'height': 32})
    return path, base


def test_webui_serves_every_mip_level_and_lists_them(tmp_path):
    webui = _load_webui(tmp_path)
    rel = r'textures\terrain\commonwealth\objects\mip_sample.dds'
    path, base = _reported(webui, tmp_path, rel)
    raw = path.read_bytes()
    info = webui._texture_mips('mip_sample.dds')
    assert info == {
        'file': 'mip_sample.dds',
        'format': 'DXT5',
        'levels': [{'level': i, 'width': max(1, 64 >> i), 'height': max(1, 32 >> i)} for i in range(7)],
    }
    for i in range(7):
        with Image.open(io.BytesIO(webui._texture_png('mip_sample.dds', i))) as png:
            assert np.array_equal(np.asarray(png.convert('RGBA')), np.asarray(decode_dds_level(raw, i)))
    # Level 0 is the same picture the panel always showed.
    with (
        Image.open(io.BytesIO(webui._texture_png('mip_sample.dds'))) as a,
        Image.open(io.BytesIO(webui._texture_png('mip_sample.dds', 0))) as b,
    ):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    job = webui.JOB.snapshot()['job_id']
    with _serve(webui) as url:
        status, headers, body = _get(f'{url}/api/mips?job={job}&file=mip_sample.dds')
        assert status == 200 and json.loads(body) == info
        status, headers, body = _get(f'{url}/api/texture?job={job}&file=mip_sample.dds&mip=3')
        assert status == 200 and headers['Content-Type'] == 'image/png'
        with Image.open(io.BytesIO(body)) as png:
            assert png.size == (8, 4)
        for bad in ('mip=7', 'mip=-1', 'mip=x'):
            with pytest.raises(urllib.error.HTTPError) as err:
                _get(f'{url}/api/texture?job={job}&file=mip_sample.dds&{bad}')
            assert err.value.code == 404
        for q in ('file=not_reported.dds', 'file=..%5C..%5Cwebui.py'):
            with pytest.raises(urllib.error.HTTPError) as err:
                _get(f'{url}/api/mips?job={job}&{q}')
            assert err.value.code == 404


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


# ------------------------------------------------------------------------------ the bleed
def _grass(rng, h, w):
    """A billboard-like RGBA: thin blades over a mostly empty texture."""
    img = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    alpha = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(3, 30))):
        x = rng.uniform(0, w)
        lean = rng.uniform(-0.6, 0.6)
        top = int(rng.integers(0, h))
        for y in range(top, h):
            cx = int(x + lean * (y - top))
            half = int(rng.integers(0, 3))
            if 0 <= cx < w:
                alpha[y, max(0, cx - half) : cx + half + 1] = rng.integers(1, 256)
    img[..., 3] = alpha
    return img


def test_the_bleed_of_sparse_textures_rust_is_the_python(fresh_rust):
    need_library()
    rng = np.random.default_rng(60)
    for i in range(12):
        h, w = [(64, 900), (128, 300), (37, 250), (256, 64)][i % 4]
        img = _grass(rng, h, w)
        known = img[..., 3] > 0
        if not known.any() or known.all():
            continue
        steps = [8, 1, 3, 20][i % 4]
        # three channels of the RGBA (4 bytes apart), and a plain RGB
        view = img[..., :3]
        assert np.array_equal(dds._bleed_rgb(view, known, steps), rust.bleed(view, known, steps)), i
        rgb = np.ascontiguousarray(img[..., :3])
        assert np.array_equal(dds._bleed_rgb(rgb, known, steps), rust.bleed(rgb, known, steps)), i
        two = np.ascontiguousarray(img[..., :2])
        assert np.array_equal(dds._bleed_rgb(two, known, steps), rust.bleed(two, known, steps)), i
        # the chain bleeds every level of the RGBA in place
        ref = dds._mip_chain(img, 128, True, True, None)
        got = rust.mip_chain(img, 128, True, None, True, dds.BLEED_STEPS)
        assert len(ref) == len(got) and all(np.array_equal(a, b) for a, b in zip(ref, got)), i
