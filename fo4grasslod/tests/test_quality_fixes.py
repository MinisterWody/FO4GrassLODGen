"""Blended materials, edge colour bleeding, vertex colours and the second UV set
(group B of the 0.2.9.6 audit; section numbers refer to the report)."""

import dataclasses
import struct

import numpy as np

from fo4grasslod.billboard import rasterize_material_maps, source_alpha_threshold
from fo4grasslod.dds import ALPHA_THRESHOLD, _coverage, bleed_rgb, bleed_transparent_rgba, mip_chain

from test_pipeline_bake import MATERIAL, MODEL, _stage

RASTER = 128


def _maps(tmp_path, *, mesh_changes=None, material_changes=None):
    staged = _stage(tmp_path / 'stage')
    mesh = dataclasses.replace(staged.meshes[MODEL], **(mesh_changes or {}))
    mat = dataclasses.replace(staged.resolved_materials[MATERIAL], **(material_changes or {}))
    d, n, s, _ = rasterize_material_maps(mesh, mat, tmp_path / 'stage', RASTER, view_axis='Y')
    return d, mesh, mat


# --- 5.1: blended materials ---------------------------------------------------------


def test_blended_material_bakes_with_coverage_like_alpha_test(tmp_path):
    tested, mesh, mat = _maps(tmp_path)  # alpha test at 128
    blended, _, bmat = _maps(tmp_path, material_changes={'alpha_test': False, 'alpha_blend': True})
    opaque, _, omat = _maps(tmp_path, material_changes={'alpha_test': False, 'alpha_blend': False})
    assert source_alpha_threshold(mesh, mat) == 128 and source_alpha_threshold(mesh, bmat) == 128
    assert source_alpha_threshold(mesh, omat) is None

    def share(d):
        return float((d[..., 3] > 0).mean())

    # Before 0.2.9.8 a blended source counted every fragment, like an opaque one.
    assert np.array_equal(blended[..., 3] > 0, tested[..., 3] > 0)
    assert share(opaque) > 2 * share(blended)
    # An unusable AlphaTestRef on a blended material falls back to 128.
    for ref in (0, 255):
        assert source_alpha_threshold(mesh, dataclasses.replace(bmat, alpha_ref=ref)) == 128
    assert source_alpha_threshold(mesh, dataclasses.replace(bmat, alpha_ref=90)) == 90


def test_bgsm_blend_flag_is_read_and_inherited_from_the_leaf():
    from test_core import _synthetic_bgsm
    from fo4grasslod.bgsm import parse_bgsm_bytes
    from fo4grasslod.materials import resolve_material

    raw = bytearray(_synthetic_bgsm(2))
    assert parse_bgsm_bytes(bytes(raw), r'materials\a.bgsm').record.alpha_blend  # builder writes blend on
    raw[32] = 0  # tile+uv+alpha = 8+20; blend byte at 32
    rec = parse_bgsm_bytes(bytes(raw), r'materials\a.bgsm').record
    assert not rec.alpha_blend
    assert resolve_material(rec.resource, {rec.resource: rec}).alpha_blend is False


# --- 5.2: edge colour bleeding ------------------------------------------------------


def test_bleed_fills_only_empty_texels():
    rng = np.random.default_rng(1)
    img = np.zeros((32, 32, 4), np.uint8)
    img[10:20, 8:24] = (40, 160, 30, 255)
    img[12:14, 8:24, 3] = 60  # partially transparent texels keep their colour
    out = bleed_transparent_rgba(img)
    assert np.array_equal(out[..., 3], img[..., 3])
    seen = img[..., 3] > 0
    assert np.array_equal(out[seen], img[seen])
    # Neighbours of the visible block take its colour; the far corner gets the mean.
    assert tuple(out[9, 15, :3]) == (40, 160, 30) and tuple(out[0, 0, :3]) == (40, 160, 30)
    # All-transparent and fully opaque images come back unchanged.
    empty = np.zeros((4, 4, 4), np.uint8)
    full = rng.integers(1, 255, (4, 4, 4), dtype=np.uint8)
    assert np.array_equal(bleed_transparent_rgba(empty), empty) and np.array_equal(bleed_transparent_rgba(full), full)
    # Generic form for the companion maps.
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[3:5, 3:5] = (200, 100, 255)
    known = np.zeros((8, 8), bool)
    known[3:5, 3:5] = True
    assert (bleed_rgb(rgb, known) == (200, 100, 255)).all()


def test_mip_chain_bleed_keeps_alpha_and_coverage(tmp_path):
    d, _, _ = _maps(tmp_path)
    base = np.zeros((64, 32, 4), np.uint8)
    from PIL import Image

    base[1:-1, 1:-1] = np.asarray(Image.fromarray(d).resize((30, 62), Image.Resampling.BOX))
    plain = mip_chain(base, transparent_border=True, bleed=False)
    bled = mip_chain(base, transparent_border=True)
    assert len(plain) == len(bled)
    for p, b in zip(plain, bled):
        assert np.array_equal(p[..., 3], b[..., 3])
        assert _coverage(p[..., 3], ALPHA_THRESHOLD) == _coverage(b[..., 3], ALPHA_THRESHOLD)
        vis = p[..., 3] > 0
        assert np.array_equal(p[vis], b[vis])
        if vis.any() and not vis.all():
            assert (b[~vis][:, :3].max(axis=1) > 0).all()  # no black left beside the grass


def test_written_textures_have_no_black_edges(tmp_path):
    from PIL import Image
    from fo4grasslod.pipeline import bake_runtime_textures
    from fo4grasslod.naming import runtime_texture_path

    staged = _stage(tmp_path / 'stage')
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1)
    rel = runtime_texture_path(MODEL)
    path = tmp_path / 'rt' / rel.replace('\\', '/')
    with Image.open(path) as im:
        rgba = np.asarray(im.convert('RGBA'))
    empty = rgba[..., 3] == 0
    assert empty.any() and (rgba[empty][:, :3].max(axis=1) > 0).all()
    with Image.open(path.with_name(path.stem + '_s.dds')) as im:
        spec = np.asarray(im.convert('RGB'))
    assert (spec[empty][:, :2].max(axis=1) > 0).all()  # smooth/spec no longer zero at the edge


# --- 4.2 / 4.3: second UV set and vertex colours --------------------------------------


def _tri_shape_block(*, uv2: bool, colors):
    """A minimal half-precision BSTriShape block: one triangle, identity transform."""
    flags = 16 | 32 | 128 | 256 | (64 if uv2 else 0) | (512 if colors is not None else 0)
    stride = 8 + 4 + (4 if uv2 else 0) + 4 + 4 + (4 if colors is not None else 0)
    head = bytearray(118)
    struct.pack_into('<9f', head, 28, 1, 0, 0, 0, 1, 0, 0, 0, 1)
    struct.pack_into('<f', head, 64, 1.0)
    struct.pack_into('<ii', head, 92, -1, -1)
    struct.pack_into('<Q', head, 100, (stride // 4) | (flags << 40))
    struct.pack_into('<IHI', head, 108, 1, 3, 3 * stride + 6)
    body = bytearray()
    for i, (x, z) in enumerate(((0, 0), (10, 0), (5, 20))):
        body += np.array([x, 0, z, 0], '<f2').tobytes() + np.array([i / 2, 1 - i / 2], '<f2').tobytes()
        if uv2:
            body += np.array([7.5, 7.5], '<f2').tobytes()  # junk the decoder must skip
        body += bytes([128, 255, 128, 128])  # normal (0, +1, 0)
        body += bytes([255, 128, 128, 128])  # tangent (+1, 0, 0)
        if colors is not None:
            body += bytes(colors[i])
    body += struct.pack('<3H', 0, 1, 2)
    return bytes(head + body)


def test_decoder_skips_the_second_uv_set_and_reads_vertex_colours():
    from fo4grasslod.source_nif import _decode_shape

    cols = [(255, 255, 255, 0), (128, 64, 32, 50), (0, 0, 0, 100)]
    a = _decode_shape(_tri_shape_block(uv2=False, colors=cols))
    b = _decode_shape(_tri_shape_block(uv2=True, colors=cols))
    for x, y in zip(a[:6], b[:6]):
        assert np.allclose(x, y)
    assert np.allclose(b[3], [[0, 1, 0]] * 3, atol=0.01)  # normals read from the right bytes
    assert np.array_equal(b[6], np.array(cols, np.uint8))
    assert _decode_shape(_tri_shape_block(uv2=True, colors=None))[6] is None


def test_vertex_colours_tint_the_bake(tmp_path):
    white, _, _ = _maps(tmp_path)
    half, _, _ = _maps(tmp_path, mesh_changes={'vertex_colors': np.full((8, 3), 0.5, np.float32)})
    assert np.array_equal(white[..., 3], half[..., 3])
    vis = white[..., 3] > 0
    ratio = half[vis][:, :3].astype(float).sum() / white[vis][:, :3].astype(float).sum()
    assert 0.49 < ratio < 0.51
