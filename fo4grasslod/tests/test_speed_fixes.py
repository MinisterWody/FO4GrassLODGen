"""Speed and memory work (group C of the 0.2.9.6 audit): same output, less time."""

import contextlib
import os
import struct
import sys

import numpy as np
import pytest

import fo4grasslod.dds as dds
import fo4grasslod.pipeline as pipeline
from fo4grasslod import texconv
from fo4grasslod.pipeline import bake_runtime_textures

import bc7_standin
from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)


# --- 7.1: mip reducers -----------------------------------------------------------------


def _loop_down2_rgba(img, threshold=128):
    """The pre-0.2.9.9 per-texel reducer, kept here as the reference."""
    h, w, _ = img.shape
    nh = max(1, h // 2)
    nw = max(1, w // 2)
    outf = np.zeros((nh, nw, 4), np.float32)
    for oy in range(nh):
        y0 = 0 if h == 1 else oy * 2
        y1 = min(h, y0 + (1 if h == 1 else 2))
        for ox in range(nw):
            x0 = 0 if w == 1 else ox * 2
            x1 = min(w, x0 + (1 if w == 1 else 2))
            patch = img[y0:y1, x0:x1].astype(np.float32)
            a = patch[..., 3]
            asum = float(a.sum())
            if asum > 1e-6:
                outf[oy, ox, :3] = (patch[..., :3] * a[..., None]).sum(axis=(0, 1)) / asum
            outf[oy, ox, 3] = float(a.mean())
    ao = np.clip(np.floor(outf[..., 3] + 0.5), 0, 255).astype(np.uint8)
    ao = dds._preserve_coverage(ao, dds._coverage(img[..., 3], threshold), threshold)
    out = np.empty((nh, nw, 4), np.uint8)
    out[..., :3] = np.clip(np.floor(outf[..., :3] + 0.5), 0, 255).astype(np.uint8)
    out[..., 3] = ao
    return out


def _loop_down2_data(img):
    h, w, _ = img.shape
    nh = max(1, h // 2)
    nw = max(1, w // 2)
    out = np.empty((nh, nw, 3), np.uint8)
    for oy in range(nh):
        y0 = 0 if h == 1 else oy * 2
        y1 = min(h, y0 + (1 if h == 1 else 2))
        for ox in range(nw):
            x0 = 0 if w == 1 else ox * 2
            x1 = min(w, x0 + (1 if w == 1 else 2))
            out[oy, ox] = np.clip(np.floor(img[y0:y1, x0:x1, :3].astype(np.float32).mean(axis=(0, 1)) + 0.5), 0, 255)
    return out


@pytest.mark.parametrize('shape', [(1, 1), (1, 7), (7, 1), (2, 2), (3, 5), (53, 26), (64, 32), (128, 4), (33, 65)])
def test_vectorised_reducers_match_the_per_texel_loops(shape):
    rng = np.random.default_rng(sum(shape))
    for mode in ('random', 'cutout'):
        img = rng.integers(0, 256, shape + (4,), dtype=np.uint8)
        if mode == 'cutout':
            img[..., 3] = np.where(rng.random(shape) < 0.4, 0, np.where(rng.random(shape) < 0.5, 255, img[..., 3]))
        assert np.array_equal(dds._down2_rgba(img), _loop_down2_rgba(img))
        assert np.array_equal(dds._down2_rgb_data(img[..., :3]), _loop_down2_data(img[..., :3]))


# --- 7.3: one texconv run per format and model -----------------------------------------


@pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in is a Python script, not an .exe')
def test_texconv_runs_once_per_format_per_model(tmp_path, monkeypatch):
    exe, log = bc7_standin.install(tmp_path, monkeypatch)
    staged = _stage(tmp_path / 'stage')
    texconv.configure(str(exe))
    try:
        results = {}
        for name, batch in (('batched', dds.texconv_batch), ('single', contextlib.nullcontext)):
            monkeypatch.setattr(pipeline, 'texconv_batch', batch)
            log.write_text('')
            events = []
            rt = tmp_path / name
            bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='ultra', events=events.append)
            files = {p.relative_to(rt).as_posix(): p.read_bytes() for p in sorted(rt.rglob('*.dds'))}
            results[name] = (files, events, log.read_text().split('\n')[:-1])
    finally:
        texconv.configure(None)
    files_b, events_b, calls_b = results['batched']
    files_s, events_s, calls_s = results['single']
    # 4 views x (D, S) + the shared normal map, which is one built-in BC5 block (no texconv).
    assert len(files_b) == 9 and files_b == files_s
    assert [e for e in events_b if e['type'] != 'model'] == [e for e in events_s if e['type'] != 'model']
    assert len(calls_s) == 8  # one run per texture before

    # Now one run per format: all mip levels of the 4 diffuse and of the 4 _s maps.
    def per_format(calls, f):
        return sum(int(c.split()[1]) for c in calls if c.startswith(f))

    # (one run per format and view: each view is written on its own)
    # (a batch's two runs at the same time, so either may be logged first)
    fmts = [c.split()[0] for c in calls_b]
    assert [tuple(sorted(fmts[i : i + 2])) for i in range(0, len(fmts), 2)] == [('BC5_UNORM', 'BC7_UNORM')] * 4
    for f in ('BC7_UNORM', 'BC5_UNORM'):
        assert per_format(calls_b, f) == per_format(calls_s, f)
    # The payload really came from texconv, in the right file.
    raw = next(v for k, v in files_b.items() if k.endswith('_y.dds'))
    assert struct.unpack_from('<I', raw, 128)[0] == 98


# --- 5.5 / 10.1: the rasteriser keeps memory to the covered pixels ------------------------


def test_band_size_does_not_change_the_raster(tmp_path, monkeypatch):
    from fo4grasslod import billboard

    staged = _stage(tmp_path / 'stage')
    mesh, mat = staged.meshes[MODEL], staged.resolved_materials[r'materials\fake\tuft.bgsm']
    outs = []
    for rows in (256, 7, 1):
        monkeypatch.setattr(billboard, 'RASTER_BAND_ROWS', rows)
        outs.append(billboard.rasterize_material_maps(mesh, mat, tmp_path / 'stage', 96, view_axis='Y'))
    for other in outs[1:]:
        for a, b in zip(outs[0][:3], other[:3]):
            assert np.array_equal(a, b)


# --- 10.4: structural check of written proxy NIFs ------------------------------------------


def test_proxy_nif_check_catches_damage_in_both_modes(monkeypatch):
    from fo4grasslod.geometry import CardSpec
    from fo4grasslod.gid import GidCell, GrassGroup
    from fo4grasslod.geometry import build_proxy
    from fo4grasslod.nif_proxy import build_proxy_nif

    inst = np.zeros((3, 14), np.float32)
    inst[:, 0] = (100, 200, 300)
    inst[:, 1] = 50
    inst[:, 4] = inst[:, 8] = inst[:, 12] = 1.0
    cell = GidCell('t', 'Commonwealthx0000y0000.gid', 0, 0, [GrassGroup(MODEL, 1, 0.0, False, True, False, inst)])
    proxy = build_proxy(cell, {MODEL.lower(): CardSpec(width=40.0, height=30.0, shift_z=0.0)})
    data, st = build_proxy_nif(proxy, threshold=128)
    for full in (False, True):
        monkeypatch.setattr(pipeline, 'FULL_NIF_VALIDATION', full)
        pipeline._check_proxy_nif(data, st.shape_count, 'cell')
        with pytest.raises(ValueError):
            pipeline._check_proxy_nif(data + b'\0\0\0\0', st.shape_count, 'cell')
        with pytest.raises(ValueError):
            pipeline._check_proxy_nif(data, st.shape_count + 1, 'cell')


# --- 0.2.9.20: the two-pass rasteriser gives the one-pass rasteriser's output ---------------


@pytest.mark.parametrize(
    'case', ['plain', 'tiled', 'no alpha test', 'vertex colours', 'no normal map', 'model-space normals']
)
def test_rasteriser_matches_the_reference_byte_for_byte(tmp_path, case):
    from dataclasses import replace

    import reference_raster
    from fo4grasslod import billboard
    from fo4grasslod.variants import rotate_mesh
    from test_quality import SCENE, _scene

    staged = _scene(tmp_path / 'stage')
    mesh = staged.meshes[SCENE]
    mat = next(iter(staged.resolved_materials.values()))
    if case == 'tiled':
        mat = replace(mat, tile_u=True, tile_v=True, u_scale=2.3, v_scale=1.7, u_offset=-0.4, v_offset=0.2)
    elif case == 'no alpha test':
        mat = replace(mat, alpha_test=False)
        mesh = replace(mesh, nif_alpha_threshold=None)
    elif case == 'vertex colours':
        rng = np.random.default_rng(4)
        mesh = replace(mesh, vertex_colors=rng.uniform(0.3, 1.0, (len(mesh.vertices), 3)).astype(np.float32))
    elif case == 'no normal map':
        mat = replace(mat, normal='')
    elif case == 'model-space normals':
        mat = replace(mat, model_space_normals=True)
    seen = 0
    for angle in (0.0, 33.75):
        turned = rotate_mesh(mesh, angle)
        for view in ('Y', 'X', 'D1', 'D2'):
            for size in (96, 256):
                new = billboard.rasterize_material_maps(turned, mat, tmp_path / 'stage', size, view_axis=view)
                old = reference_raster.rasterize_material_maps(turned, mat, tmp_path / 'stage', size, view_axis=view)
                assert new[3] == old[3]
                for a, b, name in zip(new[:3], old[:3], ('diffuse', 'normal', 'smooth/spec')):
                    assert np.array_equal(a, b), (case, angle, view, size, name)
                seen += int((new[0][..., 3] > 0).sum())
    assert seen > 1000  # something was drawn


def test_source_textures_are_decoded_once_and_reread_when_the_file_changes(tmp_path, monkeypatch):
    from fo4grasslod import billboard

    staged = _stage(tmp_path / 'stage')
    mesh, mat = staged.meshes[MODEL], staged.resolved_materials[r'materials\fake\tuft.bgsm']
    billboard._cached_texture.cache_clear()
    first = billboard.rasterize_material_maps(mesh, mat, tmp_path / 'stage', 96, view_axis='Y')
    loaded = billboard._cached_texture.cache_info().misses
    again = billboard.rasterize_material_maps(mesh, mat, tmp_path / 'stage', 96, view_axis='X')
    assert billboard._cached_texture.cache_info().misses == loaded and again[0].any()
    # Another file under the same name (a rebuild into the same staging folder) is read again.
    from PIL import Image

    d = tmp_path / 'stage' / 'textures' / 'fake' / 'tuft_d.dds'
    img = np.zeros((64, 64, 4), np.uint8)
    img[20:60, 10:54] = (200, 40, 40, 255)
    Image.fromarray(img, 'RGBA').save(d, format='DDS')
    os.utime(d, ns=(d.stat().st_atime_ns, d.stat().st_mtime_ns + 5_000_000_000))
    changed = billboard.rasterize_material_maps(mesh, mat, tmp_path / 'stage', 96, view_axis='Y')
    assert not np.array_equal(changed[0], first[0]) and changed[0][..., 0].max() >= 199
