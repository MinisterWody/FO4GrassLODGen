"""Data the build writes for the WebUI's lit 3D preview. None of it is game output."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import fo4grasslod.pipeline as pipeline
from fo4grasslod import staging, viewerdata
from fo4grasslod.gid import CELL_SIZE, read_gid
from fo4grasslod.naming import runtime_texture_path, stable_stem
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.shading import apply_lod_specular, specular_ridge_mask
from fo4grasslod.terrain import TerrainBrightness
from fo4grasslod.variants import variant_indices
from fo4grasslod.visual import VisualSettings

from test_pipeline_bake import MATERIAL, MODEL, _stage, _write_gid, small_view_raster  # noqa: F401  (autouse fixture)

ROOT = Path(__file__).resolve().parents[2]


def _cell(tmp_path, count=900, seed=4):
    gid = tmp_path / 'Commonwealthx0003y0002.gid'
    _write_gid(gid, MODEL, count, seed=seed)
    return read_gid(gid)


# ---------------------------------------------------------------- the patch of placements


def test_patch_is_the_densest_square_of_the_cell(tmp_path):
    cell = _cell(tmp_path)
    inst = np.concatenate([g.instances for g in cell.groups])
    data = viewerdata.patch(cell, MODEL.upper(), 4)
    assert data['cell'] == 'Commonwealthx0003y0002' and data['size'] == viewerdata.PATCH_SIZE
    assert data['in_cell'] == len(inst)
    bins = int(CELL_SIZE // viewerdata.PATCH_SIZE)
    bx, by = (np.clip((inst[:, i] / viewerdata.PATCH_SIZE).astype(int), 0, bins - 1) for i in (0, 1))
    counts = np.bincount(by * bins + bx, minlength=bins * bins)
    best = int(counts.argmax())
    rows = np.asarray(data['placements'])
    assert len(rows) == data['in_square'] == counts.max() <= viewerdata.PATCH_MAX
    # Every placement of that square, around its centre, with what the proxies give it.
    chosen = inst[by * bins + bx == best]
    assert np.abs(rows[:, :2]).max() <= viewerdata.PATCH_SIZE / 2 + 1e-6
    centre = ((best % bins + 0.5) * viewerdata.PATCH_SIZE, (best // bins + 0.5) * viewerdata.PATCH_SIZE)
    assert np.allclose(rows[:, 0] + centre[0], chosen[:, 0], atol=0.006)
    assert np.allclose(rows[:, 1] + centre[1], chosen[:, 1], atol=0.006)
    assert np.allclose(rows[:, 4], 1.0 + chosen[:, 13], atol=1e-4)  # height scale
    assert np.allclose(rows[:, 5], chosen[:, 3], atol=1e-4)  # brightness
    assert list(rows[:, 6]) == list(variant_indices(cell.cell_x, cell.cell_y, chosen, 4, CELL_SIZE))
    assert (rows[:, 7] == 1).all()  # no Terrain shading: white LOD vertex colours
    # The turn about the vertical axis is where the placement's matrix sends the model's +X.
    assert np.allclose(np.cos(rows[:, 2]), chosen[:, 4] / np.hypot(chosen[:, 4], chosen[:, 7]), atol=1e-4)
    assert viewerdata.patch(cell, r'landscape\grass\other.nif', 4) is None


def test_patch_scaling_terrain_and_thinning(tmp_path, monkeypatch):
    cell = _cell(tmp_path, count=5000)
    g = cell.groups[0]
    # Uniform scaling scales the width too; without it only the height.
    for uniform in (True, False):
        g.uniform_scaling = uniform
        rows = np.asarray(viewerdata.patch(cell, MODEL, 1)['placements'])
        assert np.allclose(rows[:, 3], rows[:, 4] if uniform else 1.0)
        assert (rows[:, 6] == 0).all()
    terrain = TerrainBrightness(0.9, 0.5, 1.1, 0.9)
    rows = np.asarray(viewerdata.patch(cell, MODEL, 1, terrain)['placements'])
    assert np.allclose(rows[:, 7], terrain.factor(rows[:, 5].astype(np.float32)), atol=2e-4) and rows[:, 7].min() < 1
    # A square with more placements than the preview draws is thinned evenly.
    monkeypatch.setattr(viewerdata, 'PATCH_MAX', 25)
    data = viewerdata.patch(cell, MODEL, 1)
    assert data['in_square'] > 25 and len(data['placements']) == 25


def test_inventory_finds_each_models_densest_cell(tmp_path):
    other = r'landscape\grass\other01.nif'
    _write_gid(tmp_path / 'Commonwealthx0000y0000.gid', MODEL, 40, seed=1)
    _write_gid(tmp_path / 'Commonwealthx0001y0000.gid', MODEL, 300, seed=2)
    _write_gid(tmp_path / 'Commonwealthx0002y0000.gid', other, 20, seed=3)
    densest = {}
    inventory = staging.inventory_gid_models(tmp_path, None, densest)
    assert set(inventory) == set(densest) == {MODEL, other}
    assert densest == {MODEL: 'Commonwealthx0001y0000.gid', other: 'Commonwealthx0002y0000.gid'}


# ---------------------------------------------------------------- what the bake writes


def test_bake_writes_the_preview_inputs_only_when_asked(tmp_path):
    staged = _stage(tmp_path / 'stage')
    look = VisualSettings(billboard_variants=2.0, lod_specular=60.0)
    plain = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'a', workers=1, quality='high', visual=look)
    assert not (tmp_path / '_staging').exists() and not list((tmp_path / 'a').rglob('*.png'))
    root = tmp_path / 'pv'
    with_data = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'b', workers=1, quality='high', visual=look, viewer_root=root
    )
    # The game output is the same with and without.
    assert with_data == plain
    assert {p.name: p.read_bytes() for p in (tmp_path / 'a').rglob('*.dds')} == {
        p.name: p.read_bytes() for p in (tmp_path / 'b').rglob('*.dds')
    }
    for view in with_data[1][MODEL].views:
        nd = np.asarray(Image.open(viewerdata.aux_path(root, view.texture, 'nd')))
        sp = np.asarray(Image.open(viewerdata.aux_path(root, view.texture, 'sp')))
        assert nd.shape == sp.shape == (view.canvas_height, view.canvas_width, 3)
        assert len(np.unique(nd.reshape(-1, 3), axis=0)) > 4  # a real normal map
        assert sp[..., 2].max() > 0  # the ridge mask
    with pytest.raises(ValueError):
        viewerdata.aux_path(root, 'x.dds', 'zz')


def test_lod_specular_can_be_remade_from_the_preview_image(tmp_path):
    # What the preview does with <name>_sp.png, in Python: the same numbers as the bake's map.
    rng = np.random.default_rng(2)
    detail = rng.integers(60, 200, (16, 32, 3), dtype=np.uint8)
    detail[..., 2] = 230
    raw = rng.integers(0, 256, (16, 32, 3), dtype=np.uint8)
    mask = viewerdata.ridge_mask(detail)
    assert np.abs(mask / 255.0 - specular_ridge_mask(detail)).max() <= 0.5 / 255 + 1e-6
    consts = viewerdata.look(VisualSettings())['specular']
    for percent in (0.0, 35.0, 100.0):
        want = apply_lod_specular(raw, detail, percent)
        s = percent / 100.0
        m = mask / 255.0
        r = np.floor(raw[..., 0] * s * (consts['matte_floor'] + (1 - consts['matte_floor']) * m) + 0.5)
        g = np.floor(np.minimum(raw[..., 1], 255 * (consts['gloss_threshold'] + consts['gloss_range'] * m * s)) + 0.5)
        if s <= 0:
            r, g = np.zeros_like(r), np.zeros_like(g)
        assert np.abs(r - want[..., 0]).max() <= 1 and np.abs(g - want[..., 1]).max() <= 1


def test_real_model_file(tmp_path):
    staged = _stage(tmp_path / 'stage')
    mesh, mat = staged.meshes[MODEL], staged.resolved_materials[MATERIAL]
    mat = pipeline.replace(
        mat,
        back_lighting=True,
        backlight_power=0.7,
        subsurface=True,
        subsurface_rolloff=3.0,
        wetness_spec_scale=0.5,
        wetness_spec_power_scale=0.25,
    )
    viewerdata.write_model(tmp_path / 'pv', MODEL, mesh, mat, tmp_path / 'stage')
    path = viewerdata.model_path(tmp_path / 'pv', MODEL)
    assert path.name == stable_stem(MODEL) + '.json'
    data = viewerdata.read_model_data(tmp_path / 'pv', MODEL)
    assert data['patch'] is None  # not written yet
    assert np.allclose(data['mesh']['positions'], mesh.vertices, atol=1e-4)
    assert data['mesh']['triangles'] == mesh.triangles.tolist()
    assert np.allclose(data['mesh']['normals'], mesh.normals, atol=1e-5)
    assert np.allclose(data['mesh']['tangents'], mesh.tangents, atol=1e-5)
    m = data['material']
    assert (m['alpha_test'], m['alpha_ref'], m['back_lighting'], m['backlight_power']) == (True, 128, True, 0.7)
    # What the preview needs to light real grass as the game does.
    assert (m['subsurface'], m['subsurface_rolloff']) == (True, 3.0)
    assert (m['wetness_spec_scale'], m['wetness_spec_power_scale']) == (0.5, 0.25)
    assert m['uv_scale'] == [1.0, 1.0] and m['tile'] == [bool(mat.tile_u), bool(mat.tile_v)]
    assert data['textures'] == {'diffuse': mat.diffuse, 'normal': mat.normal, 'specular': mat.specular}
    # A texture that was not staged is left out: the preview then does without it.
    lost = pipeline.replace(mat, normal=r'textures\fake\lost_n.dds', specular_enabled=False)
    viewerdata.write_model(tmp_path / 'pv', MODEL, mesh, lost, tmp_path / 'stage')
    assert viewerdata.read_model_data(tmp_path / 'pv', MODEL)['textures'] == {
        'diffuse': mat.diffuse,
        'normal': '',
        'specular': '',
    }
    viewerdata.write_patch(tmp_path / 'pv', MODEL, {'placements': [[0, 0, 0, 1, 1, 1, 0, 1]]})
    assert viewerdata.read_model_data(tmp_path / 'pv', MODEL)['patch']['placements'][0][3] == 1
    with pytest.raises(FileNotFoundError):
        viewerdata.read_model_data(tmp_path / 'pv', r'landscape\grass\never.nif')


def test_look_carries_the_settings_and_the_constants():
    look = viewerdata.look(VisualSettings(normal_bake='lean', lean_angle=30, up_blend=20, normal_map='dome'))
    assert (look['normal_bake'], look['lean_angle'], look['up_blend'], look['normal_map']) == (
        'lean',
        30.0,
        20.0,
        'dome',
    )
    assert look['alpha_cutoff'] == 128 and look['dome_reach'] == 0.9 and look['bleed_steps'] == 8
    assert set(look['contour']) == {
        'default_tilt',
        'base_up',
        'base_horizontal',
        'profile_min',
        'profile_max',
        'profile_strength',
    }
    json.dumps(look)


# ---------------------------------------------------------------- a full build and the server


def test_full_build_writes_models_and_patches_and_the_server_hands_them_out(tmp_path, monkeypatch):
    from test_live_panels import _full_build

    real_stage = pipeline.stage_active_assets
    summary, events = _full_build(tmp_path, monkeypatch, quality='high')
    del real_stage
    out = tmp_path / 'out'
    root = out / '_staging' / 'Preview'
    model = next(e for e in events if e['type'] == 'model')
    assert model['look']['normal_bake'] == 'contour'
    plane = model['planes'][0]
    assert len(plane['position_uv']) == len(plane['tile_uvs']) == len(plane['positions']) and plane['field']['profile']
    data = viewerdata.read_model_data(root, MODEL)
    assert data['mesh']['positions'] and data['material']['alpha_test']
    # (the synthetic stage does not run the inventory, so this build has no patch)
    assert data['patch'] is None
    textures = [e['texture'] for e in events if e['type'] == 'texture']
    assert textures and all(viewerdata.aux_path(root, t, k).is_file() for t in textures for k in ('nd', 'sp'))

    spec = importlib.util.spec_from_file_location('fo4grasslod_webui_viewerdata', ROOT / 'webui.py')
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    webui.OUTPUT_DIR = out
    name = Path(*textures[0].split('\\')).name
    with pytest.raises(FileNotFoundError):
        webui._viewer_aux(name, 'nd')  # only textures the current job reported
    webui.JOB.textures[name] = out / 'Runtime' / Path(*textures[0].split('\\'))
    assert webui._viewer_aux(name, 'nd')[:4] == b'\x89PNG'
    res = data['textures']['diffuse']
    mips = webui._source_texture_mips(res)
    assert mips['levels'][0]['width'] <= 1024 and mips['levels'][-1]['width'] >= 1
    png = webui._source_texture_png(res, mips['levels'][0]['level'])
    assert png[:4] == b'\x89PNG' and webui._source_texture_png(res, mips['levels'][0]['level']) == png  # from disk
    for bad in (r'textures\..\..\secret.dds', r'meshes\x.dds', 'textures\\a.png', r'textures\fake\nothere.dds', 7):
        with pytest.raises(FileNotFoundError):
            webui._source_texture_file(bad)


def test_patches_are_written_from_the_staged_inventory(tmp_path):
    staged = _stage(tmp_path / 'stage')
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 30, seed=1)
    _write_gid(gids / 'Commonwealthx0001y0000.gid', MODEL, 700, seed=2)
    densest = {}
    staging.inventory_gid_models(gids, None, densest)
    staged = pipeline.replace(staged, densest_cells=densest)
    assert pipeline._write_viewer_patches(tmp_path / 'pv', gids, staged, VisualSettings()) == 1
    data = viewerdata.read_model_data  # (needs the model file too)
    patch = json.loads(viewerdata.patch_path(tmp_path / 'pv', MODEL).read_text())
    assert patch['cell'] == 'Commonwealthx0001y0000' and patch['in_cell'] == 700 and len(patch['placements']) > 0
    assert max(r[6] for r in patch['placements']) <= 3  # four variations by default
    del data
    # A cell that is gone (culled away) or a model without one: no patch, no error.
    assert pipeline._write_viewer_patches(tmp_path / 'pv2', tmp_path / 'stage', staged, VisualSettings()) == 0
    assert runtime_texture_path(MODEL)  # (the model exists; only its patch is missing)
