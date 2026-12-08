"""Terrain shading: the cache's blade brightness as LOD vertex colours."""

from __future__ import annotations

import numpy as np
import pytest

from fo4grasslod import grassgen, nif_proxy, terrain
from fo4grasslod.geometry import CardSpec, CellProxyGeometry, ProxyShape, build_proxy
from fo4grasslod.gid import read_gid
from fo4grasslod.source_nif import read_source_mesh
from fo4grasslod.staging import inventory_gid_models
from fo4grasslod.visual import from_mapping
from plain_look import plain

MODEL = 'Landscape\\Grass\\TestGrass.nif'


def cell(folder, brightness, cx=3, cy=4):
    n = len(brightness)
    rng = np.random.default_rng(7)
    rows = np.zeros((n, 16), np.float32)
    rows[:, 0] = rng.uniform(100, 4000, n) + cx * 4096
    rows[:, 1] = rng.uniform(100, 4000, n) + cy * 4096
    rows[:, 3] = brightness
    rows[:, 4] = rows[:, 9] = rows[:, 11] = 1.0
    data = grassgen.encode_cell(cx, cy, {0x800: (grassgen.Grass(0x800, MODEL), [rows.tolist(), [], [], []])}, {})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / grassgen.cell_file_name(cx, cy)
    path.write_bytes(data)
    return path


def test_plan_keeps_the_calibrated_mean_and_spreads_the_blades():
    b = np.linspace(0.45, 0.9, 1000)
    t = terrain.plan(terrain.brightness_histogram(b), 100)
    assert t.reference == pytest.approx(0.9, abs=1 / terrain.HIST_BINS)
    c = t.factor(b)
    assert c.max() <= 1.0 and c.min() == pytest.approx(0.5, abs=0.01)
    # The texture gain cancels the mean linear factor, so the average blade is unchanged.
    assert t.gain * np.mean(c.astype(np.float64) ** terrain.VERTEX_GAMMA) == pytest.approx(1.0, rel=0.02)
    half = terrain.plan(terrain.brightness_histogram(b), 50)
    assert half.factor(b).min() == pytest.approx(0.75, abs=0.01) and 1.0 < half.gain < t.gain
    assert terrain.plan(terrain.brightness_histogram(b), 0) is None
    assert terrain.plan(np.zeros(terrain.HIST_BINS, np.int64), 100) is None
    assert terrain.plan(None, 100) is None
    # Gain is capped: a model far below its reference keeps some darkening.
    dark = np.r_[np.full(980, 0.05), np.full(20, 0.99)]
    assert terrain.plan(terrain.brightness_histogram(dark), 100).gain == terrain.MAX_GAIN


def test_vertex_colours_are_grey_per_blade():
    t = terrain.TerrainBrightness(reference=0.8, strength=1.0, gain=1.3, mean_factor=0.77)
    out = terrain.vertex_colors(np.array([0.8, 0.4, 0.9], np.float32), t, 4)
    assert out.shape == (12, 4) and out.dtype == np.uint8
    assert out[:4, :3].tolist() == [[255] * 3] * 4  # at the reference
    assert out[4:8, :3].tolist() == [[128] * 3] * 4  # half the reference
    assert out[8:, 0].tolist() == [255] * 4  # above it: clipped to white
    assert (out[:, 3] == 255).all()


def test_proxy_shapes_carry_the_blade_brightness(tmp_path):
    b = np.array([0.8, 0.4, 0.6, 0.2], np.float32)
    c = read_gid(cell(tmp_path, b))
    t = terrain.TerrainBrightness(0.8, 1.0, 1.2, 0.8)
    plain = build_proxy(c, {MODEL.lower(): CardSpec(60, 80, 0)})
    assert all(s.colors is None for s in plain.shapes)
    lit = build_proxy(c, {MODEL.lower(): CardSpec(60, 80, 0, terrain=t)})
    shape = lit.shapes[0]
    per = shape.vertices_per_instance
    got = shape.colors[::per, 0]
    want = np.floor(t.factor(c.groups[0].instances[:, 3]) * 255 + 0.5)
    assert got.tolist() == want.astype(int).tolist()
    assert len(set(got.tolist())) == 4  # blades differ
    # Same geometry; the NIF switches to the coloured vertex layout and the shader flag.
    assert np.array_equal(shape.vertices, plain.shapes[0].vertices)
    data, _ = nif_proxy.build_proxy_nif(lit)
    q = nif_proxy.parse_proxy_nif(data)
    assert q.shapes[0].colors is not None and np.array_equal(q.shapes[0].colors, shape.colors)


def test_inventory_collects_brightness_histograms(tmp_path):
    cell(tmp_path, np.array([0.5, 0.5, 0.75], np.float32), 3, 4)
    cell(tmp_path, np.array([0.25], np.float32), 5, 4)
    hist = {}
    inv = inventory_gid_models(tmp_path, hist)
    key = MODEL.lower()
    assert inv[key][1] == 4 and int(hist[key].sum()) == 4
    assert reference_bins(hist[key]) == {64: 1, 128: 2, 192: 1}
    assert inventory_gid_models(tmp_path) == inv  # unchanged without the dict


def reference_bins(h):
    return {int(i): int(n) for i, n in enumerate(h) if n}


def _shape(colors):
    v = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 10]], np.float32)
    return ProxyShape(
        MODEL,
        r'textures\terrain\commonwealth\objects\a.dds',
        0,
        v,
        np.zeros((3, 2), np.float32),
        np.tile([0, 1, 0], (3, 1)).astype(np.float32),
        np.tile([1, 0, 0], (3, 1)).astype(np.float32),
        np.tile([0, 0, -1], (3, 1)).astype(np.float32),
        np.array([[0, 1, 2]], np.uint16),
        3,
        'y',
        'triangle',
        True,
        colors,
    )


def test_source_flag_follows_the_shader_not_the_colour_values(tmp_path):
    p = tmp_path / 'source.nif'
    white = np.full((3, 4), 255, np.uint8)
    p.write_bytes(nif_proxy.build_proxy_nif(CellProxyGeometry(0, 0, [_shape(white)]))[0])
    m = read_source_mesh(p)
    assert m.shader_vertex_colors and m.vertex_colors is None
    p.write_bytes(nif_proxy.build_proxy_nif(CellProxyGeometry(0, 0, [_shape(None)]))[0])
    assert not read_source_mesh(p).shader_vertex_colors


def test_setting_defaults_and_range():
    assert plain().terrain_brightness == 0.0  # off by default's in-game test
    assert from_mapping({'terrain_brightness': '100'}, strict=True).terrain_brightness == 100.0
    with pytest.raises(ValueError, match='Terrain shading'):
        from_mapping({'terrain_brightness': 120}, strict=True)
