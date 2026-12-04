"""Advanced visual settings: validation, CLI/WebUI round trip, texture and NIF effects."""

from __future__ import annotations

import argparse
import json
import struct

import numpy as np
import pytest

import webui
from fo4grasslod import nif_proxy, visual
from fo4grasslod.geometry import CardSpec, build_proxy
from fo4grasslod.gid import read_gid
from fo4grasslod.nif_header import split_blocks
from fo4grasslod.shading import MacroNormalField, apply_tint_and_darkening
from test_vertex_colors import MODEL, cell_file


def test_defaults_and_validation():
    # the options' defaults are the shipped ones; VisualSettings() stays the plain look.
    v = visual.from_mapping({}, strict=True)
    assert v == visual.shipped() != visual.VisualSettings()
    assert (v.lod_specular, v.backlight, v.alpha_threshold, v.light_wrap, v.normal_bake) == (
        0.0,
        100.0,
        128,
        100.0,
        'off',
    )
    assert (v.variants_auto, v.build_atlas, v.sort_blades, v.game_gloss, v.normal_map) == (
        True,
        True,
        True,
        True,
        'detail',
    )
    p = visual.VisualSettings()
    assert (p.lod_specular, p.backlight, p.alpha_threshold, p.lean_deg, p.variants_auto) == (
        35.0,
        100.0,
        128,
        None,
        False,
    )
    assert visual.from_mapping({'normal_bake': 'LEAN', 'lean_angle': '30'}, strict=True).lean_deg == 30.0
    with pytest.raises(ValueError, match='Base darkening'):
        visual.from_mapping({'base_darkening': 80}, strict=True)
    with pytest.raises(ValueError, match='Normal bake'):
        visual.from_mapping({'normal_bake': 'sphere'}, strict=True)
    # Non-strict loading (saved settings) falls back to defaults instead of failing.
    assert visual.from_mapping({'tint_r': 'x', 'alpha_cutoff': 999}, strict=False) == visual.shipped()


def test_cli_round_trip():
    v = visual.VisualSettings(
        tint_r=0.9,
        tint_g=1.1,
        tint_b=1.0,
        base_darkening=25,
        darkening_height=50,
        alpha_cutoff=100,
        terrain_brightness=70,
        lod_specular=60,
        backlight=40,
        normal_bake='lean',
        lean_angle=30,
    )
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    assert visual.from_args(ap.parse_args([str(x) for x in visual.cli_arguments(v)])) == v
    assert visual.from_args(ap.parse_args([])) == visual.shipped()
    # Switches that are on by default can be turned off; a count given turns Auto off.
    got = visual.from_args(ap.parse_args(['--no-build-atlas', '--no-sort-blades', '--billboard-variants', '6']))
    assert (got.build_atlas, got.sort_blades, got.variants_auto, got.billboard_variants) == (False, False, False, 6.0)
    assert visual.from_args(ap.parse_args(['--billboard-variants', '6', '--variants-auto'])).variants_auto is True
    assert visual.from_args(ap.parse_args(visual.cli_arguments(visual.VisualSettings()))) == visual.VisualSettings()


def test_tint_and_darkening_change_rgb_only():
    rgba = np.zeros((40, 20, 4), np.uint8)
    rgba[5:35, 4:16, :3] = 150
    rgba[5:35, 4:16, 3] = 255
    assert np.array_equal(apply_tint_and_darkening(rgba), rgba)
    out = apply_tint_and_darkening(rgba, (1.2, 1.0, 0.8), 50.0, 40.0)
    assert np.array_equal(out[..., 3], rgba[..., 3])
    top, base = out[6, 10].astype(int), out[34, 10].astype(int)
    assert top[0] > 150 > top[2]  # tint
    assert base[1] < top[1] * 0.85  # darker at the base
    assert np.array_equal(out[6:15, 10], np.repeat(out[6:7, 10], 9, axis=0))  # untouched above the reach


def test_nif_carries_alpha_cutoff_and_backlight(tmp_path):
    proxy = build_proxy(read_gid(cell_file(tmp_path)), {MODEL.lower(): CardSpec(60, 80, 0)})
    data, _ = nif_proxy.build_proxy_nif(proxy, threshold=96, backlight=0.4)
    q = nif_proxy.parse_proxy_nif(data)
    assert set(q.alpha_thresholds.values()) == {96}
    _, blocks, _ = split_blocks(data)
    shaders = [b for _i, t, _o, b in blocks if t == 'BSLightingShaderProperty']
    assert shaders and all(abs(struct.unpack_from('<f', b, 104)[0] - 0.4) < 1e-6 for b in shaders)
    default, _ = nif_proxy.build_proxy_nif(proxy)
    assert default == nif_proxy.build_proxy_nif(proxy, threshold=128, backlight=1.0)[0]


def test_lean_option_changes_the_basis(tmp_path):
    f = MacroNormalField(0.8, (0.6, 1.0, 1.4))
    card = CardSpec(60, 80, 0, normal_field=f, secondary_normal_field=f)
    c = read_gid(cell_file(tmp_path))
    by_option = build_proxy(c, {MODEL.lower(): card}, lean_deg=30.0).shapes
    v_field = build_proxy(c, {MODEL.lower(): card}).shapes
    for a, d in zip(by_option, v_field):
        assert np.array_equal(a.vertices, d.vertices) and not np.allclose(a.bitangents, d.bitangents)


def test_webui_saves_loads_and_passes_visual_settings(tmp_path, monkeypatch):
    settings = tmp_path / 'settings.json'
    monkeypatch.setattr(webui, 'SETTINGS_FILE', settings)
    webui._save_settings({'lod_specular': '60', 'normal_bake': 'lean', 'lean_angle': '30', 'tint_b': '0.9'})
    saved = json.loads(settings.read_text(encoding='utf-8'))
    assert (saved['lod_specular'], saved['normal_bake'], saved['lean_angle'], saved['tint_b']) == (
        60.0,
        'lean',
        30.0,
        0.9,
    )
    loaded = webui._load_settings()
    assert loaded['backlight'] == 100.0 and loaded['normal_bake'] == 'lean'
    args = visual.cli_arguments(visual.from_mapping(loaded, strict=True))
    assert args[args.index('--normal-bake') + 1] == 'lean' and args[args.index('--lod-specular') + 1] == '60'


def test_cli_help_prints(capsys):
    # The percent settings put a % into their help text; argparse formats help with %.
    from fo4grasslod import cli

    with pytest.raises(SystemExit) as stop:
        cli.main(['--help'])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    assert '--render-scale' in text and '0 to 60% (default 5%)' in text and '--no-build-atlas' in text
