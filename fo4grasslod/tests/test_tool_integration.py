from __future__ import annotations

import json
from pathlib import Path
import pytest

from fo4grasslod.postbuild import cleanup_xedit_artifacts, install_xlodgen_options, xlodgen_command
from fo4grasslod.tool_paths import discover_tool_paths, texconv_for_xlodgen, update_settings_file


def touch(p: Path, data: bytes = b'x') -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_discovery_prefers_64_bit_tools_and_xlodgen_texconv(tmp_path: Path):
    app = tmp_path / 'Tools' / 'FO4GrassLODGen'
    app.mkdir(parents=True)
    touch(tmp_path / 'Tools' / 'xEdit' / 'FO4Edit.exe')
    fo4 = touch(tmp_path / 'Tools' / 'xEdit' / 'FO4Edit64.exe')
    touch(tmp_path / 'Tools' / 'xLODGen' / 'xLODGen.exe')
    xlod = touch(tmp_path / 'Tools' / 'xLODGen' / 'xLODGenx64.exe')
    touch(xlod.parent / 'Edit Scripts' / 'Texconv.exe')
    tex = touch(xlod.parent / 'Edit Scripts' / 'Texconvx64.exe')

    found = discover_tool_paths(app)
    assert Path(found['fo4edit']) == fo4.resolve()
    assert Path(found['xlodgen']) == xlod.resolve()
    assert Path(found['texconv']) == tex.resolve()
    assert texconv_for_xlodgen(xlod) == tex.resolve()


def test_a_saved_32_bit_path_is_kept_as_chosen(tmp_path: Path):
    app = tmp_path / 'app'
    app.mkdir()
    fo4_32 = touch(app / 'FO4Edit.exe')
    touch(app / 'FO4Edit64.exe')
    found = discover_tool_paths(app, {'fo4edit': str(fo4_32)})
    assert Path(found['fo4edit']) == fo4_32.resolve()


@pytest.fixture
def no_tool_env(monkeypatch):
    for name in ('FO4EDIT_PATH', 'XEDIT_PATH', 'XLODGEN_PATH', 'FO4LODGEN_PATH', 'TEXCONV_PATH'):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize('name', ['FO4Edit.exe', 'xFOEdit.exe', 'xEdit.exe'])
def test_a_32_bit_xedit_is_taken_when_there_is_no_64_bit_one(tmp_path: Path, no_tool_env, name):
    app = tmp_path / 'app'
    app.mkdir()
    fo4_32 = touch(app / name)
    touch(app / 'xLODGen.exe')
    touch(app / 'Texconv.exe')
    found = discover_tool_paths(app)
    assert Path(found['fo4edit']) == fo4_32.resolve()
    # xLODGen and texconv are still found by their 64-bit names only
    assert 'xlodgen' not in found
    assert 'texconv' not in found


@pytest.mark.parametrize('name', ['FO4Edit64.exe', 'xFOEdit64.exe', 'xEdit64.exe'])
def test_a_64_bit_xedit_anywhere_wins_over_a_32_bit_one_found_first(tmp_path: Path, no_tool_env, monkeypatch, name):
    # The app folder is scanned before its parent, and the environment variable before both.
    app = tmp_path / 'Tools' / 'FO4GrassLODGen'
    app.mkdir(parents=True)
    touch(app / 'FO4Edit.exe')
    monkeypatch.setenv('XEDIT_PATH', str(touch(tmp_path / 'elsewhere' / 'xEdit.exe')))
    fo4 = touch(tmp_path / 'Tools' / 'xEdit' / name)
    found = discover_tool_paths(app)
    assert Path(found['fo4edit']) == fo4.resolve()


def test_the_first_32_bit_xedit_in_discovery_order_is_kept(tmp_path: Path, no_tool_env, monkeypatch):
    app = tmp_path / 'Tools' / 'FO4GrassLODGen'
    app.mkdir(parents=True)
    touch(tmp_path / 'Tools' / 'xEdit' / 'FO4Edit.exe')
    chosen = touch(tmp_path / 'env' / 'xFOEdit.exe')
    monkeypatch.setenv('FO4EDIT_PATH', str(chosen))
    assert Path(discover_tool_paths(app)['fo4edit']) == chosen.resolve()


def test_discovery_reports_a_32_bit_xedit(tmp_path: Path, no_tool_env, capsys):
    from fo4grasslod import tool_paths

    app = tmp_path / 'app'
    app.mkdir()
    fo4_32 = touch(app / 'FO4Edit.exe')
    settings = app / 'webui_settings.json'
    assert tool_paths.main(['--settings', str(settings), '--app-dir', str(app)]) == 0
    assert f'  fo4edit: {fo4_32.resolve()} (32-bit)' in capsys.readouterr().out
    assert json.loads(settings.read_text(encoding='utf-8'))['fo4edit'] == str(fo4_32.resolve())


def test_discovery_preserves_explicit_texconv_disable(tmp_path: Path):
    app = tmp_path / 'app'
    app.mkdir()
    xlod = touch(app / 'xLODGenx64.exe')
    tex = touch(app / 'Edit Scripts' / 'Texconvx64.exe')
    settings = app / 'webui_settings.json'
    settings.write_text(json.dumps({'xlodgen': str(xlod), 'use_texconv': False}), encoding='utf-8')
    data = update_settings_file(settings, app)
    assert data['use_texconv'] is False
    assert Path(data['texconv']) == tex.resolve()


def test_postbuild_cleanup_and_xlodgen_options(tmp_path: Path):
    fo4 = touch(tmp_path / 'xEdit' / 'FO4Edit.exe')
    scripts = fo4.parent / 'Edit Scripts'
    scripts.mkdir()
    temp_names = [
        'FO4GrassLOD_Copy.pas',
        'FO4GrassLOD_Copy.session.txt',
        'FO4GrassLOD_Copy.deadbeef.job.1.txt',
        'FO4GrassLOD_Copy.deadbeef.result.1.txt',
    ]
    for name in temp_names:
        touch(scripts / name)
    keep = touch(scripts / 'OtherScript.pas')

    removed = cleanup_xedit_artifacts(fo4)
    assert {p.name for p in removed} == set(temp_names)
    assert keep.exists()

    xlod = touch(tmp_path / 'xLODGen' / 'xLODGenx64.exe')
    options = touch(
        tmp_path / 'Output' / '_generation' / 'FO4LODGen_Fallout4_Commonwealth_Options.txt', b'Resource=test\n'
    )
    installed = install_xlodgen_options(xlod, options)
    assert installed.read_bytes() == options.read_bytes()
    runtime = tmp_path / 'Output' / 'Runtime'
    assert xlodgen_command(xlod, runtime) == [str(xlod.resolve()), '-lodgen', '-FO4', f'-o:{runtime.resolve()}']


def test_dds_writers_switch_to_texconv_payloads(monkeypatch, tmp_path: Path):
    import struct
    import numpy as np
    from fo4grasslod import dds

    monkeypatch.setattr(dds._texconv, 'active', lambda: True)

    calls = []

    def fake_encode(levels, fmt):
        out = []
        for level in levels:
            h, w = level.shape[:2]
            out.append(bytes(max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16))
        return out

    monkeypatch.setattr(dds._texconv, 'encode_levels', fake_encode)

    def fake_encode_textures(textures, fmt):
        # (a texture's distinct blocks and a probe level go to texconv in one run)
        calls.append(fmt)
        return [fake_encode(levels, fmt) for levels in textures]

    monkeypatch.setattr(dds._texconv, 'encode_textures', fake_encode_textures)

    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    diffuse = tmp_path / 'd.dds'
    dds.write_dxt5_mipped(diffuse, rgba)
    raw = diffuse.read_bytes()
    assert raw[84:88] == b'DX10'
    assert struct.unpack_from('<I', raw, 128)[0] == 98  # BC7_UNORM

    rgb = np.full((8, 8, 3), 128, dtype=np.uint8)
    normal = tmp_path / 'n.dds'
    dds.write_bc5_mipped(normal, rgb)
    raw = normal.read_bytes()
    assert raw[84:88] == b'BC5U'
    assert calls == ['bc7', 'bc5']


def test_webui_skip_generation_defaults_and_command(tmp_path, monkeypatch):
    import webui

    fo4 = touch(tmp_path / 'FO4Edit.exe')
    gids = tmp_path / 'Grass'
    gids.mkdir()
    touch(gids / 'Commonwealthx0000y0000.gid')

    monkeypatch.setattr(webui, '_is_windows', lambda: True)
    data = {
        'fo4edit': str(fo4),
        'gids': str(gids),
        'workers': 'auto',
        'worker_ram_reserve': 35,
        'use_texconv': False,
        'adaptive_geometry': True,
        'triangle_allowance': 1.75,
        'skip_generation': ['mud', 'custom'],
        'base_size': 64,
        'detail_strength': 1.25,
        'lod_grass_brightness': 115,
    }
    cmd, _ = webui._validate_payload(data)
    i = cmd.index('--worker-ram-reserve')
    assert cmd[i + 1] == '35'
    i = cmd.index('--skip-generation')
    assert cmd[i + 1] == 'mud,custom'
    i = cmd.index('--triangle-allowance')
    assert cmd[i + 1] == '1.75'
    i = cmd.index('--detail-strength')
    assert cmd[i + 1] == '1.25'
    i = cmd.index('--lod-grass-brightness')
    assert cmd[i + 1] == '115'
    assert webui._skip_keywords({}) == ['mud', 'debris', 'rock', 'rubble', 'phalt', 'kelp', 'trash']
    assert webui._skip_keywords({'skip_generation': []}) == []
    assert webui._triangle_allowance({}, strict=True) == 1.45
    assert webui._triangle_allowance({'triangle_allowance': '2'}, strict=True) == 2.0
    assert webui._detail_strength({}, strict=True) == 0.25  # defaults
    assert webui._detail_strength({'detail_strength': '1.25'}, strict=True) == 1.25
    assert webui._lod_grass_brightness({}, strict=True) == 100.0
    assert webui._lod_grass_brightness({'lod_grass_brightness': '115'}, strict=True) == 115.0
    with pytest.raises(ValueError):
        webui._triangle_allowance({'triangle_allowance': '2.01'}, strict=True)
    with pytest.raises(ValueError):
        webui._detail_strength({'detail_strength': '3.01'}, strict=True)
    with pytest.raises(ValueError):
        webui._lod_grass_brightness({'lod_grass_brightness': '161'}, strict=True)
    assert webui._worker_ram_reserve({}, strict=True) == 20.0
    assert webui._worker_ram_reserve({'worker_ram_reserve': '35'}, strict=True) == 35.0
    with pytest.raises(ValueError):
        webui._worker_ram_reserve({'worker_ram_reserve': '91'}, strict=True)


def test_webui_browse_initial_directories_and_manual_texconv(tmp_path, monkeypatch):
    import webui

    xedit_dir = tmp_path / 'xEdit'
    xedit_dir.mkdir()
    fo4 = touch(xedit_dir / 'FO4Edit64.exe')
    xlod_dir = tmp_path / 'xLODGen'
    xlod_dir.mkdir()
    xlod = touch(xlod_dir / 'xLODGenx64.exe')
    scripts = xlod_dir / 'Edit Scripts'
    scripts.mkdir()
    tex = touch(scripts / 'Texconvx64.exe')
    gids = tmp_path / 'Grass'
    gids.mkdir()
    touch(gids / 'Commonwealthx0000y0000.gid')

    assert Path(webui._browse_initial_directory('xlodgen', str(xlod))) == xlod_dir.resolve()
    assert Path(webui._browse_initial_directory('fo4edit', str(fo4))) == xedit_dir.resolve()
    assert Path(webui._browse_initial_directory('texconv', '', str(xlod))) == scripts.resolve()

    monkeypatch.setattr(webui, '_is_windows', lambda: True)
    cmd, _ = webui._validate_payload(
        {
            'fo4edit': str(fo4),
            'xlodgen': str(xlod),
            'texconv': str(tex),
            'gids': str(gids),
            'workers': 'auto',
            'use_texconv': True,
            'triangle_allowance': 1.45,
            'base_size': 64,
        }
    )
    i = cmd.index('--texconv')
    assert Path(cmd[i + 1]) == tex.resolve()


def test_webui_reads_the_build_output_as_utf8(tmp_path, monkeypatch):
    """The build writes its output in UTF-8, as the WebUI reads it, whatever the default of the
    environment. Python 3.11 to 3.14 on Windows write a pipe in the ANSI code page;
    PYTHONIOENCODING=cp1250 stands in for that here. Before, 'Łódź' came out garbled and a
    character outside the code page ('東京') stopped the build. The pipe is closed after."""
    import sys
    import time

    import webui

    text = 'Łódź 東京 ✓'
    child = [sys.executable, '-c', f'print({text!r}); print("done")']
    monkeypatch.setenv('PYTHONIOENCODING', 'cp1250')
    monkeypatch.setattr(webui, 'JOB', webui.JobState())
    monkeypatch.setattr(webui, '_validate_payload', lambda data: (child, str(tmp_path)))
    monkeypatch.setattr(webui, '_save_settings', lambda data: None)
    finished = []
    reader = webui._reader_thread
    monkeypatch.setattr(webui, '_reader_thread', lambda proc: (reader(proc), finished.append(proc)))

    webui._start_job({})
    deadline = time.monotonic() + 60
    while not finished and time.monotonic() < deadline:
        time.sleep(0.02)
    assert finished, 'the build process did not end'
    assert (webui.JOB.state, webui.JOB.exit_code) == ('complete', 0)
    assert webui.JOB.logs == [text, 'done']
    assert finished[0].stdout.closed
