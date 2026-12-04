"""The own pipeline is the default (the Rust code on, the built-in reader for the game
files). Settings saved before then held the old default, 'check', which moves to the new one
once; a 'check' chosen after that is kept."""

from __future__ import annotations

import json

import pytest


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    import webui

    path = tmp_path / 'webui_settings.json'
    monkeypatch.setattr(webui, 'SETTINGS_FILE', path)
    monkeypatch.setattr(webui, 'discover_tool_paths', lambda app_dir, data: {})

    def load(saved=None):
        if saved is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(json.dumps(saved), encoding='utf-8')
        return webui._load_settings()

    return webui, path, load


def test_no_settings_mean_the_own_pipeline(settings):
    _, _, load = settings
    got = load()
    assert got['rust'] == 'on' and got['resource_reader'] == 'own'


def test_the_old_default_moves_once(settings):
    webui, path, load = settings
    got = load({'rust': 'check', 'resource_reader': 'check', 'workers': 'auto'})
    assert got['rust'] == 'on' and got['resource_reader'] == 'own'
    # other choices made before 0.2.9.51 stay
    got = load({'rust': 'off', 'resource_reader': 'xedit'})
    assert got['rust'] == 'off' and got['resource_reader'] == 'xedit'
    # 'check' chosen and saved stays too
    webui._save_settings({'rust': 'check', 'resource_reader': 'check', 'workers': 'auto'})
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['pipeline_defaults'] == webui.PIPELINE_DEFAULTS
    assert saved['rust'] == 'check' and saved['resource_reader'] == 'check'
    got = webui._load_settings()
    assert got['rust'] == 'check' and got['resource_reader'] == 'check'


def test_the_library_default_stays_the_check():
    """The Python API (and so the tests) keeps 'check', where the Rust code is compared."""
    import inspect

    from fo4grasslod import rust, pipeline, resources

    assert rust.DEFAULT_MODE == 'check' and resources.DEFAULT_MODE == 'check'
    params = inspect.signature(pipeline.run_full_build).parameters
    assert params['rust'].default == 'check' and params['resource_reader'].default == 'check'


def test_the_webui_sends_and_reads_the_rust_setting_by_its_name():
    # the page's control, the settings it sends and the ones it shows all say 'rust'
    from pathlib import Path

    static = Path(__file__).resolve().parents[1] / 'webui_static'
    page = (static / 'index.html').read_text(encoding='utf-8')
    script = (static / 'app.js').read_text(encoding='utf-8')
    assert 'id="rust"' in page and '>Rust code<' in page
    assert "rust: $('rust').value," in script and 'j.rust' in script
    assert 'native' not in page.lower() and 'native' not in script.lower()


def test_a_setting_saved_as_native_is_read_as_rust(tmp_path, monkeypatch):
    import json

    import webui

    path = tmp_path / 'settings.json'
    path.write_text(json.dumps({'native': 'off', 'pipeline_defaults': webui.PIPELINE_DEFAULTS}))
    monkeypatch.setattr(webui, 'SETTINGS_FILE', path)
    got = webui._load_settings()
    assert got['rust'] == 'off' and 'native' not in got


def test_the_gpu_renderer_default_moves_once(settings):
    """0.2.9.64: the GPU renderer is the default. 'cpu' saved before then was the old default
    and moves to 'gpu' once; 'cpu' chosen after that is kept."""
    webui, path, load = settings
    assert load()['renderer'] == 'gpu'  # no settings
    for saved_with in (None, '0.2.9.51', '0.2.9.63', 'unreadable'):
        saved = {'renderer': 'cpu', 'rust': 'off', 'resource_reader': 'xedit'}
        if saved_with is not None:
            saved['pipeline_defaults'] = saved_with
        got = load(saved)
        assert got['renderer'] == 'gpu' and got['pipeline_defaults'] == webui.PIPELINE_DEFAULTS
        assert got['rust'] == 'off' and got['resource_reader'] == 'xedit'
    # 0.2.9.51's move does not run again for settings saved after it
    got = load({'renderer': 'cpu', 'rust': 'check', 'resource_reader': 'check', 'pipeline_defaults': '0.2.9.51'})
    assert got['renderer'] == 'gpu' and got['rust'] == 'check' and got['resource_reader'] == 'check'
    # 'cpu' chosen and saved now stays
    webui._save_settings({'renderer': 'cpu', 'workers': 'auto'})
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['pipeline_defaults'] == '0.2.9.64' and saved['renderer'] == 'cpu'
    assert webui._load_settings()['renderer'] == 'cpu'
    assert load({'renderer': 'nonsense', 'pipeline_defaults': '0.2.9.64'})['renderer'] == 'gpu'


def test_the_library_renderer_stays_the_cpu():
    """The Python API (and so the tests and the reference bakes) keeps the CPU renderer, whose
    output does not depend on the graphics card; the CLI and the WebUI use the GPU."""
    import inspect

    from fo4grasslod import pipeline

    for fn in (pipeline.run_full_build, pipeline.bake_runtime_textures, pipeline._bake_billboard_model):
        assert inspect.signature(fn).parameters['renderer'].default == 'cpu'
