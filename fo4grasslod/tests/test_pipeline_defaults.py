"""The WebUI's pipeline defaults: the Rust code on, the built-in reader for the game files, the
GPU renderer. A saved choice is kept as saved; the Python API keeps 'check' and the CPU."""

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


def test_a_saved_choice_is_kept(settings):
    webui, path, load = settings
    for rust, reader in (('check', 'check'), ('off', 'xedit'), ('on', 'own')):
        got = load({'rust': rust, 'resource_reader': reader, 'workers': 'auto'})
        assert got['rust'] == rust and got['resource_reader'] == reader
    webui._save_settings({'rust': 'check', 'resource_reader': 'check', 'workers': 'auto'})
    saved = json.loads(path.read_text(encoding='utf-8'))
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


def test_names_the_settings_no_longer_have_are_not_read(settings):
    _, _, load = settings
    got = load({'native': 'off', 'cull_sealed': True, 'cull_hidden': True, 'variants_auto': False})
    assert got['rust'] == 'on' and got['cull_grass'] == 'strong' and got['billboard_variants'] == 4.0


def test_the_gpu_renderer_is_the_default(settings):
    webui, path, load = settings
    assert load()['renderer'] == 'gpu'  # no settings
    assert load({'renderer': 'cpu'})['renderer'] == 'cpu'
    assert load({'renderer': 'nonsense'})['renderer'] == 'gpu'
    webui._save_settings({'renderer': 'cpu', 'workers': 'auto'})
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['renderer'] == 'cpu' and 'pipeline_defaults' not in saved
    assert webui._load_settings()['renderer'] == 'cpu'


def test_the_library_renderer_stays_the_cpu():
    """The Python API (and so the tests and the reference bakes) keeps the CPU renderer, whose
    output does not depend on the graphics card; the CLI and the WebUI use the GPU."""
    import inspect

    from fo4grasslod import pipeline

    for fn in (pipeline.run_full_build, pipeline.bake_runtime_textures, pipeline._bake_billboard_model):
        assert inspect.signature(fn).parameters['renderer'].default == 'cpu'
