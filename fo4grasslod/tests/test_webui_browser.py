"""The WebUI page in a real browser, driving a full build of synthetic grass.

Opt-in: ``pytest -m browser``. Needs Playwright (``pip install playwright``) and a
Chromium-family browser: Playwright's own (``playwright install chromium``), or the
executable named by FO4GRASSLOD_BROWSER (for example Chrome or Edge).
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod.visual import VisualSettings

pytestmark = pytest.mark.browser
playwright_api = pytest.importorskip('playwright.sync_api')

ROOT = Path(__file__).resolve().parents[2]
FAKE_BUILD = Path(__file__).resolve().parent / 'browser' / 'fake_build.py'
MODELS = 6


def _webui(tmp_path):
    spec = importlib.util.spec_from_file_location('fo4grasslod_webui_browser', ROOT / 'webui.py')
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    webui.OUTPUT_DIR = tmp_path / 'Output'
    webui.SETTINGS_FILE = tmp_path / 'webui_settings.json'
    webui.discover_tool_paths = lambda app, data: {k: data.get(k, '') for k in ('fo4edit', 'xlodgen', 'texconv')}
    real = webui._validate_payload

    def fake_command(data):
        cmd, out = real(data)
        assert cmd[1:3] == ['-m', 'fo4grasslod']
        # The build writes where this WebUI copy serves from (normally both are Output/).
        return [cmd[0], str(FAKE_BUILD)] + cmd[3:] + ['--output', str(webui.OUTPUT_DIR)], out

    webui._validate_payload = fake_command
    return webui


@contextlib.contextmanager
def _server(webui):
    server = ThreadingHTTPServer(('127.0.0.1', 0), webui.Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextlib.contextmanager
def _browser():
    with playwright_api.sync_playwright() as p:
        candidates = [os.environ.get('FO4GRASSLOD_BROWSER'), None, '/usr/bin/google-chrome']
        last = None
        for exe in candidates:
            if exe == '' or (exe and not Path(exe).exists()):
                continue
            try:
                browser = p.chromium.launch(executable_path=exe, args=['--no-sandbox'])
                break
            except Exception as exc:  # no browser at this location
                last = exc
        else:
            pytest.skip(f'no Chromium-family browser available: {last}')
        try:
            yield browser
        finally:
            browser.close()


def _wait_for_build(page, timeout=180, seen=None):
    """The build's end state; ``seen`` (a list) gets the bar's (percent, text) on the way."""
    end = time.time() + timeout
    while time.time() < end:
        state, percent, text = page.evaluate(
            """fetch('/api/status').then(r => r.json()).then(j => [j.state, (j.progress || {}).percent || 0,
                (j.progress || {}).message || ''])"""
        )
        if seen is not None:
            seen.append((percent, text))
        if state in ('complete', 'error'):
            return state
        page.wait_for_timeout(500)
    raise AssertionError('build did not finish')


def test_full_build_in_the_browser(tmp_path, monkeypatch):
    sys.path.insert(0, str(FAKE_BUILD.parent))
    try:
        import synthetic_assets
    finally:
        sys.path.pop(0)
    staged = synthetic_assets.make_models(tmp_path / 'probe', MODELS, 7)
    synthetic_assets.write_cells(tmp_path / 'gids', sorted(staged.meshes), 4, 7)
    fo4edit = tmp_path / 'xEdit' / 'FO4Edit64.exe'
    fo4edit.parent.mkdir()
    fo4edit.write_bytes(b'x')
    monkeypatch.setenv('FAKE_BUILD_MODELS', str(MODELS))
    webui = _webui(tmp_path)
    # (the plain look the steps below were written for, not the shipped defaults of 0.2.9.31)
    plain = {**VisualSettings().to_dict(), 'detail_strength': 1.0, 'lod_grass_brightness': 110.0}
    webui.SETTINGS_FILE.write_text(
        json.dumps(
            {**plain, 'fo4edit': str(fo4edit), 'gids': str(tmp_path / 'gids'), 'workers': '2', 'quality': 'high'}
        ),
        encoding='utf-8',
    )
    errors = []
    with _server(webui) as port, _browser() as browser:
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{port}/')
        page.wait_for_function("document.getElementById('gids').value !== ''")
        assert page.input_value('#quality') == 'high'
        # Card trim: light by default, sent with the build and kept in the settings.
        assert page.input_value('#card_trim') == 'light'
        assert page.locator('#card_trim option').count() == 4
        page.evaluate("document.getElementById('card_trim').closest('details').open = true")  # Advanced
        page.select_option('#card_trim', 'medium')
        assert page.evaluate('payload().card_trim') == 'medium'
        # Render scale: full by default, sent with the build and kept in the settings.
        assert page.input_value('#render_scale') == 'full'
        assert page.locator('#render_scale option').count() == 3
        page.select_option('#render_scale', 'half')
        assert page.evaluate('payload().render_scale') == 'half'
        # Normal bake, Up blend and Normal map.
        assert page.input_value('#normal_bake') == 'contour'
        assert page.locator('#normal_bake option').all_inner_texts() == ['Contour', 'Lean', 'Off']
        assert page.input_value('#up_blend') == '0' and page.input_value('#normal_map') == 'off'
        # Off: no bake for Up blend or the Lean angle to act on.
        page.select_option('#normal_bake', 'off')
        assert page.is_disabled('#up_blend') and page.is_disabled('#lean_angle')
        assert page.evaluate('payload().normal_bake') == 'off'
        page.select_option('#normal_bake', 'contour')
        assert page.is_enabled('#up_blend')
        page.fill('#up_blend', '30')
        page.dispatch_event('#up_blend', 'input')
        assert page.text_content('#up_blend_value') == '30%'
        assert page.is_disabled('#normal_map_strength')  # only with a normal map
        assert page.is_disabled('#smooth_distant_normals')
        page.select_option('#normal_map', 'dome')
        assert page.is_enabled('#normal_map_strength') and page.input_value('#normal_map_strength') == '100'
        # Normal map filtering: a checkbox, sent as on or off
        assert page.is_enabled('#smooth_distant_normals')
        before = page.evaluate('String(payload().smooth_distant_normals)')
        page.evaluate("document.getElementById('smooth_distant_normals').click()")
        after = page.evaluate('String(payload().smooth_distant_normals)')
        assert {before, after} == {'true', 'false'}
        page.evaluate("document.getElementById('smooth_distant_normals').click()")
        assert (
            page.evaluate('[payload().normal_bake, payload().up_blend, payload().normal_map].join()')
            == 'contour,30,dome'
        )

        page.click('#startBtn')
        seen = []
        assert _wait_for_build(page, seen=seen) == 'complete', page.text_content('#log')
        # The bar only goes forward, with one text of what the build does (0.2.9.70).
        shown = [p for p, _t in seen]
        assert shown == sorted(shown) and shown[-1] == 100, seen
        assert all('\n' not in t for _p, t in seen) and page.locator('#phase').count() == 0
        assert 'Card trim: medium' in page.text_content('#log')
        assert json.loads(webui.SETTINGS_FILE.read_text(encoding='utf-8'))['card_trim'] == 'medium'
        assert 'Render scale: half' in page.text_content('#log')
        assert 'normal bake Contour, up blend 30%, normal map dome at 100%' in page.text_content('#log')
        saved = json.loads(webui.SETTINGS_FILE.read_text(encoding='utf-8'))
        assert (saved['normal_bake'], saved['up_blend'], saved['normal_map']) == ('contour', 30.0, 'dome')
        assert json.loads(webui.SETTINGS_FILE.read_text(encoding='utf-8'))['render_scale'] == 'half'
        page.wait_for_timeout(1500)
        assert page.text_content('#statusText').startswith('Build complete')
        assert page.locator('.tile').count() == 2 * MODELS  # High: two views per model
        assert page.text_content('#statsCount').startswith(f'{MODELS} NIFs')
        assert page.text_content('#totTriangles').strip() not in ('', '—')
        assert page.text_content('#totalsNote') == 'Totals of the finished build.'
        # with LOD level ticked the build's totals are those of LOD4 and LOD8 together, and the note says so
        page.evaluate(
            "handleEvent({type: 'totals', vertices: 780, triangles: 260, quad_meshes: 1, triangle_meshes: 3,"
            " lod_levels: '4+8'}); updateTotals()"
        )
        page.wait_for_timeout(700)
        assert page.text_content('#totalsNote') == 'Totals of the finished build, LOD4 and LOD8 together.'
        assert [page.text_content(f'#{k}') for k in ('totTriangles', 'totVertices', 'totQuads', 'totTris')] == [
            '260',
            '780',
            '1',
            '3',
        ]

        # Billboard variants (default 4): a tile shows variation 1 of its texture, clipped to it.
        clip = page.evaluate(
            """() => { const t = document.querySelector('.tile svg svg');
                return t && [t.getAttribute('x'), t.getAttribute('width'), t.querySelector('image').getAttribute('width')]; }"""
        )
        assert clip and float(clip[1]) * 4 == float(clip[2]), clip  # one of four renders in the row

        # 3D preview: opens on a tile, draws something, lists mip levels and variations,
        # switches variation, closes on Escape.
        page.locator('.tile').first.click()
        page.wait_for_timeout(1200)
        assert page.is_visible('#viewer')
        shot = page.locator('#viewerCanvas').screenshot()
        from PIL import Image

        pixels = np.asarray(Image.open(io.BytesIO(shot)).convert('RGB')).astype(int)
        assert pixels.std() > 5  # not a blank canvas
        page.wait_for_function("document.querySelectorAll('#viewerMip option').length > 2", timeout=10000)
        assert page.is_visible('#viewerVariant')
        assert page.locator('#viewerVariant option').count() == 4
        page.select_option('#viewerVariant', '2')
        page.wait_for_timeout(600)
        other_shot = page.locator('#viewerCanvas').screenshot()
        assert other_shot != shot  # another render on another card
        page.locator('#viewerCanvas').focus()
        state = "[viewer.target, viewer.scene.center, viewer.yaw, viewer.pitch, viewer.dist]"
        before = page.evaluate(state)
        # The camera turns about the model's origin (X = Y = 0), halfway up the grass.
        assert np.allclose(before[0], before[1]) and np.allclose(before[1][:2], 0)
        page.keyboard.press('v')
        assert page.input_value('#viewerVariant') == '3'
        # Switching keeps the camera exactly where it was: same centre, angle and distance.
        after = page.evaluate(state)
        assert np.allclose(after[0], before[0], atol=1e-6) and np.allclose(after[1], before[1], atol=1e-6)
        assert np.allclose(after[2:], before[2:])
        # V still works after a plane button takes the focus; Shift+V goes back.
        page.locator('#viewerPlanes button').last.click()
        page.wait_for_timeout(700)
        page.keyboard.press('v')
        assert page.input_value('#viewerVariant') == '0'
        page.keyboard.press('Shift+V')
        assert page.input_value('#viewerVariant') == '3'
        # The rebuilt plane buttons keep the focus, so the keys go on working.
        assert page.evaluate("document.activeElement.closest('#viewerPlanes') !== null")
        page.keyboard.press('v')
        assert page.input_value('#viewerVariant') == '0'
        page.keyboard.press('Escape')
        page.wait_for_timeout(300)
        assert not page.is_visible('#viewer')

        # Clean up and pack (after xLODGen ran into Runtime): a job of its own; the build's
        # tiles and log stay.
        log_before = page.text_content('#log')
        bto = (
            webui.OUTPUT_DIR / 'Runtime' / 'meshes' / 'terrain' / 'commonwealth' / 'objects' / 'commonwealth.4.0.0.bto'
        )
        bto.parent.mkdir(parents=True, exist_ok=True)
        bto.write_bytes(bytes(100))
        assert page.text_content('#packBtn') == 'Clean up and pack' and page.is_enabled('#packBtn')
        page.once('dialog', lambda d: d.accept())
        page.click('#packBtn')
        assert _wait_for_build(page) == 'complete', page.text_content('#log')
        page.wait_for_function("document.getElementById('statusText').textContent.startsWith('Packed LODs.zip')")
        # (the first status read can still be the build's 'complete'; the packing job's own end, and the page's)
        assert _wait_for_build(page) == 'complete'
        page.wait_for_function(
            "!document.getElementById('packBtn').disabled && !document.getElementById('startBtn').disabled"
        )
        assert (webui.OUTPUT_DIR / 'Packed' / 'LODs.zip').is_file()
        log = page.text_content('#log')
        assert log.startswith(log_before) and '---- Clean up and pack ----' in log
        assert page.locator('.tile').count() == 2 * MODELS
        assert page.is_enabled('#packBtn') and page.is_enabled('#startBtn')

        # LOD level: LOD4 and LOD8 greys LOD density out and the two densities in; LOD8 density
        # stays at or below LOD4 density.
        assert not page.is_checked('#lod_level') and page.is_enabled('#lod_density')
        assert page.is_disabled('#lod4_density') and page.is_disabled('#lod8_density')
        page.check('#lod_level')
        assert page.is_disabled('#lod_density')
        assert page.is_enabled('#lod4_density') and page.is_enabled('#lod8_density')
        page.fill('#lod4_density', '60')
        page.dispatch_event('#lod4_density', 'input')
        page.fill('#lod8_density', '90')
        page.dispatch_event('#lod8_density', 'input')
        assert page.input_value('#lod8_density') == page.input_value('#lod4_density') == '60'
        assert page.text_content('#lod8_density_value') == '60%'
        page.fill('#lod4_density', '40')
        page.dispatch_event('#lod4_density', 'input')
        assert page.input_value('#lod8_density') == '40'
        got = page.evaluate('[payload().lod_level, payload().lod4_density, payload().lod8_density].join()')
        assert got == '4+8,40,40'
        page.uncheck('#lod_level')
        assert page.evaluate('payload().lod_level') == '4'
        assert page.is_enabled('#lod_density') and page.is_disabled('#lod8_density')

        # Another page in the same browser cannot drive the WebUI.
        other = browser.new_page()
        other.goto('about:blank')
        result = other.evaluate(
            f"fetch('http://127.0.0.1:{port}/api/stop', {{method: 'POST', body: '{{}}'}})"
            ".then(r => r.status).catch(e => 'blocked')"
        )
        assert result in ('blocked', 403)
    assert errors == []


def test_help_window_and_shipped_defaults(tmp_path):
    """No notes beside the settings; a help window top left while one is hovered,
    focused from the keyboard or changed, fading over 2 s after; the shipped defaults."""
    fo4edit = tmp_path / 'FO4Edit64.exe'
    fo4edit.write_bytes(b'x')
    (tmp_path / 'gids').mkdir()
    webui = _webui(tmp_path)
    webui.SETTINGS_FILE.write_text(
        json.dumps({'fo4edit': str(fo4edit), 'gids': str(tmp_path / 'gids')}), encoding='utf-8'
    )
    errors = []
    with _server(webui) as port, _browser() as browser:
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{port}/')
        page.wait_for_function("document.getElementById('gids').value !== ''")
        assert page.input_value('#quality') == 'high'
        # Every element with help has an entry, and every entry is used.
        keys = page.evaluate("[...new Set([...document.querySelectorAll('[data-help]')].map(e => e.dataset.help))]")
        assert set(keys) == set(page.evaluate('Object.keys(HELP)'))
        # help in the help window, top left, while a setting is hovered or changed.
        assert page.is_hidden('#helpWindow') and page.locator('main .grid .note').count() == 0
        page.hover('label[for="quality"]')
        assert 'High: 2 textures, one per arm' in page.text_content('#helpWindow')
        box = page.locator('#helpWindow').bounding_box()
        assert box['x'] < 20 and box['y'] < 20
        page.select_option('#quality', 'medium')
        assert page.is_disabled('#sort_blades')
        page.evaluate("document.getElementById('sort_blades').closest('details').open = true")
        page.hover('label[for="sort_blades"]')
        assert 'Greyed out: Quality is Low or Medium' in page.text_content('#helpWindow')
        page.select_option('#quality', 'high')
        page.hover('h1')  # (no help there)
        page.wait_for_timeout(2400)
        assert page.is_hidden('#helpWindow')
        # The shipped defaults and Auto billboard variants.
        sent = page.evaluate('payload()')
        assert (sent['variants_auto'], sent['build_atlas'], sent['normal_bake'], sent['light_wrap']) == (
            True,
            True,
            'off',
            '100',
        )
        assert (sent['lod_grass_brightness'], sent['cull_grass']) == ('100', 'strong')
        assert sent['brightness_reference'] == 'calibrated'
        assert page.is_disabled('#billboard_variants') and page.is_enabled('#variants_auto')
        # the GPU renderer, with nothing on the page calling a setting experimental
        assert page.is_checked('#renderer') and sent['renderer'] == 'gpu'
        page.uncheck('#renderer')
        assert page.evaluate('payload().renderer') == 'cpu'
        page.check('#renderer')
        # no dropdown left with only two choices: those are checkboxes
        assert (
            page.evaluate(
                "[...document.querySelectorAll('select')].filter(s => s.id !== 'viewerMip' && s.options.length && s.options.length <= 2).map(s => s.id)"
            )
            == []
        )
        shown = page.evaluate(
            "(() => { const b = document.body.cloneNode(true); b.querySelectorAll('script, style').forEach(e => e.remove());"
            " return b.textContent + JSON.stringify(HELP); })()"
        ).lower()
        assert 'experimental' not in shown
        page.hover('label[for="renderer"]')
        assert 'Ticked (GPU, the default)' in page.text_content('#helpWindow')
        page.hover('h1')
        page.uncheck('#variants_auto')
        assert page.is_enabled('#billboard_variants') and page.evaluate('payload().variants_auto') is False
        page.check('#variants_auto')
        # The groups of the Advanced settings, in order.
        assert [t.lower() for t in page.locator('details.advanced .subhead').all_text_contents()] == [
            'diffuse',
            'normal',
            'specular',
            'shader',
            'mesh',
            'culling',
            'render',
            'performance',
        ]
        # Performance ends with Rust code and Game file reader (the game files' reader)
        performance = page.evaluate(
            "(() => { const out = []; let on = false;"
            " for (const e of document.querySelector('details.advanced').children) {"
            " if (e.classList.contains('subhead')) on = e.textContent.trim() === 'Performance';"
            " else if (on && e.querySelector('label')) out.push(e.querySelector('label').textContent); }"
            " return out; })()"
        )
        assert performance == ['Build atlas', 'Renderer', 'CPU workers', 'RAM reserve', 'Rust code', 'Game file reader']
        page.hover('label[for="resource_reader"]')
        assert page.text_content('#helpWindow').startswith('Game file reader')
        page.hover('h1')
        # LOD density 75 % in the main section; its Culling settings greyed at 100 %;
        # Grass cache culling Strong, but greyed out without Cache generation.
        assert page.input_value('#lod_density') == '75' and page.is_enabled('#area_density')
        assert page.evaluate('payload().lod_density') == '75' and page.evaluate('payload().cull_grass') == 'strong'
        page.fill('#lod_density', '100')
        page.dispatch_event('#lod_density', 'input')
        assert page.is_disabled('#area_density') and page.is_disabled('#remove_duplicates')
        page.hover('label[for="area_density"]')
        assert 'Greyed out: LOD density is 100%' in page.text_content('#helpWindow')
        page.fill('#lod_density', '75')
        page.dispatch_event('#lod_density', 'input')
        assert page.is_enabled('#area_density')
        assert page.is_disabled('#cull_grass')
        page.hover('label[for="cull_grass"]')
        help_text = page.text_content('#helpWindow')
        assert 'Greyed out: Cache generation is off' in help_text and 'Default: Strong' in help_text
        assert 'Medium also removes the grass sealed' in help_text
        page.hover('h1')
        # (0.2.9.82: one level instead of the Sealed spaces and Hidden grass switches)
        assert page.query_selector('#cull_sealed') is None and page.query_selector('#cull_hidden') is None
        assert [o.text_content() for o in page.query_selector_all('#cull_grass option')] == [
            'Off',
            'Light',
            'Medium',
            'Strong',
        ]
        page.check('#generate_gid')
        assert page.is_enabled('#cull_grass')
        for value in ('off', 'light', 'medium', 'strong'):
            page.select_option('#cull_grass', value)
            assert page.evaluate('payload().cull_grass') == value
        page.uncheck('#generate_gid')
        assert page.is_disabled('#cull_grass')
        # Keyboard focus shows the help too; a click does not keep it up. (The pointer goes off
        # the settings first: a setting that moves under it shows its own help.)
        page.hover('h1')
        page.focus('#card_trim')
        page.keyboard.press('Shift+Tab')
        page.keyboard.press('Tab')
        assert 'Card trim' in page.text_content('#helpWindow') and page.is_visible('#helpWindow')
    assert errors == []


def test_dropped_variants_written_once_and_wide_rows_in_the_preview(tmp_path, monkeypatch):
    """Auto billboard variants may drop variants again where the finished cards need more room
    . Since 0.2.9.35 that is decided before any texture is written, so every texture is
    written once (0.2.9.32 made the panel follow a second write). The rows are not a power of
    two wide, and the 3D preview draws them (WebGL 2)."""
    sys.path.insert(0, str(FAKE_BUILD.parent))
    try:
        import synthetic_assets
    finally:
        sys.path.pop(0)
    staged = synthetic_assets.make_models(tmp_path / 'probe', MODELS, 7)
    synthetic_assets.write_cells(tmp_path / 'gids', sorted(staged.meshes), 4, 7)
    fo4edit = tmp_path / 'FO4Edit64.exe'
    fo4edit.write_bytes(b'x')
    monkeypatch.setenv('FAKE_BUILD_MODELS', str(MODELS))
    monkeypatch.setenv('FAKE_BUILD_TIGHT_PLAN', '1')
    webui = _webui(tmp_path)
    webui.SETTINGS_FILE.write_text(
        json.dumps({'fo4edit': str(fo4edit), 'gids': str(tmp_path / 'gids'), 'workers': '1', 'card_trim': 'off'}),
        encoding='utf-8',
    )
    errors = []
    with _server(webui) as port, _browser() as browser:
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{port}/')
        page.wait_for_function("document.getElementById('gids').value !== ''")
        page.click('#startBtn')
        assert _wait_for_build(page) == 'complete', page.text_content('#log')
        page.wait_for_timeout(1500)
        log = page.text_content('#log')
        assert 'dropped again' in log, log[-1500:]
        tiles = page.evaluate(
            "live.tiles.map(t => ({file: t.file, w: t.w, h: t.h, rev: t.rev, tile: t.tile, mw: t.mesh && t.mesh.width,"
            " url: t.url, variants: t.variants}))"
        )
        # written once: no texture came a second time
        assert tiles and all(t['rev'] == 0 for t in tiles), tiles
        for t in tiles:
            # the card and the texture size come from the same write
            assert t['mw'] == t['w'], t
            assert t['url'].endswith(f"&r={t['rev']}")
        sizes = page.evaluate(
            """Promise.all(live.tiles.map(t => new Promise(r => { const i = new Image();
                 i.onload = () => r([i.naturalWidth, i.naturalHeight]); i.src = t.url; })))"""
        )
        assert [list(s) for s in sizes] == [[t['w'], t['h']] for t in tiles]
        # A texture that is not a power of two wide draws in the 3D preview.
        wide = next((i for i, t in enumerate(tiles) if t['w'] & (t['w'] - 1)), None)
        assert wide is not None, tiles
        page.locator('.tile').nth(wide).click()
        page.wait_for_function('viewer.open && viewer.scene && viewer.scene.parts.length > 0', timeout=30000)
        assert page.evaluate('viewer.gl instanceof WebGL2RenderingContext')
        page.wait_for_function(
            "[...viewer.textures.entries()].some(([k, e]) => k.endsWith('|auto') && e.tex && e.mipmapped)",
            timeout=15000,
        )
        page.wait_for_timeout(1200)
        from PIL import Image

        px = np.asarray(Image.open(io.BytesIO(page.locator('#viewerCanvas').screenshot())).convert('RGB')).astype(int)
        green = (px[..., 1] > px[..., 0] + 25) & (px[..., 1] > 60)
        assert green.sum() > 500  # the grass texture, not a black card
    assert errors == []


def test_worldspace_list(tmp_path, monkeypatch):
    """The Worldspaces list: the game's three with the Commonwealth ticked, Detect, the
    payload and the command line, and both kept with the settings."""
    fo4edit = tmp_path / 'FO4Edit64.exe'
    fo4edit.write_bytes(b'x')
    gids = tmp_path / 'gids'
    gids.mkdir()
    (gids / 'Commonwealthx0000y0000.gid').write_bytes(b'')
    webui = _webui(tmp_path)
    webui.SETTINGS_FILE.write_text(json.dumps({'fo4edit': str(fo4edit), 'gids': str(gids)}), encoding='utf-8')
    found = {
        'worlds': [
            {'edid': 'Commonwealth', 'name': 'Commonwealth', 'children': []},
            {'edid': 'DLC03FarHarbor', 'name': 'Far Harbor', 'children': []},
            {'edid': 'ModIsland', 'name': 'Mod Island', 'children': ['ModIslandCave']},
        ],
        'error': '',
    }
    asked = []
    monkeypatch.setattr(webui.worldspaces, 'detect', lambda exe: asked.append(exe) or found)
    ticked = "[...document.querySelectorAll('#worldList input')].map(i => i.dataset.world + (i.checked ? '+' : ''))"
    errors = []
    with _server(webui) as port, _browser() as browser:
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{port}/')
        page.wait_for_function("document.getElementById('gids').value !== ''")
        assert page.evaluate(ticked) == ['Commonwealth+', 'DLC03FarHarbor', 'NukaWorld']
        assert page.evaluate('payload().worldspaces') == ['Commonwealth']
        assert 'NukaWorldMarket' in page.locator('#worldList label').nth(2).get_attribute('title')
        page.hover('.grid[data-help="worldspaces"] > label')
        assert 'Worldspaces' in page.text_content('#helpWindow')
        page.locator('#worldList input[data-world="DLC03FarHarbor"]').check()
        assert page.evaluate('payload().worldspaces') == ['Commonwealth', 'DLC03FarHarbor']
        # Detect: the list the load order has, keeping what is ticked
        page.click('#worldDetect')
        page.wait_for_function(
            "document.querySelectorAll('#worldList input').length === 3 && "
            "document.querySelector('#worldList input[data-world=\"ModIsland\"]') !== null"
        )
        assert asked == [str(fo4edit)]
        assert page.evaluate(ticked) == ['Commonwealth+', 'DLC03FarHarbor+', 'ModIsland']
        assert page.text_content('#worldList') == 'CommonwealthFar HarborMod Island'
        page.locator('#worldList input[data-world="ModIsland"]').check()
        sent = page.evaluate('payload()')
        assert sent['worldspaces'] == ['Commonwealth', 'DLC03FarHarbor', 'ModIsland']
        cmd, _out = webui._validate_payload(sent)
        assert cmd[cmd.index('--worldspaces') + 1] == 'Commonwealth,DLC03FarHarbor,ModIsland'
        # none ticked: the build does not start
        for box in page.locator('#worldList input').all():
            box.uncheck()
        message = page.evaluate("api('/api/start', payload()).then(() => 'started', e => e.message)")
        assert message == 'Tick at least one worldspace.'
        # kept with the settings: the ticks and the detected list
        webui._save_settings(sent)
        page.reload()
        page.wait_for_function("document.getElementById('gids').value !== ''")
        assert page.evaluate(ticked) == ['Commonwealth+', 'DLC03FarHarbor+', 'ModIsland+']
        # a failed Detect leaves the list as it was
        found = {'worlds': [], 'error': 'No load order found.'}
        dialogs = []
        page.on('dialog', lambda d: (dialogs.append(d.message), d.dismiss()))
        page.click('#worldDetect')
        page.wait_for_function("!document.getElementById('worldDetect').disabled")
        page.wait_for_timeout(200)
        assert dialogs == ['Worldspaces not detected: No load order found.']
        assert page.evaluate(ticked) == ['Commonwealth+', 'DLC03FarHarbor+', 'ModIsland+']
    assert errors == []


def test_notice_without_the_gpu_package(tmp_path, monkeypatch):
    """Renderer GPU without wgpu: the log panel says the builds render on the CPU and how to
    install it, until the renderer is unticked (or a build writes the log)."""
    from fo4grasslod import gpu_render

    fo4edit = tmp_path / 'FO4Edit64.exe'
    fo4edit.write_bytes(b'x')
    webui = _webui(tmp_path)
    webui.SETTINGS_FILE.write_text(json.dumps({'fo4edit': str(fo4edit)}), encoding='utf-8')
    errors = []
    with _server(webui) as port, _browser() as browser:
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        page.on('pageerror', lambda e: errors.append(str(e)))
        for missing in (True, False):
            monkeypatch.setattr(gpu_render, 'installed', lambda missing=missing: not missing)
            page.goto(f'http://127.0.0.1:{port}/')
            page.wait_for_function("document.getElementById('log').textContent !== 'Ready.'")
            if missing:
                page.wait_for_function("document.getElementById('log').textContent.includes('wgpu')", timeout=10000)
            else:
                page.wait_for_timeout(1500)  # (a later poll could still add it)
            text = page.text_content('#log')
            assert ('wgpu package is not installed' in text) is missing, text
            if missing:
                assert 'pip install wgpu -c Documents\\constraints.txt' in text and 'START.bat' in text
                page.evaluate("document.getElementById('renderer').closest('details').open = true")
                page.uncheck('#renderer')
                page.wait_for_function("!document.getElementById('log').textContent.includes('wgpu')", timeout=10000)
                assert page.text_content('#log') == 'No log output yet.'
    assert errors == []
