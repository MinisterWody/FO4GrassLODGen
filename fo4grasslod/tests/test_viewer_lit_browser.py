"""The lit 3D preview in a real browser: its own Normal bake, normal maps, LOD
specular and shader against the Python they were ported from, and the Compare view of a build
(Normal bake off, the Texture look settings, the ground and the size of the window).

Opt-in like test_webui_browser.py: ``pytest -m browser``.
"""

import io
import json
import math
import sys

import numpy as np
import pytest
from PIL import Image

import fo4grasslod.canvas_opt as canvas_opt
import fo4grasslod.dds as dds
import fo4grasslod.pipeline as pipeline
import reference_shading as ref
from fo4grasslod import normalmap, viewerdata
from fo4grasslod.geometry import REFERENCE_ANCHOR_OFFSET, GrassGroup, _card_planes, _cards_for_instances
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import contour_up

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
from test_webui_browser import FAKE_BUILD, MODELS, _browser, _server, _wait_for_build, _webui
from plain_look import plain

pytestmark = pytest.mark.browser


@pytest.fixture
def page(tmp_path):
    webui = _webui(tmp_path)
    with _server(webui) as port, _browser() as browser:
        p = browser.new_page(viewport={'width': 1500, 'height': 940})
        errors = []
        p.on('pageerror', lambda e: errors.append(str(e)))
        p.goto(f'http://127.0.0.1:{port}/')
        p.wait_for_function("typeof viewerFrame === 'function'")
        yield p
        assert errors == []


def _cards(tmp_path, quality, **look):
    staged = _stage(tmp_path / f'stage_{quality}')
    v = plain(billboard_variants=3.0, **look)
    cards, _ = bake_runtime_textures(
        staged, tmp_path / f'stage_{quality}', tmp_path / f'rt_{quality}', workers=1, quality=quality, visual=v
    )
    return cards[MODEL]


def _python_frame(card, key, lean, up, bake=True, tilt=None):
    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:2] = REFERENCE_ANCHOR_OFFSET
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    group = GrassGroup(MODEL, 0, 0.0, False, True, False, inst)
    extra = () if tilt is None else (contour_up(tilt),)
    _v, _uv, _n, t, b, _tri = _cards_for_instances(group, inst, card, key, lean, up, bake, *extra)
    return t, b


@pytest.mark.parametrize(
    'quality, look', [('high', {}), ('ultra', {'card_trim': 'off'}), ('low', {'card_trim': 'strong'})]
)
def test_the_pages_normal_bake_is_the_builds(page, tmp_path, quality, look):
    card = _cards(tmp_path, quality, **look)
    consts = viewerdata.look(plain())
    settings = [
        ('contour', 24, 0, None),
        ('contour', 24, 35, None),
        ('contour', 24, 100, None),
        ('lean', 24, 0, None),
        ('lean', 38.5, 60, None),
        ('off', 24, 0, None),
        ('off', 31, 70, None),  # (Lean angle and Up blend have nothing to act on)
        ('contour', 24, 0, 47.2),  # Contour tilt: the default is the old bake
        ('contour', 24, 0, 12.5),
        ('contour', 24, 40, 75.0),
    ]
    checked = 0
    for variant in card.variants or (card,):
        planes = pipeline._preview_planes(MODEL, variant)
        for plane, built in zip(planes, _card_planes(variant)):
            assert plane['plane'] == built.key
            for bake, lean, up, tilt in settings:
                o = {'bake': bake, 'lean': lean, 'up': up}
                if tilt is not None:
                    o['tilt'] = tilt
                got = page.evaluate('([p, o, look]) => viewerFrame(p, o, look)', [plane, o, consts])
                t, b = _python_frame(
                    variant,
                    built.key,
                    lean if bake == 'lean' else None,
                    up / 100.0 if bake != 'off' else 0.0,
                    bake != 'off',
                    tilt,
                )
                assert np.allclose(got['T'], t, atol=3e-4), (quality, built.key, bake, up)
                assert np.allclose(got['B'], b, atol=3e-4), (quality, built.key, bake, up)
                if bake == 'off':  # the card's own frame: +U along it, straight down
                    assert np.allclose(got['B'], [[0, 0, -1]] * len(got['B']), atol=1e-6)
                checked += 1
    assert checked >= 30


def test_the_pages_maps_are_the_builds(page, tmp_path, monkeypatch):
    # Capture what the build hands to the texture compressor: the normal map and smooth/spec
    # map with their mip levels, and the diffuse they belong to.
    written = {}
    real_bc5, real_dxt5 = canvas_opt.write_bc5_levels, canvas_opt.write_dxt5_mipped
    monkeypatch.setattr(
        canvas_opt, 'write_bc5_levels', lambda p, lv, **k: (written.__setitem__(p.name, lv), real_bc5(p, lv, **k))[1]
    )
    monkeypatch.setattr(
        dds, 'write_bc5_levels', lambda p, lv, **k: (written.__setitem__(p.name, lv), real_bc5(p, lv, **k))[1]
    )
    monkeypatch.setattr(
        canvas_opt,
        'write_dxt5_mipped',
        lambda p, rgba, **k: (written.__setitem__(p.name, rgba), real_dxt5(p, rgba, **k))[1],
    )
    staged = _stage(tmp_path / 'stage')
    for mode, strength, spec, bake, spread, gloss, smooth in (
        ('detail', 100.0, 35.0, 'contour', 0.0, 0.12, False),
        ('dome', 100.0, 80.0, 'contour', 0.0, 0.12, False),
        ('both', 60.0, 100.0, 'lean', 0.0, 0.12, False),
        ('detail', 35.0, 0.0, 'contour', 0.0, 0.12, False),
        ('detail', 100.0, 35.0, 'off', 0.0, 0.12, False),
        ('both', 100.0, 35.0, 'off', 0.0, 0.12, False),
        ('dome', 45.0, 35.0, 'off', 0.0, 0.12, False),
        ('detail', 70.0, 35.0, 'off', 0.0, 0.12, False),
        ('detail', 100.0, 60.0, 'contour', 45.0, 0.3, False),  # Specular coverage and gloss
        ('detail', 100.0, 100.0, 'contour', 100.0, 0.7, False),
        ('detail', 400.0, 35.0, 'off', 0.0, 0.12, False),  # Normal map strength above 100%
        ('both', 250.0, 35.0, 'off', 0.0, 0.12, False),
        ('detail', 300.0, 35.0, 'contour', 0.0, 0.12, False),
        ('detail', 400.0, 35.0, 'off', 0.0, 0.12, True),  # Normal map filtering
        ('both', 100.0, 35.0, 'contour', 0.0, 0.12, True),
    ):
        written.clear()
        events = []
        look = plain(
            billboard_variants=3.0,
            normal_bake=bake,
            normal_map=mode,
            normal_map_strength=strength,
            lod_specular=spec,
            specular_spread=spread,
            specular_gloss=gloss,
            smooth_distant_normals=smooth,
        )
        root = tmp_path / f'{mode}{strength}{bake}{spread}{smooth}'
        bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            root / 'rt',
            workers=1,
            quality='high',
            visual=look,
            viewer_root=root / 'pv',
            events=events.append,
        )
        model = next(e for e in events if e['type'] == 'model')
        for e in (e for e in events if e['type'] == 'texture'):
            name = e['file']
            rgba = np.asarray(written[name])
            h, w = rgba.shape[:2]
            known = (rgba[..., 3] > 0).astype(np.uint8)
            nd = np.asarray(Image.open(viewerdata.aux_path(root / 'pv', name, 'nd')).convert('RGBA'))
            sp = np.asarray(Image.open(viewerdata.aux_path(root / 'pv', name, 'sp')).convert('RGBA'))
            got = page.evaluate(
                """([m, file, mode, strength, spec, nd, sp, known, w, h, look, plain, spread, gloss, smooth]) => {
                    const tiles = litTiles(m, file, w, h);
                    const base = viewerNormalMap(mode, strength, Uint8Array.from(nd), w, h, tiles, look.dome_reach, plain);
                    const levels = viewerNormalMips(viewerBleed(base, known, w, h, look.bleed_steps), w, h, smooth);
                    const s = viewerBleed(viewerSpecMap(Uint8Array.from(sp), w, h, spec, look.specular, spread, gloss), known, w, h, look.bleed_steps);
                    return {tiles: tiles.length, plain: [...base], levels: levels.map(l => [...l.data]), spec: [...s]};
                }""",
                [
                    model,
                    name,
                    mode,
                    strength / 100.0,
                    spec,
                    nd.ravel().tolist(),
                    sp.ravel().tolist(),
                    known.ravel().tolist(),
                    w,
                    h,
                    model['look'],
                    bake == 'off',
                    spread,
                    gloss,
                    smooth,
                ],
            )
            assert got['tiles'] == 4  # (a minimum of three fills the texture's four slots)
            assert model['look']['smooth_distant_normals'] is smooth
            assert model['look']['normal_bake'] == bake
            want = written[name[:-4] + '_n.dds']
            assert len(got['levels']) == len(want)
            for mine, theirs in zip(got['levels'], want):
                mine = np.asarray(mine, int).reshape(theirs.shape[0], theirs.shape[1], 4)[..., :2]
                diff = np.abs(mine - theirs[..., :2].astype(int))
                assert diff.max() <= 1 and (diff == 0).mean() > 0.985, (mode, bake, name)
            # The smooth/spec map: the ridge mask reaches the page as 8 bits, hence the 1.
            spec_got = np.asarray(got['spec'], int).reshape(h, w, 4)[..., :2]
            if spec <= 0:
                # (Specular strength 0: no map of its own, every card samples the one shared map of 0s)
                assert name[:-4] + '_s.dds' not in written and (spec_got == 0).all()
                continue
            spec_want = written[name[:-4] + '_s.dds'][0][..., :2].astype(int)
            assert np.abs(spec_got - spec_want).max() <= 1, (mode, name)


def _probes(rng, count):
    probes = []
    for i in range(count):
        f = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        if i % 3 == 0:  # a frame that is not orthonormal (Lean's) or not of unit length
            f[0] = f[0] * 0.8 + f[1] * 0.3
        eye = rng.normal(size=3)
        eye[2] = abs(eye[2]) * 0.6
        eye = eye / np.linalg.norm(eye) * 3.0
        a, b = rng.uniform(-0.7, 0.7), rng.uniform(0.2, 1.0)
        probes.append(
            {
                'T': f[0].tolist(),
                'B': f[1].tolist(),
                'N': f[2].tolist(),
                'col': [float(rng.uniform(0.5, 1.0))] * 3,
                'eye': eye.tolist(),
                'front': bool(i % 2),
                'diffuse': [int(x) for x in rng.integers(30, 256, 3)] + [255],
                'normal': [int(x) for x in normalmap.encode(np.array(a), np.array(b))[:2]] if i % 4 else [128, 0],
                'hasNormal': bool(i % 5),
                'spec': [int(rng.integers(0, 256)), int(rng.integers(0, 256))],
                'specFactor': float(rng.choice([1.0, 0.49, 2.0])),
                'glossFactor': float(rng.choice([1.0, 0.48, 0.2304])),
                'cutoff': 0.5,
                # Backlight and subsurface rolloff as the G-buffer stores them (8 bits each).
                'backlight': float(rng.choice([0.0, 26 / 255, 1.0])),
                'wrap': float(rng.choice([0.0, 0.0, 800 / 255, 100 / 255])),
                'sunHeight': float(rng.choice([-5, 2, 12, 30, 45, 70])),
                'sunDir': float(rng.integers(0, 360)),
                'weather': ['clear', 'hazy'][i % 2],
                'seenFrom': float(rng.choice([0, 3000, 8000, 16000, 26000])),
            }
        )
    return probes


def test_the_pages_shader_is_the_reference(page):
    """The page's shader is the game's lighting: fo4grasslod/gamelight.py, which test_gamelight.py
    holds against the game's own buffers."""
    probes = _probes(np.random.default_rng(5), 80)
    worst = 0
    seen = []
    for q in probes:
        got = np.asarray(page.evaluate('q => viewerProbe(q)', q), float)
        want = ref.shade(q)
        assert got[3] == 255
        worst = max(worst, np.abs(got[:3] - want).max())
        assert np.abs(got[:3] - want).max() <= 3.0, (q, got, want)
        seen.append(want)
    assert worst > 0.01  # (two implementations: not the same numbers by construction)
    # The probes are not all dark or all white: the comparison means something.
    seen = np.array(seen)
    assert seen.max() > 150 and seen.min() < 40 and np.ptp(seen.mean(1)) > 80
    # The alpha test discards the pixel (the cleared colour stays).
    q = dict(probes[1], diffuse=[200, 200, 200, 100])
    assert page.evaluate('q => viewerProbe(q)', q)[:3] == [0, 0, 0] and ref.shade(q) is None
    # Both faces of a triangle were among the probes, with and without a map; both lightings; fog on and off.
    assert {(q['front'], q['hasNormal']) for q in probes} == {
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    }
    assert {q['weather'] for q in probes} == {'clear', 'hazy'} and {q['seenFrom'] > 20000 for q in probes} == {
        True,
        False,
    }


def test_each_part_of_the_lighting_reaches_the_page(page):
    """One probe, one thing changed at a time: the page's pixel moves as the reference's does."""
    base = dict(
        _probes(np.random.default_rng(11), 1)[0],
        T=[1, 0, 0], B=[0, 0, -1], N=[0, -1, 0], front=True, hasNormal=False, eye=[0.6, -2.8, 0.9],
        diffuse=[150, 140, 90, 255], col=[1, 1, 1], spec=[40, 255], specFactor=1.0, glossFactor=0.23,
        backlight=26 / 255, wrap=800 / 255, sunHeight=37, sunDir=150, weather='clear', seenFrom=8000,
    )  # fmt: skip
    px = lambda q: np.asarray(page.evaluate('q => viewerProbe(q)', q), float)[:3]  # noqa: E731
    first = px(base)
    assert np.abs(first - ref.shade(base)).max() <= 3.0
    changes = {
        'weather': dict(weather='hazy'),
        'seen from afar (occlusion and haze)': dict(seenFrom=0),
        'seen through fog': dict(seenFrom=28000),
        # Sun behind the card: the light comes through it (backlight) and round it (wrap).
        'no wrap': dict(sunDir=330, wrap=0.0),
        'full backlight': dict(sunDir=330, backlight=1.0),
        'glossier': dict(glossFactor=0.48, spec=[160, 255], sunDir=200, sunHeight=20),
        'sun low': dict(sunHeight=5),
    }
    for name, change in changes.items():
        q = dict(base, **change)
        got, want = px(q), ref.shade(q)
        assert np.abs(got - want).max() <= 3.0, (name, got, want)
    # Each of them is a visible change of the reference (so the agreement above is not trivial).
    behind = dict(base, sunDir=330)
    assert np.abs(ref.shade(dict(base, weather='hazy')) - ref.shade(base)).max() > 4
    assert ref.shade(dict(base, seenFrom=0)).mean() < ref.shade(base).mean() - 4  # nearer: more occlusion, no haze
    assert np.abs(ref.shade(dict(base, seenFrom=28000)) - ref.shade(base)).max() > 6
    assert ref.shade(dict(behind, wrap=0.0)).mean() < ref.shade(behind).mean() - 2
    assert ref.shade(dict(behind, backlight=1.0)).mean() > ref.shade(behind).mean() + 2


def test_the_ground_is_lit_by_the_same_shader(page):
    for weather in ('clear', 'hazy'):
        for eye in ([0.5, -2.5, 1.6], [2.0, 1.0, 0.4]):
            q = dict(
                _probes(np.random.default_rng(3), 1)[0],
                flat=True,
                eye=eye,
                weather=weather,
                seenFrom=8000,
                sunHeight=40,
                sunDir=160,
            )
            got = np.asarray(page.evaluate('q => viewerProbe(q)', q), float)
            want = ref.shade(q)
            assert got[3] == 255 and np.abs(got[:3] - want).max() <= 3.0, (weather, eye, got, want)
            assert 25 < want.mean() < 200


def test_real_grass_material_as_the_game_uses_it(page):
    """Backlight whatever the flag says and at most 1; rolloff only with the Subsurface flag; smoothness
    and specular multiplier twice where the material has wetness values (gamelight has the same)."""
    import reference_gamelight as gamelight

    cases = [
        dict(backlight_power=12.5, back_lighting=False, subsurface=True, subsurface_rolloff=4.0, smoothness=1.0, specular_multiplier=1.0, wetness_spec_scale=0.25, wetness_spec_power_scale=2.0),
        dict(backlight_power=0.1, back_lighting=True, subsurface=True, subsurface_rolloff=3.0, smoothness=0.48, specular_multiplier=0.7, wetness_spec_scale=0.25, wetness_spec_power_scale=2.0),
        dict(backlight_power=0.9, back_lighting=False, subsurface=False, subsurface_rolloff=2.0, smoothness=0.32, specular_multiplier=0.6, wetness_spec_scale=-1.0, wetness_spec_power_scale=-1.0),
        dict(backlight_power=0.36, back_lighting=True, smoothness=0.5, specular_multiplier=2.0),  # (no subsurface or wetness values)
    ]  # fmt: skip
    for mat in cases:
        got = page.evaluate('m => litRealMaterial(m)', mat)
        gloss, spec = gamelight.gloss_spec_factors(
            mat['smoothness'],
            mat['specular_multiplier'],
            mat.get('wetness_spec_power_scale', -1.0),
            mat.get('wetness_spec_scale', -1.0),
        )
        rolloff = mat.get('subsurface_rolloff', 0.0) if mat.get('subsurface') else 0.0
        want = dict(
            back=float(gamelight.stored_backlight(mat['backlight_power'])),
            wrap=float(gamelight.stored_wrap(rolloff)),
            spec=spec,
            gloss=gloss,
        )
        for k, v in want.items():
            assert abs(got[k] - v) < 1e-9, (mat, k, got, want)
    assert page.evaluate('m => litRealMaterial(m)', cases[0])['back'] == 1.0
    # Compare says what it used.
    said = [page.evaluate('m => litRealMaterialNote(m)', m) for m in cases]
    assert (
        'backlight 1.00, light wrapped round the blades 3.9, specular × 1.00, gloss × 1.00' in said[0]
    )  # 4.0 as 8 bits
    assert 'gloss × 0.23' in said[1]
    assert 'light wrapped round the blades 0.0' in said[3] and 'before' not in ''.join(said)


def test_the_light_follows_the_weather_and_distance_controls(page):
    """litLight (what the shader gets per frame) against gamelight, for both lightings."""
    import reference_gamelight as gamelight

    data = gamelight.load_lighting()
    for P in data['presets']:
        for dist in (0, 2500, 8000, 21000, 30000):
            got = page.evaluate(
                '([w, d]) => { lit.weather = w; lit.seenFrom = d; const l = litLight(); return {air: l.air, fog: l.fogCol, haze: l.haze, tone: l.tone, toneB: l.toneB, tint: l.tint, sun: l.sun, amb: Array.from(l.amb), sky: l.sky}; }',
                [P['id'], dist],
            )
            f = gamelight.fog_factors(P['fog'], dist)
            assert abs(got['air'][0] - gamelight.lighting_occlusion(dist)) < 1e-9
            assert abs(got['air'][1] - f['amount']) < 1e-9 and bool(got['air'][2]) == f['thin']
            assert np.abs(np.array(got['fog']) - f['colour']).max() < 1e-9
            hz = gamelight.haze(P['haze'], dist, np.array([0.3]))[0]
            mine = np.array(got['haze']) * (
                P['haze']['phase'][0] + P['haze']['phase'][1] * 0.3 + P['haze']['phase'][2] * 0.09
            )
            assert np.abs(mine - hz).max() < 1e-9
            assert abs(got['tone'][0] - gamelight.exposure(P['tone'])) < 1e-9
            assert abs(got['tone'][2] - 1.0 / gamelight.hable(gamelight.HABLE_WHITE, P['tone']['toe'])) < 1e-9
            assert np.abs(np.array(got['amb']) - np.array(P['ambient']).ravel()).max() < 1e-6
    assert page.evaluate('LIGHTING.presets.map(p => p.id).join()') == 'clear,hazy'
    # The grading table reaches the page whole.
    assert page.evaluate('atob(LIGHTING.lut.rgb).length') == 16 * 16 * 16 * 3


def test_compare_view_of_a_build(tmp_path, monkeypatch):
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
    # (the plain look the steps below were written for)
    # (Brightness reference: the WebUI's Calibrated colour, each grass type's own gain)
    settings = {
        **plain().to_dict(),
        'detail_strength': 1.0,
        'lod_grass_brightness': 110.0,
        'brightness_reference': 'calibrated',
    }
    webui.SETTINGS_FILE.write_text(
        json.dumps(
            {
                **settings,
                'fo4edit': str(fo4edit),
                'gids': str(tmp_path / 'gids'),
                'workers': '2',
                'quality': 'high',
                'up_blend': 20,
            }
        ),
        encoding='utf-8',
    )
    errors = []
    with _server(webui) as port, _browser() as browser:
        page = browser.new_page(viewport={'width': 1500, 'height': 940})
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{port}/')
        page.wait_for_function("document.getElementById('gids').value !== ''")
        page.click('#startBtn')
        assert _wait_for_build(page) == 'complete', page.text_content('#log')
        page.wait_for_timeout(1500)
        # A model the cache places (so it has a patch).
        placed = page.evaluate(
            "[...live.models.values()].filter(m => m.planes && m.instances > 0).map(m => m.file || m.model)"
        )
        assert placed
        page.evaluate(
            """() => { const m = [...live.models.values()].find(m => m.planes && m.instances > 0);
                       const stem = m.model.split('\\\\').pop().replace('.nif', '');
                       [...document.querySelectorAll('.tile')].find(t => (t.title + t.textContent).toLowerCase().includes(stem)).click(); }"""
        )
        page.wait_for_function('viewer.open && viewer.scene && viewer.scene.parts.length > 0')
        canvas = page.locator('#viewerCanvas')
        # The preview fills the browser window, but for a thin margin.
        box = page.locator('.viewer-box').bounding_box()
        assert box['width'] >= 1500 - 26 and box['height'] >= 940 - 26
        assert page.locator('#viewerSide').bounding_box()['width'] < 0.25 * box['width']

        def shot(wait=900):
            page.wait_for_timeout(wait)
            return canvas.screenshot()

        def pixels(wait=900):
            return np.asarray(Image.open(io.BytesIO(shot(wait))).convert('RGB')).astype(int)

        def slide(control, value):
            page.fill(control, str(value))
            page.dispatch_event(control, 'input')

        def remade():
            # Every texture on screen has arrived for the Texture look settings shown.
            page.wait_for_function(
                """() => litLookChanged() && [...new Set(viewer.scene.compare
                            ? viewer.scene.compare.lod.map(b => b.file) : viewer.scene.parts.map(p => p.file))]
                        .every(f => { const e = lit.looks.get(f); return e && e.key === litLookQuery(lit.opts); })""",
                timeout=20000,
            )

        # Preview: lit, with the build's settings in the controls.
        assert page.evaluate('lit.view') == 'tuft' and page.text_content('#litState') == 'As built'
        assert page.input_value('#litUp') == '20' and page.input_value('#litBake') == 'contour'
        page.wait_for_function("[...lit.aux.values()].some(a => a.state === 'ready')", timeout=15000)
        tuft = shot()
        assert (
            len(np.unique(np.asarray(Image.open(__import__('io').BytesIO(tuft)).convert('RGB')).reshape(-1, 3), axis=0))
            > 50
        )
        # Every lighting control redraws at once, without a build.
        shots = [('as built', tuft)]
        for control, value in (('#litMap', 'dome'), ('#litBake', 'lean'), ('#litBake', 'off')):
            page.select_option(control, value)
            shots.append((f'{control} {value}', shot()))
        # Normal bake off: the map alone lights the card; Lean angle and Up blend have nothing to act on.
        assert page.is_disabled('#litUp') and page.is_disabled('#litLean') and page.is_enabled('#litStrength')
        page.select_option('#litMap', 'off')
        shots.append(('bake off, map off', shot()))
        page.select_option('#litMap', 'dome')
        page.select_option('#litBake', 'lean')
        shots.append(('lean again', shot()))
        assert page.is_enabled('#litUp') and page.is_enabled('#litLean')
        # Backlight shows where the light comes from behind: put the sun behind the grass.
        page.evaluate(
            "setLitSun('sunDir', Math.round(((Math.atan2(-Math.cos(viewer.yaw), -Math.sin(viewer.yaw)) * 180) / Math.PI + 360) % 360))"
        )
        shots.append(('sun behind', shot()))
        for control, value in (('#litBacklight', '0'), ('#litUp', '90'), ('#litSunHeight', '3'), ('#litSpec', '100')):
            page.fill(control, value)
            page.dispatch_event(control, 'input')
            shots.append((f'{control} {value}', shot()))
        same = [(a[0], b[0]) for a, b in zip(shots, shots[1:]) if a[1] == b[1]]
        assert same == []
        assert page.text_content('#litState') == 'Changed from this build' and page.is_enabled('#litStrength')
        assert page.evaluate("fetch('/api/status').then(r => r.json()).then(j => j.state)") == 'complete'

        # Texture look: the server makes the texture again with the build's code; the page shows it.
        assert page.text_content('#texState') == 'As built' and page.text_content('#texNote') == ''
        assert page.input_value('#litBright') == '110' and page.is_disabled('#litDarkH')
        # (daylight from the camera's side, so the picture shows the texture's colour)
        page.evaluate(
            "setLitSun('sunHeight', 50); setLitSun('sunDir', Math.round(((Math.atan2(Math.cos(viewer.yaw), Math.sin(viewer.yaw)) * 180) / Math.PI + 360) % 360))"
        )
        before = pixels(300)
        slide('#litBright', 150)
        slide('#litTintR', 0.6)
        remade()
        bright = pixels()
        assert page.text_content('#texState') == 'Changed from this build'
        assert page.text_content('#litState') == 'Changed from this build'  # (each group has its own)
        assert (
            page.evaluate('litLookQuery(lit.opts)')
            == 'ds=1&br=150&tr=0.6&tg=1&tb=1&bd=0&dh=40&ac=128&te=0&ab=100&rf=calibrated&ao=0&md=0&mw=30'
        )
        # The grass got brighter and less red.
        grass = np.abs(before - before[3, 3]).sum(axis=2) > 60
        assert grass.sum() > 500
        # (Specular strength is at 100% here, and its sheen does not take the texture's colour)
        assert bright[grass][:, 1].mean() > before[grass][:, 1].mean() * 1.05
        red = [x[grass][:, 0].mean() / x[grass][:, 1].mean() for x in (before, bright)]
        assert red[1] < 0.92 * red[0]
        name, levels, first = page.evaluate(
            """() => { const [f, e] = [...lit.looks.entries()][0];
                       return [f, e.levels.map(l => [l.w, l.h]), Array.from(e.levels[0].data)]; }"""
        )
        want = viewerdata.rebake_diffuse(
            webui.OUTPUT_DIR / '_staging' / 'Preview',
            name,
            viewerdata.TextureLook(
                1.0,
                150.0,
                (0.6, 1.0, 1.0),
                0.0,
                40.0,
                128,
                0.0,
                brightness_reference='calibrated',
                ambient_occlusion=0.0,
                middle_darkening=0.0,
                middle_width=30.0,
            ),
        )
        assert levels == [[lv.shape[1], lv.shape[0]] for lv in want] and levels[-1] == [1, 1]
        assert np.array_equal(np.asarray(first, np.uint8).reshape(want[0].shape), want[0])
        # Base darkening and its height; a higher Alpha cutoff thins the grass.
        slide('#litDark', 60)
        assert page.is_enabled('#litDarkH')
        slide('#litDarkH', 90)
        remade()
        dark = pixels()
        assert not np.array_equal(dark, bright)
        # Core darkening: its width only with it on; the texture made again.
        assert page.is_enabled('#litMid') and page.is_disabled('#litMidW')
        slide('#litMid', 50)
        assert page.is_enabled('#litMidW')
        slide('#litMidW', 60)
        remade()
        assert 'md=50&mw=60' in page.evaluate('litLookQuery(lit.opts)')
        cored = pixels()
        assert not np.array_equal(cored, dark)
        slide('#litMid', 0)
        remade()
        assert np.array_equal(pixels(), dark)
        slide('#litCutoff', 192)
        remade()
        thin = pixels()
        sky = thin[3, 3]

        def drawn(img):
            return int((np.abs(img - sky).sum(axis=2) > 40).sum())

        assert page.evaluate('lit.opts.cutoff') == 192 and drawn(thin) < drawn(dark)
        # A forced mip level shows that level of the same texture.
        page.select_option('#viewerMip', '1')
        page.wait_for_timeout(600)
        assert page.evaluate("[...lit.looks.values()].some(e => e.single.has(1))")
        assert 'opaque' in page.text_content('#mipInsetText')
        page.select_option('#viewerMip', 'auto')

        # Alpha boost and Brightness reference (made again on the server) ...
        slide('#litCutoff', 128)
        remade()
        boosted = pixels()
        slide('#litBoost', 0)
        remade()
        unboosted = pixels()
        assert drawn(unboosted) < drawn(boosted)
        page.set_checked('#litBref', False)
        slide('#litBright', 30)
        remade()
        name, first = page.evaluate(
            """() => { const [f, e] = [...lit.looks.entries()].find(([f, e]) => e.key === litLookQuery(lit.opts));
                       return [f, Array.from(e.levels[0].data)]; }"""
        )
        want = viewerdata.rebake_diffuse(
            webui.OUTPUT_DIR / '_staging' / 'Preview',
            name,
            viewerdata.TextureLook(
                1.0,
                30.0,
                (0.6, 1.0, 1.0),
                60.0,
                90.0,
                128,
                0.0,
                0.0,
                'source',
                0.0,
                middle_darkening=0.0,
                middle_width=30.0,
            ),
        )
        assert np.array_equal(np.asarray(first, np.uint8).reshape(want[0].shape), want[0])
        # Ambient occlusion, baked by the build and applied at any strength here.
        assert page.is_enabled('#litAo') and page.input_value('#litAo') == '0'
        before = pixels(300)
        slide('#litAo', 70)
        remade()
        assert not np.array_equal(pixels(), before) and '&ao=70&' in page.evaluate('litLookQuery(lit.opts)')
        # ... and Contour tilt, Specular coverage and Gloss limit (computed in the page).
        assert page.is_disabled('#litTilt')  # (Lean is selected)
        page.select_option('#litBake', 'contour')
        before = pixels(300)
        slide('#litTilt', 80)
        assert not np.array_equal(pixels(), before)
        page.select_option('#litBake', 'lean')
        assert page.is_disabled('#litTilt')
        before = pixels(300)
        slide('#litSpread', 100)
        slide('#litGloss', 0.7)
        assert page.text_content('#litGlossV') == 'no cap'
        assert not np.array_equal(pixels(), before)

        # Compare: the real grass and the LOD on the same placements.
        page.click('#litViews button[data-view=compare]')
        page.wait_for_function('viewer.scene && viewer.scene.compare', timeout=15000)
        info = page.evaluate(
            """() => { const c = viewer.scene.compare, d = c.data;
                       return {n: c.count, real: c.real.count, lod: c.lod.reduce((a, b) => a + b.count, 0),
                               tris: d.mesh.triangles.length, placements: d.patch.placements.length,
                               lodTris: (live.models.get(viewer.model).variants[0] || live.models.get(viewer.model).planes)
                                   .reduce((a, p) => a + p.triangles.length, 0)}; }"""
        )
        assert info['n'] == info['placements'] > 0
        assert info['real'] == info['placements'] * info['tris'] * 3  # the model at every placement
        assert info['lod'] == info['placements'] * info['lodTris'] * 3  # its card at the same ones
        page.wait_for_function("[...lit.src.values()].some(e => e.tex)", timeout=15000)
        assert page.is_visible('#cmpLabelReal') and page.is_visible('#cmpLabelLod')
        assert 'placements in each patch' in page.text_content('#litNote')
        remade()  # (the Texture look settings carry over to this view)
        both = pixels(1500)
        half = both.shape[1] // 2
        sky_colour = both[5, 5]
        for side in (both[:, :half], both[:, half:]):  # grass on both halves, not only sky and ground
            assert len(np.unique(side.reshape(-1, 3), axis=0)) > 60
        assert (np.abs(both - sky_colour).sum(axis=2) > 30).mean() > 0.05
        # Terrain shading needs a model that can have it; the page says when this one cannot.
        can = page.evaluate('lit.data.get(viewer.model).json.terrain_reference') is not None
        assert page.is_disabled('#litTerrain') == (not can)
        # The wheel zooms (no distance control).
        before = page.evaluate('viewer.dist')
        canvas.hover()
        page.mouse.wheel(0, 600)
        page.wait_for_timeout(300)
        assert page.evaluate('viewer.dist') > before * 1.2

        # The ground: the horizon is one level line that stays where it is at every zoom, and
        # the depth range is short enough to tell the ground from the foot of a card.
        height = both.shape[0]
        lines = []
        for k in (0.4, 1.0, 5.0):
            page.evaluate(
                'k => { viewer.dist = viewer.fit * k; viewer.yaw = -Math.PI / 2; viewer.pitch = 0.3; viewerDraw(); }', k
            )
            col = pixels(400)[:, 3]
            lines.append(np.flatnonzero(np.abs(np.diff(col, axis=0)).sum(axis=1) > 12).tolist())
            near, far = page.evaluate('viewerDepthRange(viewer.dist, viewer.scene.reach)')
            assert near >= page.evaluate('viewer.dist') * 0.0199 and far / near < 400
        assert lines[0] == lines[1] == lines[2] and 1 <= len(lines[0]) <= 2
        level = (1 - math.tan(0.3) / math.tan(math.radians(35) / 2)) / 2 * height
        assert abs(lines[0][0] - level) <= 2
        page.evaluate('viewer.dist = viewer.fit; viewer.pitch = 0.3; viewer.yaw = -Math.PI / 2; viewerDraw()')
        a = pixels(400)
        page.evaluate('viewer.yaw += 0.01; viewerDraw()')
        b = pixels(400)
        assert not np.array_equal(a, b)  # the grass moved ...
        top = slice(0, lines[0][-1] + 6)
        assert np.array_equal(a[top], b[top]) and np.array_equal(a[-60:, :60], b[-60:, :60])  # ... the ground did not
        page.evaluate('resetCamera(false)')

        # Copy to settings: the form takes the values shown; Reset goes back to the build's.
        page.click('#litCopy')
        assert 'next build' in page.text_content('#litCopied')
        assert (
            page.evaluate(
                "['normal_bake','up_blend','normal_map','backlight','lod_specular'].map(k => getField(k)).join()"
            )
            == 'lean,90,dome,0,100'
        )
        assert (
            page.evaluate(
                "['detail_strength','lod_grass_brightness','tint_r','tint_g','base_darkening','darkening_height','alpha_cutoff','terrain_brightness'].map(k => getField(k)).join()"
            )
            == '1,30,0.6,1,60,90,128,0'
        )
        assert (
            page.evaluate(
                "['alpha_boost','brightness_reference','contour_tilt','specular_spread','specular_gloss'].map(k => getField(k)).join()"
            )
            == '0,source,80,100,0.7'
        )
        assert page.text_content('#specular_gloss_value') == '0.70 · no cap'
        assert page.input_value('#ambient_occlusion') == '70' and page.evaluate('payload().ambient_occlusion') == '70'
        assert page.evaluate('payload().normal_map') == 'dome' and page.evaluate('payload().up_blend') == '90'
        assert (
            page.evaluate('payload().lod_grass_brightness') == '30'
            and page.evaluate('payload().alpha_boost') == '0'
            and page.evaluate('payload().brightness_reference') == 'source'
        )
        assert (
            page.text_content('#lod_grass_brightness_value') == '30%' and page.text_content('#tint_r_value') == '0.60'
        )
        page.click('#litReset')
        assert page.text_content('#litState') == 'As built' and page.input_value('#litUp') == '20'
        assert page.text_content('#texState') == 'As built' and page.input_value('#litBright') == '110'
        assert page.input_value('#litCutoff') == '128' and page.is_disabled('#litReset')
        page.wait_for_timeout(600)
        assert page.text_content('#texNote') == ''
        assert page.input_value('#normal_map') == 'dome'  # the form keeps what was copied
        assert page.input_value('#lod_grass_brightness') == '30'
        assert page.input_value('#litBoost') == '100' and page.evaluate("getField('litBref')") == 'calibrated'
        assert page.input_value('#litAo') == '0'
        assert page.input_value('#litTilt') == '47.2' and page.input_value('#litGloss') == '0.12'
        # the LOD shader and smooth/spec map from the grass material. The build's
        # values to start with; each control changes the picture; Copy takes all three.
        assert page.evaluate("getField('litBackRef')") == 'fixed' and page.input_value('#litWrap') == '0'
        assert page.evaluate("getField('litGameGloss')") == 'off'
        assert not page.is_disabled('#litBackRef') and not page.is_disabled('#litWrap')
        src = page.evaluate('litLodSource()')
        assert set(src) == {'backlight', 'rolloff', 'spec_fold', 'gloss_fold'}
        assert 'LOD shader: backlight 1.00, light wrap 0.0' in page.text_content('#litMaterialNote')
        assert 'average' in page.text_content('#litMaterialNote')
        page.evaluate(
            "lit.look.material = {backlight: 0.36, rolloff: 4, spec_fold: 0.7, gloss_fold: 0.48}; litSyncControls(); setLitSun('sunDir', 300)"
        )
        unwrapped = shot()
        page.evaluate("document.getElementById('litWrap').value = '75'")
        page.dispatch_event('#litWrap', 'input')
        assert page.text_content('#litWrapV') == '75%' and page.text_content('#litState') == 'Changed from this build'
        assert 'light wrap 3.0' in page.text_content('#litMaterialNote')
        wrapped = shot()
        assert not np.array_equal(unwrapped, wrapped)
        # with Light wrap the shader is passed through xLODGen (specular 0, gloss x 80) and
        # every card samples one constant smooth/spec map; Specular strength is greyed out.
        assert page.evaluate('litPassthru()') is True and page.evaluate('litSharedSpecLevel()') == 0
        assert page.is_disabled('#litSpec') and page.is_disabled('#litSpread') and not page.is_disabled('#litGameGloss')
        assert 'sets specular to 0' in page.text_content('#litMaterialNote')
        page.set_checked('#litBackRef', True)
        assert 'LOD shader: backlight 0.36, light wrap 3.0' in page.text_content('#litMaterialNote')
        assert page.evaluate('litLodLight(lit.opts, litLodSource())') == [0.36, 3]
        page.set_checked('#litGameGloss', True)
        assert page.evaluate('litGameGlossFold()') == [0.7, 0.48]
        assert page.evaluate('litSharedSpecLevel()') == 1 and 'gloss 0.31' in page.text_content('#litMaterialNote')
        page.click('#litCopy')
        assert (
            page.evaluate("['backlight_reference','light_wrap','game_gloss'].map(k => getField(k)).join()")
            == 'material,75,true'
        )
        assert page.text_content('#light_wrap_value') == '75%'
        sent = page.evaluate('payload()')
        assert (sent['backlight_reference'], sent['light_wrap'], sent['game_gloss']) == ('material', '75', 'true')
        # The build form greys out Specular strength too.
        assert page.is_disabled('#lod_specular')
        page.evaluate("document.getElementById('viewer').hidden = true")
        page.evaluate("document.getElementById('lod_specular').closest('details').open = true")
        page.hover('label[for="lod_specular"]')
        assert 'Greyed out: Light wrap is above 0' in page.text_content('#helpWindow')
        page.evaluate("document.getElementById('viewer').hidden = false")
        page.click('#litReset')
        assert page.input_value('#litWrap') == '0' and page.evaluate("getField('litBackRef')") == 'fixed'
        assert page.evaluate('litPassthru()') is False and not page.is_disabled('#litSpec')
        # Without the material's values (none reported yet) the three are greyed out and say why.
        page.evaluate('lit.look.material = null; litSyncControls()')
        assert page.is_disabled('#litBackRef') and page.is_disabled('#litWrap') and page.is_disabled('#litGameGloss')
        assert "need the grass material's values" in page.text_content('#litMaterialNote')
        row = page.evaluate("document.getElementById('litWrap').closest('[data-help]').dataset.off")
        assert row == 'no_material'
        page.click('#litViews button[data-view=tuft]')
        page.wait_for_function('viewer.scene && !viewer.scene.compare')
        page.keyboard.press('Escape')
        assert not page.is_visible('#viewer')
    assert errors == []


def test_lod_shader_light_in_the_page(page):
    """The LOD shader's backlight and rolloff for the settings shown: what a build writes for a
    LOD block that holds this grass alone (pipeline.block_light)."""
    from fo4grasslod.geometry import CardSpec
    from fo4grasslod.pipeline import block_light

    for material in ((0.36, 4.0), (1.0, 4.25), (0.0, 1.2), (0.1, 0.0)):
        card = CardSpec(100, 50, 0, material_backlight=material[0], material_rolloff=material[1])
        for reference in ('fixed', 'material'):
            for backlight in (100.0, 40.0, 0.0):
                for wrap in (0.0, 35.0, 100.0):
                    look = plain(backlight_reference=reference, backlight=backlight, light_wrap=wrap)
                    want = (
                        block_light([((0, 0), {'a': 12})], {'a': card}, look)[(0, 0)]
                        if look.material_light
                        else (backlight / 100.0, 0.0)
                    )
                    got = page.evaluate(
                        '([o, m]) => litLodLight(o, m)',
                        [
                            {'backlight': backlight, 'backref': reference, 'wrap': wrap},
                            {'backlight': material[0], 'rolloff': material[1]},
                        ],
                    )
                    # (to a thousandth: the two round a tie differently, far below the game's 8 bits)
                    assert got == pytest.approx(list(want), abs=1.1e-3), (material, reference, backlight, wrap)
    # No material values (an older build): the plain Backlight setting.
    assert page.evaluate("litLodLight({backlight: 60, backref: 'fixed', wrap: 0}, null)") == [0.6, 0]


def test_gloss_as_in_game_in_the_page(page, tmp_path, monkeypatch):
    """The page's smooth/spec map with Gloss matching against the map a build writes."""
    from dataclasses import replace

    from test_pipeline_bake import MATERIAL

    written = {}
    real_bc5, real_dxt5 = canvas_opt.write_bc5_levels, canvas_opt.write_dxt5_mipped
    monkeypatch.setattr(
        canvas_opt, 'write_bc5_levels', lambda p, lv, **k: (written.__setitem__(p.name, lv), real_bc5(p, lv, **k))[1]
    )
    monkeypatch.setattr(
        dds, 'write_bc5_levels', lambda p, lv, **k: (written.__setitem__(p.name, lv), real_bc5(p, lv, **k))[1]
    )
    monkeypatch.setattr(
        canvas_opt,
        'write_dxt5_mipped',
        lambda p, rgba, **k: (written.__setitem__(p.name, rgba), real_dxt5(p, rgba, **k))[1],
    )
    staged = _stage(tmp_path / 'stage')
    mat = replace(
        staged.resolved_materials[MATERIAL],
        smoothness=0.48,
        specular_multiplier=0.7,
        wetness_spec_scale=0.25,
        wetness_spec_power_scale=2.0,
    )
    staged = replace(staged, materials={MATERIAL: mat}, resolved_materials={MATERIAL: mat})
    for spec, spread, gloss in ((35.0, 0.0, 0.12), (100.0, 100.0, 0.7), (60.0, 45.0, 0.3)):
        written.clear()
        events = []
        look = plain(lod_specular=spec, specular_spread=spread, specular_gloss=gloss, game_gloss=True)
        root = tmp_path / f'g{spec}'
        bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            root / 'rt',
            workers=1,
            quality='medium',
            visual=look,
            viewer_root=root / 'pv',
            events=events.append,
        )
        model = next(e for e in events if e['type'] == 'model')
        assert model['look']['game_gloss'] is True
        fold = [model['look']['material']['spec_fold'], model['look']['material']['gloss_fold']]
        assert fold == [0.7, 0.48]
        for e in (e for e in events if e['type'] == 'texture'):
            name = e['file']
            rgba = np.asarray(written[name])
            h, w = rgba.shape[:2]
            known = (rgba[..., 3] > 0).astype(np.uint8)
            sp = np.asarray(Image.open(viewerdata.aux_path(root / 'pv', name, 'sp')).convert('RGBA'))
            got = page.evaluate(
                """([sp, known, w, h, spec, look, spread, gloss, fold]) => {
                    const map = f => viewerBleed(viewerSpecMap(Uint8Array.from(sp), w, h, spec, look.specular, spread, gloss, f), known, w, h, look.bleed_steps);
                    return {on: [...map(fold)], off: [...map(null)]};
                }""",
                [sp.ravel().tolist(), known.ravel().tolist(), w, h, spec, model['look'], spread, gloss, fold],
            )
            want = written[name[:-4] + '_s.dds'][0][..., :2].astype(int)
            on = np.asarray(got['on'], int).reshape(h, w, 4)[..., :2]
            off = np.asarray(got['off'], int).reshape(h, w, 4)[..., :2]
            # (the ridge mask reaches the page as 8 bits, hence the 1)
            assert np.abs(on - want).max() <= 1, (spec, name)
            assert on[..., 1].sum() < off[..., 1].sum() and on[..., 0].sum() <= off[..., 0].sum()
