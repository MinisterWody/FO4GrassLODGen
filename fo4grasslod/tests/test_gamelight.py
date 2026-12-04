"""The game's lighting in Python (fo4grasslod/gamelight.py) against the game's own buffers.

``data/gamelight_samples.npz`` holds 600 pixels from each of two frames captured in Fallout 4
1.11.240 with the GrassLODCapture plugin (real grass, grass LOD and other surfaces): what the
G-buffer held for them, and what the game's passes then wrote. Every stage of the model must land
on the game's value from the game's own input to that stage.

The buffers between the passes are 11/11/10-bit floats (about 1.5% steps), so a few per cent of
difference is the storage, not the model.
"""

from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import gamelight as gl

SAMPLES = Path(__file__).parent / 'data' / 'gamelight_samples.npz'
FRAMES = ('clear', 'hazy')


@pytest.fixture(scope='module')
def frames():
    z = np.load(SAMPLES)
    return {f: {k.split('.', 1)[1]: z[k].astype(np.float64) for k in z.files if k.startswith(f + '.')} for f in FRAMES}


def _preset(name):
    return next(p for p in gl.load_lighting()['presets'] if p['id'] == name)


def _rel(model, game):
    return np.abs(model - game).sum(-1) / np.maximum(game.sum(-1), 1e-6)


def _lights(s):
    albedo = gl.srgb_to_linear(s['albedo_srgb'])
    return albedo, gl.sun_pass(
        albedo,
        s['backlight'],
        s['n'],
        s['V'],
        s['gloss'],
        s['spec'],
        s['wrap'],
        s['L'],
        s['sun'],
        s['ambient_view'],
        s['shadow'],
    )


@pytest.mark.parametrize('frame', FRAMES)
def test_sun_and_ambient_pass_is_the_games(frames, frame):
    s = frames[frame]
    _albedo, (light, spec) = _lights(s)
    e = _rel(light, s['diffuse_light'])
    assert np.median(e) < 0.01 and np.percentile(e, 90) < 0.04, (np.median(e), np.percentile(e, 90))
    # The highlight buffer is small on these surfaces; compare in its own units.
    assert np.median(np.abs(spec - s['specular_light'])) < 2e-4
    assert abs(spec.mean() / s['specular_light'].mean() - 1.0) < 0.05


@pytest.mark.parametrize('frame', FRAMES)
def test_each_surface_kind_is_matched(frames, frame):
    """Real grass (wrap, part backlight), grass LOD (full backlight, no wrap) and other surfaces."""
    s = frames[frame]
    _albedo, (light, _spec) = _lights(s)
    e = _rel(light, s['diffuse_light'])
    for kind in (1, 2, 3):
        m = s['cls'] == kind
        assert m.sum() >= 100 and np.median(e[m]) < 0.012, (kind, np.median(e[m]))
    grass = s['cls'] == 1
    assert np.median(s['wrap'][grass]) > 2.0 and np.median(s['wrap'][s['cls'] == 2]) == 0.0


@pytest.mark.parametrize('frame', FRAMES)
def test_wrap_and_backlight_take_the_albedo_twice(frames, frame):
    """The preview before 0.2.9.26 applied backlight once; that is far from the game's buffer."""
    s = frames[frame]
    m = (s['cls'] <= 2) & ((s['n'] * s['L']).sum(-1) < -0.2) & (s['shadow'] > 0.9)
    assert m.sum() > 40
    albedo = gl.srgb_to_linear(s['albedo_srgb'])[m]
    args = (
        s['backlight'][m],
        s['n'][m],
        s['V'][m],
        s['gloss'][m],
        s['spec'][m],
        s['wrap'][m],
        s['L'],
        s['sun'],
        s['ambient_view'],
        s['shadow'][m],
    )
    light, _ = gl.sun_pass(albedo, *args)
    assert np.median(_rel(light, s['diffuse_light'][m])) < 0.015
    # Without the albedo on those two terms (albedo = 1 in the pass) the light is much too bright.
    plain, _ = gl.sun_pass(np.ones_like(albedo), *args)
    assert np.median(_rel(plain, s['diffuse_light'][m])) > 0.5


@pytest.mark.parametrize('frame', FRAMES)
def test_composite_occlusion_and_fog(frames, frame):
    s = frames[frame]
    albedo = gl.srgb_to_linear(s['albedo_srgb'])
    c = gl.composite(albedo, s['diffuse_light'], s['specular_light'])
    e = _rel(c, s['composite'])
    assert np.median(e) < 0.012 and np.percentile(e, 90) < 0.03
    fog = dict(_preset(frame)['fog'])
    out = np.empty_like(c)
    for i in range(len(c)):
        fog['ground_height'] = float(s['height'][i])
        f = gl.fog_factors(fog, float(s['distance'][i]))
        lit = (albedo[i] * s['diffuse_light'][i])[None]
        out[i] = gl.apply_fog((s['composite'][i] * s['occlusion'][i])[None], lit, -s['V'][i][None], s['L'], fog, f)[0]
    e = _rel(out, s['fogged'])
    assert np.median(e) < 0.02 and np.percentile(e, 80) < 0.05, (np.median(e), np.percentile(e, 80))
    # Far surfaces are in the fog: without it they would be off.
    far = s['distance'] > 25000
    if far.sum() > 10:
        plain = s['composite'][far] * s['occlusion'][far][:, None]
        assert np.median(_rel(plain, s['fogged'][far])) > 2.0 * np.median(e[far])


@pytest.mark.parametrize('frame', FRAMES)
def test_haze_measured_from_the_frame(frames, frame):
    """The volumetric light is a fit (distance and angle to the sun), so only loosely exact."""
    s = frames[frame]
    hz = _preset(frame)['haze']
    cos = (-s['V'] * s['L']).sum(-1)
    added = np.stack([gl.haze(hz, float(d), np.array([c]))[0] for d, c in zip(s['distance'], cos)])
    game = s['hazed'] - s['fogged']
    near = s['distance'] < 20000
    assert abs(np.median(added[near] @ gl.LUMA) / np.median(game[near] @ gl.LUMA) - 1.0) < 0.15
    e = np.abs(s['fogged'] + added - s['hazed']).sum(-1) / np.maximum(s['hazed'].sum(-1), 1e-6)
    assert np.median(e[near]) < 0.08


@pytest.mark.parametrize('frame', FRAMES)
def test_tone_map_and_grading(frames, frame):
    s = frames[frame]
    data = gl.load_lighting()
    toned = gl.tone_map(s['hazed'], _preset(frame)['tone'])
    e = _rel(toned, s['toned'])
    assert np.median(e) < 0.012 and np.percentile(e, 90) < 0.03
    graded = gl.grade(s['toned'], data['lut_values'])
    d = np.abs(graded - s['graded']) * 255.0
    assert np.median(d) < 1.0 and np.percentile(d, 95) < 3.0, (np.median(d), np.percentile(d, 95))


@pytest.mark.parametrize('frame', FRAMES)
def test_whole_chain_lands_on_the_screen_colour(frames, frame):
    """From the G-buffer to the graded colour, with the frame's own shadow and occlusion per pixel."""
    s = frames[frame]
    data = gl.load_lighting()
    P = _preset(frame)
    albedo, (light, spec) = _lights(s)
    c = gl.composite(albedo, light, spec, s['occlusion'])
    cos = (-s['V'] * s['L']).sum(-1)
    out = np.empty_like(c)
    fog = dict(P['fog'])
    for i in range(len(c)):
        fog['ground_height'] = float(s['height'][i])
        x = gl.apply_fog(
            c[i][None],
            (albedo[i] * light[i])[None],
            -s['V'][i][None],
            s['L'],
            fog,
            gl.fog_factors(fog, float(s['distance'][i])),
        )
        out[i] = (x + gl.haze(P['haze'], float(s['distance'][i]), np.array([cos[i]])))[0]
    screen = gl.grade(gl.tone_map(out, P['tone']), data['lut_values']) * 255.0
    game = s['graded'] * 255.0
    near = s['distance'] < 20000
    for kind in (1, 2):
        m = near & (s['cls'] == kind)
        if m.sum() < 30:
            continue
        d = np.abs(screen[m] - game[m]).mean(-1)
        assert np.median(d) < 5.0, (frame, kind, np.median(d))
        assert np.all(np.abs(screen[m].mean(0) - game[m].mean(0)) < 6.0), (
            frame,
            kind,
            screen[m].mean(0),
            game[m].mean(0),
        )


def test_material_values_as_the_g_buffer_stores_them():
    # Backlight sits in an 8-bit alpha: it cannot exceed 1.
    assert gl.stored_backlight(12.5) == 1.0 and abs(gl.stored_backlight(0.1) - 26 / 255) < 1e-12
    # Subsurface rolloff 3 is stored as 8 / 255 and read back as 3.14.
    assert abs(gl.stored_wrap(3.0) - 800 / 255) < 1e-12 and gl.stored_wrap(0.0) == 0.0
    # A material with wetness values has smoothness and specular multiplier squared in dry weather.
    assert gl.gloss_spec_factors(0.48, 0.7, 2.0, 0.25) == pytest.approx((0.48 * 0.48, 0.7 * 0.7))
    assert gl.gloss_spec_factors(0.48, 0.7) == pytest.approx((0.48, 0.7))  # LOD shader from xLODGen: no wetness


def test_real_grass_gloss_in_the_frames_is_the_squared_smoothness(frames):
    """Dried grass: smoothness 0.48 with a full gloss map gives 0.23 in the G-buffer, not 0.48."""
    s = frames['hazy']
    g = s['gloss'][s['cls'] == 1]
    assert abs(np.median(g) - 0.48 * 0.48) < 0.01


def test_lighting_file():
    data = gl.load_lighting()
    assert [p['id'] for p in data['presets']] == ['clear', 'hazy']
    assert data['lut_values'].shape == (16, 16, 16, 3)
    lut = data['lut_values']
    assert np.all(lut[0, 0, 0] < 0.02) and np.all(lut[15, 15, 15] > 0.98)
    for p in data['presets']:
        assert 0.4 < gl.exposure(p['tone']) < 2.0
        assert gl.fog_factors(p['fog'], 8000.0)['amount'] == 0.0  # this fog starts at 20,000 units
        assert gl.fog_factors(p['fog'], 40000.0)['amount'] > 0.05
        d = gl.sun_direction(p['sun']['height'], p['sun']['azimuth'])
        assert abs(np.linalg.norm(d) - 1.0) < 1e-12 and d[2] > 0.5
    occ = data['occlusion']
    assert gl.occlusion_at(occ, 0) < gl.occlusion_at(occ, 9000) < gl.occlusion_at(occ, 30000) < 1.0
