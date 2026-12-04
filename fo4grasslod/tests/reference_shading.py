"""The lit 3D preview's shader (LIT_FS in app.js) in Python: what one pixel must come out as.

The lighting is ``fo4grasslod.gamelight`` (the game's passes, checked against the game's own
buffers in test_gamelight.py). This module adds what the preview does before it: the G-buffer
normal from the vertex frame and the map, and the material values as the page hands them over.
"""

import numpy as np

from fo4grasslod import gamelight as gl

sun_direction = gl.sun_direction


def view_rows(eye, target=(0.0, 0.0, 0.0)):
    """The camera's axes in world space: right, up, forward (the game's view space)."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(r, f), f])


def preset(weather=None):
    """A captured lighting by id; the first one without an id (as the page does)."""
    all_ = gl.load_lighting()['presets']
    return next((p for p in all_ if p['id'] == weather), all_[0])


def gbuffer_normal(T, B, N, rows, normal_rg, has_normal, front):
    """The game's view-space normal for one texel: the map's two channels and the vertex frame."""
    face = 1.0 if front else -1.0
    nt = np.array([0.0, 0.0, face])
    if has_normal:
        x, y = (np.asarray(normal_rg, float) / 255.0) * 2.0 - 1.0
        nt = np.array([x, y, np.sqrt(1.0 - min(x * x + y * y, 1.0)) * face])
    tv, bv, nv = (rows @ np.asarray(v, float) for v in (T, B, N))
    n = np.empty(3)
    for i in range(3):
        row = np.array([tv[i], bv[i], nv[i]])
        n[i] = (row / max(np.linalg.norm(row), 1e-6)) @ nt
    return _toward_camera(n)


def _toward_camera(n):
    n = np.array(n, float)
    n[2] = min(n[2], 0.0)  # never away from the camera
    return n / max(np.linalg.norm(n), 1e-6)


def shade(q):
    """The colour (0..255 RGB) of one pixel of the preview, or None where the alpha test fails.

    ``q``: T, B, N, col (vertex colour, linear), eye, front, diffuse (RGBA bytes), normal (RG
    bytes), hasNormal, spec (RG bytes), specFactor and glossFactor (what the map's R and G are
    multiplied by), cutoff (0..1), backlight and wrap (as the G-buffer stores them), sunHeight,
    sunDir, weather (a lighting id), seenFrom (game units). With ``flat`` the pixel is Compare's
    bare ground instead: only eye, the sun, weather and seenFrom count."""
    data = gl.load_lighting()
    P = preset(q.get('weather'))
    eye = np.asarray(q['eye'], float)
    rows = view_rows(eye)
    Vw = eye / np.linalg.norm(eye)
    if q.get('flat'):
        g = P['ground']
        albedo = np.asarray(g['albedo'], float)
        n = _toward_camera(rows @ np.array([0.0, 0.0, 1.0]))
        spec, gloss, backlight, wrap = g['spec'], g['gloss'], 0.0, 0.0
        Vw = np.array([Vw[0], Vw[1], max(Vw[2], 0.05)])
        Vw /= np.linalg.norm(Vw)
    else:
        d = np.asarray(q['diffuse'], float) / 255.0
        if d[3] < q['cutoff']:
            return None
        n = gbuffer_normal(q['T'], q['B'], q['N'], rows, q['normal'], q['hasNormal'], q['front'])
        albedo = gl.srgb_to_linear(d[:3]) * np.asarray(q['col'], float)
        spec = q['spec'][0] / 255.0 * q['specFactor']
        gloss = q['spec'][1] / 255.0 * q['glossFactor']
        backlight, wrap = q['backlight'], q.get('wrap', 0.0)
    L = sun_direction(q['sunHeight'], q['sunDir'])
    out = gl.shade(
        albedo[None],
        np.array([backlight]),
        (rows.T @ n)[None],
        Vw[None],
        np.array([gloss]),
        np.array([spec]),
        np.array([wrap]),
        L,
        P,
        data['lut_values'],
        q.get('seenFrom', 8000.0),
    )
    return np.clip(out[0], 0.0, 1.0) * 255.0
