"""The WebUI 3D preview: the card geometry the build reports, and the page that draws it."""

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest

from fo4grasslod.geometry import CardPlane, CardSpec, REFERENCE_ANCHOR_OFFSET, build_proxy, card_preview
from fo4grasslod.gid import GidCell, GrassGroup
from fo4grasslod.naming import runtime_texture_path
from fo4grasslod.pipeline import _preview_planes, bake_runtime_textures
from fo4grasslod.quality import QUALITIES, VIEW_FRAMES

from test_live_panels import _full_build
from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)
from test_quality import SCENE, _scene

PLANES = {'low': ['x'], 'medium': ['y', 'x'], 'high': ['y', 'x'], 'ultra': ['y', 'x', 'd1', 'd2']}


def _squash(text):
    """Text without whitespace: page markers are matched however app.js is formatted."""
    return re.sub(r'\s+', '', text)


def _one_placement(model):
    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:2] = REFERENCE_ANCHOR_OFFSET
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    return GidCell(
        'synthetic', 'Commonwealthx0000y0000.gid', 0, 0, [GrassGroup(model, 1, 0.0, False, True, False, inst)]
    )


@pytest.mark.parametrize('quality', QUALITIES)
def test_preview_is_exactly_what_the_proxy_builder_writes(tmp_path, quality):
    staged = _scene(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality=quality)
    card = cards[SCENE]
    preview = card_preview(SCENE, card)
    assert [p['plane'] for p in preview] == PLANES[quality]
    proxy = build_proxy(_one_placement(SCENE), cards)
    # The proxy's shapes, joined in order, hold every plane one after the other.
    pos = np.concatenate([s.vertices for s in proxy.shapes])
    uv = np.concatenate([s.uvs for s in proxy.shapes])
    nrm = np.concatenate([s.normals for s in proxy.shapes])
    assert np.allclose(np.concatenate([p['positions'] for p in preview]), pos, atol=1e-5)
    assert np.allclose(np.concatenate([p['uvs'] for p in preview]), uv)
    assert np.allclose(np.concatenate([p['normals'] for p in preview]), nrm, atol=1e-6)
    first, tris = 0, []
    for p in preview:
        tris.append(np.asarray(p['triangles']) + first)
        first += len(p['positions'])
    assert np.array_equal(
        np.concatenate(tris),
        np.concatenate(
            [
                s.triangles.astype(np.int64) + sum(len(x.vertices) for x in proxy.shapes[:i])
                for i, s in enumerate(proxy.shapes)
            ]
        ),
    )
    textures = [p['texture'] for p in preview]
    if quality in ('high', 'ultra'):
        assert textures == [s.texture_path for s in proxy.shapes]
    else:
        assert set(textures) == {proxy.shapes[0].texture_path} == {runtime_texture_path(SCENE)}
    for p in preview:
        assert np.allclose(p['normals'], [*VIEW_FRAMES[p['plane'].upper()].normal, 0.0], atol=1e-6)
        assert all(0 <= i < len(p['positions']) for t in p['triangles'] for i in t)
    json.dumps(preview)


def test_preview_event_rounding_and_size():
    tri = ((0.0, 1.0), (1.0, 1.0), (0.5, 0.0))
    quad = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
    card = CardSpec(
        20,
        40,
        -2,
        center_x=1.5,
        center_y=-3,
        width_x=20,
        width_y=10,
        position_uv=tri,
        texture_uv=tri,
        secondary_position_uv=quad,
        secondary_texture_uv=quad,
        extra_planes=(CardPlane('d1', 0, 0, 18, quad, quad), CardPlane('d2', 1, 1, 15, tri, tri)),
    )
    model = r'Landscape\Grass\Foo.nif'
    event = _preview_planes(model, card)
    exact = card_preview(model, card)
    assert [p['file'] for p in event] == [
        PureWindowsPath(runtime_texture_path(model, k)).name for k in ('y', 'x', 'd1', 'd2')
    ]
    for e, x in zip(event, exact):
        assert np.allclose(e['positions'], x['positions'], atol=1e-4) and np.allclose(e['uvs'], x['uvs'], atol=1e-6)
        assert e['triangles'] == x['triangles']
        # What the lit preview's own bake reads.
        assert np.allclose(e['tangent'], x['tangent'], atol=1e-6) and e['field'] is None and len(e['tile']) == 4
        assert np.allclose(e['position_uv'], x['position_uv'], atol=1e-6)
        assert np.allclose(e['tile_uvs'], x['tile_uvs'], atol=1e-6)
    assert len(json.dumps(event)) < 3600


@pytest.mark.parametrize('quality', QUALITIES)
def test_model_event_carries_the_card_with_the_reported_textures(tmp_path, monkeypatch, quality):
    _summary, events = _full_build(tmp_path, monkeypatch, quality=quality)
    files = {e['file'] for e in events if e['type'] == 'texture'}
    (model,) = [e for e in events if e['type'] == 'model']
    planes = model['planes']
    assert [p['plane'] for p in planes] == {
        'low': ['y'],
        'medium': ['y', 'x'],
        'high': ['y', 'x'],
        'ultra': ['y', 'x', 'd1', 'd2'],
    }[quality]  # the tuft is wider in X
    assert {p['file'] for p in planes} == files
    assert sum(len(p['positions']) for p in planes) == model['vertices_per_instance']
    assert sum(len(p['triangles']) for p in planes) == model['triangles_per_instance']
    for p in planes:
        n = len(p['positions'])
        assert n in (3, 4) and len(p['uvs']) == n and len(p['normals']) == n
    json.dumps(model)


def _webui():
    spec = importlib.util.spec_from_file_location(
        'fo4grasslod_webui_preview', Path(__file__).resolve().parents[2] / 'webui.py'
    )
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    return webui


def test_page_has_the_3d_preview():
    html = _webui().HTML
    for marker in (
        'id="viewer"',
        'id="viewerCanvas"',
        'id="viewerPlanes"',
        'id="viewerClose"',
        'id="viewerEdges"',
        'id="viewerGround"',
        "getContext('webgl'",
        'CLAMP_TO_EDGE',
        # Lit as in the game: the alpha test at the material's cutoff, the camera clamp.
        'if(d.a*uMat.y<uMat.x)discard',
        'n.z=min(n.z,0.0)',
        'id="viewerSide"',
        'id="litCopy"',
        'data-view="compare"',
        "addEventListener('wheel'",
        "addEventListener('pointerdown'",
        "el.addEventListener('click',()=>openViewer(t))",
        'm.planes=validPlanes(e.planes)',
        'closeViewer();clearViewerTextures();',
    ):
        assert _squash(marker) in _squash(html), marker
    assert html.count('role="dialog"') == 1


@pytest.mark.skipif(shutil.which('node') is None, reason='Node.js not installed')
def test_page_script_parses(tmp_path):
    script = re.search(r'<script>(.*)</script>', _webui().HTML, re.S).group(1)
    (tmp_path / 'page.js').write_text(script, encoding='utf-8')
    subprocess.run(['node', '--check', str(tmp_path / 'page.js')], check=True)
