"""Build events and the WebUI's texture preview / mesh statistics plumbing.

The events are what the two live panels are drawn from, so these tests pin down what
each event says, when it is sent, and that sending them changes nothing in the build.
"""

import re
import contextlib
import importlib.util
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import fo4grasslod.pipeline as pipeline
from fo4grasslod import cli, dds, staging
from fo4grasslod.naming import runtime_texture_path
from fo4grasslod.pipeline import bake_runtime_textures, run_full_build

from test_pipeline_bake import MODEL, _stage, _write_gid, small_view_raster  # noqa: F401  (autouse fixture)

SKIPPED_MODEL = r'Landscape\Grass\GSCrackedMudGrass01.nif'


def _squash(text):
    """Text without whitespace: page markers are matched however app.js is formatted."""
    return re.sub(r'\s+', '', text)


def _load_webui(tmp_path):
    """A fresh copy of webui.py (its own job state), writing under tmp_path."""
    spec = importlib.util.spec_from_file_location(
        'fo4grasslod_webui_live', Path(__file__).resolve().parents[2] / 'webui.py'
    )
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    webui.OUTPUT_DIR = tmp_path / 'Output'
    webui.SETTINGS_FILE = tmp_path / 'webui_settings.json'
    return webui


@contextlib.contextmanager
def _serve(webui):
    server = ThreadingHTTPServer(('127.0.0.1', 0), webui.Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers, r.read()


# ------------------------------------------------------------------ grass cache inventory


def test_inventory_counts_placements_per_model_over_all_cells(tmp_path):
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0000y0000.gid', r'Landscape\Grass\ForestGrass01.nif', 120)
    _write_gid(
        gids / 'Commonwealthx0001y0000.gid', r'landscape\grass\forestgrass01.NIF', 30
    )  # same model, other spelling
    _write_gid(gids / 'Commonwealthx0002y0000.gid', SKIPPED_MODEL, 7)
    inventory = staging.inventory_gid_models(gids)
    assert inventory == {
        r'landscape\grass\forestgrass01.nif': (r'Landscape\Grass\ForestGrass01.nif', 150),
        r'landscape\grass\gscrackedmudgrass01.nif': (SKIPPED_MODEL, 7),
    }
    assert list(inventory) == sorted(inventory)


def test_staging_reports_the_inventory_before_it_copies_anything(tmp_path, monkeypatch):
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0000y0000.gid', SKIPPED_MODEL, 9)
    order = []

    class FakeSession:
        def __init__(self, *_a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            order.append('start')

        def copy(self, requested, **_kw):
            order.append(('copy', tuple(requested)))

    monkeypatch.setattr(staging, 'open_copy_session', FakeSession)
    seen = []
    staged = staging.stage_active_assets(
        'fake.exe',
        'fake.pas',
        gids,
        tmp_path / 'stage',
        on_inventory=lambda inv: (order.append('inventory'), seen.append(inv)),
    )
    assert order[:2] == ['start', 'inventory'] and order[2][0] == 'copy'
    assert seen == [{SKIPPED_MODEL.lower(): (SKIPPED_MODEL, 9)}]
    assert staged.meshes == {}  # the only model is on the skip list
    # The callback stays optional.
    assert staging.stage_active_assets('fake.exe', 'fake.pas', gids, tmp_path / 'stage2').meshes == {}


# ----------------------------------------------------------------------------- bake events


@pytest.mark.parametrize('orthogonal', (False, True))
@pytest.mark.parametrize('workers', (1, 2))
def test_bake_reports_each_texture_then_its_mesh_then_the_model(tmp_path, orthogonal, workers):
    staged = _stage(tmp_path / 'stage')
    runtime = tmp_path / 'rt'
    events = []
    lock = threading.Lock()

    def on_event(e):
        with lock:
            if e['type'] == 'texture':
                # The files are complete when the texture is reported: a preview can read them now.
                d = runtime / Path(*e['texture'].split('\\'))
                for q in (d, d.with_name(d.stem + '_s.dds')):
                    assert q.stat().st_size > 128
                with Image.open(d) as im:
                    assert im.size == (e['width'], e['height'])
            events.append(json.loads(json.dumps(e)))  # every event must survive JSON

    cards, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        runtime,
        workers=workers,
        quality='high' if orthogonal else 'medium',
        events=on_event,
    )
    card, bake = cards[MODEL], bakes[MODEL]
    views = ['Y', 'X'] if orthogonal else ['Y']
    assert [(e['type'], e.get('view')) for e in events] == [x for v in views for x in (('texture', v), ('mesh', v))] + [
        ('model', None)
    ]
    uvs = [card.texture_uv] + ([card.secondary_texture_uv] if orthogonal else [])
    for view, uv, baked in zip(views, uvs, bake.views):
        texture = next(e for e in events if e['type'] == 'texture' and e['view'] == view)
        mesh = next(e for e in events if e['type'] == 'mesh' and e['view'] == view)
        rel = runtime_texture_path(MODEL, view.lower() if orthogonal else None)
        assert texture == {
            'type': 'texture',
            'model': MODEL,
            'view': view,
            'file': rel.split('\\')[-1],
            'texture': rel,
            'width': baked.canvas_width,
            'height': baked.canvas_height,
            # One variant: variation 1 is the whole texture.
            'tile': [0, 0, baked.canvas_width, baked.canvas_height],
            'variants': 1,
        }
        assert mesh['file'] == texture['file'] and mesh['shape'] == baked.shape == 'triangle' and mesh['vertices'] == 3
        assert (mesh['width'], mesh['height']) == (baked.canvas_width, baked.canvas_height)
        # The outline drawn in the preview is the card's own texture polygon.
        assert np.allclose(np.asarray(mesh['texture_uv']), np.asarray(uv), atol=5e-7) and len(
            mesh['texture_uv']
        ) == len(uv)
    assert (card.vertices_per_instance, card.triangles_per_instance) == (6, 2)
    model = dict(events[-1])
    # The card of one placement, for the 3D preview.
    assert model.pop('planes') == pipeline._preview_planes(MODEL, card)
    # The build's lighting settings, where the lit preview's controls start.
    look = model.pop('look')
    assert (look['normal_bake'], look['up_blend'], look['normal_map'], look['backlight']) == (
        'contour',
        0.0,
        'off',
        100.0,
    )
    assert model == {
        'type': 'model',
        'model': MODEL,
        'topology': 'triangle',
        'vertices_per_instance': 6,
        'triangles_per_instance': 2,
        'variants': [],
    }


def test_quad_and_rectangle_cards_report_four_vertices(tmp_path):
    for name, kwargs, shape in (('boxy', {}, 'quad'), ('plain', {'adaptive_geometry': False}, 'rect')):
        staged = _stage(tmp_path / name / 'stage', tapered=(name == 'plain'))
        events = []
        cards, _ = bake_runtime_textures(
            staged,
            tmp_path / name / 'stage',
            tmp_path / name / 'rt',
            workers=1,
            quality='medium',
            events=events.append,
            **kwargs,
        )
        mesh = next(e for e in events if e['type'] == 'mesh')
        assert mesh['shape'] == shape and mesh['vertices'] == 4 and len(mesh['texture_uv']) == 4
        assert events[-1]['vertices_per_instance'] == cards[MODEL].vertices_per_instance == 8
        assert events[-1]['triangles_per_instance'] == 4 and events[-1]['topology'] == 'quad'


def test_reporting_events_changes_nothing_in_the_bake(tmp_path):
    staged = _stage(tmp_path / 'stage')
    quiet = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'quiet', workers=1, quality='high')
    loud = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'loud', workers=2, quality='high', events=lambda e: None
    )
    assert quiet == loud
    files = sorted(p.relative_to(tmp_path / 'quiet') for p in (tmp_path / 'quiet').rglob('*.dds'))
    assert len(files) == 5 and files == sorted(  # 2 views x (D, S) + the shared normal map
        p.relative_to(tmp_path / 'loud') for p in (tmp_path / 'loud').rglob('*.dds')
    )
    for rel in files:
        assert (tmp_path / 'quiet' / rel).read_bytes() == (tmp_path / 'loud' / rel).read_bytes()


# ---------------------------------------------------------------------- whole-build events


def _full_build(tmp_path, monkeypatch, *, meshes_seen=None, placements=False, **kwargs):
    """A whole build from a small cache with staging faked. ``meshes_seen``: None
    never calls staging's on_meshes; else a function given the staged
    assets that returns the {model: mesh} to call it with. ``placements``: the
    staged assets list each model's placements, as real staging does."""
    gids = tmp_path / 'gids'
    gids.mkdir(parents=True)
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL.title().replace('.Nif', '.nif'), 1200, seed=1)
    _write_gid(gids / 'Commonwealthx0001y0000.gid', MODEL, 700, seed=2)
    _write_gid(gids / 'Commonwealthx0002y0000.gid', SKIPPED_MODEL, 55, seed=3)

    def fake_stage(_exe, _script, gid_dir, staging_root, *, on_inventory=None, on_meshes=None, meter=None, **_more):
        inventory = staging.inventory_gid_models(gid_dir)
        if on_inventory:
            on_inventory(inventory)
        staged = _stage(Path(staging_root))
        if placements:
            staged.placements = {k: int(n) for k, (_path, n) in inventory.items()}
        if on_meshes and meshes_seen is not None:
            on_meshes(gid_dir, meshes_seen(staged))
        return staged

    monkeypatch.setattr(pipeline, 'stage_active_assets', fake_stage)
    events = []
    kwargs.setdefault('quality', 'medium')
    summary = run_full_build('fake.exe', 'fake.pas', gids, tmp_path / 'out', workers=1, events=events.append, **kwargs)
    return summary, events


@pytest.mark.parametrize(
    'quality,views,planes',
    (('low', [], 1), ('medium', [], 2), ('high', ['Y', 'X'], 2), ('ultra', ['Y', 'X', 'D1', 'D2'], 4)),
)
def test_full_build_events_carry_what_the_panels_show(tmp_path, monkeypatch, quality, views, planes):
    summary, events = _full_build(tmp_path, monkeypatch, quality=quality)
    textures = max(1, len(views))
    assert [e['type'] for e in events] == ['models'] + ['texture', 'mesh'] * textures + ['model', 'totals']
    assert [e['view'] for e in events if e['type'] == 'texture'] == (views or ['Y'])
    models = events[0]
    assert models['quality'] == quality and models['views'] == views and models['textures_total'] == textures
    assert summary.quality == quality
    assert models['models'] == [
        {
            'model': SKIPPED_MODEL.lower(),
            'file': 'GSCrackedMudGrass01.nif',
            'path': SKIPPED_MODEL,
            'instances': 55,
            'skipped': True,
        },
        {
            'model': MODEL,
            'file': 'Synthetictuft01.nif',
            'path': r'Landscape\Grass\Synthetictuft01.nif',
            'instances': 1900,
            'skipped': False,
        },
    ]
    assert models['textures_total'] == summary.billboard_textures == sum(1 for e in events if e['type'] == 'texture')
    # Running totals in the page are placements x the card's own counts; they must land on the build's totals.
    placed = {m['model']: m['instances'] for m in models['models'] if not m['skipped']}
    cards = [e for e in events if e['type'] == 'model']
    totals = events[-1]
    assert (
        sum(placed[e['model']] * e['vertices_per_instance'] for e in cards)
        == totals['vertices']
        == summary.vertices
        == 1900 * 3 * planes
    )
    assert (
        sum(placed[e['model']] * e['triangles_per_instance'] for e in cards)
        == totals['triangles']
        == summary.triangles
        == 1900 * planes
    )
    meshes = [e for e in events if e['type'] == 'mesh']
    assert totals['triangle_meshes'] == sum(1 for e in meshes if e['vertices'] == 3) == len(meshes)
    assert totals['quad_meshes'] == sum(1 for e in meshes if e['vertices'] == 4) == 0
    assert totals['instances'] == summary.instances == 1900 and totals['skipped_instances'] == 55


def test_full_build_records_the_quality(tmp_path, monkeypatch):
    summary, events = _full_build(tmp_path, monkeypatch, quality='high')
    assert summary.quality == 'high' and events[0]['quality'] == 'high'
    saved = json.loads((tmp_path / 'out' / 'build_summary.json').read_text())
    analysis = json.loads((tmp_path / 'out' / 'billboard_analysis.json').read_text())
    assert saved['quality'] == 'high' and 'orthogonal_views' not in saved
    assert [(a['quality'], a['view_mode']) for a in analysis] == [('high', 'orthogonal')]


def test_full_build_without_a_listener_is_unchanged(tmp_path, monkeypatch):
    with_events, _ = _full_build(tmp_path / 'a', monkeypatch)

    def stage_silently(*_a, **_k):
        # (as the first build's staging: the inventory read too, with its Rust record)
        staging.inventory_gid_models(tmp_path / 'a' / 'gids')
        return _stage(tmp_path / 'b' / 'out' / '_staging')

    monkeypatch.setattr(pipeline, 'stage_active_assets', stage_silently)
    silent = run_full_build(
        'fake.exe', 'fake.pas', tmp_path / 'a' / 'gids', tmp_path / 'b' / 'out', workers=1, quality='medium'
    )
    a = json.loads((tmp_path / 'a' / 'out' / 'build_summary.json').read_text())
    b = json.loads((tmp_path / 'b' / 'out' / 'build_summary.json').read_text())
    for volatile in (
        'elapsed_seconds',
        'timings',
        'worker_selection',
        'billboard_worker_selection',
    ):  # timing and free-RAM telemetry
        a.pop(volatile)
        b.pop(volatile)
    for summary in (a, b):  # the Rust code's times too (its parts run in every render)
        for part in summary['rust']['parts'].values():
            part.pop('python_seconds', None)
            part.pop('rust_seconds', None)
    assert a == b and silent.vertices == with_events.vertices
    assert (tmp_path / 'a' / 'out' / '_generation' / 'FO4GrassLOD_Build.ba2').read_bytes() == (
        tmp_path / 'b' / 'out' / '_generation' / 'FO4GrassLOD_Build.ba2'
    ).read_bytes()


# -------------------------------------------------------------------------- CLI event lines


def test_cli_event_lines_are_ascii_json_and_never_interleave(capsys):
    cli._emit_json_event({'type': 'texture', 'file': 'gräs_трава.dds'})
    line = capsys.readouterr().out
    assert line.startswith(cli._EVENT_PREFIX) and line.endswith('\n') and line.isascii()
    assert json.loads(line[len(cli._EVENT_PREFIX) :]) == {'type': 'texture', 'file': 'gräs_трава.dds'}

    def burst(k):
        for i in range(200):
            cli._emit_json_event({'type': 'mesh', 'thread': k, 'i': i, 'pad': 'x' * 300})
            cli._emit_json_progress('billboards', 5.0, f'{k}/{i}')

    threads = [threading.Thread(target=burst, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 * 200 * 2
    for line in lines:
        prefix = cli._EVENT_PREFIX if line.startswith(cli._EVENT_PREFIX) else cli._PROGRESS_PREFIX
        assert line.startswith(prefix) and isinstance(json.loads(line[len(prefix) :]), dict)


# ----------------------------------------------------------------------------- WebUI server


def test_webui_routes_progress_events_and_log_lines(tmp_path):
    webui = _load_webui(tmp_path)
    assert webui.EVENT_PREFIX == cli._EVENT_PREFIX and webui.PROGRESS_PREFIX == cli._PROGRESS_PREFIX
    with webui.JOB.lock:
        webui.JOB.begin_job()
    webui._consume_line('Skip generation: mud')
    webui._consume_line(webui.PROGRESS_PREFIX + '{"phase":"billboards","percent":7.5,"message":"baking"}')
    webui._consume_line(webui.EVENT_PREFIX + '{"type":"models","models":[],"textures_total":0}')
    webui._consume_line(
        webui.EVENT_PREFIX + '{"type":"mesh","file":"fern01_a3f91c2e.dds","width":64,"height":32,"vertices":3}'
    )
    webui._consume_line(
        webui.EVENT_PREFIX + '{"type":"mesh","file":"grass02_7bc42d10.dds","width":64,"height":64,"vertices":4}'
    )
    webui._consume_line(
        'cut-off text ' + webui.EVENT_PREFIX + '{"type":"model","model":"a"}'
    )  # marker not at the line start
    webui._consume_line(webui.EVENT_PREFIX + 'not json')
    webui._consume_line(webui.EVENT_PREFIX + '[1,2]')
    snap = webui.JOB.snapshot()
    assert snap['progress'] == {'phase': 'billboards', 'percent': 7.5, 'message': 'baking'}
    assert [e['type'] for e in snap['events']] == ['models', 'mesh', 'mesh', 'model']
    assert snap['logs'] == [
        'Skip generation: mud',
        'fern01_a3f91c2e.dds | 64×32 | Triangle',
        'grass02_7bc42d10.dds | 64×64 | Quad',
        'cut-off text ',
        webui.EVENT_PREFIX + 'not json',
        webui.EVENT_PREFIX + '[1,2]',
    ]


def test_webui_status_sends_only_events_the_page_has_not_seen(tmp_path):
    webui = _load_webui(tmp_path)
    first_id = webui.JOB.job_id
    with webui.JOB.lock:
        webui.JOB.begin_job()
    job = webui.JOB.job_id
    assert job != first_id
    for i in range(5):
        webui.JOB.add_event({'type': 'model', 'model': f'm{i}'})
    snap = webui.JOB.snapshot(0, job)
    assert snap['job_id'] == job and snap['events_from'] == 0 and len(snap['events']) == 5
    snap = webui.JOB.snapshot(3, job)
    assert snap['events_from'] == 3 and [e['model'] for e in snap['events']] == ['m3', 'm4']
    assert webui.JOB.snapshot(5, job)['events'] == [] and webui.JOB.snapshot(5, job)['events_from'] == 5
    # A page showing another job, or holding an impossible position, starts over.
    for since, shown in ((3, first_id), (3, None), (99, job), (-1, job)):
        snap = webui.JOB.snapshot(since, shown)
        assert snap['events_from'] == 0 and len(snap['events']) == 5
    with webui.JOB.lock:
        webui.JOB.begin_job()
    assert (
        webui.JOB.job_id not in (job, first_id)
        and webui.JOB.snapshot(3, job)['events'] == []
        and webui.JOB.textures == {}
    )
    # Ids differ between two starts of the WebUI as well.
    assert _load_webui(tmp_path).JOB.job_id != first_id

    with _serve(webui) as base:
        webui.JOB.add_event({'type': 'model', 'model': 'x'})
        webui.JOB.add_event({'type': 'model', 'model': 'y'})
        now = webui.JOB.job_id
        _, _, body = _get(f'{base}/api/status?job={now}&since=1')
        got = json.loads(body)
        assert got['events_from'] == 1 and [e['model'] for e in got['events']] == ['y'] and got['state'] == 'idle'
        got = json.loads(_get(f'{base}/api/status?since=abc')[2])
        assert got['events_from'] == 0 and len(got['events']) == 2
        assert json.loads(_get(f'{base}/api/status')[2])['job_id'] == now


def test_webui_serves_only_textures_the_build_reported(tmp_path):
    webui = _load_webui(tmp_path)
    staged = _stage(tmp_path / 'stage')
    runtime = webui.OUTPUT_DIR / 'Runtime'
    with webui.JOB.lock:
        webui.JOB.begin_job()
    bake_runtime_textures(staged, tmp_path / 'stage', runtime, workers=1, quality='medium', events=webui.JOB.add_event)
    texture = next(e for e in webui.JOB.snapshot()['events'] if e['type'] == 'texture')
    dds_file = runtime / Path(*texture['texture'].split('\\'))
    secret = runtime / 'textures' / 'terrain' / 'commonwealth' / 'objects' / 'not_reported.dds'
    secret.write_bytes(dds_file.read_bytes())

    # Events that do not name a texture inside the runtime textures tree are dropped.
    for bad in (
        r'..\..\secret.dds',
        r'textures\..\..\x.dds',
        r'meshes\x.dds',
        r'textures\terrain\commonwealth\objects\x.png',
        r'textures\\x.dds',
        r'C:\Windows\x.dds',
        r'textures\a:b.dds',
        'x.dds',
        None,
        7,
    ):
        assert webui._runtime_texture_file(bad) is None
        webui.JOB.add_event({'type': 'texture', 'file': 'x.dds', 'texture': bad})
    webui.JOB.add_event(
        {'type': 'texture', 'file': 'other.dds', 'texture': r'textures\terrain\commonwealth\objects\not_reported.dds'}
    )  # name mismatch
    assert list(webui.JOB.textures) == [texture['file']]
    assert sum(1 for e in webui.JOB.snapshot()['events'] if e['type'] == 'texture') == 1

    with _serve(webui) as base:
        status, headers, body = _get(f"{base}/api/texture?job={webui.JOB.job_id}&file={texture['file']}")
        assert status == 200 and headers['Content-Type'] == 'image/png' and 'max-age' in headers['Cache-Control']
        with Image.open(io.BytesIO(body)) as png, Image.open(dds_file) as dds_image:
            assert png.mode == 'RGBA' and png.size == (texture['width'], texture['height'])
            assert np.array_equal(np.asarray(png), np.asarray(dds_image.convert('RGBA')))  # exactly the written texture
            assert np.asarray(png)[..., 3].max() == 255 and np.asarray(png)[0, :, 3].max() < 128
        for name in (
            'not_reported.dds',
            '../not_reported.dds',
            texture['file'][:-4] + '_n.dds',
            '',
            'nope.dds',
            '..%2F..%2Fwebui.py',
        ):
            with pytest.raises(urllib.error.HTTPError) as err:
                _get(f'{base}/api/texture?file={name}')
            assert err.value.code == 404
        # The page itself, with both panels, and unchanged caching for everything else.
        status, headers, page = _get(base + '/')
        html = page.decode('utf-8')
        assert headers['Cache-Control'] == 'no-store'
        for marker in (
            'id="previewPanel"',
            'id="statsPanel"',
            'id="tiles"',
            'id="nifList"',
            'id="totTriangles"',
            'id="totVertices"',
            'id="totQuads"',
            'id="totTris"',
            'id="startBtn"',
            'id="log"',
            '/api/texture?job=',
        ):
            assert _squash(marker) in _squash(html)
        # Preview tiles appear complete in their final slot; the obsolete rise/fade entrance path stays removed.
        for obsolete in (
            "rise=$('tiles')",
            'translateY(${rise}px)',
            'cubic-bezier(.2,.8,.2,1)',
            'instant:true',
            'k*90',
        ):
            assert _squash(obsolete) not in _squash(html)

    # A new job forgets the previous job's textures.
    with webui.JOB.lock:
        webui.JOB.begin_job()
    with pytest.raises(FileNotFoundError):
        webui._texture_png(texture['file'])


def _bc7_solid_block(r7, g7, b7, a7, p):
    """One BC7 mode 6 block whose two endpoints are the same colour (channel = 7 bits + shared p bit)."""
    bits = []

    def put(value, n):
        bits.extend((value >> i) & 1 for i in range(n))

    put(1 << 6, 7)
    for c in (r7, g7, b7, a7):
        put(c, 7)
        put(c, 7)
    put(p, 1)
    put(p, 1)
    put(0, 63)
    assert len(bits) == 128
    return bytes(sum(bits[i * 8 + j] << j for j in range(8)) for i in range(16))


def test_webui_previews_the_bc7_files_written_with_texconv(tmp_path, monkeypatch):
    """With texconv the diffuse is BC7 behind a DX10 header; the preview must decode that file too."""
    webui = _load_webui(tmp_path)
    block = _bc7_solid_block(100, 50, 25, 127, 1)

    def fake_encode(levels, fmt):
        assert fmt == 'bc7'
        return [block * (max(1, (lv.shape[1] + 3) // 4) * max(1, (lv.shape[0] + 3) // 4)) for lv in levels]

    monkeypatch.setattr(dds._texconv, 'encode_levels', fake_encode)
    # (a texture's distinct blocks and a probe level go to texconv in one run)
    monkeypatch.setattr(dds._texconv, 'encode_textures', lambda textures, fmt: [fake_encode(t, fmt) for t in textures])
    monkeypatch.setattr(dds._texconv, 'active', lambda: True)
    rel = r'textures\terrain\commonwealth\objects\bc7_sample.dds'
    path = webui.OUTPUT_DIR / 'Runtime' / Path(*rel.split('\\'))
    dds.write_dxt5_mipped(path, np.zeros((32, 64, 4), np.uint8))
    raw = path.read_bytes()
    assert (
        raw[84:88] == b'DX10'
        and int.from_bytes(raw[128:132], 'little') == 98
        and int.from_bytes(raw[28:32], 'little') == 7
    )
    with webui.JOB.lock:
        webui.JOB.begin_job()
    webui.JOB.add_event({'type': 'texture', 'file': 'bc7_sample.dds', 'texture': rel, 'width': 64, 'height': 32})
    with Image.open(io.BytesIO(webui._texture_png('bc7_sample.dds'))) as png:
        pixels = np.asarray(png.convert('RGBA'))
    assert pixels.shape == (32, 64, 4) and (pixels == (201, 101, 51, 255)).all()
