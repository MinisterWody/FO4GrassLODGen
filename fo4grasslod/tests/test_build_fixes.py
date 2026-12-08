"""Regression tests: texture names, cache reading, archives, tool paths, the environment check."""

import dataclasses
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import fo4grasslod.pipeline as pipeline
import fo4grasslod.staging as stmod
import fo4grasslod.workers as workers
from fo4grasslod.ba2 import extract_ba2_entry, scan_ba2
from fo4grasslod.gid import discover_gid_files, gid_worldspace
from fo4grasslod.materials import norm_asset
from fo4grasslod.nif_proxy import parse_proxy_nif
from fo4grasslod.pipeline import bake_runtime_textures, build_commonwealth
from fo4grasslod.xedit_stage import CopyResult

from test_pipeline_bake import MODEL, _stage, _write_gid, small_view_raster  # noqa: F401  (autouse fixture)
from plain_look import plain

GiB = 1024**3


def _write_gid_groups(path: Path, groups):
    """Grass-cache cell with one group per (model, count), identity placement matrices."""
    from fo4grasslod.gid import CACHE_BLOCK_CELLS, CELL_RE, CELL_SIZE

    cell_x, cell_y = map(int, CELL_RE.search(path.name).groups())
    rng = np.random.default_rng(7)
    data = struct.pack('<I', len(groups))
    for model, count in groups:
        blades = np.zeros((count, 16), np.float16)
        blades[:, 0] = rng.uniform(64, 4032, count) + (cell_x % CACHE_BLOCK_CELLS) * CELL_SIZE
        blades[:, 1] = rng.uniform(64, 4032, count) + (cell_y % CACHE_BLOCK_CELLS) * CELL_SIZE
        blades[:, 4] = blades[:, 9] = blades[:, 11] = 1.0
        name = model.encode('utf-8') + b'\0'
        data += struct.pack('<I', len(name)) + name
        data += struct.pack('<fI', 0.0, 0x1234) + bytes([0, 1, 0]) + struct.pack('<I', 1)
        data += struct.pack('<9I', 0, 0, 0, 0, 0, 0, 0, count, 16) + blades.astype('<f2').tobytes()
    path.write_bytes(data)


# --- 2.1: other worldspaces ---------------------------------------------------------


def test_gid_worldspace_names():
    assert gid_worldspace('Commonwealthx0016y0033.gid') == 'Commonwealth'
    assert gid_worldspace('DLC03FarHarborx-0002y0010.gid') == 'DLC03FarHarbor'
    assert gid_worldspace('NukaWorldx1y2.GID') == 'NukaWorld'
    assert gid_worldspace('readme.gid') is None


def test_only_commonwealth_cells_are_built(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='medium')
    gids = tmp_path / 'gids'
    (gids / 'sub').mkdir(parents=True)
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 300, seed=1)
    # Same cell coordinates in other worldspaces, one in a subfolder; plus a stray file.
    _write_gid(gids / 'DLC03FarHarborx0000y0000.gid', MODEL, 500, seed=2)
    _write_gid(gids / 'sub' / 'NukaWorldx0001y0000.gid', MODEL, 700, seed=3)
    (gids / 'notes.gid').write_bytes(b'')
    found = discover_gid_files(gids)
    assert [p.name for p in found.files] == ['Commonwealthx0000y0000.gid']
    assert found.other_worldspaces == (('DLC03FarHarbor', 1), ('NukaWorld', 1)) and found.unrecognised == 1
    assert 'DLC03FarHarbor (1 file)' in found.skipped_text()

    summary = build_commonwealth(gids, cards, tmp_path / 'gen', workers=1)
    assert summary.gid_cells == 1 and summary.instances == 300
    assert summary.skipped_worldspace_files == {'DLC03FarHarbor': 1, 'NukaWorld': 1}
    assert summary.skipped_unrecognised_gid_files == 1
    rows = [
        x
        for x in (tmp_path / 'gen' / 'FO4LODGen_Fallout4_Commonwealth_Options.txt').read_text().splitlines()
        if '\t' in x
    ]
    assert len(rows) == 1
    assert len(scan_ba2(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2')) == 1
    # The inventory the WebUI shows counts Commonwealth placements only.
    assert stmod.inventory_gid_models(gids)[MODEL.lower()][1] == 300


# --- 10.1: billboard workers and RAM -------------------------------------------------


def test_billboard_bake_keeps_in_flight_estimates_within_the_budget(tmp_path, monkeypatch):
    staged = _stage(tmp_path / 'stage')
    models = [f'landscape\\grass\\m{i:02d}.nif' for i in range(8)]
    staged.meshes = {m: staged.meshes[MODEL] for m in models}
    monkeypatch.setattr(workers.os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(workers, '_physical_memory_info_bytes', lambda: (16 * GiB, int(2.5 * GiB)))
    monkeypatch.setattr(pipeline, '_estimate_model_bytes', lambda m, *a: 1 * GiB)
    real = pipeline._render_tile
    lock = threading.Lock()
    state = {'now': 0, 'max': 0, 'renders': 0}

    def counted(*a):
        with lock:
            state['now'] += 1
            state['renders'] += 1
            state['max'] = max(state['max'], state['now'])
        time.sleep(0.05)
        try:
            return real(*a)
        finally:
            with lock:
                state['now'] -= 1

    monkeypatch.setattr(pipeline, '_render_tile', counted)
    info = {}
    look = plain(billboard_variants=2.0)
    cards, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers='auto',
        worker_ram_reserve=0.0,
        worker_info=info,
        quality='high',
        visual=look,
    )
    assert sorted(cards) == models
    # 2.5 GiB of budget and 1 GiB per render: two renders at a time, of 8 x 2 views x 2 variations.
    assert info['selection']['chosen'] == 2 and state['max'] == 2 and state['renders'] == 32


# --- 2.2 / 4.1: unusable models are left out, the build goes on ----------------------


def test_bake_failure_leaves_one_model_out(tmp_path, monkeypatch):
    staged = _stage(tmp_path / 'stage')
    real = pipeline._bake_billboard_model
    bad = r'landscape\grass\broken01.nif'
    staged.meshes[bad] = staged.meshes[MODEL]

    def flaky(model, *a, **k):
        if model == bad:
            raise ValueError('cannot render')
        return real(model, *a, **k)

    real_render = pipeline._render_tile

    def flaky_render(job, *a):
        if job.model == bad:
            raise ValueError('cannot render')
        return real_render(job, *a)

    monkeypatch.setattr(pipeline, '_bake_billboard_model', flaky)  # one worker
    monkeypatch.setattr(pipeline, '_render_tile', flaky_render)  # several
    events = []
    for n in (1, 2):
        failed = {}
        cards, _ = bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            tmp_path / f'rt{n}',
            workers=n,
            quality='medium',
            failed=failed,
            events=events.append,
        )
        assert set(cards) == {MODEL}
        assert failed == {bad: 'billboard bake failed: ValueError: cannot render'}
    assert any(e['type'] == 'excluded' and e['model'] == bad for e in events)
    # Without ``failed`` the error still propagates (direct callers, tests).
    for n in (1, 2):
        with pytest.raises(ValueError):
            bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / f'rt3{n}', workers=n, quality='medium')


def test_staging_leaves_out_models_it_cannot_use(tmp_path, monkeypatch):
    good, missing, broken = r'landscape\grass\good.nif', r'landscape\grass\missing.nif', r'landscape\grass\broken.nif'
    nomat, notex = r'landscape\grass\nomat.nif', r'landscape\grass\notex.nif'
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid_groups(
        gids / 'Commonwealthx0000y0000.gid', [(good, 100), (missing, 10), (broken, 20), (nomat, 30), (notex, 40)]
    )
    base = _stage(tmp_path / 'src').meshes[MODEL]
    mesh_for = {
        n: dataclasses.replace(base, material_path=f'materials\\fake\\{n}.bgsm') for n in ('good', 'nomat', 'notex')
    }

    def fake_read(path):
        stem = Path(path).stem
        if stem == 'broken':
            raise ValueError('no supported grass geometry')
        return mesh_for[stem]

    record = _stage(tmp_path / 'src2').resolved_materials[r'materials\fake\tuft.bgsm']

    def fake_parse(data, res):
        return SimpleNamespace(
            record=dataclasses.replace(
                record, resource=res, diffuse=(r'textures\fake\gone_d.dds' if 'notex' in res else record.diffuse)
            )
        )

    resources = {
        norm_asset(r'meshes\landscape\grass\good.nif'),
        norm_asset(r'meshes\landscape\grass\broken.nif'),
        norm_asset(r'meshes\landscape\grass\nomat.nif'),
        norm_asset(r'meshes\landscape\grass\notex.nif'),
        norm_asset(r'materials\fake\good.bgsm'),
        norm_asset(r'materials\fake\notex.bgsm'),
        norm_asset(record.diffuse),
        norm_asset(record.normal),
        norm_asset(record.specular),
    }

    class FakeSession:
        def __init__(self, _exe, _script, stage):
            self.stage = Path(stage)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def start(self):
            pass

        def copy(self, requested, *, allow_missing=False):
            copied, miss = [], []
            for q in requested:
                k = norm_asset(q)
                if k not in resources:
                    miss.append(k)
                    continue
                p = self.stage / Path(*k.split('\\'))
                p.parent.mkdir(parents=True, exist_ok=True)
                src = tmp_path / 'src' / Path(*k.split('\\'))
                p.write_bytes(src.read_bytes() if src.exists() else b'x')
                copied.append(k)
            if miss and not allow_missing:
                raise FileNotFoundError(miss)
            return CopyResult(tuple(copied), tuple(miss))

    monkeypatch.setattr(stmod, 'open_copy_session', FakeSession)
    monkeypatch.setattr(stmod, 'read_source_mesh', fake_read)
    monkeypatch.setattr(stmod, 'parse_material_bytes', fake_parse)

    stage = tmp_path / 'stage'
    staged = stmod.stage_active_assets('fake.exe', 'fake.pas', gids, stage)
    assert sorted(staged.meshes) == [good]
    assert sorted(staged.excluded) == sorted([missing, broken, nomat, notex])
    assert 'mesh not found' in staged.excluded[missing]
    assert 'unsupported mesh: no supported grass geometry' == staged.excluded[broken]
    assert 'material not found' in staged.excluded[nomat]
    assert 'diffuse texture not found' in staged.excluded[notex]

    cards, _ = bake_runtime_textures(staged, stage, tmp_path / 'rt', workers=1, quality='medium')
    summary = build_commonwealth(gids, cards, tmp_path / 'gen', workers=1, excluded=staged.excluded)
    assert summary.instances == 100 and summary.excluded_instances == 100 and summary.skipped_instances == 0
    assert summary.excluded_models == staged.excluded
    ba2 = tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2'
    parsed = parse_proxy_nif(extract_ba2_entry(ba2, scan_ba2(ba2)[0]))
    assert sum(len(s.vertices) for s in parsed.shapes) == 100 * cards[good].vertices_per_instance


# --- 12.1: the WebUI answers only its own page ------------------------------------------


def _webui_server(tmp_path):
    import contextlib
    import importlib.util
    from http.server import ThreadingHTTPServer

    spec = importlib.util.spec_from_file_location(
        'fo4grasslod_webui_fixes', Path(__file__).resolve().parents[2] / 'webui.py'
    )
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    webui.OUTPUT_DIR = tmp_path / 'Output'
    webui.SETTINGS_FILE = tmp_path / 'webui_settings.json'

    @contextlib.contextmanager
    def serve():
        server = ThreadingHTTPServer(('127.0.0.1', 0), webui.Handler)
        t = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        t.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=5)

    return webui, serve


def _request(port, method, path, headers=None, body=None):
    import http.client

    c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    h = {'Host': f'127.0.0.1:{port}'}
    h.update(headers or {})
    c.request(method, path, body=body, headers={k: v for k, v in h.items() if v is not None})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_webui_answers_cannot_be_framed(tmp_path):
    """Every answer forbids other sites to show it in a frame, and type sniffing.
    The server sets SO_REUSEADDR as socket.create_server does: not on Windows."""
    import http.client
    import os

    webui, serve = _webui_server(tmp_path)
    with serve() as port:
        for path, status in (('/', 200), ('/api/settings', 200), ('/no-such-page', 404)):
            c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            c.request('GET', path, headers={'Host': f'127.0.0.1:{port}'})
            r = c.getresponse()
            r.read()
            c.close()
            assert r.status == status, path
            assert r.getheader('X-Frame-Options') == 'DENY', path
            assert r.getheader('Content-Security-Policy') == "frame-ancestors 'none'", path
            assert r.getheader('X-Content-Type-Options') == 'nosniff', path
    assert webui._Server.allow_reuse_address is (os.name != 'nt')


def test_game_textures_are_read_only_as_dds(tmp_path):
    """A mod's texture goes to Pillow's DDS decoder only: another image format under
    a .dds name fails as unreadable instead of reaching that format's decoder."""
    from PIL import Image, UnidentifiedImageError

    from fo4grasslod import billboard

    good, fake = tmp_path / 'good.dds', tmp_path / 'fake.dds'
    Image.new('RGBA', (8, 4), (10, 20, 30, 255)).save(good, format='DDS', pixel_format='DXT5')
    Image.new('RGBA', (8, 4), (10, 20, 30, 255)).save(fake, format='PNG')
    assert billboard._load_texture(good, 'RGBA').shape == (4, 8, 4)
    with pytest.raises(UnidentifiedImageError):
        billboard._load_texture(fake, 'RGBA')


def test_webui_refuses_requests_from_other_sites(tmp_path):
    webui, serve = _webui_server(tmp_path)
    with serve() as port:
        own = f'http://127.0.0.1:{port}'
        ok = {'Content-Type': 'application/json', 'X-FO4GrassLOD-Token': webui.API_TOKEN, 'Origin': own}
        # The page itself, its settings and a token-carrying POST work.
        status, html = _request(port, 'GET', '/')
        assert status == 200 and webui.API_TOKEN.encode() in html
        assert _request(port, 'GET', '/api/settings')[0] == 200
        assert _request(port, 'GET', '/api/settings', {'Host': f'localhost:{port}'})[0] == 200
        assert _request(port, 'POST', '/api/stop', ok, b'{}')[0] == 200
        # DNS rebinding: a foreign Host name.
        assert _request(port, 'GET', '/api/settings', {'Host': f'evil.example:{port}'})[0] == 403
        assert _request(port, 'GET', '/', {'Host': f'evil.example:{port}'})[0] == 403
        # Cross-site form/fetch posts: other Origin, text/plain, or no token.
        assert _request(port, 'POST', '/api/stop', {**ok, 'Origin': 'http://evil.example'}, b'{}')[0] == 403
        assert _request(port, 'POST', '/api/stop', {**ok, 'Content-Type': 'text/plain'}, b'{}')[0] == 403
        assert _request(port, 'POST', '/api/stop', {**ok, 'X-FO4GrassLOD-Token': None}, b'{}')[0] == 403
        assert _request(port, 'POST', '/api/start', {**ok, 'X-FO4GrassLOD-Token': 'guess'}, b'{}')[0] == 403


# --- 9.1-9.3: BA2 records -----------------------------------------------------------


def test_ba2_records_follow_the_format(tmp_path):
    from fo4grasslod.ba2 import ba2_hash, pack_record
    from reference_ba2 import read_ba2
    from test_core import Entry, write_ba2

    # Published Fallout 4 hashes (ba2 crate test vectors): file stem and directory, lower case.
    assert ba2_hash('roundrock2_dirt') == 0x1E47A158 and ba2_hash('meshes\\debris') == 0xF55EC6BA
    assert ba2_hash('beachgrass01') == 0xB023CE22 and ba2_hash('materials\\landscape\\grass') == 0x941D851F
    rec = struct.unpack('<I4sIIQIII', pack_record('Meshes\\debris\\roundrock2_dirt.nif', 1000, 77))
    assert rec == (0x1E47A158, b'nif\0', 0xF55EC6BA, 0x00100100, 1000, 0, 77, 0xBAADF00D)

    src = tmp_path / 'a.nif'
    src.write_bytes(b'abc')
    ba2 = tmp_path / 'x.ba2'
    write_ba2(ba2, [Entry('meshes\\a.nif', str(src))])
    assert read_ba2(ba2) == {'meshes\\a.nif': b'abc'}
    # A packed size is a compressed entry, which the tool never writes: refused.
    raw = bytearray(ba2.read_bytes())
    for packed in (3, 2):
        struct.pack_into('<I', raw, 24 + 24, packed)
        bad = tmp_path / f'packed{packed}.ba2'
        bad.write_bytes(bytes(raw))
        with pytest.raises(ValueError):
            scan_ba2(bad)
        with pytest.raises(ValueError):
            read_ba2(bad)


def test_build_ba2_records_carry_hashes(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='medium')
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0003y0002.gid', MODEL, 50, seed=1)
    build_commonwealth(gids, cards, tmp_path / 'gen', workers=1)
    from fo4grasslod.ba2 import pack_record

    raw = (tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2').read_bytes()
    (entry,) = scan_ba2(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2')
    assert raw[24:60] == pack_record(entry.name, entry.offset, entry.size)


# --- 1.1 / 1.2: saved tool choices and the environment check --------------------------


def test_saved_tool_choices_survive_settings_load(tmp_path):
    from fo4grasslod.tool_paths import discover_tool_paths

    tools = tmp_path / 'tools'
    tools.mkdir()
    renamed = tools / 'FO4Edit-4.1.5f.exe'
    renamed.write_bytes(b'x')
    only32 = tools / 'xLODGen.exe'
    only32.write_bytes(b'x')  # no 64-bit sibling
    tex = tools / 'texconv_custom.exe'
    tex.write_bytes(b'x')
    found = discover_tool_paths(
        tmp_path / 'app', {'fo4edit': str(renamed), 'xlodgen': str(only32), 'texconv': str(tex)}
    )
    assert Path(found['fo4edit']) == renamed.resolve()
    assert Path(found['xlodgen']) == only32.resolve()
    assert Path(found['texconv']) == tex.resolve()
    # A saved path that no longer exists is dropped; non-.exe files are never kept.
    (tools / 'notes.txt').write_text('x')
    found = discover_tool_paths(
        tmp_path / 'app', {'fo4edit': str(tools / 'gone.exe'), 'xlodgen': str(tools / 'notes.txt')}
    )
    assert 'fo4edit' not in found and 'xlodgen' not in found


def test_environment_check_requires_pillow_12(monkeypatch):
    import PIL
    from fo4grasslod import envcheck

    assert envcheck.problems() == [] and envcheck.main([]) == 0
    monkeypatch.setattr(PIL, '__version__', '11.1.0')
    assert envcheck.problems() == ['Pillow 11.1.0 is older than 12.0'] and envcheck.main([]) == 1


def test_start_bat_installs_the_tested_versions():
    """START.bat: the first install and the wgpu install use Documents/constraints.txt
    (an existing environment is left as it is)."""
    root = Path(__file__).resolve().parents[2]
    bat = (root / 'START.bat').read_text(encoding='ascii')
    if not (root / 'Documents' / 'constraints.txt').is_file():
        pytest.skip('no Documents folder here')
    assert '-r "Documents\\requirements.txt" -c "Documents\\constraints.txt"' in bat
    assert 'pip install wgpu -c "Documents\\constraints.txt"' in bat and '"wgpu>=' not in bat
    assert 'envcheck --pins' not in bat
    pins = (root / 'Documents' / 'constraints.txt').read_text(encoding='utf-8')
    for line in (
        'numpy==2.5.5; python_version >= "3.12"',
        'numpy==2.4.6; python_version < "3.12"',
        'Pillow==13.0.0',
        'wgpu==0.33.0',
    ):
        assert line in pins.splitlines()


# --- 11.1 / 11.4 / 11.5: xLODGen handoff ---------------------------------------------


def test_installed_options_can_be_removed_and_foreign_files_are_kept(tmp_path):
    from fo4grasslod.lodgen import OPTIONS_NAME, write_options
    from fo4grasslod.gid import CellRef
    from fo4grasslod.postbuild import install_xlodgen_options, remove_xlodgen_options

    exe = tmp_path / 'xLODGen' / 'xLODGenx64.exe'
    exe.parent.mkdir()
    exe.write_bytes(b'x')
    assert remove_xlodgen_options(exe) == []  # nothing installed yet
    opts = tmp_path / 'gen' / OPTIONS_NAME
    write_options(opts, tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2', [CellRef('Commonwealthx0y0.gid', 0, 0)])
    installed = install_xlodgen_options(exe, opts)
    assert remove_xlodgen_options(exe) == [installed] and not installed.exists()
    installed.write_text('something the user wrote\n', encoding='utf-8')
    with pytest.raises(ValueError):
        remove_xlodgen_options(exe)
    assert installed.exists()
    installed.unlink()
    # With Light wrap the file has a PassThruMeshMask line after Resource=: still ours.
    write_options(
        opts, tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2', [CellRef('Commonwealthx0y0.gid', 0, 0)], passthru=True
    )
    assert opts.read_text(encoding='utf-8').splitlines()[1].startswith('PassThruMeshMask=')
    installed = install_xlodgen_options(exe, opts)
    assert remove_xlodgen_options(exe) == [installed] and not installed.exists()


def test_options_file_reaches_lodgen_in_the_ansi_code_page(tmp_path, monkeypatch):
    """The options file is written in the ANSI code page, as xEdit reads it and passes
    it on to LODGen; cp1250 (Polish Windows) stands in for 'mbcs' here. An ASCII path gives the
    same bytes as before."""
    from fo4grasslod import lodgen
    from fo4grasslod.gid import CellRef

    def lodgen_reads(raw: bytes) -> str:
        # xEdit: LoadFromFile (no BOM: ANSI), SaveToFile into LODGen.txt (ANSI); LODGen: Encoding.Default
        return raw.decode('cp1250', errors='replace').split('\n', 1)[0].removeprefix('Resource=')

    cells = [CellRef('Commonwealthx0y0.gid', 0, 0)]
    plain = tmp_path / 'Output' / 'FO4GrassLOD_Build.ba2'
    lodgen.write_options(tmp_path / 'a.txt', plain, cells)
    raw = (tmp_path / 'a.txt').read_bytes()
    assert raw.startswith(f'Resource={plain.resolve()}\n'.encode()) and raw.isascii()
    monkeypatch.setattr(lodgen, 'OPTIONS_ENCODING', 'cp1250')
    lodgen.write_options(tmp_path / 'b.txt', plain, cells)
    assert (tmp_path / 'b.txt').read_bytes() == raw
    polish = tmp_path / 'Gry' / 'Łódź' / 'FO4GrassLOD_Build.ba2'
    lodgen.write_options(tmp_path / 'c.txt', polish, cells)
    assert lodgen_reads((tmp_path / 'c.txt').read_bytes()) == str(polish.resolve())


def _run_cli_with_xlodgen(monkeypatch, tmp_path, *, make_options):
    import fo4grasslod.cli as cli
    from fo4grasslod.lodgen import OPTIONS_NAME

    class Summary:
        gid_cells = instances = proxy_shapes = billboard_textures = build_ba2_bytes = 0
        elapsed_seconds = 0.0
        worker_selection = None
        excluded_models = {}
        excluded_instances = 0

    out = tmp_path / 'out'

    def fake_build(*_a, **_kw):
        if make_options:
            p = out / '_generation' / OPTIONS_NAME
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('Resource=x\n', encoding='utf-8')
        return Summary()

    monkeypatch.setattr(cli, 'run_full_build', fake_build)
    monkeypatch.setattr(cli, 'launch_xlodgen', lambda exe, rt: SimpleNamespace(pid=4242))
    exe = tmp_path / 'xLODGen' / 'xLODGenx64.exe'
    exe.parent.mkdir(exist_ok=True)
    exe.write_bytes(b'x')
    gids = tmp_path / 'gids'
    gids.mkdir(exist_ok=True)
    (gids / 'Commonwealthx0000y0000.gid').touch()
    return cli.main(
        [
            '--fo4edit',
            str(tmp_path / 'FO4Edit64.exe'),
            '--gids',
            str(gids),
            '--output',
            str(out),
            '--xlodgen',
            str(exe),
            '--progress-json',
        ]
    )


def test_xlodgen_handoff_failure_does_not_fail_the_build(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('FO4GRASSLOD_SKIP_GENERATION', '[]')
    assert _run_cli_with_xlodgen(monkeypatch, tmp_path, make_options=False) == 0
    out = capsys.readouterr().out
    assert 'WARNING: the build is complete, but the xLODGen handoff failed' in out
    assert 'xLODGen handoff failed (see log)' in out.splitlines()[-1]
    assert _run_cli_with_xlodgen(monkeypatch, tmp_path, make_options=True) == 0
    out = capsys.readouterr().out
    assert 'launched PID 4242' in out and 'finish generation in the xLODGen window' in out.splitlines()[-1]
