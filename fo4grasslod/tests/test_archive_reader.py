"""Culling reads the collision meshes straight from the archives, picking the file xEdit
would copy, and checks a sample against xEdit's own copies before it does; the culling's plugin
read runs in a helper process. The culled cache is the same as with xEdit's copies, byte for
byte. The version is in build_summary.json, on the log's first line and in the page."""

from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import archives as A
from fo4grasslod import grassgen as G
from fo4grasslod import grasscull as gc
from fo4grasslod import staging
from fo4grasslod.materials import norm_asset, staged_path
from fo4grasslod.xedit_stage import CopyResult, parse_copy_result

import test_grasscull as TC


# ------------------------------------------------------------------ archives written here
def ba2(path: Path, files, *, version=1, compress=True, typ=b'GNRL', table=True) -> str:
    """A Fallout 4 archive as Archive2 writes it (written here independently of ``archives``)."""
    names = [n.encode('latin-1') for n, _d in files]
    blobs = [zlib.compress(d) if compress else d for _n, d in files]
    head_size = 24
    rec_size = 36 if typ == GNRL else 48  # (a texture record with one chunk)
    data_at = head_size + rec_size * len(files)
    recs, data = b'', b''
    for (_n, d), b in zip(files, blobs):
        if typ == GNRL:
            recs += struct.pack(
                '<I4sIBBHqIII',
                0,
                b'nif\0',
                0,
                0,
                1,
                16,
                data_at + len(data),
                len(b) if compress else 0,
                len(d),
                0xBAADF00D,
            )
        else:
            recs += struct.pack('<I4sIBBHHHBBBB', 0, b'dds\0', 0, 0, 1, 24, 4, 4, 1, 0x47, 0, 0)
            recs += struct.pack('<qIIHHI', data_at + len(data), len(b) if compress else 0, len(d), 0, 0, 0xBAADF00D)
        data += b
    name_table = b''.join(struct.pack('<H', len(n)) + n for n in names)
    at = head_size + len(recs) + len(data)
    path.write_bytes(
        struct.pack('<4sI4sIq', b'BTDX', version, typ, len(files), at if table else 0) + recs + data + name_table
    )
    return str(path)


GNRL = b'GNRL'


class XEdit:
    """Copies a resource from the last container that has it, the slow way xEdit does: every
    entry of every archive compared in turn (written independently of ``archives``)."""

    def __init__(self, stage: Path, containers, tamper=None):
        self.stage, self.containers, self.calls = stage, list(containers), []
        self.tamper = tamper or {}

    @staticmethod
    def _entries(path):
        raw = Path(path).read_bytes()
        _m, _v, typ, count, table = struct.unpack_from('<4sI4sIq', raw, 0)
        recs = [struct.unpack_from('<I4sIBBHqIII', raw, 24 + 36 * i) for i in range(count)] if typ == GNRL else []
        pos = table
        for i in range(count):
            (n,) = struct.unpack_from('<H', raw, pos)
            name = raw[pos + 2 : pos + 2 + n].decode('latin-1')
            pos += 2 + n
            if typ != GNRL:
                yield name, None
                continue
            off, packed, size = recs[i][6], recs[i][7], recs[i][8]
            blob = raw[off : off + (packed or size)]
            yield name, (zlib.decompress(blob) if packed else blob)

    def _find(self, res):
        for c in reversed(self.containers):
            if c.endswith(('/', '\\')):
                p = os.path.join(c, *res.split('\\'))
                if os.path.isfile(p):
                    return Path(p).read_bytes()
                continue
            if not os.path.isfile(c):  # (one xEdit sees and this test does not)
                continue
            for name, data in self._entries(c):
                if name.replace('/', '\\').lower() == res:
                    return data
        return None

    def copy(self, resources, allow_missing=False):
        resources = sorted({norm_asset(r) for r in resources})
        self.calls.append(resources)
        copied, missing = [], []
        for res in resources:
            data = self._find(res)
            if data is None:
                missing.append(res)
                continue
            data = self.tamper.get(res, data)
            p = staged_path(self.stage, res)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            copied.append(res)
        return CopyResult(tuple(copied), tuple(missing))


# ------------------------------------------------------------------ the archive reader
def test_names_entries_and_bytes_of_a_general_archive(tmp_path):
    files = [
        ('Meshes/Test/Box.NIF', b'box' * 300),
        ('meshes\\test\\box.nif', b'second entry of the same name'),  # the first one counts
        ('meshes\\test\\plain.nif', bytes(range(256)) * 7),
        ('meshes\\test\\notes.txt', b'not a mesh'),
    ]
    for version in (1, 7, 8):
        for compress in (True, False):
            p = ba2(tmp_path / f'a{version}{compress}.ba2', files, version=version, compress=compress)
            got = A.read_archive(p)
            assert got.kind == 'gnrl'
            assert sorted(got.names) == [b'meshes\\test\\box.nif', b'meshes\\test\\plain.nif']
            assert got.names[b'meshes\\test\\box.nif'] == 0
            with open(p, 'rb') as f:
                for key, i in got.names.items():
                    r = got.records[i]
                    assert A.unpack(f, int(r['offset']), int(r['packed']), int(r['size'])) == files[i][1], key


def test_containers_python_cannot_read_like_xedit(tmp_path):
    good = ba2(tmp_path / 'good.ba2', [('meshes\\a.nif', b'a')])
    bsa = tmp_path / 'old.bsa'
    bsa.write_bytes(b'BSA\0' + bytes(60))
    starfield = ba2(tmp_path / 'sf.ba2', [('meshes\\a.nif', b'a')], version=3)
    cut = tmp_path / 'cut.ba2'
    cut.write_bytes(Path(good).read_bytes()[:-3])
    for name, why in (
        (str(bsa), 'not a Fallout 4 archive'),
        (starfield, 'archive version 3'),
        (str(tmp_path / 'gone.ba2'), 'cannot be read here'),
        (str(cut), 'name table cut short'),
        (str(tmp_path / 'NoData') + '/', 'folder not visible'),
    ):
        index = A.index_archives([good, name])
        assert not index.usable and why in index.reason(), name
    # no name table: xEdit names the entries by their hashes, which no mesh path matches
    blind = ba2(tmp_path / 'blind.ba2', [('meshes\\a.nif', b'a')], table=False)
    index = A.index_archives([blind])
    assert index.usable and A.resolve(index, ['meshes\\a.nif']).kind.tolist() == [A.MISSING]


def test_the_winner_is_the_last_container_that_has_it(tmp_path):
    data = tmp_path / 'Data'
    (data / 'meshes').mkdir(parents=True)
    (data / 'meshes' / 'loose.nif').write_bytes(b'loose')
    (data / 'meshes' / 'under.nif').write_bytes(b'loose under an archive')
    first = ba2(tmp_path / 'First.ba2', [('meshes\\both.nif', b'first'), ('meshes\\loose.nif', b'archived')])
    second = ba2(tmp_path / 'Second.ba2', [('MESHES/Both.nif', b'second'), ('meshes\\under.nif', b'archive wins')])
    tex = ba2(tmp_path / 'Tex.ba2', [('meshes\\odd.nif', b'')], typ=DX10)
    folder = str(data) + '/'
    # the Data folder between the archives: the archive after it beats its loose files
    index = A.index_archives([first, folder, second, tex])
    want = [
        'meshes\\both.nif',
        'meshes\\loose.nif',
        'meshes\\under.nif',
        'meshes\\odd.nif',
        'meshes\\gone.nif',
        'meshes\\é.nif',
    ]
    src = A.resolve(index, want)
    # (a texture archive's entry is read too, as the DDS file xEdit builds)
    assert src.kind.tolist() == [A.FROM_ARCHIVE, A.LOOSE, A.FROM_ARCHIVE, A.FROM_ARCHIVE, A.MISSING, A.THROUGH_XEDIT]
    assert src.container.tolist()[:4] == [2, 1, 2, 3]
    assert src.overridden.tolist()[:3] == [True, True, False]
    assert src.why == {5: 'name is not ASCII'}
    reader = A.Reader(src)
    got = [reader.read(i) for i in range(5)]
    assert got[:3] + got[4:] == [b'second', b'loose', b'archive wins', None] and got[3][:4] == b'DDS '
    reader.close()
    stage = tmp_path / 'stage'
    x = XEdit(stage, [first, folder, second])
    x.copy(want[:3])
    assert [staged_path(stage, r).read_bytes() for r in want[:3]] == [b'second', b'loose', b'archive wins']
    # with the Data folder last (as xEdit lists it), loose files win
    src = A.resolve(A.index_archives([first, second, folder]), want[:3])
    assert src.kind.tolist() == [A.FROM_ARCHIVE, A.LOOSE, A.LOOSE]


DX10 = b'DX10'


def test_entries_unpack_as_xedit_unpacks_them(tmp_path):
    p = tmp_path / 'x.bin'
    body = b'grass ' * 1000
    z = zlib.compress(body)
    p.write_bytes(b'HEAD' + z + b'trailing bytes')
    with open(p, 'rb') as f:
        end = 4 + len(z)
        assert A.unpack(f, 4, len(z), len(body)) == body
        # input after the stream is ignored
        assert A.unpack(f, 4, len(z) + 14, len(body)) == body
        # a shorter result keeps the zeros of the buffer
        assert A.unpack(f, 4, len(z), len(body) + 5) == body + bytes(5)
        # more than the size, a cut stream, past the end of the file, beyond the expansion limit
        assert A.unpack(f, 4, len(z), len(body) - 1) is None
        assert A.unpack(f, 4, len(z) - 9, len(body)) is None
        assert A.unpack(f, 4, end + 100, len(body)) is None
        assert A.unpack(f, 4, 2, 2 * A.MAX_EXPANSION + 1) is None
        # stored as is
        assert A.unpack(f, 0, 0, 4) == b'HEAD'


def test_container_lines_from_xedit(tmp_path):
    script = (Path(staging.__file__).parent / 'data' / 'FO4GrassLOD_Copy.pas').read_text(encoding='utf-8')
    assert 'ResourceContainerList(containers)' in script and "'CONTAINER=' + containers[k]" in script
    r = tmp_path / 'r.txt'
    r.write_text(
        'COPIED=meshes\\a.nif\nDATAPATH=C:\\Game\\Data\\\nPLUGIN=Fallout4.esm\n'
        'CONTAINER=C:\\Game\\Data\\Fallout4 - Meshes.ba2\nCONTAINER=C:\\Game\\Data\\\nEND=1\n',
        encoding='utf-8-sig',
    )
    got = parse_copy_result(r)
    assert got.containers == ('C:\\Game\\Data\\Fallout4 - Meshes.ba2', 'C:\\Game\\Data\\')
    assert [A.is_folder(c) for c in got.containers] == [False, True]
    assert got.plugins == ('Fallout4.esm',) and got.copied == ('meshes\\a.nif',)


# ------------------------------------------------------------------ culling from the archives
MODELS = {
    0x901: 'Test\\Box.nif',  # in two archives: the second wins
    0x902: 'Test\\Rock.nif',  # archived, and loose in Data: the loose file wins
    0x903: 'Test\\Plain.nif',  # stored without compression
    0x904: 'Test\\Gone.nif',  # nowhere
    0x905: 'Test\\Wall.nif',  # spelled in capitals in its archive
}


def _plugin(refs: bytes) -> bytes:
    body = TC.tes4()
    body += TC.group(
        b'GRAS',
        0,
        TC.record(
            b'GRAS',
            TC.GRASS,
            TC.sub(b'OBND', struct.pack('<6h', -20, -10, 0, 20, 10, 30))
            + TC.sub(b'MODL', b'Landscape\\Grass\\TestGrass.nif\0'),
        ),
    )
    body += TC.group(b'STAT', 0, b''.join(TC.stat(f, m, (-200, -200, 0, 200, 200, 120)) for f, m in MODELS.items()))
    world = TC.record(b'WRLD', TC.WORLD, TC.sub(b'EDID', b'Commonwealth\0'))
    cell = TC.record(b'CELL', 0x11, TC.sub(b'XCLC', struct.pack('<iiI', 0, 0, 0)))
    children = TC.group(0, 4, TC.group(0, 5, cell + TC.group(0x11, 6, TC.group(0x11, 9, refs))))
    return body + TC.group(b'WRLD', 0, world + TC.group(TC.WORLD, 1, children))


def _world(tmp_path):
    data = tmp_path / 'Data'
    (data / 'meshes' / 'test').mkdir(parents=True)
    refs = b''
    k = 0
    for f in MODELS:
        for cx in (0, 1):
            k += 1
            refs += TC.refr(
                0x1000 + k, f, (cx * 4096 + 600 + 700 * (f - 0x901), 900 + 500 * (f - 0x901), 0), (0, 0, 0.3 * k)
            )
    (data / 'Test.esm').write_bytes(_plugin(refs))
    box = lambda h: TC.box_nif(half=(h, h / 2, 40.0), centre=(0.0, 0.0, 40.0))  # noqa: E731
    one = ba2(
        tmp_path / 'One.ba2',
        [
            ('meshes\\test\\box.nif', box(60)),
            ('meshes\\test\\rock.nif', box(90)),
            ('MESHES\\TEST\\WALL.NIF', box(150)),
        ],
    )
    two = ba2(tmp_path / 'Two.ba2', [('meshes/test/box.nif', box(130))], version=8)
    flat = ba2(tmp_path / 'Flat.ba2', [('meshes\\test\\plain.nif', box(75))], compress=False)
    (data / 'meshes' / 'test' / 'rock.nif').write_bytes(box(45))
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    TC.lattice_cache(gids, 1, 0)
    containers = (one, two, flat, str(data) + '/')
    return data, gids, containers


def _run(tmp_path, name, data, gids, containers, *, listed=True, tamper=None, workers=1, monkeypatch=None):
    stage = tmp_path / name
    order = staging._LoadOrder(
        ['Test.esm'], {'test.esm': str(data / 'Test.esm')}, data, containers=tuple(containers) if listed else ()
    )
    x = XEdit(stage, containers, tamper)
    request = staging.CullRequest(workers=workers, report_dir=str(stage / 'reports'))
    prep = staging._CullPrep(order, request, stage)
    prep.prefetch(x, None)
    marks: dict = {}
    out, report = staging.cull_grass_cache(x, stage, gids, request, order, timings=marks, prep=prep)
    return out, report, x, marks


def _plain(report):
    # (how the meshes were read and decoded, not what they cull: models_decoded counts those the
    # collision store decoded, which the meshes xEdit copies alongside are not)
    return {
        k: v for k, v in report.items() if k not in ('seconds', 'phases', 'output', 'mesh_reader', 'models_decoded')
    }


@pytest.fixture
def cells(monkeypatch):
    monkeypatch.setattr(G, 'grass_cells', lambda _state: [(0, 0, 0.0, None), (1, 0, 0.0, None)])


@pytest.mark.parametrize('workers', [1, 2])
def test_culling_from_the_archives_is_culling_from_xedits_copies(tmp_path, cells, monkeypatch, workers):
    data, gids, containers = _world(tmp_path)
    out1, rep1, x1, _ = _run(tmp_path, 'xedit', data, gids, containers, listed=False, workers=workers)
    # only one mesh checked: the others come from the archives alone
    for name in ('CHECK_OVERRIDDEN', 'CHECK_LOOSE', 'CHECK_MISSING', 'CHECK_ARCHIVES', 'CHECK_TOTAL'):
        monkeypatch.setattr(staging, name, 1)
    out2, rep2, x2, marks = _run(tmp_path, 'archives', data, gids, containers, workers=workers)
    assert rep1['culled'] > 0 and rep1['models_missing'] == ['meshes\\test\\gone.nif']
    assert _plain(rep1) == _plain(rep2)
    for f in sorted(out1.iterdir()):
        assert f.read_bytes() == (out2 / f.name).read_bytes(), f.name
    assert rep1['mesh_reader']['reader'] == 'xedit' and 'no resource containers' in rep1['mesh_reader']['reason']
    m = rep2['mesh_reader']
    assert m['reader'] == 'archives' and m['checked'] == m['same'] == 1 and m['different'] == 0
    assert (m['from_archives'], m['loose'], m['missing'], m['through_xedit']) == (3, 1, 1, 0)
    # xEdit copied the one mesh of the check and nothing else; it is removed after culling
    assert len(x2.calls) == 1 and len(x2.calls[0]) == 1
    assert not any(p.suffix == '.nif' for p in (tmp_path / 'archives').rglob('*'))
    assert not (tmp_path / 'archives' / gc.SOURCES_NAME).exists()
    assert {'cull_archive_index', 'cull_mesh_reader_check'} <= set(marks)
    saved = json.loads((tmp_path / 'archives' / 'reports' / gc.REPORT_NAME).read_text(encoding='utf-8'))
    assert saved['mesh_reader']['reader'] == 'archives'


def test_the_wrong_winner_would_cull_differently(tmp_path, cells):
    """The test world tells the winners apart: with the first archive's box, or the archived
    rock instead of the loose one, culling removes other blades."""
    data, gids, containers = _world(tmp_path)
    out1, rep1, _x, _ = _run(tmp_path, 'right', data, gids, containers)
    one, two, flat, folder = containers
    out2, rep2, _x, _ = _run(tmp_path, 'wrong', data, gids, (two, one, flat), listed=True)
    assert rep1['mesh_reader']['reader'] == rep2['mesh_reader']['reader'] == 'archives'
    assert rep1['culled'] != rep2['culled']


def test_a_difference_from_xedit_leaves_the_copying_to_xedit(tmp_path, cells):
    data, gids, containers = _world(tmp_path)
    tamper = {'meshes\\test\\box.nif': TC.box_nif(half=(10.0, 5.0, 40.0), centre=(0.0, 0.0, 40.0))}
    out1, rep1, _x1, _ = _run(tmp_path, 'xedit', data, gids, containers, listed=False, tamper=tamper)
    out2, rep2, x2, _ = _run(tmp_path, 'checked', data, gids, containers, tamper=tamper)
    m = rep2['mesh_reader']
    assert m['reader'] == 'xedit' and m['different'] == 1 and 'meshes\\test\\box.nif' in m['reason']
    assert _plain(rep1) == _plain(rep2)
    for f in sorted(out1.iterdir()):
        assert f.read_bytes() == (out2 / f.name).read_bytes(), f.name
    # the sample, then the rest of the meshes, as
    assert sorted(r for c in x2.calls for r in c) == sorted({norm_asset('meshes\\' + m) for m in MODELS.values()})


def test_xedit_copies_when_python_cannot_see_what_xedit_sees(tmp_path, cells):
    data, gids, containers = _world(tmp_path)
    stage = tmp_path / 'vfs'
    order = staging._LoadOrder(
        ['Test.esm'], {'test.esm': str(data / 'Test.esm')}, data, containers=containers, through_xedit=('Mod.esp',)
    )
    x = XEdit(stage, containers)
    request = staging.CullRequest(workers=1, report_dir=str(stage / 'reports'))
    prep = staging._CullPrep(order, request, stage)
    prep.prefetch(x, None)
    _out, rep = staging.cull_grass_cache(x, stage, gids, request, order, timings={}, prep=prep)
    assert rep['mesh_reader']['reader'] == 'xedit' and 'virtual file system' in rep['mesh_reader']['reason']
    # a container Python cannot open
    rep2 = _run(tmp_path, 'missing', data, gids, containers + (str(tmp_path / 'Elsewhere.ba2'),))[1]
    assert rep2['mesh_reader']['reader'] == 'xedit' and 'Elsewhere.ba2' in rep2['mesh_reader']['reason']
    assert _plain(rep) == _plain(rep2)


def test_an_archive_reader_error_leaves_the_copying_to_xedit(tmp_path, cells, monkeypatch):
    data, gids, containers = _world(tmp_path)

    def broken(index, resources):
        raise ValueError('boom')

    monkeypatch.setattr(A, 'resolve', broken)
    rep = _run(tmp_path, 'err', data, gids, containers)[1]
    assert rep['mesh_reader']['reader'] == 'xedit' and 'boom' in rep['mesh_reader']['reason']
    assert rep['culled'] > 0


def test_the_plugins_are_read_in_a_helper_process(tmp_path, cells):
    data, gids, containers = _world(tmp_path)
    order = staging._LoadOrder(['Test.esm'], {'test.esm': str(data / 'Test.esm')}, data, containers=containers)
    thread = staging._CullPrep(order, staging.CullRequest(), tmp_path)
    thread.read()
    helpers = staging._Helpers()
    try:
        proc = staging._CullPrep(order, staging.CullRequest(), tmp_path, helpers)
        proc.read()
        assert proc.read_where == 'process' and thread.read_where == 'thread'
        for name in ('position', 'rotation', 'scale', 'model', 'base', 'box_min', 'box_max'):
            a, b = getattr(thread.placed, name), getattr(proc.placed, name)
            assert np.array_equal(a, b, equal_nan=True), name
        assert thread.placed.models == proc.placed.models
        assert thread.state.grass_bounds == proc.state.grass_bounds
        summary = proc._server.summary()  # (the archive index is a resources.ServerHandle)
        assert summary['usable'] and summary['containers'] == list(containers)
    finally:
        helpers.close()


def test_a_failed_archive_index_process_leaves_the_index_to_python(tmp_path, cells):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    data, gids, containers = _world(tmp_path)
    stage = tmp_path / 'broken'
    order = staging._LoadOrder(['Test.esm'], {'test.esm': str(data / 'Test.esm')}, data, containers=containers)
    x = XEdit(stage, containers)
    request = staging.CullRequest(workers=1, report_dir=str(stage / 'reports'))
    prep = staging._CullPrep(order, request, stage)
    died: Future = Future()
    died.set_exception(BrokenProcessPool('the process died'))
    prep._server._opened = died  # (the index is opened through resources.ServerHandle)
    prep.prefetch(x, None)
    _out, rep = staging.cull_grass_cache(x, stage, gids, request, order, timings={}, prep=prep)
    m = rep['mesh_reader']
    assert m['reader'] == 'archives' and 'helper process failed' in m['rust']['reason']
    assert m['rust']['loaded'] is False and m['rust']['used'] == 0


def test_one_helper_process_failing_leaves_the_other(tmp_path):
    from concurrent.futures.process import BrokenProcessPool

    helpers = staging._Helpers()
    try:
        with pytest.raises(BrokenProcessPool):
            helpers.submit(os._exit, 3, kind='archives').result(60)
        assert helpers.submit(sum, [1, 2, 3], kind='plugins').result(60) == 6
    finally:
        helpers.close()


# ------------------------------------------------------------------ the version
def test_the_version_is_on_the_logs_first_line(capsys):
    from fo4grasslod import __version__, cli

    with pytest.raises(SystemExit):
        cli.main(['--fo4edit', 'x.exe'])
    assert capsys.readouterr().out.splitlines()[0] == f'FO4GrassLODGen {__version__}'


def test_the_version_is_first_in_the_build_summary_and_in_the_page(tmp_path, monkeypatch):
    from fo4grasslod import __version__

    import test_live_panels as LP

    LP._full_build(tmp_path, monkeypatch, quality='low')
    summary = json.loads((tmp_path / 'out' / 'build_summary.json').read_text(encoding='utf-8'))
    assert next(iter(summary)) == 'version' and summary['version'] == __version__
    import webui

    assert f'<title>FO4GrassLODGen {__version__}</title>' in webui.HTML
    assert f'<span class="version">{__version__}</span>' in webui.HTML


# ------------------------------------------------------------------ the Rust library (the Rust pilot)
def _table(names):
    return b''.join(struct.pack('<H', len(n)) + n for n in names)


@pytest.fixture
def fresh_rust(monkeypatch):
    from fo4grasslod import rust

    rust.reset()
    yield rust
    rust.reset()


def test_the_rust_name_walk_is_the_python_one(fresh_rust):
    rust = fresh_rust
    if not rust.status()['loaded']:
        pytest.skip(f"Rust library not available here: {rust.status()['reason']}")
    rng = np.random.default_rng(42)
    alphabet = np.frombuffer(b'abcdefghijKLMNOP/\\._-0123456789 ', np.uint8)
    for trial in range(300):
        n = int(rng.integers(0, 60))
        names = []
        for _ in range(n):
            body = bytes(rng.choice(alphabet, int(rng.integers(0, 30))))
            names.append(body + rng.choice([b'.nif', b'.NIF', b'.Nif', b'.dds', b'.bto', b'', b'nif']))
        if trial % 7 == 0 and names:
            names.append(names[0].upper())  # the same name again
        buf = _table(names)
        count = len(names) + int(rng.integers(0, 3)) if trial % 5 == 0 else len(names)
        cut = int(rng.integers(0, len(buf) + 1)) if trial % 3 == 0 else len(buf)
        for sfx in ((b'.nif',), (b'.nif', b'.bto'), (b'.dds', b'.nif')):
            assert A._names_rust(buf[:cut], count, sfx) == A._names(buf[:cut], count, sfx), trial


def test_names_are_walked_in_rust_after_a_check(tmp_path, fresh_rust):
    rust = fresh_rust
    paths = [ba2(tmp_path / f'{k}.ba2', [(f'meshes\\m{k}_{i}.nif', b'x') for i in range(5)]) for k in range(5)]
    index = A.index_archives(paths)
    plain = A.index_archives(paths, use_rust=False)
    assert index.entries == plain.entries and index.shared == plain.shared
    if rust.status()['loaded']:
        assert index.rust['checked'] == 3 and index.rust['same'] == 3 and index.rust['used'] == 5
    else:
        assert index.rust['used'] == 0 and index.rust['reason']
    assert plain.rust['loaded'] is False and plain.rust['reason'] == 'not used'


def test_a_rust_answer_unlike_pythons_is_not_used(tmp_path, fresh_rust, monkeypatch):
    rust = fresh_rust
    if not rust.status()['loaded']:
        pytest.skip('rust library not available here')
    real = A._names_rust
    monkeypatch.setattr(A, '_names_rust', lambda *a: {**(real(*a) or {}), b'meshes\\extra.nif': 0})
    paths = [ba2(tmp_path / f'{k}.ba2', [(f'meshes\\m{k}.nif', b'x')]) for k in range(3)]
    index = A.index_archives(paths)
    assert b'meshes\\extra.nif' not in index.entries
    assert index.rust['different'] == 1 and index.rust['used'] == 0 and 'differently' in index.rust['reason']


def test_the_rust_library_is_optional(tmp_path, fresh_rust, monkeypatch):
    rust = fresh_rust
    monkeypatch.setenv(rust.ENV, '0')
    assert rust.status() == {'loaded': False, 'path': '', 'reason': f'turned off ({rust.ENV})', 'abi': rust.ABI}
    rust.reset()
    monkeypatch.setenv(rust.ENV, str(tmp_path / 'none.dll'))
    assert rust.load() is None and rust.status()['reason'].startswith('not found')
    rust.reset()
    junk = tmp_path / 'junk.dll'
    junk.write_bytes(b'not a library')
    monkeypatch.setenv(rust.ENV, str(junk))
    assert rust.load() is None and rust.status()['reason'].startswith('cannot be loaded')
    rust.reset()

    class Other:
        class fo4gl_abi:  # noqa: N801
            restype = argtypes = None

            def __new__(cls):
                return rust.ABI + 1

    import ctypes

    monkeypatch.setattr(ctypes, 'CDLL', lambda path: Other)
    monkeypatch.setenv(rust.ENV, str(junk))
    assert rust.load() is None and rust.status()['reason'] == f'ABI {rust.ABI + 1}, expected {rust.ABI}'
    # without it the archives are read all the same
    p = ba2(tmp_path / 'a.ba2', [('meshes\\a.nif', b'a')])
    index = A.index_archives([p])
    assert index.entries[b'meshes\\a.nif'][0] == 0 and index.rust['used'] == 0


def test_the_shipped_windows_library_exports_the_pilot():
    """The DLL in the release is a 64-bit Windows library with the functions rust.py loads."""
    dll = Path(A.__file__).parent / 'bin' / 'fo4grasslod_rust.dll'
    raw = dll.read_bytes()
    assert raw[:2] == b'MZ'
    pe = struct.unpack_from('<I', raw, 0x3C)[0]
    assert raw[pe : pe + 4] == b'PE\0\0' and struct.unpack_from('<H', raw, pe + 4)[0] == 0x8664
    opt = pe + 24
    assert struct.unpack_from('<H', raw, opt)[0] == 0x20B  # PE32+
    n_sections = struct.unpack_from('<H', raw, pe + 6)[0]
    size_opt = struct.unpack_from('<H', raw, pe + 20)[0]
    export_rva = struct.unpack_from('<I', raw, opt + 112)[0]
    sections = [struct.unpack_from('<8sIIII', raw, pe + 24 + size_opt + 40 * i) for i in range(n_sections)]

    def at(rva):
        for _n, vsize, vaddr, rsize, raw_ptr in sections:
            if vaddr <= rva < vaddr + max(vsize, rsize):
                return raw_ptr + rva - vaddr
        raise AssertionError(rva)

    e = at(export_rva)
    count, names_rva = struct.unpack_from('<I', raw, e + 24)[0], struct.unpack_from('<I', raw, e + 32)[0]
    names = []
    for i in range(count):
        p = at(struct.unpack_from('<I', raw, at(names_rva) + 4 * i)[0])
        names.append(raw[p : raw.index(b'\0', p)].decode())
    assert {'fo4gl_abi', 'fo4gl_name_table'} <= set(names)
    # only Windows' own libraries are needed
    assert b'libgcc' not in raw.lower() and b'libwinpthread' not in raw.lower()
