"""Clean up and pack (pack.py): the archives, the plugin and the two zips."""

from __future__ import annotations

import json
import os
import struct
import zipfile
import zlib

import numpy as np
import pytest

from fo4grasslod import archive_dds, archives, pack
from fo4grasslod.ba2 import ba2_hash, pack_record


def _dds(dxgi: int, width: int, height: int, mips: int, cube: bool = False, seed: int = 0, extra: int = 0) -> bytes:
    """A DDS file with xEdit's header for ``dxgi`` and random mip levels."""
    start = archive_dds.header_size(dxgi, False)
    faces = 6 if cube else 1
    body = faces * sum(archive_dds.mip_size(width, height, dxgi, i) for i in range(mips)) + extra
    buf = bytearray(start)
    archive_dds.set_up_header(buf, dxgi, width, height, mips, cube, False)
    return bytes(buf) + np.random.default_rng(seed).integers(0, 256, body, dtype=np.uint8).tobytes()


def _rgb24(width: int, height: int, mips: int) -> tuple[bytes, bytes]:
    """A 24-bit RGB DDS (no DXGI format) and its mip levels as 32-bit BGRX."""
    head = bytearray(128)
    struct.pack_into('<4sII5I', head, 0, b'DDS ', 124, 0x100F, height, width, width * 3, 0, mips)
    struct.pack_into('<II4s5I', head, 76, 32, 0x40, b'\0' * 4, 24, 0xFF0000, 0xFF00, 0xFF, 0)
    n = sum(max(width >> i, 1) * max(height >> i, 1) for i in range(mips))
    rgb = np.random.default_rng(3).integers(0, 256, (n, 3), dtype=np.uint8)
    bgrx = np.concatenate([rgb, np.full((n, 1), 255, np.uint8)], axis=1)
    return bytes(head) + rgb.tobytes(), bgrx.tobytes()


def test_texture_formats():
    bc7 = pack.texture_info(_dds(98, 256, 64, 9))
    assert (bc7.width, bc7.height, bc7.mips, bc7.dxgi, bc7.cube) == (256, 64, 9, 98, False)
    assert bytes(bc7.data) == _dds(98, 256, 64, 9)[148:]
    for dxgi in (71, 77, 83, 80, 87, 88, 28, 61):  # legacy headers: DXT1, DXT5, ATI2/BC5U, BC4U, masks
        info = pack.texture_info(_dds(dxgi, 64, 32, 7))
        assert info.dxgi == dxgi and info.mips == 7, dxgi
    for fourcc, dxgi in ((b'ATI2', 83), (b'ATI1', 80), (b'DXT3', 74)):
        raw = bytearray(_dds(71, 16, 16, 1))
        raw[84:88] = fourcc
        raw += bytes(archive_dds.mip_size(16, 16, dxgi) - archive_dds.mip_size(16, 16, 71))
        assert pack.texture_info(bytes(raw)).dxgi == dxgi
    cube = pack.texture_info(_dds(71, 32, 32, 6, cube=True))
    assert cube.cube and len(cube.data) == 6 * sum(archive_dds.mip_size(32, 32, 71, i) for i in range(6))
    raw, bgrx = _rgb24(8, 4, 4)
    info = pack.texture_info(raw)
    assert info.dxgi == 88 and bytes(info.data) == bgrx
    # what an archive cannot hold
    assert pack.texture_info(b'not a dds') == 'not a DDS file'
    assert pack.texture_info(_dds(98, 64, 64, 7)[:-1]) == 'shorter than its mip levels'
    vol = bytearray(_dds(71, 16, 16, 1))
    struct.pack_into('<I', vol, 112, 0x200000)
    assert pack.texture_info(bytes(vol)) == 'a volume texture'
    odd = bytearray(_dds(71, 16, 16, 1))
    odd[84:88] = b'XYZW'
    assert 'does not hold' in pack.texture_info(bytes(odd))
    arr = bytearray(_dds(98, 16, 16, 1))
    struct.pack_into('<I', arr, 140, 2)
    assert pack.texture_info(bytes(arr)) == 'not a 2D texture'
    # mip count 0 is one level (DirectXTex), extra bytes after the levels are kept (as xEdit)
    zero = bytearray(_dds(71, 16, 16, 1, extra=5))
    struct.pack_into('<I', zero, 28, 0)
    got = pack.texture_info(bytes(zero))
    assert got.mips == 1 and len(got.data) == archive_dds.mip_size(16, 16, 71) + 5


def _read_textures(path):
    arc = archives.read_archive(str(path), suffixes=(b'.dds',))
    assert not isinstance(arc, str) and arc.kind == 'dds'
    out = {}
    with open(path, 'rb') as f:
        for name, i in arc.names.items():
            at = int(arc.records[i])
            out[name.decode()] = (archive_dds.read_record(f, at), archive_dds.unpack(f, str(path), at))
    return out


def test_texture_archive_reads_back_as_xedit_reads_it(tmp_path):
    files = {
        r'textures\terrain\commonwealth\objects\Commonwealth.Grass.dds': _dds(98, 512, 64, 10, seed=1),
        r'textures\terrain\commonwealth\objects\Commonwealth.Grass_n.dds': _dds(83, 4, 4, 1, seed=2),
        r'textures\terrain\commonwealth\objects\Commonwealth.Objects.dds': _dds(77, 1024, 1024, 11, seed=3),
        r'Textures\Terrain\Commonwealth\Commonwealth.4.0.0.dds': _dds(71, 256, 256, 9, seed=4),
        r'textures\sky\cube.dds': _dds(71, 32, 32, 6, cube=True, seed=5),
        r'textures\x\flat.dds': bytes(128 + 16 * 16 * 4),  # zeros: not a DDS
    }
    rgb, bgrx = _rgb24(64, 64, 7)
    files[r'textures\terrain\commonwealth\rgb.dds'] = rgb
    items = []
    for name, data in files.items():
        if name.endswith('flat.dds'):
            continue
        p = tmp_path / 'src' / name.replace('\\', '/')
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        items.append((name, p))
    seen = []
    w = pack.ArchiveWriter(tmp_path / 'T.ba2', 'DX10')
    size = w.write(items, seen.append, threads=3)
    assert size == (tmp_path / 'T.ba2').stat().st_size and seen[-1] == sum(p.stat().st_size for _n, p in items)
    assert not (tmp_path / 'T.ba2.tmp').exists()
    w.verify()
    raw = (tmp_path / 'T.ba2').read_bytes()
    head = raw[:24]
    assert struct.unpack('<4sI4sI', head[:16]) == (b'BTDX', 1, b'DX10', len(items))
    # the name table keeps the names' case (xLODGen's Commonwealth.Objects.dds); the hashes are of
    # the lower case, so the game finds them either way
    assert b'textures\\terrain\\commonwealth\\objects\\Commonwealth.Grass.dds' in raw
    got = _read_textures(tmp_path / 'T.ba2')
    assert set(got) == {n.lower() for n, _p in items}
    for name, data in files.items():
        if name.endswith('flat.dds'):
            continue
        (h, wd, mips, dxgi, flags, tile, chunks), dds = got[name.lower()]
        info = pack.texture_info(data)
        assert (h, wd, mips, dxgi, flags & 1, tile) == (info.height, info.width, info.mips, info.dxgi, info.cube, 8)
        assert len(chunks) == 1, 'one chunk per texture'
        # xEdit's extraction: its own header, then exactly the levels the file had
        assert dds[archive_dds.header_size(dxgi, False) :] == (bgrx if name.endswith('rgb.dds') else bytes(info.data))
    # record layout as xEdit writes it: chunk header size 24, mips 0..n-1, BAADF00D
    with open(tmp_path / 'T.ba2', 'rb') as f:
        f.seek(24)
        rec = f.read(48)
    nh, ext, dh, mod, nchunks, hsize = struct.unpack_from('<I4sIBBH', rec)
    first = items[0][0].lower()
    assert (nh, ext, dh) == (ba2_hash(first.rsplit('\\', 1)[1][:-4]), b'dds\0', ba2_hash(first.rsplit('\\', 1)[0]))
    assert (mod, nchunks, hsize) == (0, 1, 24)
    assert struct.unpack_from('<HHI', rec, 40) == (0, 9, 0xBAADF00D)


def test_general_archive_reads_back_and_matches_the_proxy_records(tmp_path):
    names = {
        r'meshes\terrain\commonwealth\objects\commonwealth.4.0.0.bto': os.urandom(3000) + bytes(50000),
        r'meshes\terrain\commonwealth\commonwealth.4.0.0.btr': bytes(9000),
        r'LODSettings\Commonwealth.lod': b'\x00\x01' * 7,
        r'meshes\x\random.nif': os.urandom(4000),  # does not compress: stored as is
    }
    items = []
    for name, data in names.items():
        p = tmp_path / 'src' / name.replace('\\', '/')
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        items.append((name, p))
    w = pack.ArchiveWriter(tmp_path / 'M.ba2', 'GNRL')
    w.write(items)
    w.verify()
    arc = archives.read_archive(str(tmp_path / 'M.ba2'), suffixes=(b'.bto', b'.btr', b'.lod', b'.nif'))
    assert arc.kind == 'gnrl'
    packed = {}
    with open(tmp_path / 'M.ba2', 'rb') as f:
        for name, i in arc.names.items():
            r = arc.records[i]
            assert (
                archives.unpack(f, int(r['offset']), int(r['packed']), int(r['size']))
                == names[next(n for n in names if n.lower() == name.decode())]
            )
            packed[name.decode()] = int(r['packed'])
            # the same fields as the proxy archives' records, but for the compressed size
            raw = pack_record(name.decode(), int(r['offset']), int(r['size']))
            mine = arc.records[i].tobytes()
            assert mine[:24] == raw[:24] and mine[28:] == raw[28:]
    assert packed[r'meshes\x\random.nif'] == 0 and packed[r'meshes\terrain\commonwealth\commonwealth.4.0.0.btr'] > 0
    # a damaged entry fails the read-back
    data = bytearray((tmp_path / 'M.ba2').read_bytes())
    e = w.entries[0]
    data[e.offset + 3] ^= 0xFF
    (tmp_path / 'M.ba2').write_bytes(bytes(data))
    with pytest.raises((pack.PackError, zlib.error)):
        w.verify()


def test_plugin_is_an_esl_flagged_header_only():
    b = pack.plugin_bytes('Grass LOD')
    sig, size, flags, form_id, vc, form_version, _u = struct.unpack_from('<4sIIIIHH', b)
    assert (sig, flags, form_id, form_version) == (b'TES4', 0x200, 0, 131) and size == len(b) - 24
    subs, at = {}, 24
    while at < len(b):
        s, n = struct.unpack_from('<4sH', b, at)
        subs[s] = b[at + 6 : at + 6 + n]
        at += 6 + n
    assert at == len(b) and set(subs) == {b'HEDR', b'CNAM', b'SNAM'}
    version, records, next_id = struct.unpack('<fiI', subs[b'HEDR'])
    assert (round(version, 2), records, next_id) == (0.95, 0, 0x800)
    assert subs[b'CNAM'] == b'FO4GrassLODGen\0' and subs[b'SNAM'] == b'Grass LOD\0'
    assert b'MAST' not in b


def _runtime(tmp_path):
    rt = tmp_path / 'Output' / 'Runtime'
    files = {
        'textures/terrain/commonwealth/objects/Commonwealth.Grass.dds': _dds(98, 128, 32, 8, seed=1),
        'textures/terrain/commonwealth/objects/Commonwealth.Grass_n.dds': _dds(83, 4, 4, 1, seed=2),
        'textures/terrain/commonwealth/objects/Commonwealth.Grass_s.dds': _dds(71, 4, 4, 1, seed=3),
        'textures/terrain/commonwealth/objects/commonwealth.objects.dds': _dds(77, 256, 256, 9, seed=4),
        'textures/terrain/commonwealth/commonwealth.4.0.0.dds': _dds(71, 64, 64, 7, seed=5),
        'textures/terrain/commonwealth/broken.dds': b'DDS nothing',
        'meshes/terrain/commonwealth/objects/commonwealth.4.0.0.bto': bytes(4000),
        'meshes/terrain/commonwealth/commonwealth.4.0.0.btr': bytes(3000),
        'LODSettings/Commonwealth.lod': bytes(16),
        'meshes/odd/file.toolong': b'x',
        'readme.txt': b'root file',
        'Grass/Commonwealthx0y0.gid': bytes(5000),
        'Grass/Commonwealthx1y0.gid': bytes(6000),
        'Grass/notes.txt': b'not a cache file',
        'meshes/terrain/commonwealth/objects/half.bto.tmp': b'unfinished',
    }
    for name, data in files.items():
        p = rt / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return rt, files


def test_pack_writes_the_two_zips(tmp_path):
    rt, files = _runtime(tmp_path)
    out = rt.parent
    # an options file this tool installed in xLODGen is removed first
    from fo4grasslod.gid import CellRef
    from fo4grasslod.lodgen import OPTIONS_NAME, write_options
    from fo4grasslod.postbuild import install_xlodgen_options

    exe = tmp_path / 'xLODGen' / 'xLODGenx64.exe'
    exe.parent.mkdir()
    exe.write_bytes(b'x')
    opts = tmp_path / 'gen' / OPTIONS_NAME
    write_options(opts, tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2', [CellRef('Commonwealthx0y0.gid', 0, 0)])
    installed = install_xlodgen_options(exe, opts)
    lines, steps = [], []
    r = pack.pack(out, xlodgen=exe, progress=lambda p, m: steps.append((p, m)), log=lines.append)
    assert r.removed_options == [installed] and not installed.exists()
    assert r.lods_zip == out / 'Packed' / 'LODs.zip' and r.grass_zip == out / 'Packed' / 'Grass Cache.zip'
    with zipfile.ZipFile(r.lods_zip) as z:
        names = z.namelist()
        assert names[:3] == ['FO4GrassLOD.esp', 'FO4GrassLOD - Main.ba2', 'FO4GrassLOD - Textures.ba2']
        assert sorted(names[3:]) == [
            'meshes/odd/file.toolong',
            'readme.txt',
            'textures/terrain/commonwealth/broken.dds',
        ]
        assert z.getinfo('FO4GrassLOD - Textures.ba2').compress_type == zipfile.ZIP_STORED
        z.extractall(tmp_path / 'installed')
    with zipfile.ZipFile(r.grass_zip) as z:
        assert sorted(z.namelist()) == ['Grass/Commonwealthx0y0.gid', 'Grass/Commonwealthx1y0.gid']
        assert z.read('Grass/Commonwealthx1y0.gid') == files['Grass/Commonwealthx1y0.gid']
    inst = tmp_path / 'installed'
    assert (inst / 'FO4GrassLOD.esp').read_bytes() == pack.plugin_bytes(
        f'Grass LOD and object LOD archives, packed by FO4GrassLODGen {pack.__version__}'
    )
    tex = _read_textures(inst / 'FO4GrassLOD - Textures.ba2')
    want = {n.replace('/', '\\') for n in files if n.endswith('.dds') and 'broken' not in n}
    assert set(tex) == {n.lower() for n in want}
    for name in want:
        info = pack.texture_info(files[name.replace('\\', '/')])
        dds = tex[name.lower()][1]
        assert dds[archive_dds.header_size(info.dxgi, False) :] == bytes(info.data)
    arc = archives.read_archive(str(inst / 'FO4GrassLOD - Main.ba2'), suffixes=(b'.bto', b'.btr', b'.lod'))
    assert sorted(n.decode() for n in arc.names) == [
        r'lodsettings\commonwealth.lod',
        r'meshes\terrain\commonwealth\commonwealth.4.0.0.btr',
        r'meshes\terrain\commonwealth\objects\commonwealth.4.0.0.bto',
    ]
    assert (r.main_files, r.texture_files) == (3, 5)
    assert {n for n, _w in r.loose} == {
        r'meshes\odd\file.toolong',
        'readme.txt',
        r'textures\terrain\commonwealth\broken.dds',
    }
    assert any('Kept loose: readme.txt' in s for s in lines)
    assert [p for p, _m in steps] == sorted(p for p, _m in steps) and steps[-1][0] <= 99
    assert not (out / '_staging' / 'Pack').exists() and not list((out / 'Packed').glob('*.tmp'))
    # the loose files are kept, and a second run replaces the zips
    assert (rt / 'textures/terrain/commonwealth/objects/Commonwealth.Grass.dds').exists()
    r2 = pack.pack(out)
    assert r2.removed_options == [] and r2.lods_zip.read_bytes() == r.lods_zip.read_bytes()


def test_pack_needs_xlodgen_output_and_finds_the_grass_cache(tmp_path):
    rt, _files = _runtime(tmp_path)
    out = rt.parent
    bto = rt / 'meshes/terrain/commonwealth/objects/commonwealth.4.0.0.bto'
    bto.unlink()
    with pytest.raises(pack.PackError, match='run xLODGen'):
        pack.pack(out)
    assert not (out / 'Packed' / 'LODs.zip').exists()
    bto.write_bytes(bytes(10))
    # no culled cache in Runtime: the grass cache folder given is used
    for p in (rt / 'Grass').iterdir():
        p.unlink()
    cache = tmp_path / 'Cache'
    cache.mkdir()
    (cache / 'DLC03FarHarborx0y0.gid').write_bytes(b'g')
    r = pack.pack(out, grass_dir=cache)
    assert r.grass_from == cache
    with zipfile.ZipFile(r.grass_zip) as z:
        assert z.namelist() == ['Grass/DLC03FarHarborx0y0.gid']
    # none at all: no grass zip (an old one is removed) and a warning
    r = pack.pack(out, grass_dir=tmp_path / 'missing')
    assert r.grass_zip is None and not (out / 'Packed' / 'Grass Cache.zip').exists()
    assert any('No grass cache' in w for w in r.warnings)
    with pytest.raises(pack.PackError, match='.esp or .esl'):
        pack.pack(out, plugin='bad.txt')


def test_pack_command_line(tmp_path, capsys):
    rt, _files = _runtime(tmp_path)
    assert pack.main(['--output', str(rt.parent), '--json-progress']) == 0
    out = capsys.readouterr().out.splitlines()
    progress = [json.loads(s.split(' ', 1)[1]) for s in out if s.startswith('@@FO4GRASSLOD_PROGRESS ')]
    assert progress[-1]['phase'] == 'complete' and 'LODs.zip' in progress[-1]['message']
    assert 'Grass Cache.zip' in progress[-1]['message']
    (rt / 'meshes/terrain/commonwealth/objects/commonwealth.4.0.0.bto').unlink()
    assert pack.main(['--output', str(rt.parent), '--json-progress']) == 1
    out = capsys.readouterr().out.splitlines()
    assert json.loads(out[-1].split(' ', 1)[1])['phase'] == 'error'


def test_webui_runs_it_as_a_job_after_the_build(tmp_path, monkeypatch):
    """The button's job: the build's live panels and log stay, the packing log goes on below,
    and the closing message says what was packed (or why not)."""
    import time

    import webui

    rt, _files = _runtime(tmp_path)
    monkeypatch.setattr(webui, 'OUTPUT_DIR', rt.parent)
    monkeypatch.setattr(webui, 'JOB', webui.JobState())
    webui.JOB.begin_job()
    job_id = webui.JOB.job_id
    webui.JOB.events = [{'type': 'mesh', 'file': 'a.nif'}]
    webui.JOB.logs = ['the build log']
    webui.JOB.state = 'complete'
    finished = []
    reader = webui._reader_thread
    monkeypatch.setattr(webui, '_reader_thread', lambda proc: (reader(proc), finished.append(proc)))

    def run(data):
        n = len(finished)
        webui._start_pack_job(data)
        deadline = time.monotonic() + 120
        while len(finished) == n and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(finished) > n, 'the packing did not end'
        return webui.JOB.snapshot(0, job_id)

    # the grass cache: Runtime\Grass first; the command names the fallback folder
    cmd = webui._pack_command({'gids': str(tmp_path / 'Cache'), 'generate_gid': False})
    assert cmd[cmd.index('--grass') + 1] == str(tmp_path / 'Cache') and '--xlodgen' not in cmd
    cmd = webui._pack_command({'gids': str(tmp_path / 'Cache'), 'generate_gid': True})
    assert cmd[cmd.index('--grass') + 1] == str(rt.parent / '_staging' / 'GeneratedGrass')
    with pytest.raises(ValueError, match='xLODGen'):
        webui._pack_command({'xlodgen': str(tmp_path / 'nope.exe')})

    snap = run({})
    assert snap['state'] == 'complete', snap['logs']
    assert (
        snap['progress']['message'].startswith('Packed LODs.zip (') and 'Grass Cache.zip' in snap['progress']['message']
    )
    assert snap['logs'][:3] == ['the build log', '', '---- Clean up and pack ----']
    assert snap['job_id'] == job_id and snap['events'] == [{'type': 'mesh', 'file': 'a.nif'}]
    assert (rt.parent / 'Packed' / 'LODs.zip').is_file()
    (rt / 'meshes/terrain/commonwealth/objects/commonwealth.4.0.0.bto').unlink()
    snap = run({})
    assert snap['state'] == 'error'
    assert snap['progress']['message'].startswith('Packing failed: No object LOD')
    # not while a build runs
    webui.JOB.process = object()
    with pytest.raises(ValueError, match='Wait until'):
        webui._start_pack_job({})
