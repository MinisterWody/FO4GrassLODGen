"""The built-in reader does everything xEdit does for a build (the Data folder, the load
order, the archive list, every file including textures) and, by default, runs alongside xEdit
and is compared with it; ``parity_report.json`` says which parts agree."""

from __future__ import annotations

import json
import os
import struct
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import archive_dds as D
from fo4grasslod import archives as A
from fo4grasslod import gamesetup as G
from fo4grasslod import resources as R
from fo4grasslod import staging
from fo4grasslod.materials import norm_asset, staged_path
from fo4grasslod.xedit_stage import CopyResult

import test_grasscull as TC
from test_archive_reader import ba2


# ------------------------------------------------------------------ DDS headers (TwbDDS.SetUpHeader)
def _head(dxgi, w, h, mips, cube=False, xbox=False):
    buf = bytearray(D.header_size(dxgi, xbox))
    D.set_up_header(buf, dxgi, w, h, mips, cube, xbox)
    return bytes(buf)


def test_dds_headers_as_xedit_writes_them():
    bc7 = _head(D.BC7_UNORM, 2048, 2048, 12)
    assert len(bc7) == 148 and bc7[:4] == b'DDS '
    size, flags, height, width, pitch, depth, mips = struct.unpack_from('<7I', bc7, 4)
    assert (size, height, width, depth, mips) == (124, 2048, 2048, 1, 12)
    assert flags == 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000 and pitch == 512 * 512 * 16
    assert struct.unpack_from('<II4s', bc7, 76) == (32, 0x4, b'DX10')
    assert struct.unpack_from('<II', bc7, 108) == (0x1000 | 0x400000 | 0x8, 0)
    assert struct.unpack_from('<iIIII', bc7, 128) == (98, 3, 0, 1, 0)
    # DXT1 without the DX10 header; a single mip has no mipmap caps
    bc1 = _head(D.BC1_UNORM, 512, 256, 1)
    assert len(bc1) == 128 and struct.unpack_from('<4s', bc1, 84) == (b'DXT1',)
    assert struct.unpack_from('<I', bc1, 20) == (128 * 64 * 8,) and struct.unpack_from('<I', bc1, 108) == (0x1000,)
    # no mips stored counts as one
    assert struct.unpack_from('<I', _head(D.BC3_UNORM, 16, 16, 0), 28) == (1,)
    # uncompressed: pitch, masks
    rgba = _head(D.R8G8B8A8_UNORM, 64, 32, 1)
    assert struct.unpack_from('<I', rgba, 8)[0] & 0x8 and struct.unpack_from('<I', rgba, 20) == (256,)
    assert struct.unpack_from('<IIIIIII', rgba, 80) == (0x41, 0, 32, 0xFF, 0xFF00, 0xFF0000, 0xFF000000)
    bgra = _head(D.B8G8R8A8_UNORM, 8, 8, 1)
    assert struct.unpack_from('<IIII', bgra, 92) == (0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    # a cube map
    cube = _head(D.BC7_UNORM, 128, 128, 8, cube=True)
    assert struct.unpack_from('<II', cube, 108) == (0x1000 | 0x400000 | 0x8, 0xFE00)
    assert struct.unpack_from('<I', cube, 136) == (4,)
    # an Xbox archive: XBOX four-cc, DX10 and XBOX headers, Archive2's xdkVer
    xb = _head(D.BC1_UNORM, 64, 64, 7, xbox=True)
    assert len(xb) == 164 and struct.unpack_from('<4sI', xb, 84) == (b'XBOX', 0)
    assert struct.unpack_from('<i', xb, 128) == (71,) and struct.unpack_from('<I', xb, 160) == (10705,)
    assert D.is_xbox_name('C:\\Game\\Data\\Mod - Textures_xbox.ba2') and not D.is_xbox_name('Mod - Textures.ba2')


def test_mip_sizes_and_the_format_tables():
    assert D.mip_size(2048, 2048, D.BC7_UNORM, 0) == 4 * 1024 * 1024
    assert D.mip_size(2048, 2048, D.BC1_UNORM, 11) == 8  # 1x1 is one block
    assert D.mip_size(100, 50, D.R8G8B8A8_UNORM) == 100 * 50 * 4
    assert D.mip_size(7, 3, D.YUY2) == 4 * 4 * 3
    assert len(D.DXGI_DX9) == 15 and len(D.DXGI_COMPRESSED) == 21
    assert D.bits_per_pixel(D.BC5_UNORM) == 8 and D.bits_per_pixel(116) == 0


def dx10(path: Path, textures, *, version=1, xbox_name=None) -> str:
    """A texture archive (written here): textures = [(name, dxgi, w, h, mips, flags, [chunk bytes], compress)]."""
    recs, data = [], b''
    head = 24
    rec_sizes = sum(24 + 24 * len(t[6]) for t in textures)
    at = head + rec_sizes
    for _name, dxgi, w, h, mips, flags, chunks, compress in textures:
        r = struct.pack('<I4sIBBHHHBBBB', 0, b'dds\0', 0, 0, len(chunks), 24, h, w, mips, dxgi, flags, 8)
        for c in chunks:
            blob = zlib.compress(c) if compress else c
            r += struct.pack('<qIIHHI', at + len(data), len(blob) if compress else 0, len(c), 0, 0, 0xBAADF00D)
            data += blob
        recs.append(r)
    names = b''.join(struct.pack('<H', len(t[0])) + t[0].encode() for t in textures)
    table = at + len(data)
    p = path if xbox_name is None else path.with_name(xbox_name)
    p.write_bytes(
        struct.pack('<4sI4sIq', b'BTDX', version, b'DX10', len(textures), table) + b''.join(recs) + data + names
    )
    return str(p)


def test_textures_come_out_of_texture_archives_as_xedit_builds_them(tmp_path):
    top = bytes(range(256)) * 64  # 16 KB: BC7 128x128 mip 0
    rest = bytes(5456)  # the smaller mips
    p = dx10(
        tmp_path / 'T.ba2',
        [
            ('textures\\a_d.dds', D.BC7_UNORM, 128, 128, 8, 0, [top, rest], True),
            ('Textures/B_N.DDS', D.BC1_UNORM, 64, 64, 1, 0, [b'\x11' * 2048], False),
        ],
    )
    index = A.index_archives([p], suffixes=())
    assert index.kinds == ['dds'] and sorted(index.entries) == [b'textures\\a_d.dds', b'textures\\b_n.dds']
    src = A.resolve(index, ['textures\\a_d.dds', 'textures\\b_n.dds'])
    r = A.Reader(src)
    a, b = r.read(0), r.read(1)
    r.close()
    assert a == _head(D.BC7_UNORM, 128, 128, 8) + top + rest
    assert b == _head(D.BC1_UNORM, 64, 64, 1) + b'\x11' * 2048
    # in an Xbox archive the tile mode goes into the XBOX header
    x = dx10(
        tmp_path / 'x.ba2',
        [('textures\\c.dds', D.BC1_UNORM, 4, 4, 1, 0, [b'\x22' * 8], True)],
        xbox_name='M - Textures_xbox.ba2',
    )
    src = A.resolve(A.index_archives([x], suffixes=()), ['textures\\c.dds'])
    got = A.Reader(src).read(0)
    assert got[:164] == _head(D.BC1_UNORM, 4, 4, 1, xbox=True)[:148] + struct.pack('<I', 8) + bytes(8) + struct.pack(
        '<I', 10705
    )
    assert got[164:] == b'\x22' * 8


def test_the_server_copies_several_files_at_once(tmp_path, monkeypatch):
    """Staging's copies (every grass texture each build) are read and inflated on several threads,
    each with its own open archives: the same files, and the lists in name order."""
    rest = (bytes(range(256)) * 6)[:1392]  # (BC7 64 x 64: mips 1 to 6)
    textures = [
        (f'textures\\t{i:02d}_d.dds', D.BC7_UNORM, 64, 64, 7, 0, [bytes([i]) * 4096, rest], i % 3 != 0)
        for i in range(24)
    ]
    tex = dx10(tmp_path / 'M - Textures.ba2', textures)
    main = ba2(tmp_path / 'M - Main.ba2', [(f'materials\\m{i}.bgsm', b'BGSM %d' % i) for i in range(6)])
    data = tmp_path / 'Data'
    (data / 'meshes').mkdir(parents=True)
    (data / 'meshes' / 'loose.nif').write_bytes(b'loose')
    server = R.ResourceServer([tex, main, str(data) + os.sep])
    names = [t[0] for t in textures] + [f'materials\\m{i}.bgsm' for i in range(6)]
    names += ['meshes\\loose.nif', 'textures\\gone.dds']
    real, threads = A.Reader.read, set()

    def read(self, i):
        threads.add(threading.get_ident())
        time.sleep(0.01)
        return real(self, i)

    monkeypatch.setattr(A.Reader, 'read', read)
    monkeypatch.setattr(R.os, 'cpu_count', lambda: 4)
    stage = tmp_path / 'stage'
    copied, missing, through = server.copy(list(reversed(names)), str(stage))
    want = sorted(norm_asset(x) for x in names)
    assert copied == [x for x in want if x != 'textures\\gone.dds'] and missing == ['textures\\gone.dds']
    assert through == [] and len(threads) == 4
    one = A.Reader(server.resolve(want))
    for i, x in enumerate(want):
        p = staged_path(str(stage), x)
        assert (p.read_bytes() if p.exists() else None) == real(one, i)
    one.close()


def test_texture_records_of_any_chunk_count(tmp_path):
    textures = [
        (f'textures\\t{i}.dds', D.BC1_UNORM, 4, 4, 1, 0, [bytes([i % 256]) * 8] * (1 + i % 4), i % 2 == 0)
        for i in range(300)
    ]
    p = dx10(tmp_path / 'many.ba2', textures)
    with open(p, 'rb') as f:
        f.seek(24)
        at = A._texture_records(f, 300)
    expect = 24 + np.cumsum([0] + [24 + 24 * (1 + i % 4) for i in range(299)])
    assert at.tolist() == expect.tolist()
    src = A.resolve(A.index_archives([p], suffixes=()), [t[0] for t in textures])
    r = A.Reader(src)
    for i, t in enumerate(textures):
        assert r.read(i)[128:] == b''.join(t[6]), i


# ------------------------------------------------------------------ a game installed here
def _plugin(flags=0, masters=()):
    return TC.tes4(masters, flags)


def install(tmp_path, *, custom=True):
    game = tmp_path / 'Fallout 4'
    data = game / 'Data'
    data.mkdir(parents=True)
    (game / 'Fallout4.exe').write_bytes(b'MZ')
    (game / 'xEdit').mkdir()
    exe = game / 'xEdit' / 'FO4Edit64.exe'
    exe.write_bytes(b'MZ')
    plugins = {
        'Fallout4.esm': (1, ()),
        'DLCCoast.esm': (1, ('Fallout4.esm',)),
        'DLCRobot.esm': (1, ('Fallout4.esm',)),
        'ccA.esl': (0x201, ('Fallout4.esm',)),
        'ccB.esl': (0x201, ('Fallout4.esm',)),
        'ModA.esp': (0, ('Fallout4.esm',)),
        'ModB.esp': (1, ('Fallout4.esm',)),  # an ESM-flagged .esp
        'ModC.esp': (0, ('Missing.esm',)),
        'ModD.esp': (0, ()),
        'ModE.esp': (0, ('ModD.esp',)),
        'ModF.esp': (0, ('ModG.esp',)),
        'ModG.esp': (0, ()),
        'Light.esl': (0x200, ()),
        'Unlisted.esp': (0, ()),
    }
    for name, (flags, masters) in plugins.items():
        (data / name).write_bytes(_plugin(flags, masters))
    (data / 'Ghost.esp.ghost').write_bytes(_plugin())
    (data / 'Broken.esp').write_bytes(b'not a plugin')
    (data / 'readme.txt').write_text('x')
    (data / 'lowercase.esp').write_bytes(_plugin())
    local = tmp_path / 'Local'
    (local / 'Fallout4').mkdir(parents=True)
    (local / 'Fallout4' / 'Plugins.txt').write_bytes(
        b'\xef\xbb\xbf# This file is used by Fallout4 to keep track of your downloaded content.\r\n'
        b'*DLCCoast.esm\r\n*DLCRobot.esm\r\n*ModF.esp\r\n*ModA.esp\r\n*ModB.esp\r\n*Light.esl\r\nModD.esp\r\n'
        b'*ModE.esp  # a comment\r\n*ModC.esp\r\n*ModG.esp\r\n*Ghost.esp\r\n*ccB.esl\r\n\r\n*Broken.esp\r\n'
    )
    (game / 'Fallout4.ccc').write_text('ccB.esl\nccA.esl\nccMissing.esl\n')
    docs = tmp_path / 'Documents'
    mg = docs / 'My Games' / 'Fallout4'
    mg.mkdir(parents=True)
    (mg / 'Fallout4.ini').write_text(
        '[General]\nsLanguage=en\n[Archive]\nsResourceIndexFileList=Fallout4 - Textures1.ba2\n'
        'sResourceStartUpArchiveList = Fallout4 - Startup.ba2\n'
        'sResourceArchiveList=Fallout4 - Meshes.ba2, Fallout4 - Missing.ba2,,\n'
        'sResourceArchiveList2=Fallout4 - Animations.ba2\n'
    )
    if custom:
        (mg / 'Fallout4Custom.ini').write_text(
            '[Archive]\nsResourceArchiveList2="Fallout4 - Animations.ba2, CustomExtra.ba2, FALLOUT4 - MESHES.BA2"\n'
        )
    archives = {
        'Fallout4 - Textures1.ba2': ('dds', [('textures\\landscape\\grass\\g_d.dds', b'\x01' * 64)]),
        'Fallout4 - Startup.ba2': ('gnrl', [('meshes\\startup.nif', b'startup')]),
        'Fallout4 - Meshes.ba2': ('gnrl', [('meshes\\a.nif', b'vanilla a'), ('meshes\\b.nif', b'vanilla b')]),
        'Fallout4 - Animations.ba2': ('gnrl', [('meshes\\anim.nif', b'anim')]),
        'CustomExtra.ba2': ('gnrl', [('meshes\\b.nif', b'custom b')]),
        'Fallout4 - Voices.ba2': ('gnrl', [('sound\\v.wav', b'v')]),
        'DLCRobot - Main.ba2': ('gnrl', [('meshes\\robot.nif', b'robot')]),
        'ModA - Main.ba2': ('gnrl', [('meshes\\a.nif', b'mod a'), ('materials\\m.bgsm', b'BGSM mod a')]),
        'ModAB - Main.ba2': ('gnrl', [('meshes\\ab.nif', b'ab')]),
        'ModA - Textures.ba2': ('dds', [('textures\\landscape\\grass\\g_d.dds', b'\x02' * 64)]),
        'ModG - Broken.ba2': ('broken', []),
    }
    for name, (kind, files) in archives.items():
        if kind == 'gnrl':
            ba2(data / name, files)
        elif kind == 'dds':
            dx10(data / name, [(n, D.BC1_UNORM, 16, 16, 1, 0, [c], True) for n, c in files])
        else:
            (data / name).write_bytes(b'BTDX' + bytes(4))
    (data / 'meshes').mkdir()
    (data / 'meshes' / 'loose.nif').write_bytes(b'loose')
    return exe, data, docs, local


ORDER = [
    'Fallout4.esm',
    'DLCRobot.esm',
    'DLCCoast.esm',
    'ccB.esl',
    'ccA.esl',
    'ModB.esp',
    'Light.esl',
    'ModG.esp',
    'ModF.esp',
    'ModA.esp',
    'ModD.esp',
    'ModE.esp',
    'Ghost.esp',
]


def test_the_load_order_as_xedit_builds_it(tmp_path):
    exe, data, docs, local = install(tmp_path)
    g = G.discover(str(exe), documents=str(docs), local_appdata=str(local))
    assert not g.error and g.data_from == "the folder above xEdit's"
    assert g.data_path == str(data) + os.sep
    assert g.plugins == ORDER
    # ModC needs a missing master; ModD only loads as ModE's master; Unlisted is not active;
    # Broken.esp is no plugin; ccMissing is not there


def test_the_archive_list_as_xedit_builds_it(tmp_path):
    exe, data, docs, local = install(tmp_path)
    g = G.discover(str(exe), documents=str(docs), local_appdata=str(local))
    d = str(data) + os.sep
    assert g.containers == [
        d + 'Fallout4 - Textures1.ba2',
        d + 'Fallout4 - Startup.ba2',
        d + 'Fallout4 - Meshes.ba2',
        d + 'Fallout4 - Animations.ba2',  # Fallout4Custom.ini's sResourceArchiveList2
        d + 'CustomExtra.ba2',
        d + 'Fallout4 - Voices.ba2',  # Fallout4*.ba2 not in the INI files
        d + 'DLCRobot - Main.ba2',
        d + 'ModG - Broken.ba2',
        d + 'ModA - Main.ba2',
        d + 'ModA - Textures.ba2',
        d + 'ModAB - Main.ba2',  # ModA*.ba2 matches it too
        str(data) + os.sep,
    ]
    assert g.optional == {5, 6, 7, 8, 9, 10}
    # the broken plugin archive is left out, as xEdit leaves out one that fails to load
    server = R.ResourceServer(g.containers, g.optional)
    s = server.summary()
    assert (
        s['usable']
        and d + 'ModG - Broken.ba2' not in s['containers']
        and list(s['dropped']) == [d + 'ModG - Broken.ba2']
    )
    # the winners
    src = server.resolve(
        [
            'meshes\\a.nif',
            'meshes\\b.nif',
            'materials\\m.bgsm',
            'meshes\\loose.nif',
            'textures\\landscape\\grass\\g_d.dds',
        ]
    )
    r = A.Reader(src)
    got = [r.read(i) for i in range(5)]
    assert got[:4] == [b'mod a', b'custom b', b'BGSM mod a', b'loose'] and got[4].endswith(b'\x02' * 64)


def test_ini_rules(tmp_path):
    exe, data, docs, local = install(tmp_path, custom=False)
    g = G.discover(str(exe), documents=str(docs), local_appdata=str(local))
    d = str(data) + os.sep
    assert g.containers[:4] == [
        d + n
        for n in (
            'Fallout4 - Textures1.ba2',
            'Fallout4 - Startup.ba2',
            'Fallout4 - Meshes.ba2',
            'Fallout4 - Animations.ba2',
        )
    ]
    # a value is cut at 2047 characters, as TIniFile.ReadString cuts it
    ini = tmp_path / 'long.ini'
    ini.write_text('[Archive]\nsResourceArchiveList2=' + 'x' * 3000 + '\n')
    assert len(G.IniFile(str(ini)).read_string('Archive', 'sResourceArchiveList2')) == 2047
    # an empty [Archive] section in Fallout4Custom.ini counts as none
    (docs / 'My Games' / 'Fallout4' / 'Fallout4Custom.ini').write_text('[Archive]\n')
    assert G.discover(str(exe), documents=str(docs), local_appdata=str(local)).containers == g.containers


def test_where_the_game_is(tmp_path, monkeypatch):
    exe, data, docs, local = install(tmp_path)
    # xEdit elsewhere: Steam's library list and the app's manifest
    other = tmp_path / 'Tools' / 'xEdit' / 'FO4Edit.exe'
    other.parent.mkdir(parents=True)
    other.write_bytes(b'MZ')
    steam = tmp_path / 'Steam'
    lib = tmp_path / 'Library'
    (steam / 'steamapps').mkdir(parents=True)
    (lib / 'steamapps' / 'common').mkdir(parents=True)
    (steam / 'steamapps' / 'libraryfolders.vdf').write_text(
        '"libraryfolders"\n{\n "0" { "path" "%s" "apps" { "228980" "1" } }\n "1" { "path" "%s" "apps" { "377160" "1" } }\n}\n'
        % (str(steam).replace('\\', '\\\\'), str(lib).replace('\\', '\\\\'))
    )
    (lib / 'steamapps' / 'appmanifest_377160.acf').write_text(
        '"AppState"\n{\n "appid" "377160"\n "installdir" "Fallout 4"\n}\n'
    )
    os.symlink(data.parent, lib / 'steamapps' / 'common' / 'Fallout 4')
    monkeypatch.setattr(
        G, '_registry_string', lambda root, key, value, view: str(steam) if 'Valve' in key and view == '32' else ''
    )
    monkeypatch.setattr(G, '_clean_path', lambda p: G.trim(p.replace('"', '')).rstrip('/\\') if len(p) > 3 else p)
    path, how = G.find_data_path(str(other))
    assert how == 'Steam' and Path(path) == lib / 'steamapps' / 'common' / 'Fallout 4' / 'Data'
    # then the registry
    monkeypatch.setattr(
        G, '_registry_string', lambda root, key, value, view: str(data.parent) if key == G.REGISTRY_KEY else ''
    )
    path, how = G.find_data_path(str(other))
    assert how == 'the registry' and Path(path) == data
    monkeypatch.setattr(G, '_registry_string', lambda *a: '')
    assert G.find_data_path(str(other)) == ('', '')
    g = G.discover(str(other), documents=str(docs), local_appdata=str(local))
    assert g.error.startswith('the Fallout 4 folder was not found')


def test_delphi_helpers():
    assert G.change_file_ext('Mod.Name.esp', '') == 'Mod.Name' and G.change_file_ext('a.b\\c', '') == 'a.b\\c'
    assert G.make_data_file_name('ab', 'D\\') == '' and G.make_data_file_name('C:\\x.ba2', 'D\\') == 'C:\\x.ba2'
    assert G.make_data_file_name('\\x.ba2', 'D\\') == '\\x.ba2' and G.make_data_file_name('x.ba2', 'D\\') == 'D\\x.ba2'
    assert G.compare_text('abc', 'ABD') < 0 and G.compare_text('_', 'a') > 0  # ('_' is 5F, after 'A' 41)
    assert G.trim('\t a b \x00') == 'a b'
    assert G.read_text_lines('a\nb\n') == ['a', 'b'] and G.read_text_lines('a\n\nb') == ['a', '', 'b']


# ------------------------------------------------------------------ xEdit stand-in and the parity check
class XEdit:
    """xEdit for a test: its load order, archive list and copies (the slow way)."""

    def __init__(self, stage, plugins, data, containers, *, tamper=None):
        self.stage, self.plugins, self.data, self.containers = Path(stage), plugins, data, containers
        self.tamper = tamper or {}
        self.calls = []
        self.rounds = self.launches = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def start(self):
        pass

    def load_order(self):
        return CopyResult((), (), tuple(['Fallout4.exe'] + list(self.plugins)), self.data, tuple(self.containers))

    def _find(self, res):
        for c in reversed(self.containers):
            if c.endswith(os.sep):
                p = Path(c, *res.split('\\'))
                if p.is_file():
                    return p.read_bytes()
                continue
            if not os.path.isfile(c):
                continue
            raw = Path(c).read_bytes()
            if raw[:4] != b'BTDX':
                continue
            _m, _v, typ, count, table = struct.unpack_from('<4sI4sIq', raw, 0)
            names, pos = [], table
            for _ in range(count):
                (n,) = struct.unpack_from('<H', raw, pos)
                names.append(raw[pos + 2 : pos + 2 + n].decode().replace('/', '\\').lower())
                pos += 2 + n
            if res not in names:
                continue
            i = names.index(res)
            if typ == b'GNRL':
                off, packed, size = struct.unpack_from('<qII', raw, 24 + 36 * i + 16)
                blob = raw[off : off + (packed or size)]
                return zlib.decompress(blob) if packed else blob
            # (DX10: the header written out by hand for the BC1 16x16 textures of ``install``)
            at = 24
            for _k in range(i):
                at += 24 + 24 * raw[at + 13]
            off, packed, size = struct.unpack_from('<qII', raw, at + 24)
            head = bytearray(128)
            struct.pack_into('<4sIIIIIII', head, 0, b'DDS ', 124, 0xA1007, 16, 16, 128, 1, 1)
            struct.pack_into('<II4s', head, 76, 32, 4, b'DXT1')
            struct.pack_into('<I', head, 108, 0x1000)
            return bytes(head) + zlib.decompress(raw[off : off + packed])
        return None

    def copy(self, resources, allow_missing=False):
        req = sorted({norm_asset(r) for r in resources})
        self.calls.append(req)
        copied, missing = [], []
        for r in req:
            d = self._find(r)
            if d is None:
                missing.append(r)
                continue
            p = staged_path(self.stage, r)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.tamper.get(r, d))
            copied.append(r)
        return CopyResult(tuple(copied), tuple(missing))


def _setup_env(monkeypatch, docs, local):
    monkeypatch.setattr(G, 'documents_folder', lambda: str(docs) + os.sep)
    monkeypatch.setattr(G, 'local_appdata_folder', lambda: str(local) + os.sep)


WANTED = [
    'meshes\\a.nif',
    'meshes\\b.nif',
    'materials\\m.bgsm',
    'meshes\\loose.nif',
    'textures\\landscape\\grass\\g_d.dds',
    'meshes\\gone.nif',
    'lowercase.esp',
]


def _xedit_view(exe, data, docs, local):
    g = G.discover(str(exe), documents=str(docs), local_appdata=str(local))
    s = R.ResourceServer(g.containers, g.optional).summary()
    return g.plugins, str(data) + os.sep, s['containers']


def test_the_check_finds_every_part_the_same(tmp_path, monkeypatch):
    exe, data, docs, local = install(tmp_path)
    _setup_env(monkeypatch, docs, local)
    plugins, dpath, containers = _xedit_view(exe, data, docs, local)
    stage = tmp_path / 'stage'
    x = XEdit(stage, plugins, dpath, containers)
    session = R.open_session('check', str(exe), 'x.pas', stage, None, xedit_factory=lambda *a: x)
    with session:
        session.start()
        lo = session.load_order()
        got = session.copy(WANTED, allow_missing=True)
    assert lo.plugins[1:] == tuple(plugins) and 'meshes\\gone.nif' in got.missing
    p = session.parity.to_dict()
    assert p['verdict'] == {
        'data_path': 'same',
        'load_order': 'same',
        'archives': 'same',
        'meshes': 'same',
        'materials': 'same',
        'textures': 'same',
        'plugins': 'same',
    }, p
    assert p['files']['meshes'] == {'compared': 4, 'examples': [], 'same': 4}
    lines = session.parity.lines()
    assert not any('DIFFERENT' in line for line in lines)
    assert lines[-1] == '[parity] built-in reader: every part checked is the same as xEdit'


def test_the_check_reports_what_differs(tmp_path, monkeypatch):
    exe, data, docs, local = install(tmp_path)
    _setup_env(monkeypatch, docs, local)
    plugins, dpath, containers = _xedit_view(exe, data, docs, local)
    stage = tmp_path / 'stage'
    swapped = plugins[:5] + [plugins[6], plugins[5]] + plugins[7:]
    x = XEdit(stage, swapped, dpath, containers[:-2] + containers[-1:], tamper={'meshes\\b.nif': b'xEdit b'})
    session = R.open_session('check', str(exe), 'x.pas', stage, None, xedit_factory=lambda *a: x)
    with session:
        session.start()
        session.load_order()
        session.copy(WANTED, allow_missing=True)
    p = session.parity.to_dict()
    assert p['verdict']['load_order'] == 'different' and p['verdict']['archives'] == 'different'
    lo = p['parts']['load_order']
    assert (
        lo['first_difference'] == {'at': 5, 'xedit': plugins[6], 'own': plugins[5]}
        and lo['same_files_in_another_order']
    )
    ar = p['parts']['archives']
    assert ar['only_own'] == [containers[-2]] and ar['only_xedit'] == []
    meshes = p['files']['meshes']
    assert meshes['different'] == 1 and meshes['examples'][0]['file'] == 'meshes\\b.nif'
    assert 'own:' in meshes['examples'][0]['note']
    lines = session.parity.lines()
    assert any('DIFFERENT' in line for line in lines)
    assert lines[-1].startswith('[parity] built-in reader: differs from xEdit in load_order, archives, meshes')


def test_the_own_reader_alone(tmp_path, monkeypatch):
    exe, data, docs, local = install(tmp_path)
    _setup_env(monkeypatch, docs, local)
    plugins, dpath, containers = _xedit_view(exe, data, docs, local)
    started = []

    def factory(*a):
        started.append(a)
        return XEdit(a[2], plugins, dpath, containers)

    stage = tmp_path / 'own'
    session = R.open_session('own', str(exe), 'x.pas', stage, None, xedit_factory=factory)
    with session:
        session.start()
        lo = session.load_order()
        got = session.copy(WANTED, allow_missing=True)
    assert list(lo.plugins) == plugins and lo.data_path == dpath and list(lo.containers) == containers
    assert not started  # xEdit never started
    ref = tmp_path / 'ref'
    XEdit(ref, plugins, dpath, containers).copy(WANTED)
    for r in WANTED:
        a, b = staged_path(stage, r), staged_path(ref, r)
        assert a.is_file() == b.is_file() and (not a.is_file() or a.read_bytes() == b.read_bytes()), r
    assert sorted(got.missing) == ['meshes\\gone.nif']
    with pytest.raises(FileNotFoundError):
        session.copy(['meshes\\gone.nif'])


def test_the_own_reader_falls_back_to_xedit(tmp_path, monkeypatch):
    exe, data, docs, local = install(tmp_path)
    _setup_env(monkeypatch, docs, local)
    plugins, dpath, containers = _xedit_view(exe, data, docs, local)
    made = []

    def factory(*a):
        made.append(XEdit(a[2], plugins, dpath, containers))
        return made[-1]

    # a name only xEdit reads: xEdit is started for it alone
    stage = tmp_path / 's1'
    session = R.open_session('own', str(exe), 'x.pas', stage, None, xedit_factory=factory)
    session.start()
    session.load_order()
    session.copy(['meshes\\a.nif', 'meshes\\é.nif'], allow_missing=True)
    assert len(made) == 1 and made[0].calls == [['meshes\\é.nif']] and session.through_xedit == ['meshes\\é.nif']
    # the game not found: xEdit does everything
    monkeypatch.setattr(G, 'find_data_path', lambda exe: ('', ''))
    stage = tmp_path / 's2'
    session = R.open_session('own', str(exe), 'x.pas', stage, None, xedit_factory=factory)
    session.start()
    lo = session.load_order()
    session.copy(['meshes\\a.nif'], allow_missing=True)
    assert session.fallback.startswith('the Fallout 4 folder') and len(made) == 2 and lo.plugins[1:] == tuple(plugins)
    assert made[1].calls == [['meshes\\a.nif']]


def test_the_server_in_a_helper_process(tmp_path):
    exe, data, docs, local = install(tmp_path)
    g = G.discover(str(exe), documents=str(docs), local_appdata=str(local))
    helpers = staging._Helpers()
    try:
        h = R.ServerHandle(g.containers, g.optional, helpers)
        s = h.summary()
        assert s['usable'] and len(s['containers']) == len(g.containers) - 1
        here = R.ResourceServer(g.containers, g.optional)
        names = ['meshes\\a.nif', 'textures\\landscape\\grass\\g_d.dds']
        a, b = h.call('resolve', names), here.resolve(names)
        assert a.kind.tolist() == b.kind.tolist() and a.offset.tolist() == b.offset.tolist()
        stage = tmp_path / 'st'
        assert h.call('copy', names, str(stage)) == (names, [], [])
        assert h.submit('compare', names, str(stage), names).result(60) == [(n, 'same', '') for n in names]
    finally:
        helpers.close()
    # a helper that stopped: the server is opened here instead
    helpers = staging._Helpers()
    helpers.close()
    h = R.ServerHandle(g.containers, g.optional, helpers)
    assert h.summary()['usable'] and h.local is not None


def test_staging_writes_the_parity_report(tmp_path, monkeypatch):
    """A build's staging in check mode: the culled cache as with xEdit alone, and the report."""
    exe, data, docs, local = install(tmp_path)
    _setup_env(monkeypatch, docs, local)
    (data / 'Test.esm').write_bytes(TC.world_plugin(TC.refr(0xA1, TC.BOX, (1000, 2010, 0), (0, 0, np.pi / 2))))
    (data / 'meshes' / 'test').mkdir(parents=True)
    (data / 'meshes' / 'test' / 'box.nif').write_bytes(TC.box_nif())
    plugins_txt = local / 'Fallout4' / 'Plugins.txt'
    plugins_txt.write_bytes(plugins_txt.read_bytes() + b'*Test.esm\r\n')
    plugins, dpath, containers = _xedit_view(exe, data, docs, local)
    gids = tmp_path / 'gid'
    TC.lattice_cache(gids, 0, 0)
    out = {}
    for mode in ('xedit', 'check', 'own'):
        root = tmp_path / mode
        stage = root / '_staging'
        x = XEdit(stage, plugins, dpath, containers)
        monkeypatch.setattr(staging, 'open_copy_session', lambda *a, _x=x: _x)
        staged = staging.stage_active_assets(
            str(exe), 'x.pas', gids, stage, cull=staging.CullRequest(workers=1), resources=mode
        )
        out[mode] = (staged, root, x)
    for mode in ('check', 'own'):
        a, b = out['xedit'][0], out[mode][0]
        assert a.cull_report['culled'] == b.cull_report['culled'] > 0
        for f in sorted(Path(a.gid_dir).glob('*.gid')):
            assert f.read_bytes() == (Path(b.gid_dir) / f.name).read_bytes()
    report = json.loads((out['check'][1] / R.REPORT_NAME).read_text(encoding='utf-8'))
    assert (
        report['mode'] == 'check' and report['verdict']['data_path'] == 'same' and report['verdict']['meshes'] == 'same'
    )
    assert out['check'][0].resource_reader['parity'] == report['verdict']
    assert out['own'][0].resource_reader['xedit_started'] is False and not out['own'][2].calls
    assert out['xedit'][0].resource_reader == {'mode': 'xedit'}


# ------------------------------------------------------------------ the setting
def test_the_game_files_setting(tmp_path, monkeypatch):
    import webui

    from fo4grasslod import cli

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    base = {'fo4edit': str(fo4), 'generate_gid': True}
    cmd, _ = webui._validate_payload(base)
    assert cmd[cmd.index('--resource-reader') + 1] == 'own'  # the default
    for mode in ('check', 'own', 'xedit'):
        cmd, _ = webui._validate_payload({**base, 'resource_reader': mode})
        assert cmd[cmd.index('--resource-reader') + 1] == mode
    cmd, _ = webui._validate_payload({**base, 'resource_reader': 'nonsense'})
    assert cmd[cmd.index('--resource-reader') + 1] == 'own'
    assert 'id="resource_reader"' in webui.HTML and '<option value="own" selected>' in webui.HTML
    help_text = json.loads((Path(cli.__file__).parent / 'data' / 'help.json').read_text(encoding='utf-8'))
    assert help_text['resource_reader']['default'] == 'own'
    # the CLI passes it on
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(cli, 'run_full_build', fake_build, raising=False)
    import fo4grasslod.pipeline as P

    monkeypatch.setattr(P, 'run_full_build', fake_build)
    with pytest.raises((Stop, SystemExit)):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--resource-reader', 'own', '--output', str(tmp_path / 'o')])
    assert seen.get('resource_reader') == 'own'
    seen.clear()  # without the flag: the default
    with pytest.raises((Stop, SystemExit)):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--output', str(tmp_path / 'o')])
    assert seen.get('resource_reader') == 'own'


def test_generation_and_culling_with_the_own_reader(tmp_path, monkeypatch):
    """Culling after generation in every mode: the collision meshes come from the archive
    reader (on the built-in reader's index when its archive list is xEdit's), and the culled cache is
    the one xEdit alone gives."""
    from fo4grasslod import grassgen

    exe, data, docs, local = install(tmp_path)
    _setup_env(monkeypatch, docs, local)
    (data / 'Test.esm').write_bytes(TC.world_plugin(TC.refr(0xA1, TC.BOX, (1000, 2010, 0), (0, 0, np.pi / 2))))
    ba2(data / 'Test - Main.ba2', [('meshes\\test\\box.nif', TC.box_nif())])
    plugins_txt = local / 'Fallout4' / 'Plugins.txt'
    # (an active ghosted plugin is not in Data under its name: the reader would leave it to xEdit)
    plugins_txt.write_bytes(plugins_txt.read_bytes().replace(b'*Ghost.esp', b'Ghost.esp') + b'*Test.esm\r\n')
    plugins, dpath, containers = _xedit_view(exe, data, docs, local)
    monkeypatch.setattr(grassgen, 'grass_cells', lambda _state: [(0, 0, 0.0, None)])

    def generate(
        session,
        stage,
        request,
        order,
        *,
        timings=None,
        before_generate=None,
        meshes_out=None,
        pool=None,
        world='Commonwealth',
        more=None,
        reports=None,
        meter=None,
    ):
        if before_generate:
            before_generate(None)
        out = Path(stage) / 'GeneratedGrass'
        TC.lattice_cache(out, 0, 0)
        return out

    monkeypatch.setattr(staging, 'generate_grass_cache', generate)
    out = {}
    for mode in ('xedit', 'check', 'own'):
        stage = tmp_path / mode / '_staging'
        x = XEdit(stage, plugins, dpath, containers)
        monkeypatch.setattr(staging, 'open_copy_session', lambda *a, _x=x: _x)
        staged = staging.stage_active_assets(
            str(exe),
            'x.pas',
            '',
            stage,
            generate=staging.GenerateRequest(workers=1),
            cull=staging.CullRequest(workers=1),
            resources=mode,
        )
        out[mode] = (staged, x)
    ref = out['xedit'][0]
    for mode in ('check', 'own'):
        s = out[mode][0]
        assert s.cull_report['culled'] == ref.cull_report['culled'] > 0
        assert s.cull_report['mesh_reader']['reader'] == 'archives', s.cull_report['mesh_reader']
        for f in sorted(Path(ref.gid_dir).glob('*.gid')):
            assert f.read_bytes() == (Path(s.gid_dir) / f.name).read_bytes()
    assert out['check'][0].cull_report['mesh_reader']['checked'] > 0
    assert out['own'][0].cull_report['mesh_reader']['checked'] == 0 and not out['own'][1].calls
    verdict = out['check'][0].resource_reader['parity']
    assert verdict['meshes'] == 'same' and verdict['load_order'] == 'same' and verdict['archives'] == 'same'
