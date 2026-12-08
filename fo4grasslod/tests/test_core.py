from pathlib import Path
import os
import time
import pytest
import numpy as np
from PIL import Image
from fo4grasslod.geometry import CardSpec
from fo4grasslod.ba2 import Ba2Writer, norm
from reference_ba2 import read_ba2


class Entry:
    def __init__(self, archive_path: str, source_path: str):
        self.archive_path, self.source_path = archive_path, source_path


def write_ba2(output, entries):
    """A BA2 of existing files, sorted by archive path (the build streams its own with Ba2Writer)."""
    files = sorted((norm(e.archive_path), Path(e.source_path)) for e in entries)
    with Ba2Writer(output, len(files)) as w:
        for name, source in files:
            w.add(name, source.read_bytes())
        return w.close()


def test_bypass_model_families():
    from fo4grasslod.filters import bypass_model

    assert bypass_model(r'landscape\grass\GSCrackedMudGrass01.nif')
    assert bypass_model(r'landscape\grass\SomeDebrisGrass01.nif')
    assert bypass_model(r'landscape\grass\TallKelpGrassObj01.nif')
    assert bypass_model(r'landscape/grass/tallkelpgrassobj03.nif')
    assert bypass_model(r'landscape\grass\grassphalt01.nif')
    assert bypass_model(r'landscape\grass\Grassphalt03.nif')
    # defaults add rock, rubble and every kelp.
    assert bypass_model(r'landscape\grass\gsrubblegrass01.nif')
    assert bypass_model(r'landscape\grass\redkelpgrassobj01.nif')
    assert bypass_model(r'landscape\grass\RockGrass01.nif')
    assert bypass_model(r'landscape\grass\DLC04TrashGrass03.nif')
    assert not bypass_model(r'landscape\grass\meadowgrassobj01.nif')


def test_ba2(tmp_path):
    a = tmp_path / 'a.nif'
    b = tmp_path / 'b.nif'
    a.write_bytes(b'abc')
    b.write_bytes(b'defghi')
    z = tmp_path / 'x.ba2'
    write_ba2(z, [Entry('meshes\\a.nif', str(a)), Entry('meshes\\b.nif', str(b))])
    d = read_ba2(z)
    assert d['meshes\\a.nif'] == b'abc'
    assert d['meshes\\b.nif'] == b'defghi'


def inventory_source_cards(root):
    """Card spec of every NIF under ``root``, keyed like grass-cache model paths."""
    from fo4grasslod.source_nif import read_source_mesh

    out = {}
    for p in Path(root).rglob('*.nif'):
        rel = p.relative_to(root).as_posix().replace('/', '\\')
        if rel.lower().startswith('meshes\\'):
            rel = rel[7:]
        out[rel.lower()] = read_source_mesh(p).card
    return out


def test_material_root_texture_inheritance(tmp_path):
    from fo4grasslod.materials import MaterialRecord, resolve_material

    child = MaterialRecord(
        'materials\\child.bgsm', 'BGSM', 'materials\\root.bgsm', '', 0.2, 0.3, 2, 3, 0.5, True, 100, True, False, True
    )
    root = MaterialRecord(
        'materials\\root.bgsm', 'BGSM', '', 'textures\\root_d.dds', 9, 9, 9, 9, 1, False, 0, False, False, False
    )
    r = resolve_material('materials\\child.bgsm', {child.resource: child, root.resource: root})
    assert r.diffuse == 'textures\\root_d.dds'
    assert (r.u_offset, r.v_offset, r.u_scale, r.v_scale, r.alpha, r.alpha_ref) == (0.2, 0.3, 2, 3, 0.5, 100)


def _mat_string(s: str) -> bytes:
    b = s.encode('utf-8') + b'\0'
    import struct

    return struct.pack('<I', len(b)) + b


def _synthetic_bgsm(
    version: int = 2,
    *,
    diffuse='actors\\grass_d.dds',
    normal='n.dds',
    specular='s.dds',
    root='',
    alpha_ref=111,
    alpha_test=True,
    two_sided=True,
    tile_u=True,
    tile_v=False,
    specular_enabled=True,
    specular_color=(1.0, 1.0, 1.0),
    specular_mult=1.0,
    smoothness=1.0,
    fresnel=5.0,
    wet=(-1.0, -1.0, -1.0, -1.0, -1.0, -1.0),
) -> bytes:
    """Small test serializer mirroring Material-Editor BGSM.Serialize gates."""
    import struct

    out = bytearray(b'BGSM' + struct.pack('<I', version))
    tile = (2 if tile_u else 0) | (1 if tile_v else 0)
    out += struct.pack('<I5f', tile, 0.25, 0.5, 2.0, 3.0, 0.75)
    out += struct.pack('<BIIB', 1, 6, 7, alpha_ref) + bytes([int(alpha_test)])
    out += bytes([1, 1, 0, 0, 0, int(two_sided), 0, 0, 0, 0]) + struct.pack('<f', 0.0)
    if version < 10:
        out += bytes([0]) + struct.pack('<f', 1.0)
    else:
        out += bytes([0])
    out += bytes([0])
    if version >= 6:
        out += bytes([0x3F])
    out += _mat_string(diffuse) + _mat_string(normal) + _mat_string(specular) + _mat_string('g.dds')
    if version > 2:
        for s in ('glow.dds', 'wr.dds', 'spec.dds', 'light.dds', 'flow.dds'):
            out += _mat_string(s)
        if version >= 17:
            out += _mat_string('dfa.dds')
    else:
        for s in ('env.dds', 'glow.dds', 'inner.dds', 'wr.dds', 'disp.dds'):
            out += _mat_string(s)
    out += bytes([0])  # enable editor alpha ref
    if version >= 8:
        out += bytes([0, 0, 0]) + struct.pack('<3f2f', 1, 1, 1, 0, 0)
    else:
        out += bytes([0]) + struct.pack('<ff', 2.0, 0.0) + bytes([0]) + struct.pack('<f', 0.3)
    out += (
        bytes([int(specular_enabled)])
        + struct.pack('<3f', *specular_color)
        + struct.pack('<2f', specular_mult, smoothness)
    )
    out += struct.pack('<4f', fresnel, wet[0], wet[1], wet[2])
    if version < 10:
        out += struct.pack('<f', wet[3])
    out += struct.pack('<2f', wet[4], wet[5])
    if version > 2:
        out += bytes([0])
        if version >= 9:
            out += bytes([0]) + struct.pack('<f', 0)
    out += _mat_string(root)
    out += bytes([0, 0]) + struct.pack('<f', 1) + bytes([0, 0])
    if version >= 12:
        out += struct.pack('<f', 0)
    if version >= 13:
        out += bytes([0]) + struct.pack('<3f', 0, 0, 0)
    if version < 8:
        out += bytes([0])
    out += bytes([1, 0, 1, 0, 0]) + bytes([0])
    if version < 7:
        out += bytes([0, 0])
    out += bytes([0]) + struct.pack('<3f', 0.5, 0.5, 0.5) + bytes([0, 0, 0, 0])
    if version < 3:
        out += struct.pack('<5f', -0.5, 10, 1, 1, 0)
    out += struct.pack('<f', 1)
    if version >= 1:
        out += bytes([0])
    if version >= 3:
        out += bytes([0])
    return bytes(out)


def test_bgsm_parser_versions_and_root_inheritance():
    from fo4grasslod.bgsm import parse_bgsm_bytes
    from fo4grasslod.materials import resolve_material

    for v in (2, 8, 9, 10, 12, 13, 17, 20):
        p = parse_bgsm_bytes(_synthetic_bgsm(v), r'materials\child.bgsm')
        r = p.record
        assert p.bytes_consumed > 0 and p.version == v
        assert r.diffuse == r'textures\actors\grass_d.dds'
        assert r.normal == r'textures\n.dds' and r.specular == r'textures\s.dds'
        assert (r.u_offset, r.v_offset, r.u_scale, r.v_scale, r.alpha) == (0.25, 0.5, 2.0, 3.0, 0.75)
        assert r.alpha_test and r.alpha_ref == 111 and r.two_sided and r.tile_u and not r.tile_v
    child = parse_bgsm_bytes(
        _synthetic_bgsm(
            2,
            diffuse='',
            normal='',
            specular='',
            root=r'root.bgsm',
            specular_color=(0.9, 0.8, 0.7),
            specular_mult=0.6,
            smoothness=0.32,
            fresnel=4.5,
            wet=(-1, -1, -1, -1, -1, -1),
        ),
        r'materials\child.bgsm',
    ).record
    parent = parse_bgsm_bytes(
        _synthetic_bgsm(
            2, diffuse=r'root_d.dds', normal=r'root_n.dds', specular=r'root_s.dds', wet=(0.25, 2.0, 0.3, 1.55, 1.0, 0.4)
        ),
        r'materials\root.bgsm',
    ).record
    rr = resolve_material(child.resource, {child.resource: child, parent.resource: parent})
    assert (
        rr.diffuse == r'textures\root_d.dds'
        and rr.normal == r'textures\root_n.dds'
        and rr.specular == r'textures\root_s.dds'
    )
    assert rr.alpha_ref == 111 and rr.u_scale == 2.0
    assert rr.specular_color == pytest.approx((0.9, 0.8, 0.7))
    assert rr.specular_multiplier == pytest.approx(0.6) and rr.smoothness == pytest.approx(0.32)
    assert rr.fresnel_power == pytest.approx(4.5)
    assert (
        rr.wetness_spec_scale,
        rr.wetness_spec_power_scale,
        rr.wetness_spec_minvar,
        rr.wetness_env_map_scale,
        rr.wetness_fresnel_power,
        rr.wetness_metalness,
    ) == pytest.approx((0.25, 2.0, 0.3, 1.55, 1.0, 0.4))

    # Root traversal must continue even when the leaf already supplies all texture slots.
    full_child = parse_bgsm_bytes(
        _synthetic_bgsm(2, root=r'root.bgsm', wet=(0.5, -1, 0.7, -1, -1, 0.9)), r'materials\full.bgsm'
    ).record
    full = resolve_material(full_child.resource, {full_child.resource: full_child, parent.resource: parent})
    assert (
        full.wetness_spec_scale,
        full.wetness_spec_power_scale,
        full.wetness_spec_minvar,
        full.wetness_env_map_scale,
        full.wetness_fresnel_power,
        full.wetness_metalness,
    ) == pytest.approx((0.5, 2.0, 0.7, 1.55, 1.0, 0.9))

    # Bethesda's default wet template self-references; a repeated root is a valid terminator.
    self_root = parse_bgsm_bytes(
        _synthetic_bgsm(2, root=r'default.bgsm', wet=(0.8, 1, 0.3, 1, 1.2, 0.1)), r'materials\default.bgsm'
    ).record
    self_resolved = resolve_material(self_root.resource, {self_root.resource: self_root})
    assert self_resolved.wetness_spec_scale == pytest.approx(0.8)


def test_bgsm_backlight_and_subsurface_values():
    """The values the game's lighting reads from a grass material: backlight power, and the
    subsurface switch with its rolloff (how far light wraps round the blades)."""
    import struct

    from fo4grasslod.bgsm import parse_bgsm_bytes
    from fo4grasslod.materials import resolve_material

    plain = parse_bgsm_bytes(_synthetic_bgsm(2), r'materials\a.bgsm').record
    assert plain.backlight_power == 0.0 and not plain.subsurface and plain.subsurface_rolloff == pytest.approx(0.3)
    raw = bytearray(_synthetic_bgsm(2))
    old = struct.pack('<ff', 2.0, 0.0) + bytes([0]) + struct.pack('<f', 0.3)
    at = raw.index(old)
    raw[at : at + len(old)] = struct.pack('<ff', 2.0, 1.49) + bytes([1]) + struct.pack('<f', 3.0)
    rec = parse_bgsm_bytes(bytes(raw), r'materials\a.bgsm').record
    assert rec.backlight_power == pytest.approx(1.49) and rec.subsurface
    assert rec.subsurface_rolloff == pytest.approx(3.0)
    assert not rec.back_lighting  # the game uses the power whatever this switch says
    out = resolve_material(rec.resource, {rec.resource: rec})
    assert out.subsurface and out.subsurface_rolloff == pytest.approx(3.0)
    assert out.backlight_power == pytest.approx(1.49)
    # Later file versions do not carry these values.
    late = parse_bgsm_bytes(_synthetic_bgsm(8), r'materials\a.bgsm').record
    assert not late.subsurface and late.subsurface_rolloff == 0.0 and late.backlight_power == 0.0


def test_xedit_copy_job_and_result(tmp_path):
    from fo4grasslod.xedit_stage import write_copy_job, write_session_file, parse_copy_result, read_complete_result

    job = tmp_path / 'j.txt'
    stage = tmp_path / 'stage'
    write_copy_job(job, [r'Meshes\A.NIF', r'meshes\a.nif', r'Materials\B.BGSM'])
    txt = job.read_text(encoding='utf-8-sig')
    assert txt.count('RESOURCE=') == 2 and 'meshes\\a.nif' in txt
    assert 'QUIT=1' not in txt and not job.with_name(job.name + '.tmp').exists()
    write_copy_job(job, [], quit=True)
    assert 'QUIT=1' in job.read_text(encoding='utf-8-sig')
    # Line 1 is always VERSION=, so the BOM can never be glued to a meaningful line.
    sess = tmp_path / 's.txt'
    write_session_file(sess, 'ab12', stage)
    raw = sess.read_bytes()
    assert raw.startswith(b'\xef\xbb\xbfVERSION=2\n')
    lines = sess.read_text(encoding='utf-8-sig').splitlines()
    assert lines[1] == 'TOKEN=ab12' and lines[2] == f'OUT={stage.resolve()}'
    res = tmp_path / 'r.txt'
    res.write_text('COPIED=meshes\\a.nif\nMISSING=textures\\x.dds\n')
    q = parse_copy_result(res)
    assert q.copied == (r'meshes\a.nif',) and q.missing == (r'textures\x.dds',)
    # A result counts only once the script has written its END=<n> line.
    assert read_complete_result(res, 3) is None
    res.write_text('COPIED=meshes\\a.nif\nMISSING=textures\\x.dds\nEND=2\n')
    assert read_complete_result(res, 3) is None
    res.write_text('COPIED=meshes\\a.nif\nMISSING=textures\\x.dds\nEND=3\n')
    q = read_complete_result(res, 3)
    assert q.copied == (r'meshes\a.nif',) and q.missing == (r'textures\x.dds',)
    assert read_complete_result(tmp_path / 'absent.txt', 1) is None


def test_staging_root_is_fresh_snapshot(tmp_path):
    from fo4grasslod.staging import _reset_staging_root

    stage = tmp_path / 'stage'
    stale = stage / 'materials' / 'old.bgsm'
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b'old winner')
    marker = stage / 'keep-me-not.txt'
    marker.write_text('stale')
    got = _reset_staging_root(stage)
    assert got == stage and stage.is_dir()
    assert not stale.exists() and not marker.exists()
    assert list(stage.iterdir()) == []


def test_uniform_scaling_scales_off_origin_card_center():
    from fo4grasslod.gid import GrassGroup
    from fo4grasslod.geometry import _cards_for_instances, CardSpec

    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:3] = [2048, 2048, 0]
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    inst[0, 13] = 1.0  # scale = 2
    card = CardSpec(width=10, height=20, shift_z=3, center_x=20, center_y=-5)
    uniform = GrassGroup('g.nif', 1, 0.0, False, True, False, inst)
    v, *_ = _cards_for_instances(uniform, inst, card)
    # Source origin scales: center X 20 -> 40, half-width 5 -> 10, center Y -5 -> -10.
    assert np.allclose(v[:4, 0], [30, 50, 50, 30])
    assert np.allclose(v[:4, 1], [-10, -10, -10, -10])
    nonuniform = GrassGroup('g.nif', 1, 0.0, False, False, False, inst)
    v2, *_ = _cards_for_instances(nonuniform, inst, card)
    assert np.allclose(v2[:4, 0], [15, 25, 25, 15])
    assert np.allclose(v2[:4, 1], [-5, -5, -5, -5])


def _synthetic_proxy_shape(texture=r'textures\terrain\commonwealth\objects\a.dds'):
    from fo4grasslod.geometry import ProxyShape

    v = np.array(
        [
            [-1, 0, 0],
            [1, 0, 0],
            [1, 0, 2],
            [-1, 0, 2],
            [0, -1, 0],
            [0, 1, 0],
            [0, 1, 2],
            [0, -1, 2],
        ],
        np.float32,
    )
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]] * 2, np.float32)
    n = np.array([[0, 1, 0]] * 4 + [[1, 0, 0]] * 4, np.float32)
    t = np.array([[0, 0, -1]] * 8, np.float32)
    b = np.array([[1, 0, 0]] * 4 + [[0, 1, 0]] * 4, np.float32)
    tri = np.array([[0, 1, 2], [2, 3, 0], [4, 5, 6], [6, 7, 4]], np.uint16)
    return ProxyShape('grass.nif', texture, 0, v, uv, n, t, b, tri)


def test_proxy_uses_backlight_power_one():
    import struct
    from fo4grasslod.nif_proxy import _lighting_shader_block

    b = _lighting_shader_block(0, 1)
    assert struct.unpack_from('<f', b, 104)[0] == pytest.approx(1.0)


def test_source_nif_accepts_identity_parent_and_rejects_nonidentity(tmp_path):
    import struct
    from fo4grasslod.geometry import CellProxyGeometry
    from fo4grasslod.nif_proxy import build_proxy_nif
    from fo4grasslod.nif_header import split_blocks
    from fo4grasslod.source_nif import read_source_mesh

    proxy = CellProxyGeometry(0, 0, [_synthetic_proxy_shape()])
    data, _ = build_proxy_nif(proxy)
    p = tmp_path / 'source.nif'
    p.write_bytes(data)
    mesh = read_source_mesh(p)
    assert mesh.direct_diffuse.lower() == r'textures\terrain\commonwealth\objects\a.dds'
    h, blocks, end = split_blocks(data)
    root_off = blocks[0][2]
    bad = bytearray(data)
    struct.pack_into('<f', bad, root_off + 16, 10.0)
    p.write_bytes(bad)
    with pytest.raises(ValueError, match='non-identity parent node transform'):
        read_source_mesh(p)


def test_source_nif_rejects_mixed_per_shape_appearance(tmp_path):
    from fo4grasslod.geometry import CellProxyGeometry
    from fo4grasslod.nif_proxy import build_proxy_nif
    from fo4grasslod.source_nif import read_source_mesh

    a = _synthetic_proxy_shape(r'textures\terrain\commonwealth\objects\a.dds')
    b = _synthetic_proxy_shape(r'textures\terrain\commonwealth\objects\b.dds')
    b.part_index = 1
    data, _ = build_proxy_nif(CellProxyGeometry(0, 0, [a, b]))
    p = tmp_path / 'mixed.nif'
    p.write_bytes(data)
    with pytest.raises(ValueError, match='differing per-shape appearance state'):
        read_source_mesh(p)


def _fake_xedit_factory(
    resources, *, load_delay=0.0, stay_open=False, vanish_on_job=None, deaf=False, hang_after=None, split_result=False
):
    """Popen stand-in that behaves like FO4Edit.exe running FO4GrassLOD_Copy.pas.

    It follows the same session protocol as the Pascal script: read the session file,
    then serve job 1, 2, 3, ... until a job contains QUIT=1.
      stay_open      keep "running" after QUIT (xEdit builds that ignore -autoexit)
      vanish_on_job  the process of the FIRST launch exits when that job arrives, unanswered
      deaf           never answer anything (xEdit stuck before the script starts)
      hang_after     first launch stops answering after that many jobs but stays open
      split_result   write each result in two steps, END=<n> last
    """
    import subprocess
    import threading
    import time as _time
    from fo4grasslod import xedit_stage as xs
    from fo4grasslod.materials import norm_asset

    class FakeXEdit:
        instances = []

        def __init__(self, cmd, cwd=None):
            self.cmd = list(cmd)
            self.cwd = Path(cwd)
            self.returncode = None
            self.index = len(FakeXEdit.instances)
            self.pid = 4000 + self.index
            self.events = []
            self.jobs = []
            self._stop = threading.Event()
            self._exited = threading.Event()
            FakeXEdit.instances.append(self)
            threading.Thread(target=self._run, daemon=True).start()

        def _exit(self, rc):
            if self.returncode is None:
                self.returncode = rc
            self._exited.set()

        def _run(self):
            scripts = self.cwd / 'Edit Scripts'
            if self._stop.wait(load_delay):
                return
            if deaf:
                self._stop.wait()
                return
            sess = dict(
                x.split('=', 1) for x in (scripts / xs.SESSION_NAME).read_text(encoding='utf-8-sig').splitlines()
            )
            token = sess['TOKEN']
            out = Path(sess['OUT'])
            seq = 1
            while not self._stop.is_set():
                job = xs.job_path(scripts, token, seq)
                if not job.exists():
                    self._stop.wait(0.005)
                    continue
                if self.index == 0 and vanish_on_job == seq:
                    self._exit(0)
                    return
                if self.index == 0 and hang_after is not None and seq > hang_after:
                    self._stop.wait()
                    return
                lines = job.read_text(encoding='utf-8-sig').splitlines()
                names = [x[9:] for x in lines if x.startswith('RESOURCE=')]
                res = []
                for name in names:
                    k = norm_asset(name)
                    if k in resources:
                        p = out / Path(*k.split('\\'))
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(resources[k])
                        res.append('COPIED=' + name)
                    else:
                        res.append('MISSING=' + name)
                target = xs.result_path(scripts, token, seq)
                if split_result:
                    target.write_text('\n'.join(res) + '\n', encoding='utf-8')
                    _time.sleep(0.05)
                target.write_text('\n'.join(res + [f'END={seq}']) + '\n', encoding='utf-8')
                self.jobs.append((seq, tuple(names), 'QUIT=1' in lines))
                if 'QUIT=1' in lines:
                    break
                seq += 1
            if stay_open:
                self._stop.wait()
                return
            self._exit(0)

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if not self._exited.wait(timeout):
                raise subprocess.TimeoutExpired(self.cmd, timeout)
            return self.returncode

        def terminate(self):
            self.events.append('terminate')
            self._stop.set()
            self._exit(1)

        def kill(self):
            self.events.append('kill')
            self._stop.set()
            self._exit(1)

    return FakeXEdit


def _xedit_fixture(tmp_path, monkeypatch, resources, **behaviour):
    from fo4grasslod import xedit_stage as xs

    exe = tmp_path / 'FO4Edit.exe'
    exe.write_bytes(b'')
    helper = tmp_path / 'helper.pas'
    helper.write_text('unit userscript; end.')
    stage = tmp_path / 'stage'
    stage.mkdir()
    fake = _fake_xedit_factory(resources, **behaviour)
    monkeypatch.setattr(xs.subprocess, 'Popen', fake)
    monkeypatch.delenv(xs.SESSION_ENV, raising=False)
    return xs, exe, helper, stage, fake


def _leftovers(exe):
    return sorted(p.name for p in (exe.parent / 'Edit Scripts').iterdir())


def test_xedit_single_launch_serves_every_staging_pass(tmp_path, monkeypatch):
    resources = {r'meshes\a.nif': b'A', r'materials\b.bgsm': b'B', r'textures\c_d.dds': b'C'}
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, resources, load_delay=0.15)
    with xs.XEditSession(exe, helper, stage) as s:
        s.start()
        a = s.copy([r'Meshes\A.NIF'])
        b = s.copy([r'materials\b.bgsm'])
        c = s.copy([r'textures\c_d.dds', r'textures\c_n.dds'], allow_missing=True)
        assert s.copy([]).copied == ()  # nothing requested: xEdit is not involved
    assert a.copied == (r'meshes\a.nif',) and b.copied == (r'materials\b.bgsm',)
    assert c.copied == (r'textures\c_d.dds',) and c.missing == (r'textures\c_n.dds',)
    assert (stage / 'meshes' / 'a.nif').read_bytes() == b'A' and (stage / 'textures' / 'c_d.dds').read_bytes() == b'C'
    # One process did all of it, and it was told to quit rather than being killed.
    assert len(fake.instances) == 1 and s.launches == 1 and s.rounds == 3
    proc = fake.instances[0]
    assert [j[0] for j in proc.jobs] == [1, 2, 3, 4] and proc.jobs[-1] == (4, (), True)
    assert not any(j[2] for j in proc.jobs[:3]) and proc.events == []
    assert proc.cmd[1:2] == ['-FO4'] and proc.cmd[2].startswith('-script:')
    assert {'-autoload', '-autoexit', '-nobuildrefs'} <= set(proc.cmd)
    assert _leftovers(exe) == [xs.SCRIPT_NAME]


def test_xedit_finished_ui_is_closed_automatically(tmp_path, monkeypatch):
    xs, exe, helper, stage, fake = _xedit_fixture(
        tmp_path, monkeypatch, {r'meshes\landscape\grass\a.nif': b'A'}, stay_open=True
    )
    with xs.XEditSession(exe, helper, stage) as s:
        out = s.copy([r'meshes\landscape\grass\a.nif'])
    assert out.copied == (r'meshes\landscape\grass\a.nif',)
    # The script acknowledged QUIT but the window stayed: it is closed for the user.
    assert fake.instances[0].jobs[-1][2] is True and fake.instances[0].events == ['terminate']
    assert _leftovers(exe) == [xs.SCRIPT_NAME]


def test_xedit_single_round_session_uses_one_isolated_launch(tmp_path, monkeypatch):
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, {r'meshes\a.nif': b'A'})

    def one_round(resources):
        with xs.XEditSession(exe, helper, stage, persistent=False) as session:
            return session.copy(resources)

    out = one_round([r'meshes\a.nif'])
    assert out.copied == (r'meshes\a.nif',) and len(fake.instances) == 1
    # The job already carries QUIT=1, so this mode never waits inside the script.
    assert fake.instances[0].jobs == [(1, (r'meshes\a.nif',), True)]
    with pytest.raises(FileNotFoundError, match='xEdit could not resolve'):
        one_round([r'meshes\nope.nif'])


def test_xedit_session_can_be_disabled_by_environment(tmp_path, monkeypatch):
    resources = {r'meshes\a.nif': b'A', r'materials\b.bgsm': b'B'}
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, resources)
    monkeypatch.setenv(xs.SESSION_ENV, '0')
    with xs.XEditSession(exe, helper, stage) as s:
        s.start()
        assert fake.instances == []  # no early launch in one-launch-per-pass mode
        s.copy([r'meshes\a.nif'])
        s.copy([r'materials\b.bgsm'])
    assert len(fake.instances) == 2 and all(len(p.jobs) == 1 and p.jobs[0][2] for p in fake.instances)
    assert (stage / 'materials' / 'b.bgsm').read_bytes() == b'B' and _leftovers(exe) == [xs.SCRIPT_NAME]


def test_xedit_session_falls_back_when_running_xedit_disappears(tmp_path, monkeypatch):
    resources = {r'meshes\a.nif': b'A', r'materials\b.bgsm': b'B', r'textures\c.dds': b'C'}
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, resources, vanish_on_job=2)
    with xs.XEditSession(exe, helper, stage) as s:
        s.start()
        s.copy([r'meshes\a.nif'])
        s.copy([r'materials\b.bgsm'])  # first xEdit exits here without answering
        s.copy([r'textures\c.dds'])
        assert s.persistent is False
    # Pass 2 was repeated in a fresh launch and pass 3 got its own: same files, old speed.
    assert len(fake.instances) == 3 and s.rounds == 3
    assert fake.instances[1].jobs == [(1, (r'materials\b.bgsm',), True)]
    assert fake.instances[2].jobs == [(1, (r'textures\c.dds',), True)]
    for rel, data in ((('meshes', 'a.nif'), b'A'), (('materials', 'b.bgsm'), b'B'), (('textures', 'c.dds'), b'C')):
        assert stage.joinpath(*rel).read_bytes() == data
    assert _leftovers(exe) == [xs.SCRIPT_NAME]


def test_xedit_session_falls_back_when_script_stops_answering(tmp_path, monkeypatch):
    resources = {r'meshes\a.nif': b'A', r'materials\b.bgsm': b'B'}
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, resources, hang_after=1)
    monkeypatch.setattr(xs, 'NEXT_RESULT_TIMEOUT', 0.3)
    with xs.XEditSession(exe, helper, stage) as s:
        s.copy([r'meshes\a.nif'])
        s.copy([r'materials\b.bgsm'])
    assert len(fake.instances) == 2 and fake.instances[0].events == ['terminate']
    assert (stage / 'materials' / 'b.bgsm').read_bytes() == b'B'


def test_xedit_that_never_runs_the_script_times_out_once(tmp_path, monkeypatch):
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, {r'meshes\a.nif': b'A'}, deaf=True)
    monkeypatch.setattr(xs, 'FIRST_RESULT_TIMEOUT', 0.3)
    with pytest.raises(TimeoutError, match='timed out before the copy script produced a result'):
        with xs.XEditSession(exe, helper, stage) as s:
            s.start()
            s.copy([r'meshes\a.nif'])
    # No second launch (that would only double the wait) and nothing left running.
    assert len(fake.instances) == 1 and fake.instances[0].poll() is not None
    assert _leftovers(exe) == [xs.SCRIPT_NAME]


def test_xedit_required_resource_missing_stops_xedit(tmp_path, monkeypatch):
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, {r'meshes\a.nif': b'A'})
    with pytest.raises(FileNotFoundError, match=r'xEdit could not resolve: textures\\gone_d.dds'):
        with xs.XEditSession(exe, helper, stage) as s:
            s.copy([r'meshes\a.nif'])
            s.copy([r'textures\gone_d.dds'])
    assert len(fake.instances) == 1 and fake.instances[0].poll() is not None
    assert _leftovers(exe) == [xs.SCRIPT_NAME]


def test_xedit_partial_result_is_not_accepted(tmp_path, monkeypatch):
    resources = {r'meshes\a.nif': b'A', r'meshes\b.nif': b'B'}
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, resources, split_result=True)
    with xs.XEditSession(exe, helper, stage) as s:
        s.copy([r'meshes\a.nif'])
        out = s.copy([r'meshes\a.nif', r'meshes\b.nif'])
    assert out.copied == (r'meshes\a.nif', r'meshes\b.nif')


def test_xedit_staging_polls_startup_dialog_automation(tmp_path, monkeypatch):
    xs, exe, helper, stage, fake = _xedit_fixture(tmp_path, monkeypatch, {r'meshes\a.nif': b'A'}, load_delay=0.3)
    modal_calls = []
    monkeypatch.setattr(
        xs, '_auto_accept_xedit_startup_dialogs', lambda proc: modal_calls.append(proc.pid) or ('Module Selection',)
    )
    with xs.XEditSession(exe, helper, stage) as s:
        s.start()
        # Dialogs are confirmed while Python is still busy elsewhere, before the first copy().
        deadline = time.monotonic() + 2.0
        while not modal_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert modal_calls
        out = s.copy([r'meshes\a.nif'])
        n = len(modal_calls)
        time.sleep(0.35)
        assert len(modal_calls) <= n + 1  # watching stops once xEdit has answered
    assert out.copied == (r'meshes\a.nif',)
    assert modal_calls and all(x == 4000 for x in modal_calls)


def test_material_lookup_normalizes_bethesda_absolute_build_path():
    from types import SimpleNamespace
    from fo4grasslod.pipeline import _material_for_mesh
    from fo4grasslod.materials import MaterialRecord, norm_asset
    from fo4grasslod.staging import StagedAssets

    authored = r'C:\Projects\Fallout4\Build\PC\Data\materials\SetDressing\Rubble\RubDenseChunks02.BGSM'
    key = norm_asset(authored)
    mat = MaterialRecord(
        key,
        'BGSM',
        '',
        r'textures\setdressing\rubble\rubdensechunks02_d.dds',
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        True,
        128,
        True,
        False,
        False,
    )
    staged = StagedAssets({}, {key: mat}, {key: mat}, (mat.diffuse,))
    mesh = SimpleNamespace(material_path=authored, direct_diffuse='', path='fake.nif')
    assert _material_for_mesh(mesh, staged) is mat


def test_inline_diffuse_lookup_normalizes_bethesda_absolute_build_path():
    from types import SimpleNamespace
    from fo4grasslod.pipeline import _material_for_mesh
    from fo4grasslod.staging import StagedAssets

    authored = r'C:\Projects\Fallout4\Build\PC\Data\textures\Landscape\Grass\Example_d.dds'
    mesh = SimpleNamespace(
        material_path='',
        direct_diffuse=authored,
        path='fake.nif',
        uv_offset=(0.0, 0.0),
        uv_scale=(1.0, 1.0),
        nif_alpha_threshold=128,
    )
    staged = StagedAssets({}, {}, {}, ())
    mat = _material_for_mesh(mesh, staged)
    assert mat.diffuse == r'textures\landscape\grass\example_d.dds'


def test_worker_auto_is_ram_driven(monkeypatch):
    import fo4grasslod.workers as w

    monkeypatch.setattr(w.os, 'cpu_count', lambda: 28)
    monkeypatch.setattr(w, '_physical_memory_info_bytes', lambda: (32 * 1024**3, 24 * 1024**3))
    sel = w.choose_worker_count('auto', [100, 16213, 5000])
    assert sel.cpu_count == 28
    assert sel.chosen == 28  # RAM permits every logical CPU under the calibrated grass model.
    assert sel.reserve_fraction == 0.20
    assert sel.memory_limited_workers >= sel.chosen
    conservative = w.choose_worker_count('auto', [100, 16213, 5000], reserve_fraction=0.90)
    assert conservative.chosen == 1
    assert conservative.reserve_fraction == 0.90
    assert sel.max_cell_instances == 16213
    assert sel.pending_limit == sel.chosen * 3
    manual = w.choose_worker_count('4', [16213])
    assert manual.chosen == 4
    assert 'explicit user selection' in manual.reason


def test_texture_worker_auto_is_limited_by_ram(monkeypatch):
    import fo4grasslod.workers as w

    monkeypatch.setattr(w.os, 'cpu_count', lambda: 28)
    GiB = 1024**3
    MiB = 1024**2
    small = w.estimate_billboard_bytes(1024)
    large = w.estimate_billboard_bytes(2048)
    assert small == 192 * MiB and large == 384 * MiB
    assert w.estimate_billboard_bytes(2048, 2048 * 2048) == 448 * MiB

    # Plenty of RAM: half the logical CPUs and the number of renders are the limits.
    monkeypatch.setattr(w, '_physical_memory_info_bytes', lambda: (128 * GiB, 100 * GiB))
    assert w.choose_texture_worker_count('auto', 32, model_bytes=[small] * 32).chosen == 14
    assert [w.billboard_cpu_limit(n) for n in (1, 2, 4, 6, 8, 16, 28, 64)] == [1, 2, 4, 4, 4, 8, 14, 32]
    assert w.choose_texture_worker_count('auto', 5, model_bytes=[small] * 5).chosen == 5

    # 32 GiB machine with 8 GiB free and the 20% reserve: 1.6 GiB budget.
    monkeypatch.setattr(w, '_physical_memory_info_bytes', lambda: (32 * GiB, 8 * GiB))
    sel = w.choose_texture_worker_count('auto', 32, model_bytes=[small] * 32)
    assert sel.chosen == 8 and sel.memory_limited_workers == 8
    assert abs(sel.worker_budget_gib - 1.6) < 1e-6
    assert 'RAM-driven Auto' in sel.reason
    assert w.choose_texture_worker_count('auto', 32, model_bytes=[large] * 32).chosen == 4
    # The reserve setting is honoured: no reserve, 8 GiB budget.
    # (21 by RAM; half the CPUs, 14, is the lower limit)
    assert w.choose_texture_worker_count('auto', 32, reserve_fraction=0.0, model_bytes=[large] * 32).chosen == 14
    # Very little RAM: still one worker.
    monkeypatch.setattr(w, '_physical_memory_info_bytes', lambda: (32 * GiB, int(0.1 * GiB)))
    assert w.choose_texture_worker_count('auto', 32, reserve_fraction=0.0, model_bytes=[large] * 32).chosen == 1

    # RAM unknown: at most 4 workers.
    monkeypatch.setattr(w, '_physical_memory_info_bytes', lambda: (None, None))
    assert w.choose_texture_worker_count('auto', 32).chosen == 4

    # Explicit values obey CPU and model-count ceilings only.
    monkeypatch.setattr(w, '_physical_memory_info_bytes', lambda: (32 * GiB, 1 * GiB))
    assert w.choose_texture_worker_count('12', 32, model_bytes=[large] * 32).chosen == 12
    assert w.choose_texture_worker_count('40', 32).chosen == 28


def _flat_quad(tmp_path, alpha, nif_threshold, alpha_test):
    """A 2x2 quad facing -Y with a uniform texture of the given alpha."""
    from fo4grasslod.source_nif import SourceMesh
    from fo4grasslod.materials import MaterialRecord

    texdir = tmp_path / 'textures'
    texdir.mkdir(exist_ok=True)
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., :3] = [100, 120, 140]
    rgba[..., 3] = alpha
    Image.fromarray(rgba, 'RGBA').save(texdir / 'fake.dds', format='DDS')
    verts = np.array([[-1, 0, 0], [1, 0, 0], [1, 0, 2], [-1, 0, 2]], np.float32)
    tris = np.array([[0, 1, 2], [2, 3, 0]], np.uint32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    n = np.array([[0, 1, 0]] * 4, np.float32)
    t = np.array([[1, 0, 0]] * 4, np.float32)
    b = np.array([[0, 0, -1]] * 4, np.float32)
    mesh = SourceMesh(
        'synthetic',
        verts,
        tris,
        verts.min(0),
        verts.max(0),
        CardSpec(2, 2, 0),
        uv,
        'materials\\fake.bgsm',
        '',
        (0, 0),
        (1, 1),
        0,
        nif_threshold,
        n,
        t,
        b,
    )
    mat = MaterialRecord(
        'materials\\fake.bgsm', 'BGSM', '', 'textures\\fake.dds', 0, 0, 1, 1, 1, alpha_test, 128, False, False, False
    )
    return mesh, mat


def test_opaque_source_covers_every_fragment_with_full_alpha(tmp_path):
    from fo4grasslod.billboard import rasterize_material_maps, source_alpha_threshold

    mesh, mat = _flat_quad(tmp_path, 32, None, False)
    assert source_alpha_threshold(mesh, mat) is None
    out, _, _, _ = rasterize_material_maps(mesh, mat, tmp_path, 32, view_axis='Y')
    assert np.count_nonzero(out[..., 3] == 255) > 0
    assert not np.any((out[..., 3] > 0) & (out[..., 3] < 255))


def test_rasterize_alpha_test_uses_shape_threshold_and_outputs_coverage(tmp_path):
    from fo4grasslod.billboard import rasterize_material_maps, source_alpha_threshold

    # NIF threshold 90 overrides the material's 128, so alpha=100 passes.
    mesh, mat = _flat_quad(tmp_path, 100, 90, True)
    assert source_alpha_threshold(mesh, mat) == 90
    out, _, _, _ = rasterize_material_maps(mesh, mat, tmp_path, 32, view_axis='Y')
    assert np.count_nonzero(out[..., 3] == 255) > 0
    assert not np.any((out[..., 3] > 0) & (out[..., 3] < 255))
    # Without the NIF threshold the material's 128 rejects alpha 100.
    mesh, mat = _flat_quad(tmp_path, 100, None, True)
    out, _, _, _ = rasterize_material_maps(mesh, mat, tmp_path, 32, view_axis='Y')
    assert not out[..., 3].any()


def test_rasterize_material_maps_compiles_bgsm_specular_scalars(tmp_path):
    from PIL import Image
    from fo4grasslod.geometry import CardSpec
    from fo4grasslod.source_nif import SourceMesh
    from fo4grasslod.materials import MaterialRecord
    from fo4grasslod.billboard import rasterize_material_maps

    texdir = tmp_path / 'textures'
    texdir.mkdir()
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., :3] = [90, 140, 70]
    rgba[..., 3] = 255
    Image.fromarray(rgba, 'RGBA').save(texdir / 'fake_d.dds', format='DDS')
    Image.new('RGB', (4, 4), (40, 200, 17)).save(texdir / 'fake_s.dds', format='DDS')
    verts = np.array([[-1, 0, 0], [1, 0, 0], [1, 0, 2], [-1, 0, 2]], np.float32)
    tris = np.array([[0, 1, 2], [2, 3, 0]], np.uint32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    normals = np.array([[0, 1, 0]] * 4, np.float32)
    tangents = np.array([[1, 0, 0]] * 4, np.float32)
    bitangents = np.array([[0, 0, -1]] * 4, np.float32)
    mesh = SourceMesh(
        'synthetic',
        verts,
        tris,
        verts.min(0),
        verts.max(0),
        CardSpec(2, 2, 0),
        uv,
        'materials\\fake.bgsm',
        '',
        (0, 0),
        (1, 1),
        0,
        None,
        normals,
        tangents,
        bitangents,
    )
    mat = MaterialRecord(
        'materials\\fake.bgsm',
        'BGSM',
        '',
        r'textures\fake_d.dds',
        0,
        0,
        1,
        1,
        1,
        True,
        128,
        True,
        False,
        False,
        '',
        r'textures\fake_s.dds',
        False,
        True,
        specular_multiplier=0.5,
        smoothness=0.25,
    )
    _, _, spec, _ = rasterize_material_maps(mesh, mat, tmp_path, 32, view_axis='Y')
    visible = np.any(spec != 0, axis=2)
    assert visible.any()
    vals = np.unique(spec[visible], axis=0)
    assert vals.tolist() == [[20, 50, 17]]


def test_skipped_only_cells_do_not_break_ba2_accounting(tmp_path, monkeypatch):
    """Regression: skipped-only cells have no BA2 NIF but still count globally."""
    from fo4grasslod import pipeline as pl
    from fo4grasslod.gid import GidCell, GrassGroup
    from fo4grasslod.geometry import CardSpec

    gid_dir = tmp_path / 'gids'
    gid_dir.mkdir()
    p_active = gid_dir / 'Commonwealthx0000y0000.gid'
    p_active.write_bytes(b'x')
    p_skipped = gid_dir / 'Commonwealthx0001y0000.gid'
    p_skipped.write_bytes(b'x')

    def group(model, n):
        return GrassGroup(model, 1, 0.0, True, True, True, np.zeros((n, 14), np.float32))

    cells = {
        p_active.name: GidCell(
            str(p_active),
            p_active.name,
            0,
            0,
            [group(r'Landscape\Grass\KeepGrass.nif', 3), group(r'Landscape\Grass\TallKelpGrassObj01.nif', 2)],
        ),
        p_skipped.name: GidCell(
            str(p_skipped), p_skipped.name, 1, 0, [group(r'Landscape\Grass\DebrisRubbleObj01.nif', 5)]
        ),
    }
    monkeypatch.setattr(pl, 'read_gid', lambda p: cells[Path(p).name])

    seen = {}

    def fake_write(output, jobs, cards, selection, progress=None, excluded=frozenset(), visual=None, processes=None):
        output.write_bytes(b'fake')
        seen['jobs'] = jobs
        # Only the active cell becomes a job, so BA2-side skipped count is 2,
        # while the global skipped count is 2+5=7.
        counters = {
            'shapes': 1,
            'vertices': 24,
            'triangles': 12,
            'instances': 3,
            'skipped_instances': 2,
            'triangle_instances': 0,
            'mixed_instances': 0,
            'quad_instances': 3,
        }
        return [], counters, selection

    monkeypatch.setattr(pl, '_write_proxy_ba2', fake_write)
    monkeypatch.setattr(pl, 'scan_ba2', lambda _p: [object()])

    cards = {r'Landscape\Grass\KeepGrass.nif': CardSpec(10, 20, 0)}
    summary = pl.build_commonwealth(gid_dir, cards, tmp_path / 'out', workers=1)
    assert len(seen['jobs']) == 1
    assert summary.instances == 3
    assert summary.skipped_instances == 7


def test_dxt5_npot_mip_layout_matches_direct3d(tmp_path):
    """DDS mip extents floor-half, not ceil-half."""
    import struct
    from fo4grasslod.dds import write_dxt5_mipped

    rgba = np.zeros((47, 53, 4), np.uint8)
    rgba[4:43, 5:49, :3] = [60, 140, 70]
    rgba[4:43, 5:49, 3] = 255
    out = tmp_path / 'npot.dds'
    write_dxt5_mipped(out, rgba)
    raw = out.read_bytes()
    mip_count = struct.unpack_from('<I', raw, 28)[0]
    w, h = 53, 47
    expected = 128
    levels = 0
    while True:
        expected += max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
        levels += 1
        if w == 1 and h == 1:
            break
        w = max(1, w // 2)
        h = max(1, h // 2)
    assert mip_count == levels
    assert len(raw) == expected


def test_triangle_mips_keep_transparent_clamp_border():
    from fo4grasslod.dds import mip_chain

    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[4:60, 5:59, :3] = [80, 150, 55]
    rgba[4:60, 5:59, 3] = 255
    mips = mip_chain(rgba, transparent_border=True)
    for im in mips:
        h, w, _ = im.shape
        assert not np.any(im[0, :, 3])
        assert not np.any(im[-1, :, 3])
        assert not np.any(im[:, 0, 3])
        assert not np.any(im[:, -1, 3])


def test_adaptive_analysis_render_size_from_effective_texel_footprint(tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from fo4grasslod.materials import MaterialRecord
    from fo4grasslod.billboard import effective_source_texel_footprint, select_analysis_render_size

    tex = tmp_path / 'textures' / 'fake.dds'
    tex.parent.mkdir(parents=True)
    Image.new('RGBA', (2048, 2048), (255, 255, 255, 255)).save(tex, format='DDS')
    mat = MaterialRecord(
        r'materials\fake.bgsm', 'BGSM', '', r'textures\fake.dds', 0, 0, 1, 1, 1, True, 128, True, False, False
    )
    # Half-texture use stays at the 1024 quality floor.
    mesh = SimpleNamespace(
        uvs=np.array([[0, 0], [0.5, 0], [0, 0.5]], np.float32), triangles=np.array([[0, 1, 2]], np.uint32)
    )
    assert effective_source_texel_footprint(mesh, mat, 2048, 2048) == 1024.0
    size, w, h, eff = select_analysis_render_size(mesh, mat, tmp_path)
    assert (size, w, h, eff) == (1024, 2048, 2048, 1024.0)
    # Full-width use of the same parent needs the 2048 analysis raster.
    mesh2 = SimpleNamespace(
        uvs=np.array([[0, 0], [1, 0], [0, 1]], np.float32), triangles=np.array([[0, 1, 2]], np.uint32)
    )
    size, w, h, eff = select_analysis_render_size(mesh2, mat, tmp_path)
    assert (size, w, h, eff) == (2048, 2048, 2048, 2048.0)


def test_adaptive_analysis_clamps_non_tiled_uvs():
    from types import SimpleNamespace
    from fo4grasslod.materials import MaterialRecord
    from fo4grasslod.billboard import effective_source_texel_footprint

    mesh = SimpleNamespace(
        uvs=np.array([[-2, 0], [3, 0], [0, 1]], np.float32), triangles=np.array([[0, 1, 2]], np.uint32)
    )
    clamp = MaterialRecord('', '', '', 'x', 0, 0, 1, 1, 1, True, 128, True, False, False)
    tiled = MaterialRecord('', '', '', 'x', 0, 0, 1, 1, 1, True, 128, True, True, False)
    assert effective_source_texel_footprint(mesh, clamp, 2048, 2048) == 2048.0
    assert effective_source_texel_footprint(mesh, tiled, 2048, 2048) == 10240.0


def test_fant_keep_coverage_x4_resolver():
    from fo4grasslod.dds import resolve_fant_keep_coverage_x4

    src = np.zeros((128, 128, 4), dtype=np.uint8)
    src[24:104, 60:68, :3] = 200
    src[24:104, 60:68, 3] = 255
    out = resolve_fant_keep_coverage_x4(src, 64, 64)
    assert out.shape == (64, 64, 4)
    assert out[..., 3].max() >= 128
    assert np.count_nonzero(out[..., 3] >= 128) > 0
    assert np.isfinite(out).all()


def test_standard_crossed_card_basis_is_orthonormal_and_matches_winding():
    from fo4grasslod.gid import GrassGroup
    from fo4grasslod.geometry import _cards_for_instances, CardSpec

    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:3] = [2048, 2048, 0]
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    card = CardSpec(10, 20, 0)
    group = GrassGroup('g.nif', 1, 0.0, False, True, False, inst)
    v, uv, n, t, b, tr = _cards_for_instances(group, inst, card)
    assert np.min(np.sum(np.cross(t, b) * n, axis=1)) > 0.99999
    assert np.allclose(n[:4], [0, 1, 0], atol=1e-6)
    assert np.allclose(n[4:], [-1, 0, 0], atol=1e-6)
    for tri in tr.astype(np.int64):
        face = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
        face /= np.linalg.norm(face)
        nn = n[tri].mean(axis=0)
        nn /= np.linalg.norm(nn)
        assert np.dot(face, nn) > 0.99999


def test_secondary_arm_uses_independent_uvs():
    from fo4grasslod.gid import GrassGroup
    from fo4grasslod.geometry import _cards_for_instances, CardSpec

    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:3] = [2048, 2048, 0]
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    group = GrassGroup('g.nif', 1, 0.0, False, True, False, inst)
    a = ((0, 1), (0.4, 1), (0.4, 0), (0, 0))
    b = ((0.6, 1), (1, 1), (1, 0), (0.6, 0))
    card = CardSpec(10, 20, 0, texture_uv=a, secondary_texture_uv=b)
    _v, uv, _n, _t, _bt, _tr = _cards_for_instances(group, inst, card)
    assert np.allclose(uv[:4], a)
    assert np.allclose(uv[4:], b)


def test_proxy_wire_swaps_fo4_tangent_and_bitangent_fields():
    from fo4grasslod.gid import GrassGroup
    from fo4grasslod.geometry import _cards_for_instances, CardSpec, ProxyShape, CellProxyGeometry
    from fo4grasslod.nif_proxy import build_proxy_nif, parse_proxy_nif
    from fo4grasslod.nif_header import split_blocks

    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:3] = [2048, 2048, 0]
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    group = GrassGroup('g.nif', 1, 0.0, False, True, False, inst)
    v, uv, n, t, b, tr = _cards_for_instances(group, inst, CardSpec(10, 20, 0))
    sh = ProxyShape('g.nif', r'textures\\fo4grasslod\\g.dds', 0, v, uv, n, t, b, tr)
    data, _ = build_proxy_nif(CellProxyGeometry(0, 0, [sh]))
    parsed = parse_proxy_nif(data).shapes[0]
    # Public/read-back convention is renderer T/U and B/V.
    assert np.max(np.abs(parsed.tangents - t)) < 0.01
    assert np.max(np.abs(parsed.bitangents - b)) < 0.01
    assert np.min(np.sum(np.cross(parsed.tangents, parsed.bitangents) * parsed.normals, axis=1)) > 0.98
    # Independently inspect the first packed wire vertex. FO4 stores renderer T
    # in the split fields named Bitangent XYZ, and renderer B in NIF Tangent.
    _, blocks, _ = split_blocks(data)
    payload = next(bb for _i, typ, _o, bb in blocks if typ == 'BSTriShape')
    vb = 118
    bitx = float(np.frombuffer(payload, dtype='<f2', count=1, offset=vb + 6)[0])

    def dec(x):
        return x / 255.0 * 2.0 - 1.0

    bity = dec(payload[vb + 15])
    bitz = dec(payload[vb + 19])
    nif_tan = np.array([dec(payload[vb + 16]), dec(payload[vb + 17]), dec(payload[vb + 18])])
    assert np.allclose([bitx, bity, bitz], t[0], atol=0.01)
    assert np.allclose(nif_tan, b[0], atol=0.01)


def test_mixed_orthogonal_topology_builds_one_shape_per_arm():
    from types import SimpleNamespace
    from fo4grasslod.geometry import CardSpec, _cards_for_instances

    tri = ((0.0, 1.0), (1.0, 1.0), (0.5, 0.0))
    quad = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
    card = CardSpec(
        width=2.0,
        height=3.0,
        shift_z=0.0,
        width_x=2.0,
        width_y=2.0,
        position_uv=tri,
        texture_uv=tri,
        secondary_position_uv=quad,
        secondary_texture_uv=quad,
        topology='triangle+quad',
    )
    assert card.separate_arm_textures and card.instance_topology == 'mixed'
    inst = np.zeros((2, 14), np.float32)
    inst[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    inst[1, 0] = 50.0
    group = SimpleNamespace(uniform_scaling=True)
    both = _cards_for_instances(group, inst, card)
    y = _cards_for_instances(group, inst, card, 'y')
    x = _cards_for_instances(group, inst, card, 'x')
    assert y[0].shape == (6, 3) and y[5].shape == (2, 3) and int(y[5].max()) < 6
    assert x[0].shape == (8, 3) and x[5].shape == (4, 3) and int(x[5].max()) < 8
    # Each arm is exactly its slice of the combined card, per instance.
    v = both[0].reshape(2, 7, 3)
    assert np.array_equal(y[0].reshape(2, 3, 3), v[:, :3]) and np.array_equal(x[0].reshape(2, 4, 3), v[:, 3:])
    assert np.allclose(y[1][:3], tri) and np.allclose(x[1][:4], quad)
    # Winding survives the split: every face normal agrees with its vertex normals.
    for verts, _uv, normals, _t, _b, tris in (y, x):
        for t in tris:
            face = np.cross(verts[t[1]] - verts[t[0]], verts[t[2]] - verts[t[0]])
            assert float(np.dot(face, normals[t[0]])) > 0


def test_build_cell_result_accepts_mixed_triangle_and_quad_arms(tmp_path, monkeypatch):
    """Triangle+quad proxy instances are valid; each arm is its own shape and texture."""
    from fo4grasslod import pipeline as pl
    from fo4grasslod.geometry import CardSpec
    from fo4grasslod.gid import GidCell, GrassGroup

    tri = ((0.0, 1.0), (1.0, 1.0), (0.5, 0.0))
    quad = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
    card = CardSpec(
        width=2.0,
        height=3.0,
        shift_z=0.0,
        width_x=2.0,
        width_y=2.0,
        position_uv=tri,
        texture_uv=tri,
        secondary_position_uv=quad,
        secondary_texture_uv=quad,
        topology='triangle+quad',
    )
    inst = np.zeros((2, 14), np.float32)
    inst[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    group = GrassGroup(r'Landscape\\Grass\\Mixed.nif', 1, 0.0, True, True, True, inst)
    cell = GidCell('synthetic', 'Commonwealthx0000y0000.gid', 0, 0, [group])
    gid = tmp_path / 'Commonwealthx0000y0000.gid'
    gid.write_bytes(b'x')
    monkeypatch.setattr(pl, 'read_gid', lambda _p: cell)
    monkeypatch.setattr(pl, 'validate_cell', lambda _c: None)
    job = pl._CellJob(0, str(gid), 'meshes\\terrain\\Commonwealth\\Objects\\Commonwealth.4.0.0.bto', 2)
    result = pl._build_cell_result(job, {r'Landscape\\Grass\\Mixed.nif': card})
    assert result.instances == 2
    assert result.shapes == 2
    assert result.triangle_instances == 0
    assert result.mixed_instances == 2
    assert result.quad_instances == 0
    assert result.vertices == 14
    assert result.triangles == 6


def test_configurable_bypass_model_tokens(monkeypatch):
    from fo4grasslod import filters

    old = filters.BYPASS_MODEL_TOKENS
    old_env = os.environ.get('FO4GRASSLOD_SKIP_GENERATION')
    try:
        assert filters.configure_bypass_model_tokens(['Mud', ' custom ', 'mud']) == ('mud', 'custom')
        assert filters.bypass_model(r'landscape\grass\GSCrackedMudGrass01.nif')
        assert filters.bypass_model(r'landscape\grass\my_custom_grass.nif')
        assert not filters.bypass_model(r'landscape\grass\SomeDebrisGrass01.nif')
        assert filters.configure_bypass_model_tokens([]) == ()
        assert not filters.bypass_model(r'landscape\grass\GSCrackedMudGrass01.nif')
    finally:
        filters.BYPASS_MODEL_TOKENS = old
        if old_env is None:
            os.environ.pop('FO4GRASSLOD_SKIP_GENERATION', None)
        else:
            os.environ['FO4GRASSLOD_SKIP_GENERATION'] = old_env


def test_the_resolve_keeps_coverage_at_the_alpha_cutoff():
    """Both resolve paths (sizes that divide and sizes that do not) match the raster's coverage
    at the Alpha cutoff; the one for sizes that divide kept it at 128 whatever the cutoff."""
    from fo4grasslod.dds import resolve_fant_keep_coverage_x4_any

    rng = np.random.default_rng(3)
    src = np.zeros((512, 512, 4), np.uint8)
    src[..., :3] = rng.integers(0, 255, (512, 512, 3))
    yy, xx = np.mgrid[:512, :512]
    src[..., 3] = np.clip(255 * (1 - np.hypot(xx - 256, yy - 200) / 250) + rng.normal(0, 60, (512, 512)), 0, 255)
    for cutoff in (90, 170):
        target = float(np.mean(src[..., 3] >= cutoff))
        for size in ((64, 64), (64, 60)):
            matched = []
            resolve_fant_keep_coverage_x4_any(src, *size, threshold=cutoff, matched=matched)
            assert float(np.mean(matched[0] >= cutoff)) == pytest.approx(target, abs=0.004), (cutoff, size)
