"""Grass cache generation: plugin reading, placement, writer, staging hook."""

from __future__ import annotations

import json
import struct
import zlib

import numpy as np
import pytest

from fo4grasslod import grassgen
from fo4grasslod.gid import read_gid, validate_cell

WORLD_ID = 0x0000003C
GRAS_ID = 0x00000800
LTEX_ID = 0x00000801
CELL_ID = 0x00000802
LAND_ID = 0x00000803


def generate_cell(cx, cy, land, ltex, grass, water, st):
    """grassgen.generate_cell_arrays as lists: {form id: (Grass, [blades of quadrant 0..3])},
    in the order the engine registers the types."""
    return {
        fid: (g, [q.tolist() for q in quads])
        for fid, (g, quads) in grassgen.generate_cell_arrays(cx, cy, land, ltex, grass, water, st).items()
    }


def sub(typ: bytes, data: bytes) -> bytes:
    return typ + struct.pack('<H', len(data)) + data


def record(typ: bytes, fid: int, data: bytes, flags: int = 0, compress: bool = False) -> bytes:
    if compress:
        data = struct.pack('<I', len(data)) + zlib.compress(data)
        flags |= grassgen.COMPRESSED
    return typ + struct.pack('<IIIIHH', len(data), flags, fid, 0, 131, 0) + data


def group(label: bytes | int, gtype: int, body: bytes) -> bytes:
    lab = label if isinstance(label, bytes) else struct.pack('<I', label)
    return b'GRUP' + struct.pack('<I', 24 + len(body)) + lab + struct.pack('<iHHHH', gtype, 0, 0, 0, 0) + body


def tes4(masters=(), flags: int = 0) -> bytes:
    data = sub(b'HEDR', struct.pack('<fiI', 1.0, 0, 0x800))
    for m in masters:
        data += sub(b'MAST', m.encode() + b'\0') + sub(b'DATA', b'\0' * 8)
    return record(b'TES4', 0, data, flags)


def gras(fid: int, density: int, position_range=20.0) -> bytes:
    data = sub(b'EDID', b'TestGrass\0') + sub(b'MODL', b'Landscape\\Grass\\TestGrass.nif\0')
    data += sub(b'DATA', struct.pack('<BBBBHHIffffB3x', density, 0, 60, 0, 0, 0, 0, position_range, 0.3, 0.2, 50.0, 4))
    return record(b'GRAS', fid, data)


def land_record() -> bytes:
    deltas = np.zeros((33, 33), np.int8)
    deltas[:, 1:] = 1  # rises 8 units per vertex to the east
    vhgt = struct.pack('<f', 10.0) + deltas.tobytes() + b'\0\0\0'
    vnml = np.tile(np.array([0, 0, 127], np.int8), (33, 33, 1)).tobytes()
    vclr = np.full((33, 33, 3), 255, np.uint8).tobytes()
    data = sub(b'DATA', struct.pack('<I', 0x1F)) + sub(b'VNML', vnml) + sub(b'VHGT', vhgt) + sub(b'VCLR', vclr)
    for q in range(4):
        data += sub(b'BTXT', struct.pack('<IBBh', LTEX_ID, q, 0, -1))
    return record(b'LAND', LAND_ID, data, compress=True)


def master_plugin() -> bytes:
    body = tes4()
    body += group(b'GRAS', 0, gras(GRAS_ID, 40))
    body += group(
        b'LTEX', 0, record(b'LTEX', LTEX_ID, sub(b'EDID', b'LTest\0') + sub(b'GNAM', struct.pack('<I', GRAS_ID)))
    )
    world = record(b'WRLD', WORLD_ID, sub(b'EDID', b'Commonwealth\0') + sub(b'DNAM', struct.pack('<ff', 0.0, -5000.0)))
    cell = record(b'CELL', CELL_ID, sub(b'DATA', b'\2\0') + sub(b'XCLC', struct.pack('<iiI', 2, 3, 0)))
    children = group(CELL_ID, 6, group(CELL_ID, 9, land_record()))
    body += group(b'WRLD', 0, world + group(WORLD_ID, 1, cell + children))
    return body


def override_plugin() -> bytes:
    # A light plugin overriding the grass density, as a grass mod does.
    return tes4(('Test.esm',), flags=grassgen.LIGHT_FLAG) + group(b'GRAS', 0, gras(GRAS_ID, 80))


@pytest.fixture()
def data_dir(tmp_path):
    d = tmp_path / 'Data'
    d.mkdir()
    (d / 'Test.esm').write_bytes(master_plugin())
    (d / 'Override.esp').write_bytes(override_plugin())
    return d


def test_random_table_matches_the_engine():
    assert [round(x, 5) for x in grassgen.TABLE[:3]] == [0.41702, 0.99717, 0.72032]


def test_remap_full_and_light_plugins():
    table = [(False, 0), (True, 2)]
    assert grassgen.remap(0x00012345, table) == 0x00012345
    assert grassgen.remap(0x01000ABC, table) == 0xFE002ABC
    assert grassgen.remap(0x00000801, [(False, 0x13)]) == 0x13000801


def test_load_order_overrides_and_generation(data_dir, tmp_path):
    names = ['Test.esm', 'Override.esp']
    paths = {n.lower(): str(data_dir / n) for n in names}
    state = grassgen.read_load_order(names, paths, log=lambda m: None)
    assert state.plugins == [('Test.esm', '00'), ('Override.esp', 'FE000')]
    assert state.grass[GRAS_ID].density == 80 and state.default_water == -5000.0
    jobs = grassgen.grass_cells(state)
    assert [(j[0], j[1]) for j in jobs] == [(2, 3)]
    out = tmp_path / 'out'
    report = grassgen.generate_cache(state, out, grassgen.GrassSettings(), {}, workers=1, log=lambda m: None)
    cell = read_gid(out / 'Commonwealthx0002y0003.gid')
    validate_cell(cell)
    (g,) = cell.groups
    a = g.instances
    # 12x12 lattice per 256-unit patch, 16x16 patches, density 0.8: about 29,500 blades
    assert 27000 < len(a) < 32000 and report['blades'] == len(a)
    assert g.form_id == GRAS_ID and g.fit_to_slope and g.model_path == 'Landscape\\Grass\\TestGrass.nif'
    # z on the plane: 80 + x / 16 (offset 10 * 8, then 8 units per 128)
    assert np.allclose(a[:, 2], 80.0 + a[:, 0] / 16.0, atol=1.0)
    assert np.all(np.abs(a[:, 13]) <= 0.3 + 1e-3)


def test_staging_hook_generates_into_staging(data_dir, tmp_path, monkeypatch):
    from fo4grasslod import staging
    from fo4grasslod.xedit_stage import CopyResult

    class Session:
        def __init__(self):
            self.copied = []

        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm', 'Override.esp'), str(data_dir))

        def copy(self, resources, allow_missing=False):
            self.copied += list(resources)
            return CopyResult((), tuple(resources))

    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    s = Session()
    out = staging.generate_grass_cache(s, tmp_path / 'stage', staging.GenerateRequest(workers=1))
    assert out == tmp_path / 'stage' / 'GeneratedGrass'
    assert (out / 'Commonwealthx0002y0003.gid').is_file()
    report = json.loads((out / 'generation_report.json').read_text(encoding='utf-8'))
    assert [p['name'] for p in report['plugins']] == ['Test.esm', 'Override.esp']
    assert 'meshes\\landscape\\grass\\testgrass.nif' in [x.lower() for x in s.copied]


def test_ini_settings(tmp_path):
    (tmp_path / 'Fallout4.ini').write_text('[Grass]\niMinGrassSize=40\n', encoding='utf-8')
    (tmp_path / 'Fallout4Custom.ini').write_text(
        '[Display]\nx=1\n[Grass]\niMaxGrassTypesPerTexure=5 ; more\n', encoding='utf-8'
    )
    st = grassgen.read_grass_settings(tmp_path)
    assert (st.min_grass_size, st.max_types_per_texture, st.texture_pct_threshold) == (40, 5, 0.005)
    assert len(st.sources) == 2


def test_webui_generate_option(tmp_path, monkeypatch):
    import webui

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    cmd, _ = webui._validate_payload({'fo4edit': str(fo4), 'gids': '', 'generate_gid': True})
    assert '--generate-gid' in cmd and '--gids' not in cmd
    with pytest.raises(ValueError):
        webui._validate_payload({'fo4edit': str(fo4), 'gids': ''})


def test_load_order_job_round_trip(tmp_path):
    from fo4grasslod import xedit_stage as xs

    job = tmp_path / 'job.txt'
    xs.write_copy_job(job, (), load_order=True)
    assert 'LOADORDER=1' in job.read_text(encoding='utf-8-sig')
    res = tmp_path / 'res.txt'
    res.write_text('DATAPATH=C:\\Game\\Data\\\nPLUGIN=Fallout4.esm\nPLUGIN=Mod.esp\nEND=1\n', encoding='utf-8')
    r = xs.read_complete_result(res, 1)
    assert r.plugins == ('Fallout4.esm', 'Mod.esp') and r.data_path == 'C:\\Game\\Data\\'
