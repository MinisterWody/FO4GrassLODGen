"""Other worldspaces than the Commonwealth: the load order's worldspaces, their children's
caches, LOD settings, file names per worldspace, and a build of two worldspaces."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import grassgen, lodgen, naming, pipeline, postbuild, staging, worldspaces
from fo4grasslod.gid import CellRef
from fo4grasslod.xedit_stage import CopyResult

from test_grassgen import GRAS_ID, LTEX_ID, generate_cell, gras, group, land_record, record, sub, tes4
from test_pipeline_bake import MODEL, _stage, _write_gid

COAST, MARKET, VAULT = 0x900, 0x901, 0x902


@pytest.fixture(autouse=True)
def commonwealth_files():
    """Every test leaves the Commonwealth's file names in place."""
    yield
    naming.use_world('Commonwealth')


def _world(fid, edid, *, parent=None, use=0, water=-5000.0, cells=()):
    data = sub(b'EDID', edid.encode() + b'\0') + sub(b'DNAM', struct.pack('<ff', 0.0, water))
    if parent is not None:
        data += sub(b'WNAM', struct.pack('<I', parent)) + sub(b'PNAM', bytes([use, 0]))
    body = b''
    for k, (x, y, land) in enumerate(cells):
        cid = fid * 16 + k
        body += record(b'CELL', cid, sub(b'DATA', b'\2\0') + sub(b'XCLC', struct.pack('<iiI', x, y, 0)))
        if land is not None:
            body += group(cid, 6, group(cid, 9, land))
    return record(b'WRLD', fid, data) + (group(fid, 1, body) if body else b'')


def _flat_land() -> bytes:
    """A LAND with texture layers but no height data, as on Far Harbor's open sea."""
    data = sub(b'DATA', struct.pack('<I', 0x1F))
    for q in range(4):
        data += sub(b'BTXT', struct.pack('<IBBh', LTEX_ID, q, 0, -1))
    return record(b'LAND', 0x990, data)


def _plugin() -> bytes:
    body = tes4()
    body += group(b'GRAS', 0, gras(GRAS_ID, 40))
    body += group(
        b'LTEX', 0, record(b'LTEX', LTEX_ID, sub(b'EDID', b'LTest\0') + sub(b'GNAM', struct.pack('<I', GRAS_ID)))
    )
    worlds = _world(0x3C, 'Commonwealth', cells=[(2, 3, land_record())])
    worlds += _world(COAST, 'Coast', water=-500.0, cells=[(2, 3, land_record()), (5, 5, _flat_land())])
    # a child on its parent's land and water: no land of its own
    worlds += _world(MARKET, 'Market', parent=COAST, use=0x1F, cells=[(2, 3, None), (9, 9, None)])
    # a child with nothing: no land, takes none
    worlds += _world(VAULT, 'Vault', parent=0x3C, use=0x16, cells=[(0, 0, None)])
    body += group(b'WRLD', 0, worlds)
    return body


@pytest.fixture()
def data_dir(tmp_path):
    d = tmp_path / 'Data'
    d.mkdir()
    (d / 'Test.esm').write_bytes(_plugin())
    return d


def _order(data_dir):
    names = ['Test.esm']
    return names, {n.lower(): str(data_dir / n) for n in names}


def test_the_load_orders_worldspaces(data_dir):
    worlds = worldspaces.read_worlds(*_order(data_dir))
    assert sorted(worlds) == ['coast', 'commonwealth', 'market', 'vault']
    coast, market, vault = worlds['coast'], worlds['market'], worlds['vault']
    assert (coast.plugin, coast.parent, coast.has_land) == ('Test.esm', None, True)
    assert (market.parent, market.parent_use, market.has_land) == ('Coast', 0x1F, False)
    assert (vault.parent, vault.parent_use, vault.has_land) == ('Commonwealth', 0x16, False)
    assert [w.edid for w in worldspaces.children_of(worlds, 'coast')] == ['Market']
    assert worlds['commonwealth'].name == 'Commonwealth' and coast.name == 'Coast'


def test_the_selection():
    assert worldspaces.normalize_selection(None) == ('Commonwealth',)
    assert worldspaces.normalize_selection([]) == ('Commonwealth',)
    assert worldspaces.normalize_selection(' NukaWorld, commonwealth,nukaworld ,') == ('NukaWorld', 'commonwealth')
    with pytest.raises(ValueError):
        worldspaces.normalize_selection(['..\\x'])


def test_lod_settings_and_blocks():
    fh = worldspaces.parse_lod_settings(struct.pack('<hhiii', -73, -59, 256, 4, 32))
    assert fh == worldspaces.LodSettings(-73, -59, 256, 4, 32)
    # the user's Far Harbor BTO is block (-1, 5)
    assert fh.block(-1, 5) == fh.block(0, 7) == fh.block(2, 8) == (-1, 5)
    assert fh.block(-2, 4) == (-5, 1)
    assert pipeline.lod_block(-1, 5, fh) == (-1, 5) and pipeline.lod_block(-1, 5) == (-4, 4)
    # the Commonwealth's blocks start at a multiple of 4: the same either way
    cw = worldspaces.parse_lod_settings(struct.pack('<hhiii', -96, -96, 128, 4, 32))
    assert all(pipeline.lod_block(x, y, cw) == pipeline.lod_block(x, y) for x in range(-9, 9) for y in range(-9, 9))
    assert worldspaces.parse_lod_settings(b'\0' * 8) is None


def test_land_without_heights_is_flat_at_zero(data_dir):
    names, paths = _order(data_dir)
    state = grassgen.read_load_order(names, paths, log=lambda m: None, world='Coast')
    assert state.world == 'Coast' and state.default_water == -500.0
    assert [(j[0], j[1]) for j in grassgen.grass_cells(state)] == [(2, 3), (5, 5)]
    land = grassgen.decode_land(grassgen._land_bytes(state.cells[(5, 5)].land), state.cells[(5, 5)].land.table)
    assert not land.heights.any() and land.normals is None and land.colors is None
    groups = generate_cell(5, 5, land, state.ltex, state.grass, -500.0, grassgen.GrassSettings())
    (_g, quads) = groups[GRAS_ID]
    blades = np.array([b for q in quads for b in q])
    assert len(blades) > 1000 and not blades[:, 2].any()


def _session(data_dir):
    class Session:
        copied: list = []

        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data_dir))

        def copy(self, resources, allow_missing=False):
            self.copied += list(resources)
            return CopyResult((), tuple(resources))

    return Session()


def test_other_worldspaces_and_children_are_generated(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    names, paths = _order(data_dir)
    info = worldspaces.read_worlds(names, paths)
    plan = []
    for w in ('Coast',):
        plan.append((w, None, 0))
        plan += [(c.edid, w, c.parent_use) for c in worldspaces.children_of(info, w)]
    reports: dict = {}
    out = staging.generate_grass_cache(
        _session(data_dir),
        tmp_path / 'stage',
        staging.GenerateRequest(workers=1, report_dir=str(tmp_path)),
        world='Commonwealth',
        more=lambda: plan,
        reports=reports,
    )
    files = sorted(p.name for p in out.glob('*.gid'))
    assert files == [
        'Coastx0002y0003.gid',
        'Coastx0005y0005.gid',
        'Commonwealthx0002y0003.gid',
        'Marketx0002y0003.gid',
    ]
    # the child's cell on its parent's land, with its parent's water: the parent's very blades
    assert (out / 'Marketx0002y0003.gid').read_bytes() == (out / 'Coastx0002y0003.gid').read_bytes()
    assert sorted(reports) == ['Coast', 'Commonwealth', 'Market']
    market = json.loads((tmp_path / 'generation_report_Market.json').read_text(encoding='utf-8'))
    assert market['worldspace'] == 'Market' and market['parent'] == 'Coast' and market['default_water_height'] == -500.0
    assert json.loads((tmp_path / 'generation_report.json').read_text(encoding='utf-8'))['worldspace'] == 'Commonwealth'


def test_the_plan_of_worldspaces(data_dir):
    names, paths = _order(data_dir)
    info = staging._WorldInfo(staging._LoadOrder(names, paths, None))
    # the first worldspace's children first (Vault has no land and takes none: left out)
    assert info.plan(('Commonwealth', 'Coast')) == [('Coast', None, 0), ('Market', 'Coast', 0x1F)]
    assert info.plan(('Coast',)) == [('Market', 'Coast', 0x1F)]
    assert info.get('coast').plugin == 'Test.esm'


def test_names_per_worldspace(tmp_path):
    assert (
        naming.atlas_texture()
        == naming.ATLAS_TEXTURE
        == r'textures\terrain\commonwealth\objects\Commonwealth.Grass.dds'
    )
    # xLODGen's object LOD folder (its own atlas: Commonwealth.Objects.dds); the folders are in
    # lower case, the atlas's name has the editor ID as written
    assert naming.texture_folder() == 'textures\\terrain\\commonwealth\\objects\\'
    assert naming.world_id() == 'Commonwealth' and naming.world_folder() == 'commonwealth'
    assert naming.shared_normal_texture() == naming.ATLAS_TEXTURE[:-4] + '_n.dds'
    assert naming.shared_specular_texture() == naming.ATLAS_TEXTURE[:-4] + '_s.dds'
    assert naming.runtime_texture_path(r'Landscape\Grass\Fern01.nif', 'x').startswith(naming.texture_folder())
    assert naming.cells_folder() == 'fo4grasslod\\commonwealth\\cells\\'
    assert lodgen.options_name() == lodgen.OPTIONS_NAME == 'FO4LODGen_Fallout4_Commonwealth_Options.txt'
    assert pipeline.world_options_name('DLC03FarHarbor') == 'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt'
    assert pipeline.world_options_name('NukaWorld') == 'FO4LODGen_DLCNukaWorld_NukaWorld_Options.txt'
    assert pipeline.world_options_name('MyWorld', 'My Mod.esp') == 'FO4LODGen_My Mod_MyWorld_Options.txt'
    with pytest.raises(ValueError):
        pipeline.world_options_name('MyWorld')
    assert pipeline.build_ba2_name() == 'FO4GrassLOD_Build.ba2'
    assert pipeline.build_ba2_name('NukaWorld') == 'FO4GrassLOD_Build_NukaWorld.ba2'
    naming.use_world('DLC03FarHarbor')
    assert naming.world_id() == 'DLC03FarHarbor' and naming.world_folder() == 'dlc03farharbor'
    assert naming.atlas_texture() == r'textures\terrain\dlc03farharbor\objects\DLC03FarHarbor.Grass.dds'
    assert naming.shared_normal_texture() == r'textures\terrain\dlc03farharbor\objects\DLC03FarHarbor.Grass_n.dds'
    assert naming.proxy_archive_path(CellRef('DLC03FarHarborx0003y0005.gid', -1, 5)) == (
        r'meshes\fo4grasslod\dlc03farharbor\cells\DLC03FarHarborx0003y0005.nif'
    )
    # xLODGen's options file of the worldspace, with its pass-through mask
    opts = tmp_path / 'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt'
    lodgen.write_options(opts, tmp_path / 'b.ba2', [CellRef('DLC03FarHarborx0003y0005.gid', -1, 5)], passthru=True)
    lines = opts.read_text(encoding='utf-8').splitlines()
    assert lines[1] == r'PassThruMeshMask=fo4grasslod\dlc03farharbor\cells' + '\\'
    assert lines[2].endswith(r'meshes\fo4grasslod\dlc03farharbor\cells\DLC03FarHarborx0003y0005.nif' + '\t\t\t')


def test_every_options_file_is_installed_and_removed(tmp_path):
    exe = tmp_path / 'xLODGen' / 'xLODGenx64.exe'
    exe.parent.mkdir()
    exe.write_bytes(b'x')
    made = []
    for world, plugin in (('Commonwealth', 'Fallout4.esm'), ('NukaWorld', 'DLCNukaWorld.esm')):
        naming.use_world(world)
        p = tmp_path / 'gen' / pipeline.world_options_name(world, plugin)
        lodgen.write_options(
            p, tmp_path / 'gen' / pipeline.build_ba2_name(world), [CellRef('x0y0.gid', 0, 0)], passthru=True
        )
        made.append(postbuild.install_xlodgen_options(exe, p))
    assert [p.name for p in made] == [
        'FO4LODGen_Fallout4_Commonwealth_Options.txt',
        'FO4LODGen_DLCNukaWorld_NukaWorld_Options.txt',
    ]
    foreign = exe.parent / 'Edit Scripts' / 'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt'
    foreign.write_text('the user wrote this\n', encoding='utf-8')
    assert sorted(postbuild.remove_xlodgen_options(exe)) == sorted(made)
    assert not any(p.exists() for p in made) and foreign.exists()


def _two_world_build(tmp_path, monkeypatch, worlds, workers=1, early=False, patches=False, **kwargs):
    """A build of ``worlds`` from a small cache with staging faked; ``early``: staging tells
    on_meshes (so LOD density can start before the bakes); ``patches``: each worldspace's
    densest cells are staged (so the Compare view's patches are written)."""
    gids = tmp_path / 'gids'
    gids.mkdir(parents=True, exist_ok=True)
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 1200, seed=1)
    _write_gid(gids / 'Commonwealthx0001y0000.gid', MODEL, 700, seed=2)
    _write_gid(gids / 'DLC03FarHarborx0003y0005.gid', MODEL, 900, seed=3)

    def fake_stage(
        _exe,
        _script,
        gid_dir,
        staging_root,
        *,
        on_inventory=None,
        on_meshes=None,
        worlds=('Commonwealth',),
        meter=None,
        on_culled=None,
        **_more,
    ):
        if meter is not None:  # (as real staging does)
            meter.begin('assets', 'Staging the grass assets', 'staging')
        staged = _stage(Path(staging_root))
        inventory = staging.inventory_gid_models(gid_dir)
        staged.placements = {k: int(n) for k, (_p, n) in inventory.items()}
        for w in worlds:
            densest: dict = {}
            got = staging.inventory_gid_models(gid_dir, None, densest if patches else None, worldspace=w)
            lod = worldspaces.LodSettings(-73, -59, 256, 4, 32) if w == 'DLC03FarHarbor' else None
            staged.worlds[w] = staging.WorldCache(
                w,
                plugin='DLCCoast.esm' if w == 'DLC03FarHarbor' else 'Fallout4.esm',
                placements={k: int(n) for k, (_p, n) in got.items()},
                densest_cells=densest,
                lod=lod,
            )
        if on_culled is not None:  # (as staging tells each worldspace culled, in order)
            for w in worlds:
                on_culled(w, gid_dir, dict(staged.meshes))
        if early and on_meshes is not None:
            on_meshes(gid_dir, dict(staged.meshes))
        return staged

    monkeypatch.setattr(pipeline, 'stage_active_assets', fake_stage)
    out = tmp_path / 'out'
    kwargs.setdefault('quality', 'medium')
    summary = pipeline.run_full_build('fake.exe', 'fake.pas', gids, out, workers=workers, worlds=worlds, **kwargs)
    return summary, out


def test_a_build_of_two_worldspaces(tmp_path, monkeypatch):
    one, out1 = _two_world_build(tmp_path / 'one', monkeypatch, ('Commonwealth',))
    two, out2 = _two_world_build(tmp_path / 'two', monkeypatch, ('Commonwealth', 'DLC03FarHarbor'))
    # the Commonwealth's files are those of a build of it alone
    gen1, gen2 = out1 / '_generation', out2 / '_generation'
    assert (gen1 / 'FO4GrassLOD_Build.ba2').read_bytes() == (gen2 / 'FO4GrassLOD_Build.ba2').read_bytes()
    rt1 = {p.relative_to(out1 / 'Runtime'): p.read_bytes() for p in (out1 / 'Runtime').rglob('*.dds')}
    rt2 = {p.relative_to(out2 / 'Runtime'): p.read_bytes() for p in (out2 / 'Runtime').rglob('*.dds')}
    cw = {k: v for k, v in rt2.items() if 'commonwealth' in k.parts}
    assert cw == rt1 and len(rt2) == 2 * len(rt1)
    # Far Harbor's own textures, proxies, BA2 and options file
    assert {k.parts[2] for k in rt2} == {'commonwealth', 'dlc03farharbor'}
    assert sorted(p.name for p in gen2.glob('*.txt')) == [
        'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt',
        'FO4LODGen_Fallout4_Commonwealth_Options.txt',
    ]
    fh_opts = (gen2 / 'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt').read_text(encoding='utf-8').splitlines()
    assert fh_opts[0] == f"Resource={(gen2 / 'FO4GrassLOD_Build_DLC03FarHarbor.ba2').resolve()}"
    assert fh_opts[-1].split('\t')[13] == r'meshes\fo4grasslod\dlc03farharbor\cells\DLC03FarHarborx0003y0005.nif'
    from reference_ba2 import read_ba2

    entries = dict(read_ba2(gen2 / 'FO4GrassLOD_Build_DLC03FarHarbor.ba2'))
    (name,) = entries
    assert name.lower() == r'meshes\fo4grasslod\dlc03farharbor\cells\dlc03farharborx0003y0005.nif'
    assert b'textures\\terrain\\dlc03farharbor\\objects\\' in entries[name].lower()
    assert b'textures\\terrain\\dlc03farharbor\\objects\\dlc03farharbor.grass_n.dds' in entries[name].lower()
    assert b'commonwealth' not in entries[name].lower()
    # the summary adds both up and lists each
    assert two.instances == one.instances + 900 and two.gid_cells == 3
    assert [e['worldspace'] for e in two.worldspaces] == ['Commonwealth', 'DLC03FarHarbor']
    assert [e['instances'] for e in two.worldspaces] == [1900, 900]
    assert two.options_files == [
        'FO4LODGen_Fallout4_Commonwealth_Options.txt',
        'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt',
    ]
    saved = json.loads((out2 / 'build_summary.json').read_text(encoding='utf-8'))
    assert [e['name'] for e in saved['worldspaces']] == ['Commonwealth', 'Far Harbor']
    assert 'worldspaces' not in json.loads((out1 / 'build_summary.json').read_text(encoding='utf-8'))
    assert naming.world_folder() == 'commonwealth'


def test_the_cli_and_the_webui_pass_the_worldspaces(tmp_path, monkeypatch):
    import webui

    from fo4grasslod import cli

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    base = {'fo4edit': str(fo4), 'gids': '', 'generate_gid': True}
    cmd, _ = webui._validate_payload(base)
    assert '--worldspaces' not in cmd
    cmd, _ = webui._validate_payload({**base, 'worldspaces': ['Commonwealth', 'NukaWorld']})
    assert cmd[cmd.index('--worldspaces') + 1] == 'Commonwealth,NukaWorld'
    with pytest.raises(ValueError):
        webui._validate_payload({**base, 'worldspaces': []})
    # a cache folder with Far Harbor's files only, Far Harbor ticked
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'DLC03FarHarborx0000y0000.gid', MODEL, 10)
    with pytest.raises(ValueError):
        webui._validate_payload({'fo4edit': str(fo4), 'gids': str(gids)})
    cmd, _ = webui._validate_payload({'fo4edit': str(fo4), 'gids': str(gids), 'worldspaces': ['DLC03FarHarbor']})
    assert cmd[cmd.index('--worldspaces') + 1] == 'DLC03FarHarbor'
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(*a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(cli, 'run_full_build', fake_build)
    with pytest.raises(Stop):
        cli.main(
            [
                '--fo4edit',
                str(fo4),
                '--generate-gid',
                '--output',
                str(tmp_path / 'o'),
                '--worldspaces',
                'Commonwealth,NukaWorld',
            ]
        )
    assert seen['worlds'] == ('Commonwealth', 'NukaWorld')
    seen.clear()
    with pytest.raises(Stop):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--output', str(tmp_path / 'o')])
    assert seen['worlds'] == ('Commonwealth',)


def test_settings_keep_the_worldspaces(tmp_path, monkeypatch):
    import webui

    monkeypatch.setattr(webui, 'SETTINGS_FILE', tmp_path / 'webui_settings.json')
    monkeypatch.setattr(webui, 'discover_tool_paths', lambda app_dir, data: {})
    assert webui._load_settings()['worldspaces'] == ['Commonwealth']
    options = [{'edid': 'NukaWorld', 'name': 'Nuka-World', 'children': ['NukaWorldMarket']}, {'edid': 'bad\\id'}]
    webui._save_settings({'worldspaces': ['Commonwealth', 'NukaWorld'], 'world_options': options})
    got = webui._load_settings()
    assert got['worldspaces'] == ['Commonwealth', 'NukaWorld']
    assert got['world_options'] == [{'edid': 'NukaWorld', 'name': 'Nuka-World', 'children': ['NukaWorldMarket']}]


@pytest.mark.parametrize('world', ['Coast', 'Market', 'Vault', 'Nowhere'])
def test_the_rust_read_of_any_worldspace_is_the_pythons(data_dir, world):
    from fo4grasslod import rust

    if rust.load() is None:
        pytest.skip('the Rust library is not built here')
    names, paths = _order(data_dir)
    plugins = [(paths['test.esm'], [(False, 0)])]
    mine = grassgen.LoadOrderData(world=world)
    grassgen.read_plugin(paths['test.esm'], [(False, 0)], mine, world)
    theirs = grassgen.LoadOrderData(world=world)
    grassgen._from_rust(
        theirs, rust.generation_result(rust.plugin_read(rust.READ_GENERATION, plugins, world, 1)), plugins
    )
    assert rust.first_difference(mine, theirs) is None
    assert (mine.world_id is None) == (world == 'Nowhere')


def test_a_worldspaces_culled_files_alone_are_replaced(tmp_path):
    folder = tmp_path / 'Grass'
    folder.mkdir()
    for name in (
        'Commonwealthx0000y0000.gid',
        'NukaWorldx0000y0000.gid',
        'NukaWorldMarketx0000y0000.gid.tmp',
        'keep.txt',
    ):
        (folder / name).write_bytes(b'x')
    assert staging.clear_gid_folder(folder, ['NukaWorld', 'NukaWorldMarket']) == 2
    assert sorted(p.name for p in folder.iterdir()) == ['Commonwealthx0000y0000.gid', 'keep.txt']
    assert staging.clear_gid_folder(folder) == 1 and [p.name for p in folder.iterdir()] == ['keep.txt']


def test_two_worldspaces_culled_into_one_folder(tmp_path):
    from fo4grasslod.materials import staged_path

    from test_grasscull import BOX, box_nif, lattice_cache, refr, world_plugin

    data = tmp_path / 'Data'
    data.mkdir()
    # a box in the Commonwealth's cell 0, 0; the plugin's other worldspace has one at (5, 5)
    (data / 'Test.esm').write_bytes(world_plugin(refr(0xA1, BOX, (300, 400, 0))))
    gids = tmp_path / 'gid'
    lattice_cache(gids, 0, 0)
    other = lattice_cache(tmp_path / 'tmp', 0, 0)
    other.rename(gids / 'Otherx0000y0000.gid')
    stage = tmp_path / 'stage'

    class Session:
        def copy(self, resources, allow_missing=False):
            for r in resources:
                p = staged_path(stage, r)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(box_nif())
            return CopyResult((), tuple(resources))

    order = staging._LoadOrder(['Test.esm'], {'test.esm': str(data / 'Test.esm')}, data)
    target = tmp_path / 'Runtime' / 'Grass'
    request = staging.CullRequest(workers=1, target_dir=str(target), report_dir=str(tmp_path))
    reports = {}
    for world in ('Commonwealth', 'Other', 'Commonwealth'):
        _out, reports[world] = staging.cull_grass_cache(Session(), stage, gids, request, order, world=world)
    assert sorted(p.name for p in target.iterdir()) == ['Commonwealthx0000y0000.gid', 'Otherx0000y0000.gid']
    assert reports['Commonwealth']['culled'] > 0 and reports['Other']['culled'] > 0
    assert reports['Commonwealth']['culled'] != reports['Other']['culled']  # their own boxes
    assert (tmp_path / 'cull_report.json').is_file() and (tmp_path / 'cull_report_Other.json').is_file()


def test_staging_names_only_the_children_it_made_a_cache_for(data_dir, tmp_path, monkeypatch):
    """With a cache folder of one's own the children are left alone (none reported); with
    Cache generation the children of the ticked worldspaces get a cache."""
    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)

    class FakeSession:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data_dir))

        def copy(self, requested, **_kw):
            return CopyResult((), tuple(requested))

    monkeypatch.setattr(staging, 'open_copy_session', FakeSession)
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0002y0003.gid', MODEL, 300, seed=1)
    _write_gid(gids / 'Coastx0002y0003.gid', MODEL, 200, seed=2)
    worlds = ('Commonwealth', 'Coast')
    own = staging.stage_active_assets('fake.exe', 'fake.pas', gids, tmp_path / 's1', worlds=worlds, resources='xedit')
    assert sorted(own.worlds) == ['Coast', 'Commonwealth'] and own.children == {}
    assert own.worlds['Coast'].plugin == 'Test.esm' and Path(own.gid_dir) == gids
    made = staging.stage_active_assets(
        'fake.exe',
        'fake.pas',
        gids,
        tmp_path / 's2',
        worlds=worlds,
        resources='xedit',
        generate=staging.GenerateRequest(workers=1, report_dir=str(tmp_path / 'reports')),
    )
    assert made.children == {'Market': 'Coast'}
    assert sorted(made.generation_reports) == ['Coast', 'Commonwealth', 'Market']
    # only the worldspaces ticked get LOD; Market's cache is there for the game alone
    assert sorted(made.worlds) == ['Coast', 'Commonwealth']
    assert (Path(made.gid_dir) / 'Marketx0002y0003.gid').is_file()


def test_detect_lists_the_worldspaces_xlodgen_can_build(data_dir, tmp_path, monkeypatch):
    from fo4grasslod import gamesetup

    (data_dir / 'LODSettings').mkdir()
    (data_dir / 'LODSettings' / 'Coast.lod').write_bytes(struct.pack('<hhiii', -8, -8, 32, 4, 32))
    local = tmp_path / 'local' / 'Fallout4'
    local.mkdir(parents=True)
    (local / 'Plugins.txt').write_text('*Test.esm\n', encoding='utf-8')
    real = gamesetup.discover
    monkeypatch.setattr(
        gamesetup,
        'discover',
        lambda exe, data_path=None: real(
            exe, data_path=str(data_dir), documents='', local_appdata=str(tmp_path / 'local')
        ),
    )
    found = worldspaces.detect(None)
    assert found['error'] == ''
    # the Commonwealth first (always), then those with a LODSettings file; Vault has no land
    # and takes none, so it is no child that gets a cache
    assert [(w['edid'], w['plugin'], w['children']) for w in found['worlds']] == [
        ('Commonwealth', 'Test.esm', []),
        ('Coast', 'Test.esm', ['Market']),
    ]


def _culling_plugin() -> bytes:
    """_plugin's worldspaces with a tall box standing in grass: in Coast's cell 2, 3 and,
    elsewhere in that cell, in its child Market (which stands on Coast's land)."""
    from test_grasscull import refr, stat

    def world(fid, edid, cells, *, parent=None, use=0, water=-5000.0):
        data = sub(b'EDID', edid.encode() + b'\0') + sub(b'DNAM', struct.pack('<ff', 0.0, water))
        if parent is not None:
            data += sub(b'WNAM', struct.pack('<I', parent)) + sub(b'PNAM', bytes([use, 0]))
        body = b''
        for k, (x, y, land, refs) in enumerate(cells):
            cid = fid * 16 + k
            body += record(b'CELL', cid, sub(b'DATA', b'\2\0') + sub(b'XCLC', struct.pack('<iiI', x, y, 0)))
            inner = (land or b'') + refs
            if inner:
                body += group(cid, 6, group(cid, 9, inner))
        return record(b'WRLD', fid, data) + (group(fid, 1, body) if body else b'')

    body = tes4()
    body += group(b'GRAS', 0, gras(GRAS_ID, 40))
    body += group(
        b'LTEX', 0, record(b'LTEX', LTEX_ID, sub(b'EDID', b'LTest\0') + sub(b'GNAM', struct.pack('<I', GRAS_ID)))
    )
    body += group(b'STAT', 0, stat(0x950, 'Test\\Box.nif', bounds=(-300, -300, -5000, 300, 300, 5000)))
    worlds = world(0x3C, 'Commonwealth', [(2, 3, land_record(), b'')])
    worlds += world(COAST, 'Coast', [(2, 3, land_record(), refr(0x960, 0x950, (9000, 13000, 0)))], water=-500.0)
    worlds += world(MARKET, 'Market', [(2, 3, None, refr(0x961, 0x950, (11000, 15000, 0)))], parent=COAST, use=0x1F)
    return body + group(b'WRLD', 0, worlds)


def test_staging_reads_the_other_worldspaces_alongside(tmp_path, monkeypatch):
    """Cache generation and culling of two worldspaces and a child: the other worldspaces'
    plugin reads made alongside (on a thread, and in the helper process) give the same culled
    caches and reports as reading each where it is used."""
    from fo4grasslod import rust
    from fo4grasslod.materials import staged_path

    from test_grasscull import box_nif

    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    data = tmp_path / 'Data'
    data.mkdir()
    (data / 'Test.esm').write_bytes(_culling_plugin())

    def run(name):
        stage = tmp_path / name

        class FakeSession:
            def __init__(self, *_a, **_k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def start(self):
                pass

            def load_order(self):
                return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data))

            def copy(self, requested, **_kw):
                for res in requested:
                    if res == 'meshes\\test\\box.nif':
                        p = staged_path(stage, res)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(box_nif(half=(300.0, 300.0, 5000.0), centre=(0.0, 0.0, 0.0)))
                return CopyResult((), tuple(requested))

        monkeypatch.setattr(staging, 'open_copy_session', FakeSession)
        rust.parity_reset()
        staged = staging.stage_active_assets(
            'fake.exe',
            'fake.pas',
            '',
            stage,
            worlds=('Commonwealth', 'Coast'),
            resources='xedit',
            generate=staging.GenerateRequest(workers=1, report_dir=str(tmp_path / name)),
            cull=staging.CullRequest(workers=1, report_dir=str(tmp_path / name)),
        )
        files = {p.name: p.read_bytes() for p in Path(staged.gid_dir).glob('*.gid')}
        return staged, files, rust.parity()

    along, files, parity = run('along')
    assert along.children == {'Market': 'Coast'} and sorted(along.cull_reports) == ['Coast', 'Commonwealth', 'Market']
    assert along.cull_reports['Coast']['culled'] > 0 and along.cull_reports['Market']['culled'] > 0
    assert along.cull_reports['Commonwealth']['culled'] == 0  # (no box there)
    assert along.timings['cull_worlds'] > 0 and 'cull_worlds_read_waiting' in along.timings
    # the parts of staging the assets, within it; the inventory read once per worldspace
    parts = [k for k in along.timings if k.startswith('assets_')]
    assert {
        'assets_inventory',
        'assets_mesh_copy',
        'assets_mesh_read',
        'assets_materials',
        'assets_textures',
        'assets_lod_settings',
    } <= set(parts)
    assert sum(along.timings[k] for k in parts) <= along.timings['assets'] + 1e-6
    if 'cache_inventory' in parity:
        assert parity['cache_inventory']['runs'] == 2
        assert parity['cache_inventory']['verdict'] == {'on': 'used', 'check': 'same'}[rust.mode()]
    # each worldspace's plugin read is in the Rust records: three of each
    if 'culling_plugins' in parity:
        assert parity['culling_plugins']['runs'] == 3 and parity['generation_plugins']['runs'] == 3

    # read where they are used instead: the same
    class Nothing:
        waited = 0.0

        def __init__(self, *a):
            pass

        def get(self, world):
            return lambda: None

    monkeypatch.setattr(staging, '_CullReads', Nothing)
    monkeypatch.setattr(staging, '_OtherWorldReads', _InPlaceReads)
    plain, plain_files, _ = run('plain')
    assert files == plain_files and sorted(files) == [
        'Coastx0002y0003.gid',
        'Commonwealthx0002y0003.gid',
        'Marketx0002y0003.gid',
    ]
    strip = lambda r: {k: v for k, v in r.items() if k not in ('seconds', 'phases', 'output')}  # noqa: E731
    assert {w: strip(r) for w, r in along.cull_reports.items()} == {w: strip(r) for w, r in plain.cull_reports.items()}


class _InPlaceReads:
    """staging._OtherWorldReads without the thread: each read where it is asked for."""

    def __init__(self, names, paths, more):
        self._names, self._paths, self._more = names, paths, more

    def plan(self):
        return list(self._more())

    def state(self, world):
        return grassgen.read_load_order(self._names, self._paths, log=lambda m: None, world=world)


def test_rust_records_of_several_runs_add_up():
    from fo4grasslod import rust

    rust.parity_reset()
    rust.record('part', verdict='used', rust_seconds=1.25, cells=10, threads=4, first_difference='')
    rust.record('part', verdict='same', rust_seconds=0.5, cells=5, threads=8, first_difference='cell 3')
    rust.merge({'part': {'verdict': 'used', 'rust_seconds': 0.25, 'cells': 1, 'threads': 2}})
    rec = rust.parity()['part']
    assert rec == {
        'verdict': 'same',
        'rust_seconds': 2.0,
        'cells': 16,
        'threads': 8,
        'first_difference': 'cell 3',
        'runs': 3,
    }
    rust.record('part', verdict='DIFFERENT', cells=1)
    rust.record('part', verdict='python: no library', cells=1)
    assert rust.parity()['part']['verdict'] == 'DIFFERENT' and rust.parity()['part']['runs'] == 5
    rust.parity_reset()
    rust.record('part', verdict='used', cells=2)
    assert rust.parity()['part'] == {'verdict': 'used', 'cells': 2}  # one run: as before
    rust.parity_reset()


def test_the_worldspaces_bakes_share_their_workers(tmp_path, monkeypatch):
    """With several worldspaces one set of bake workers serves every bake, and the output is
    that of one worker."""
    made = []
    real = pipeline._WorkerSet

    class Counted(real):
        def __init__(self, n):
            made.append(n)
            super().__init__(n)

    monkeypatch.setattr(pipeline, '_WorkerSet', Counted)
    monkeypatch.setattr(pipeline, 'choose_texture_worker_count', _two_workers(pipeline.choose_texture_worker_count))
    two, out2 = _two_world_build(tmp_path / 'two', monkeypatch, ('Commonwealth', 'DLC03FarHarbor'), workers=2)
    assert made == [2]
    one, out1 = _two_world_build(tmp_path / 'one', monkeypatch, ('Commonwealth', 'DLC03FarHarbor'))

    def files(root):
        return {
            p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file() and p.suffix in ('.dds', '.ba2')
        }

    assert files(out2 / 'Runtime') == files(out1 / 'Runtime')
    assert files(out2 / '_generation') == files(out1 / '_generation')
    assert [e['lod_blocks'] for e in two.worldspaces] == [
        {'from': 'every 4 cells from 0, 0'},
        {'from': 'LODSettings', 'sw_cell': [-73, -59], 'stride': 256},
    ]


def test_the_shared_workers_get_tasks_by_affinity_and_work_out_gains_early(tmp_path, monkeypatch):
    """The workers that several worldspaces' bakes share are a _WorkerSet to each bake: a free
    worker takes the renders of the model it holds (_Affinity) and works out gains while the
    workers are free (_SpareCalibrations), as with one worldspace; and the output is that of one
    worker."""
    from fo4grasslod import visual

    affinities, spares = [], []

    class Affinity(pipeline._Affinity):
        def __init__(self, workers):
            affinities.append(workers)
            super().__init__(workers)

    class Spare(pipeline._SpareCalibrations):
        def __init__(self, pool, *args):
            spares.append(type(pool).__name__)
            super().__init__(pool, *args)

    monkeypatch.setattr(pipeline, '_Affinity', Affinity)
    monkeypatch.setattr(pipeline, '_SpareCalibrations', Spare)
    monkeypatch.setattr(pipeline, 'choose_texture_worker_count', _two_workers(pipeline.choose_texture_worker_count))
    worlds = ('Commonwealth', 'DLC03FarHarbor')
    look = visual.VisualSettings()
    assert look.brightness_reference == 'calibrated' and look.build_atlas
    _two, out2 = _two_world_build(tmp_path / 'two', monkeypatch, worlds, workers=2, visual=look)
    assert spares == ['_KeptPool', '_KeptPool']  # (one a worldspace)
    assert affinities and set(affinities) == {2}
    assert len(affinities) >= 2 * 2  # (every stage of both bakes: the renders and the textures)
    affinities.clear()
    spares.clear()
    _one, out1 = _two_world_build(tmp_path / 'one', monkeypatch, worlds, visual=look)
    assert spares == [] and affinities == []

    def files(root):
        return {
            p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file() and p.suffix in ('.dds', '.ba2')
        }

    assert files(out2 / 'Runtime') == files(out1 / 'Runtime')
    assert files(out2 / '_generation') == files(out1 / '_generation')


def _two_workers(choose):
    """choose_texture_worker_count, with two workers whatever the machine (the shared pool
    is only used with more than one)."""
    import dataclasses

    def chosen(*a, **k):
        got = choose(*a, **k)
        return dataclasses.replace(got, chosen=2) if str(a[0]) == '2' else got

    return chosen


def test_each_worldspaces_lod_density_starts_early_one_at_a_time(tmp_path, monkeypatch):
    """Every worldspace's LOD density starts before its bake (after the first, they
    started with their bakes, which waited for them), one at a time: each once the one before has
    counted. Each bake takes its run over, and the output is that of runs started by the bakes."""
    import time

    from fo4grasslod import visual

    events = []
    real = pipeline.thin_cache

    def thin(gid_dir, out_dir, radii, *a, counted=None, worldspace=pipeline.WORLDSPACE, **k):
        events.append(('start', worldspace))

        def told(report, masks):
            if worldspace == 'Commonwealth':
                time.sleep(0.3)  # (a run started without waiting would start meanwhile)
            events.append(('counted', worldspace))
            if counted is not None:
                counted(report, masks)

        return real(gid_dir, out_dir, radii, *a, counted=told, worldspace=worldspace, **k)

    monkeypatch.setattr(pipeline, 'thin_cache', thin)
    worlds = ('Commonwealth', 'DLC03FarHarbor')
    early, out1 = _two_world_build(tmp_path / 'early', monkeypatch, worlds, visual=visual.VisualSettings(), early=True)
    assert events == [
        ('start', 'Commonwealth'),
        ('counted', 'Commonwealth'),
        ('start', 'DLC03FarHarbor'),
        ('counted', 'DLC03FarHarbor'),
    ]
    assert [e['timings']['lod_density_early'] for e in early.worldspaces] == [1.0, 1.0]
    late, out2 = _two_world_build(tmp_path / 'late', monkeypatch, worlds, visual=visual.VisualSettings())
    assert [e['timings']['lod_density_early'] for e in late.worldspaces] == [0.0, 0.0]

    def files(root):
        return {
            p.relative_to(root): p.read_bytes()
            for p in root.rglob('*')
            if p.is_file() and p.suffix in ('.dds', '.ba2', '.gid')
        }

    for folder in ('Runtime', '_generation'):
        assert files(out1 / folder) == files(out2 / folder) and files(out1 / folder)
    assert [e['lod_thinning']['kept'] for e in early.worldspaces] == [
        e['lod_thinning']['kept'] for e in late.worldspaces
    ]


def test_with_generation_and_culling_each_lod_density_starts_when_its_worldspace_is_culled(tmp_path, monkeypatch):
    """With generation and culling, staging tells the build each worldspace as soon as it is
    culled, and that worldspace's LOD density starts (after the first, with its bake);
    the bakes take the runs over, and the output is that of a build that did not start them."""
    from fo4grasslod import visual

    started = []
    real = pipeline.start_lod_density_early

    def start(*a, **k):
        started.append(a[5])
        return real(*a, **k)

    monkeypatch.setattr(pipeline, 'start_lod_density_early', start)
    worlds = ('Commonwealth', 'DLC03FarHarbor')
    kw = {'visual': visual.VisualSettings()}
    culled, out1 = _two_world_build(tmp_path / 'culled', monkeypatch, worlds, generate_gid=True, cull_grass=True, **kw)
    assert started == ['Commonwealth', 'DLC03FarHarbor']
    assert [e['timings']['lod_density_early'] for e in culled.worldspaces] == [1.0, 1.0]
    plain, out2 = _two_world_build(tmp_path / 'plain', monkeypatch, worlds, **kw)
    assert [e['timings']['lod_density_early'] for e in plain.worldspaces] == [0.0, 0.0]
    for folder in ('Runtime', '_generation'):
        a = {p.relative_to(out1): p.read_bytes() for p in (out1 / folder).rglob('*') if p.suffix in ('.dds', '.ba2')}
        b = {p.relative_to(out2): p.read_bytes() for p in (out2 / folder).rglob('*') if p.suffix in ('.dds', '.ba2')}
        assert a == b and a


def test_the_compare_views_patches_are_written_beside_the_bake(tmp_path, monkeypatch):
    """The Compare view's patches are written on a thread of their own, in their order, beside
    the bake (not on the bake's path: about 0.5 s each in your builds). Each worldspace's are written before the next one's, and the
    build ends with them written."""
    import threading
    import time

    from fo4grasslod import viewerdata, visual

    calls = []
    real = pipeline._write_viewer_patches

    def slow(root, gid_dir, staged, look, counts=None, **k):
        calls.append((k.get('world'), threading.current_thread().name, counts is None))
        time.sleep(0.5)
        return real(root, gid_dir, staged, look, counts, **k)

    monkeypatch.setattr(pipeline, '_write_viewer_patches', slow)
    worlds = ('Commonwealth', 'DLC03FarHarbor')
    summary, out = _two_world_build(tmp_path, monkeypatch, worlds, visual=visual.VisualSettings(), patches=True)
    assert [c[0] for c in calls] == ['Commonwealth', 'Commonwealth', 'DLC03FarHarbor', 'DLC03FarHarbor']
    assert all(c[1].startswith('viewer-patches') for c in calls)
    assert [c[2] for c in calls] == [True, False, True, False]  # (then with the plan's counts)
    for e in summary.worldspaces:
        assert e['timings']['billboards_waiting_for_lod_density'] < 0.3
        assert e['timings']['viewer_patches'] >= 1.0
    patch = json.loads(viewerdata.patch_path(out / '_staging' / 'Preview', MODEL).read_text())
    assert patch['placements']
