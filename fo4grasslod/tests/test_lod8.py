"""LOD level LOD4 and LOD8: the settings, the LOD8 cards taken from the LOD4 ones, and the
proxies of both levels in one build BA2 with each cell's LOD8 model in its LOD8 slot."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fo4grasslod import gid as G
from fo4grasslod import lodgen, naming, pipeline, thinning, visual
from fo4grasslod.ba2 import extract_ba2_entry, scan_ba2
from fo4grasslod.gid import CellRef
from fo4grasslod.nif_proxy import parse_proxy_nif
from fo4grasslod.pipeline import bake_runtime_textures, build_commonwealth
from fo4grasslod.thinning import ThinSettings

from test_lod_density import _cell
from test_pipeline_bake import MODEL, _stage, _write_gid, small_view_raster  # noqa: F401  (autouse fixture)


def test_settings_and_command_line():
    plain, shipped = visual.VisualSettings(), visual.shipped()
    assert (plain.lod_level, plain.lod8, plain.lod8_share, plain.lod4_share) == ('4', False, None, 100.0)
    assert (shipped.lod_level, shipped.lod4_density, shipped.lod8_density) == ('4', 75.0, 25.0)
    assert shipped.lod4_share == shipped.lod_density == 75.0 and not shipped.lod8_thinning
    v = visual.from_mapping(
        {'lod_level': '4+8', 'lod_density': 90, 'lod4_density': 60, 'lod8_density': 30}, strict=True
    )
    assert (v.lod8, v.lod4_share, v.lod8_share, v.thinning, v.lod8_thinning) == (True, 60.0, 30.0, True, True)
    assert ThinSettings.from_visual(v).density == 0.6  # LOD4 density, not LOD density
    # LOD8 takes its cards from LOD4's: never more than LOD4 keeps
    v = visual.from_mapping({'lod_level': '4+8', 'lod4_density': 60, 'lod8_density': 80}, strict=True)
    assert v.lod8_share == 60.0 and not v.lod8_thinning
    assert (
        visual.from_mapping({'lod_level': '4+8', 'lod4_density': 100, 'lod8_density': 100}, strict=True).thinning
        is False
    )
    with pytest.raises(ValueError, match='LOD level'):
        visual.from_mapping({'lod_level': '8'}, strict=True)
    with pytest.raises(ValueError, match='LOD8 density'):
        visual.from_mapping({'lod8_density': 5}, strict=True)
    ap = argparse.ArgumentParser()
    visual.add_arguments(ap)
    got = visual.from_args(ap.parse_args(['--lod-level', '4+8', '--lod4-density', '70', '--lod8-density', '20']))
    assert (got.lod_level, got.lod4_share, got.lod8_share) == ('4+8', 70.0, 20.0)
    args = visual.cli_arguments(got)
    assert args[args.index('--lod-level') + 1] == '4+8' and args[args.index('--lod8-density') + 1] == '20'


def _meadow(tmp_path):
    from fo4grasslod.staging import StagedAssets

    src = tmp_path / 'src'
    gx, gy = np.meshgrid(np.arange(16, 1500, 16.0), np.arange(16, 1500, 16.0))
    _cell(src, 0, 0, {'Landscape\\Grass\\Meadow.nif': (0x10, list(zip(gx.ravel(), gy.ravel())))})
    _cell(src, 1, 0, {'Landscape\\Grass\\Meadow.nif': (0x10, list(zip(gx.ravel()[::7], gy.ravel()[::7])))})
    mesh = SimpleNamespace(vertices=np.array([[-40.0, -40.0, 0.0], [40.0, 40.0, 50.0]]))

    def staged():
        return StagedAssets(
            meshes={'landscape\\grass\\meadow.nif': mesh},
            materials={},
            resolved_materials={},
            diffuse_resources=(),
            placements={'landscape\\grass\\meadow.nif': gx.size + len(gx.ravel()[::7])},
        )

    return src, staged, gx.size + len(gx.ravel()[::7])


def _points(folder) -> set:
    out = set()
    for f in sorted(Path(folder).glob('*.gid')):
        for g in G.read_gid(f).groups:
            out |= {(f.name, round(float(x), 2), round(float(y), 2)) for x, y in g.instances[:, :2]}
    return out


def test_lod8_cards_are_taken_from_the_lod4_cards(tmp_path):
    src, staged, n = _meadow(tmp_path)
    stage = tmp_path / '_staging'
    seen = []
    look = visual.VisualSettings(lod_level='4+8', lod4_density=60, lod8_density=20)
    s = staged()
    lod = pipeline._LodDensity(str(src), stage, s, look, lambda _p, m: seen.append(m))
    lod.written()
    assert Path(lod.folder) == stage / 'LodGrass' and Path(lod.folder8) == stage / 'LodGrass8'
    assert lod.report.kept == round(0.6 * n) and abs(lod.report8.kept - round(0.2 * n)) <= 1
    p4, p8 = _points(lod.folder), _points(lod.folder8)
    assert len(p4) == lod.report.kept and len(p8) == lod.report8.kept and p8 < p4
    assert s.placements['landscape\\grass\\meadow.nif'] == lod.report.kept  # (Auto variants: the LOD4 counts)
    assert any(m.startswith('LOD4 density: kept') for m in seen)
    assert any(m.startswith(f'LOD8 density: kept {lod.report8.kept:,} of {n:,}') for m in seen), seen
    assert thinning.lod_folder('NukaWorld', 8) == 'LodGrass8_NukaWorld'

    # LOD4 at 100 %: the LOD4 level is the cache itself, LOD8 is thinned from it
    lod = pipeline._LodDensity(str(src), stage, staged(), visual.VisualSettings(lod_level='4+8', lod8_density=30))
    lod.written()
    assert lod.folder == str(src) and lod.report is None and Path(lod.folder8) == stage / 'LodGrass8'
    assert lod.report8.kept == round(0.3 * n) and _points(lod.folder8) < _points(src)
    # LOD8 as dense as LOD4: the LOD4 copy serves both
    lod = pipeline._LodDensity(
        str(src), stage, staged(), visual.VisualSettings(lod_level='4+8', lod4_density=50, lod8_density=50)
    )
    lod.written()
    assert lod.folder8 == lod.folder == str(stage / 'LodGrass') and lod.report8 is None
    # every card at both levels: no run, the cache serves both
    lod = pipeline._LodDensity(
        str(src), stage, staged(), visual.VisualSettings(lod_level='4+8', lod4_density=100, lod8_density=100)
    )
    lod.written()
    assert not lod.active and lod.folder8 == lod.folder == str(src)
    # LOD4 only: no LOD8 level
    lod = pipeline._LodDensity(str(src), stage, staged(), visual.VisualSettings(lod_density=50))
    lod.written()
    assert lod.folder8 is None and lod.report8 is None


def _rows(path):
    return [r.split('\t') for r in path.read_text().splitlines() if '\t' in r]


def test_proxies_of_both_levels_in_one_archive(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1)
    gids, gids8 = tmp_path / 'gids', tmp_path / 'gids8'
    gids.mkdir()
    gids8.mkdir()
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 300, seed=1)
    _write_gid(gids / 'Commonwealthx0001y0000.gid', MODEL, 200, seed=2)
    _write_gid(gids8 / 'Commonwealthx0000y0000.gid', MODEL, 90, seed=1)
    look = visual.VisualSettings(light_wrap=100)
    plain = build_commonwealth(gids, cards, tmp_path / 'plain', workers=1, visual=look)
    s = build_commonwealth(gids, cards, tmp_path / 'gen', workers=1, visual=look, lod8_dir=gids8)
    # the LOD4 numbers are as without LOD8; the LOD8 level's are its own
    assert (
        (s.instances, s.proxy_shapes, s.triangles)
        == (plain.instances, plain.proxy_shapes, plain.triangles)
        == (
            500,
            s.proxy_shapes,
            s.triangles,
        )
    )
    assert plain.lod8 is None
    assert s.lod8['cells'] == 1 and s.lod8['instances'] == 90 and s.lod8['triangles'] > 0
    assert not s.lod8['same_as_lod4']
    entries = {e.name: e for e in scan_ba2(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2')}
    lod8 = r'meshes\fo4grasslod\commonwealth\cells\lod8\commonwealthx0000y0000.nif'
    assert len(entries) == 3 and lod8 in entries
    nif = parse_proxy_nif(extract_ba2_entry(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2', entries[lod8]))
    assert sum(len(shape.triangles) for shape in nif.shapes) == s.lod8["triangles"]
    # the LOD4 proxies are the same files as without LOD8
    plain_entries = {e.name: e for e in scan_ba2(tmp_path / 'plain' / 'FO4GrassLOD_Build.ba2')}
    for name, e in plain_entries.items():
        assert extract_ba2_entry(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2', entries[name]) == extract_ba2_entry(
            tmp_path / 'plain' / 'FO4GrassLOD_Build.ba2', e
        )
    rows = _rows(tmp_path / 'gen' / lodgen.OPTIONS_NAME)
    by_cell = {r[9]: r for r in rows}
    assert by_cell['FO4GrassLODCell_0_0'][13:17] == [
        r'meshes\fo4grasslod\commonwealth\cells\Commonwealthx0000y0000.nif',
        r'meshes\fo4grasslod\commonwealth\cells\lod8\Commonwealthx0000y0000.nif',
        '',
        '',
    ]
    assert by_cell['FO4GrassLODCell_1_0'][14] == ''  # (no LOD8 cards in that cell)
    assert all(r[14] == '' for r in _rows(tmp_path / 'plain' / lodgen.OPTIONS_NAME))
    # xLODGen's pass-through mask covers the LOD8 folder; the file is still recognised as ours
    head = (tmp_path / 'gen' / lodgen.OPTIONS_NAME).read_text().splitlines()[1]
    assert head == f'PassThruMeshMask={naming.cells_folder()}' and naming.cells_folder().lower() in lod8
    from fo4grasslod.postbuild import _is_our_options_file

    assert _is_our_options_file(tmp_path / 'gen' / lodgen.OPTIONS_NAME)

    # LOD8 as dense as LOD4: the LOD4 proxy in both slots, no second file
    same = build_commonwealth(gids, cards, tmp_path / 'same', workers=1, lod8_dir=gids)
    assert len(scan_ba2(tmp_path / 'same' / 'FO4GrassLOD_Build.ba2')) == 2 and same.lod8['same_as_lod4']
    assert all(r[13] == r[14] for r in _rows(tmp_path / 'same' / lodgen.OPTIONS_NAME))
    assert lodgen.ref_row(1, CellRef('Commonwealthx0001y0002.gid', 1, 2), 'a.nif').split('\t')[13:] == [
        'a.nif',
        '',
        '',
        '',
    ]


def test_page_has_the_lod_level_under_remove_duplicates():
    root = Path(visual.__file__).resolve().parent / 'webui_static'
    page = (root / 'index.html').read_text(encoding='utf-8')
    js = (root / 'app.js').read_text(encoding='utf-8')
    order = [page.index(f'data-help="{k}"') for k in ('remove_duplicates', 'lod_level', 'lod4_density', 'lod8_density')]
    assert order == sorted(order)
    culling = page.split('<div class="subhead">Culling</div>')[1].split('<div class="subhead">')[0]
    for k in ('lod_level', 'lod4_density', 'lod8_density'):
        assert f'id="{k}"' in culling, k
    assert '<input id="lod_level" type="checkbox" data-on="4+8" data-off="4"' in page  # (two choices: a checkbox)
    assert "setOff('lod_density', lod8, 'lod8');" in js
    assert "for (const k of ['lod4_density', 'lod8_density']) setOff(k, !lod8, 'lod4_only');" in js
    import json

    help_ = json.loads((Path(visual.__file__).resolve().parent / 'data' / 'help.json').read_text(encoding='utf-8'))
    assert help_['lod_density']['off']['lod8'] and help_['lod8_density']['off']['lod4_only']
    assert (help_['lod_level']['default'], help_['lod4_density']['default'], help_['lod8_density']['default']) == (
        'off (LOD4)',
        '75%',
        '25%',
    )
    assert not any('experimental' in json.dumps(v).lower() for v in help_.values())
    assert 'experimental' not in page.lower()


@pytest.mark.parametrize('early', [False, True])
def test_a_two_worldspace_build_with_lod8(tmp_path, monkeypatch, early):
    """The whole build: each worldspace's LOD8 proxies, options rows and counts, added up in the summary;
    LOD density started early or beside the bake."""
    import json

    from fo4grasslod.ba2 import read_ba2

    from test_worldspaces import _two_world_build

    # (the test cache is a sparse scatter: lone cards are not protected, so each level gets its share
    # exactly; with protection the log says how many more a level kept)
    look = visual.VisualSettings(lod_level='4+8', lod4_density=60, lod8_density=20, protect_lone=False)
    plain, _ = _two_world_build(
        tmp_path / 'plain',
        monkeypatch,
        ('Commonwealth', 'DLC03FarHarbor'),
        visual=visual.VisualSettings(lod_density=60, protect_lone=False),
    )
    s, out = _two_world_build(
        tmp_path / 'lod8', monkeypatch, ('Commonwealth', 'DLC03FarHarbor'), early=early, visual=look
    )
    assert (s.instances, s.triangles) == (plain.instances, plain.triangles)  # (the LOD4 level as LOD density 60 %)
    saved = json.loads((out / 'build_summary.json').read_text(encoding='utf-8'))
    per_world = {e['worldspace']: e for e in saved['worldspaces']}
    assert 'lod8' not in json.dumps(plain.worldspaces)
    for w, n in (('Commonwealth', 1900), ('DLC03FarHarbor', 900)):
        e = per_world[w]
        assert e['instances'] == round(0.6 * n) and abs(e['lod8']['instances'] - round(0.2 * n)) <= 1, e['lod8']
        assert e['lod8']['thinning']['kept'] == e['lod8']['instances']
        assert e['timings']['lod8_density'] >= 0
    assert saved['lod8']['instances'] == sum(e['lod8']['instances'] for e in per_world.values())
    gen = out / '_generation'
    for ba2, folder in (
        ('FO4GrassLOD_Build.ba2', 'commonwealth'),
        ('FO4GrassLOD_Build_DLC03FarHarbor.ba2', 'dlc03farharbor'),
    ):
        names = [n.lower() for n in read_ba2(gen / ba2)]
        lod8 = [n for n in names if f'\\{folder}\\cells\\lod8\\' in n]
        assert lod8 and len(lod8) <= len(names) - len(lod8), names
    rows = _rows(gen / 'FO4LODGen_DLCCoast_DLC03FarHarbor_Options.txt')
    assert rows[0][14] == r'meshes\fo4grasslod\dlc03farharbor\cells\lod8\DLC03FarHarborx0003y0005.nif'
    assert (out / '_staging' / 'LodGrass8').is_dir() and (out / '_staging' / 'LodGrass8_DLC03FarHarbor').is_dir()
