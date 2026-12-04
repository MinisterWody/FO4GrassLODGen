"""The grass cache folders: listed from their directory listings, and an earlier build's files
removed beside the build (0.2.9.76)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path, PureWindowsPath

import pytest

from fo4grasslod import gid, pipeline, staging


def _listing_before(root, worldspace, caseless=False):
    """discover_gid_files as it was: sorted(root.rglob('*.gid')) and a stat of each file (with
    ``caseless``, as it was on Windows: the names matched and sorted without case)."""
    root = Path(root)
    if caseless:
        found = []
        for top, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(top, d))]
            found += [Path(top) / n for n in names if n.lower().endswith('.gid')]
        paths = sorted(found, key=lambda p: PureWindowsPath(str(p)))
    else:
        paths = sorted(root.rglob('*.gid'))
    want = worldspace.lower()
    files, others, unrecognised = [], {}, 0
    for p in paths:
        if not p.is_file():
            continue
        ws = gid.gid_worldspace(p.name)
        if ws is None:
            unrecognised += 1
        elif ws.lower() == want:
            files.append(p)
        else:
            others[ws] = others.get(ws, 0) + 1
    return root, worldspace, tuple(files), tuple(sorted(others.items(), key=lambda kv: kv[0].lower())), unrecognised


def _awkward_cache(root: Path) -> None:
    """Worldspaces spelled several ways, a subfolder in a subfolder, a folder named like a cache
    file, links to a file, to nothing and to a folder, names with no cell, other files."""
    (root / 'sub' / 'deeper').mkdir(parents=True)
    (root / 'Commonwealthx0009y0009.gid').mkdir()
    (root / 'z').mkdir()
    names = [
        'Commonwealthx0000y0000.gid',
        'commonwealthx0001y0002.gid',
        'COMMONWEALTHx0003y-004.gid',
        'Commonwealthx0000y0005.GID',
        'DLC03FarHarborx-001y0003.gid',
        'NukaWorldx0001y0000.gid',
        'nukaworldx0002y0000.gid',
        'notes.gid',
        'readme.txt',
        'Commonwealthx0003y0003.gid.tmp',
        '.hiddenx0001y0001.gid',
        'b.gid',
        'A.gid',
        'sub/Commonwealthx0100y0100.gid',
        'sub/a.gid',
        'sub/deeper/NukaWorldx0005y0005.gid',
        'sub/deeper/Commonwealthx-005y0005.gid',
        'Commonwealthx0009y0009.gid/Commonwealthx0010y0010.gid',
        'z/Commonwealthx0000y0001.gid',
        'sub0x0001y0001.gid',
    ]
    for i, n in enumerate(names):
        (root / n).write_bytes(b'x' * i)
    os.symlink(root / 'Commonwealthx0000y0000.gid', root / 'Commonwealthx0050y0050.gid')
    os.symlink(root / 'missing.gid', root / 'Commonwealthx0051y0051.gid')
    os.symlink(root / 'sub', root / 'linked')


WORLDS = ('Commonwealth', 'commonwealth', 'NukaWorld', 'nukaworld', 'DLC03FarHarbor', 'sub0', 'Missing', '')


@pytest.mark.skipif(os.name == 'nt', reason='links and names that differ only in case')
@pytest.mark.parametrize('caseless', [False, True])
def test_the_listing_finds_the_files_rglob_found(tmp_path, monkeypatch, caseless):
    """The listing tells which entries are files (no stat of each: on Windows an open of the
    file), with the same files, order, other worldspaces and file sizes as before; without case
    as pathlib on Windows."""
    monkeypatch.setattr(gid, '_CASELESS', caseless)
    root = tmp_path / 'gids'
    _awkward_cache(root)
    for where in (root, str(root), tmp_path / 'missing', root / 'readme.txt'):
        for w in WORLDS:
            got = gid.discover_gid_files(where, w)
            assert (got.root, got.worldspace, got.files, got.other_worldspaces, got.unrecognised) == _listing_before(
                where, w, caseless
            ), (where, w)
            assert got.sizes == tuple(p.stat().st_size for p in got.files)
    names = [p.name for p in gid.discover_gid_files(root).files]
    if caseless:
        assert names[:3] == ['Commonwealthx0000y0000.gid', 'Commonwealthx0000y0005.GID', 'commonwealthx0001y0002.gid']
    else:
        assert names[:2] == ['COMMONWEALTHx0003y-004.gid', 'Commonwealthx0000y0000.gid']
    assert 'Commonwealthx0010y0010.gid' in names and 'Commonwealthx0050y0050.gid' in names
    assert 'Commonwealthx0051y0051.gid' not in names  # (a link to nothing)


def test_one_listing_serves_several_worldspaces(tmp_path):
    """discover_gid_worlds: each worldspace's discovery from one listing, counted once."""
    root = tmp_path / 'gids'
    root.mkdir()
    for n in ('Commonwealthx0000y0000.gid', 'DLC03FarHarborx0001y0001.gid', 'NukaWorldx0002y0002.gid', 'x.gid'):
        (root / n).write_bytes(b'12')
    gid.listings(reset=True)
    both = gid.discover_gid_worlds(root, ['Commonwealth', 'NukaWorld', 'Commonwealth', 'Coast'])
    assert gid.listings()['calls'] == 1
    assert list(both) == ['Commonwealth', 'NukaWorld', 'Coast']
    for w, found in both.items():
        assert found == gid.discover_gid_files(root, w)
    assert both['NukaWorld'].other_worldspaces == (('Commonwealth', 1), ('DLC03FarHarbor', 1))
    assert both['Coast'].files == () and both['Coast'].unrecognised == 1
    assert gid.listings(reset=True)['calls'] == 4 and gid.listings() == {'calls': 0, 'seconds': 0.0}


def test_the_earlier_staging_folder_is_removed_beside_the_build(tmp_path, monkeypatch):
    """The staging folder starts empty; the earlier build's is renamed and removed on a thread,
    with any an interrupted build left; it is deleted in place when it cannot be renamed."""
    stage = tmp_path / '_staging'
    for rel in ('materials/old.bgsm', 'Grass/Commonwealthx0000y0000.gid', 'Preview/viewer/a.npz'):
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'old')
    left = tmp_path / f'_staging{staging.OLD_STAGING}1-2'
    (left / 'deep').mkdir(parents=True)
    (left / 'deep' / 'x.dds').write_bytes(b'left')
    (tmp_path / '_staging-mine').mkdir()  # (not an earlier build's: kept)
    seen = []
    real = staging.shutil.rmtree

    def rmtree(path, *a, **k):
        seen.append((Path(path).name.startswith('_staging' + staging.OLD_STAGING), threading.current_thread().name))
        return real(path, *a, **k)

    monkeypatch.setattr(staging.shutil, 'rmtree', rmtree)
    assert staging._reset_staging_root(stage) == stage and list(stage.iterdir()) == []
    staging.wait_for_removals()
    assert sorted(p.name for p in tmp_path.iterdir()) == ['_staging', '_staging-mine']
    assert seen == [(True, 'old-staging'), (True, 'old-staging')]
    # a folder that cannot be renamed (a file open in it, on Windows): deleted where it is
    (stage / 'a.txt').write_text('old')
    seen.clear()

    def no_rename(self, target):
        raise PermissionError('in use')

    monkeypatch.setattr(staging.Path, 'rename', no_rename)
    assert staging._reset_staging_root(stage) == stage and list(stage.iterdir()) == []
    assert seen == [(False, threading.current_thread().name)]
    assert staging.wait_for_removals() >= 0.0


def test_the_bake_workers_start_on_a_thread(monkeypatch):
    """The bake's workers start beside the asset staging (0.2.9.76); the bake's take waits for
    them, and a set it does not take is shut down."""
    made = []

    class Workers:
        def __init__(self, n):
            time.sleep(0.3)
            made.append((n, threading.current_thread().name))

        def submit_to(self, w, fn, *args):
            pass

        def shutdown(self, **_k):
            made.append('shut down')

    monkeypatch.setattr(pipeline, '_WorkerSet', Workers)
    monkeypatch.setattr(pipeline.os, 'cpu_count', lambda: 8)
    pool = pipeline._EarlyBakePool()
    t = time.perf_counter()
    pool.start_beside(3, 'cpu')
    assert time.perf_counter() - t < 0.2
    got = pool.take(3)
    assert isinstance(got, Workers) and pool.workers == 3 and made == [(3, 'bake-workers-start')]
    pool.start_beside(3, 'cpu')
    assert pool.take(2) is None and made[-1] == 'shut down'
    pool.start_beside(3, 'cpu')
    pool.close()
    assert made[-1] == 'shut down' and pool.take(3) is None


def test_the_times_line_shows_what_is_in_no_part_and_the_listings():
    text = pipeline.timings_text(
        {
            'staging': 40,
            'staging_xedit_load_order': 1.0,
            'staging_start': 0.04,
            'staging_generation_rest': 0.32,
            'staging_cull_rest': 1.26,
            'staging_assets_rest': 0.5,
            'cache_listings': 0.82,
            'cache_listing_calls': 21,
            'total': 70,
        }
    )
    assert text == (
        'Times: staging 40 s [xEdit loading the plugins 1 s] (not in those: before the load order 0.0 s,'
        ' generation 0.3 s, culling 1.3 s, assets 0.5 s); cache folder listings 0.8 s (21); total 70 s'
    )


def _fake_session(data: Path, stage: Path):
    from fo4grasslod.materials import staged_path
    from fo4grasslod.xedit_stage import CopyResult

    from test_grasscull import box_nif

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

    return FakeSession


def test_the_old_culled_cache_goes_while_the_cache_is_generated(tmp_path, monkeypatch):
    """The culled files an earlier build left for this build's worldspaces are removed on a
    thread while the cache is generated, the others kept; staging's time in none of its parts is
    in its timings."""
    from fo4grasslod import grassgen

    from test_worldspaces import _culling_plugin

    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    data = tmp_path / 'Data'
    data.mkdir()
    (data / 'Test.esm').write_bytes(_culling_plugin())
    stage = tmp_path / 'stage'
    target = tmp_path / 'Runtime' / 'Grass'
    target.mkdir(parents=True)
    for name, body in (
        ('Commonwealthx0007y0007.gid', b'old'),
        ('Coastx0002y0003.gid', b'old'),
        ('Marketx0009y0009.gid.tmp', b'old'),
        ('NukaWorldx0001y0001.gid', b'another worldspace'),
        ('readme.txt', b'kept'),
    ):
        (target / name).write_bytes(body)
    calls = []
    real = staging.clear_gid_folder

    def clear(folder, worlds=None):
        calls.append((sorted(worlds or ()), threading.current_thread().name))
        return real(folder, worlds)

    monkeypatch.setattr(staging, 'clear_gid_folder', clear)
    monkeypatch.setattr(staging, 'open_copy_session', _fake_session(data, stage))
    staged = staging.stage_active_assets(
        'fake.exe',
        'fake.pas',
        '',
        stage,
        worlds=('Commonwealth', 'Coast'),
        resources='xedit',
        generate=staging.GenerateRequest(workers=1, report_dir=str(tmp_path / 'r')),
        cull=staging.CullRequest(workers=1, report_dir=str(tmp_path / 'r'), target_dir=str(target)),
    )
    assert calls[0] == (['Coast', 'Commonwealth', 'Market'], 'old-culled-cache')
    assert sorted(p.name for p in target.iterdir()) == [
        'Coastx0002y0003.gid',
        'Commonwealthx0002y0003.gid',
        'Marketx0002y0003.gid',
        'NukaWorldx0001y0001.gid',
        'readme.txt',
    ]
    assert (target / 'Coastx0002y0003.gid').read_bytes() != b'old'
    t = staged.timings
    assert {'start', 'generation_rest', 'cull_rest', 'assets_rest', 'cull_old_files_waiting'} <= set(t)
    assert all(t[k] >= 0 for k in ('start', 'generation_rest', 'cull_rest', 'assets_rest'))

    # culling the cache in the folder it would write: it says so, and the files stay
    calls.clear()
    with pytest.raises(ValueError, match='is the culled-cache output'):
        staging.stage_active_assets(
            'fake.exe',
            'fake.pas',
            str(target),
            stage,
            worlds=('Commonwealth', 'Coast'),
            resources='xedit',
            cull=staging.CullRequest(workers=1, report_dir=str(tmp_path / 'r'), target_dir=str(target)),
        )
    assert calls == [] and (target / 'Coastx0002y0003.gid').is_file()


def test_a_build_says_how_long_its_cache_listings_took(tmp_path, monkeypatch):
    """build_summary.json: the cache folders' listings (seconds over every thread, calls) and
    the wait at the end for the removals beside the build."""
    from test_live_panels import _full_build

    summary, _events = _full_build(tmp_path, monkeypatch)
    t = summary.timings
    assert t['cache_listing_calls'] >= 2 and t['cache_listings'] >= 0 and t['removals_waiting'] >= 0
    assert 'cache folder listings' in pipeline.timings_text(t)


def test_each_inventory_is_read_as_its_worldspace_is_culled(tmp_path, monkeypatch):
    """0.2.9.77: each worldspace with LOD has its cache inventory read on a thread as soon as it
    is culled, the same as read in the asset staging; each culling uses the cache's one listing;
    the bake's workers can start once staging's workers have ended, before the meshes are read."""
    from fo4grasslod import grassgen, grasscull

    from test_worldspaces import _culling_plugin

    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    data = tmp_path / 'Data'
    data.mkdir()
    (data / 'Test.esm').write_bytes(_culling_plugin())
    stage = tmp_path / 'stage'
    monkeypatch.setattr(staging, 'open_copy_session', _fake_session(data, stage))
    seen = []
    real_inventory, real_cull = staging.inventory_gid_models, grasscull.cull_cache

    def inventory(folder, *a, worldspace=gid.WORLDSPACE, **k):
        seen.append(('inventory', worldspace, threading.current_thread().name))
        return real_inventory(folder, *a, worldspace=worldspace, **k)

    def cull(*a, worldspace=gid.WORLDSPACE, found=None, **k):
        seen.append(('cull', worldspace, found is not None))
        return real_cull(*a, worldspace=worldspace, found=found, **k)

    monkeypatch.setattr(staging, 'inventory_gid_models', inventory)
    monkeypatch.setattr(grasscull, 'cull_cache', cull)
    gid.listings(reset=True)
    staged = staging.stage_active_assets(
        'fake.exe',
        'fake.pas',
        '',
        stage,
        worlds=('Commonwealth', 'Coast'),
        resources='xedit',
        generate=staging.GenerateRequest(workers=1, report_dir=str(tmp_path / 'r')),
        cull=staging.CullRequest(workers=1, report_dir=str(tmp_path / 'r')),
        on_workers_free=lambda: seen.append(('workers free',)),
        on_meshes=lambda folder, meshes: seen.append(('meshes',)),
    )
    # (the generated cache listed once for every culling, the culled one once for each
    # worldspace's inventory and once for the asset staging)
    assert gid.listings()['calls'] == 4
    culls = [x for x in seen if x[0] == 'cull']
    assert culls == [('cull', 'Commonwealth', True), ('cull', 'Coast', True), ('cull', 'Market', True)]
    reads = [x for x in seen if x[0] == 'inventory']
    assert [x[1] for x in reads] == ['Commonwealth', 'Coast'] and all(x[2].startswith('early-inventory') for x in reads)
    assert seen.index(('workers free',)) > seen.index(culls[-1]) and seen.index(('workers free',)) < seen.index(
        ('meshes',)
    )
    culled = Path(staged.gid_dir)
    for w in ('Commonwealth', 'Coast'):
        brightness, densest = {}, {}
        got = real_inventory(culled, brightness, densest, worldspace=w)
        wc = staged.worlds[w]
        assert wc.placements == {k: int(n) for k, (_p, n) in got.items()} and wc.densest_cells == densest
        assert wc.brightness.keys() == brightness.keys()
        assert all((wc.brightness[k] == brightness[k]).all() for k in brightness)
        assert staged.listing[w] == gid.discover_gid_files(culled, w)
