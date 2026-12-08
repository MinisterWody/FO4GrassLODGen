from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import json
import os
import shutil
import threading
import time

import numpy as np

from .gid import (
    WORLDSPACE,
    GidDiscovery,
    discover_gid_files,
    discover_gid_worlds,
    gid_worldspace,
    normalize_model_path,
    read_gid_raw,
)
from .materials import MaterialRecord, norm_asset, resolve_material, staged_path
from .source_nif import SourceMesh, read_source_mesh
from .bgsm import parse_material_bytes
from .xedit_stage import open_copy_session
from .filters import bypass_model
from .terrain import HIST_BINS, brightness_histogram
from . import progress as _progress


@dataclass(slots=True)
class WorldCache:
    """What the LOD of one worldspace needs of its grass cache (the bake runs per worldspace)."""

    edid: str
    # file name of the plugin that defines the worldspace ('' when the load order was not read)
    plugin: str = ''
    placements: dict[str, int] = field(default_factory=dict)
    brightness: dict[str, np.ndarray] = field(default_factory=dict)
    densest_cells: dict[str, str] = field(default_factory=dict)
    # its LODSettings file (worldspaces.LodSettings), or None: LOD blocks counted from 0
    lod: object = None


@dataclass(slots=True)
class StagedAssets:
    meshes: dict[str, SourceMesh]
    materials: dict[str, MaterialRecord]
    resolved_materials: dict[str, MaterialRecord]
    diffuse_resources: tuple[str, ...]
    normal_resources: tuple[str, ...] = ()
    specular_resources: tuple[str, ...] = ()
    # Models left out of the build: {model key: reason}. Their placements are not drawn.
    excluded: dict[str, str] = field(default_factory=dict)
    # The grass cache folder the build used (the generated one with GenerateRequest, the
    # culled one with CullRequest).
    gid_dir: str = ''
    # With CullRequest: the cull report (see grasscull.CullReport), else None.
    cull_report: dict | None = None
    # Blade brightness histogram of every model (terrain.brightness_histogram), from the
    # same pass over the cache that finds the models.
    brightness: dict[str, np.ndarray] = field(default_factory=dict)
    # File name of the grass cache cell with most placements of each model (3D preview patch).
    densest_cells: dict[str, str] = field(default_factory=dict)
    # Placements of each model over the whole cache (the order the billboard variants
    # give extra variants in).
    placements: dict[str, int] = field(default_factory=dict)
    # Seconds of each staging step: see pipeline.timings_text.
    timings: dict[str, float] = field(default_factory=dict)
    # where the game files came from: the mode, the parity verdicts (check mode)
    # or what the built-in reader left to xEdit (own mode)
    resource_reader: dict | None = None
    # The worldspaces that get LOD, in build order, with what their bake needs. The fields
    # above (placements, brightness, densest_cells) are those of all of them together.
    worlds: dict[str, WorldCache] = field(default_factory=dict)
    # Child worldspaces whose cache this build made or culled (no LOD of their own): {child: parent}
    children: dict[str, str] = field(default_factory=dict)
    # Every worldspace's cull report when more than one was culled ({editor ID: report})
    cull_reports: dict[str, dict] = field(default_factory=dict)
    # Every worldspace's generation report ({editor ID: report})
    generation_reports: dict[str, dict] = field(default_factory=dict)
    # {worldspace: its files in gid_dir} (gid.discover_gid_worlds), for the bake
    listing: dict = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class GenerateRequest:
    """Generate the grass cache from the load order instead of reading one."""

    ini_dir: str = ''  # folder with Fallout4.ini / Fallout4Custom.ini; '' = My Games\Fallout4
    workers: str | int = 'auto'
    folder_name: str = 'GeneratedGrass'
    # generation_report.json goes here ('' = beside the .gid files); the cache folder holds .gid only.
    report_dir: str = ''


@dataclass(slots=True, frozen=True)
class CullRequest:
    """Remove grass inside objects from the cache before it is used (see grasscull)."""

    config: str = ''  # GrassControl.ini-style settings file; '' = NGIO's defaults
    workers: str | int = 'auto'
    folder_name: str = 'CulledGrass'
    # Where the culled .gid files go ('' = <staging>/<folder_name>). The build uses
    # Output\Runtime\Grass so the culled cache ships with the LOD and the game reads it too.
    target_dir: str = ''
    # cull_report.json goes here ('' = beside the .gid files).
    report_dir: str = ''
    # Also remove the grass that stands in sealed spaces: inside buildings that cannot be entered and
    # inside rocks (grasscull's sealed-space test; needs the land of the worldspace;
    # Grass cache culling Medium).
    sealed: bool = False
    # With sealed: also remove the covered grass that sees almost none of the sky (the sky
    # test, hidden grass; Grass cache culling Strong).
    hidden: bool = False


@dataclass(slots=True)
class _LoadOrder:
    names: list[str]
    paths: dict[str, str]  # lower-case plugin name -> file
    data: Path | None
    # xEdit's resource containers, in its order, and the plugins Python could not
    # see in the Data folder (copied through xEdit; a virtual file system, for example)
    containers: tuple[str, ...] = ()
    through_xedit: tuple[str, ...] = ()


def _world_name(edid: str) -> str:
    """A worldspace's name for the progress text (Far Harbor for DLC03FarHarbor)."""
    from .worldspaces import KNOWN_NAMES

    return KNOWN_NAMES.get(edid.lower(), edid)


INVENTORY_CHUNK = 400  # files per call of the Rust read (the progress moves between calls)


class _Inventory:
    """``inventory_gid_models``'s sums, added up in the files' order: from the Python read of a
    file (``python``), or from the Rust read of files a chunk at a time (``rust``:
    inventory.rs, without the GIL). Both call ``progress`` as the files are added."""

    def __init__(self, files, brightness, densest, progress):
        self.files, self.brightness, self.densest, self.progress = files, brightness, densest, progress
        self.names: dict[str, str] = {}
        self.counts: dict[str, int] = {}
        self.most: dict[str, int] = {}

    def _add(self, i: int, p, groups) -> None:
        """File ``i`` (from 1) of the files: per group (key, path, blades, histogram or None)."""
        if self.progress is not None and (i % 200 == 0 or i == len(self.files)):
            self.progress(i, len(self.files))
        brightness = self.brightness
        in_cell: dict[str, int] = {}
        for key, path, count, hist in groups:
            self.names.setdefault(key, path)
            self.counts[key] = self.counts.get(key, 0) + count
            in_cell[key] = in_cell.get(key, 0) + count
            if hist is not None:
                brightness[key] = hist if key not in brightness else brightness[key] + hist
        if self.densest is not None:
            for key, n in in_cell.items():
                if n > self.most.get(key, 0):
                    self.most[key] = n
                    self.densest[key] = Path(p).name

    def python(self, start: int = 0) -> dict[str, tuple[str, int]]:
        """The files from ``start`` on, read in Python on threads."""
        brightness = self.brightness

        def read(p):
            # The file as it is stored: the counts and the brightness column are all
            # that is needed, not every blade's position and matrix. Per group: (key, the path as
            # spelled, blades, brightness histogram or None).
            raw = read_gid_raw(p)
            out = []
            for g in raw.groups:
                path = normalize_model_path(g.name.split(b'\0', 1)[0].decode('utf-8'))
                count = g.blade_count
                hist = None
                if brightness is not None and count:
                    column = np.concatenate([b.words[:, 3] for b in g.blocks])
                    hist = brightness_histogram(column.view('<f2').astype(np.float32))
                out.append((path.lower(), path, count, hist))
            return out

        rest = self.files[start:]
        with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1)), thread_name_prefix='inventory') as pool:
            for i, (p, groups) in enumerate(zip(rest, pool.map(read, rest)), start + 1):
                self._add(i, p, groups)
        return self.result()

    def rust(self) -> tuple[int, str]:
        """The files read in Rust, a chunk at a time, for as long as it reads them: (the files
        added, why it stopped, or '')."""
        from . import rust

        threads = max(1, min(8, os.cpu_count() or 1))
        bins = HIST_BINS if self.brightness is not None else 0
        done = 0
        while done < len(self.files):
            chunk = self.files[done : done + INVENTORY_CHUNK]
            try:
                layout, raw_names, hists = rust.inventory_read(chunk, threads, bins)
            except rust.Unavailable as e:
                return done, str(e)
            # (key, path as spelled) of each name, decoded where it is first added
            spelled: list = [None] * len(raw_names)
            for i, (p, groups) in enumerate(zip(chunk, layout), done + 1):
                for k, _count in groups:
                    if spelled[k] is None:
                        path = normalize_model_path(raw_names[k].decode('utf-8'))
                        spelled[k] = (path.lower(), path)
                self._add(i, p, [(*spelled[k], count, None) for k, count in groups])
            brightness = self.brightness
            for k, hist in enumerate(hists):
                if hist is not None:  # (a name with blades: one of the groups above)
                    key = spelled[k][0]
                    brightness[key] = hist if key not in brightness else brightness[key] + hist
            done += len(chunk)
        return done, ''

    def result(self) -> dict[str, tuple[str, int]]:
        return {key: (self.names[key], self.counts[key]) for key in sorted(self.counts)}


class _EarlyInventory:
    """Each worldspace's cache inventory (``inventory_gid_models``), read on a thread of its own
    as soon as the worldspace is culled, in the culls' order (beside the culls it takes about
    1 s, in the asset staging beside LOD density's writing nearly three times as long); the
    asset staging takes them in the worldspaces' order (``take``)."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(1, thread_name_prefix='early-inventory')
        self._runs: dict[str, tuple] = {}  # worldspace (lower case): (folder, future)

    def start(self, folder, world: str) -> None:
        folder = Path(folder)

        def read():
            found = discover_gid_files(folder, world)
            brightness: dict[str, np.ndarray] = {}
            densest: dict[str, str] = {}
            got = inventory_gid_models(folder, brightness, densest, worldspace=world, found=found)
            return found, got, brightness, densest

        self._runs[world.lower()] = (folder, self._pool.submit(read))

    def take(self, folder, world: str):
        """(listing, models, brightness, densest cells) of ``world`` read in ``folder``, or None
        when it was not; raises the read's error."""
        run = self._runs.pop(world.lower(), None)
        if run is None or run[0] != Path(folder):
            return None
        return run[1].result()

    def close(self) -> None:
        self._runs.clear()
        self._pool.shutdown(wait=True, cancel_futures=True)


def _same_inventory(a, b) -> str:
    """'' when two runs of ``inventory_gid_models`` came out the same, else what differs."""
    (out_a, bright_a, dense_a), (out_b, bright_b, dense_b) = a, b
    if out_a != out_b:
        return 'models'
    if dense_a != dense_b:
        return 'densest'
    if (bright_a is None) != (bright_b is None):
        return 'brightness'
    if bright_a is not None and (
        bright_a.keys() != bright_b.keys()
        or any(bright_a[k].dtype != bright_b[k].dtype or not np.array_equal(bright_a[k], bright_b[k]) for k in bright_a)
    ):
        return 'brightness'
    return ''


def inventory_gid_models(
    gid_dir: str | Path,
    brightness: dict[str, np.ndarray] | None = None,
    densest: dict[str, str] | None = None,
    worldspace: str = WORLDSPACE,
    progress=None,
    found: GidDiscovery | None = None,
) -> dict[str, tuple[str, int]]:
    """Every model the grass cache places.

    Maps the lower-cased model path (the key used everywhere else) to the path as the
    cache spells it and the number of placements over all cells, in sorted key order.
    ``brightness`` (optional dict) receives each model's blade brightness histogram, and
    ``densest`` (optional dict) the file name of the cell with most of its placements.
    ``progress(done, total)`` (optional) is called every 200 files read and after the last.
    ``found`` (optional): the folder's listing of ``worldspace``, if made already.

    The files are read in Rust under the Rust code setting (inventory.rs; 'check' reads them in
    both and compares), in Python with it off or where the Rust read stops (a file it would not
    read as the Python does: the Python read then says what is wrong with it).
    """
    if found is None:
        found = discover_gid_files(gid_dir, worldspace)
    files = found.files
    if not files:
        raise FileNotFoundError(f'No {found.worldspace}*.gid files under {found.root}')
    from . import rust

    use = rust.mode()
    if use == 'off':
        return _Inventory(files, brightness, densest, progress).python()
    if use == 'on':
        inv = _Inventory(files, brightness, densest, progress)
        t = time.perf_counter()
        done, why = inv.rust()
        tn = time.perf_counter() - t
        if done == len(files):
            rust.record('cache_inventory', verdict='used', rust_seconds=tn, files=len(files))
            return inv.result()
        t = time.perf_counter()
        out = inv.python(done)
        rust.record(
            'cache_inventory',
            verdict=f'python: {why}',
            rust_seconds=tn,
            python_seconds=time.perf_counter() - t,
            files=len(files),
        )
        return out
    # 'check': the Rust read into copies of the dicts, then the Python's, the reference, into them
    mine = _Inventory(
        files, None if brightness is None else dict(brightness), None if densest is None else dict(densest), None
    )
    t = time.perf_counter()
    done, why = mine.rust()
    tn = time.perf_counter() - t
    t = time.perf_counter()
    out = _Inventory(files, brightness, densest, progress).python()
    tp = time.perf_counter() - t
    if done < len(files):
        rust.record('cache_inventory', verdict=f'python: {why}', python_seconds=tp, rust_seconds=tn, files=len(files))
        return out
    differ = _same_inventory((mine.result(), mine.brightness, mine.densest), (out, brightness, densest))
    rust.record(
        'cache_inventory',
        verdict='DIFFERENT' if differ else 'same',
        python_seconds=tp,
        rust_seconds=tn,
        files=len(files),
        **({'differ': differ} if differ else {}),
    )
    return out


def _mesh_resource(model_path: str) -> str:
    s = norm_asset(model_path)
    return s if s.startswith('meshes\\') else 'meshes\\' + s


def _texture_resource(path: str) -> str:
    s = norm_asset(path)
    if s and not s.startswith('textures\\'):
        s = 'textures\\' + s
    return s


def _rest(seconds: float, marks: dict, *parts: str) -> float:
    """What of ``seconds`` is in none of the ``parts`` timed in ``marks``."""
    return max(0.0, seconds - sum(marks.get(k, 0.0) for k in parts))


def clear_gid_folder(folder: str | Path, worlds=None) -> int:
    """Remove the .gid files (and interrupted .gid.tmp files) a previous build left in ``folder``;
    with ``worlds`` (editor IDs), only those of these worldspaces.

    Only grass-cache files are touched, so a folder that also holds other output is safe."""
    root = Path(folder)
    removed = 0
    keep_others = worlds is not None
    want = {w.lower() for w in worlds or ()}
    try:
        # (the listing tells the files: no stat of each; see gid._gid_entries)
        with os.scandir(root) as it:
            entries = list(it)
    except OSError:  # (no such folder)
        return 0
    for e in entries:
        name = e.name.lower()
        if (name.endswith('.gid') or name.endswith('.gid.tmp')) and e.is_file():
            if keep_others:
                ws = gid_worldspace(e.name[:-4] if name.endswith('.tmp') else e.name)
                if ws is None or ws.lower() not in want:
                    continue
            os.unlink(e.path)
            removed += 1
    try:
        root.rmdir()  # only when nothing else is left
    except OSError:
        pass
    return removed


OLD_STAGING = '.old-'  # <staging folder>.old-<n>: an earlier build's, being removed
_REMOVALS: list[threading.Thread] = []


def _reset_staging_root(staging_root: str | Path) -> Path:
    stage = Path(staging_root)
    # Staging is a snapshot of the *current* winning resources, not a persistent cache.
    # Reusing files here can silently preserve an old mod/load-order winner across builds.
    if stage.exists():
        # The earlier build's folder is renamed and removed beside this build (its thousands of
        # files take seconds to delete on Windows); it is deleted here when it cannot be renamed.
        try:
            stage.rename(stage.with_name(f'{stage.name}{OLD_STAGING}{os.getpid()}-{time.monotonic_ns()}'))
        except OSError:
            shutil.rmtree(stage)
    remove_old_staging(stage)
    stage.mkdir(parents=True, exist_ok=True)
    return stage


def reset_runtime(runtime: str | Path) -> list[Path]:
    """Empty ``runtime`` (Output\\Runtime) for a new build: everything an earlier build and
    xLODGen left there goes, so a pack never mixes two builds. The folder is renamed and removed on
    a thread beside the build (as the staging folder, ``wait_for_removals``); when it cannot be
    renamed (a file in it open in another program), it is emptied in place. Returns the files
    that could not be removed (left where they were)."""
    runtime = Path(runtime)
    left: list[Path] = []
    if runtime.exists():
        try:
            runtime.rename(runtime.with_name(f'{runtime.name}{OLD_STAGING}{os.getpid()}-{time.monotonic_ns()}'))
        except OSError:
            for dirpath, dirnames, filenames in os.walk(runtime, topdown=False):
                d = Path(dirpath)
                for name in filenames:
                    try:
                        (d / name).unlink()
                    except OSError:
                        left.append(d / name)
                for name in dirnames:
                    try:
                        (d / name).rmdir()
                    except OSError:
                        pass  # (not empty: a file in it is left)
    remove_old_staging(runtime)
    runtime.mkdir(parents=True, exist_ok=True)
    return left


def remove_old_staging(stage: str | Path) -> None:
    """Remove the earlier builds' staging folders renamed beside ``stage`` (also those an
    interrupted build left), on a thread; ``wait_for_removals`` waits for it."""
    stage = Path(stage)
    prefix = stage.name + OLD_STAGING
    try:
        with os.scandir(stage.parent) as it:
            old = [e.path for e in it if e.name.startswith(prefix) and e.is_dir(follow_symlinks=False)]
    except OSError:
        return
    if not old:
        return

    def remove():
        for folder in old:
            shutil.rmtree(folder, ignore_errors=True)

    t = threading.Thread(target=remove, name='old-staging')
    t.start()
    _REMOVALS.append(t)


def wait_for_removals() -> float:
    """Wait for the removals of earlier builds' staging folders; the seconds waited."""
    t = time.perf_counter()
    while _REMOVALS:
        _REMOVALS.pop().join()
    return time.perf_counter() - t


class _Beside:
    """``fn()`` on a thread of its own from now on (the old culled cache's removal while the
    cache is generated); ``join`` waits for it, gives its result and raises its error."""

    def __init__(self, fn, name: str):
        self.result = None
        self.error: BaseException | None = None

        def run():
            try:
                self.result = fn()
            except BaseException as e:  # (raised by join)
                self.error = e

        self._thread = threading.Thread(target=run, name=name)
        self._thread.start()

    def join(self):
        self._thread.join()
        if self.error is not None:
            raise self.error
        return self.result


def stage_active_assets(
    fo4edit_exe: str | Path,
    copy_script: str | Path,
    gid_dir: str | Path,
    staging_root: str | Path,
    *,
    on_inventory=None,
    generate: GenerateRequest | None = None,
    cull: CullRequest | None = None,
    on_meshes=None,
    resources: str = 'check',
    worlds: tuple[str, ...] = (WORLDSPACE,),
    meter=None,
    on_culled=None,
    on_workers_free=None,
) -> StagedAssets:
    """Stage exactly the winning resources required by the current GID cache.

    ``worlds``: the worldspaces (editor IDs) that get LOD, the first built first. With
    ``generate`` or ``cull`` their child worldspaces (worldspaces.children_of) get a cache
    too, generated and culled like theirs, but no LOD.

    ``resources`` is where the game files come from: 'check' (xEdit, with the own
    reader run alongside and compared; ``parity_report.json`` beside the staging folder),
    'own' (the built-in reader, xEdit only where needed) or 'xedit' (see ``resources``).

    With ``generate`` the cache is first generated from the load order into the
    staging folder, and ``gid_dir`` is ignored. With ``cull`` the cache, read or
    generated, is then copied without the grass that stands inside objects, and the build uses
    the copy. ``StagedAssets.gid_dir`` names the folder used.

    xEdit performs only resource-precedence resolution/copy. Python discovers the dependency
    closure and parses all NIF/BGSM data. FO4 lighting materials are staged as a coordinated
    diffuse/normal/smooth-spec set so the billboard renderer can bake matching LOD maps.

    The dependency closure needs several copy passes (meshes -> materials -> root materials ->
    diffuse -> normal/smooth-spec). They all run inside ONE xEdit launch: the copy session keeps
    xEdit open and feeds it each pass as soon as Python has parsed the previous one.

    ``on_inventory`` is called once with the result of ``inventory_gid_models`` as soon as
    the grass cache has been read, before any resource is copied.

    ``on_meshes`` is called once with (the grass cache folder, {model: SourceMesh})
    as soon as the cache is final and grass meshes are read: with ``generate``, right after
    the generation and culling, with the meshes of every grass type of the load order (more
    than the cache may place); otherwise once the cache's own meshes are read,
    before their materials and textures are staged. A model can still be left out after that
    (no material or diffuse texture); the dict is a copy.

    ``on_culled`` (with ``generate`` and ``cull``) is called with (worldspace, the culled cache's
    folder, the same meshes) as soon as each worldspace's culled cache is final, in order, before
    the next is culled, so its LOD density can start while they are; ``on_meshes`` still
    follows as above. Each worldspace's
    inventory is read then too, on a thread.

    ``on_workers_free`` (optional) is called with no arguments once the generation's and the
    culling's worker processes have ended (or when there were none), before the assets are
    staged: the bake's can start then.

    ``meter`` (optional, progress.Meter): the progress bar's bands of the generation, the
    culling and the assets (``gen:<world>``, ``cull:<world>``, ``assets``) begin here.
    """
    t_start = time.perf_counter()
    worlds = tuple(worlds) or (WORLDSPACE,)
    main = worlds[0]
    meter = meter or _progress.NoMeter()
    if generate is None:
        listing = discover_gid_worlds(gid_dir, worlds)
        found = [listing[w] for w in worlds]
        if not any(f.files for f in found):
            names = ', '.join(f'{w}*.gid' for w in worlds)
            raise FileNotFoundError(f'No {names} files under {found[0].root}')
    stage = _reset_staging_root(staging_root)
    # (staging's parts; 'start': before the load order is read, the staging folder's reset in it)
    marks: dict[str, float] = {'start': time.perf_counter() - t_start}
    clock = [time.perf_counter()]

    def lap(name):
        now = time.perf_counter()
        marks[name] = marks.get(name, 0.0) + now - clock[0]
        clock[0] = now

    from . import resources as res_mod

    helpers = None
    if resources != 'xedit' or (cull is not None and generate is not None):
        # the helper processes start while xEdit loads
        try:
            helpers = _Helpers()
        except Exception as e:
            print(f'[resources] helper processes unavailable ({e})', flush=True)
    # the generation's and the culling's workers start now, while the load order and
    # the plugins are read; both then run on them (stagepool)
    pool = [_staging_pool(generate, cull)]
    session = res_mod.open_session(resources, fo4edit_exe, copy_script, stage, helpers, xedit_factory=open_copy_session)
    # (with culling, each worldspace's cache inventory is read as soon as it is culled)
    early_inventory = _EarlyInventory() if cull is not None else None
    with session, _closing(lambda: helpers), _closing(lambda: pool[0]), _closing(lambda: early_inventory):
        # xEdit loads the load order while Python reads the grass cache.
        session.start()
        order = None
        world_info = None
        if generate is not None or cull is not None or worlds != (WORLDSPACE,):
            order = _load_order(session, stage)
            lap('xedit_load_order')
            # the worldspaces of the load order (their plugins and children), read on a thread
            # while the first worldspace's cache is generated
            world_info = _WorldInfo(order)
        # with the load order: the child worldspaces that get a cache, and the other worldspaces
        more_worlds = (
            (lambda: world_info.plan(worlds))
            if world_info is not None
            else (lambda: [(w, None, 0) for w in worlds[1:]])
        )
        # Culling after generation: its plugin read runs alongside the generation,
        # and xEdit copies the collision meshes meanwhile (see _CullPrep).
        prep = None
        server = None
        if cull is not None and generate is not None:
            if order.containers and not order.through_xedit:
                server = getattr(session, 'server_for', lambda c: None)(list(order.containers))
                if server is None:
                    server = res_mod.ServerHandle(list(order.containers), (), helpers)
            prep = _CullPrep(
                order, cull, stage, helpers, server=server, check_with_xedit=resources != 'own', world=main
            )
        # the other worldspaces' culling reads queue on the plugin helper behind the first's
        cull_reads = _CullReads(order, helpers, more_worlds) if prep is not None and helpers is not None else None
        if cull_reads is not None:
            prep.keep_helper = True
        early_meshes: dict = {}
        generated: dict[str, dict] = {}
        # each generated worldspace's land, for culling's sealed-space test
        lands: dict[str, dict] = {}
        more = more_worlds
        children: dict[str, str] = {}
        old_culled = None
        if cull is not None:
            # This build's worldspaces' culled files from an earlier build go (others stay), on a
            # thread while the cache is generated (thousands of files take seconds on Windows).
            # (Not with the cache to cull in that folder: culling then says so, the files kept.)
            target = Path(cull.target_dir) if cull.target_dir else stage / cull.folder_name
            if not (gid_dir and target.resolve() == Path(gid_dir).resolve()):
                old_culled = _Beside(
                    lambda: clear_gid_folder(target, [main] + [w for w, _p, _u in more_worlds()]), 'old-culled-cache'
                )
        if generate is not None:
            t_gen = time.perf_counter()
            gid_dir = generate_grass_cache(
                session,
                stage,
                generate,
                order,
                timings=marks,
                before_generate=(lambda gen: prep.prefetch(session, gen)) if prep else None,
                meshes_out=early_meshes,
                pool=pool[0],
                world=main,
                more=more,
                reports=generated,
                meter=meter,
                # (the land for culling's sealed-space test, only when it runs)
                **({'lands': lands} if cull is not None and cull.sealed else {}),
            )
            clock[0] = time.perf_counter()
            marks['generation_rest'] = _rest(
                clock[0] - t_gen, marks, 'generation_plugins', 'generation_meshes', 'generation', 'generation_worlds'
            )
        report = None
        cull_reports: dict[str, dict] = {}
        if cull is not None:
            t_cull = time.perf_counter()
            plan = more()
            names = [main] + [w for w, _p, _u in plan]
            listed = discover_gid_worlds(gid_dir, names)  # (one listing of the cache for all)
            culled = [main] + [w for w, _p, _u in plan if listed[w].files]
            t = time.perf_counter()
            if old_culled is not None:
                old_culled.join()  # (removed while the cache was generated)
            marks['cull_old_files_waiting'] = time.perf_counter() - t
            source = gid_dir
            sizes = {w: len(listed[w].files) for w in names}
            for w, n in sizes.items():
                if n:
                    meter.expect(f'cull:{w}', _progress.est_cull(n))
                else:
                    meter.drop(f'cull:{w}')
            for w in culled:
                if not sizes.get(w):
                    continue
                meter.begin(
                    f'cull:{w}',
                    f'Removing grass inside objects: {_world_name(w)}',
                    'staging',
                    parts={'survey': 0.15, 'cells': 0.85},
                    cost=_progress.est_cull(sizes[w]),
                )
                t_world = time.perf_counter()
                got_dir, got = cull_grass_cache(
                    session,
                    stage,
                    source,
                    cull,
                    order,
                    timings=marks if w == main else None,
                    prep=prep if w == main else None,
                    pool=pool[0],
                    world=w,
                    server=server if resources == 'own' else None,
                    read=cull_reads.get(w) if cull_reads is not None and w != main else None,
                    meter=meter,
                    found=listed[w],
                    **(
                        {
                            'land': lands.get(w.lower()),
                            'parent': next(((p, u) for x, p, u in plan if x == w and p is not None), None),
                        }
                        if cull.sealed
                        else {}
                    ),
                )
                if w != main:
                    marks['cull_worlds'] = marks.get('cull_worlds', 0.0) + time.perf_counter() - t_world
                cull_reports[w] = got
                if w == main:
                    report = got
                if w in worlds:  # (a worldspace with LOD: its inventory, read while the others are culled)
                    early_inventory.start(got_dir, w)
                if on_culled is not None and early_meshes:
                    on_culled(w, got_dir, dict(early_meshes))
                gid_dir = got_dir
            if cull_reads is not None:
                marks['cull_worlds_read_waiting'] = cull_reads.waited
                helpers.close('plugins')
            clock[0] = time.perf_counter()
            marks['cull_rest'] = _rest(
                clock[0] - t_cull, marks, 'cull_plugins', 'cull', 'cull_xedit_meshes', 'cull_worlds'
            )
        if pool[0] is not None:
            t = time.perf_counter()
            pool[0].close()
            pool[0] = None
            marks['assets_pool_close'] = time.perf_counter() - t
        if on_workers_free is not None:
            # (the bake's workers start now, while the assets are staged)
            t = time.perf_counter()
            on_workers_free()
            marks['assets_bake_start'] = marks.get('assets_bake_start', 0.0) + time.perf_counter() - t
        if world_info is not None:
            # (the children this build made or culled a cache for; with a cache folder of
            # one's own they are left as they are)
            children = {
                w: parent for w, parent, _use in more() if parent is not None and (w in generated or w in cull_reports)
            }
        listed = discover_gid_worlds(gid_dir, worlds)  # (one listing of the culled cache for all)
        built = [w for w in worlds if listed[w].files]
        for w in worlds:
            if w not in built:
                print(f'[grass cache] WARNING: no {w} grass cache files; {w} gets no grass LOD', flush=True)
        if not built:
            raise FileNotFoundError(f'No {", ".join(worlds)} grass cache files under {gid_dir}')
        told = []

        def meshes_known(folder, meshes):
            if on_meshes and not told:
                told.append(True)
                t = time.perf_counter()
                on_meshes(folder, meshes)
                marks['assets_bake_start'] = marks.get('assets_bake_start', 0.0) + time.perf_counter() - t

        if early_meshes:
            # The generator read every grass mesh of the load order already: the cache is
            # final here, before its models are even listed.
            meshes_known(gid_dir, dict(early_meshes))
        for w in worlds:
            if w not in built:
                meter.drop(f'world:{w}')
        meter.drop_all('load', 'gen:', 'cull:')  # (those that did not run)
        meter.begin(
            'assets',
            'Staging the grass assets',
            'staging',
            parts={'inventory': 0.4, 'meshes': 0.2, 'materials': 0.15, 'textures': 0.25},
        )
        staged = _stage_with_session(
            session,
            gid_dir,
            stage,
            on_inventory,
            meshes_known,
            worlds=tuple(built),
            meter=meter,
            listed=listed,
            early=early_inventory,
        )
        staged.listing = {w: listed[w] for w in built}
        t = time.perf_counter()
        for w, wc in staged.worlds.items():
            info = world_info.get(w) if world_info is not None else None
            wc.plugin = info.plugin if info is not None else ''
            if w.lower() != WORLDSPACE.lower():
                wc.lod = _lod_settings(session, stage, w)
        marks['assets_lod_settings'] = time.perf_counter() - t
        lap('assets')
        # (the parts of it: see pipeline._ASSETS_PARTS)
        for k, v in staged.timings.items():
            marks[k] = marks.get(k, 0.0) + v
        marks['assets_rest'] = _rest(marks['assets'], marks, *[k for k in marks if k.startswith('assets_')])
        staged.gid_dir = str(gid_dir)
        staged.cull_report = report
        staged.cull_reports = cull_reports if len(cull_reports) > 1 else {}
        staged.generation_reports = generated
        staged.children = children
        staged.timings = marks
    # how the built-in reader did
    staged.resource_reader = _reader_report(session, resources, Path(staging_root).parent)
    return staged


class _WorldInfo:
    """The load order's worldspaces (worldspaces.read_worlds), read on a thread."""

    def __init__(self, order: _LoadOrder):
        self.worlds: dict = {}
        self.error: BaseException | None = None

        def read():
            from . import worldspaces

            try:
                self.worlds = worldspaces.read_worlds(order.names, order.paths)
            except BaseException as e:  # (reported; the build goes on without the children)
                self.error = e

        self._thread = threading.Thread(target=read, name='worldspaces', daemon=True)
        self._thread.start()

    def get(self, edid: str):
        self._thread.join()
        return self.worlds.get(edid.lower())

    def plan(self, worlds: tuple[str, ...]) -> list[tuple[str, str | None, int]]:
        """After the first worldspace: (editor ID, parent or None, PNAM) of every other
        worldspace, each followed by its children (those of the first come first); a child
        that has no land and takes none from its parent is left out."""
        from . import worldspaces

        self._thread.join()
        if self.error is not None:
            print(
                f'[worldspaces] WARNING: the worldspaces could not be read ({self.error}); no child worldspaces',
                flush=True,
            )
        keys = {w.lower() for w in worlds}
        out: list[tuple[str, str | None, int]] = []
        for i, w in enumerate(worlds):
            if i:
                out.append((w, None, 0))
            for c in worldspaces.children_of(self.worlds, w):
                if c.key in keys or not (c.has_land or c.parent_use & worldspaces.USE_LAND):
                    continue
                out.append((c.edid, w, c.parent_use))
        return out


def _lod_settings(session, stage: Path, world: str):
    """The worldspace's LODSettings file (worldspaces.LodSettings), or None."""
    from . import worldspaces

    res = worldspaces.lod_settings_resource(world)
    try:
        session.copy([res], allow_missing=True)
        p = staged_path(stage, res)
        got = worldspaces.parse_lod_settings(p.read_bytes()) if p.is_file() else None
    except Exception as e:  # (LOD blocks are then counted from 0)
        print(f'[worldspaces] WARNING: {res} not read ({e})', flush=True)
        return None
    if got is None:
        print(f'[worldspaces] WARNING: {res} not found; {world} LOD blocks are counted from cell 0, 0', flush=True)
    return got


def _reader_report(session, mode: str, report_dir: Path) -> dict:
    """The parity report (check mode, written to ``report_dir``) or what the built-in reader did."""
    from . import resources as res_mod

    out: dict = {'mode': mode}
    if isinstance(session, res_mod.CheckingSession):
        parity = session.parity
        for line in parity.lines():
            print(line, flush=True)
        d = parity.to_dict()
        d['mode'] = mode
        try:
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / res_mod.REPORT_NAME).write_text(json.dumps(d, indent=2) + '\n', encoding='utf-8')
        except OSError as e:
            print(f'[parity] WARNING: {res_mod.REPORT_NAME} not written ({e})', flush=True)
        out['parity'] = parity.verdicts()
    elif isinstance(session, res_mod.OwnSession):
        out['fallback'] = session.fallback
        out['through_xedit'] = len(session.through_xedit)
        out['xedit_started'] = session.xedit is not None
        if session.setup is not None:
            out['own_setup'] = session.setup.to_dict()
    return out


def _generation_workers(value) -> int:
    if str(value).strip().lower() in ('', 'auto'):
        return max(1, (os.cpu_count() or 2) - 1)
    return max(1, int(value))


# Culling a dense cell holds its collision triangles and the pair arrays of one query step.
_CULL_WORKER_BYTES = 768 * 1024**2


def _cull_workers(value) -> int:
    """Workers for grass culling: as asked, or for Auto all cores but one within the free RAM."""
    if str(value).strip().lower() not in ('', 'auto'):
        return max(1, int(value))
    from .workers import _physical_memory_info_bytes

    n = max(1, (os.cpu_count() or 2) - 1)
    _total, available = _physical_memory_info_bytes()
    if available:
        n = min(n, max(1, int(available * 0.8) // _CULL_WORKER_BYTES))
    return n


def _staging_pool(generate, cull):
    """The workers the generation (or, without it, the culling) will use, started
    now; None for one worker or when the pool cannot start (each then starts its own)."""
    if generate is not None:
        n = _generation_workers(generate.workers)
    elif cull is not None:
        n = _cull_workers(cull.workers)
    else:
        return None
    if n <= 1:
        return None
    try:
        from .stagepool import StagingPool

        return StagingPool(n)
    except Exception as e:
        print(f'[grass cache] worker pool not started ({e}); the workers start when needed', flush=True)
        return None


def _load_order(session, stage: Path) -> _LoadOrder:
    """The plugins xEdit loaded, in load order, and where each file is.

    Plugins missing from the Data folder (for example behind a virtual file system) are copied
    through xEdit first.
    """
    lo = session.load_order()
    names = [n for n in lo.plugins if n.lower().endswith(('.esm', '.esp', '.esl')) and '.hardcoded.' not in n.lower()]
    if not names:
        raise RuntimeError('xEdit reported no loaded plugins')
    data = Path(lo.data_path) if lo.data_path else None
    paths: dict[str, str] = {}
    absent = []
    for n in names:
        p = data / n if data else None
        if p is not None and p.is_file():
            paths[n.lower()] = str(p)
        else:
            absent.append(n)
    if absent:
        session.copy(absent, allow_missing=True)
        for n in absent:
            p = staged_path(stage, norm_asset(n))
            if p.is_file():
                paths[n.lower()] = str(p)
    dropped = [n for n in names if n.lower() not in paths]
    for n in dropped:
        print(f'[load order] WARNING: plugin file not found, left out: {n}', flush=True)
    names = [n for n in names if n.lower() in paths]
    print(f'[load order] {len(names)} plugins (Data: {data})', flush=True)
    return _LoadOrder(names, paths, data, tuple(lo.containers), tuple(absent))


def generation_report_name(world: str) -> str:
    """The Commonwealth's generation_report.json; another worldspace's generation_report_<editor ID>.json."""
    return 'generation_report.json' if world.lower() == WORLDSPACE.lower() else f'generation_report_{world}.json'


def land_refs(state) -> dict:
    """A grassgen.LoadOrderData's land: {cell (x, y): its LandRef}, for the sealed-space test."""
    return {xy: c.land for xy, c in state.cells.items() if c.land is not None}


def read_land(order: _LoadOrder, world: str, parent: str | None = None, use: int = 0) -> dict:
    """The land of ``world`` read from the load order (the culling's sealed-space test without
    a generated cache): a child worldspace that uses its parent's land (PNAM) gets the parent's."""
    from . import grassgen

    state = grassgen.read_load_order(order.names, order.paths, log=lambda m: None, world=world)
    if parent is not None and use & grassgen.USE_PARENT_LAND:
        ps = grassgen.read_load_order(order.names, order.paths, log=lambda m: None, world=parent)
        state = grassgen.child_state(ps, state, use)
    return land_refs(state)


def cull_report_name(world: str) -> str:
    """The Commonwealth's cull_report.json; another worldspace's cull_report_<editor ID>.json."""
    return 'cull_report.json' if world.lower() == WORLDSPACE.lower() else f'cull_report_{world}.json'


def generate_grass_cache(
    session,
    stage: Path,
    request: GenerateRequest,
    order: _LoadOrder | None = None,
    *,
    timings: dict | None = None,
    before_generate=None,
    meshes_out: dict | None = None,
    pool=None,
    world: str = WORLDSPACE,
    more=None,
    reports: dict | None = None,
    meter=None,
    lands: dict | None = None,
) -> Path:
    """Write the grass cache of the worldspace ``world`` (editor ID) for the active load order
    into the staging folder.

    ``lands`` (optional): filled with each generated worldspace's land, {world (lower case):
    {cell: grassgen.LandRef}}, for culling's sealed-space test.

    xEdit reports the load order and Data folder; ``grassgen`` reads the plugins and places the grass
    as Fallout4.exe does. Returns the folder holding the generated .gid files. ``meshes_out``
    (optional dict) receives the grass meshes read on the way, by model path as the cache
    spells it.

    ``more`` (optional): called once ``world`` is done, it gives the other worldspaces as
    (editor ID, parent or None, parent's PNAM); they are generated into the same folder (a child on
    its parent's land as grassgen.child_state says). ``reports`` (optional dict) receives every
    worldspace's report by editor ID; ``world``'s is generation_report.json, another's
    generation_report_<editor ID>.json. ``meter`` (optional): each worldspace's band
    ``gen:<world>`` of the progress bar.
    """
    from . import grassgen

    meter = meter or _progress.NoMeter()
    meter.begin(
        f'gen:{world}',
        f'Generating the grass cache: {_world_name(world)}',
        'staging',
        cost=meter.cost(f'gen:{world}', _progress.est_generate(_progress.guess_cells(world))),
    )
    meter.detail('reading the plugins')
    out = stage / request.folder_name
    print('[grass cache] generating the grass cache from the load order', flush=True)
    try:
        order = order or _load_order(session, stage)
    except RuntimeError as e:
        raise RuntimeError(f'{e}; cannot generate the grass cache') from None
    names, paths = order.names, order.paths
    marks = timings if timings is not None else {}
    t = time.perf_counter()
    state = grassgen.read_load_order(names, paths, log=lambda m: print(m, flush=True), world=world)
    marks['generation_plugins'] = time.perf_counter() - t
    if state.world_id is None:
        raise RuntimeError(f'no {world} worldspace in the load order')
    if lands is not None:
        lands[world.lower()] = land_refs(state)
    print(
        f'[grass cache] {len(state.grass)} grass types, {len(state.ltex)} land textures, '
        f'{len(state.cells):,} {world} cells, default water {state.default_water:g}',
        flush=True,
    )
    # Group sizes depend on each mesh's triangle count, so stage the grass meshes first.
    models = sorted({g.model for g in state.grass.values()}, key=str.lower)
    meter.detail(f'reading the meshes of {len(models)} grass models')
    session.copy([_mesh_resource(m) for m in models], allow_missing=True)
    caps: dict[str, int] = {}
    for m in models:
        p = staged_path(stage, _mesh_resource(m))
        if not p.is_file():
            continue
        try:
            mesh = read_source_mesh(p)
            caps[m.lower()] = grassgen.group_cap(len(mesh.triangles))
            if meshes_out is not None:
                meshes_out[normalize_model_path(m)] = mesh
        except Exception as e:
            print(f'[grass cache] WARNING: {m}: triangle count unknown ({e}); using the default group size', flush=True)
    ini = Path(request.ini_dir) if request.ini_dir else grassgen.game_ini_dir()
    settings = grassgen.read_grass_settings(ini)
    print(
        f'[grass cache] iMinGrassSize={settings.min_grass_size} iMaxGrassTypesPerTexure={settings.max_types_per_texture} '
        f'fTexturePctThreshold={settings.texture_pct_threshold:g} '
        f'({", ".join(settings.sources) if settings.sources else "defaults; no [Grass] settings found in " + str(ini)})',
        flush=True,
    )

    def progress(i, n, blades):
        print(f'[grass cache] [{i:,}/{n:,}] cells, {blades:,} blades', flush=True)
        meter.part('', i, n, _progress.counted(i, n, 'cells'))

    marks['generation_meshes'] = time.perf_counter() - t - marks['generation_plugins']
    if before_generate is not None:
        # (xEdit is free from here until the cache is written)
        before_generate(state)
    # the other worldspaces' plugins are read on a thread while this one is generated
    others = _OtherWorldReads(names, paths, more) if more is not None else None
    t = time.perf_counter()
    workers = _generation_workers(request.workers)
    report = grassgen.generate_cache(
        state,
        out,
        settings,
        caps,
        workers=workers,
        log=lambda m: print(m, flush=True),
        progress=progress,
        pool=pool if pool is not None and pool.workers == workers else None,
    )
    marks['generation'] = time.perf_counter() - t
    report_dir = Path(request.report_dir) if request.report_dir else out
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / generation_report_name(world)).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if reports is not None:
        reports[world] = report
    if others is not None:
        t = time.perf_counter()
        states = {world.lower(): state}
        for other, parent, use in others.plan():
            got = others.state(other)
            if got.world_id is None:
                print(f'[grass cache] WARNING: no {other} worldspace in the load order', flush=True)
                meter.drop(f'gen:{other}')
                continue
            if parent is not None:
                ps = states.get(parent.lower())
                if ps is None:
                    ps = states[parent.lower()] = grassgen.read_load_order(names, paths, world=parent)
                got = grassgen.child_state(ps, got, use)
            else:
                states[other.lower()] = got
            if lands is not None:
                lands[other.lower()] = land_refs(got)
            cells = len(grassgen.grass_cells(got))
            if not cells:
                print(f'[grass cache] {other}: no cells with grass', flush=True)
                meter.drop(f'gen:{other}')
                meter.drop(f'cull:{other}')
                continue
            meter.begin(
                f'gen:{other}',
                f'Generating the grass cache: {_world_name(other)}',
                'staging',
                cost=_progress.est_generate(cells),
            )
            whose = (
                f' (a child of {parent}, on its land)' if parent is not None and use & grassgen.USE_PARENT_LAND else ''
            )
            print(f'[grass cache] {other}{whose}: default water {got.default_water:g}', flush=True)
            rep = grassgen.generate_cache(
                got,
                out,
                settings,
                caps,
                workers=workers,
                log=lambda m: print(m, flush=True),
                progress=progress,
                pool=pool if pool is not None and pool.workers == workers else None,
            )
            if parent is not None:
                rep['parent'] = parent
            (report_dir / generation_report_name(other)).write_text(json.dumps(rep, indent=2) + '\n', encoding='utf-8')
            if reports is not None:
                reports[other] = rep
        if marks is not None:
            marks['generation_worlds'] = time.perf_counter() - t
    print(f'[grass cache] written to {out.resolve()}', flush=True)
    return out


class _OtherWorldReads:
    """The plugin reads of the other worldspaces' grass generation (grassgen.read_load_order),
    on a thread while the first worldspace's cache is generated (in the worker processes).
    Each is handed over in the plan's order, with its log lines; one that failed on the
    thread is read again where it is asked for, so its error comes from there."""

    def __init__(self, names, paths, more):
        self._names, self._paths = names, paths
        self._plan = None
        self._done: dict[str, threading.Event] = {}
        self._got: dict[str, tuple] = {}
        self._planned = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(more,), name='other-worldspaces', daemon=True)
        self._thread.start()

    def _run(self, more):
        from . import grassgen

        try:
            self._plan = list(more())
        except BaseException as e:
            self._plan = e
        for w, _parent, _use in self._plan if isinstance(self._plan, list) else ():
            self._done.setdefault(w.lower(), threading.Event())
        self._planned.set()
        for w, _parent, _use in self._plan if isinstance(self._plan, list) else ():
            lines: list[str] = []
            try:
                got = grassgen.read_load_order(self._names, self._paths, log=lines.append, world=w)
                self._got[w.lower()] = (got, lines)
            except BaseException as e:  # (read again by state(), which raises it there)
                self._got[w.lower()] = (e, lines)
            self._done[w.lower()].set()

    def plan(self) -> list:
        self._planned.wait()
        if isinstance(self._plan, BaseException):
            raise self._plan
        return list(self._plan)

    def state(self, world: str):
        from . import grassgen

        self._done[world.lower()].wait()
        got, lines = self._got.pop(world.lower())
        for line in lines:
            print(line, flush=True)
        if isinstance(got, BaseException):
            return grassgen.read_load_order(self._names, self._paths, log=lambda m: print(m, flush=True), world=world)
        return got


class _CullReads:
    """The culling's plugin reads of the other worldspaces (_read_placements), queued on the
    plugin helper process behind the first worldspace's: they are read while the first is
    generated and culled. ``get(world)`` gives a callable for cull_grass_cache's ``read``."""

    def __init__(self, order: _LoadOrder, helpers: _Helpers, more):
        from . import rust

        self.waited = 0.0
        self._futures: dict = {}
        self._ready = threading.Event()

        def submit():
            try:
                for w, _parent, _use in more():
                    self._futures[w.lower()] = helpers.submit(
                        _read_placements, order.names, order.paths, rust.setting(), w
                    )
            except Exception as e:  # (each worldspace is then read where it is culled)
                print(f'[cull] the other worldspaces are read where they are culled ({e})', flush=True)
            finally:
                self._ready.set()

        threading.Thread(target=submit, name='cull-reads', daemon=True).start()

    def get(self, world: str):
        def read():
            from . import rust

            t = time.perf_counter()
            self._ready.wait()
            future = self._futures.pop(world.lower(), None)
            if future is None:
                return None
            try:
                state, placed, _sec, records = future.result()
            except Exception as e:  # (read where it is culled)
                print(f'[cull] the plugin read of {world} in the helper failed ({e!r}); reading it here', flush=True)
                return None
            finally:
                self.waited += time.perf_counter() - t
            rust.merge(records)
            return state, placed

        return read


def _read_placements(names: list[str], paths: dict[str, str], rust_mode: str | None = None, world: str = WORLDSPACE):
    """The culling's plugin read, in a helper process: (state, placed, seconds, the
    Rust code's records)."""
    from . import rust, placements

    if rust_mode is not None:
        rust.configure(rust_mode)
    rust.parity_reset()
    t = time.perf_counter()
    state = placements.read_placement_data(names, paths, world=world)
    placed = placements.flatten(state) if state.world_id is not None else None
    # the references are in ``placed``: the rest of the build reads only the bases,
    # the grass forms and the plugins, so the references are not sent back
    import dataclasses

    state = dataclasses.replace(state, refs={}, packin_refs={}, deleted=set())
    return state, placed, time.perf_counter() - t, rust.parity()


def _warm_helper() -> None:
    """Load the modules a helper process needs while xEdit starts."""
    from . import archives, placements  # noqa: F401


class _closing:
    """Closes the helpers (if any) when staging ends."""

    def __init__(self, get):
        self.get = get

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        h = self.get()
        if h is not None:
            h.close()


class _Helpers:
    """Two spawned processes for the reads that would otherwise share the main process's GIL
    with the generation's plugin read: the culling's plugin read and the archive
    index, one process each (a failure in one, such as the Rust library, leaves the other
    alone). Started with xEdit, so their start-up is hidden behind its load."""

    def __init__(self):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        self.pools = {
            k: ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context('spawn')) for k in ('plugins', 'archives')
        }
        self._warm = [pool.submit(_warm_helper) for pool in self.pools.values()]

    def submit(self, fn, *args, kind: str = 'plugins'):
        return self.pools[kind].submit(fn, *args)

    def close(self, kind: str | None = None) -> None:
        for k, pool in self.pools.items():
            if kind is None or k == kind:
                pool.shutdown(wait=False, cancel_futures=True)


def _log_rust(info: dict) -> None:
    """One line on the Rust library (the Rust pilot)."""
    if not info:
        return
    if info.get('loaded') and info.get('used') and not info.get('different'):
        print(
            f"[rust] {Path(info['path']).name} loaded (ABI {info['abi']}): archive name tables read with it, "
            f"{info['used']:,} in all; the first {info['checked']} checked against the Python code, the same",
            flush=True,
        )
    elif info.get('different') or (info.get('loaded') and info.get('reason')):
        print(
            f"[rust] WARNING: {Path(info['path']).name} not used ({info['reason']}); the Python code reads the archives",
            flush=True,
        )
    else:
        print(
            f"[rust] library not used ({info.get('reason') or 'nothing to read'}); the Python code reads the archives",
            flush=True,
        )


# How many meshes xEdit copies to check the archive reader, at most, by kind.
CHECK_OVERRIDDEN = 300
CHECK_LOOSE = 100
CHECK_MISSING = 50
CHECK_ARCHIVES = 200
CHECK_TOTAL = 500


class _CullPrep:
    """What grass culling needs before the generated cache exists, done while it is generated:
    the plugins' references are read (in a helper process), and once the cells with grass textures are known, the collision meshes of everything placed near them
    are made available. These are all the meshes culling can need (it needs those near a
    blade), so culling then copies nothing more, and it reads the same files: its result is the
    same.

    The meshes are read straight from the archives where Python can do it exactly
    as xEdit does (``archives``): xEdit lists its resource containers with the load order, a
    helper process indexes them, and xEdit copies a sample (every overridden mesh up to a
    limit, loose files, missing ones, one per archive, the first ones) that is compared byte
    for byte. Any difference, a container Python cannot read, or plugins Python could not see
    (a virtual file system) and xEdit copies every mesh as."""

    world = WORLDSPACE
    keep_helper = False  # other worldspaces' plugin reads are queued on the plugin helper

    def __init__(
        self,
        order: _LoadOrder,
        request: CullRequest,
        stage: Path,
        helpers: _Helpers | None = None,
        *,
        server=None,
        check_with_xedit: bool = True,
        world: str = WORLDSPACE,
    ):
        from . import placements

        self.world = world
        self.request = request
        self.stage = stage
        self.order = order
        self.state = self.placed = None
        self.error: BaseException | None = None
        self.fetched: list[str] = []
        self.copy_seconds = 0.0
        self.read_seconds = 0.0
        self.read_where = 'thread'
        self._copier = None
        # what the copier will copy, and what it has: culling starts each cell as
        # soon as its meshes are there
        self.plan: set[str] | None = None
        self._have: set[str] = set()
        self._done = False
        self._cond = threading.Condition()
        # the archive reader: decided once, before the copier copies anything else
        self.sources = None
        self.mesh_reader: dict = {}
        self._served: set[str] = set()
        self._decided = False
        self._place_future = None
        self._helpers = helpers
        # the archive reader (resources.ServerHandle for order.containers), and
        # whether xEdit checks a sample of it first (not with the built-in reader alone)
        self._server = server
        self._check_with_xedit = check_with_xedit
        if server is None and order is not None and order.containers and not order.through_xedit:
            from . import resources as res_mod

            self._server = res_mod.ServerHandle(list(order.containers), (), helpers)
        if helpers is not None:
            try:
                from . import rust

                self._place_future = helpers.submit(_read_placements, order.names, order.paths, rust.setting(), world)
            except Exception as e:  # (a pool that cannot start: read here as before)
                print(f'[cull] helper processes unavailable ({e}); reading the plugins on a thread', flush=True)
                self._place_future = None

        def read():
            t = time.perf_counter()
            try:
                got = None
                if self._place_future is not None:
                    try:
                        got = self._place_future.result()
                        self.read_where = 'process'
                    except Exception as e:
                        from concurrent.futures.process import BrokenProcessPool

                        if not isinstance(e, BrokenProcessPool):
                            raise
                        print(f'[cull] the plugin-reading process stopped ({e}); reading the plugins here', flush=True)
                if got is not None:
                    from . import rust

                    self.state, self.placed, _sec, records = got
                    rust.merge(records)
                else:
                    self.state = placements.read_placement_data(order.names, order.paths, world=world)
                    if self.state.world_id is not None:
                        self.placed = placements.flatten(self.state)
            except BaseException as e:  # handed to wait()
                self.error = e
            finally:
                self.read_seconds = time.perf_counter() - t

        self._reader = threading.Thread(target=read, name='cull-plugins', daemon=True)
        self._reader.start()

    def prefetch(self, session, gen_state) -> None:
        """Make the collision meshes near the cells with grass textures available: decide the
        reader, then copy what xEdit must copy, the meshes of the cells culled first
        first (culling goes through the cells in the order of their file names and
        starts each one as soon as its meshes are there)."""
        from . import grassgen, grasscull, sealed

        cells = [(cx, cy) for cx, cy, _w, _l in grassgen.grass_cells(gen_state)]
        cells.sort(key=lambda c: grassgen.cell_file_name(*c, self.world).lower())

        def copy():
            self._reader.join()
            if self.error is not None or self.placed is None:
                self._finish()
                return
            t = time.perf_counter()
            try:
                settings = grasscull.read_settings(self.request.config or None, log=lambda m: None)
                volumes = {f: grasscull.volume_size(settings, b) for f, b in self.state.grass_bounds.items()}
                reach = grasscull._reach(settings, volumes)
                if getattr(self.request, 'sealed', False):
                    # (the sealed-space test reads the meshes of a wider area: up to a grid
                    # widened over the neighbouring cells)
                    near = grasscull._cell_candidates(self.placed, cells, reach, margin=sealed.WIDE_MARGIN)
                else:
                    near = grasscull._cell_candidates(self.placed, cells, reach)
                resources, seen = [], set()
                for cell in cells:
                    for m in np.unique(self.placed.model[near[cell]]).tolist():
                        res = self.placed.models[m]
                        if res not in seen:
                            seen.add(res)
                            resources.append(res)
                self._choose_reader(session, resources)
                if self._helpers is not None and not self.keep_helper:
                    # (its work is done: free its memory before the billboards)
                    self._helpers.close('plugins')
                todo = [r for r in resources if r not in self._have and r not in self._served]
                with self._cond:
                    self.plan = set(resources) - self._served
                    self._cond.notify_all()
                if todo:
                    print(
                        f'[cull] copying the collision meshes of {len(todo):,} models placed near grass '
                        'while the grass cache is generated',
                        flush=True,
                    )
                for k in range(0, len(todo), grasscull.COPY_BATCH):
                    batch = todo[k : k + grasscull.COPY_BATCH]
                    session.copy(batch, allow_missing=True)
                    with self._cond:
                        self.fetched.extend(batch)
                        self._have.update(batch)
                        self._cond.notify_all()
            except BaseException as e:
                self.error = e
            finally:
                self.copy_seconds = time.perf_counter() - t
                self._finish()

        self._copier = threading.Thread(target=copy, name='cull-meshes', daemon=True)
        self._copier.start()

    def _choose_reader(self, session, plan: list[str]) -> None:
        """Read the meshes from the archives if xEdit agrees on a sample."""
        from . import archives

        t = time.perf_counter()
        info: dict = {'reader': 'xedit', 'reason': '', 'helper_read': self.read_where}
        index = None
        if not self.order.containers:
            info['reason'] = 'xEdit listed no resource containers'
        elif self.order.through_xedit:
            info['reason'] = (
                f'{len(self.order.through_xedit)} plugin(s) are not visible in the Data folder here '
                '(a virtual file system?)'
            )
        elif self._server is None:
            info['reason'] = 'no archive reader'
        else:
            try:
                summary = self._server.summary()
                index = summary
            except Exception as e:
                info['reason'] = f'the archives could not be indexed ({e!r})'
            if index is not None:
                info.update(
                    containers=len(summary['containers']),
                    archives=summary['archives'],
                    names=summary['names'],
                    index_seconds=summary['index_seconds'],
                    rust=dict(summary['rust']),
                )
                _log_rust(summary['rust'])
                if not summary['usable']:
                    info['reason'] = summary['reason']
                    index = None
        if index is not None:
            try:
                models = [norm_asset(m) for m in self.placed.models]
                src = self._server.call('resolve', models)
                info.update(src.counts())
                if self._check_with_xedit:
                    same, different, first = self._check(session, src, models, plan)
                    info.update(checked=same + different, same=same, different=different)
                else:
                    same = different = 0
                    info['checked'] = 0
                if different:
                    info['reason'] = (
                        f'{different} of {same + different} meshes differ from what xEdit copies (first: {first})'
                    )
                    print(f'[cull] WARNING: the archive reader: {info["reason"]}; xEdit copies the meshes', flush=True)
                else:
                    info['reader'] = 'archives'
                    self.sources = src
                    self._served = {
                        m for i, m in enumerate(self.placed.models) if src.kind[i] != archives.THROUGH_XEDIT
                    }
            except Exception as e:  # xEdit copies them then
                self.sources, self._served = None, set()
                info['reader'] = 'xedit'
                info['reason'] = f'the archive reader failed ({e!r})'
                print(f'[cull] WARNING: {info["reason"]}; xEdit copies the meshes', flush=True)
        info['seconds'] = round(time.perf_counter() - t, 2)
        self.mesh_reader = info
        if info['reader'] == 'archives':
            checked = (
                f"{info['checked']:,} checked against xEdit, all the same"
                if self._check_with_xedit
                else 'not checked against xEdit (built-in reader)'
            )
            print(
                f"[cull] collision meshes read from the archives: {info['from_archives']:,} in archives, "
                f"{info['loose']:,} loose, {info['missing']:,} missing, {info['through_xedit']:,} through xEdit; "
                f'{checked}',
                flush=True,
            )
        elif not info.get('different') and not info['reason'].startswith('the archive reader failed'):
            print(f"[cull] collision meshes copied through xEdit ({info['reason']})", flush=True)
        with self._cond:
            self._decided = True
            self._cond.notify_all()

    def _check(self, session, src, models: list[str], plan: list[str]) -> tuple[int, int, str]:
        """xEdit copies a sample of the plan; (same, different, first different)."""
        from . import archives

        at = {m: i for i, m in enumerate(self.placed.models)}
        order = [at[r] for r in plan if r in at and src.kind[at[r]] != archives.THROUGH_XEDIT]
        picked: list[int] = []
        taken: set[int] = set()

        def take(cands, limit):
            n = 0
            for i in cands:
                if n >= limit or len(picked) >= CHECK_TOTAL:
                    return
                if i not in taken:
                    taken.add(i)
                    picked.append(i)
                    n += 1

        take((i for i in order if src.overridden[i]), CHECK_OVERRIDDEN)
        take((i for i in order if src.kind[i] == archives.LOOSE), CHECK_LOOSE)
        take((i for i in order if src.kind[i] == archives.MISSING), CHECK_MISSING)
        first_of: dict[int, int] = {}
        for i in order:
            if src.kind[i] == archives.FROM_ARCHIVE:
                first_of.setdefault(int(src.container[i]), i)
        take(first_of.values(), CHECK_ARCHIVES)
        take(order, CHECK_TOTAL)
        if not picked:
            return 0, 0, ''
        names = [self.placed.models[i] for i in picked]
        got = session.copy(names, allow_missing=True)
        copied = set(got.copied)
        with self._cond:
            self.fetched.extend(names)
            self._have.update(names)
        reader = archives.Reader(src)
        same = different = 0
        first = ''
        try:
            for i in picked:
                mine = reader.read(i)
                p = staged_path(self.stage, models[i])
                theirs = p.read_bytes() if models[i] in copied and p.is_file() else None
                if mine == theirs:
                    same += 1
                else:
                    different += 1
                    first = first or models[i]
        finally:
            reader.close()
        return same, different, first

    def mesh_sources(self):
        """The archive reader's sources once decided; None when xEdit copies the meshes."""
        with self._cond:
            while not self._decided and not self._done and self._copier is not None and self.error is None:
                self._cond.wait()
        return self.sources

    def _finish(self) -> None:
        with self._cond:
            self._done = True
            self._cond.notify_all()

    def ready(self, resources) -> list[str]:
        """Wait until the copier has copied those of ``resources`` it is going to copy; returns
        the others it neither copies nor serves from the archives."""
        with self._cond:
            while True:
                if self.error is not None:
                    raise self.error
                if self._done or self._copier is None:
                    break
                if self.plan is not None and all(
                    r in self._have or r in self._served or r not in self.plan for r in resources
                ):
                    break
                self._cond.wait()
            if self.error is not None:
                raise self.error
            return [r for r in resources if r not in self._have and r not in self._served]

    def read(self) -> None:
        """Wait for the plugins' references."""
        self._reader.join()
        if self.error is not None:
            raise self.error

    def wait(self) -> None:
        self._reader.join()
        if self._copier is not None:
            self._copier.join()
        if self.error is not None:
            raise self.error


def cull_grass_cache(
    session,
    stage: Path,
    gid_dir: str | Path,
    request: CullRequest,
    order: _LoadOrder | None = None,
    *,
    timings: dict | None = None,
    prep: _CullPrep | None = None,
    pool=None,
    world: str = WORLDSPACE,
    server=None,
    read=None,
    meter=None,
    found=None,
    land: dict | None = None,
    parent: tuple[str, int] | None = None,
) -> tuple[Path, dict]:
    """Copy the grass cache of worldspace ``world`` without the grass that stands inside objects.

    With ``request.sealed`` the grass in sealed spaces goes too; ``land`` is the worldspace's
    land ({cell: grassgen.LandRef}, from the generation), else it is read here (``parent``:
    (parent editor ID, PNAM use flags) of a child worldspace).

    ``read`` (optional, without ``prep``): a callable giving the plugin read made elsewhere,
    (state, placed) as _read_placements returns them; None, or an error, and they are read here.
    ``meter`` (optional): the progress bar's band of this culling (begun by the caller) gets the
    cells surveyed and culled. ``found`` (optional): ``gid_dir``'s listing of ``world``, if made.

    The load order's references are read by ``placements``; the meshes that stand near grass
    are copied through xEdit, used for their collision and removed again. Returns the folder
    with the culled cache (and ``cull_report.json``; another worldspace than the Commonwealth's
    ``cull_report_<editor ID>.json``) and the report. Only ``world``'s culled files are replaced in
    the folder.
    """
    from dataclasses import asdict

    from . import grasscull, placements

    def log(m):
        print(m, flush=True)

    out = Path(request.target_dir) if request.target_dir else stage / request.folder_name
    if out.resolve() == Path(gid_dir).resolve():
        raise ValueError(f'The grass cache folder is the culled-cache output ({out}); choose the original grass cache.')
    clear_gid_folder(out, [world])
    where = '' if world.lower() == WORLDSPACE.lower() else f' of {world}'
    log(f'[cull] removing grass inside objects from the grass cache{where}')
    try:
        order = order or _load_order(session, stage)
    except RuntimeError as e:
        raise RuntimeError(f'{e}; cannot cull the grass cache') from None
    marks = timings if timings is not None else {}
    t = time.perf_counter()
    settings = grasscull.read_settings(request.config or None, log=log)
    if request.config and Path(request.config).is_file():
        log(f'[cull] settings: {Path(request.config).resolve()}')
    else:
        log("[cull] settings: No Grass In Objects defaults")
    if meter is not None:
        meter.detail('reading the plugins')
    if prep is not None:
        prep.read()
        state, placed = prep.state, prep.placed
        marks['cull_plugins_alongside'] = prep.read_seconds
    else:
        got = read() if read is not None else None
        if got is not None:
            state, placed = got
        else:
            state = placements.read_placement_data(order.names, order.paths, world=world)
            placed = placements.flatten(state) if state.world_id is not None else None
    if state.world_id is None:
        raise RuntimeError(f'no {world} worldspace in the load order; cannot cull the grass cache')
    marks['cull_plugins'] = time.perf_counter() - t
    c = placed.counts
    log(
        f"[cull] {c['references']:,} references ({c['disabled']:,} start disabled), "
        f"{c['scol_parts']:,} static collection parts, {c['packin_contents']:,} pack-in contents"
    )
    fetched: list[str] = []
    have: set[str] = set()
    # Another worldspace than the first: with the built-in reader the collision meshes are read
    # straight from the archives (the first's archive index), xEdit copies only what it must.
    direct = None
    through: set[str] | None = None
    if prep is None and server is not None:
        from . import archives

        try:
            if server.summary()['usable']:
                direct = server.call('resolve', [norm_asset(m) for m in placed.models])
                through = {m for i, m in enumerate(placed.models) if direct.kind[i] == archives.THROUGH_XEDIT}
        except Exception as e:  # (xEdit copies them then)
            direct, through = None, None
            log(f'[cull] the archive reader is not used for {world} ({e!r}); the meshes are copied')

    def fetch(resources):
        resources = [r for r in resources if r not in have and (through is None or r in through)]
        if not resources:
            return
        t = time.perf_counter()
        session.copy(resources, allow_missing=True)
        fetched.extend(resources)
        have.update(resources)
        marks['cull_xedit_meshes'] = marks.get('cull_xedit_meshes', 0.0) + time.perf_counter() - t

    ready = None
    if prep is not None:

        def ready(resources):
            # The copier's meshes as they come; any it does not copy once it is done (the
            # session copies one list at a time).
            rest = [r for r in prep.ready(resources) if r not in have]
            if rest:
                prep.wait()
                fetch(rest)

    def progress(phase, i, n, culled):
        if phase == 'survey':
            log(f'[cull] [{i:,}/{n:,}] cells surveyed')
            if meter is not None:
                meter.part('survey', i, n, _progress.counted(i, n, 'cells surveyed'))
        else:
            log(f'[cull] [{i:,}/{n:,}] cells, {culled:,} blades removed')
            if meter is not None:
                meter.part('survey', 1)
                meter.part('cells', i, n, _progress.counted(i, n, 'cells'))

    if request.sealed and land is None:
        t = time.perf_counter()
        land = read_land(order, world, *(parent or (None, 0)))
        marks['cull_land'] = marks.get('cull_land', 0.0) + time.perf_counter() - t
    if request.sealed:
        log(
            f'[cull] also removing the grass in sealed spaces (inside buildings and rocks), {len(land):,} cells of land'
            + ('; and hidden grass (under cover, seeing almost none of the sky)' if request.hidden else '')
        )
    t = time.perf_counter()
    workers = _cull_workers(request.workers)
    try:
        report = grasscull.cull_cache(
            gid_dir,
            out,
            placed,
            state.grass_bounds,
            state.plugins,
            settings,
            model_root=stage,
            fetch=fetch,
            ready=ready,
            sources=prep.mesh_sources if prep is not None else ((lambda: direct) if direct is not None else None),
            workers=workers,
            log=log,
            progress=progress,
            # the staging pool's workers; also when it has more than culling
            # would start (Auto culls fewer cells at once within the free RAM: culling then runs
            # at most that many at once on the pool)
            pool=pool if pool is not None and pool.workers >= workers else None,
            worldspace=world,
            found=found,
            sealed=request.sealed,
            land=land,
            hidden=request.hidden,
        )
    finally:
        if prep is not None and prep._copier is not None:
            # (the copier is done before its meshes are removed, or the session closed)
            prep._copier.join()
    if prep is not None:
        prep.wait()
        marks['cull_xedit_meshes_alongside'] = prep.copy_seconds
        fetched[:0] = prep.fetched
        # where the collision meshes came from
        report.mesh_reader = dict(prep.mesh_reader)
        if 'index_seconds' in prep.mesh_reader:
            marks['cull_archive_index'] = prep.mesh_reader['index_seconds']
        if 'seconds' in prep.mesh_reader:
            marks['cull_mesh_reader_check'] = prep.mesh_reader['seconds']
    marks['cull'] = time.perf_counter() - t - marks.get('cull_xedit_meshes', 0.0)
    if report.phases.get('waiting_for_meshes'):
        marks['cull_waiting_for_meshes'] = report.phases['waiting_for_meshes']
    # culling's parts, in build_summary.json: models, geometry, cast and write are
    # summed over the workers
    for name, sec in report.phases.items():
        marks[f'cull_part_{name}'] = sec
    wanted = set(report.by_object)
    for key in ('places', 'hidden_places', 'undecided_places'):
        wanted |= {pl['form'] for pl in report.sealed.get(key, ())}
    names = {form: b.model for form, b in state.bases.items() if form in wanted}
    report_dir = Path(request.report_dir) if request.report_dir else out
    report_dir.mkdir(parents=True, exist_ok=True)
    name = cull_report_name(world)
    grasscull.write_report(report, report_dir / name, grass_models=state.grass_models, object_names=names, world=world)
    for form, n in sorted(report.by_object.items(), key=lambda kv: -kv[1])[:10]:
        log(f'[cull]   {n:>10,} blades inside {names.get(form, "") or f"{form:08X}"}')
    if report.sealed:
        for key, what, where_word in (('places', 'sealed', 'inside'), ('hidden_places', 'hidden', 'under')):
            for pl in report.sealed.get(key, ())[:10]:
                where = names.get(pl['form'], '')
                log(
                    f"[cull]   {pl['blades']:>10,} blades {what} at x {pl['x']}, y {pl['y']}, z {pl['z']} "
                    f"(cell {pl['cell'][0]}, {pl['cell'][1]})" + (f' {where_word} {where}' if where else '')
                )
        log(f'[cull] the places with their teleport commands: "sealed" in {report_dir / name}')
    # The collision meshes are not part of the build; grass meshes are staged afresh below.
    if hasattr(session, 'drain'):
        session.drain()  # (the built-in reader's comparisons read xEdit's copies first)
    removed = 0
    for res in fetched:
        p = staged_path(stage, res)
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    if removed:
        log(f'[cull] removed {removed:,} staged collision meshes')
    log(f'[cull] written to {out.resolve()}')
    return out, asdict(report)


def _stage_with_session(
    session,
    gid_dir: str | Path,
    stage: Path,
    on_inventory=None,
    on_meshes=None,
    worlds: tuple[str, ...] = (WORLDSPACE,),
    meter=None,
    listed: dict[str, GidDiscovery] | None = None,
    early: _EarlyInventory | None = None,
) -> StagedAssets:
    """Stage every retained model's mesh, materials and textures: those of every worldspace in
    ``worlds`` (each one's cache counted on its own as well, StagedAssets.worlds). ``meter``
    (optional): the progress bar's band ``assets`` (begun by the caller) gets its parts:
    'inventory' (the cache files read), 'meshes', 'materials', 'textures'. ``listed``
    (optional): the cache folder's listing of ``worlds`` (gid.discover_gid_worlds), if made.
    ``early`` (optional): the worldspaces' inventories read as they were culled (taken here).

    A model whose mesh, material or diffuse texture cannot be found or read is left out
    of the build and listed in ``StagedAssets.excluded`` with the reason, instead of
    stopping the build. Its placements are reported, not drawn.
    """
    per_world: dict[str, WorldCache] = {}
    names: dict[str, str] = {}
    counts: dict[str, int] = {}
    brightness: dict[str, np.ndarray] = {}
    densest: dict[str, str] = {}
    meter = meter or _progress.NoMeter()
    # seconds of each part (StagedAssets.timings: 'assets_inventory', ...)
    marks: dict[str, float] = {}
    clock = [time.perf_counter()]

    def lap(name):
        now = time.perf_counter()
        marks[name] = marks.get(name, 0.0) + now - clock[0]
        clock[0] = now

    if listed is None or any(w not in listed for w in worlds):
        listed = discover_gid_worlds(gid_dir, worlds)
    files = {w: len(listed[w].files) for w in worlds}
    total = sum(files.values())
    before = 0
    for w in worlds:
        wb: dict[str, np.ndarray] = {}
        wd: dict[str, str] = {}

        def read_files(i, _n, before=before):
            meter.part('inventory', before + i, total, _progress.counted(before + i, total, 'cache files read'))

        read = early.take(gid_dir, w) if early is not None else None
        if read is not None and read[0].files == listed[w].files:
            got, wb, wd = read[1], read[2], read[3]
            if total:
                read_files(files[w], files[w])
        else:
            got = inventory_gid_models(
                gid_dir, wb, wd, worldspace=w, progress=read_files if total else None, found=listed[w]
            )
        before += files[w]
        per_world[w] = WorldCache(
            w, placements={k: int(n) for k, (_path, n) in got.items()}, brightness=wb, densest_cells=wd
        )
        # all of them together (one worldspace: its own, as they are)
        for key, (path, n) in got.items():
            names.setdefault(key, path)
            counts[key] = counts.get(key, 0) + n
        for key, h in wb.items():
            brightness[key] = h if key not in brightness else brightness[key] + h
        for key, f in wd.items():
            densest.setdefault(key, f)
    inventory = {key: (names[key], counts[key]) for key in sorted(counts)}
    if on_inventory:
        on_inventory(inventory)
    models = tuple(x for x in inventory if not bypass_model(x))
    meter.part('inventory', 1, 1, f'the meshes of {len(models)} grass models')
    lap('assets_inventory')
    mesh_res = [_mesh_resource(x) for x in models]
    session.copy(mesh_res, allow_missing=True)
    lap('assets_mesh_copy')
    excluded: dict[str, str] = {}

    meshes: dict[str, SourceMesh] = {}
    material_needed = set()
    direct_diffuse = set()
    direct_normal = set()
    direct_specular = set()
    for model, res in zip(models, mesh_res):
        p = staged_path(stage, res)
        if not p.exists():
            excluded[model] = f'mesh not found in the load order ({res})'
            continue
        try:
            m = read_source_mesh(p)
        except Exception as e:
            excluded[model] = f'unsupported mesh: {e}'
            continue
        meshes[model] = m
        if m.material_path:
            material_needed.add(norm_asset(m.material_path))
        else:
            if m.direct_diffuse:
                direct_diffuse.add(_texture_resource(m.direct_diffuse))
            if m.direct_normal:
                direct_normal.add(_texture_resource(m.direct_normal))
            if m.direct_specular:
                direct_specular.add(_texture_resource(m.direct_specular))

    lap('assets_mesh_read')
    if on_meshes:
        on_meshes(gid_dir, dict(meshes))
    clock[0] = time.perf_counter()  # (its seconds are stage_active_assets' assets_bake_start)

    meter.part('meshes', 1, 1, 'their materials')
    records: dict[str, MaterialRecord] = {}
    bad_materials: dict[str, str] = {}
    pending = set(material_needed)
    while pending:
        missing = [x for x in sorted(pending) if not staged_path(stage, x).exists()]
        if missing:
            session.copy(missing, allow_missing=True)
        next_pending = set()
        for res in sorted(pending):
            if res in records or res in bad_materials:
                continue
            p = staged_path(stage, res)
            if not p.exists():
                bad_materials[res] = f'material not found in the load order ({res})'
                continue
            try:
                parsed = parse_material_bytes(p.read_bytes(), res)
            except Exception as e:
                bad_materials[res] = f'unreadable material {res}: {e}'
                continue
            records[res] = parsed.record
            root = parsed.record.root
            if root and norm_asset(root) not in records and norm_asset(root) not in bad_materials:
                next_pending.add(norm_asset(root))
        pending = next_pending

    resolved = {}
    diffuse = set(direct_diffuse)
    normals = set(direct_normal)
    speculars = set(direct_specular)
    for res in sorted(material_needed):
        if res in bad_materials:
            continue
        try:
            r = resolve_material(res, records)
        except Exception as e:
            bad_materials[res] = f'material {res} cannot be resolved: {e}'
            continue
        if not r.diffuse:
            bad_materials[res] = f'no diffuse texture after resolving {res}'
            continue
        resolved[res] = r
        diffuse.add(r.diffuse)
        if r.normal:
            normals.add(r.normal)
        if r.specular:
            speculars.add(r.specular)

    lap('assets_materials')
    # Diffuse is required for every retained billboard. N/S are authored lighting
    # enhancements and may legitimately be missing in a mod stack; let the renderer
    # fall back to geometric normals / zero smooth-spec instead of leaving the model out.
    meter.part('materials', 1, 1, 'their textures')
    missing_diffuse = [x for x in sorted(diffuse) if not staged_path(stage, x).exists()]
    if missing_diffuse:
        session.copy(missing_diffuse, allow_missing=True)
    meter.part('textures', 0.6)
    staged_diffuse = {x for x in diffuse if staged_path(stage, x).exists()}

    for model in sorted(meshes):
        m = meshes[model]
        if m.material_path:
            key = norm_asset(m.material_path)
            if key in bad_materials:
                excluded[model] = bad_materials[key]
                continue
            tex = resolved[key].diffuse
        else:
            tex = _texture_resource(m.direct_diffuse) if m.direct_diffuse else ''
        if tex and tex not in staged_diffuse:
            excluded[model] = f'diffuse texture not found in the load order ({tex})'
    for model in excluded:
        meshes.pop(model, None)

    used_materials = {norm_asset(m.material_path) for m in meshes.values() if m.material_path}
    resolved = {k: v for k, v in resolved.items() if k in used_materials}
    diffuse = {x for x in staged_diffuse if x in {v.diffuse for v in resolved.values()} or x in direct_diffuse}
    aux = normals | speculars
    missing_aux = [x for x in sorted(aux) if not staged_path(stage, x).exists()]
    if missing_aux:
        session.copy(missing_aux, allow_missing=True)
    staged_normals = tuple(sorted(x for x in normals if staged_path(stage, x).exists()))
    staged_speculars = tuple(sorted(x for x in speculars if staged_path(stage, x).exists()))
    meter.part('textures', 1)
    lap('assets_textures')
    return StagedAssets(
        meshes,
        records,
        resolved,
        tuple(sorted(diffuse)),
        staged_normals,
        staged_speculars,
        excluded={k: excluded[k] for k in sorted(excluded)},
        brightness=brightness,
        densest_cells=densest,
        placements={k: int(n) for k, (_path, n) in inventory.items()},
        timings=marks,
        worlds=per_world,
    )
