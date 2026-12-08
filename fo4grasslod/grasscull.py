"""Cull the grass cache against object collision before it becomes LOD.

In Skyrim, No Grass In Objects (NGIO) removes grass inside rocks, roads and buildings while
the cache is generated: every grass position is tested against the collision of the loaded
cell (``RaycastHelper::CanPlaceGrass``), and DynDOLOD then builds grass LOD from a cache
that is already clean. Fallout 4 caches are written without that test, so this module
applies it afterwards, offline, to an existing cache:

1. ``placements`` reads the worldspace's references from the load order (NGIO's
   ``PlacementReader``);
2. ``nifcollision`` / ``hknp`` decode each placed mesh's collision bodies (NGIO's
   ``ModelCache``; nifly's block layouts plus the Havok packfile);
3. ``collisiongrid`` gathers the bodies near each cell and tests every blade (NGIO's
   ``CellGeometry`` and ``PhysicsRaycast``);
4. the cache files are rewritten without the blocked blades, in the layout the game reads.

With ``sealed``, the blades the test keeps also go when they stand in a space
shut off from the outside: inside a building that cannot be entered, or inside a rock (``sealed``).
A space that reaches only the side of the cell's grid is tried again in a grid widened there
over the neighbouring cell: a building or a rock wider than the narrow grid. With
``hidden`` as well, a covered blade the sealed-space test leaves goes when it sees
almost none of the sky (``sealed``'s sky test): inside a building whose only way out bends, or
in a rock hollow open only through slits.

Settings carry NGIO's names, defaults and validation (``[RayCastConfig]`` of
GrassControl.ini). Not carried over: grass on cliffs (it adds grass rather than removing it),
blocked landscape textures and the per-shape object configs.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import archives, rust
from . import collisiongrid as cg
from . import sealed as seal
from .materials import staged_path
from .gid import (
    CELL_SIZE,
    WORLDSPACE,
    block_positions,
    discover_gid_files,
    encode_gid_raw,
    filter_block,
    read_gid_raw,
)

REPORT_NAME = 'cull_report.json'
CONFIG_NAME = 'GrassCull.ini'
MAX_DIMENSION = 65536.0
# Survey grid: the cell in 128-unit tiles, each with the height range of its blades.
TILES = 32
# Object bounds (OBND) are rounded and describe the render mesh; collision may reach a
# little further. Candidates are chosen with this much slack.
BOUNDS_SLACK = 0.10
BOUNDS_SLACK_MIN = 16.0
# Per worker: decoded models are kept up to this many triangles in total.
MODEL_CACHE_TRIANGLES = 4_000_000
# The collision store's parse tasks: about this many per worker, of at least PARSE_CHUNK_MIN models.
PARSE_TASKS_PER_WORKER = 4
PARSE_CHUNK_MIN = 16
# Arrays in a store file start at multiples of this (the Rust culling reads them in place).
STORE_ALIGN = 64
COPY_BATCH = 400
# the mesh sources handed to the workers, in the staging folder while culling runs
SOURCES_NAME = '_FO4GrassLOD_cull_sources.pickle'
# The sealed-space test: its places are blades within PLACE_TILE tiles that touch; the report
# keeps the PLACES_KEPT with the most blades (each cell gives at most PLACES_PER_CELL).
PLACE_TILE = 256.0
PLACES_PER_CELL = 20
PLACES_KEPT = 100
PLACE_KINDS = ('places', 'hidden_places', 'undecided_places')
# A place is named after the mesh whose collision is first above most of up to PLACE_SAMPLES of
# its blades, at least PLACE_ABOVE over a blade.
PLACE_SAMPLES = 16
PLACE_ABOVE = 16.0
# instances per step when the candidates of the cells are worked out
CANDIDATE_CHUNK = 100_000
# Grass cache culling's levels, each removing what the one before does and more:
# light the grass test, medium also the sealed-space test, strong also its sky test.
CULL_LEVELS = ('off', 'light', 'medium', 'strong')
# decoded LAND records kept per worker (a widened grid reads up to 5 x 5)
LANDS_KEPT = 100
# The placements table the workers read the sealed-space test's meshes from: one
# .npy file per field, mapped by the workers.
TABLE_FIELDS = ('base', 'position', 'rotation', 'scale', 'model', 'box_min', 'box_max')


def cull_flags(level: str) -> tuple[bool, bool, bool]:
    """(grass cache culling, the sealed-space test, its sky test) for a level of CULL_LEVELS."""
    if level not in CULL_LEVELS:
        raise ValueError(f'Grass cache culling must be off, light, medium or strong, got {level!r}')
    i = CULL_LEVELS.index(level)
    return i >= 1, i >= 2, i >= 3


def cull_level(sealed: bool, hidden: bool) -> str:
    """The level a culling ran at: light, medium (sealed spaces) or strong (and hidden grass)."""
    return 'strong' if sealed and hidden else 'medium' if sealed else 'light'


# ----------------------------------------------------------------------------- settings
@dataclass(slots=True, frozen=True)
class RaycastSettings:
    """NGIO's ``[RayCastConfig]``; the comments give the GrassControl.ini key."""

    height: float = 150.0  # Ray-cast-height: the distance above grass that must be free
    depth: float = 5.0  # Ray-cast-depth: the distance below grass that must be free
    layers: tuple[int, ...] = (1, 2, 13, 20, 31)  # Ray-cast-collision-layers
    ignore_forms: str = ''  # Ray-cast-ignore-forms: base objects grass may grow through
    ignore_grass_forms: str = ''  # Ray-cast-ignore-grass-forms: grass types that are never tested
    mode: int = 1  # Ray-cast-mode: 0 line, 1 capsule, 2 box
    width: float = 0.0  # Ray-cast-width: 0 = from each grass model's bounds
    width_multiplier: float = 0.3  # Ray-cast-width-multiplier
    texture_forms: str = ''  # Ray-cast-texture-forms: read, not applied (see module text)

    def problems(self) -> list[str]:
        """Why the settings cannot be used (``PhysicsRaycast::ValidSettingsValues``); empty if they can."""
        out = []
        if self.mode not in (0, 1, 2):
            out.append(f'Ray-cast-mode must be 0, 1 or 2, not {self.mode}')
        for name, v in (('Ray-cast-height', self.height), ('Ray-cast-depth', self.depth)):
            if not (math.isfinite(v) and 0 <= v <= MAX_DIMENSION):
                out.append(f'{name} must be between 0 and {MAX_DIMENSION:g}, not {v}')
        if math.isfinite(self.height + self.depth) and not 0.001 < self.height + self.depth <= MAX_DIMENSION:
            out.append('Ray-cast-height plus Ray-cast-depth must be more than 0.001')
        if not (math.isfinite(self.width) and 0 <= self.width <= MAX_DIMENSION):
            out.append(f'Ray-cast-width must be between 0 and {MAX_DIMENSION:g}, not {self.width}')
        if not (math.isfinite(self.width_multiplier) and 0 < self.width_multiplier <= 100):
            out.append(f'Ray-cast-width-multiplier must be above 0 and at most 100, not {self.width_multiplier}')
        if not self.layers:
            out.append('Ray-cast-collision-layers names no layer')
        return out


_KEYS = {
    'ray-cast-height': ('height', float),
    'ray-cast-depth': ('depth', float),
    'ray-cast-collision-layers': ('layers', 'layers'),
    'ray-cast-ignore-forms': ('ignore_forms', str),
    'ray-cast-ignore-grass-forms': ('ignore_grass_forms', str),
    'ray-cast-mode': ('mode', int),
    'ray-cast-width': ('width', float),
    'ray-cast-width-multiplier': ('width_multiplier', float),
    'ray-cast-texture-forms': ('texture_forms', str),
}


def parse_layers(text: str) -> tuple[int, ...]:
    """Layer numbers separated by space, comma, tab or plus, as NGIO reads them; 0..63 only."""
    out = []
    for token in text.replace(',', ' ').replace('+', ' ').split():
        try:
            v = int(token, 0)
        except ValueError:
            continue
        if 0 <= v < 64 and v not in out:
            out.append(v)
    return tuple(out)


def read_settings(path: str | Path | None, *, log=print) -> RaycastSettings:
    """Settings from a GrassControl.ini-style file (``Key = value``); defaults where a key is absent."""
    values: dict = {}
    if path and Path(path).is_file():
        for raw in Path(path).read_text(encoding='utf-8-sig', errors='replace').splitlines():
            line = raw.strip()
            if not line or line[0] in ';#[' or '=' not in line:
                continue
            key, value = (x.strip() for x in line.split('=', 1))
            entry = _KEYS.get(key.lower())
            if entry is None:
                continue
            name, kind = entry
            value = value.split(' ;', 1)[0].split(' #', 1)[0].strip().strip('"').strip("'")
            try:
                values[name] = parse_layers(value) if kind == 'layers' else kind(value)
            except ValueError:
                log(f'[cull] WARNING: {Path(path).name}: cannot read {key} = {value}; using the default')
    return RaycastSettings(**values)


def parse_form_list(text: str, plugins: list[tuple[str, str]], *, name: str = '', log=print) -> set[int]:
    """``formid:plugin;formid:plugin`` -> runtime form IDs, for the plugins of this load order."""
    slots = {n.lower(): prefix for n, prefix in plugins}
    out: set[int] = set()
    for entry in text.split(';'):
        entry = entry.strip()
        if not entry:
            continue
        form, _, plugin = entry.partition(':')
        prefix = slots.get(plugin.strip().lower())
        try:
            local = int(form.strip(), 16)
        except ValueError:
            log(f'[cull] WARNING: {name}: cannot read form "{entry}"')
            continue
        if prefix is None:
            log(f'[cull] WARNING: {name}: plugin "{plugin.strip()}" is not in the load order')
            continue
        if len(prefix) == 5:  # light plugin: FE + three-digit index
            out.add(0xFE000000 | (int(prefix[2:], 16) << 12) | (local & 0xFFF))
        else:
            out.add((int(prefix, 16) << 24) | (local & 0xFFFFFF))
    return out


def volume_size(settings: RaycastSettings, bounds) -> tuple[float, float, float]:
    """(half x, half y, capsule radius) for a grass type: ``PhysicsRaycast::GetVolumeSize``.

    ``bounds`` is the grass record's object bounds, or None when the record is unknown (the
    untouched defaults of 20 then apply, as upstream).
    """
    half_x = half_y = radius = 20.0
    if settings.width > 0:
        half_x = half_y = radius = settings.width / 2
    elif bounds is not None:
        wx = abs(float(bounds[3] - bounds[0]))
        wy = abs(float(bounds[4] - bounds[1]))
        if wx > 0 or wy > 0:
            if wx > 0:
                half_x = wx / 2
            if wy > 0:
                half_y = wy / 2
            radius = max(half_x, half_y) / 2
        half_x *= settings.width_multiplier
        half_y *= settings.width_multiplier
        radius *= settings.width_multiplier
    return half_x, half_y, radius


def _valid_dimension(value: float) -> bool:
    return math.isfinite(value) and 0.001 < value <= MAX_DIMENSION


# ----------------------------------------------------------------------------- workers
@dataclass(slots=True)
class _Job:
    gid_path: str
    out_path: str
    cell_x: int
    cell_y: int
    # candidate instances near the cell
    index: np.ndarray  # into the build's Placements
    box_min: np.ndarray
    box_max: np.ndarray
    # filled for the cull phase only
    base: np.ndarray | None = None
    position: np.ndarray | None = None
    rotation: np.ndarray | None = None
    scale: np.ndarray | None = None
    model: np.ndarray | None = None  # into the worker's model list
    # a saved archives.Sources for the worker's model list: the meshes are read
    # from the archives as xEdit would copy them, instead of from the staged files
    sources: str = ''
    # the collision store's index parts (CollisionStore.publish): the models parsed once for
    # every worker
    store: tuple = ()
    # The sealed-space test (None: not run): the placed meshes near the cell's widest
    # grid (sealed.WIDE_MARGIN on every side), as index above, and which of them the narrow
    # grid takes (sealed.SEAL_MARGIN). The worker reads their boxes, transforms and models from
    # the placements table (``table``, a folder of TABLE_FIELDS files; '' in one process: the
    # worker's own).
    seal_index: np.ndarray | None = None
    seal_near: np.ndarray | None = None
    # with the sky test too (hidden grass)
    seal_sky: bool = False
    table: str = ''
    # (in the worker, from the table)
    seal_box_min: np.ndarray | None = None
    seal_box_max: np.ndarray | None = None
    seal_base: np.ndarray | None = None
    seal_position: np.ndarray | None = None
    seal_rotation: np.ndarray | None = None
    seal_scale: np.ndarray | None = None
    seal_model: np.ndarray | None = None
    # the land of the cell and of the cells up to two out: ((dx, dy), grassgen.LandRef or None)
    lands: tuple = ()
    # the fewest blades a place of each kind (sealed, hidden, undecided) needs to be named: fewer
    # than the PLACES_KEPT with the most of the cells culled before has cannot be in the report
    places_floor: tuple = (0, 0, 0)


_W: dict = {}
# In a worker: the collision store as far as it is loaded. It lasts the build (the pool's
# workers do), so it is not in _W, which each worldspace's culling starts afresh: the index
# parts loaded, their entries, and the store files mapped.
_STORE: dict = {}


def _init_worker(
    settings: RaycastSettings,
    volumes: dict,
    exempt: frozenset,
    model_root: str,
    models: tuple,
    rust_mode: str | None = None,
):
    if rust_mode is not None:
        rust.configure(rust_mode)
    for h in _W.get('handles', {}).values():
        rust.cull_model_free(h)
    _W.clear()
    mask = cg.layer_mask(settings.layers)
    _W.update(
        settings=settings,
        volumes=volumes,
        exempt=exempt,
        root=model_root,
        models=models,
        cache=OrderedDict(),
        cached_triangles=0,
        problems={},
        # the Rust culling's handles of cached models, and the layers as a table
        handles={},
        allowed=np.array([bool(mask >> i & 1) for i in range(256)]),
        reach=_reach(settings, volumes),
    )


def _reach(settings: RaycastSettings, volumes: dict) -> float:
    """The widest horizontal reach of any probe, for choosing candidates."""
    widest = [volume_size(settings, None)] + list(volumes.values())
    if settings.mode == cg.MODE_LINE:
        return 0.0
    if settings.mode == cg.MODE_BOX:
        return max(max(v[0], v[1]) for v in widest)
    return max(v[2] for v in widest)


def _survey(job: _Job) -> tuple[int, int, int, np.ndarray]:
    """Phase 1: which candidates come near a blade at all. Returns (x, y, blades, kept positions in job.index)."""
    settings: RaycastSettings = _W['settings']
    gid = read_gid_raw(job.gid_path)
    pts = [block_positions(gid, b) for g in gid.groups if g.form_id not in _W['exempt'] for b in g.blocks]
    pts = [p for p in pts if len(p)]
    if not pts or not len(job.index):
        return job.cell_x, job.cell_y, gid.blade_count, np.empty(0, np.int64)
    p = np.concatenate(pts)
    size = CELL_SIZE / TILES
    ox, oy = job.cell_x * CELL_SIZE, job.cell_y * CELL_SIZE
    tx = np.clip(((p[:, 0] - ox) / size).astype(np.int64), 0, TILES - 1)
    ty = np.clip(((p[:, 1] - oy) / size).astype(np.int64), 0, TILES - 1)
    tile = ty * TILES + tx
    zmin = np.full(TILES * TILES, np.inf)
    zmax = np.full(TILES * TILES, -np.inf)
    order = np.argsort(tile, kind='stable')
    st, sz = tile[order], p[order, 2]
    first = np.flatnonzero(np.r_[True, st[1:] != st[:-1]])
    zmin[st[first]] = np.minimum.reduceat(sz, first)
    zmax[st[first]] = np.maximum.reduceat(sz, first)

    reach = _reach(settings, _W['volumes'])
    cap = reach if settings.mode == cg.MODE_CAPSULE else 0.0
    lo, hi = job.box_min, job.box_max
    known = np.isfinite(lo[:, 0])
    keep = ~known
    if known.any():
        k = np.flatnonzero(known)
        blo, bhi = lo[k], hi[k]
        slack = np.maximum((bhi - blo) * BOUNDS_SLACK, BOUNDS_SLACK_MIN) + reach
        blo, bhi = blo - slack, bhi + slack
        edges = np.arange(TILES + 1) * size
        # tile t spans [edges[t], edges[t + 1]]
        xm = (blo[:, None, 0] - ox <= edges[None, 1:]) & (bhi[:, None, 0] - ox >= edges[None, :-1])
        ym = (blo[:, None, 1] - oy <= edges[None, 1:]) & (bhi[:, None, 1] - oy >= edges[None, :-1])
        zl = (zmin - settings.depth - cap)[None, :] <= bhi[:, None, 2]
        zh = (zmax + settings.height + cap)[None, :] >= blo[:, None, 2]
        zm = (zl & zh).reshape(len(k), TILES, TILES)
        near = (zm & ym[:, :, None] & xm[:, None, :]).any(axis=(1, 2))
        keep[k[near]] = True
    return job.cell_x, job.cell_y, gid.blade_count, np.flatnonzero(keep)


def _read_model(index: int):
    """A model's collision read and decoded: (model or None if unusable, problem or None)."""
    # read in Rust under the Rust code setting, the arithmetic in numpy as before
    from .collision_rust import read_collision_model

    resource = _W['models'][index]
    data = None
    src = _W.get('sources')
    if src is not None and src[0].kind[index] != archives.THROUGH_XEDIT:
        # the bytes xEdit would copy, read from the archive or the Data folder
        data = src[1].read(index)
        found = data is not None
    else:
        path = staged_path(_W['root'], resource)
        found = path.is_file()
    if not found:
        return None, 'missing'
    try:
        model = read_collision_model(data if data is not None else path.read_bytes())
    except Exception as e:  # a damaged mesh must not stop the build
        return None, f'unreadable: {e}'
    return model, ('unsupported: ' + '; '.join(model.unsupported)) if model.unsupported else None


def _models_of(model_index: np.ndarray) -> list:
    """``_model`` of each of ``model_index``, looked up once per model."""
    uniq, inv = np.unique(np.asarray(model_index, np.int64), return_inverse=True)
    got = [_model(m) for m in uniq.tolist()]
    return [got[i] for i in inv.reshape(-1).tolist()]


def _model(index: int):
    """Decoded collision of a model, from the worker's cache, the collision store or the staged
    file. None if unusable."""
    cache: OrderedDict = _W['cache']
    if index in cache:
        cache.move_to_end(index)
        return cache[index]
    resource = _W['models'][index]
    stored = _stored_model(resource)
    model, problem = stored if stored is not None else _read_model(index)
    if problem is not None:
        _W['problems'][resource] = problem
    cache[index] = model
    _W['cached_triangles'] += 0 if model is None else len(model.triangles)
    while _W['cached_triangles'] > MODEL_CACHE_TRIANGLES and len(cache) > 1:
        old, dropped = cache.popitem(last=False)
        _W['cached_triangles'] -= 0 if dropped is None else len(dropped.triangles)
        h = _W['handles'].pop(old, None)
        if h is not None:
            rust.cull_model_free(h)
    return model


def _handles(job: _Job, models: list, model_index=None) -> tuple[np.ndarray, list[int]]:
    """The Rust culling's handle of each candidate's model (-1 for none), and the handles made
    for this cell only (models the cache let go of while the cell's models were read).
    ``model_index``: the models' indices (``job.model`` when not given). Looked up once per
    model. Raises rust.Unavailable."""
    if model_index is None:
        model_index = job.model
    if not len(models):
        return np.full(0, -1, np.int64), []
    cache, handles = _W['cache'], _W['handles']
    temporary: dict[int, int] = {}
    uniq, first, inv = np.unique(np.asarray(model_index, np.int64), return_index=True, return_inverse=True)
    per = np.full(len(uniq), -1, np.int64)
    try:
        for u, (index, i) in enumerate(zip(uniq.tolist(), first.tolist())):
            m = models[i]
            if m is None or m.empty:
                continue
            h = handles.get(index)
            if h is None:
                if cache.get(index) is m:
                    h = handles[index] = rust.cull_model(m)
                else:
                    h = temporary.get(id(m))
                    if h is None:
                        h = temporary[id(m)] = rust.cull_model(m)
            per[u] = h
    except rust.Unavailable:
        for h in temporary.values():  # not left behind when a later model fails
            rust.cull_model_free(h)
        raise
    return per[inv.reshape(-1)], list(temporary.values())


# ----------------------------------------------------------------------------- the collision store
# The models are decoded once, between the survey and the cull, by tasks spread over the
# workers (each cull worker decoding every model its cells need would decode most models in
# most workers); each writes its models' arrays to a file of the store, and the cull workers map the
# files and use the arrays in place. The store lasts the build (the staging pool keeps it), so a
# model another worldspace's culling decoded is not decoded again.


def store_key(resource: str) -> str:
    return resource.replace('/', '\\').lower()


def _put(f, a: np.ndarray):
    """Write an array at the next STORE_ALIGN boundary: (offset, dtype, shape)."""
    a = np.ascontiguousarray(a)
    at = f.tell()
    pad = -at % STORE_ALIGN
    if pad:
        f.write(b'\0' * pad)
        at += pad
    f.write(a.tobytes())
    return at, a.dtype.str, a.shape


_ARRAYS = ('triangles', 'triangle_radius', 'triangle_layer', 'segments', 'segment_radius', 'segment_layer')


def _write_model(f, model, problem):
    """A model's entry in a store file: its arrays written to ``f``, the rest as they are."""
    if model is None:
        return {'problem': problem, 'model': None}
    return {
        'problem': problem,
        'model': {
            'arrays': {name: _put(f, getattr(model, name)) for name in _ARRAYS},
            'solids': [(_put(f, planes), *rest) for planes, *rest in model.solids],
            'bodies': model.bodies,
            'layers': model.layers,
            'unsupported': model.unsupported,
        },
    }


def _parse_chunk(task) -> dict:
    """A parse task: decode ``indices`` of the worker's model list and write them to ``file``.
    Returns {'entries': {store key: (file, entry)}, 'rust': the Rust tallies}."""
    file, indices, sources = task
    if sources:
        _use_sources(sources)
    entries = {}
    tmp = file + '.tmp'
    with open(tmp, 'wb') as f:
        for index in indices:
            model, problem = _read_model(index)
            entries[store_key(_W['models'][index])] = (file, _write_model(f, model, problem))
    os.replace(tmp, file)
    return {'entries': entries, 'rust': rust.take()}


def _store_array(file: str, ref) -> np.ndarray:
    at, dtype, shape = ref
    n = math.prod(shape)
    if not n:
        return np.empty(shape, np.dtype(dtype))
    maps = _STORE.setdefault('maps', {})
    mm = maps.get(file)
    if mm is None:
        import mmap

        with open(file, 'rb') as f:
            mm = maps[file] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return np.frombuffer(mm, np.dtype(dtype), count=n, offset=at).reshape(shape)


def _stored_model(resource: str):
    """(model or None, problem or None) from the collision store, or None when the store does
    not have the model (the worker then decodes it itself)."""
    got = _STORE.get('entries', {}).get(store_key(resource))
    if got is None:
        return None
    file, entry = got
    m = entry['model']
    if m is None:
        return None, entry['problem']
    from .nifcollision import CollisionModel

    model = CollisionModel(
        **{name: _store_array(file, m['arrays'][name]) for name in _ARRAYS},
        solids=[(_store_array(file, ref), *rest) for ref, *rest in m['solids']],
        bodies=m['bodies'],
        layers=m['layers'],
        unsupported=m['unsupported'],
    )
    return model, entry['problem']


def _use_store(parts: tuple) -> None:
    """Load the collision store's index parts this worker has not loaded yet (each once per
    build: a later worldspace's culling adds only the part of the models it decoded)."""
    have = _STORE.get('parts', ())
    if tuple(parts[: len(have)]) != have:  # (another store: a new build in this process)
        _STORE.clear()
        have = ()
    if len(parts) == len(have):
        return
    import pickle

    entries = _STORE.setdefault('entries', {})
    for path in parts[len(have) :]:
        with open(path, 'rb') as f:
            entries.update(pickle.load(f))
    _STORE['parts'] = tuple(parts)


class CollisionStore:
    """The models' collision decoded once for a build's culling (main process side): files of
    decoded models under ``folder`` and their index, in parts. ``publish`` writes the entries
    added since its last call as the next part; the folder goes with its owner (the staging
    pool's, or the culling's own)."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.entries: dict[str, tuple[str, dict]] = {}
        self.unpublished: dict[str, tuple[str, dict]] = {}
        self.parts: list[str] = []
        self.files = 0
        self.decoded = 0

    def new_file(self) -> str:
        self.files += 1
        return str(self.folder / f'collision_{self.files}.bin')

    def add(self, entries: dict) -> None:
        self.entries.update(entries)
        self.unpublished.update(entries)
        self.decoded += len(entries)

    def publish(self) -> tuple[str, ...]:
        """The index parts, with a new one for the entries added since the last call (if any)."""
        if self.unpublished:
            import pickle

            path = self.folder / f'index_{len(self.parts) + 1}.pickle'
            with open(path, 'wb') as f:
                pickle.dump(self.unpublished, f, protocol=pickle.HIGHEST_PROTOCOL)
            self.parts.append(str(path))
            self.unpublished = {}
        return tuple(self.parts)


def _use_sources(path: str) -> None:
    """Load the saved mesh sources once per worker."""
    have = _W.get('sources')
    if have is not None and have[2] == path:
        return
    import pickle

    with open(path, 'rb') as f:
        src = pickle.load(f)
    if have is not None:
        have[1].close()
    _W['sources'] = (src, archives.Reader(src), path)


def _cast_groups(gid, settings: RaycastSettings, volumes: dict, exempt: frozenset) -> list:
    """Every grass type of the cell that is cast: (group, points, half x, half y, radius)."""
    default = volume_size(settings, None)
    cast_groups = []
    for g in gid.groups:
        if g.form_id in exempt or not g.blocks:
            continue
        half_x, half_y, radius = volumes.get(g.form_id, default)
        # PhysicsRaycast: a probe without a valid size is an invalid query, and the grass stays.
        if settings.mode == cg.MODE_CAPSULE and not _valid_dimension(radius):
            continue
        if settings.mode == cg.MODE_BOX and not (_valid_dimension(half_x) and _valid_dimension(half_y)):
            continue
        points = np.concatenate([block_positions(gid, b) for b in g.blocks])
        if not len(points):
            continue
        cast_groups.append((g, points, half_x, half_y, radius))
    return cast_groups


def _cull_python(job: _Job, instances: list, cast_groups: list, timing: dict) -> tuple[int, np.ndarray]:
    """The cell's geometry and the cast in Python (the reference): (triangles, owner per point)."""
    settings: RaycastSettings = _W['settings']
    t = time.perf_counter()
    geometry = cg.build_cell_geometry(job.cell_x, job.cell_y, instances, settings.layers)
    timing['geometry'] += time.perf_counter() - t
    sizes = [len(c[1]) for c in cast_groups]
    owners = np.full(sum(sizes), -1, np.int64)
    if not geometry.empty and cast_groups:
        t_cast = time.perf_counter()
        each = lambda k: np.repeat(np.array([c[k] for c in cast_groups], np.float64), sizes)  # noqa: E731
        owners = geometry.cast(
            np.concatenate([c[1] for c in cast_groups]),
            height=settings.height,
            depth=settings.depth,
            mode=settings.mode,
            radius=each(4),
            half_x=each(2),
            half_y=each(3),
        )
        timing['cast'] += time.perf_counter() - t_cast
    return int(len(geometry.triangles)), owners


def _cull_rust(job: _Job, models: list, cast_groups: list) -> tuple[int, np.ndarray, dict]:
    """The same in Rust: (triangles, owner per point, timings). Raises
    rust.Unavailable."""
    settings: RaycastSettings = _W['settings']
    handles, temporary = _handles(job, models)
    try:
        sizes = [len(c[1]) for c in cast_groups]
        each = lambda k: np.repeat(np.array([c[k] for c in cast_groups], np.float64), sizes)  # noqa: E731
        points = np.concatenate([c[1] for c in cast_groups]) if cast_groups else np.empty((0, 3))
        owners, info = rust.cull_cell(
            job.cell_x,
            job.cell_y,
            handles,
            job.rotation,
            job.position,
            job.scale,
            _W['allowed'],
            points,
            each(4) if cast_groups else np.empty(0),
            each(2) if cast_groups else np.empty(0),
            each(3) if cast_groups else np.empty(0),
            settings.height,
            settings.depth,
            settings.mode,
        )
    finally:
        for h in temporary:
            rust.cull_model_free(h)
    return int(info['triangles']), owners, info


def _ground(job: _Job, margins=seal.NARROW) -> np.ndarray:
    """The land heights of the cell's sealed-space grid with ``margins`` (sealed.ground_lattice),
    from the LAND records of the cells it reaches: their heights alone, kept a while
    per worker with the normals the lattice makes from them."""
    from . import grassgen

    kept: OrderedDict = _W.setdefault('lands', OrderedDict())
    want = set(seal.lattice_offsets(margins))
    lands = {}
    for offset, ref in job.lands:
        if tuple(offset) not in want:
            continue
        if ref is None:
            lands[tuple(offset)] = None
            continue
        key = (ref.path, ref.offset)
        land = kept.get(key)
        if land is None:
            land = kept[key] = seal.LandSurface(grassgen.land_heights(grassgen._land_bytes(ref)))
            while len(kept) > LANDS_KEPT:
                kept.popitem(last=False)
        else:
            kept.move_to_end(key)
        lands[tuple(offset)] = land
    return seal.ground_lattice(job.cell_x, job.cell_y, lands, margins)


def write_table(folder: str | Path, placements) -> str:
    """Save the placements table (TABLE_FIELDS of ``placements``) for the workers; its folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in TABLE_FIELDS:
        np.save(folder / f'{name}.npy', np.ascontiguousarray(getattr(placements, name)))
    return str(folder)


def _use_table(path: str) -> None:
    """Map the placements table in ``path`` unless it is the one mapped ('': the worker's own,
    which cull_cache sets in one process)."""
    if not path or _W.get('table_path') == path:
        return
    from types import SimpleNamespace

    _W['table'] = SimpleNamespace(**{n: np.load(Path(path) / f'{n}.npy', mmap_mode='r') for n in TABLE_FIELDS})
    _W['table_path'] = path


def _seal_arrays(job: _Job) -> None:
    """The boxes, transforms and models of the job's sealed-space meshes, from the table."""
    if job.seal_base is not None:
        return
    _use_table(job.table)
    t = _W['table']
    k = np.asarray(job.seal_index, np.int64)
    job.seal_base = np.asarray(t.base[k])
    job.seal_position = np.asarray(t.position[k])
    job.seal_rotation = np.asarray(t.rotation[k])
    job.seal_scale = np.asarray(t.scale[k])
    job.seal_model = np.asarray(t.model[k])
    job.seal_box_min = np.asarray(t.box_min[k])
    job.seal_box_max = np.asarray(t.box_max[k])


def _reaching(job: _Job, margins) -> np.ndarray:
    """The job's sealed-space meshes (positions in seal_index) whose bounds, grown as
    _cell_candidates grows them, reach the cell's grid with ``margins`` (west, east, south,
    north)."""
    lo, hi = job.seal_box_min.copy(), job.seal_box_max.copy()
    unknown = ~np.isfinite(lo[:, 0])
    lo[unknown] = job.seal_position[unknown] - CELL_SIZE
    hi[unknown] = job.seal_position[unknown] + CELL_SIZE
    slack = np.maximum((hi - lo) * BOUNDS_SLACK, BOUNDS_SLACK_MIN) + _W['reach']
    slack[unknown] = 0.0
    w, e, so, no = (float(m) for m in margins)
    x0, x1 = job.cell_x * CELL_SIZE - w, (job.cell_x + 1) * CELL_SIZE + e
    y0, y1 = job.cell_y * CELL_SIZE - so, (job.cell_y + 1) * CELL_SIZE + no
    ok = (lo[:, 0] - slack[:, 0] <= x1) & (hi[:, 0] + slack[:, 0] >= x0)
    ok &= (lo[:, 1] - slack[:, 1] <= y1) & (hi[:, 1] + slack[:, 1] >= y0)
    return np.flatnonzero(ok)


def _collides(models: list, model_index: np.ndarray) -> np.ndarray:
    """Per instance: whether its model has collision on the culling layers (the meshes that
    can shut a space, and so the ones a place is named after). Kept per model for the
    worker's other cells."""
    allowed = _W['allowed']
    known: dict[int, bool] = _W.setdefault('collides', {})
    if not len(models):
        return np.zeros(0, bool)
    uniq, first, inv = np.unique(np.asarray(model_index, np.int64), return_index=True, return_inverse=True)
    per = np.zeros(len(uniq), bool)
    for u, (index, i) in enumerate(zip(uniq.tolist(), first.tolist())):
        got = known.get(index)
        if got is None:
            m = models[i]
            got = known[index] = (
                m is not None
                and not m.empty
                and bool(allowed[m.triangle_layer].any() or allowed[m.segment_layer].any())
            )
        per[u] = got
    return per[inv.reshape(-1)]


def _sky() -> np.ndarray:
    """The sky test's directions (sealed.sky_directions), made once per worker."""
    got = _W.get('sky')
    if got is None:
        got = _W['sky'] = seal.sky_directions()
    return got


def _seal_pass(job: _Job, subset: np.ndarray, points: np.ndarray, margins, collides: np.ndarray):
    """One sealed-space test of ``points`` with the job's meshes ``subset`` (positions in
    seal_index) in the grid with ``margins``, with the sky test when the job asks for it: Rust
    (seal.rs) or the Python reference (sealed.seal), as the Rust code setting says. Marks in
    ``collides`` which of the subset have collision on the culling layers. (answers, info,
    seconds reading the meshes, seconds reading the land, seconds testing); in Rust, info has
    the seconds of its parts ('geometry_seconds', 'seal_seconds' and of those 'sky_seconds')."""
    margins = tuple(float(m) for m in margins)
    sky = _sky() if job.seal_sky else None
    t = time.perf_counter()
    model_index = job.seal_model[subset]
    models = _models_of(model_index)
    t_land = time.perf_counter()
    ground = _ground(job, margins)
    land = time.perf_counter() - t_land
    load = t_land - t
    collides[subset] = _collides(models, model_index)
    use = rust.mode()
    got, why, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            handles, temporary = _handles(job, models, model_index)
            try:
                got = rust.seal_cell(
                    job.cell_x,
                    job.cell_y,
                    handles,
                    job.seal_rotation[subset],
                    job.seal_position[subset],
                    job.seal_scale[subset],
                    _W['allowed'],
                    ground,
                    points,
                    margins,
                    sky=sky,
                )
            finally:
                for h in temporary:
                    rust.cull_model_free(h)
        except rust.Unavailable as e:
            why = str(e)
        tn = time.perf_counter() - t
    if use == 'on' and got is not None:
        rust.tally('seal_cells', 'used', rust_seconds=tn)
        return got[0], got[1], load, land, tn
    t = time.perf_counter()
    instances = [
        cg.Instance(m, job.seal_rotation[k], job.seal_position[k], float(job.seal_scale[k]), i)
        for i, (k, m) in enumerate(zip(subset.tolist(), models))
        if m is not None and not m.empty
    ]
    geometry = cg.build_cell_geometry(job.cell_x, job.cell_y, instances, _W['settings'].layers, margin=margins)
    answers, info = seal.seal(geometry, ground, points, margins, sky=sky)
    tp = time.perf_counter() - t
    if use != 'off':
        if got is None:
            rust.tally('seal_cells', 'python', tp, tn, why)
        else:
            diff = ''
            if not np.array_equal(got[0], answers):
                k = int(np.flatnonzero(got[0] != answers)[0])
                diff = (
                    f'cell {job.cell_x},{job.cell_y} {margins}: point {k} answer {int(answers[k])} / {int(got[0][k])}'
                )
            elif got[1]['sides'] != info['sides']:
                diff = f'cell {job.cell_x},{job.cell_y} {margins}: sides {info["sides"]} / {got[1]["sides"]}'
            rust.tally('seal_cells', 'different' if diff else 'same', tp, tn, diff)
    return answers, info, load, land, tp


def _seal_parts(timing: dict, info: dict) -> None:
    """Add a Rust sealed-space test's parts to ``timing`` (every pass): seal_geometry,
    seal_grid (the grid and its pockets) and seal_sky (the sky test)."""
    if 'geometry_seconds' not in info:
        return  # (the Python reference)
    sky = info.get('sky_seconds', 0.0)
    timing['seal_geometry'] = timing.get('seal_geometry', 0.0) + info['geometry_seconds']
    timing['seal_grid'] = timing.get('seal_grid', 0.0) + info['seal_seconds'] - sky
    timing['seal_sky'] = timing.get('seal_sky', 0.0) + sky


def _seal(job: _Job, points: np.ndarray, timing: dict) -> tuple[np.ndarray, dict, np.ndarray]:
    """The sealed-space test of ``points`` (the blades the grass test keeps): first in the
    narrow grid with the meshes it takes; then, while some are undecided (their pocket reaches
    only the grid's sides), those again in the grid widened over the neighbouring cell
    (sealed.WIDE_MARGIN) on each side such a pocket reached and that is not widened yet.
    With the job's sky test, a covered blade a pass leaves open or undecided that sees almost
    none of the sky is HIDDEN there (one hidden in a grid stays hidden in a wider one: that only
    adds solid cubes and a higher top).
    (sealed.OPEN, SEALED, UNDECIDED or HIDDEN per point; the counts 'widened' (1 when the grid
    was widened), 'widened_blades' (sealed only in a widened grid), 'undecided' (still reaching a
    side of it) and 'hidden'; per seal_index mesh whether it has collision on the culling layers,
    for those the tests read)"""
    _seal_arrays(job)
    collides = np.zeros(len(job.seal_index), bool)
    margins = list(seal.NARROW)
    answers, info, load, land, test = _seal_pass(job, np.flatnonzero(job.seal_near), points, margins, collides)
    timing['seal_models'] += load
    timing['seal_land'] += land
    timing['seal'] += test
    _seal_parts(timing, info)
    stats = {'widened': 0, 'widened_blades': 0, 'undecided': 0}
    left = np.flatnonzero(answers == seal.UNDECIDED)
    sides, done = int(info['sides']), 0
    while len(left) and sides & ~done:
        for bit, k in ((seal.WEST, 0), (seal.EAST, 1), (seal.SOUTH, 2), (seal.NORTH, 3)):
            if sides & ~done & bit:
                margins[k] = seal.WIDE_MARGIN
        done |= sides
        got, info, load, land, test = _seal_pass(job, _reaching(job, margins), points[left], margins, collides)
        timing['seal_wide'] = timing.get('seal_wide', 0.0) + load + land + test
        _seal_parts(timing, info)
        stats['widened'] = 1
        stats['widened_blades'] += int((got == seal.SEALED).sum())
        answers[left] = got
        sides = int(info['sides'])
        left = left[got == seal.UNDECIDED]
    stats['undecided'] = int(len(left))
    stats['hidden'] = int((answers == seal.HIDDEN).sum())
    return answers, stats, collides


def _flat_triangles(job: _Job, k: int):
    """The triangles on the culling layers of the job's sealed-space mesh k (a position in
    seal_index), placed in the world, that are not edge-on from above: (a, b, c, the xy
    determinant), or None when it has none."""
    m = _model(int(job.seal_model[k]))
    if m is None or not len(m.triangles):
        return None
    keep = _W['allowed'][m.triangle_layer]
    if not keep.any():
        return None
    tri = (m.triangles if keep.all() else m.triangles[keep]).astype(np.float64).reshape(-1, 3)
    w = ((tri * float(job.seal_scale[k])) @ np.asarray(job.seal_rotation[k]).T + job.seal_position[k]).reshape(-1, 3, 3)
    a, b, c = w[:, 0], w[:, 1], w[:, 2]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    flat = np.abs(det) > 1e-9  # (a wall seen from above has no area)
    if flat.all():
        return a, b, c, det
    if not flat.any():
        return None
    return a[flat], b[flat], c[flat], det[flat]


def _above(job: _Job, points: np.ndarray, collides: np.ndarray | None, world: dict | None = None) -> int:
    """The base form of the placed mesh whose collision on the culling layers is the first
    above the most of up to PLACE_SAMPLES of ``points`` (blades of one place), at least
    PLACE_ABOVE over the blade; 0 when none is above any of them. A tie goes to the mesh that
    comes first in seal_index. The meshes' triangles are tested all at once;
    ``world`` keeps them placed for the cell's other places (``_flat_triangles`` per mesh)."""
    lo, hi = job.seal_box_min, job.seal_box_max
    if lo is None or not len(lo) or not len(points):
        return 0
    pick = points[np.unique(np.linspace(0, len(points) - 1, min(len(points), PLACE_SAMPLES)).astype(np.int64))]
    px, py, pz = pick[:, 0], pick[:, 1], pick[:, 2]
    known = np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
    slack = np.where(known[:, None], np.maximum((hi - lo) * BOUNDS_SLACK, BOUNDS_SLACK_MIN), 0.0)
    cand = known & (lo[:, 0] - slack[:, 0] <= px.max()) & (hi[:, 0] + slack[:, 0] >= px.min())
    cand &= (lo[:, 1] - slack[:, 1] <= py.max()) & (hi[:, 1] + slack[:, 1] >= py.min())
    cand &= hi[:, 2] + slack[:, 2] >= pz.min()
    if collides is not None:
        cand &= collides
    world = {} if world is None else world
    parts, owner = [], []
    for k in np.flatnonzero(cand).tolist():
        if k not in world:
            world[k] = _flat_triangles(job, k)
        got = world[k]
        if got is not None:
            parts.append(got)
            owner.append(np.full(len(got[3]), k, np.int64))
    if not parts:
        return 0
    a, b, c, det = (np.concatenate([q[i] for q in parts]) for i in range(4))
    own = np.concatenate(owner)
    X, Y = px[:, None], py[:, None]
    l1 = ((b[:, 1] - c[:, 1]) * (X - c[:, 0]) + (c[:, 0] - b[:, 0]) * (Y - c[:, 1])) / det
    l2 = ((c[:, 1] - a[:, 1]) * (X - c[:, 0]) + (a[:, 0] - c[:, 0]) * (Y - c[:, 1])) / det
    l3 = 1.0 - l1 - l2
    z = l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2]
    over = (l1 >= 0) & (l2 >= 0) & (l3 >= 0) & (z >= pz[:, None] + PLACE_ABOVE)
    z = np.where(over, z, np.inf)
    # per blade, the first of the lowest triangles above it: the meshes come in seal_index order
    first = np.argmin(z, axis=1)
    hit = own[first][np.isfinite(z[np.arange(len(z)), first])]
    if not len(hit):
        return 0
    ks, counts = np.unique(hit, return_counts=True)
    return int(job.seal_base[ks[int(np.argmax(counts))]])


def _places(
    job: _Job, points: np.ndarray, collides: np.ndarray | None = None, world: dict | None = None, floor: int = 0
) -> list[dict]:
    """The cell's blades of one kind (sealed, hidden, undecided) as places: blades in PLACE_TILE
    tiles that touch (also across a corner) go together. Per place: blades, the centre (x, y),
    the median z, and the base form of the mesh it is under (``_above``) or, when no
    collision is above it, of the smallest placed mesh whose bounds hold the centre (0 if none);
    most blades first, at most PLACES_PER_CELL and none with fewer than ``floor`` blades (only
    those are named). ``collides`` (per seal instance): only those meshes name a place, the ones
    with collision on the culling layers (not a map marker, an effect or a tree whose bounds
    happen to hold it). ``world``: ``_above``'s placed triangles, kept for the cell's other places."""
    if not len(points):
        return []
    tile = np.floor(points[:, :2] / PLACE_TILE).astype(np.int64)
    keys, inv = np.unique(tile, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    parent = list(range(len(keys)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    where = {(int(x), int(y)): i for i, (x, y) in enumerate(keys.tolist())}
    for i, (x, y) in enumerate(keys.tolist()):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = where.get((x + dx, y + dy))
                if j is not None:
                    a, b = find(i), find(j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    group = np.array([find(i) for i in range(len(keys))])[inv]
    groups = np.unique(group)
    sizes = np.bincount(group)[groups].tolist()
    # most blades first, equal ones in the order of their groups; only the places kept are named
    top = [q for q in sorted(range(len(groups)), key=lambda q: -sizes[q])[:PLACES_PER_CELL] if sizes[q] >= floor]
    out = []
    lo, hi = job.seal_box_min, job.seal_box_max
    for q in top:
        p = points[group == groups[q]]
        cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())
        z = float(np.median(p[:, 2]))
        form = _above(job, p, collides, world)
        if not form and lo is not None and len(lo):
            inside = (lo[:, 0] <= cx) & (hi[:, 0] >= cx) & (lo[:, 1] <= cy) & (hi[:, 1] >= cy)
            inside &= (lo[:, 2] <= z + PLACE_TILE) & (hi[:, 2] >= z)
            if collides is not None:
                inside &= collides
            k = np.flatnonzero(inside & np.isfinite(lo[:, 0]))
            if len(k):
                area = (hi[k, 0] - lo[k, 0]) * (hi[k, 1] - lo[k, 1])
                form = int(job.seal_base[k[int(np.argmin(area))]])
        out.append({'blades': int(len(p)), 'x': round(cx), 'y': round(cy), 'z': round(z), 'form': form})
    return out


def _cull(job: _Job) -> dict:
    """Phase 2: test every blade of the cell and write the file without the blocked ones."""
    settings: RaycastSettings = _W['settings']
    volumes: dict = _W['volumes']
    exempt: frozenset = _W['exempt']
    timing = {'models': 0.0, 'geometry': 0.0, 'cast': 0.0, 'write': 0.0}
    if job.seal_index is not None:
        timing.update(seal_models=0.0, seal_land=0.0, seal=0.0, seal_wide=0.0, places=0.0)
    t = t_busy = time.perf_counter()
    if job.sources:
        _use_sources(job.sources)
    if job.store:
        _use_store(job.store)
    gid = read_gid_raw(job.gid_path)
    models = _models_of(job.model[: len(job.index)])
    instances = [
        cg.Instance(m, job.rotation[i], job.position[i], float(job.scale[i]), i)
        for i, m in enumerate(models)
        if m is not None and not m.empty
    ]
    timing['models'] = time.perf_counter() - t
    # Every grass type of the cell in one cast: the bodies are binned once. A
    # position's answer does not depend on what else is cast with it.
    cast_groups = _cast_groups(gid, settings, volumes, exempt) if gid.blade_count else []
    # the geometry and the cast in Rust, under the Rust code setting
    use = rust.mode()
    got, why, tn = None, '', 0.0
    if use != 'off':
        t = time.perf_counter()
        try:
            got = _cull_rust(job, models, cast_groups)
        except rust.Unavailable as e:
            why = str(e)
        tn = time.perf_counter() - t
    if use == 'on' and got is not None:
        triangles, owners, info = got
        timing['geometry'] += info['geometry_seconds']
        timing['cast'] += info['cast_seconds']
        rust.tally('cull_cells', 'used', rust_seconds=tn)
    else:
        t = time.perf_counter()
        triangles, owners = _cull_python(job, instances, cast_groups, timing)
        tp = time.perf_counter() - t
        if use != 'off':
            if got is None:
                rust.tally('cull_cells', 'python', tp, tn, why)
            else:
                diff = ''
                if got[0] != triangles:
                    diff = f'cell {job.cell_x},{job.cell_y}: triangles {triangles} / {got[0]}'
                elif got[1].tobytes() != owners.tobytes():
                    k = int(np.flatnonzero(got[1] != owners)[0])
                    diff = f'cell {job.cell_x},{job.cell_y}: point {k} owner {owners[k]} / {got[1][k]}'
                rust.tally('cull_cells', 'different' if diff else 'same', tp, tn, diff)
    # the sealed-space test of the blades the grass test keeps, with the sky test
    # when asked
    shut = hid = und = collides = None
    stats = {'widened': 0, 'widened_blades': 0, 'undecided': 0, 'hidden': 0}
    if job.seal_index is not None and cast_groups:
        left = np.flatnonzero(owners < 0)
        if len(left):
            every = np.concatenate([c[1] for c in cast_groups])
            answers, stats, collides = _seal(job, every[left], timing)
            shut = np.zeros(len(owners), bool)
            shut[left] = answers == seal.SEALED
            hid = np.zeros(len(owners), bool)
            hid[left] = answers == seal.HIDDEN
            und = np.zeros(len(owners), bool)
            und[left] = answers == seal.UNDECIDED
    result = {
        'cell': (job.cell_x, job.cell_y),
        'blades': gid.blade_count,
        'culled': 0,
        'by_grass': {},
        'by_object': {},
        'instances': len(instances),
        'triangles': triangles,
        'problems': dict(_W['problems']),
    }
    if job.seal_index is not None:
        result['sealed'] = 0
        result['sealed_by_grass'] = {}
        result['hidden_by_grass'] = {}
        t = time.perf_counter()
        world: dict = {}  # (_above's placed meshes, for all three)
        for key, mask, floor in zip(PLACE_KINDS, (shut, hid, und), job.places_floor):
            result[key] = _places(job, every[mask], collides, world, floor) if mask is not None and mask.any() else []
        timing['places'] = time.perf_counter() - t
        result.update(stats)
    _W['problems'].clear()
    ends = np.cumsum([len(c[1]) for c in cast_groups])
    for (g, points, _hx, _hy, _r), end in zip(cast_groups, ends):
        size = len(points)
        owner = owners[end - size : end]
        blocked = owner >= 0
        removed = blocked
        if shut is not None:
            inside = shut[end - size : end]
            if inside.any():
                result['sealed'] += int(inside.sum())
                result['sealed_by_grass'][g.form_id] = int(inside.sum())
                removed = removed | inside
            unseen = hid[end - size : end]
            if unseen.any():
                result['hidden_by_grass'][g.form_id] = int(unseen.sum())
                removed = removed | unseen
        n = int(removed.sum())
        if not n:
            continue
        result['culled'] += n
        result['by_grass'][g.form_id] = n
        hit, counts = np.unique(job.base[owner[blocked]], return_counts=True)
        for form, c in zip(hit.tolist(), counts.tolist()):
            result['by_object'][form] = result['by_object'].get(form, 0) + c
        kept = []
        start = 0
        for b in g.blocks:
            bsize = len(b.words)
            nb = filter_block(gid, b, ~removed[start : start + bsize])
            start += bsize
            if nb is not None:
                kept.append(nb)
        g.blocks = kept
    t = time.perf_counter()
    data = encode_gid_raw(gid)
    tmp = job.out_path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, job.out_path)
    timing['write'] = time.perf_counter() - t
    result['bytes'] = len(data)
    # the whole cell, with what the parts above leave out
    timing['busy'] = time.perf_counter() - t_busy
    result['timing'] = timing
    result['rust'] = rust.take()
    return result


def _job_meshes(job: _Job, placements) -> list[str]:
    """The meshes one cell's culling reads (with the sealed-space test's)."""
    m = np.unique(job.model)
    if getattr(job, 'seal_index', None) is not None:
        m = np.union1d(m, placements.model[job.seal_index])
    return sorted({placements.models[i] for i in m.tolist()})


class _Ended:
    """The cells as their culling ends, in any order: the place floor (_Job.places_floor: the
    PLACES_KEPT most blades of each kind of place so far) and the progress."""

    def __init__(self, cells: int, progress=None):
        import heapq

        self._push = heapq.heappush
        self._swap = heapq.heapreplace
        self.cells = cells
        self.progress = progress
        self.count = self.culled = 0
        self.best: list[list[int]] = [[] for _ in PLACE_KINDS]  # (min-heaps)

    def floor(self) -> tuple:
        return tuple(h[0] if len(h) == PLACES_KEPT else 0 for h in self.best)

    def __call__(self, r: dict) -> None:
        for heap, key in zip(self.best, PLACE_KINDS):
            for place in r.get(key, ()):
                if len(heap) < PLACES_KEPT:
                    self._push(heap, place['blades'])
                elif place['blades'] > heap[0]:
                    self._swap(heap, place['blades'])
        self.count += 1
        self.culled += r['culled']
        if self.progress and (self.count == self.cells or self.count % 100 == 0):
            self.progress('cull', self.count, self.cells, self.culled)


def _in_turn(jobs, ended: _Ended):
    """The cull results of ``jobs`` in this process, in their order."""
    for job in jobs:
        job.places_floor = ended.floor()
        r = _cull(job)
        ended(r)
        yield r


def _as_ready(jobs, placements, ready, pool, phases, ended: _Ended, limit=None):
    """The cull results of ``jobs`` in their order, each job started once ``ready`` says the
    meshes it needs are there; at most ``limit`` running at once."""
    from collections import deque
    from concurrent.futures import FIRST_COMPLETED, wait

    waited = 0.0
    if pool is None:
        for job in jobs:
            t = time.perf_counter()
            ready(_job_meshes(job, placements))
            waited += time.perf_counter() - t
            job.places_floor = ended.floor()
            r = _cull(job)
            ended(r)
            yield r
        phases['waiting_for_meshes'] = round(waited, 2)
        return
    running: deque = deque()
    active: set = set()

    def out(f):
        r = f.result()
        ended(r)
        return r

    for job in jobs:
        t = time.perf_counter()
        ready(_job_meshes(job, placements))
        waited += time.perf_counter() - t
        while limit and len(active) >= limit:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            active -= done
            while running and running[0].done():
                yield out(running.popleft())
        job.places_floor = ended.floor()
        f = pool.submit(_cull, job)
        running.append(f)
        if limit:
            active.add(f)
        while running and running[0].done():
            yield out(running.popleft())
    phases['waiting_for_meshes'] = round(waited, 2)
    while running:
        yield out(running.popleft())


def _heaviest_first(pool, fn, jobs, weights, limit: int, ended: _Ended):
    """``fn(job)`` of every job on ``pool``, the heaviest (``weights``) handed out first, at most
    ``limit`` at once, each with the place floor when it is handed out: the last cells do not
    leave most workers waiting for a few. The results come in the jobs' order (the report adds
    them up in it); ``ended`` gets each as it ends."""
    from concurrent.futures import FIRST_COMPLETED, wait

    order = sorted(range(len(jobs)), key=lambda i: (-weights[i], i))
    futures: dict = {}
    active: set = set()
    at = 0
    for i in range(len(jobs)):
        while i not in futures or not futures[i].done():
            while at < len(order) and len(active) < limit:
                job = jobs[order[at]]
                job.places_floor = ended.floor()
                futures[order[at]] = f = pool.submit(fn, job)
                active.add(f)
                at += 1
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            active -= done
            for f in done:
                if f.exception() is None:
                    ended(f.result())
        f = futures.pop(i)
        if f in active:  # (ended before it was waited for)
            active.discard(f)
            if f.exception() is None:
                ended(f.result())
        yield f.result()


# ----------------------------------------------------------------------------- orchestration
@dataclass(slots=True)
class CullReport:
    # the level it ran at: light, medium or strong (cull_level)
    level: str = 'light'
    settings: dict = field(default_factory=dict)
    cells: int = 0
    cells_changed: int = 0
    blades: int = 0
    culled: int = 0
    references: int = 0
    instances: int = 0
    candidate_instances: int = 0
    models_needed: int = 0
    # the models decoded once in the collision store for this worldspace (those an earlier
    # worldspace's culling decoded are not counted again)
    models_decoded: int = 0
    models_with_collision_problems: dict = field(default_factory=dict)
    models_missing: list = field(default_factory=list)
    by_grass: dict = field(default_factory=dict)
    by_object: dict = field(default_factory=dict)
    seconds: float = 0.0
    output: str = ''
    # seconds of each part: 'start', 'survey', 'fetch', 'decode' and 'cull' as the build waits
    # for them; 'models', 'geometry', 'cast' and 'write' summed over the workers
    phases: dict = field(default_factory=dict)
    # where the collision meshes came from: read from the archives (checked against
    # xEdit) or copied through xEdit, and why
    mesh_reader: dict = field(default_factory=dict)
    # The sealed-space test (empty when off): 'blades' it removed (they are in
    # 'culled' too), 'cells' it changed, 'by_grass' and the 'places' with the most blades
    # (in the saved report with their console commands); with the sky test
    # ('hidden_grass') the 'hidden' blades (also in 'culled'), 'hidden_by_grass' and
    # 'hidden_places'; the places of the blades still 'undecided' (kept), 'undecided_places'.
    sealed: dict = field(default_factory=dict)


def _cell_candidates(
    placements, cells: list[tuple[int, int]], reach: float, margin: float = cg.MARGIN
) -> dict[tuple[int, int], np.ndarray]:
    """For every cell, the instances whose bounds (grown by ``margin``: the grass test's cell
    margin, or the sealed-space test's) reach it."""
    want = {c: i for i, c in enumerate(cells)}
    n = len(placements)
    if not n or not cells:
        return {c: np.empty(0, np.int64) for c in cells}
    lo, hi = placements.box_min.copy(), placements.box_max.copy()
    unknown = ~np.isfinite(lo[:, 0])
    # Without object bounds, take the 3 x 3 cells around the position (NGIO's neighbourhood).
    lo[unknown] = placements.position[unknown] - CELL_SIZE
    hi[unknown] = placements.position[unknown] + CELL_SIZE
    slack = np.maximum((hi - lo) * BOUNDS_SLACK, BOUNDS_SLACK_MIN) + reach + margin
    slack[unknown] = 0.0
    x0 = np.floor((lo[:, 0] - slack[:, 0]) / CELL_SIZE).astype(np.int64)
    x1 = np.floor((hi[:, 0] + slack[:, 0]) / CELL_SIZE).astype(np.int64)
    y0 = np.floor((lo[:, 1] - slack[:, 1]) / CELL_SIZE).astype(np.int64)
    y1 = np.floor((hi[:, 1] + slack[:, 1]) / CELL_SIZE).astype(np.int64)
    # Clamp to the cells that exist, so a stray far-away reference does not explode the table.
    cx = np.array([c[0] for c in cells])
    cy = np.array([c[1] for c in cells])
    x0, x1 = np.maximum(x0, cx.min()), np.minimum(x1, cx.max())
    y0, y1 = np.maximum(y0, cy.min()), np.minimum(y1, cy.max())
    ok = (x1 >= x0) & (y1 >= y0)
    idx = np.flatnonzero(ok)
    span = int(cx.max() - cx.min() + 1)
    # (instance, cell) pairs, made a part of the instances at a time: the sealed-space test's
    # widest grid gives each instance about nine cells
    keys, insts = [], []
    for a in range(0, len(idx), CANDIDATE_CHUNK):
        part = idx[a : a + CANDIDATE_CHUNK]
        w = (x1 - x0 + 1)[part]
        count = w * (y1 - y0 + 1)[part]
        rep = np.repeat(np.arange(len(part)), count)
        k = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
        px = x0[part][rep] + k % w[rep]
        py = y0[part][rep] + k // w[rep]
        keys.append(((py - cy.min()) * span + (px - cx.min())).astype(np.int32))
        insts.append(part[rep])
    key = np.concatenate(keys) if keys else np.empty(0, np.int32)
    inst = np.concatenate(insts) if insts else np.empty(0, np.int64)
    del keys, insts
    cell_key = (cy - cy.min()) * span + (cx - cx.min())
    order = np.argsort(key, kind='stable')
    key, inst = key[order], inst[order]
    left = np.searchsorted(key, cell_key, 'left')
    right = np.searchsorted(key, cell_key, 'right')
    return {c: inst[left[i] : right[i]] for c, i in want.items()}


def cull_cache(
    gid_dir: str | Path,
    out_dir: str | Path,
    placements,
    grass_bounds: dict[int, tuple],
    plugins: list[tuple[str, str]],
    settings: RaycastSettings,
    *,
    model_root: str | Path,
    fetch=None,
    ready=None,
    sources=None,
    workers: int = 1,
    log=print,
    progress=None,
    pool=None,
    worldspace: str = WORLDSPACE,
    found=None,
    sealed: bool = False,
    land: dict | None = None,
    hidden: bool = False,
) -> CullReport:
    """Write a culled copy of the cache of ``worldspace`` (editor ID) in ``gid_dir`` to ``out_dir``.

    ``sealed``: also remove the blades the test keeps that stand in a sealed space (sealed.py);
    ``land`` maps each cell (x, y) to its grassgen.LandRef (cells without land are left out).
    ``hidden`` (with ``sealed``): also remove the covered blades that see almost none of the sky
    (sealed.py's sky test).

    ``fetch(resources)`` must make the listed Data-relative mesh paths available under
    ``model_root`` (missing ones are simply left out). ``progress(stage, done, total, culled)``
    is called while cells are surveyed ('survey') and culled ('cull').

    ``ready(resources)`` (instead of ``fetch``): returns once the meshes one cell
    needs are available (they may still be being copied for later cells). Each cell is then
    culled as soon as its meshes are there; the report adds the cells up in their order, as
    without it.

    ``sources()`` (optional): called once before the cull phase; an
    ``archives.Sources`` for ``placements.models`` (the workers then read those meshes from the
    archives and the Data folder, except the ones it leaves to xEdit), or None.

    ``pool``: a stagepool.StagingPool to run on (its workers), instead of workers of
    its own; when it has more workers than ``workers`` (which Auto keeps within the free RAM), at
    most ``workers`` cells are culled at once.
    """
    t0 = time.perf_counter()
    bad = settings.problems()
    if bad:
        raise ValueError('grass culling settings: ' + '; '.join(bad))
    if found is None:  # (``found``: the folder's listing of the worldspace, if made already)
        found = discover_gid_files(gid_dir, worldspace)
    if not found.files:
        raise FileNotFoundError(f'No {found.worldspace}*.gid files under {found.root}')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from .gid import CELL_RE

    ignore = parse_form_list(settings.ignore_forms, plugins, name='Ray-cast-ignore-forms', log=log)
    exempt = frozenset(
        parse_form_list(settings.ignore_grass_forms, plugins, name='Ray-cast-ignore-grass-forms', log=log)
    )
    if settings.texture_forms.strip():
        log(
            '[cull] WARNING: Ray-cast-texture-forms is set but blocked landscape textures are not applied by this build'
        )
    volumes = {form: volume_size(settings, b) for form, b in grass_bounds.items()}
    reach = _reach(settings, volumes)

    usable = np.ones(len(placements), bool)
    if ignore:
        usable &= ~np.isin(placements.base, list(ignore)) & ~np.isin(placements.reference_base, list(ignore))
    cells = []
    for p in found.files:
        m = CELL_RE.search(p.name)
        cells.append((int(m.group(1)), int(m.group(2))))
    candidates = _cell_candidates(placements, cells, reach)
    if sealed and land is None:
        log('[cull] WARNING: no land data for the sealed-space test; it is not run')
        sealed = False
    hidden = bool(hidden and sealed)
    # the sealed-space test's meshes: those its widest grid reaches, and which the narrow takes
    near = _cell_candidates(placements, cells, reach, margin=seal.SEAL_MARGIN) if sealed else {}
    wide = _cell_candidates(placements, cells, reach, margin=seal.WIDE_MARGIN) if sealed else {}
    jobs = []
    for p, cell in zip(found.files, cells):
        idx = candidates[cell]
        idx = idx[usable[idx]]
        job = _Job(str(p), str(out / p.name), cell[0], cell[1], idx, placements.box_min[idx], placements.box_max[idx])
        if sealed:
            widx = wide[cell]
            widx = widx[usable[widx]]
            nidx = near[cell]
            job.seal_index = widx.astype(np.int32)
            job.seal_near = np.isin(widx, nidx[usable[nidx]])
            job.seal_sky = hidden
            job.lands = tuple(
                ((dx, dy), land.get((cell[0] + dx, cell[1] + dy))) for dx in range(-2, 3) for dy in range(-2, 3)
            )
        jobs.append(job)
    del near, wide
    report = CullReport(
        level=cull_level(sealed, hidden), settings=asdict(settings), cells=len(jobs), output=str(out.resolve())
    )
    if sealed:
        report.sealed = {
            'blades': 0,
            'cells': 0,
            'widened_cells': 0,
            'widened_blades': 0,
            'undecided': 0,
            'hidden_grass': hidden,
            'hidden': 0,
            'by_grass': {},
            'hidden_by_grass': {},
            'places': [],
            'hidden_places': [],
            'undecided_places': [],
        }
    report.references = int(placements.counts.get('references', 0))
    report.instances = len(placements)
    log(
        f'[cull] {len(jobs):,} cells, {len(placements):,} placed meshes of {len(placements.models):,} models; '
        f'mode {settings.mode} ({("line", "capsule", "box")[settings.mode]}), {settings.depth:g} below to '
        f'{settings.height:g} above, layers {" ".join(map(str, settings.layers))}'
    )

    init = (settings, volumes, exempt, str(model_root), placements.models, rust.setting())
    workers = max(1, int(workers))
    phases = report.phases
    clock = [time.perf_counter()]

    def lap(name):
        now = time.perf_counter()
        phases[name] = round(phases.get(name, 0.0) + now - clock[0], 2)
        clock[0] = now

    pool_given, pool, limit = pool, None, None
    own_store = None
    own_table, table = None, ''
    if pool_given is not None and len(jobs) > 1:
        # (each worker runs _init_worker with these before its first task, as below)
        pool = pool_given.context(__name__, '_init_worker', init)
        if workers < pool_given.workers:
            limit = workers
    elif workers > 1 and len(jobs) > 1:
        import multiprocessing as mp

        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            initializer=_init_worker,
            initargs=init,
            mp_context=mp.get_context('spawn'),
        )
    else:
        _init_worker(*init)
        if sealed:
            _W['table'] = placements  # (the worker's own: one process)
    lap('start')
    try:
        # ---- phase 1: which objects come near grass
        results = pool.map(_survey, jobs, chunksize=8) if pool else map(_survey, jobs)
        needed: set[int] = set()
        weights = []  # how much work a cell's culling is, about: its blades by the meshes near them
        for i, (job, (_x, _y, blades, kept)) in enumerate(zip(jobs, results), 1):
            report.blades += blades
            job.index = job.index[kept]
            job.box_min = job.box_max = np.empty((0, 3))
            needed.update(np.unique(placements.model[job.index]).tolist())
            near = len(job.index)
            if job.seal_index is not None:
                needed.update(np.unique(placements.model[job.seal_index]).tolist())
                near += len(job.seal_index)
            weights.append(blades * (1 + near))
            if progress and (i == len(jobs) or i % 200 == 0):
                progress('survey', i, len(jobs), 0)
        report.candidate_instances = int(sum(len(j.index) for j in jobs))
        report.models_needed = len(needed)
        log(
            f'[cull] {report.blades:,} blades; {report.candidate_instances:,} placed meshes of '
            f'{len(needed):,} models stand near grass'
        )
        lap('survey')
        # ---- stage the models
        if fetch and needed and ready is None:
            resources = sorted(placements.models[i] for i in needed)
            for k in range(0, len(resources), COPY_BATCH):
                fetch(resources[k : k + COPY_BATCH])
        lap('fetch')
        # ---- phase 2: cull
        saved = ''
        src = sources() if sources is not None else None
        if src is not None:
            import pickle

            saved = str(Path(model_root) / SOURCES_NAME)
            Path(saved).parent.mkdir(parents=True, exist_ok=True)
            with open(saved, 'wb') as f:
                pickle.dump(src, f, protocol=pickle.HIGHEST_PROTOCOL)
            if pool is None:
                _use_sources(saved)
        # ---- the collision store: each model decoded once for every worker; the
        # workers load each part of its index once
        store_parts: tuple = ()
        if pool is not None and needed:
            store = getattr(pool_given, 'collision_store', None)
            if store is None and getattr(pool_given, 'folder', None) is not None:
                store = pool_given.collision_store = CollisionStore(Path(pool_given.folder) / 'collision')
            elif store is None:
                import tempfile

                store = own_store = CollisionStore(tempfile.mkdtemp(prefix='fo4grass_collision_'))
            # (with ``ready`` the meshes xEdit copies come later: their cells decode them)
            todo = [
                i
                for i in sorted(needed)
                if store_key(placements.models[i]) not in store.entries
                and (ready is None or (src is not None and src.kind[i] != archives.THROUGH_XEDIT))
            ]
            if todo:
                width = pool_given.workers if pool_given is not None else min(workers, len(jobs))
                per = max(PARSE_CHUNK_MIN, -(-len(todo) // (width * PARSE_TASKS_PER_WORKER)))
                tasks = [(store.new_file(), todo[k : k + per], saved) for k in range(0, len(todo), per)]
                for r in pool.map(_parse_chunk, tasks):
                    store.add(r['entries'])
                    rust.merge(r.get('rust'))
            report.models_decoded = len(todo)
            store_parts = store.publish()
        # the placements table the workers read the sealed-space test's meshes from (in the
        # staging pool's folder, which goes with the pool, or a folder of our own)
        if sealed and pool is not None:
            import tempfile

            home = getattr(pool_given, 'folder', None)
            folder = tempfile.mkdtemp(prefix='placements_', dir=home) if home is not None else None
            if folder is None:
                folder = own_table = tempfile.mkdtemp(prefix='fo4grass_placements_')
            table = write_table(folder, placements)
        lap('decode')
        for job in jobs:
            i = job.index
            job.sources = saved
            job.store = store_parts
            job.table = table
            job.base = placements.base[i]
            job.position = placements.position[i]
            job.rotation = placements.rotation[i]
            job.scale = placements.scale[i]
            job.model = placements.model[i]
        ended = _Ended(len(jobs), progress)
        if ready is not None:
            # (in the cells' order: the meshes xEdit copies come in it)
            results = _as_ready(jobs, placements, ready, pool, phases, ended, limit)
        elif pool is None:
            results = _in_turn(jobs, ended)
        else:
            width = pool_given.workers if pool_given is not None else min(workers, len(jobs))
            results = _heaviest_first(pool, _cull, jobs, weights, limit or 2 * width, ended)
        problems: dict[str, str] = {}
        worked: dict[str, float] = {}
        for r in results:
            report.culled += r['culled']
            report.cells_changed += 1 if r['culled'] else 0
            for form, c in r['by_grass'].items():
                report.by_grass[form] = report.by_grass.get(form, 0) + c
            for form, c in r['by_object'].items():
                report.by_object[form] = report.by_object.get(form, 0) + c
            if 'sealed' in r:
                sealed_sums = report.sealed
                sealed_sums['blades'] += r['sealed']
                sealed_sums['cells'] += 1 if r['sealed'] or r['hidden'] else 0
                sealed_sums['widened_cells'] += r['widened']
                sealed_sums['widened_blades'] += r['widened_blades']
                sealed_sums['undecided'] += r['undecided']
                sealed_sums['hidden'] += r['hidden']
                for key, got in (('by_grass', r['sealed_by_grass']), ('hidden_by_grass', r['hidden_by_grass'])):
                    for form, c in got.items():
                        sealed_sums[key][form] = sealed_sums[key].get(form, 0) + c
                for key in PLACE_KINDS:
                    for place in r[key]:
                        place['cell'] = list(r['cell'])
                    sealed_sums[key] = sorted(sealed_sums[key] + r[key], key=lambda d: -d['blades'])[:PLACES_KEPT]
            problems.update(r['problems'])
            rust.merge(r.get('rust'))
            for name, sec in r.get('timing', {}).items():
                worked[name] = worked.get(name, 0.0) + sec
        lap('cull')
        for name, sec in worked.items():
            phases[name] = round(sec, 2)
    finally:
        if pool is not None:
            pool.shutdown()
            import shutil

            if own_store is not None:
                shutil.rmtree(own_store.folder, ignore_errors=True)
            if own_table is not None:
                shutil.rmtree(own_table, ignore_errors=True)
            elif table:  # (in the staging pool's folder: what its workers still map goes with it)
                shutil.rmtree(table, ignore_errors=True)
        else:
            if _W.get('sources') is not None:
                _W.pop('sources')[1].close()
            for h in _W.get('handles', {}).values():
                rust.cull_model_free(h)
            _W.get('handles', {}).clear()
        try:
            (Path(model_root) / SOURCES_NAME).unlink()
        except OSError:
            pass
    report.models_missing = sorted(k for k, v in problems.items() if v == 'missing')
    report.models_with_collision_problems = {k: v for k, v in sorted(problems.items()) if v != 'missing'}
    report.seconds = round(time.perf_counter() - t0, 1)
    share = 100.0 * report.culled / report.blades if report.blades else 0.0
    log(
        f'[cull] removed {report.culled:,} of {report.blades:,} blades ({share:.2f}%) in '
        f'{report.cells_changed:,} cells, {report.seconds:.0f}s'
    )
    if report.sealed:
        got = report.sealed
        log(
            f"[cull] {got['blades']:,} of them stood in sealed spaces (inside buildings and rocks) in "
            f"{got['cells']:,} cells"
        )
        if got['widened_cells']:
            log(
                f"[cull]   {got['widened_cells']:,} cells had spaces reaching the side of their grid: in a grid "
                f"widened over the neighbouring cells {got['widened_blades']:,} more blades were sealed, and "
                f"{got['undecided']:,} reach past that and stay"
            )
        if got['hidden_grass']:
            log(
                f"[cull] {got['hidden']:,} more were hidden: under cover, they see almost none of the sky "
                "(their spaces get out only round a bend or through a slit)"
            )
    if report.models_missing:
        log(f'[cull] {len(report.models_missing):,} models were not found in the load order and block nothing')
    if report.models_with_collision_problems:
        log(
            f'[cull] WARNING: {len(report.models_with_collision_problems):,} models have collision this build '
            f'cannot read in full; see {REPORT_NAME}'
        )
    return report


def write_report(
    report: CullReport, path: str | Path, *, grass_models=None, object_names=None, world: str = WORLDSPACE
) -> None:
    """Save the report; form IDs become 8-digit hex keys, most culled first. The sealed-space
    test's places get the console commands that go to them in ``world`` (editor ID)."""
    d = asdict(report)
    grass_models = grass_models or {}
    object_names = object_names or {}
    d['by_grass'] = {
        f'{form:08X}': {'culled': n, 'model': grass_models.get(form, '')}
        for form, n in sorted(report.by_grass.items(), key=lambda kv: -kv[1])
    }
    d['by_object'] = {
        f'{form:08X}': {'culled': n, 'model': object_names.get(form, '')}
        for form, n in sorted(report.by_object.items(), key=lambda kv: -kv[1])
    }
    if report.sealed:
        # (the help on the teleports comes before the places)
        lists = PLACE_KINDS
        d['sealed'] = {k: v for k, v in report.sealed.items() if k not in lists}
        for key in ('by_grass', 'hidden_by_grass'):
            if key in report.sealed:
                d['sealed'][key] = {
                    f'{form:08X}': {'removed': n, 'model': grass_models.get(form, '')}
                    for form, n in sorted(report.sealed[key].items(), key=lambda kv: -kv[1])
                }
        d['sealed']['teleport_help'] = TELEPORT_HELP
        for key in lists:
            if key in report.sealed:
                d['sealed'][key] = [
                    {
                        **pl,
                        'form': f"{pl['form']:08X}",
                        'model': object_names.get(pl['form'], ''),
                        'teleport': teleport(world, pl),
                    }
                    for pl in report.sealed[key]
                ]
    Path(path).write_text(json.dumps(d, indent=2) + '\n', encoding='utf-8')


# How far above a place's median blade the teleport puts the player (with tcl, on the grass).
TELEPORT_RISE = 60
TELEPORT_HELP = (
    'To look at a place in the game, open the console, type tcl (fly through walls, no falling) '
    'and tgm (no damage) once, then the lines of the place\'s "teleport" in order. The last one '
    'puts you just above the place\'s grass: removed for "places" (sealed) and "hidden_places", '
    'kept for "undecided_places" (their space reaches past the widest grid).'
)


def teleport(world: str, place: dict) -> list[str]:
    """The console commands that go to a sealed-space place in ``world`` (editor ID): cow to
    its cell, then player.setpos to just above its grass."""
    cx, cy = place['cell']
    return [
        f'cow {world} {cx} {cy}',
        f"player.setpos x {place['x']}",
        f"player.setpos y {place['y']}",
        f"player.setpos z {place['z'] + TELEPORT_RISE}",
    ]
