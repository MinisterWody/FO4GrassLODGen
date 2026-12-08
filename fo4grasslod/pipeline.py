from __future__ import annotations

import functools
from collections import deque
from contextlib import ExitStack, nullcontext
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
import multiprocessing as mp
from dataclasses import dataclass, asdict, field, replace
from pathlib import Path, PureWindowsPath
import json
import os
import pickle
import shutil
import struct
import threading
import itertools
from functools import partial
import time

import numpy as np

from .gid import WORLDSPACE, CellRef, discover_gid_files, discover_gid_worlds, read_gid, validate_cell
from .gid import listings as gid_listings
from .source_nif import SourceMesh
from .materials import MaterialRecord, norm_asset
from .billboard import (
    ANALYSIS_RENDER_MAX,
    default_view,
    project_view,
    blades_for_view,
    rasterize_material_maps,
    select_analysis_render_size,
    spill_textures,
    view_plane,
)
from .canvas_opt import (
    BakedView,
    BASE_SIZES,
    DEFAULT_BASE_SIZE,
    SHAPE_AUTO,
    SHAPE_QUAD,
    SHAPE_RECT,
    SHAPE_TRIANGLE,
    TRIANGLE_ALLOWANCE,
    bake_material_maps,
    bake_view,
    choose_shape,
    plan_canvas,
    trim_card,
    visible_content,
    write_view_textures,
)
from .cardfit import BC7_CHECK_ROUNDS, cut_texels, trim_value
from .geometry import build_proxy, card_preview, CardPlane, CardSpec
from .geometry import REFERENCE_ANCHOR_OFFSET, _card_planes, _cards_for_instances
from .gid import GrassGroup
from . import calibration as _calibration
from .nif_proxy import build_proxy_nif, parse_proxy_nif
from .nif_header import split_blocks
from .ba2 import Ba2Writer, norm as ba2_norm, scan_ba2
from .lodgen import options_name, write_options
from . import naming
from .naming import proxy_archive_path, runtime_texture_path
from .staging import clear_gid_folder, CullRequest, GenerateRequest, StagedAssets, stage_active_assets
from .staging import wait_for_removals
from .workers import (
    WorkerSelection,
    available_ram,
    choose_texture_worker_count,
    choose_worker_count,
    estimate_billboard_bytes,
    lower_process_priority,
)
from .filters import bypass_model
from .dds import compressed_alpha, remember_encoded, texconv_batch
from . import texconv as _texconv
from .shading import (
    BRIGHTNESS_MAX,
    BRIGHTNESS_MIN,
    DEFAULT_DETAIL_STRENGTH,
    DEFAULT_LOD_GRASS_BRIGHTNESS,
    analyze_v_macro_field,
    apply_a8_diffuse,
    apply_lod_specular,
    game_gloss_fold,
    apply_tint_and_darkening,
    crossing_columns,
    rescale_brightness,
)
from .terrain import TerrainBrightness
from .variants import compose, distribute_variants, plan_row, rotate_mesh, to_atlas, variant_angles
from .atlas import LARGE_SIDE as LARGE_ATLAS_SIDE
from .atlas import (
    ATLAS_MAX_SIDE,
    build_atlas,
    write_shared_normal,
    write_shared_specular,
)
from . import packing
from .terrain import plan as terrain_plan
from .visual import VisualSettings
from .thinning import ThinSettings, footprint_radius, lod_folder, thin_cache
from . import ao as ambient
from . import rust, proxy_rust
from . import viewerdata
from . import progress as _progress
from .normalmap import flat as flat_normal, relative_map
from .quality import (
    AXIS_VIEWS,
    DEFAULT_QUALITY,
    QUALITY_LOW,
    VIEW_KEYS,
    fixed_views,
    quality_texture_count,
    quality_views,
    resolve_quality,
)

# The view raster is rendered at least this many times larger than the longest side
# of the runtime content, up to ANALYSIS_RENDER_MAX.
RASTER_SUPERSAMPLE = 8


@dataclass(slots=True)
class BuildSummary:
    gid_cells: int = 0
    instances: int = 0
    unique_models: int = 0
    billboard_textures: int = 0
    proxy_shapes: int = 0
    vertices: int = 0
    triangles: int = 0
    build_ba2_bytes: int = 0
    elapsed_seconds: float = 0.0
    worker_selection: dict | None = None
    billboard_worker_selection: dict | None = None
    skipped_instances: int = 0
    triangle_instances: int = 0
    mixed_instances: int = 0
    quad_instances: int = 0
    raster_1024_views: int = 0
    raster_2048_views: int = 0
    quality: str = DEFAULT_QUALITY
    adaptive_geometry: bool = True
    triangle_allowance: float = TRIANGLE_ALLOWANCE
    base_size: int = DEFAULT_BASE_SIZE
    detail_strength: float = DEFAULT_DETAIL_STRENGTH
    lod_grass_brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS
    visual: dict = field(default_factory=lambda: VisualSettings().to_dict())
    # Models whose LOD cards carry the cache's blade brightness as vertex colours.
    terrain_brightness_models: int = 0
    # Build atlas: what the atlas step did (atlas.AtlasResult), None when it was off.
    atlas: dict | None = None
    # With texconv: what the BC7 check did (_recheck_totals); None without texconv.
    bc7_check: dict | None = None
    billboard_texels: int = 0
    billboard_content_texels: int = 0
    # Grass cache files left out because they belong to another worldspace: {worldspace: files}.
    skipped_worldspace_files: dict = field(default_factory=dict)
    skipped_unrecognised_gid_files: int = 0
    # Models left out because they could not be staged or baked: {model: reason}.
    excluded_models: dict = field(default_factory=dict)
    # LOD level LOD4 and LOD8: the LOD8 level's proxies (cells, instances, proxy_shapes, vertices,
    # triangles, same_as_lod4) and LOD density's report for it ('thinning'); None with LOD4 only.
    # The fields above are the LOD4 level's.
    lod8: dict | None = None
    excluded_instances: int = 0
    # Grass cache culling: on/off, blades in the cache before it, blades it removed.
    grass_cull: bool = False
    grass_cull_blades: int = 0
    grass_culled: int = 0
    # of grass_culled: the blades in sealed spaces (the culling's sealed-space test)
    grass_sealed: int = 0
    # of grass_culled: the hidden blades (its sky test)
    grass_hidden: int = 0
    # LOD density: what thinning.thin_cache did (ThinReport), None at 100 %.
    lod_thinning: dict | None = None
    # Seconds of each step of the build; see timings_text.
    timings: dict | None = None
    # Where the billboard renders ran: requested, used, device, reason.
    renderer: dict | None = None
    # where culling's collision meshes came from (archives or xEdit, and why)
    mesh_reader: dict | None = None
    # the Rust code: the setting, the library, every ported part's verdict and
    # seconds ('parts'), the C runtime comparisons ('libm') and the archive name walk's check
    rust: dict | None = None
    # where the game files came from: the mode and, when checked, which parts of the
    # built-in reader agree with xEdit (parity_report.json has the details)
    resource_reader: dict | None = None
    # With more than one worldspace: each one's part (run_full_build; the counts above add
    # them up). Not written for one.
    worldspaces: list | None = None
    # Child worldspaces whose grass cache the build made or culled: {child: parent}
    children: dict = field(default_factory=dict)
    # The xLODGen options files the build wrote (in _generation), one per worldspace
    options_files: list = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class ViewBake:
    """What was baked for one view of one model."""

    view: str
    texture: str
    raster_size: int
    source_texture_width: int
    source_texture_height: int
    effective_source_texels: float
    canvas_width: int
    canvas_height: int
    content_width: int
    content_height: int
    wasted_fraction: float
    shape: str
    card_area_ratio: float
    # Billboard variants: variant in each slot of the texture's row, left to right (1-based),
    # and the opaque texels of neighbouring renders that cards reach (variants.plan_row).
    variant_order: tuple[int, ...] = ()
    borrowed_texels: int = 0
    # Card trim: opaque texels of the texture (all variations) and how many of them the
    # cards gave up and had erased (canvas_opt.trim_card).
    opaque_texels: int = 0
    trimmed_texels: int = 0
    # With texconv: texels the BC7 file showed outside every card, erased (the texture was
    # compressed again), and those still there after cardfit.BC7_CHECK_ROUNDS rounds.
    recheck_erased: int = 0
    recheck_cut: int = 0


@dataclass(slots=True, frozen=True)
class ModelBake:
    model: str
    card: CardSpec
    views: tuple[ViewBake, ...]
    # Brightness reference Calibrated: the grass type's gain and what it was found from
    # (calibration.Result.to_dict); None otherwise
    calibration: dict | None = None


@dataclass(slots=True, frozen=True)
class _CellJob:
    index: int
    gid_path: str
    archive_path: str
    instance_count: int
    # (backlight power, subsurface rolloff) of every shape in the cell, from block_light; None:
    # the Backlight setting and no rolloff.
    light: tuple[float, float] | None = None


@dataclass(slots=True, frozen=True)
class _CellResult:
    index: int
    archive_path: str
    data: bytes
    instances: int
    shapes: int
    vertices: int
    triangles: int
    skipped_instances: int
    triangle_instances: int
    mixed_instances: int
    quad_instances: int


_WORKER_CARDS: dict[str, CardSpec] | None = None
_WORKER_EXCLUDED: frozenset[str] = frozenset()
_WORKER_VISUAL: VisualSettings = VisualSettings()


def _init_proxy_worker(
    cards: dict[str, CardSpec],
    excluded: frozenset[str] = frozenset(),
    visual: VisualSettings | None = None,
    world: str = '',
) -> None:
    global _WORKER_CARDS, _WORKER_EXCLUDED, _WORKER_VISUAL
    if world:
        naming.use_world(world)
    _WORKER_CARDS = cards
    _WORKER_EXCLUDED = frozenset(excluded)
    _WORKER_VISUAL = visual or VisualSettings()


# FO4GRASSLOD_VALIDATE_NIFS=1 re-reads every written proxy NIF in full. The tests read the NIFs
# back themselves.
FULL_NIF_VALIDATION = os.environ.get('FO4GRASSLOD_VALIDATE_NIFS', '').strip() not in ('', '0')


def _check_proxy_nif(data: bytes, shape_count: int, source) -> None:
    """Check a written proxy NIF: header, block table and root footer add up to the file.

    The full parse costs as much again as writing the NIF, so by default only the
    structure is checked; ``FULL_NIF_VALIDATION`` parses every block as well.
    """
    if FULL_NIF_VALIDATION:
        q = parse_proxy_nif(data)
        if q.end_offset != len(data):
            raise ValueError(f'NIF EOF mismatch {source}')
        if len(q.shapes) != shape_count:
            raise ValueError(f'NIF shape count mismatch {source}')
        return
    h, blocks, end = split_blocks(data)
    if end + 4 > len(data):
        raise ValueError(f'NIF EOF mismatch {source}: no root footer')
    roots = struct.unpack_from('<I', data, end)[0]
    if end + 4 + 4 * roots != len(data):
        raise ValueError(f'NIF EOF mismatch {source}')
    shapes = sum(1 for _i, typ, _o, _b in blocks if typ in ('BSTriShape', 'BSMeshLODTriShape', 'BSSubIndexTriShape'))
    if shapes != shape_count:
        raise ValueError(f'NIF shape count mismatch {source}: {shapes} != {shape_count}')
    # Every shape has its own shader property and texture set: LODGen gives its fallback
    # texture to all but one of the shapes that share them. The writer never
    # shares; this catches it if that changes.
    shaders = sum(1 for _i, typ, _o, _b in blocks if typ == 'BSLightingShaderProperty')
    texture_sets = sum(1 for _i, typ, _o, _b in blocks if typ == 'BSShaderTextureSet')
    if shaders != shapes or texture_sets != shapes:
        raise ValueError(
            f'NIF {source}: {shapes} shapes need {shapes} shader properties and texture sets, '
            f'found {shaders} and {texture_sets}'
        )


def _build_cell_result(
    job: _CellJob,
    cards: dict[str, CardSpec] | None = None,
    excluded: frozenset[str] | None = None,
    visual: VisualSettings | None = None,
) -> _CellResult:
    card_map = cards if cards is not None else _WORKER_CARDS
    if card_map is None:
        raise RuntimeError('proxy worker card table not initialized')
    skip = excluded if excluded is not None else _WORKER_EXCLUDED
    p = Path(job.gid_path)
    c = read_gid(p)
    validate_cell(c)
    look = visual if visual is not None else _WORKER_VISUAL
    proxy = build_proxy(
        c,
        card_map,
        skip,
        lean_deg=look.lean_deg,
        up_blend=look.up_fraction,
        bake=look.bake_normals,
        contour_up=look.contour_up,
    )
    backlight, rolloff = job.light if job.light is not None else (look.backlight / 100.0, 0.0)
    data, st = build_proxy_nif(
        proxy,
        threshold=look.alpha_threshold,
        backlight=backlight,
        normal_maps=look.normal_maps,
        rolloff=rolloff,
        passthru=look.lod_passthru,
        shared_specular=look.shared_specular,
    )
    _check_proxy_nif(data, st.shape_count, p)
    if st.vertex_count != sum(len(x.vertices) for x in proxy.shapes) or st.triangle_count != sum(
        len(x.triangles) for x in proxy.shapes
    ):
        raise ValueError(f'NIF cardinality mismatch {p}')
    # A shape holds both crossed arms (6, 7 or 8 vertices per instance) or a single
    # plane (3 or 4): the one plane of a Low card, or one plane of a card whose planes
    # each have their own texture.
    bad = sorted(
        {
            (x.arm, x.vertices_per_instance)
            for x in proxy.shapes
            if x.vertices_per_instance not in ((6, 7, 8) if x.arm == 'both' else (3, 4))
        }
    )
    if bad:
        raise ValueError(f'Unsupported proxy topology in {p}: (arm, vertices/instance)={bad}')
    # Count each placement once: the later plane shapes of a card repeat its first.
    whole = [x for x in proxy.shapes if x.lead]
    tri_inst = sum(x.instance_count for x in whole if x.instance_topology == 'triangle')
    mixed_inst = sum(x.instance_count for x in whole if x.instance_topology == 'mixed')
    quad_inst = sum(x.instance_count for x in whole if x.instance_topology == 'quad')
    if tri_inst + mixed_inst + quad_inst != proxy.instance_count:
        raise ValueError(f'Unsupported proxy topology in {p}: unknown instance topology')
    return _CellResult(
        job.index,
        job.archive_path,
        data,
        proxy.instance_count,
        st.shape_count,
        st.vertex_count,
        st.triangle_count,
        proxy.skipped_instances,
        tri_inst,
        mixed_inst,
        quad_inst,
    )


def _material_for_mesh(mesh: SourceMesh, staged: StagedAssets) -> MaterialRecord:
    if mesh.material_path:
        key = norm_asset(mesh.material_path)
        try:
            return staged.resolved_materials[key]
        except KeyError as e:
            raise KeyError(f'No resolved material for {mesh.material_path}') from e
    if mesh.direct_diffuse:
        # Inline texture-set fallback. Preserve the NIF texture-set D/N/S slots and
        # use neutral scalar state; all final LOD cards are alpha-tested.
        def tex(x: str) -> str:
            q = norm_asset(x)
            return ('textures\\' + q) if q and not q.startswith('textures\\') else q

        return MaterialRecord(
            '',
            'INLINE',
            '',
            tex(mesh.direct_diffuse),
            mesh.uv_offset[0],
            mesh.uv_offset[1],
            mesh.uv_scale[0],
            mesh.uv_scale[1],
            1.0,
            mesh.nif_alpha_threshold is not None,
            mesh.nif_alpha_threshold or 128,
            True,
            False,
            False,
            tex(getattr(mesh, 'direct_normal', '')),
            tex(getattr(mesh, 'direct_specular', '')),
            False,
            True,
        )
    raise ValueError(f'Mesh has neither material nor diffuse: {mesh.path}')


def _view_extent(mesh: SourceMesh, view: str) -> tuple[float, float]:
    """World width and height of the mesh bounds as seen in a view ('Y' looks along Y)."""
    ext = mesh.bounds_max - mesh.bounds_min
    if view in AXIS_VIEWS:
        return float(ext[0] if view == 'Y' else ext[1]), float(ext[2])
    _horiz, _depth, hmin, hmax = project_view(mesh, view)
    return float(hmax - hmin), float(ext[2])


def _raster_size(
    mesh: SourceMesh, mat: MaterialRecord, staging_root: str, view: str, base_size: int, divisor: int = 1
) -> tuple[int, int, int, float]:
    """Raster size for a view: the source-detail choice, raised to supersample the canvas.

    ``divisor`` (Render scale: 1 full, 2 half, 4 quarter) divides that size, but never to
    less than the texture the render is reduced to (a render is not enlarged).
    """
    size, src_w, src_h, effective = select_analysis_render_size(mesh, mat, staging_root)
    plan = plan_canvas(*_view_extent(mesh, view), base_size)
    content = max(plan.content_width, plan.content_height)
    need = RASTER_SUPERSAMPLE * content
    while size < need and size < ANALYSIS_RENDER_MAX:
        size *= 2
    if divisor > 1:
        floor = 1 << max(0, int(content) - 1).bit_length()
        size = max(size // divisor, min(size, floor))
    return int(size), src_w, src_h, effective


def _polygon_area(poly) -> float:
    x = [p[0] for p in poly]
    y = [p[1] for p in poly]
    n = len(poly)
    return abs(sum(x[i] * y[(i + 1) % n] - x[(i + 1) % n] * y[i] for i in range(n))) * 0.5


@dataclass(slots=True)
class _Tile:
    """One view of one variant, baked but not yet written."""

    baked: BakedView
    specular: np.ndarray
    normal_field: object
    card: object  # canvas_opt.ViewCard, texture UVs on this tile
    raster: tuple[int, int, int, float]  # size, source width, source height, effective texels
    alpha: np.ndarray  # alpha as the game samples it (after BC3)
    trimmed: int = 0  # opaque texels erased by card trim
    normal: np.ndarray | None = None  # the view's normal map (normalmap.relative_map), if any
    # For the lit 3D preview (viewerdata.py): the baked card normal map, the smooth/spec
    # map before the specular, and the texture before the Texture look settings.
    detail: np.ndarray | None = None
    spec_raw: np.ndarray | None = None
    raw: np.ndarray | None = None
    matched: np.ndarray | None = None  # alpha before Alpha boost
    occlusion: np.ndarray | None = None  # the render's openness (ao.reduce)
    raster_seconds: float = 0.0  # of the render task's time, the render itself
    rust: dict | None = None  # what the Rust code did in the render's worker
    # seconds of each step of the render task, and its start and end (time.time()) in
    # the worker: how the task's time splits, and how long the hand-over each way took
    parts: dict | None = None
    span: tuple | None = None
    gpu_parts: dict | None = None  # the GPU render's set-up, wait and unpack


@dataclass(slots=True)
class _ModelJob:
    """What the bake of one model needs. It goes to worker processes, so everything is picklable."""

    model: str
    mesh: SourceMesh
    mat: MaterialRecord
    staging_root: str
    runtime_root: str
    quality: str
    adaptive_geometry: bool
    triangle_allowance: float
    base_size: int
    detail_strength: float = DEFAULT_DETAIL_STRENGTH
    lod_grass_brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS
    visual: VisualSettings = field(default_factory=VisualSettings)
    terrain: TerrainBrightness | None = None
    # Where the lit 3D preview's data goes (viewerdata.py); None: not written.
    viewer_root: str | None = None
    # The model's blade brightness histogram when it can have Terrain shading (for the
    # preview, which shows that setting at any strength); None otherwise.
    blade_brightness: np.ndarray | None = None
    # Billboard variants of this model when the build chose them, else the visual
    # setting's minimum. ``pad_rows``: each view's texture is as wide as the next power of two
    # (a texture of its own); without, exactly as wide as its renders (it goes into the Build
    # atlas).
    variants: int | None = None
    pad_rows: bool = True
    # Where the renders run: 'cpu', or 'gpu' (gpu_render.py, falls back to the CPU).
    renderer: str = 'cpu'
    # The worldspace whose files are written (naming.world_id in the parent): the worker
    # processes write its texture paths too
    world: str = field(default_factory=lambda: naming.world_id())
    # Brightness reference Calibrated (calibration.py): the grass cache's blade brightness factor
    # of this grass type, and once found, its gain and what it was found from
    blade_factor: float = 1.0
    calibration: dict | None = None

    @property
    def calibrated(self) -> bool:
        return self.visual.brightness_reference == 'calibrated'

    @property
    def views(self) -> tuple[str, ...]:
        return tuple(quality_views(self.quality, default_view(self.mesh)))

    @property
    def angles(self) -> tuple[float, ...]:
        """Turn of every variation (variants.variant_angles); the first is 0 for any count."""
        return variant_angles(self.variants if self.variants else self.visual.variant_count, len(self.views))

    @property
    def count(self) -> int:
        return len(self.angles)

    def meshes(self) -> list[SourceMesh]:
        """The model turned for every variation (variants.variant_angles)."""
        return [rotate_mesh(self.mesh, a) for a in self.angles]

    def raster(self, vmesh: SourceMesh, view: str) -> tuple[int, int, int, float]:
        return _raster_size(vmesh, self.mat, self.staging_root, view, self.base_size, self.visual.render_divisor)


TEXTURE_SPILL_DIR = '_texture_cache'  # in the staging folder: decoded source textures


def drop_bake_caches(staging_root) -> int:
    """Remove the bake's caches from ``staging_root`` (the decoded source textures the workers
    share, TEXTURE_SPILL_DIR, the AO depth renders, ao.CACHE_DIR, and the renders kept for later
    worldspaces, SHARED_RENDERS_DIR): nothing reads them after the bake. Returns the bytes they
    held; what cannot be removed is left."""
    freed = 0
    for name in (TEXTURE_SPILL_DIR, ambient.CACHE_DIR, SHARED_RENDERS_DIR):
        folder = Path(staging_root) / name
        if not folder.is_dir():
            continue
        freed += _tree_bytes(folder)
        shutil.rmtree(folder, ignore_errors=True)
    return freed


def _listing(staged, gid_dir, worlds) -> dict:
    """The cache folder's listing of ``worlds``: staging's (StagedAssets.listing) where
    it has them for this folder, else one made now."""
    have = getattr(staged, 'listing', None) or {}
    if all(w in have and Path(have[w].root) == Path(gid_dir) for w in worlds):
        return {w: have[w] for w in worlds}
    return discover_gid_worlds(gid_dir, worlds)


def _drop_bake_caches_saying(stage) -> None:
    freed = drop_bake_caches(stage)
    if freed:
        print(f"[billboards] removed the bake's caches from the staging folder ({freed / 2**20:.0f} MB)", flush=True)


def _tree_bytes(folder) -> int:
    """The bytes of the files under ``folder`` (links to folders not entered), from the folders'
    listings: on Windows without a stat of each file."""
    total = 0
    stack = [os.fspath(folder)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif e.is_file():
                            total += e.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


_GPU_FAILED: list[str] = []  # this process: why the GPU could not render (said once)


def _rasterize(job: _ModelJob, *args, **kwargs):
    """billboard.rasterize_material_maps, on the GPU when the job asks for it and it works."""
    if job.renderer == 'gpu' and not _GPU_FAILED:
        from . import gpu_render

        try:
            return gpu_render.rasterize_material_maps(*args, **kwargs)
        except Exception as e:
            _GPU_FAILED.append(f'{type(e).__name__}: {e}')
            print(f'WARNING: GPU render failed ({_GPU_FAILED[0]}); this worker renders on the CPU', flush=True)
    return rasterize_material_maps(*args, **kwargs)


class _GpuCheck:
    """gpu_render.self_check of a job's first view, on a thread of its own while the bake runs
    (Renderer GPU): one CPU render, so the log says how far this GPU's renders are
    from the CPU's. It never stops the build."""

    def __init__(self, job: _ModelJob):
        self.job = job
        self.result: dict | None = None
        self.thread = threading.Thread(target=self._run, name='gpu-check', daemon=True)
        self.thread.start()

    def _run(self):
        job = self.job
        view = job.views[0]
        try:
            from . import gpu_render

            occluder = ambient.occluder(job.mesh, job.mat, job.staging_root)
            drawn = blades_for_view(job.mesh, view, job.views) if job.visual.sort_blades else job.mesh
            size = job.raster(job.mesh, view)[0]
            found = gpu_render.self_check(drawn, job.mat, job.staging_root, size, view, occluder)
        except Exception as e:
            found = {'error': f'{type(e).__name__}: {e}'}
        self.result = {'model': job.model, 'view': view, **found}

    def finish(self) -> dict:
        self.thread.join()
        return self.result


def _render_tile(
    job: _ModelJob,
    view: str,
    vmesh: SourceMesh,
    raster: tuple[int, int, int, float],
    canvas: tuple[int, int] | None = None,
    shape: str | None = None,
) -> tuple[_Tile, tuple[int, int], str]:
    """Render one view of one variation and bake it to its tile: texture, card and normal field.

    The first variation of a view is given no ``canvas`` and no ``shape``: it decides both
    (the variations of a view share a canvas so they pack edge to edge, and the card shape
    is chosen once per view). The others are baked with what it returned. Nothing is written.
    """
    visual = job.visual
    trim = trim_value(visual.card_trim)
    threshold = visual.alpha_threshold
    # decoded source textures shared with the other workers (billboard._SPILL)
    spill_textures(Path(job.staging_root) / TEXTURE_SPILL_DIR)
    tint = visual.tint if job.terrain is None else tuple(c * job.terrain.gain for c in visual.tint)
    parts: dict = {}
    clock = [time.perf_counter()]

    def step(name):
        now = time.perf_counter()
        parts[name] = parts.get(name, 0.0) + now - clock[0]
        clock[0] = now

    # Ambient occlusion: baked when the setting is on, and whenever the preview's data is
    # written (the preview can then show any strength).
    occluder = None
    if visual.ambient_occlusion > 0 or job.viewer_root:
        occluder = ambient.occluder(job.mesh, job.mat, job.staging_root)
        if vmesh is not job.mesh:
            turn = next(
                (a for a, m in zip(job.angles, job.meshes()) if np.array_equal(m.vertices, vmesh.vertices)), 0.0
            )
            if turn:
                occluder = ambient.TurnedOccluder(occluder, turn)
    extra: dict = {}
    step('occluder')
    # Split blades by arm: this arm renders the blades that face its way (High and Ultra).
    drawn = blades_for_view(vmesh, view, job.views) if visual.sort_blades else vmesh
    step('blades')
    t_raster = time.perf_counter()
    diffuse, normal, specular, axis = _rasterize(
        job, drawn, job.mat, job.staging_root, raster[0], view_axis=view, occluder=occluder, extra=extra
    )
    raster_seconds = time.perf_counter() - t_raster
    step('raster')
    # the GPU render's own parts, inside 'raster' (reported beside the steps, as
    # billboards_render_gpu_<part>_seconds)
    gpu_parts = extra.pop('raster_parts', {})
    if axis != view:
        raise ValueError(f'billboard view axis drift for {job.model}')
    content = visible_content(diffuse, *_view_extent(vmesh, view))
    plan = plan_canvas(content.world_width, content.world_height, job.base_size, canvas)
    if canvas is None:
        canvas = (plan.width, plan.height)
    if shape is None:
        if not job.adaptive_geometry:
            shape = SHAPE_RECT
        elif trim is None:
            shape = choose_shape(diffuse, content, triangle_allowance=job.triangle_allowance)
        else:
            # Decided from the trimmed cards on this variation's finished texture.
            shape = SHAPE_AUTO
    step('content')
    baked = bake_view(diffuse, content, plan, visual.boost)
    step('resolve')
    normal_map, specular_map = bake_material_maps(baked, diffuse, normal, specular)
    step('material_maps')
    spec_raw = specular_map
    specular_map = apply_lod_specular(
        specular_map,
        normal_map,
        visual.lod_specular,
        visual.spread,
        visual.specular_gloss,
        fold=game_gloss_fold(job.mat) if visual.game_gloss else (1.0, 1.0),
    )
    step('specular')
    # Test V reads the silhouette before A8 changes RGB (alpha is unchanged either way).
    normal_field = analyze_v_macro_field(baked.rgba)
    step('field')
    raw = baked.rgba
    occlusion = ambient.reduce(baked, diffuse, extra['ao']) if occluder is not None else None
    step('occlusion')
    # (Calibrated: made at 100 % of the source colour; the grass type's gain and Brightness are
    # applied once the gain is known, _finish_view_textures)
    baked.rgba = apply_a8_diffuse(
        baked.rgba,
        normal_map,
        detail_strength=job.detail_strength,
        brightness_percent=100.0 if job.calibrated else job.lod_grass_brightness,
        reference=visual.brightness_reference,
        occlusion=ambient.factor(occlusion, visual.ambient_occlusion / 100.0),
    )
    baked.rgba = apply_tint_and_darkening(
        baked.rgba,
        tint,
        visual.base_darkening,
        visual.darkening_height,
        visual.middle_darkening,
        visual.middle_width,
        crossing_columns(baked.mapping),
    )
    step('look')
    # The card is fitted to the finished texture and reads only the baked diffuse. The
    # shape (adaptive geometry) is decided once per view, on the first variant. With
    # card trim the texels the card gives up are erased from the texture.
    baked.rgba, decoded, card, trimmed = trim_card(
        baked.rgba,
        baked.mapping,
        shape,
        trim=trim,
        threshold=threshold,
        triangle_allowance=job.triangle_allowance,
    )
    if shape == SHAPE_AUTO:
        shape = SHAPE_TRIANGLE if len(card.texture_uv) == 3 else SHAPE_QUAD
    step('card')
    normal_tile = (
        relative_map(
            visual.normal_map,
            normal_map,
            baked.mapping,
            visual.normal_map_strength / 100.0,
            plain=not visual.bake_normals,
        )
        if visual.normal_maps
        else None
    )
    step('normal_map')
    tile = _Tile(baked, specular_map, normal_field, card, raster, decoded[..., 3], trimmed, normal_tile)
    tile.raster_seconds = raster_seconds
    tile.parts = parts
    tile.gpu_parts = gpu_parts or None
    if job.viewer_root:
        tile.detail, tile.spec_raw, tile.raw, tile.matched = normal_map, spec_raw, raw, baked.matched_alpha
        tile.occlusion = occlusion
    return tile, canvas, shape


def _recheck_compressed(
    checks: list, threshold: int, save_npz: bool, write_specular: bool = True
) -> list[tuple[int, int]]:
    """Check every card against its texture as texconv wrote it (BC7).

    Cards are fitted to the texture as the built-in BC3 encoder stores it. BC7 decodes a
    little differently, so a texel under the alpha cutoff there can be over it in the file;
    outside the cards that is a texel a card edge cuts through. Such texels are erased and
    the texture is compressed again, at most cardfit.BC7_CHECK_ROUNDS times.

    ``checks``: (file, BakedView, smooth/spec, card polygons, normal map) per texture; the views' rgba
    is updated. ``write_specular`` False (the shared smooth/spec map): the textures have
    no _s of their own, so none is written here either. Returns (texels erased, texels still cut)
    per texture.
    """
    erased = [0] * len(checks)
    left = [0] * len(checks)
    todo = list(range(len(checks)))
    # the texels visible when the normal maps were written (they are not written again):
    # the .npz keeps those erased since, for the atlas's reuse of those files (atlas._base_reuse)
    seen = [checks[i][1].rgba[..., 3] > 0 for i in range(len(checks))] if save_npz else None
    for done in range(BC7_CHECK_ROUNDS + 1):
        again = []
        for i in todo:
            out, view, _specular, polygons, _normal = checks[i]
            cut = cut_texels(compressed_alpha(out), polygons, threshold)
            if not cut.any():
                continue
            if done == BC7_CHECK_ROUNDS:
                left[i] = int(cut.sum())
                continue
            view.rgba = np.array(view.rgba, dtype=np.uint8, copy=True)
            view.rgba[cut] = 0
            erased[i] += int(cut.sum())
            again.append(i)
        if not again:
            break
        with texconv_batch():
            for i in again:
                out, view, specular, polygons, normal = checks[i]
                # (the normal map does not depend on which texels are visible: its file stays)
                write_view_textures(
                    out, view, specular=specular if write_specular else None, threshold=threshold, polygons=polygons
                )
                if save_npz:
                    extra = {} if normal is None else {'normal': normal}
                    unseen = np.flatnonzero(seen[i] & ~(view.rgba[..., 3] > 0))
                    np.savez(out.with_suffix('.npz'), rgba=view.rgba, spec=specular, unseen=unseen, **extra)
        todo = again
    return list(zip(erased, left))


def _lay_out(job: _ModelJob, tiles: list[list[_Tile]]) -> list:
    """Every view's row of variations (variants.plan_row): (layout, order, borrowed texels)."""
    threshold = job.visual.alpha_threshold
    out = []
    for i in range(len(job.views)):
        row = [tiles[k][i] for k in range(len(tiles))]
        out.append(
            plan_row([t.alpha for t in row], [t.card.texture_uv for t in row], threshold=threshold, pad=job.pad_rows)
        )
    return out


def _model_bake(job: _ModelJob, tiles: list[list[_Tile]], rows: list) -> ModelBake:
    """The bake of a model (its views and cards) from its tiles and rows, without writing a
    file: what _finish_model returns (before the BC7 check's counts)."""
    model, mesh, visual, terrain = job.model, job.mesh, job.visual, job.terrain
    views = job.views
    meshes = job.meshes()
    count = job.count
    own_textures = len(views) > 1
    single_plane = job.quality == QUALITY_LOW
    threshold = visual.alpha_threshold
    transforms = [layout.transforms for layout, _order, _borrowed in rows]
    bakes = []
    ext0 = mesh.bounds_max - mesh.bounds_min
    widest0 = float(max(ext0[0], ext0[1]))
    width_factor = float((ext0[0] + ext0[1]) / (2.0 * widest0)) if widest0 > 0 else 1.0
    for i, view in enumerate(views):
        row = [tiles[k][i] for k in range(len(meshes))]
        layout, order, borrowed = rows[i]
        first = row[0]
        rel = runtime_texture_path(model, view.lower() if own_textures else None)
        # Card area relative to a full-size card of the model's wider side. The views of
        # an X use the mean width of its two arms; a plane on its own uses its own width.
        if view in AXIS_VIEWS and not single_plane:
            area_factor = width_factor
        else:
            area_factor = _view_extent(mesh, view)[0] / widest0 if widest0 > 0 else 1.0
        size, src_w, src_h, effective = first.raster
        plan = first.baked.plan
        bakes.append(
            ViewBake(
                view,
                rel,
                size,
                src_w,
                src_h,
                effective,
                int(layout.width),
                int(layout.height),
                plan.content_width,
                plan.content_height,
                plan.wasted_fraction,
                first.card.shape,
                _polygon_area(first.card.position_uv) * area_factor,
                tuple(int(k) + 1 for k in order) if len(row) > 1 else (),
                int(borrowed),
                int(sum(int((t.alpha >= threshold).sum()) + t.trimmed for t in row)),
                int(sum(t.trimmed for t in row)),
            )
        )

    def spec_for(k: int) -> CardSpec:
        vmesh = meshes[k]
        ext = vmesh.bounds_max - vmesh.bounds_min
        widest = float(max(ext[0], ext[1]))
        cards = [t.card for t in tiles[k]]
        fields = [t.normal_field for t in tiles[k]]
        topology = ['triangle' if len(c.position_uv) == 3 else 'quad' for c in cards]
        uv_transforms = ()
        if count > 1:
            per_view = [transforms[i][k] for i in range(len(views))]
            if single_plane:
                uv_transforms = (per_view[0],)
            elif own_textures:
                uv_transforms = tuple(per_view)
            else:
                uv_transforms = (per_view[0], per_view[0])
        return CardSpec(
            width=widest,
            height=float(ext[2]),
            shift_z=float(vmesh.bounds_min[2]),
            center_x=float((vmesh.bounds_min[0] + vmesh.bounds_max[0]) * 0.5),
            center_y=float((vmesh.bounds_min[1] + vmesh.bounds_max[1]) * 0.5),
            width_x=float(ext[0]),
            width_y=float(ext[1]),
            position_uv=cards[0].position_uv,
            texture_uv=cards[0].texture_uv,
            topology=(topology[0] if len(set(topology)) == 1 else '+'.join(topology)),
            card_area_ratio=sum(b.card_area_ratio for b in bakes) / len(bakes),
            secondary_position_uv=(cards[1].position_uv if own_textures else None),
            secondary_texture_uv=(cards[1].texture_uv if own_textures else None),
            single_arm=(views[0].lower() if single_plane else None),
            extra_planes=tuple(
                CardPlane(view.lower(), *view_plane(vmesh, view), card.position_uv, card.texture_uv, field)
                for view, card, field in zip(views[2:], cards[2:], fields[2:])
            ),
            normal_field=fields[0],
            secondary_normal_field=(fields[1] if own_textures else fields[0]),
            terrain=terrain,
            uv_transforms=uv_transforms,
            material_backlight=min(max(float(job.mat.backlight_power), 0.0), 1.0),
            material_rolloff=max(float(job.mat.subsurface_rolloff), 0.0) if job.mat.subsurface else 0.0,
        )

    specs = [spec_for(k) for k in range(count)]
    spec = specs[0] if count == 1 else replace(specs[0], variants=tuple(specs))
    return ModelBake(model, spec, tuple(bakes))


def _finish_view(job: _ModelJob, row: list[_Tile], i: int, layout_row=None) -> dict:
    """Write the textures of view ``i`` of a model whose tiles are baked (``row[k]``: variation
    k of that view): its part of _finish_model, a task of its own. Returns the view's
    row (variants.plan_row), its 'texture' and 'mesh' events and its BC7 check counts.

    The BC7 check's rounds compress again only what changed (dds.remember_encoded)."""
    with remember_encoded():
        return _finish_view_textures(job, row, i, layout_row)


def _calibrated_row(job: _ModelJob, row: list[_Tile]) -> list[_Tile]:
    """Calibrated: the tiles (made at 100 % of the source colour) with Brightness x the grass
    type's gain (shading.rescale_brightness); new tiles, the given ones are left as they are."""
    gain = float((job.calibration or {}).get('gain', 1.0))
    factor = float(job.lod_grass_brightness) / 100.0 * gain
    return [replace(t, baked=replace(t.baked, rgba=rescale_brightness(t.baked.rgba, factor))) for t in row]


def _finish_view_textures(job: _ModelJob, row: list[_Tile], i: int, layout_row=None) -> dict:
    model, mesh, visual = job.model, job.mesh, job.visual
    views = job.views
    view = views[i]
    own_textures = len(views) > 1
    threshold = visual.alpha_threshold
    if job.calibrated:
        row = _calibrated_row(job, row)
    if layout_row is None:
        layout_row = plan_row(
            [t.alpha for t in row], [t.card.texture_uv for t in row], threshold=threshold, pad=job.pad_rows
        )
    layout, _order, _borrowed = layout_row
    written = []
    checks = []  # file, texture, smooth/spec and card polygons, for the BC7 check
    look_sources = []  # for the preview's Texture look settings (viewerdata.py)
    events = []
    with texconv_batch():
        # Every card drawn from this texture, in its UV space: the mip levels erase only
        # the edge texels these read from outside the texture.
        polygons = [to_atlas(t.card.texture_uv, layout.transforms[k]) for k, t in enumerate(row)]
        first = row[0]
        if len(row) == 1:
            atlas = first.baked
            specular_atlas = first.specular
            normal_atlas = first.normal
        else:
            atlas = BakedView(
                first.baked.content,
                first.baked.plan,
                first.baked.mapping,
                compose(layout, [t.baked.rgba for t in row]),
            )
            specular_atlas = compose(layout, [t.specular for t in row])
            normal_atlas = (
                compose(layout, [t.normal for t in row], flat_normal(not visual.bake_normals))
                if visual.normal_maps
                else None
            )
        # Without a normal map every card samples one shared flat map
        # (atlas.write_shared_normal): tangent-space (0,-1,0), the direction of the Normal
        # bake, or the card's face with the bake off. The authored normal map has already
        # contributed its discarded fine structure to A8 above.
        rel = runtime_texture_path(model, view.lower() if own_textures else None)
        out = Path(job.runtime_root) / Path(*rel.split('\\'))
        # (with one constant smooth/spec map for every card, atlas.write_shared_specular, the
        # texture has no _s of its own)
        write_view_textures(
            out,
            atlas,
            specular=None if visual.shared_specular else specular_atlas,
            normal=normal_atlas,
            threshold=threshold,
            polygons=polygons,
            smooth_normals=visual.smooth_distant_normals,
        )
        if visual.build_atlas:
            # The atlas is assembled later from the uncompressed texture (atlas.py). With
            # texconv the textures above are only written when the model's batch ends,
            # so the folder may not exist yet.
            out.parent.mkdir(parents=True, exist_ok=True)
            extra = {} if normal_atlas is None else {'normal': normal_atlas}
            # (``unseen``: none erased yet; _recheck_compressed writes the file again
            # when it erases)
            np.savez(
                out.with_suffix('.npz'), rgba=atlas.rgba, spec=specular_atlas, unseen=np.zeros(0, np.intp), **extra
            )
        written.append(out)
        checks.append((out, atlas, specular_atlas, polygons, normal_atlas))
        if job.viewer_root:
            viewerdata.write_texture_aux(
                job.viewer_root,
                rel,
                compose(layout, [t.detail for t in row], (128, 128, 255)),
                compose(layout, [t.spec_raw for t in row]),
                compose(layout, [viewerdata.ridge_mask(t.detail) for t in row]),
            )
            look_sources.append(
                (
                    rel,
                    compose(layout, [t.raw for t in row]),
                    compose(layout, [t.matched for t in row]),
                    compose(layout, [t.occlusion for t in row], 255),
                    layout.offsets,
                    polygons,
                    [crossing_columns(t.baked.mapping) for t in row],
                )
            )
        events.append(
            {
                'type': 'texture',
                'model': model,
                'view': view,
                'file': PureWindowsPath(rel).name,
                'texture': rel,
                'width': int(layout.width),
                'height': int(layout.height),
                # Variation 1's part of the texture (x, y, width, height in texels).
                'tile': [*layout.offsets[0], *first.baked.rgba.shape[1::-1]],
                'variants': len(row),
            }
        )
        card_uv = to_atlas(first.card.texture_uv, layout.transforms[0])
        events.append(
            {
                'type': 'mesh',
                'model': model,
                'view': view,
                'file': PureWindowsPath(rel).name,
                'shape': first.card.shape,
                'vertices': len(first.card.texture_uv),
                'width': int(layout.width),
                'height': int(layout.height),
                'texture_uv': [[round(float(u), 6), round(float(v), 6)] for u, v in card_uv],
            }
        )
    for out in written:
        for suffix in ('',) + (() if visual.shared_specular else ('_s',)) + (('_n',) if visual.normal_maps else ()):
            q = out.with_name(out.stem + suffix + out.suffix)
            if not q.exists() or q.stat().st_size < 128:
                raise ValueError(f'Billboard texture not created: {q}')
    if job.viewer_root and i == 0:
        viewerdata.write_model(job.viewer_root, model, mesh, job.mat, job.staging_root, job.blade_brightness)
    recheck = (
        _recheck_compressed(checks, threshold, visual.build_atlas, not visual.shared_specular)[0]
        if _texconv.active()
        else None
    )
    # (after the BC7 check: the alpha saved is that of the texture as finally written)
    for rel, raw, matched, occlusion, offsets, polygons, crossings in look_sources:
        viewerdata.write_look_source(
            job.viewer_root,
            rel,
            raw,
            checks[0][1].rgba[..., 3],
            matched,
            occlusion,
            offsets,
            row[0].baked.rgba.shape[1::-1],
            polygons,
            job.blade_brightness,
            crossings,
            (job.calibration or {}).get('gain') if job.calibrated else None,
        )
    return {'row': layout_row, 'events': events, 'recheck': recheck}


def _assemble_model(job: _ModelJob, tiles: list[list[_Tile]], parts: list[dict]) -> tuple[ModelBake, list[dict]]:
    """The bake of a model from its views' _finish_view results (in view order)."""
    bake = _model_bake(job, tiles, [p['row'] for p in parts])
    if job.calibration is not None:
        bake = replace(bake, calibration=dict(job.calibration))
    if any(p['recheck'] is not None for p in parts):
        views = list(bake.views)
        for i, p in enumerate(parts):
            if p['recheck'] is not None:
                erased, cut = p['recheck']
                views[i] = replace(views[i], recheck_erased=erased, recheck_cut=cut)
        bake = replace(bake, views=tuple(views))
    return bake, [e for p in parts for e in p['events']]


def _finish_model(job: _ModelJob, tiles: list[list[_Tile]], rows: list | None = None) -> tuple[ModelBake, list[dict]]:
    """Write the textures of a model whose tiles are baked (``tiles[k][i]``: variation k,
    view i) and build its cards. Returns the bake and its 'texture' and 'mesh' events, in
    view order; the files they name are complete. ``rows``: _lay_out of these tiles, when
    already worked out. The views are written one after the other (with several workers each
    view is a task of its own).

    With texconv, a view's textures are compressed together (one texconv run per format).
    """
    parts = [
        _finish_view(job, [tiles[k][i] for k in range(len(tiles))], i, rows[i] if rows is not None else None)
        for i in range(len(job.views))
    ]
    return _assemble_model(job, tiles, parts)


def _bake_billboard_model(
    model: str,
    mesh: SourceMesh,
    mat: MaterialRecord,
    staging_root: str,
    runtime_root: str,
    quality: str,
    adaptive_geometry: bool,
    triangle_allowance: float,
    base_size: int,
    detail_strength: float = DEFAULT_DETAIL_STRENGTH,
    lod_grass_brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS,
    on_event=None,
    visual: VisualSettings | None = None,
    terrain: TerrainBrightness | None = None,
    viewer_root: str | None = None,
    blade_brightness: np.ndarray | None = None,
    *,
    renderer: str = 'cpu',
    blade_factor: float = 1.0,
    variants: int | None = None,
) -> ModelBake:
    """Render, size, bake and fit every view of one model and write its D/S textures.

    ``quality`` sets the views and the card planes: Low and Medium render the model's
    wider side once (drawn on one plane or on both arms of an X), High renders the Y
    and X views (one per arm), Ultra adds the two diagonal views of a second X.

    With ``visual.billboard_variants`` above 1, every view is rendered once per variant
    (the model turned by variants.variant_angles) and the renders share the view's
    texture as an atlas. Every variant gets its own card; the first is returned with
    all of them in ``variants``. The card shape of a view is chosen on the first variant.

    ``terrain`` (terrain.plan) adds its gain to the texture tint and goes on the card, so the
    proxies get the matching vertex colours.

    ``on_event`` (optional) receives a 'texture' and a 'mesh' event per view once the
    model's textures are on disk.

    ``blade_factor``: for Brightness reference Calibrated (_ModelJob).

    This is the bake of one model in one go, used with one worker. With several, the same
    two steps (_render_tile, _finish_model) run in worker processes (_bake_in_processes).
    """
    job = _ModelJob(
        model,
        mesh,
        mat,
        staging_root,
        runtime_root,
        quality,
        adaptive_geometry,
        triangle_allowance,
        base_size,
        detail_strength,
        lod_grass_brightness,
        visual or VisualSettings(),
        terrain,
        viewer_root,
        blade_brightness,
        renderer=renderer,
        blade_factor=float(blade_factor),
        variants=variants,
    )
    views = job.views
    meshes = job.meshes()
    tiles = [[None] * len(views) for _ in meshes]
    for i, view in enumerate(views):
        canvas = shape = None
        for k, vmesh in enumerate(meshes):
            tiles[k][i], canvas, shape = _render_tile(job, view, vmesh, job.raster(vmesh, view), canvas, shape)
    _calibrate_here(job, tiles)
    bake, events = _finish_model(job, tiles)
    if on_event:
        for event in events:
            on_event(event)
    return bake


@dataclass(slots=True)
class _Rendered:
    """A model's rendered tiles before they are written: ``tiles[k][i]`` for variation k (turned
    by ``angles[k]``) and view i, and each view's canvas and card shape (decided on its first
    variation). Two-stage bake with Build atlas."""

    angles: tuple[float, ...]
    tiles: list
    canvas: dict
    shape: dict

    def tile(self, angle: float, view: int):
        return self.tiles[self.angles.index(angle)][view] if angle in self.angles else None


def _render_all(job: _ModelJob, given: _Rendered | None = None) -> _Rendered:
    """Every tile of a model, those already in ``given`` (the same angles) taken from it."""
    try:
        return _render_given(job, given)
    except _SharedUnreadable:
        # (an earlier worldspace's first variation could not be read: rendered again)
        return _render_given(job, _own_part(given))


def _render_given(job: _ModelJob, given) -> _Rendered:
    views, meshes, angles = job.views, job.meshes(), job.angles
    tiles = [[None] * len(views) for _ in meshes]
    canvas, shape = dict(given.canvas) if given else {}, dict(given.shape) if given else {}
    for i, view in enumerate(views):
        for k, vmesh in enumerate(meshes):
            old = given.tile(angles[k], i) if given else None
            if old is not None:
                tiles[k][i] = old
                continue
            tiles[k][i], c, sh = _render_tile(job, view, vmesh, job.raster(vmesh, view), canvas.get(i), shape.get(i))
            if k == 0:
                canvas[i], shape[i] = c, sh
    return _Rendered(angles, tiles, canvas, shape)


class _Given:
    """Tiles already rendered, by angle, from more than one place (this bake's and an earlier
    worldspace's, _SharedRenders): what _render_all and _bake_in_processes take of a _Rendered."""

    def __init__(self, *sources):
        self.sources = sources

    @property
    def canvas(self) -> dict:
        return self.sources[0].canvas

    @property
    def shape(self) -> dict:
        return self.sources[0].shape

    def tile(self, angle: float, view: int):
        for src in self.sources:
            t = src.tile(angle, view)
            if t is not None:
                return t
        return None

    @staticmethod
    def of(*sources):
        """The sources given (None: none of them), as one."""
        live = [x for x in sources if x is not None]
        return None if not live else live[0] if len(live) == 1 else _Given(*live)


SHARED_RENDERS_DIR = '_shared_renders'  # in the staging folder: renders kept for later worldspaces


@dataclass(slots=True)
class _SharedEntry:
    """A model's renders kept by _SharedRenders: what they were made with, each view's canvas and
    card shape, a file per variation (angle -> (file, worldspace index)) and the calibration's
    views (file, worldspace index)."""

    terrain: TerrainBrightness | None
    canvas: dict
    shape: dict
    rows: dict = field(default_factory=dict)
    measured: tuple | None = None


class _SharedUnreadable(Exception):
    """An earlier worldspace's first variation of a model could not be read (_Stored)."""


def _own_part(given):
    """``given`` without an earlier worldspace's renders (_Stored): what the model is rendered
    again from when they cannot be read."""
    if isinstance(given, _Stored):
        return None
    if isinstance(given, _Given):
        return _Given.of(*(x for x in given.sources if not isinstance(x, _Stored)))
    return given


class _Stored:
    """An earlier worldspace's renders of a model (_SharedRenders), read from the staging folder
    a variation at a time, as they are asked for (a _Rendered to _render_all and
    _bake_in_processes)."""

    def __init__(self, share: _SharedRenders, model: str, entry: _SharedEntry, before: int):
        self.share, self.model = share, model
        self.canvas, self.shape = entry.canvas, entry.shape
        # (only what the worldspaces before this one wrote: this one's own are in its bake)
        self.files = {a: f for a, (f, w) in entry.rows.items() if w < before}
        self.rows: dict = {}

    def tile(self, angle: float, view: int):
        if angle not in self.files:
            return None
        row = self.rows.get(angle)
        if row is None:
            row = self.share.read(self.files[angle])
            if row is None:
                if angle == 0.0:
                    # (the first variation decides each view's canvas and card shape: the model is
                    # rendered again from it, not from another's canvas and shape, _own_part)
                    raise _SharedUnreadable(self.model)
                del self.files[angle]
                return None
            self.rows[angle] = row
        self.share.took(self.model)
        return row[view]


class _SharedRenders:
    """A build of several worldspaces renders each grass model once.

    A model's billboard renders (its tiles: every view of every variation) do not depend on the
    worldspace, only on the build's settings and, with Terrain shading, the model's terrain
    shading, which comes from the worldspace's grass cache. So the renders a worldspace's bake
    makes of a model that a later worldspace also bakes, with the same terrain shading, are kept
    in the staging folder (SHARED_RENDERS_DIR, written on a thread of their own, a file per
    variation) and the later bakes take them by angle and render only the variations they lack.
    The same for the brightness calibration's views (calibration.measure, drawn from the first
    variation's tiles): the later worldspace works out the gain again from them, with the blade
    brightness of its own grass cache. Everything else is each worldspace's own as before (the
    variant plan, the textures, the atlas), so its files are those it would make rendering again.

    ``plans``: per worldspace in build order, {model: its terrain shading (None: none)} of the
    models its bake renders."""

    def __init__(self, folder, plans: list[dict]):
        self.folder = Path(folder)
        self.plans = plans
        self.index = 0
        self.entries: dict[str, _SharedEntry] = {}
        self._writer = None
        self._written: list = []  # (future, model, angle or None for the calibration's views)
        self._serial = itertools.count()
        self.failed = 0  # files that could not be written or read (rendered again)
        self.bytes = 0
        self.reused: dict[str, int] = {}  # this worldspace: model -> tiles taken
        self.reused_views = 0  # this worldspace: calibrations from views kept

    @classmethod
    def plan(cls, folder, staged: StagedAssets, worlds: list[str], look: VisualSettings):
        """For the worldspaces ``worlds`` (in build order) of ``staged``; None when no model is in
        more than one of them."""
        plans = []
        for w in worlds:
            view = _world_view(staged, w)
            plans.append({m: _terrain_for(m, v, view, look) for m, v in view.meshes.items() if not bypass_model(m)})
        seen: set = set()
        shared = False
        for p in plans:
            shared = shared or bool(seen & set(p))
            seen |= set(p)
        return cls(folder, plans) if shared else None

    def _later(self, model: str, terrain, start: int) -> bool:
        return any(model in p and p[model] == terrain for p in self.plans[start:])

    def wants(self, job: _ModelJob) -> bool:
        """Whether a worldspace after this one renders ``job``'s model as ``job`` does."""
        return self._later(job.model, job.terrain, self.index + 1)

    def begin(self, index: int) -> None:
        """Worldspace ``index``'s bake starts: what the ones before it kept is all written, and
        what no worldspace from this one on needs is removed."""
        self._join()
        self.index = index
        self.reused, self.reused_views = {}, 0
        for model in [m for m, e in self.entries.items() if not self._later(m, e.terrain, index)]:
            self._remove(self.entries.pop(model))

    def rendered(self, job: _ModelJob):
        """The earlier worldspaces' renders of ``job``'s model (a _Rendered to take tiles from by
        angle), or None."""
        e = self.entries.get(job.model)
        # (the first variation, which decided each view's canvas and card shape, is always there)
        if e is None or e.terrain != job.terrain or 0.0 not in e.rows or e.rows[0.0][1] >= self.index:
            return None
        return _Stored(self, job.model, e, self.index)

    def measured(self, job: _ModelJob):
        """The calibration's views an earlier worldspace drew of ``job``'s model, or None."""
        e = self.entries.get(job.model)
        if e is None or e.terrain != job.terrain or e.measured is None or e.measured[1] >= self.index:
            return None
        got = self.read(e.measured[0])
        if got is None:
            e.measured = None
        else:
            self.reused_views += 1
        return got

    def keep(self, job: _ModelJob, r: _Rendered) -> None:
        """A model's tiles, rendered or taken (``r``): the variations not kept yet are written
        for the worldspaces after this one that render the model as ``job`` does."""
        if not self.wants(job):
            return
        e = self.entries.get(job.model)
        if e is not None and e.terrain != job.terrain:
            self._remove(self.entries.pop(job.model))
            e = None
        if e is None:
            e = self.entries[job.model] = _SharedEntry(job.terrain, dict(r.canvas), dict(r.shape))
        for k, angle in enumerate(r.angles):
            row = r.tiles[k]
            if angle in e.rows or any(t is None for t in row):
                continue
            e.rows[angle] = (self._write(list(row), job.model, angle), self.index)

    def keep_measured(self, job: _ModelJob, measured) -> None:
        """The calibration's views of a model, for the worldspaces after this one."""
        e = self.entries.get(job.model)
        if e is None or e.measured is not None or e.terrain != job.terrain or not self.wants(job):
            return
        e.measured = (self._write(measured, job.model, None), self.index)

    def took(self, model: str) -> None:
        self.reused[model] = self.reused.get(model, 0) + 1

    def text(self) -> str:
        """The log line of what this worldspace took from the ones before it ('' for nothing)."""
        if not self.reused:
            return ''
        n = sum(self.reused.values())
        line = (
            f'Reused {n:,} billboard render{"s" if n != 1 else ""} of {len(self.reused):,} grass '
            f'type{"s" if len(self.reused) != 1 else ""} from the worldspaces before'
        )
        if self.reused_views:
            line += f' (and the brightness calibration views of {self.reused_views:,})'
        return line

    def read(self, path: Path):
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError) as e:
            self.failed += 1
            print(f'WARNING: shared billboard render not read ({type(e).__name__}: {e}); rendered again', flush=True)
            return None

    def _write(self, obj, model: str, angle) -> Path:
        if self._writer is None:
            self.folder.mkdir(parents=True, exist_ok=True)
            self._writer = ThreadPoolExecutor(1, thread_name_prefix='shared-renders')
        path = self.folder / f'{next(self._serial):06d}.pkl'

        def write():
            tmp = path.with_suffix('.tmp')
            with open(tmp, 'wb') as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            return path.stat().st_size

        self._written.append((self._writer.submit(write), model, angle))
        return path

    def flush(self) -> None:
        """Wait for the files being written: the tiles kept are on disk as they were rendered
        before they are written as textures in this process (one worker)."""
        self._join()

    def _join(self) -> None:
        """Wait for the files being written; one that could not be is left out (rendered again)."""
        for fut, model, angle in self._written:
            try:
                self.bytes += fut.result()
            except Exception as e:
                self.failed += 1
                print(f'WARNING: shared billboard render not kept ({type(e).__name__}: {e})', flush=True)
                e_ = self.entries.get(model)
                if e_ is not None:
                    if angle is None:
                        e_.measured = None
                    else:
                        e_.rows.pop(angle, None)
        self._written = []

    def _remove(self, e: _SharedEntry) -> None:
        for f, _w in list(e.rows.values()) + ([e.measured] if e.measured else []):
            try:
                Path(f).unlink()
            except OSError:
                pass

    def close(self) -> None:
        """The build is done with them (or stopped): the files are removed."""
        try:
            self._join()
        finally:
            if self._writer is not None:
                self._writer.shutdown(wait=True)
                self._writer = None
            self.entries.clear()
            shutil.rmtree(self.folder, ignore_errors=True)


def _select(r: _Rendered, angles: tuple[float, ...]) -> list:
    """The tiles of ``angles`` (all rendered), in that order: tiles[k][i]."""
    return [[r.tile(a, i) for i in range(len(r.tiles[0]))] for a in angles]


def row_fill(count: int) -> int:
    """Billboard variants a texture of its own holds for the width ``count`` takes: its row is as
    wide as the next power of two (3 -> 4, 5 to 7 -> 8)."""
    return 1 << (max(1, int(count)) - 1).bit_length()


def _nearest(angles: tuple[float, ...], angle: float) -> int:
    return min(range(len(angles)), key=lambda k: (abs(angles[k] - angle), k))


class _RowPlanner:
    """The textures of models as packing.Row, at any count of variations, from their renders
    (_Rendered: ``tiles[k][i]``, variation k, view i). A variation not rendered yet is taken to be
    like the rendered one nearest its angle. ``keys(model)``: each view's texture."""

    def __init__(self, threshold: int, keys):
        self.threshold = int(threshold)
        self.keys = keys
        self._tiles: dict = {}  # id(_Tile) -> (_Tile, packing.Tile)
        self._rows: dict = {}  # (model, count) -> (_Rendered, rows)

    def _tile(self, t) -> packing.Tile:
        got = self._tiles.get(id(t))
        if got is None or got[0] is not t:
            h, w = t.baked.rgba.shape[:2]
            uv = np.asarray(t.card.texture_uv, np.float64).reshape(-1, 2) * (w, h)
            got = self._tiles[id(t)] = (t, packing.tile_of(t.baked.rgba[..., 3] >= self.threshold, [uv]))
        return got[1]

    def rows(self, model: str, r: _Rendered, count: int) -> list[packing.Row]:
        got = self._rows.get((model, count))
        if got is not None and got[0] is r:
            return got[1]
        views = len(r.tiles[0])
        picked = [
            r.tiles[r.angles.index(a) if a in r.angles else _nearest(r.angles, a)] for a in variant_angles(count, views)
        ]
        out = []
        for i, key in enumerate(self.keys(model)):
            row = [picked[k][i] for k in range(len(picked))]
            _layout, order, _borrowed = plan_row(
                [t.alpha for t in row], [t.card.texture_uv for t in row], threshold=self.threshold, pad=False
            )
            h, w = row[0].baked.rgba.shape[:2]
            out.append(packing.Row(key, w, h, tuple(self._tile(row[k]) for k in order)))
        self._rows[(model, count)] = (r, out)
        return out

    def all(self, rendered: dict, counts: dict) -> list[packing.Row]:
        return [row for m in counts for row in self.rows(m, rendered[m], counts[m])]


def _shapes(area: int, max_side: int = ATLAS_MAX_SIDE) -> list[tuple[int, int]]:
    """The power-of-two atlas sizes of ``area`` texels, at most 4 to 1, the squarest first."""
    sides = [2**k for k in range(4, int(np.log2(max_side)) + 1)]
    got = [(W, area // W) for W in sides if area % W == 0 and area // W in sides]
    got = [(W, H) for W, H in got if max(W, H) <= 4 * min(W, H)]
    return sorted(got, key=lambda s: (max(s) / min(s), -s[0]))


def plan_variant_counts(
    rendered: dict, look: VisualSettings, priority: list[str], keys
) -> tuple[dict[str, int], bool, dict]:
    """Billboard variants per model and whether the textures go into the atlas unpadded.

    ``rendered``: model -> _Rendered with the minimum (Minimum billboard variants) rendered;
    ``keys(model)``: each of its views' texture. Every model gets the minimum, and more while the
    atlas stays the size the minimum needs (variants.distribute_variants: evenly, then in
    ``priority`` order, most placed first). Its every shape is tried and the one that holds the
    most variations kept. The rows are laid out by packing.py from the renders (_RowPlanner).
    When the minimum would need an atlas larger than ATLAS_MAX_SIDE, the build keeps separate
    textures, each as wide as the next power of two, and every model fills its rows (row_fill).
    Returns the counts, the padding and what was planned (for the log and summary)."""
    models = [m for m in priority if m in rendered]
    base = look.variant_count
    info = {'minimum': base}
    planner = _RowPlanner(look.alpha_threshold, keys)
    start = {m: base for m in models}
    first = packing.smallest(planner.all(rendered, start)) if models else None
    if first is None:
        return {m: row_fill(base) for m in models}, True, {**info, 'atlas': None}
    best = None
    memo: dict = {}  # (packing.layout's, for the trials)
    for W, H in _shapes(first.width * first.height):
        if packing.layout(planner.all(rendered, start), W, H, memo) is None:
            continue

        def fits(counts, W=W, H=H):
            rows = planner.all(rendered, counts)
            if sum(r.w * r.h * len(r.tiles) for r in rows) > W * H:
                return False
            return packing.layout(rows, W, H, memo) is not None

        got = distribute_variants(models, fits, base=base)
        if best is None or sum(got.values()) > sum(best[0].values()):
            best = (got, (W, H))
    counts, size = best
    return counts, False, {**info, 'atlas': list(size)}


# Rounds of variations rendered after the plan where the finished cards left room
# (_fit_planned_atlas).
GIVE_BACK_ROUNDS = 3


def _fit_planned_atlas(
    plan: dict, priority: list[str], rendered: dict, counts: dict, keys, threshold: int, render_more=None
) -> tuple[dict, int, int, packing.Layout | None]:
    """The variant counts fitted to the planned atlas with the variations as rendered.

    The plan took the variations it had not rendered yet to be like their neighbours. When the
    rows of the renders do not fit, the model with most variations (the least placed of those)
    drops its last one, until they fit. Where they leave room, the variations that would still fit
    are rendered (``render_more({model: count})``, which puts them in ``rendered``) and the
    counts fitted again, for at most GIVE_BACK_ROUNDS rounds. Returns the counts, the variations
    dropped and those added, and the layout (packing.Layout, None when even the minimum does not
    fit, which the atlas then finds out itself)."""
    W, H = plan['atlas']
    base = int(plan.get('minimum', 1))
    planner = _RowPlanner(threshold, keys)
    counts = {m: counts[m] for m in priority if m in rendered}
    memo: dict = {}  # (packing.layout's, for the trials)

    def layout(c):
        return packing.layout(planner.all(rendered, c), W, H, memo)

    dropped = added = 0
    made = None
    for round_ in range(GIVE_BACK_ROUNDS + 1):
        counts = {m: counts[m] for m in counts if m in rendered}
        made = layout(counts)
        while made is None:
            live = [m for m in counts if counts[m] > base]
            if not live:
                return counts, dropped, added, None
            m = max(live, key=lambda x: (counts[x], priority.index(x)))
            counts[m] -= 1
            dropped += 1
            made = layout(counts)
        if render_more is None or round_ == GIVE_BACK_ROUNDS:
            break
        more = distribute_variants(list(counts), lambda c: layout(c) is not None, start=counts)
        wanted = {m: n for m, n in more.items() if n > counts[m]}
        if not wanted:
            break
        render_more(wanted)
        for m, n in wanted.items():
            if m in rendered:
                added += n - counts[m]
                counts[m] = n
    return counts, dropped, added, made


_STAGING_PARTS = (
    ('xedit_load_order', 'xEdit loading the plugins'),
    ('generation_plugins', 'reading plugins for generation'),
    ('generation_meshes', 'grass meshes'),
    ('generation', 'generating the cache'),
    ('cull_plugins_alongside', 'reading plugins for culling alongside'),
    ('cull_archive_index', 'indexing the archives alongside'),
    ('cull_xedit_meshes_alongside', 'collision meshes alongside'),
    ('cull_plugins', 'plugins for culling'),
    ('cull_xedit_meshes', 'xEdit copying collision meshes'),
    ('cull', 'culling'),
    ('cull_waiting_for_meshes', 'of it waiting for collision meshes'),
    ('assets', 'staging the grass assets'),
)
# the parts of staging the grass assets, to a tenth of a second
_ASSETS_PARTS = (
    ('assets_pool_close', "the generation's and culling's workers ending"),
    ('assets_inventory', 'the cache inventory'),
    ('assets_mesh_copy', 'copying the meshes'),
    ('assets_mesh_read', 'reading them'),
    ('assets_bake_start', 'starting LOD density and the bake workers'),
    ('assets_materials', 'materials'),
    ('assets_textures', 'textures'),
    ('assets_lod_settings', "the worldspaces' LOD settings"),
)
# staging's time in none of its parts, to a tenth of a second
_REST_PARTS = (
    ('start', 'before the load order'),
    ('generation_rest', 'generation'),
    ('cull_rest', 'culling'),
    ('assets_rest', 'assets'),
)
_TIMING_PARTS = (
    ('renders', 'renders and textures'),
    ('first_renders', 'first renders'),
    ('variations_waiting', 'more variations while LOD density ran'),
    ('waiting_for_lod_density', 'waiting for LOD density'),
    ('more_variations', 'more variations'),
    ('variant_fit', 'fitting the variations'),
    ('textures', 'textures'),
    ('workers_exit', 'the workers ending'),
    ('atlas', 'atlas'),
)
_ATLAS_PARTS = (
    ('atlas_load', 'reading the textures'),
    ('atlas_mips', 'mip levels'),
    ('atlas_compress', 'compression'),
    ('atlas_check', 'BC7 check'),
    ('atlas_normal_after', 'the normal map after it'),
)


def timings_text(t: dict) -> str:
    """The log line of a build's times (BuildSummary.timings)."""

    def sec(v):
        return f'{float(v):.0f} s'

    def items(prefix, table):
        return [f'{name} {sec(t[prefix + key])}' for key, name in table if prefix + key in t]

    parts = []
    if 'staging' in t:
        inner = items('staging_', _STAGING_PARTS)
        sub = [f"{name} {float(t['staging_' + key]):.1f} s" for key, name in _ASSETS_PARTS if 'staging_' + key in t]
        at = next((i for i, x in enumerate(inner) if x.startswith('staging the grass assets ')), None)
        if sub and at is not None:
            inner[at] += f" ({', '.join(sub)})"
        rest = [f"{name} {float(t['staging_' + key]):.1f} s" for key, name in _REST_PARTS if 'staging_' + key in t]
        parts.append(
            f"staging {sec(t['staging'])}"
            + (f" [{', '.join(inner)}]" if inner else '')
            + (f" (not in those: {', '.join(rest)})" if rest else '')
        )
    if 'billboards' in t:
        inner = items('billboards_', _TIMING_PARTS)
        sub = items('billboards_', _ATLAS_PARTS)
        if sub:
            at = next((i for i, x in enumerate(inner) if x.startswith('atlas ')), None)
            if at is None:
                inner.append('atlas')
                at = len(inner) - 1
            inner[at] += f" ({', '.join(sub)})"
        parts.append(f"billboards {sec(t['billboards'])}" + (f" [{', '.join(inner)}]" if inner else ''))
        for kind, name in (
            ('render', 'renders'),
            ('calibrate', 'brightness calibrations'),
            ('finish', 'texture writes'),
        ):
            n = t.get(f'billboards_{kind}_tasks')
            if n:
                mean = t.get(f'billboards_{kind}_task_seconds', 0.0) / n
                longest = t.get(f'billboards_{kind}_task_longest', 0.0)
                line = f'{name}: {n:.0f} of {mean:.1f} s on average, the longest {longest:.1f} s'
                raster = t.get(f'billboards_{kind}_raster_task_seconds')
                if raster is not None:
                    line += f' ({raster / n:.1f} s of it the render itself)'
                work = t.get(f'billboards_{kind}_work_seconds')
                if work is not None:
                    # the rest is handing the task to the worker and its result back
                    line += f', {work / n:.1f} s in the worker'
                parts.append(line)
    if 'lod_density' in t:
        when = 'started ahead of the renders' if t.get('lod_density_early') else 'alongside the first renders'
        write = f" (then {sec(t['lod_density_write'])} writing its cache)" if t.get('lod_density_write') else ''
        parts.append(f"LOD density {sec(t['lod_density'])} {when}{write}")
    if 'proxies' in t:
        with_atlas = t.get('proxies_alongside_atlas')
        parts.append(
            f"proxies {sec(t['proxies'])}" + (f' ({sec(with_atlas)} of it alongside the atlas)' if with_atlas else '')
        )
    if 'cache_listings' in t:
        # (on every thread)
        parts.append(
            f"cache folder listings {float(t['cache_listings']):.1f} s ({t.get('cache_listing_calls', 0):.0f})"
        )
    if 'total' in t:
        parts.append(f"total {sec(t['total'])}")
    return 'Times: ' + '; '.join(parts)


def calibration_lines(entries: list[dict], brightness: float) -> list[str]:
    """Log lines of Brightness reference Calibrated: every grass type's texture brightness (as a
    share of its source colour, with Brightness applied) and the blade brightness factor. None
    without Calibrated."""
    rows = [e for e in entries if e.get('calibration')]
    if not rows:
        return []
    out = [f'Calibrated brightness ({len(rows)} grass types, Brightness {brightness:g} %):']
    for e in rows:
        c = e['calibration']
        pct = float(c.get('percent_of_source', 100.0)) * brightness / 100.0
        name = (e.get('worldspace') + ' ' if e.get('worldspace') else '') + e['model']
        note = f" ({c['note']})" if c.get('note') else ''
        out.append(
            f"  {name}: {pct:.0f} % of the source colour, blade factor {float(c.get('blade_factor', 1.0)):.2f}{note}"
        )
    return out


def variant_plan_text(plan: dict) -> str:
    """The log line of the billboard variants."""
    counts = plan.get('counts') or {}
    by = {}
    for n in counts.values():
        by[n] = by.get(n, 0) + 1
    parts = ', '.join(f'{n} for {k} grass type' + ('s' if k > 1 else '') for n, k in sorted(by.items(), reverse=True))
    least = plan.get('minimum', 1)
    if not plan.get('atlas'):
        return f'Billboard variants: {parts} (at least {least} each; separate textures, each filled to its width)'
    w, h = plan['atlas']
    text = f'Billboard variants: {parts} (at least {least} each, filling the {w} x {h} atlas the minimum needs)'
    if plan.get('dropped'):
        text += f"; {plan['dropped']} dropped again where the finished cards needed more room"
    if plan.get('added'):
        text += f"; {plan['added']} more where the finished cards left room"
    waited = plan.get('while_waiting')
    if waited:
        text += (
            f"; rendered while LOD density ran: {waited['right']} of {len(waited['guessed'])} as planned"
            f" ({waited['unused']} renders left out, {waited['missing']} made after)"
        )
    return text


def _recheck_totals(bakes: dict, atlas_info: dict | None) -> dict:
    """What the BC7 check did in a build (see _recheck_compressed), for the summary and the log.

    The models' own textures and, with Build atlas, the atlas are counted apart: with an
    atlas the game draws only the atlas, so only its ``still_cut`` matters in game."""
    views = [v for b in bakes.values() for v in b.views]
    atlas = bool(atlas_info and atlas_info.get('built'))
    return {
        'textures_checked': len(views),
        'textures_compressed_again': sum(1 for v in views if v.recheck_erased),
        'texels_erased': sum(v.recheck_erased for v in views),
        'texels_still_cut': sum(v.recheck_cut for v in views),
        'atlas_checked': atlas,
        'atlas_texels_erased': int(atlas_info.get('recheck_erased', 0)) if atlas else 0,
        'atlas_texels_still_cut': int(atlas_info.get('recheck_cut', 0)) if atlas else 0,
        'message': _recheck_report(bakes, atlas_info),
    }


def _recheck_report(bakes: dict, atlas_info: dict | None) -> str:
    """One line on what the BC7 check did (see _recheck_compressed)."""
    views = [v for b in bakes.values() for v in b.views]
    erased = sum(v.recheck_erased for v in views)
    touched = sum(1 for v in views if v.recheck_erased)
    cut = sum(v.recheck_cut for v in views)
    if atlas_info and atlas_info.get('built'):
        erased += atlas_info.get('recheck_erased', 0)
        cut = atlas_info.get('recheck_cut', 0)  # the atlas is what the game draws
    checked = f'{len(views)} textures' + (' and the atlas' if atlas_info and atlas_info.get('built') else '')
    if not erased and not cut:
        return f'BC7 check: {checked} read back, every card clears its compressed texture'
    text = f'BC7 check: {checked} read back; '
    if erased:
        text += f'erased {erased} texels that compression brought back outside their cards'
        text += f' ({touched} textures compressed again)' if touched else ''
    if cut:
        text += ('; ' if erased else '') + f'{cut} texels are still cut by a card edge'
    return text


def _remove_model_textures(runtime_root: Path, model: str) -> None:
    """Delete every billboard texture of one model (after its bake failed part-way)."""
    for view in (None,) + VIEW_KEYS:
        out = Path(runtime_root) / Path(*runtime_texture_path(model, view).split('\\'))
        for q in (out, out.with_name(out.stem + '_n' + out.suffix), out.with_name(out.stem + '_s' + out.suffix)):
            try:
                q.unlink()
            except FileNotFoundError:
                pass


def _estimate_model_bytes(
    model: str, staged: StagedAssets, staging_root, quality: str, base_size: int, divisor: int = 1
) -> int:
    """Peak memory estimate for baking one model: its largest view raster plus its source texture."""
    mesh = staged.meshes[model]
    try:
        mat = _material_for_mesh(mesh, staged)
        sizes = [
            _raster_size(mesh, mat, str(staging_root), view, base_size, divisor)
            for view in quality_views(quality, default_view(mesh))
        ]
        raster = max(x[0] for x in sizes)
        texels = max(x[1] * x[2] for x in sizes)
    except Exception:
        # The bake itself will report the problem; plan for the largest raster.
        raster = ANALYSIS_RENDER_MAX // divisor
        texels = 0
    return estimate_billboard_bytes(raster, texels)


def _terrain_for(model: str, mesh, staged: StagedAssets, look: VisualSettings) -> TerrainBrightness | None:
    """Terrain shading of one model: only with shader vertex colours (see terrain.py)."""
    if not getattr(mesh, 'shader_vertex_colors', False):
        return None
    return terrain_plan(getattr(staged, 'brightness', {}).get(model), look.terrain_brightness)


def _blade_brightness(model: str, mesh, staged: StagedAssets):
    """The model's blade brightness histogram, when Terrain shading can apply to it."""
    if not getattr(mesh, 'shader_vertex_colors', False):
        return None
    return getattr(staged, 'brightness', {}).get(model)


def _init_bake_worker(texconv_path: str | None, texconv_quality: str, rust_mode: str | None = None) -> None:
    _texconv.configure(texconv_path, texconv_quality)
    if rust_mode:
        # the Rust code setting, for the parts of a render that have Rust code
        from . import rust

        rust.configure(rust_mode)
    _texconv.set_threads(1)
    # One step below normal: LOD density runs in the main process alongside the first
    # renders, and the renders have every core; this way it gets its share first and is not
    # what the variant plan waits for. The renders still take every core left.
    lower_process_priority()


def _bake_executor(workers: int):
    """Worker processes for the billboard bake. Rendering is Python and numpy on small
    arrays, so threads would mostly wait for each other; processes use every core."""
    from . import rust

    return ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_bake_worker,
        initargs=(*_texconv.state(), rust.setting()),
        mp_context=mp.get_context('spawn'),
    )


class _WorkerSet:
    """The bake's worker processes, each a pool of its own, so a task can be given to
    one of them: a worker that rendered a model keeps its source textures on the GPU (and its
    AO depths and decoded textures in memory), and its next renders of that model need none
    of them again. With one shared pool any worker took the next task, so every model's
    textures were sent to most workers (732 texture sends for 81 textures).

    ``submit_to(w, fn, ...)`` gives a task to worker ``w``; ``submit(fn, ...)`` to the one with
    the fewest (the bake keeps its own count of whose tasks are in flight)."""

    def __init__(self, workers: int):
        self.pools = []
        try:
            for _ in range(max(1, int(workers))):
                self.pools.append(_bake_executor(1))
        except BaseException:
            self.shutdown(wait=False, cancel_futures=True)
            raise
        self.tasks = [0] * len(self.pools)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.pools)

    def submit_to(self, w: int, fn, *args):
        with self._lock:
            self.tasks[w] += 1
        try:
            fut = self.pools[w].submit(fn, *args)
        except BaseException:
            with self._lock:
                self.tasks[w] -= 1
            raise

        def done(_f, w=w):
            with self._lock:
                self.tasks[w] -= 1

        fut.add_done_callback(done)
        return fut

    def submit(self, fn, *args):
        with self._lock:
            w = min(range(len(self.tasks)), key=lambda i: (self.tasks[i], i))
        return self.submit_to(w, fn, *args)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        # the workers are waited for side by side: one after the other, each
        # process's exit (its GPU device let go too) came to about 2 s for 14 workers, between
        # the bake's last textures and the atlas
        if not wait or len(self.pools) < 2:
            for pool in self.pools:
                pool.shutdown(wait=wait, cancel_futures=cancel_futures)
            return
        with ThreadPoolExecutor(len(self.pools), thread_name_prefix='bake-exit') as ex:
            for f in [ex.submit(p.shutdown, wait=True, cancel_futures=cancel_futures) for p in self.pools]:
                f.result()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown(wait=True)
        return False


def _warm_bake_worker(renderer: str) -> int:
    """An early bake worker's first task: the GPU device and its pipelines (a worker's first
    render made them before), and the modules the tasks run."""
    from . import rust

    rust.load()
    if str(renderer).lower() == 'gpu':
        from . import gpu_render

        gpu_render.available()
    return os.getpid()


class _EarlyBakePool:
    """The bake's worker processes, started while the grass assets are staged: a
    worker's start (a fresh Python, numpy, this package) and, with Renderer GPU, its device
    then happen before the first renders instead of in them. Started with as many workers as
    the bake's Auto would choose with RAM to spare (or the count asked for); the bake takes
    them when it chooses that many (``take``), and starts its own otherwise."""

    def __init__(self):
        self.workers = 0
        self._pool = None
        self._lock = threading.Lock()
        self._starting: threading.Thread | None = None
        self.asked = False  # (start_beside called)

    def start_beside(self, workers, renderer: str) -> None:
        """``start`` on a thread of its own (a process start each, on staging's path
        before); ``take`` and ``close`` wait for it."""
        self.asked = True
        self._starting = threading.Thread(
            target=self.start, args=(workers, renderer), name='bake-workers-start', daemon=True
        )
        self._starting.start()

    def start(self, workers, renderer: str) -> None:
        from .workers import billboard_cpu_limit

        cpu = os.cpu_count() or 1
        req = str(workers).strip().lower()
        n = billboard_cpu_limit(cpu) if req in ('', 'auto') else min(cpu, max(1, int(workers)))
        if n <= 1:
            return
        with self._lock:
            if self._pool is not None:
                return
            try:
                self._pool = _WorkerSet(n)
                for w in range(n):
                    self._pool.submit_to(w, _warm_bake_worker, renderer)
                self.workers = n
            except Exception as e:  # (the bake starts its own)
                print(f'[billboards] workers not started early ({type(e).__name__}: {e})', flush=True)
                self._pool = None

    def take(self, n: int):
        """The pool when it has ``n`` workers (the caller shuts it down), else None (shut down)."""
        starting, self._starting = self._starting, None
        if starting is not None:
            starting.join()
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None and n == self.workers:
            return pool
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        return None

    def close(self) -> None:
        self.take(-1)


class _SharedBakePool:
    """The bake's workers kept from one worldspace's bake to the next (run_full_build with
    several): each bake ``take``s them as from _EarlyBakePool (the first gets the early
    ones), but leaves them running, so the next starts no processes and, with Renderer GPU,
    sets up no devices. A bake that asks for another count gets a new set. ``close`` ends it."""

    def __init__(self, first: _EarlyBakePool):
        self._first = first
        self._pool = None
        self.workers = 0

    def take(self, n: int):
        if n <= 1:
            return None
        if self._pool is not None and n != self.workers:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        if self._pool is None:
            self._pool = self._first.take(n) or _WorkerSet(n)
            self.workers = n
        return _KeptPool(self._pool)

    def close(self) -> None:
        self._first.close()
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


class _KeptPool(_WorkerSet):
    """A _WorkerSet that the ``with`` of a bake leaves running (_SharedBakePool): the same set,
    its attributes (workers, task counts, lock) shared, so the bake gives its tasks to chosen
    workers (_Affinity) and works out gains early (_SpareCalibrations) as with a set of its own."""

    def __init__(self, pool: _WorkerSet):
        self.__dict__ = pool.__dict__

    def __exit__(self, *exc):
        return False


def _worker_world(job) -> None:
    """A worker writes the files of the job's worldspace (a pool can serve several)."""
    world = getattr(job, 'world', '')
    if world and world != naming.world_id():
        naming.use_world(world)


def _finish_task(*args):
    """``_finish_view`` as a worker's task: the result carries what the Rust code did there
    (the texture writes' mip chains and block reuse were left in the worker before)."""
    from . import rust

    start = time.time()
    _worker_world(args[0])
    out = _finish_view(*args)
    out['rust'] = rust.take()
    out['span'] = (start, time.time())
    return out


def _calibrate_model(job: _ModelJob, row0: list[_Tile], views: dict | None = None) -> dict:
    """Brightness reference Calibrated: the grass type's gain (calibration.py) from its first
    variation's tiles (``row0[i]``: view i), made at Brightness 100 % of the source colour.
    ``views``: see _calibrated_gain.

    A grass type that cannot be calibrated keeps its source colour (gain 1; its ``note`` says
    why, in the log and billboard_analysis.json) rather than leaving the build."""
    try:
        return _calibrated_gain(job, row0, views)
    except Exception as e:
        return {
            'gain': 1.0,
            'percent_of_source': 100.0,
            'blade_factor': round(float(job.blade_factor), 4),
            'cover_full': 0.0,
            'cover_lod': 0.0,
            'seconds': 0.0,
            'note': f'not calibrated ({type(e).__name__}: {e}); the source colour',
        }


def _calibrated_gain(job: _ModelJob, row0: list[_Tile], views: dict | None = None) -> dict:
    """_calibrate_model's work. The LOD of one placement is the card the build makes from these
    tiles (its planes and frames, as the proxies get them), each plane with its view's texture
    and normal map.

    ``views`` (a build of several worldspaces, _SharedRenders): {'measured': the calibration's
    views (calibration.measure)} when an earlier worldspace drew them from the same tiles; only
    the gain is then worked out, with this worldspace's blade brightness. Else they are drawn
    and, when ``views`` is a dict, put there."""
    # (with Terrain shading the cards' vertex colours, their mean ^ 2.2, on the texture's gain)
    lod_blade = float(job.terrain.mean_factor) if job.terrain is not None else 1.0
    measured = (views or {}).get('measured')
    if measured is None:
        measured = _calibration_views(job, row0)
        if views is not None:
            views['measured'] = measured
    # (LOD density is a performance setting: the brightness does not follow it)
    return _calibration.solve(measured, job.blade_factor, lod_blade).to_dict()


def _calibration_views(job: _ModelJob, row0: list[_Tile]):
    """The views the gain is found from (calibration.measure), without the blade brightness."""
    visual = job.visual
    one = replace(job, variants=1)
    rows = [plan_row([t.alpha], [t.card.texture_uv], threshold=visual.alpha_threshold, pad=False) for t in row0]
    card = _model_bake(one, [list(row0)], rows).card
    inst = np.zeros((1, 14), np.float32)
    inst[0, 0:2] = REFERENCE_ANCHOR_OFFSET
    inst[0, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    group = GrassGroup(job.model, 0, 0.0, False, True, False, inst)
    by_view = {v.lower(): t for v, t in zip(job.views, row0)}
    planes = []
    for plane in _card_planes(card):
        pos, uv, n, t, b, tri = _cards_for_instances(
            group, inst, card, plane.key, visual.lean_deg, visual.up_fraction, visual.bake_normals, visual.contour_up
        )
        tile = by_view.get(plane.key, row0[0])
        h, w = tile.baked.rgba.shape[:2]
        normal = tile.normal if visual.normal_maps else None
        if normal is None:
            # every card then samples the one shared flat map (atlas.write_shared_normal)
            normal = np.broadcast_to(np.asarray(flat_normal(not visual.bake_normals), np.uint8), (h, w, 3))
        planes.append(
            _calibration.Plane(
                np.asarray(pos, np.float64),
                np.asarray(uv, np.float64),
                np.asarray(n, np.float64),
                np.asarray(t, np.float64),
                np.asarray(b, np.float64),
                np.asarray(tri, np.int64),
                tile.baked.rgba,
                normal,
                None if visual.shared_specular else tile.specular,
            )
        )
    full = _calibration.FullGrass(job.mesh, job.mat, job.staging_root)
    lod = _calibration.LodCards(planes, _calibration.lod_material(visual, job.mat))
    # (LOD density is a performance setting: the brightness does not follow it)
    return _calibration.measure(full, lod, lod_density=_calibration.LOD_DENSITY)


def _calibrate_task(job: _ModelJob, row0: list[_Tile], measured=None, keep: bool = False) -> dict:
    """``_calibrate_model`` as a worker's task (with its span, as the finishes). ``measured``:
    the views drawn by an earlier worldspace; ``keep``: the views drawn here come back too
    (``measured`` in the result) for the worldspaces after this one (_SharedRenders)."""
    from . import rust

    start = time.time()
    _worker_world(job)
    views = {'measured': measured} if measured is not None else {} if keep else None
    out = {'calibration': _calibrate_model(job, row0, views)}
    if keep and measured is None and views.get('measured') is not None:
        out['measured'] = views['measured']
    out['rust'] = rust.take()
    out['span'] = (start, time.time())
    return out


def _calibrate_here(job: _ModelJob, tiles, share=None) -> None:
    """With one worker: the model's gain, worked out in this process (``tiles[k][i]``), with the
    views of an earlier worldspace when ``share`` (_SharedRenders) has them."""
    if job.calibrated and job.calibration is None:
        measured = share.measured(job) if share is not None else None
        keep = share is not None and measured is None and share.wants(job)
        views = {'measured': measured} if measured is not None else {} if keep else None
        job.calibration = _calibrate_model(job, list(tiles[0]), views)
        if keep and views.get('measured') is not None:
            share.keep_measured(job, views['measured'])


# _bake_in_processes: the task that works out a model's gain (in place of a view index)
CALIBRATE = -1


def _render_task(*args):
    """``_render_tile`` as a worker's task: the tile carries back what the Rust code did
    (rust.take(); the parent merges it)."""
    from . import rust

    start = time.time()
    _worker_world(args[0])
    tile, canvas, shape = _render_tile(*args)
    tile.rust = rust.take()
    tile.span = (start, time.time())
    return tile, canvas, shape


@dataclass(slots=True)
class _ModelProgress:
    job: _ModelJob
    views: tuple[str, ...]
    meshes: list
    rasters: list  # [variation][view]
    tiles: list  # [variation][view]
    left: int
    canvas: dict = field(default_factory=dict)  # view index -> the first variation's canvas
    shape: dict = field(default_factory=dict)  # view index -> the card shape chosen on it
    written: dict = field(default_factory=dict)  # view index -> its _finish_view result


class _Affinity:
    """Which free worker takes which task. A worker keeps about three models' source
    textures on the GPU (``RECENT``), so:

    - a render of a model the worker rendered lately, the earliest such, comes first;
    - else a finish or a calibration (they need no textures), or the render of a model the
      fewest workers hold;
    - but when every model waiting is held by ``HOLD`` workers already (one), the worker opens the
      next model instead (``pick`` gives no task).

    In a simulation of the Commonwealth's render stages (64 models, a third of them with 4096
    maps, 14 workers) this loaded about 560 textures, against about 930 with two holders, in the
    same time."""

    RECENT = 3
    HOLD = 1
    LOOK = 64  # tasks looked at, from the front of the queue

    def __init__(self, workers: int):
        self.recent: list[list[str]] = [[] for _ in range(workers)]

    def gave(self, w: int, model: str) -> None:
        r = self.recent[w]
        if model in r:
            r.remove(model)
        r.append(model)
        del r[: -self.RECENT]

    def holders(self, model: str) -> int:
        return sum(model in r for r in self.recent)

    def pick(self, ready, idle: list[int], states, more: bool) -> tuple[int | None, int | None]:
        """(worker, index of its task in ``ready``); (worker, None): it should open the next
        model (``more``: there is one); (None, None): no worker is free."""
        if not idle:
            return None, None
        front = list(itertools.islice(ready, self.LOOK))
        for j, (model, i, _k) in enumerate(front):
            if i is not None and i != CALIBRATE:
                for w in idle:
                    if model in self.recent[w]:
                        return w, j
        w = min(idle, key=lambda x: (sum(m in states for m in self.recent[x]), x))
        held = [0 if i is None or i == CALIBRATE else self.holders(model) for model, i, _k in front]
        j = min(range(len(front)), key=lambda x: (held[x], x))
        if more and held[j] >= self.HOLD:
            return w, None
        return w, j


class _SpareCalibrations:
    """Brightness reference Calibrated with Build atlas: the grass types' gains, worked out on the
    bake's workers (a _WorkerSet) whenever they are free, from the first renders on.

    A gain needs the first variation's tiles alone (_calibration_views), which the first renders
    make, and nothing the variant plan or its fit decides: it is the same whenever it is worked
    out. The tasks go to workers with no task, the models with the most source triangles first,
    from a thread of their own:

    - none while a render stage has renders waiting for a worker;
    - one worker in RESERVE is kept free of them, for the renders of the next render stage;
    - within the RAM budget, with the render stage's renders in flight.

    A render stage counts their workers as busy and their memory estimates in its budget
    (_bake_in_processes). The last stage takes each model's task (``take``): done, still being
    worked out, or never handed out (``close`` stops that), when it works out the gain itself."""

    RESERVE = 4

    def __init__(self, pool, tasks: list, estimates: dict, budget, share=None):
        """``tasks``: (job, the first variation's tiles) of the models to calibrate."""
        self.pool = pool
        self.budget = budget
        self.share = share
        self.todo = deque(sorted(tasks, key=lambda t: (-len(t[0].mesh.triangles), t[0].model)))
        self.cost = {job.model: estimates.get(job.model, 0) for job, _row0 in tasks}
        self.running: dict = {}  # future -> (model, worker, handed: perf_counter, handed: time.time)
        self.ended: dict = {}  # model -> (future, its seconds, handed: time.time, ended: time.time)
        self.cond = threading.Condition()
        self.waiting = False  # a render stage has renders waiting for a worker
        self.stage_bytes = 0  # the memory estimates of its renders in flight
        self.closed = False
        self.thread = threading.Thread(target=self._hand_out, name='bake-calibrations', daemon=True)
        self.thread.start()

    def _busy(self) -> dict:
        # (under the lock) worker -> its calibration's memory estimate
        return {w: self.cost[m] for f, (m, w, _t, _s) in self.running.items() if not f.done()}

    def _free_worker(self) -> int | None:
        if self.waiting:
            return None
        busy = self._busy()
        n = len(self.pool)
        if len(busy) >= n - max(1, n // self.RESERVE):
            return None
        limit = self.budget() if callable(self.budget) else self.budget
        cost = self.cost[self.todo[0][0].model]
        if limit is not None and (busy or self.stage_bytes) and self.stage_bytes + sum(busy.values()) + cost > limit:
            return None
        return next((w for w in range(n) if w not in busy and not self.pool.tasks[w]), None)

    def _hand_out(self) -> None:
        with self.cond:
            while self.todo and not self.closed:
                w = self._free_worker()
                if w is None:
                    # (woken when a stage or a calibration changes something; a worker whose task
                    # has just ended may count as busy for a moment)
                    self.cond.wait(0.5)
                    continue
                job, row0 = self.todo.popleft()
                # (the views an earlier worldspace drew; or drawn here, and kept for later ones)
                measured = self.share.measured(job) if self.share is not None else None
                keep = self.share is not None and measured is None and self.share.wants(job)
                try:
                    fut = self.pool.submit_to(w, _calibrate_task, job, row0, measured, keep)
                except (RuntimeError, BrokenProcessPool):
                    return  # (the workers have been shut down: the bake has failed)
                self.running[fut] = (job.model, w, time.perf_counter(), time.time())
                fut.add_done_callback(self._ended)

    def _ended(self, fut) -> None:
        with self.cond:
            model, _w, t0, sent = self.running.pop(fut)
            self.ended[model] = (fut, time.perf_counter() - t0, sent, time.time())
            self.cond.notify_all()

    def busy(self) -> dict:
        """Worker -> the memory estimate of its calibration, for the workers working one out."""
        with self.cond:
            return self._busy()

    def futures(self) -> list:
        with self.cond:
            return [f for f in self.running if not f.done()]

    def stage_state(self, waiting: bool = False, in_flight: int = 0) -> None:
        """What the render stage running needs: whether it has renders waiting for a worker,
        and the memory estimates of those in flight (none of either when none runs)."""
        with self.cond:
            self.waiting, self.stage_bytes = waiting, in_flight
            self.cond.notify_all()

    def close(self) -> None:
        """No more are handed out (those being worked out go on)."""
        with self.cond:
            self.closed = True
            self.cond.notify_all()
        self.thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def take(self, model: str):
        """``model``'s task: (future, worker or None when it has ended, handed: perf_counter,
        handed: time.time, ended: time.time or None), or None when it was never handed out."""
        with self.cond:
            got = self.ended.pop(model, None)
            if got is not None:
                fut, seconds, sent, ended = got
                return fut, None, time.perf_counter() - seconds, sent, ended
            for fut, (m, w, t0, sent) in self.running.items():
                if m == model:
                    return fut, w, t0, sent, None
        return None


def _bake_in_processes(
    models,
    job_for,
    estimates,
    workers,
    budget,
    accept,
    events=None,
    strict=False,
    *,
    given: dict | None = None,
    render_only: bool = False,
    executor=None,
    task_seconds: dict | None = None,
    share: _SharedRenders | None = None,
    spare: _SpareCalibrations | None = None,
) -> None:
    """Bake ``models`` on worker processes, one task per render (model x view x variation).

    The first variation of a view decides the view's canvas and card shape, so it runs
    first and the other variations follow with its answer; apart from that every render is
    independent. When all tiles of a model are back, one more task writes its textures
    (_finish_view, one per view). Work on models already started goes
    ahead of starting new ones. The result does not depend on the number of workers.

    ``job_for(model)`` -> _ModelJob. ``estimates``: bytes of memory per render of a model.
    ``budget`` (bytes, a function giving them, or None): a render is admitted only while the
    estimates of the renders in flight fit it; one task is always admitted so the bake cannot
    stall.
    ``accept(model, bake)`` / ``accept(model, error=e)`` takes every model's outcome, and
    ``events`` its 'texture' and 'mesh' events once its files are complete. ``strict``:
    the first error is raised instead of being handed to ``accept``.

    Two stages (with Build atlas): ``render_only`` renders every tile but writes
    nothing, handing ``accept(model, rendered)`` a _Rendered; ``given`` (model -> _Rendered)
    gives a later run the tiles already rendered (by angle), which renders only the others.
    ``executor``: a pool
    to use (and leave running) instead of one of its own. ``task_seconds`` (dict) gets the
    seconds of every task, under 'render', 'calibrate' and 'finish' (the time from handing it
    to a worker to its result).

    Brightness reference Calibrated: once a model's tiles are all there, one task works out its
    gain (_calibrate_task, CALIBRATE in place of the view index) before its textures are
    written.

    ``share`` (a build of several worldspaces, _SharedRenders): the tiles and calibration views
    of the worldspaces before this one are taken from it as from ``given``; every model's tiles,
    once all there, and its calibration views go to it for the worldspaces after this one.

    ``spare`` (_SpareCalibrations, on ``executor``): the workers working out a gain are busy and
    their memory estimates count in the budget; a render stage tells it whether renders are
    waiting. A model's gain is its task there when it was handed out (awaited as the
    CALIBRATE task).
    """
    ready = deque()  # (model, view index, variation) renders, (model, None, None) finishes
    states: dict[str, _ModelProgress] = {}
    pending = {}  # future -> (model, view index, variation, bytes)
    started = {}  # future -> when it was handed over
    handed = {}  # the same, as time.time(): the worker's clock for the task's span
    returned = {}  # future -> when its result came back (time.time), for a spare calibration's
    worker_of = {}  # future -> the worker it was given to (a _WorkerSet)

    def spans(kind, span, fut):
        # how the task's time splits: handed over, worked, handed back
        now = returned.pop(fut, None) or time.time()
        if task_seconds is None or not span:
            return
        sent = handed.pop(fut, None)
        start, end = span
        if sent is not None:
            task_seconds.setdefault(f'{kind}_send', []).append(max(0.0, start - sent))
        task_seconds.setdefault(f'{kind}_work', []).append(max(0.0, end - start))
        task_seconds.setdefault(f'{kind}_return', []).append(max(0.0, now - end))

    in_flight = 0
    next_model = 0

    def fail(model, error):
        if strict:
            raise error
        states.pop(model, None)
        for item in [x for x in ready if x[0] == model]:
            ready.remove(item)
        accept(model, error=error)

    def start(model):
        try:
            job = job_for(model)
            views = job.views
            meshes = job.meshes()
            # Sizes are settled here: workers render what they are told.
            rasters = [[job.raster(vmesh, view) for view in views] for vmesh in meshes]
        except Exception as e:
            fail(model, e)
            return
        old = _Given.of((given or {}).get(model), share.rendered(job) if share is not None else None)

        def take(old):
            st = states[model] = _ModelProgress(
                job, views, meshes, rasters, [[None] * len(views) for _ in meshes], len(views) * len(meshes)
            )
            if old is None:
                return st, [(model, i, 0) for i in range(len(views))]
            todo = []
            for i in range(len(views)):
                st.canvas[i], st.shape[i] = old.canvas[i], old.shape[i]
                for k, angle in enumerate(job.angles):
                    tile = old.tile(angle, i)
                    if tile is None:
                        todo.append((model, i, k))
                    else:
                        st.tiles[k][i] = tile
                        st.left -= 1
            return st, todo

        try:
            try:
                st, todo = take(old)
            except _SharedUnreadable:
                # (an earlier worldspace's first variation could not be read: rendered again)
                st, todo = take(_own_part(old))
        except Exception as e:
            fail(model, e)
            return
        ready.extend(todo)
        if st.left == 0:
            complete(model, st)

    def complete(model, st):
        """Every tile of a model is there: write it, or (render_only) hand the tiles over."""
        if share is not None:
            share.keep(st.job, _Rendered(st.job.angles, st.tiles, st.canvas, st.shape))
        if render_only:
            del states[model]
            accept(model, _Rendered(st.job.angles, st.tiles, st.canvas, st.shape))
        elif st.job.calibrated and st.job.calibration is None:
            # Calibrated: the grass type's gain first (its textures are written with it)
            got = spare.take(model) if spare is not None else None
            if got is None:
                ready.appendleft((model, CALIBRATE, 0))
                return
            # (worked out while the workers were free, or being worked out)
            fut, w, t0, sent, ended = got
            pending[fut] = (model, CALIBRATE, 0, 0)
            if w is not None:
                worker_of[fut] = w
            started[fut], handed[fut] = t0, sent
            if ended is not None:
                returned[fut] = ended
        else:
            # One task per view: a model's views are written side by side.
            ready.extendleft((model, None, v) for v in range(len(st.views) - 1, -1, -1))

    with nullcontext(executor) if executor is not None else _WorkerSet(workers) as ex:
        # With a _WorkerSet a free worker takes the render of a model it rendered
        # lately, or opens a model of its own (_Affinity); the tasks are the same, so is the
        # result.
        affinity = _Affinity(len(ex)) if isinstance(ex, _WorkerSet) else None

        def fill():
            if spare is None:
                place()
                return
            # (the calibrations' thread hands out nothing meanwhile)
            with spare.cond:
                place()
                if render_only:
                    spare.stage_state(bool(ready) or next_model < len(models), in_flight)

        def place():
            nonlocal next_model, in_flight
            while len(pending) < workers:
                if not ready:
                    if next_model >= len(models):
                        return
                    next_model += 1
                    start(models[next_model - 1])
                    continue
                calibrating = spare.busy() if spare is not None else {}
                if affinity is None:
                    w, j = None, 0
                else:
                    busy = set(worker_of.values()) | set(calibrating)
                    idle = [x for x in range(len(ex)) if x not in busy]
                    w, j = affinity.pick(ready, idle, states, next_model < len(models))
                    if w is None:
                        return  # (every worker has a task)
                    if j is None:
                        next_model += 1
                        start(models[next_model - 1])
                        continue
                model, i, k = ready[j]
                st = states[model]
                cost = 0 if i is None else estimates[model]
                limit = budget() if callable(budget) else budget
                more = sum(calibrating.values())
                if limit is not None and (pending or more) and in_flight + more + cost > limit:
                    return
                del ready[j]
                submit = ex.submit if w is None else partial(ex.submit_to, w)
                if i is None:
                    fut = submit(_finish_task, st.job, [row[k] for row in st.tiles], k)
                elif i == CALIBRATE:
                    # (the views an earlier worldspace drew; or drawn here, and kept for later ones)
                    measured = share.measured(st.job) if share is not None else None
                    keep = share is not None and measured is None and share.wants(st.job)
                    fut = submit(_calibrate_task, st.job, list(st.tiles[0]), measured, keep)
                else:
                    if affinity is not None:
                        affinity.gave(w, model)
                    fut = submit(
                        _render_task,
                        st.job,
                        st.views[i],
                        st.meshes[k],
                        st.rasters[k][i],
                        st.canvas.get(i),
                        st.shape.get(i),
                    )
                pending[fut] = (model, i, k, cost)
                if w is not None:
                    worker_of[fut] = w
                started[fut] = time.perf_counter()
                handed[fut] = time.time()
                in_flight += cost

        def calibrating() -> tuple:
            # the spare calibrations a stage with tasks waiting waits for too: they free workers
            return tuple(spare.futures()) if spare is not None and ready else ()

        try:
            fill()
            while pending or calibrating():
                done, _ = wait(tuple(pending) + calibrating(), return_when=FIRST_COMPLETED)
                for fut in done:
                    if fut not in pending:
                        continue  # (a spare calibration ended: its worker is free)
                    model, i, k, cost = pending.pop(fut)
                    worker_of.pop(fut, None)
                    in_flight -= cost
                    took_s = time.perf_counter() - started.pop(fut)
                    if task_seconds is not None:
                        kind = 'finish' if i is None else 'calibrate' if i == CALIBRATE else 'render'
                        task_seconds.setdefault(kind, []).append(took_s)
                    st = states.get(model)
                    try:
                        result = fut.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as e:
                        if st is not None:  # else: a render of a model that has already failed
                            fail(model, e)
                        continue
                    if st is None:
                        continue
                    if i == CALIBRATE:
                        from . import rust

                        rust.merge(result.pop('rust', None))
                        spans('calibrate', result.pop('span', None), fut)
                        if 'measured' in result:
                            share.keep_measured(st.job, result.pop('measured'))
                        st.job.calibration = result['calibration']
                        complete(model, st)
                        continue
                    if i is None:
                        from . import rust

                        rust.merge(result.pop('rust', None))
                        spans('finish', result.pop('span', None), fut)
                        st.written[k] = result
                        if len(st.written) < len(st.views):
                            continue
                        try:
                            bake, held = _assemble_model(
                                st.job, st.tiles, [st.written[v] for v in range(len(st.views))]
                            )
                        except Exception as e:
                            fail(model, e)
                            continue
                        del states[model]
                        if events:
                            for event in held:
                                events(event)
                        accept(model, bake)
                        continue
                    st.tiles[k][i], canvas, shape = result
                    if st.tiles[k][i].rust:
                        from . import rust

                        rust.merge(st.tiles[k][i].rust)
                        st.tiles[k][i].rust = None
                    if task_seconds is not None:
                        tile = st.tiles[k][i]
                        task_seconds.setdefault('render_raster', []).append(tile.raster_seconds)
                        spans('render', tile.span, fut)
                        for name, v in (tile.parts or {}).items():
                            task_seconds.setdefault(f'render_part_{name}', []).append(v)
                        for name, v in (tile.gpu_parts or {}).items():
                            task_seconds.setdefault(f'render_{name}', []).append(v)
                        tile.parts = tile.span = tile.gpu_parts = None
                    st.left -= 1
                    if k == 0 and i not in st.canvas:
                        st.canvas[i], st.shape[i] = canvas, shape
                        ready.extendleft((model, i, kk) for kk in range(len(st.meshes) - 1, 0, -1))
                    if st.left == 0:
                        complete(model, st)
                fill()
        except BaseException:
            if spare is not None:
                spare.close()
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            if spare is not None and render_only:
                spare.stage_state()


def bake_runtime_textures(
    staged: StagedAssets,
    staging_root: str | Path,
    runtime_root: str | Path,
    *,
    workers: str | int = 'auto',
    worker_ram_reserve: float = 0.20,
    progress=None,
    worker_status=None,
    worker_info: dict | None = None,
    quality: str | None = None,
    adaptive_geometry: bool = True,
    triangle_allowance: float = TRIANGLE_ALLOWANCE,
    base_size: int = DEFAULT_BASE_SIZE,
    detail_strength: float = DEFAULT_DETAIL_STRENGTH,
    lod_grass_brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS,
    events=None,
    failed: dict | None = None,
    visual: VisualSettings | None = None,
    preview_root: str | Path | None = None,
    atlas_info: dict | None = None,
    viewer_root: str | Path | None = None,
    before_plan=None,
    timings: dict | None = None,
    held_bytes=0,
    renderer: str = 'cpu',
    on_cards=None,
    early_pool=None,
    plan_waits=None,
    check_gpu: bool = True,
    share: _SharedRenders | None = None,
):
    """Bake the runtime billboard textures and card geometry for every staged model.

    ``early_pool`` (an _EarlyBakePool): workers started before the bake; used when
    there are as many as the bake chooses, else shut down.

    Each model is independent: its canvases depend only on its own visible proportions
    and ``base_size``. Returns ({model: CardSpec}, {model: ModelBake}).

    ``quality`` is 'low', 'medium' (the default), 'high' or 'ultra'; see ``quality.py``.

    ``events`` (optional) receives a dict per step: 'texture' and 'mesh' for every view of
    a model once its textures are written, then 'model' with the finished card's
    per-placement vertex and triangle counts. It is called from the calling thread.

    With more than one worker the renders run in worker processes (_bake_in_processes);
    the textures and cards are the same for any number of workers.

    ``failed`` (optional dict): when given, a model whose bake raises is left out and
    recorded there as {model: reason} (and as an 'excluded' event) instead of stopping
    the bake. Without it the first error is raised, as before.

    Every card shares one normal map (atlas.write_shared_normal). With ``visual.build_atlas``
    the models' own textures go to ``preview_root`` (default ``../_staging/Preview`` beside
    ``runtime_root``) for the live panels, and ``runtime_root`` gets the atlas; the returned
    cards sample it. ``atlas_info`` (optional dict) receives what the atlas step did. Grass
    textures in ``runtime_root`` that this build did not write are removed.

    ``viewer_root`` (optional): the data of the WebUI's lit 3D preview is written there
    (viewerdata.py: per texture two images, per model the real grass). Not game output.

    ``before_plan`` (optional): called with Build atlas once the first renders are done and
    before the variant counts are planned from ``staged.placements`` (LOD density, running
    alongside, sets them). ``timings`` (optional dict) receives the seconds of each step.
    ``renderer``: 'cpu', or 'gpu' (gpu_render.py; when no GPU can be
    used the renders run on the CPU, and ``worker_info['renderer']`` says why).

    ``on_cards`` (with Build atlas): called with the cards as returned and the atlas's
    (width, height), as soon as the atlas layout is planned and before the atlas is written
    (atlas.build_atlas).

    ``held_bytes`` (bytes, or a function giving them): memory something else holds meanwhile
    (LOD density); the first renders are admitted only while their estimates fit the RAM
    budget less that.

    ``progress(stage, done, total, model)`` (optional): 'bake' as each model is written;
    with Build atlas also 'render' (each model's first renders), 'variations' (the rest of
    its variations), 'wait' (the plan waits for LOD density), 'write' (the writing starts)
    and 'atlas' (0 of 1 before the atlas, 1 of 1 after).

    ``check_gpu``: with Renderer GPU, one view is also rendered on the CPU and compared
    (_GpuCheck; a build of several worldspaces does it in the first one's bake).

    ``plan_waits`` (optional): True while ``before_plan`` would still wait. Then the
    variations a plan with the placements as staged gives are rendered while it waits.

    ``share`` (a build of several worldspaces): the renders and calibration views the
    worldspaces before this one kept (_SharedRenders) are taken instead of made again, and this
    bake's are kept for the ones after it. The files are the same either way.
    """
    runtime_root = Path(runtime_root)
    use_atlas = bool((visual or VisualSettings()).build_atlas)
    texture_root = (
        (Path(preview_root) if preview_root is not None else runtime_root.parent / '_staging' / 'Preview')
        if use_atlas
        else runtime_root
    )
    if use_atlas and events:
        live = events

        def events(e):
            # The live panels read the models' own textures from the preview folder.
            live({**e, 'location': 'preview'} if e.get('type') == 'texture' else e)

    cards = {}
    results = {}
    quality = resolve_quality(quality)
    if base_size not in BASE_SIZES:
        raise ValueError(f'billboard base size must be one of {BASE_SIZES}, got {base_size}')
    if not 1.0 <= float(triangle_allowance) <= 5.0:
        raise ValueError(f'triangle allowance must be between 1.00 and 5.00, got {triangle_allowance}')
    if not 0.0 <= float(detail_strength) <= 3.0:
        raise ValueError(f'detail strength must be between 0.0 and 3.0, got {detail_strength}')
    if not BRIGHTNESS_MIN <= float(lod_grass_brightness) <= BRIGHTNESS_MAX:
        raise ValueError(
            f'Brightness must be between {BRIGHTNESS_MIN:g}% and {BRIGHTNESS_MAX:g}%, got {lod_grass_brightness}'
        )
    models = [m for m in sorted(staged.meshes) if not bypass_model(m)]
    look = visual or VisualSettings()
    estimates = {
        m: _estimate_model_bytes(m, staged, staging_root, quality, base_size, look.render_divisor) for m in models
    }
    # Without Build atlas every model's textures are as wide as the next power of two, and its
    # variations fill them (row_fill); with it the bake starts from the minimum.
    fill = None if use_atlas else row_fill(look.variant_count)
    # One task per render: every view of every variation of every model.
    renders = len(models) * len(quality_views(quality, AXIS_VIEWS[0])) * (fill or look.variant_count)
    selection = choose_texture_worker_count(
        workers, renders, reserve_fraction=worker_ram_reserve, model_bytes=[estimates[m] for m in models]
    )
    if worker_info is not None:
        worker_info['selection'] = selection.to_dict()
    if worker_status:
        worker_status(selection, 'billboards')
    renderer = str(renderer or 'cpu').lower()
    if renderer not in ('cpu', 'gpu'):
        raise ValueError(f'renderer must be cpu or gpu, got {renderer}')
    render_info = {'requested': renderer, 'used': 'cpu', 'device': '', 'reason': ''}
    if renderer == 'gpu':
        from . import gpu_render

        ok, what = gpu_render.available()
        if ok:
            render_info.update(used='gpu', device=what)
        else:
            renderer = 'cpu'
            render_info['reason'] = what
    if worker_info is not None:
        worker_info['renderer'] = render_info

    calibrated = look.brightness_reference == 'calibrated'

    def job_for(model, variants: int | None = None, pad: bool = True) -> _ModelJob:
        mesh = staged.meshes[model]
        if variants is None:
            variants = fill
        # Calibrated: the grass cache's blade brightness
        blade = (
            _calibration.blade_factor(
                getattr(staged, 'brightness', {}).get(model), getattr(mesh, 'shader_vertex_colors', False)
            )
            if calibrated
            else 1.0
        )
        return _ModelJob(
            model,
            mesh,
            _material_for_mesh(mesh, staged),
            str(staging_root),
            str(texture_root),
            quality,
            bool(adaptive_geometry),
            float(triangle_allowance),
            int(base_size),
            float(detail_strength),
            float(lod_grass_brightness),
            look,
            _terrain_for(model, mesh, staged, look),
            str(viewer_root) if viewer_root is not None else None,
            _blade_brightness(model, mesh, staged) if viewer_root is not None else None,
            variants,
            pad,
            renderer,
            blade_factor=blade,
        )

    # Renderer GPU: one view also rendered on the CPU, compared, while the bake runs.
    gpu_check = None
    if render_info['used'] == 'gpu' and models and check_gpu:
        try:
            gpu_check = _GpuCheck(job_for(models[0]))
        except Exception as e:  # (the bake says what is wrong with the model)
            render_info['check'] = {'error': f'{type(e).__name__}: {e}'}

    def bake(model):
        j = job_for(model)
        if share is not None:
            # (_bake_billboard_model's steps, with the renders of the worldspaces before)
            r = _render_all(j, share.rendered(j))
            share.keep(j, r)
            tiles = _select(r, j.angles)
            _calibrate_here(j, tiles, share)
            share.flush()  # (the BC7 check changes the textures it writes in this process)
            done, held = _finish_model(j, tiles)
            if events:
                for event in held:
                    events(event)
            return done
        return _bake_billboard_model(
            j.model,
            j.mesh,
            j.mat,
            j.staging_root,
            j.runtime_root,
            j.quality,
            j.adaptive_geometry,
            j.triangle_allowance,
            j.base_size,
            j.detail_strength,
            j.lod_grass_brightness,
            events,
            j.visual,
            j.terrain,
            j.viewer_root,
            j.blade_brightness,
            renderer=j.renderer,
            blade_factor=j.blade_factor,
            variants=j.variants,
        )

    def texture_keys(model) -> list[str]:
        views = tuple(quality_views(quality, default_view(staged.meshes[model])))
        own = len(views) > 1
        return [runtime_texture_path(model, v.lower() if own else None) for v in views]

    completed = 0

    def accept(expected, bake=None, error=None):
        nonlocal completed
        completed += 1
        if error is not None:
            # One model that cannot be baked is left out; the rest of the build goes on.
            _remove_model_textures(texture_root, expected)
            reason = f'billboard bake failed: {type(error).__name__}: {error}'
            if failed is not None:
                failed[expected] = reason
            if events:
                events({'type': 'excluded', 'model': expected, 'reason': reason})
            if progress:
                progress('bake', completed, len(models), expected)
            return
        if bake.model != expected:
            raise ValueError('billboard worker result mismatch')
        announce(expected, bake)
        if progress:
            progress('bake', completed, len(models), expected)

    def announce(expected, bake):
        cards[expected] = bake.card
        results[expected] = bake
        if events:
            events(
                {
                    'type': 'model',
                    'model': expected,
                    'topology': bake.card.instance_topology,
                    'vertices_per_instance': bake.card.vertices_per_instance,
                    'triangles_per_instance': bake.card.triangles_per_instance,
                    'planes': _preview_planes(expected, bake.card),
                    # Every billboard variant's card (the first is 'planes'); empty with one.
                    'variants': [_preview_planes(expected, v) for v in bake.card.variants],
                    # The build's lighting and Texture look settings: where the lit preview's
                    # controls start.
                    'look': viewerdata.look(
                        look,
                        detail_strength,
                        lod_grass_brightness,
                        material=_material_for_mesh(staged.meshes[expected], staged),
                    ),
                }
            )

    def run_one(model):
        try:
            result = bake(model)
        except Exception as e:
            if failed is None:
                raise
            accept(model, error=e)
        else:
            accept(model, result)

    # Auto admits a render only while the memory estimates of the renders in flight fit
    # the RAM budget; one is always admitted so the bake cannot stall.
    budget = (
        None
        if selection.worker_budget_gib is None or str(workers).strip().lower() != 'auto'
        else selection.worker_budget_gib * 1024**3
    )
    variant_plan = None
    marks = timings if timings is not None else {}
    clock = [time.perf_counter()]

    def lap(name):
        now = time.perf_counter()
        marks[name] = marks.get(name, 0.0) + now - clock[0]
        clock[0] = now

    early = early_pool.take(selection.chosen) if early_pool is not None else None
    if not use_atlas:
        if selection.chosen <= 1:
            for model in models:
                run_one(model)
        else:
            with early if early is not None else nullcontext():
                _bake_in_processes(
                    models,
                    job_for,
                    estimates,
                    selection.chosen,
                    budget,
                    accept,
                    events=events,
                    strict=failed is None,
                    executor=early,
                    share=share,
                )
        lap('renders')
    else:
        # With Build atlas the bake has two stages: every model's minimum is rendered first,
        # which settles every texture's size and how far its cards reach; then the variant
        # counts and whether the textures go into the atlas unpadded are planned; then only the
        # variations still missing are rendered. The counts are then fitted to the planned
        # atlas with the renders (more rendered where they leave room), and every model is
        # written once with its final count. One worker pool serves all of it; with Brightness
        # reference Calibrated it works out the gains from the first renders on whenever it is free.
        first: dict = {}
        full: dict = {}

        def took(into, stage=None, of=0, base=0):
            """A stage's results: into ``into``; ``progress(stage, ...)`` counts them."""
            got = [base]

            def take(expected, result=None, error=None):
                if error is not None:
                    accept(expected, error=error)
                else:
                    into[expected] = result
                got[0] += 1
                if progress and stage:
                    progress(stage, got[0], of, expected)

            return take

        def model_failed(model, error):
            if failed is None:
                raise error
            accept(model, error=error)

        multi = selection.chosen > 1
        tasks: dict = {}

        # The first renders share the RAM with LOD density while it runs alongside.
        def first_budget():
            held = held_bytes() if callable(held_bytes) else held_bytes
            return max(0, budget - int(held or 0))

        with (early or _WorkerSet(selection.chosen)) if multi else nullcontext() as pool, ExitStack() as later:
            if multi:
                _bake_in_processes(
                    models,
                    job_for,
                    estimates,
                    selection.chosen,
                    None if budget is None else first_budget,
                    took(first, 'render', len(models)),
                    strict=failed is None,
                    render_only=True,
                    executor=pool,
                    task_seconds=tasks,
                    share=share,
                )
            else:
                for i, model in enumerate(models, 1):
                    try:
                        job = job_for(model)
                        first[model] = _render_all(job, share.rendered(job) if share is not None else None)
                        if share is not None:
                            share.keep(job, first[model])
                    except Exception as e:
                        model_failed(model, e)
                    if progress:
                        progress('render', i, len(models), model)
            lap('first_renders')
            # Calibrated: the gains are worked out from here on while the workers are free
            spare = None
            if multi and calibrated and isinstance(pool, _WorkerSet):
                spare = later.enter_context(
                    _SpareCalibrations(
                        pool,
                        [(job_for(m), list(first[m].tiles[0])) for m in models if m in first],
                        estimates,
                        None if budget is None else first_budget,
                        share,
                    )
                )
            # While LOD density still runs, the variations are rendered as the plan
            # would have them with the placements as staged (the cards before LOD density
            # thins them): its priority only orders who gets the last few, so the plan is
            # mostly the same. After it, only what the plan has and this did not is rendered;
            # what this rendered and the plan does not have is left out. The same renders: a
            # variation is its angle.
            mid = guess = None
            if multi and callable(plan_waits) and plan_waits():
                before = getattr(staged, 'placements', {}) or {}
                guess = plan_variant_counts(
                    first, look, sorted(first, key=lambda m: (-int(before.get(m.lower(), 0)), m)), texture_keys
                )[0]
                if all(guess[m] <= look.variant_count for m in guess):
                    guess = None
            if guess is not None:
                mid = {}
                ahead = [m for m in models if m in first]
                _bake_in_processes(
                    ahead,
                    lambda m: job_for(m, guess[m], pad=False),
                    estimates,
                    selection.chosen,
                    None if budget is None else first_budget,
                    # (these count as the first half of the variations)
                    took(mid, 'variations', 2 * len(ahead)),
                    strict=failed is None,
                    given=first,
                    render_only=True,
                    executor=pool,
                    task_seconds=tasks,
                    share=share,
                    spare=spare,
                )
                lap('variations_waiting')
            if before_plan is not None:
                if progress and callable(plan_waits) and plan_waits():
                    progress('wait', 0, 0, '')
                before_plan()
                lap('waiting_for_lod_density')
            placed = getattr(staged, 'placements', {}) or {}
            priority = sorted(first, key=lambda m: (-int(placed.get(m.lower(), 0)), m))
            counts, pad, variant_plan = plan_variant_counts(first, look, priority, texture_keys)
            rest = [m for m in models if m in first and (mid is None or m in mid)]
            if guess is not None:
                variant_plan['while_waiting'] = {
                    'guessed': {m: guess[m] for m in sorted(guess)},
                    'right': sum(guess[m] == counts[m] for m in guess),
                    'unused': sum(len(mid[m].tiles[0]) * max(0, guess[m] - counts[m]) for m in mid),
                    'missing': sum(len(mid[m].tiles[0]) * max(0, counts[m] - guess[m]) for m in mid),
                }
            if multi:
                _bake_in_processes(
                    rest,
                    lambda m: job_for(m, counts[m], pad=pad),
                    estimates,
                    selection.chosen,
                    budget,
                    took(full, 'variations', *((2 * len(rest), len(rest)) if guess is not None else (len(rest), 0))),
                    strict=failed is None,
                    given=first if mid is None else mid,
                    render_only=True,
                    executor=pool,
                    task_seconds=tasks,
                    share=share,
                    spare=spare,
                )
            else:
                for i, model in enumerate(rest, 1):
                    try:
                        job = job_for(model, counts[model], pad=pad)
                        full[model] = _render_all(
                            job, _Given.of(first.pop(model), share.rendered(job) if share is not None else None)
                        )
                        if share is not None:
                            share.keep(job, full[model])
                    except Exception as e:
                        model_failed(model, e)
                    if progress:
                        progress('variations', i, len(rest), model)
            first.clear()
            if mid is not None:
                mid.clear()
            lap('more_variations')
            atlas_layout = None
            if variant_plan.get('atlas'):

                def render_more(wanted):
                    # the variations the finished cards left room for, as the ones above
                    more: dict = {}
                    if multi:
                        _bake_in_processes(
                            list(wanted),
                            lambda m: job_for(m, wanted[m], pad=pad),
                            estimates,
                            selection.chosen,
                            budget,
                            took(more),
                            strict=failed is None,
                            given=full,
                            render_only=True,
                            executor=pool,
                            task_seconds=tasks,
                            share=share,
                            spare=spare,
                        )
                        for model in wanted:
                            if model not in more:  # (its render failed: it is left out)
                                full.pop(model, None)
                    else:
                        for model in wanted:
                            try:
                                job = job_for(model, wanted[model], pad=pad)
                                more[model] = _render_all(
                                    job, _Given.of(full[model], share.rendered(job) if share is not None else None)
                                )
                                if share is not None:
                                    share.keep(job, more[model])
                            except Exception as e:
                                full.pop(model, None)
                                model_failed(model, e)
                    full.update(more)

                counts, variant_plan['dropped'], variant_plan['added'], atlas_layout = _fit_planned_atlas(
                    variant_plan, priority, full, counts, texture_keys, look.alpha_threshold, render_more
                )
                lap('variant_fit')
            done = [m for m in rest if m in full]
            if progress:
                progress('write', 0, len(done), '')
            if spare is not None:
                spare.close()  # (the rest are worked out beside the textures' writing)
            if multi:
                _bake_in_processes(
                    done,
                    lambda m: job_for(m, counts[m], pad=pad),
                    estimates,
                    selection.chosen,
                    budget,
                    accept,
                    events=events,
                    strict=failed is None,
                    given=full,
                    executor=pool,
                    task_seconds=tasks,
                    share=share,
                    spare=spare,
                )
            else:
                for model in done:
                    try:
                        job = job_for(model, counts[model], pad=pad)
                        tiles = _select(full.pop(model), job.angles)
                        _calibrate_here(job, tiles, share)
                        if share is not None:
                            share.flush()  # (the BC7 check changes the textures it writes in this process)
                        bake, held = _finish_model(job, tiles)
                    except Exception as e:
                        model_failed(model, e)
                        continue
                    if events:
                        for event in held:
                            events(event)
                    accept(model, bake)
            full.clear()
            lap('textures')
        if multi:
            lap('workers_exit')  # the worker processes' end, timed apart
        # How busy the workers were: the tasks' own seconds (count, sum and longest).
        for kind, seconds in tasks.items():
            if kind.endswith('_count'):
                # counts summed over the tasks (the GPU's texture loads)
                marks[kind] = float(sum(seconds))
                continue
            if kind.startswith(('render_part_', 'render_gpu_')) or kind.endswith(('_send', '_work', '_return')):
                # the parts of the tasks' time: summed over the tasks
                marks[f'{kind}_seconds'] = round(float(sum(seconds)), 2)
                continue
            marks[f'{kind}_tasks'] = float(len(seconds))
            marks[f'{kind}_task_seconds'] = float(sum(seconds))
            marks[f'{kind}_task_longest'] = float(max(seconds))
        variant_plan['counts'] = {m: len(cards[m].variants) or 1 for m in sorted(cards)}
        if atlas_info is not None:
            atlas_info['variants'] = variant_plan
    write_shared_normal(runtime_root, plain=not look.bake_normals)
    if use_atlas:
        if progress:
            progress('atlas', 0, 1, '')
        cards, made = build_atlas(
            cards,
            results,
            texture_root,
            runtime_root,
            threshold=look.alpha_threshold,
            normal_maps=look.normal_maps,
            plain_normals=not look.bake_normals,
            smooth_normals=look.smooth_distant_normals,
            shared_specular=look.shared_specular,
            timings=marks,
            on_cards=on_cards,
            size=tuple(variant_plan['atlas']) if variant_plan and variant_plan.get('atlas') else None,
            layout=atlas_layout,
        )
        if atlas_info is not None:
            atlas_info.update(asdict(made))
        lap('atlas')
        if progress:
            progress('atlas', 1, 1, '')
    if look.shared_specular:
        write_shared_specular(runtime_root, gloss=look.shared_gloss_level)
    if gpu_check is not None:
        from . import gpu_render

        render_info['check'] = gpu_check.finish()
        print(gpu_render.check_text(render_info['check']), flush=True)
    return cards, results


# Grass LOD is in the level-4 object LOD only (lodgen.ref_row): one BTO per 4 x 4 cells.
LOD_BLOCK_CELLS = 4
# Backlight values kept clear of 0 and 1 (below). Both round to 0 and 1 in the 8 bits the game
# keeps of the backlight.
BLOCK_BACKLIGHT_MIN = 0.001
BLOCK_BACKLIGHT_MAX = 0.999


def lod_block(cell_x: int, cell_y: int, lod=None) -> tuple[int, int]:
    """South-west cell of the level-4 LOD block (the BTO) a cell is in. ``lod``: the worldspace's
    LODSettings (worldspaces.LodSettings), whose south-west cell the blocks are counted from;
    without, from cell 0, 0 (the Commonwealth's blocks)."""
    if lod is not None:
        return lod.block(cell_x, cell_y, LOD_BLOCK_CELLS)
    return (cell_x // LOD_BLOCK_CELLS * LOD_BLOCK_CELLS, cell_y // LOD_BLOCK_CELLS * LOD_BLOCK_CELLS)


def block_light(
    cells: list[tuple[tuple[int, int], dict[str, int]]],
    cards: dict[str, CardSpec],
    visual: VisualSettings,
    lod=None,
) -> dict[tuple[int, int], tuple[float, float]]:
    """(backlight power, subsurface rolloff) for the proxy shaders of every LOD block.

    ``cells``: ((cell x, cell y), {model key: placements}) of the grass that gets cards.

    One pair per block, not per grass type, because of what LODGen does with the shapes of a
    BTO: it merges those that share a texture, double-sidedness, alpha threshold and backlight
    power into one shape with one shader (xLODGen source, LODApp.MergeShapes; the rolloff is
    not part of that key), and it puts small textures, ours included, on its own atlas. Types
    with their own values would be merged under whichever shader came first. With one pair for
    all the grass of a block the merged shape has that pair whatever is merged.

    Each type counts by placements x card area. Backlight is Backlight% of the materials' mean
    power (reference Material) or of 1 (Fixed); rolloff is Light wrap% of the mean rolloff.
    Backlight stays just inside 0..1 so our shapes never share LODGen's merge key with the
    game's own LOD shapes (backlight 0 or 1) on its atlas, which have no rolloff."""
    weights: dict[tuple[int, int], list[float]] = {}
    area: dict[str, float] = {}
    for (cx, cy), models in cells:
        acc = weights.setdefault(lod_block(cx, cy, lod), [0.0, 0.0, 0.0])
        for key in sorted(models):
            card = cards.get(key)
            if card is None:
                continue
            if key not in area:
                area[key] = max(float(card.width) * float(card.height), 1.0)
            w = models[key] * area[key]
            acc[0] += w
            acc[1] += w * min(max(float(card.material_backlight), 0.0), 1.0)
            acc[2] += w * max(float(card.material_rolloff), 0.0)
    scale = float(visual.backlight) / 100.0
    out = {}
    for block, (w, back, roll) in weights.items():
        mean_back = back / w if w > 0.0 else 0.0
        mean_roll = roll / w if w > 0.0 else 0.0
        backlight = scale * (mean_back if visual.backlight_reference == 'material' else 1.0)
        backlight = min(max(round(backlight, 3), BLOCK_BACKLIGHT_MIN), BLOCK_BACKLIGHT_MAX)
        out[block] = (backlight, round(mean_roll * visual.wrap, 3))
    return out


def _write_proxy_ba2(
    output: Path,
    jobs: list[_CellJob],
    cards: dict[str, CardSpec],
    selection: WorkerSelection,
    progress=None,
    excluded: frozenset[str] = frozenset(),
    visual: VisualSettings | None = None,
    processes=None,
):
    """The proxy NIFs and the build BA2, and the workers that built them: (index, counters,
    WorkerSelection). Rust code (proxy_rust): the library writes them on ``selection.chosen``
    threads; with the Rust code setting 'check' it writes a copy beside the Python's, which the
    build uses, and the two are compared byte for byte. The Python build runs on the worker
    processes ``processes()`` gives (default: ``selection``)."""
    look = visual or VisualSettings()
    use = rust.mode()
    python = processes or (lambda: selection)
    if use == 'off':
        used = python()
        return (*_write_proxy_ba2_python(output, jobs, cards, used, progress, excluded, look), used)
    output = Path(output)
    target = output if use == 'on' else output.with_name(output.name + '.rust')
    got, reason = None, ''
    t = time.perf_counter()
    try:
        if FULL_NIF_VALIDATION:
            raise rust.Unavailable('every NIF is read back (FO4GRASSLOD_VALIDATE_NIFS)')
        req = proxy_rust.request(jobs, cards, excluded, look, target, selection.chosen)
        got = proxy_rust.build(req, jobs, progress if use == 'on' else None)
    except rust.Unavailable as e:
        reason = str(e)
    tn = time.perf_counter() - t
    if use == 'on' and got is not None:
        rust.record('proxies', verdict='used', rust_seconds=tn, cells=len(jobs), threads=selection.chosen)
        return (*got, selection)
    if got is None:  # (before the Python build, which may stop the build)
        rust.record('proxies', verdict=f'python: {reason}', rust_seconds=tn)
    t = time.perf_counter()
    used = python()
    index, counters = _write_proxy_ba2_python(output, jobs, cards, used, progress, excluded, look)
    tp = time.perf_counter() - t
    if got is None:
        rust.record('proxies', verdict=f'python: {reason}', python_seconds=tp, rust_seconds=tn)
    else:
        try:
            diff = proxy_rust.first_difference(output, target, counters, got[1])
        finally:
            target.unlink(missing_ok=True)
        fields = {'first_difference': diff} if diff else {}
        rust.record(
            'proxies',
            verdict='same' if diff is None else 'DIFFERENT',
            python_seconds=tp,
            rust_seconds=tn,
            cells=len(jobs),
            threads=selection.chosen,
            **fields,
        )
    return index, counters, used


def _write_proxy_ba2_python(
    output: Path,
    jobs: list[_CellJob],
    cards: dict[str, CardSpec],
    selection: WorkerSelection,
    progress=None,
    excluded: frozenset[str] = frozenset(),
    visual: VisualSettings | None = None,
):
    """Generate proxy NIFs and write a byte-deterministic BA2.

    Parallel workers may finish in any order. The parent keeps a bounded result
    buffer and writes strictly by sorted archive index, so workers=1 and
    workers=N produce identical BA2 payload/name ordering.
    """
    counters = {
        'shapes': 0,
        'vertices': 0,
        'triangles': 0,
        'instances': 0,
        'skipped_instances': 0,
        'triangle_instances': 0,
        'mixed_instances': 0,
        'quad_instances': 0,
    }

    def consume(writer: Ba2Writer, result: _CellResult):
        writer.add(result.archive_path, result.data)
        size = len(result.data)
        counters['shapes'] += result.shapes
        counters['vertices'] += result.vertices
        counters['triangles'] += result.triangles
        counters['instances'] += result.instances
        counters['skipped_instances'] += result.skipped_instances
        counters['triangle_instances'] += result.triangle_instances
        counters['mixed_instances'] += result.mixed_instances
        counters['quad_instances'] += result.quad_instances
        i = result.index + 1
        if progress:
            progress(i, len(jobs), result.archive_path, size, counters)

    with Ba2Writer(output, len(jobs)) as f:
        if selection.chosen <= 1:
            for job in jobs:
                consume(f, _build_cell_result(job, cards, excluded, visual or VisualSettings()))
        else:
            next_submit = 0
            next_write = 0
            pending = {}
            ready = {}
            with ProcessPoolExecutor(
                max_workers=selection.chosen,
                initializer=_init_proxy_worker,
                initargs=(cards, excluded, visual or VisualSettings(), naming.world_id()),
                mp_context=mp.get_context('spawn'),
            ) as ex:

                def fill_queue():
                    nonlocal next_submit
                    while next_submit < len(jobs) and (len(pending) + len(ready)) < selection.pending_limit:
                        job = jobs[next_submit]
                        fut = ex.submit(_build_cell_result, job)
                        pending[fut] = job.index
                        next_submit += 1

                fill_queue()
                while next_write < len(jobs):
                    while next_write in ready:
                        consume(f, ready.pop(next_write))
                        next_write += 1
                        fill_queue()
                    if next_write >= len(jobs):
                        break
                    if not pending:
                        raise RuntimeError(f'parallel proxy writer stalled before cell index {next_write}')
                    done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                    for fut in done:
                        idx = pending.pop(fut)
                        result = fut.result()
                        if result.index != idx:
                            raise ValueError('worker result index mismatch')
                        ready[idx] = result
                    fill_queue()
        index = f.close()
    return index, counters


def _survey_cells(files) -> list[tuple[int, int, list[tuple[str, int]]]]:
    """Every cache file read and checked (gid.read_gid, gid.validate_cell): its cell and every
    group's model path and placements. Rust code: the library reads them on threads;
    'check' compares it with the Python read."""
    use = rust.mode()
    got, reason, tn = None, '', 0.0
    if use != 'off' and files:
        t = time.perf_counter()
        try:
            got = rust.proxy_survey([str(p) for p in files], min(16, os.cpu_count() or 1))
        except rust.Unavailable as e:
            reason = str(e)
        tn = time.perf_counter() - t
        if use == 'on' and got is not None:
            rust.record('proxy_cache_read', verdict='used', rust_seconds=tn, files=len(files))
            return got
        if got is None:  # (before the Python read, which may stop the build)
            rust.record('proxy_cache_read', verdict=f'python: {reason}', rust_seconds=tn)
    t = time.perf_counter()
    out = []
    for p in files:
        c = read_gid(p)
        validate_cell(c)
        out.append((c.cell_x, c.cell_y, [(g.model_path, len(g.instances)) for g in c.groups]))
    if use != 'off' and files:
        tp = time.perf_counter() - t
        if got is None:
            rust.record('proxy_cache_read', verdict=f'python: {reason}', python_seconds=tp, rust_seconds=tn)
        else:
            diff = next((str(files[i].name) for i, (a, b) in enumerate(zip(out, got)) if a != b), None)
            rust.record(
                'proxy_cache_read',
                verdict='same' if diff is None else 'DIFFERENT',
                python_seconds=tp,
                rust_seconds=tn,
                files=len(files),
                **({'first_difference': diff} if diff else {}),
            )
    return out


def build_ba2_name(world: str = WORLDSPACE) -> str:
    """The BA2 xLODGen reads a worldspace's proxy NIFs from (in the _generation folder)."""
    return 'FO4GrassLOD_Build.ba2' if world.lower() == WORLDSPACE.lower() else f'FO4GrassLOD_Build_{world}.ba2'


# The plugins that define the game's own worldspaces (when the load order was not read)
_WORLD_PLUGINS = {'commonwealth': 'Fallout4.esm', 'dlc03farharbor': 'DLCCoast.esm', 'nukaworld': 'DLCNukaWorld.esm'}


def world_options_name(world: str = WORLDSPACE, plugin: str = '') -> str:
    """The xLODGen options file of a worldspace (lodgen.options_name), from the plugin that defines it."""
    plugin = plugin or _WORLD_PLUGINS.get(world.lower(), '')
    if not plugin:
        raise ValueError(f'which plugin defines the worldspace {world} is not known; the load order was not read')
    return options_name(Path(plugin).stem, world)


def build_commonwealth(
    gid_dir: str | Path,
    cards: dict[str, CardSpec],
    output_root: str | Path,
    *,
    progress=None,
    workers: str | int = 1,
    worker_ram_reserve: float = 0.20,
    worker_status=None,
    excluded: dict[str, str] | None = None,
    visual: VisualSettings | None = None,
    held_bytes: int = 0,
    ram_seen: int | None = None,
    world: str = WORLDSPACE,
    lod=None,
    plugin: str = '',
    lod8_dir: str | Path | None = None,
) -> BuildSummary:
    """Proxy NIFs, build BA2 and xLODGen options for the cells of worldspace ``world`` (editor ID;
    the files go under naming.world_folder, which must be set to it: naming.use_world).

    ``lod8_dir``: with LOD level LOD4 and LOD8, the cache of the LOD8 level. Its proxies go into the
    same BA2 (naming.proxy_archive_path level 8) and each cell's reference names them in its
    LOD8 model slot; the same folder as ``gid_dir`` gives the LOD8 slot the LOD4 proxy.

    ``excluded`` ({model key: reason}) lists models left out of the build; their
    placements are counted in ``excluded_instances`` and get no geometry. ``held_bytes``:
    memory that something running alongside takes (Auto workers leave it free);
    ``ram_seen``: the RAM available as read before it started (workers.available_ram()).
    ``lod``: the
    worldspace's LODSettings (its LOD blocks); ``plugin``: the plugin that defines it, which names
    its options file (lodgen.options_name).
    """
    excluded = dict(excluded or {})
    skip = frozenset(k.lower() for k in excluded)
    root = Path(gid_dir)
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=True)
    found = discover_gid_files(root, world)
    files = found.files
    cells = []
    total_instances = 0
    skipped_instances = 0
    excluded_instances = 0
    counts = []
    look = visual or VisualSettings()
    placed: dict[Path, tuple[tuple[int, int], dict[str, int]]] = {}
    for p, (cell_x, cell_y, groups) in zip(files, _survey_cells(files)):
        if look.material_light:
            per_model: dict[str, int] = {}
            for model_path, n in groups:
                key = model_path.lower()
                if not bypass_model(model_path) and key not in skip:
                    per_model[key] = per_model.get(key, 0) + n
            placed[p] = ((cell_x, cell_y), per_model)
        bypassed = sum(n for model_path, n in groups if bypass_model(model_path))
        left_out = sum(n for model_path, n in groups if not bypass_model(model_path) and model_path.lower() in skip)
        active = sum(n for _, n in groups) - bypassed - left_out
        cells.append((p, CellRef(p.name, cell_x, cell_y), active, bypassed + left_out))
        total_instances += active
        skipped_instances += bypassed
        excluded_instances += left_out
        if active:
            counts.append(active)
    if not cells:
        raise FileNotFoundError(f'No {found.worldspace}*.gid files under {root}')

    named = []
    for p, ref, count, _skipped in cells:
        if count:
            named.append((ba2_norm(proxy_archive_path(ref)), p, ref, count))
    # The LOD8 level: its own proxies from its cache, or the LOD4 ones when it keeps every LOD4 card.
    lod8_models: dict[tuple[int, int], str] = {}
    cells8 = []
    if lod8_dir is not None:
        if Path(lod8_dir).resolve() == root.resolve():
            lod8_models = {(ref.cell_x, ref.cell_y): proxy_archive_path(ref) for _p, ref, count, _s in cells if count}
        else:
            files8 = discover_gid_files(Path(lod8_dir), world).files
            for p, (cell_x, cell_y, groups) in zip(files8, _survey_cells(files8)):
                left = sum(n for model_path, n in groups if bypass_model(model_path) or model_path.lower() in skip)
                active = sum(n for _, n in groups) - left
                ref = CellRef(p.name, cell_x, cell_y)
                cells8.append((p, ref, active, left))
                if active:
                    named.append((ba2_norm(proxy_archive_path(ref, 8)), p, ref, active))
                    lod8_models[(cell_x, cell_y)] = proxy_archive_path(ref, 8)
    level8 = {ba2_norm(proxy_archive_path(ref, 8)) for _p, ref, count, _s in cells8 if count}
    named.sort(key=lambda x: x[0])
    if len({x[0] for x in named}) != len(named):
        raise ValueError('duplicate generated BA2 path')
    lights = block_light(list(placed.values()), {k.lower(): v for k, v in cards.items()}, look, lod) if placed else {}
    jobs = [
        _CellJob(
            i,
            str(p.resolve()),
            name,
            count,
            lights.get(lod_block(ref.cell_x, ref.cell_y, lod)) if placed else None,
        )
        for i, (name, p, ref, count) in enumerate(named)
    ]
    # Cells containing only skipped models need no proxy reference at all.
    refs = [ref for _, ref, count, _ in cells if count]
    total8 = sum(count for _p, _r, count, _s in cells8)

    def choose(threads: bool) -> WorkerSelection:
        return choose_worker_count(
            workers,
            counts or [0],
            reserve_fraction=worker_ram_reserve,
            held_bytes=held_bytes,
            available=ram_seen,
            threads=threads,
        )

    # (the Rust code builds the proxies on threads of this process; the Python build, also the
    # one after a Rust build that gave up, on processes)
    threads = rust.mode() == 'on'
    selection = choose(threads)
    if worker_status:
        worker_status(selection)
    build_ba2 = out / build_ba2_name(world)
    # what each LOD level's cells gave (the counters come in archive order, one cell at a time)
    per_level = {4: {}, 8: {}}
    last: dict = {}

    def count_levels(i, n, name, size, counters):
        if i == 1:  # (a pass from the start: the Python build after a Rust one that gave up)
            for d in (per_level[4], per_level[8], last):
                d.clear()
        level = per_level[8 if name in level8 else 4]
        for k, v in counters.items():
            level[k] = level.get(k, 0) + v - last.get(k, 0)
        last.update(counters)
        if progress:
            progress(i, n, name, size, counters)

    _, counters, used = _write_proxy_ba2(
        build_ba2,
        jobs,
        cards,
        selection,
        progress=count_levels,
        excluded=skip,
        visual=visual,
        processes=(lambda: choose(False)) if threads else None,
    )
    if used is not selection:
        selection = used
        if worker_status:
            worker_status(selection)
    if level8:
        c4 = {k: per_level[4].get(k, 0) for k in counters}
        c8 = {k: per_level[8].get(k, 0) for k in counters}
    else:  # (every cell is LOD4's)
        c4, c8 = dict(counters), {k: 0 for k in counters}
    idx = scan_ba2(build_ba2)
    if len(idx) != len(jobs):
        raise ValueError('BA2 cell count mismatch')
    if (c4['instances'], c8['instances']) != (total_instances, total8):
        raise ValueError('BA2 instance count mismatch')
    # The BA2 contains only cells with at least one retained instance. Skipped-only
    # cells intentionally have no proxy NIF, so their skipped placements cannot be
    # observed by BA2 worker counters. Validate the worker count only against skips
    # from cells that actually entered the BA2, while reporting the global skipped
    # total in BuildSummary below.
    ba2_skipped_instances = sum(skipped for _, _, active, skipped in cells + cells8 if active)
    if counters['skipped_instances'] != ba2_skipped_instances:
        raise ValueError(
            f"BA2 skipped-instance count mismatch: {counters['skipped_instances']} != {ba2_skipped_instances}"
        )
    options = out / world_options_name(world, plugin)
    write_options(options, build_ba2, refs, passthru=look.lod_passthru, lod8=lod8_models if lod8_dir else None)
    if lod8_dir is None:
        lod8 = None
    elif cells8 or not lod8_models:
        lod8 = {
            'cells': sum(1 for _p, _r, count, _s in cells8 if count),
            'instances': c8['instances'],
            'proxy_shapes': c8['shapes'],
            'vertices': c8['vertices'],
            'triangles': c8['triangles'],
            'same_as_lod4': False,
        }
    else:  # (the LOD4 proxies in both slots)
        lod8 = {
            'cells': len(lod8_models),
            'instances': c4['instances'],
            'proxy_shapes': c4['shapes'],
            'vertices': c4['vertices'],
            'triangles': c4['triangles'],
            'same_as_lod4': True,
        }
    return BuildSummary(
        gid_cells=len(cells),
        instances=c4['instances'],
        unique_models=len(cards),
        billboard_textures=0,
        proxy_shapes=c4['shapes'],
        vertices=c4['vertices'],
        triangles=c4['triangles'],
        lod8=lod8,
        build_ba2_bytes=build_ba2.stat().st_size,
        elapsed_seconds=0.0,
        worker_selection=selection.to_dict(),
        skipped_instances=skipped_instances,
        triangle_instances=c4['triangle_instances'],
        mixed_instances=c4['mixed_instances'],
        quad_instances=c4['quad_instances'],
        skipped_worldspace_files=dict(found.other_worldspaces),
        skipped_unrecognised_gid_files=found.unrecognised,
        excluded_models=excluded,
        excluded_instances=excluded_instances,
        options_files=[options.name],
    )


# Memory LOD density holds while it runs, per grass card and per byte of the cache it reads
# (measured on a full Commonwealth cache: about 430 bytes per card at its peak).
LOD_DENSITY_BYTES_PER_CARD = 480
LOD_DENSITY_BYTES_PER_CACHE_BYTE = 1.2
# a card is a blade of the cache: 16 half floats or more (for a run's estimate before its
# cards are counted, an upper bound of them)
CACHE_BYTES_PER_CARD = 32


def lod_radii(meshes: dict) -> dict[str, float]:
    """LOD density's footprint radius per grass model (lower case) of {model: SourceMesh}."""
    return {m.lower(): footprint_radius(mesh) for m, mesh in meshes.items() if not bypass_model(m)}


class _LodRun:
    """One run of thin_cache on a thread of its own: the folder and radii it was started with,
    and what it gave. ``counted`` is set as soon as the cards are chosen and counted (or the
    run failed); the thread then still writes the LOD's copy of the cache. With ``after`` (another
    run) it starts once that one has chosen its cards: one worldspace's LOD density at a time.
    ``held_estimate``: the memory it may hold meanwhile (from its cache's size).

    With LOD level LOD4 and LOD8 the thread then thins the LOD4 copy (or the cache, with LOD4 at
    100 %) again for LOD8, to LOD8 density of the cache's cards: ``folder8`` is the LOD8 level's
    cache once the thread has ended (the LOD4 one when LOD8 keeps as many cards), ``report8``
    what the second run did. ``chosen`` is set when every level's cards are chosen."""

    def __init__(
        self,
        gid_dir,
        out: Path,
        radii: dict[str, float],
        look: VisualSettings,
        world: str = WORLDSPACE,
        after: _LodRun | None = None,
    ):
        self.gid_dir = str(gid_dir)
        self.world = world
        self.radii = dict(radii)
        self.report = None
        self.masks = None
        self.error: BaseException | None = None
        self.seconds = 0.0  # until the cards were counted
        self.write_seconds = 0.0
        self.counted = threading.Event()
        self.chosen = threading.Event()
        self.lod4 = look.thinning
        self.report8 = None
        self.folder8: str | None = None
        self.seconds8 = 0.0
        settings = ThinSettings.from_visual(look)
        self._held: int | None = None

        def run():
            if after is not None:
                after.chosen.wait()
            t = time.perf_counter()

            def counted(report, masks):
                self.report, self.masks = report, masks
                self.seconds = time.perf_counter() - t
                self.counted.set()

            try:
                if self.lod4:
                    thin_cache(gid_dir, out, self.radii, settings, log=None, counted=counted, worldspace=world)
                    self.write_seconds = time.perf_counter() - t - self.seconds
                else:
                    self.counted.set()
                if look.lod8:
                    t8 = time.perf_counter()
                    source = out if self.lod4 else gid_dir
                    share = look.lod8_share / 100.0
                    if self.lod4:  # (a share of the cache's cards, taken from the LOD4 ones)
                        share = share * self.report.cards / max(1, self.report.kept)
                    if share < 1.0 - 1e-9:
                        out8 = Path(out).parent / lod_folder(world, 8)
                        self.report8, _ = thin_cache(
                            source,
                            out8,
                            self.radii,
                            replace(settings, density=share),
                            log=None,
                            worldspace=world,
                        )
                        self.folder8 = str(out8)
                    else:
                        self.folder8 = str(source)
                    self.seconds8 = time.perf_counter() - t8
            except BaseException as e:  # handed to _LodDensity.finish() or written()
                self.error = e
                if not self.counted.is_set():
                    self.seconds = time.perf_counter() - t
            finally:
                self.counted.set()
                self.chosen.set()

        self.thread = threading.Thread(target=run, name='lod-density', daemon=True)
        self.thread.start()

    @property
    def held_estimate(self) -> int:
        """The memory it may hold while it runs, from its cache's size (worked out when asked)."""
        if self._held is None:
            # (the sizes the folder's listing gives)
            cache = sum(discover_gid_files(self.gid_dir, self.world).sizes)
            self._held = int(
                cache / CACHE_BYTES_PER_CARD * LOD_DENSITY_BYTES_PER_CARD + cache * LOD_DENSITY_BYTES_PER_CACHE_BYTE
            )
        return self._held

    def matches(self, gid_dir, radii: dict[str, float], placed=None, world: str = WORLDSPACE) -> bool:
        """Whether this run is that of ``radii`` on ``gid_dir`` (``world``'s cache). ``placed``: the
        models the cache places (lower case); a radius for a model it does not place changes nothing."""
        if self.gid_dir != str(gid_dir) or self.world.lower() != world.lower():
            return False
        if placed is None:
            return self.radii == radii

        def used(r):
            return {m: v for m, v in r.items() if m in placed and v and v > 0}

        return used(self.radii) == used(radii)


def start_lod_density_early(
    gid_dir,
    stage: Path,
    meshes: dict,
    look: VisualSettings,
    status=None,
    world: str = WORLDSPACE,
    after: _LodRun | None = None,
) -> _LodRun | None:
    """LOD density started before the grass assets are staged (as soon as a
    generated cache is ready): it needs only the cache and the meshes' footprints.
    _LodDensity takes the run over if the build's models turn out the same (a model can still be
    left out for a missing material or texture). ``after``: see _LodRun."""
    if not (look.thinning or look.lod8_thinning):
        return None
    if status:
        status('staging', _lod_density_start_text(look))
    return _LodRun(gid_dir, Path(stage) / lod_folder(world), lod_radii(meshes), look, world, after=after)


def _lod_density_start_text(look: VisualSettings) -> str:
    if look.lod8:
        return (
            f'LOD4 density {look.lod4_share:g}% and LOD8 density {look.lod8_share:g}%: choosing which grass cards '
            'each LOD level keeps'
        )
    return f'LOD density {look.lod4_share:g}%: choosing which grass cards the LOD keeps'


class _LodDensity:
    """LOD density on a thread of its own, so it runs alongside the first billboard
    renders, or from the asset staging on (``early``); ``finish()`` waits
    for it and applies what it chose. Below 100 % it writes the LOD's thinned copy of the cache
    to ``<stage>/LodGrass`` and counts each model's placements from it (the billboard variants
    rank the models by them). With LOD level LOD4 and LOD8 it also writes the LOD8 level's
    copy (``<stage>/LodGrass8``, see _LodRun); ``folder8`` is the cache the LOD8 proxies are
    built from."""

    def __init__(
        self,
        gid_dir,
        stage: Path,
        staged: StagedAssets,
        look: VisualSettings,
        status=None,
        early: _LodRun | None = None,
        world: str = WORLDSPACE,
        found=None,
    ):
        self.folder = gid_dir
        self.world = world
        self.stage = Path(stage)
        self.staged = staged
        self.look = look
        self.status = status
        self.run: _LodRun | None = None
        self.held_bytes = 0
        self.done = False
        self.early = False
        self.told8 = False
        if not (look.thinning or look.lod8_thinning):
            return
        radii = {
            m.lower(): footprint_radius(mesh)
            for m, mesh in staged.meshes.items()
            if not bypass_model(m) and m not in staged.excluded
        }
        cards = sum(int(n) for m, n in (staged.placements or {}).items() if m.lower() in radii)
        # (the sizes the folder's listing gives; ``found``: that listing, if made already)
        cache = sum((found if found is not None else discover_gid_files(gid_dir, world)).sizes)
        self.held_bytes = int(cards * LOD_DENSITY_BYTES_PER_CARD + cache * LOD_DENSITY_BYTES_PER_CACHE_BYTE)
        if early is not None:
            placed = {m.lower() for m in staged.placements} if staged.placements else None
            if early.matches(gid_dir, radii, placed, world):
                self.run = early
                self.early = True
                return
            # Other models than the build's (one was left out): not this build's LOD. It writes
            # the same folder, so it is waited for before the run that counts.
            early.thread.join()
            if status:
                status('staging', 'LOD density: a grass model was left out, so it starts again')
        elif status:
            status('staging', _lod_density_start_text(look))
        self.run = _LodRun(gid_dir, self.stage / lod_folder(world), radii, look, world)

    @property
    def active(self) -> bool:
        return self.run is not None

    @property
    def report(self):
        return self.run.report if self.run else None

    @property
    def masks(self):
        return self.run.masks if self.run else None

    @property
    def report8(self):
        return self.run.report8 if self.run else None

    @property
    def folder8(self) -> str | None:
        """The cache the LOD8 proxies are built from (after ``written()``); None without LOD8."""
        if not self.look.lod8:
            return None
        if self.run is None:  # (LOD4 and LOD8 keep every card)
            return str(self.folder)
        return self.run.folder8

    @property
    def seconds(self) -> float:
        """Until the cards were counted (what the variant plan waits for)."""
        return self.run.seconds if self.run else 0.0

    def waits(self) -> bool:
        """True while ``finish`` would still wait for the cards to be counted."""
        return self.run is not None and not self.done and not self.run.counted.is_set()

    def held_now(self) -> int:
        """The memory it holds while it runs (an estimate), 0 once it is done."""
        return self.held_bytes if self.run is not None and self.run.thread.is_alive() else 0

    def finish(self) -> None:
        """Wait until LOD density has chosen and counted the cards, and apply the counts (once;
        later calls do nothing). The LOD's copy of the cache may still be written: ``written()``."""
        if self.run is None or self.done:
            return
        self.run.counted.wait()
        if self.run.error is not None:
            self.run.thread.join()
            raise self.run.error
        self.done = True
        report = self.report
        if report is None:  # (LOD4 keeps every card; only LOD8 is thinned)
            return
        self._say(report.text('LOD4 density' if self.look.lod8 else 'LOD density'))
        self.staged.placements = {
            k: int(report.by_model.get(k.lower(), {}).get('kept', n)) for k, n in (self.staged.placements or {}).items()
        }
        self.folder = str(self.stage / lod_folder(self.world))

    def _say(self, text: str) -> None:
        if self.status:
            self.status('staging', text)
        else:
            print(text, flush=True)

    def written(self) -> None:
        """Wait until the LOD's copies of the cache are written (``finish()`` first)."""
        self.finish()
        if self.run is not None:
            self.run.thread.join()
            if self.run.error is not None:
                raise self.run.error
            if self.run.report8 is not None and not self.told8:
                self.told8 = True
                r4 = self.run.report
                self._say(self.run.report8.text('LOD8 density', of=r4.cards if r4 is not None else None))


class _InOrder:
    """Work on a thread of its own, in the order it is given: a worldspace's Compare-view
    patches, written beside the bake instead of on its path (0.4-0.5 s before the variant plan,
    and as long again after the bake). ``join`` waits for all of it and raises its
    first error; ``seconds``: how long the work took."""

    def __init__(self, name: str = 'viewer-patches'):
        self._pool = ThreadPoolExecutor(1, thread_name_prefix=name)
        self._futures: list = []
        self.seconds = 0.0

    def submit(self, fn, *args, **kwargs) -> None:
        def timed():
            t = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - t

        self._futures.append(self._pool.submit(timed))

    def join(self) -> None:
        try:
            for f in self._futures:
                f.result()
        finally:
            self._futures = []
            self._pool.shutdown(wait=True)


def _write_viewer_patches(
    viewer_root: Path,
    gid_dir,
    staged: StagedAssets,
    look: VisualSettings,
    counts: dict | None = None,
    *,
    masks: dict | None = None,
    world: str = WORLDSPACE,
    cells: dict | None = None,
) -> int:
    """For the 3D preview's Compare view: per model, placements from the grass cache cell
    where it is densest (viewerdata.patch). Returns how many were written. A model without
    such a cell (or whose cell cannot be read) gets none; the preview says so. ``counts``:
    billboard variants per model as the bake chose them, else what a texture of its own holds
    for the minimum (row_fill).
    ``masks`` (LOD density): per cache file, which placements the LOD keeps. ``cells``
    (optional): the cells read so far, kept for the next call on the same cache."""
    written = 0
    cells = {} if cells is None else cells
    try:
        files = {Path(f).name.lower(): Path(f) for f in discover_gid_files(gid_dir, world).files}
    except OSError:
        return 0
    for model, mesh in staged.meshes.items():
        name = getattr(staged, 'densest_cells', {}).get(model.lower(), '').lower()
        if name not in files or bypass_model(model):
            continue
        try:
            if name not in cells:
                cells[name] = read_gid(files[name])
            data = viewerdata.patch(
                cells[name],
                model,
                (counts or {}).get(model, row_fill(look.variant_count)),
                _terrain_for(model, mesh, staged, look),
                keep=(masks or {}).get(name),
            )
            if data:
                viewerdata.write_patch(viewer_root, model, data)
                written += 1
        except (OSError, ValueError):
            continue
    return written


def _preview_planes(model: str, card: CardSpec) -> list[dict]:
    """The card of one placement for the WebUI 3D preview; textures by file name, as in 'texture' events."""
    planes = []
    for p in card_preview(model, card):
        planes.append(
            {
                'plane': p['plane'],
                'file': PureWindowsPath(p['texture']).name,
                'positions': [[round(c, 4) for c in v] for v in p['positions']],
                'uvs': [[round(c, 6) for c in v] for v in p['uvs']],
                'normals': [[round(c, 5) for c in v] for v in p['normals']],
                'triangles': p['triangles'],
                # What the lit preview needs to compute the Normal bake itself.
                'tangent': [round(c, 6) for c in p['tangent']],
                'position_uv': [[round(c, 6) for c in v] for v in p['position_uv']],
                'tile_uvs': [[round(c, 6) for c in v] for v in p['tile_uvs']],
                'tile': [round(c, 8) for c in p['tile']],
                'field': p['field']
                and {'aspect': round(p['field']['aspect'], 6), 'profile': [round(x, 6) for x in p['field']['profile']]},
            }
        )
    return planes


def _inventory_event(inventory: dict[str, tuple[str, int]], quality: str) -> dict:
    """The 'models' event: every model the grass cache places, with its placement count.

    ``views`` lists the views every model gets at this quality, in the order they are
    baked. It is empty for Low and Medium, whose one view depends on the model.
    """
    models = [
        {
            'model': key,
            'file': PureWindowsPath(path).name,
            'path': path,
            'instances': int(count),
            'skipped': bool(bypass_model(key)),
        }
        for key, (path, count) in inventory.items()
    ]
    retained = sum(1 for m in models if not m['skipped'])
    return {
        'type': 'models',
        'quality': quality,
        'views': list(fixed_views(quality)),
        'textures_total': retained * quality_texture_count(quality),
        'models': models,
    }


def _report_excluded(model: str, reason: str, events=None) -> None:
    """Tell the user that one model is left out of the build, and why."""
    print(f'WARNING: left out of the build: {model}: {reason}', flush=True)
    if events:
        events({'type': 'excluded', 'model': model, 'reason': reason})


# Memory the atlas takes while it is composed, compressed and checked, per atlas texel: its
# diffuse, smooth/spec and normal mip chains, each texture's own chains and the compressed
# payloads (about 20 bytes; counted with room).
ATLAS_BYTES_PER_TEXEL = 24


def _alongside_part(seconds: float, started: float, bake_end: float) -> float:
    """The part of the proxy build (``seconds`` from ``started``) done before the bake ended at
    ``bake_end``: all of it when it finished first. The rest is the build's time after the bake."""
    return min(seconds, max(0.0, bake_end - started))


class _ProxiesAlongside:
    """The proxy build on a thread of its own, started as soon as the atlas layout is planned
    , so it runs while the atlas is composed, compressed and checked. What it
    reports (the worker choice, progress) is held back until ``open()``, so the log keeps its
    order: the billboards' last lines first."""

    def __init__(self):
        self.thread = None
        self.result = None
        self.error: BaseException | None = None
        self.started = 0.0
        self.seconds = 0.0
        self._lock = threading.RLock()
        self._open = False
        self._held: list = []

    def gate(self, fn):
        if fn is None:
            return None

        def call(*a, **k):
            with self._lock:
                if not self._open:
                    self._held.append((fn, a, k))
                    return
                fn(*a, **k)

        return call

    def start(self, build) -> None:
        def run():
            try:
                self.result = build()
            except BaseException as e:  # handed over by join()
                self.error = e
            finally:
                self.seconds = time.perf_counter() - self.started

        self.started = time.perf_counter()
        self.thread = threading.Thread(target=run, name='proxies', daemon=True)
        self.thread.start()

    def open(self) -> None:
        with self._lock:
            for fn, a, k in self._held:
                fn(*a, **k)
            self._held.clear()
            self._open = True

    def join(self):
        self.open()
        self.thread.join()
        if self.error is not None:
            raise self.error
        return self.result


def _write_rust_parity(out: Path, report: dict) -> None:
    """The Rust code's part of parity_report.json: added to what staging wrote
    there (the game files' check), or a file of its own."""
    from . import resources as res_mod

    path = out / res_mod.REPORT_NAME
    try:
        d = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    except (OSError, ValueError):
        d = {}
    d['rust'] = report
    try:
        path.write_text(json.dumps(d, indent=2) + '\n', encoding='utf-8')
    except OSError as e:
        print(f'[rust] WARNING: {path.name} not written ({e})', flush=True)


def _world_view(staged: StagedAssets, world: str) -> StagedAssets:
    """The staged assets as one worldspace's LOD sees them: its models, its cache's counts."""
    wc = staged.worlds[world]
    keys = set(wc.placements)
    return replace(
        staged,
        meshes={m: v for m, v in staged.meshes.items() if m.lower() in keys},
        excluded={m: r for m, r in staged.excluded.items() if m.lower() in keys},
        placements=dict(wc.placements),
        brightness=wc.brightness,
        densest_cells=wc.densest_cells,
    )


def _totals_event(summary: BuildSummary, parts: list) -> dict:
    """The WebUI's Mesh statistics at the end of a build: the meshes of every grass model once
    (a model several worldspaces use has the same billboards in each), and the triangles and vertices of every LOD level together (LOD4 and LOD8
    with LOD level ticked)."""
    unique: dict = {}
    for _w, _s, bakes in parts:
        for model, bake in bakes.items():
            unique.setdefault(model.lower(), bake)
    views = [v for bake in unique.values() for v in bake.views]
    triangle_meshes = sum(1 for v in views if v.shape == 'triangle')
    lod8 = summary.lod8 or {}
    return {
        'type': 'totals',
        'instances': summary.instances,
        'skipped_instances': summary.skipped_instances,
        'excluded_models': len(summary.excluded_models),
        'excluded_instances': summary.excluded_instances,
        'vertices': summary.vertices + int(lod8.get('vertices', 0)),
        'triangles': summary.triangles + int(lod8.get('triangles', 0)),
        'triangle_meshes': triangle_meshes,
        'quad_meshes': len(views) - triangle_meshes,
        'lod_levels': '4+8' if summary.lod8 else '4',
    }


def _world_entry(world: str, s: BuildSummary, plugin: str, out: Path, staged=None) -> dict:
    """A worldspace's part of build_summary.json (``worldspaces``): its counts, the LOD blocks
    its lighting used, and (with Cache generation / culling) those steps' seconds."""
    from .worldspaces import KNOWN_NAMES

    wc = (getattr(staged, 'worlds', None) or {}).get(world)
    lod = getattr(wc, 'lod', None)
    gen = (getattr(staged, 'generation_reports', None) or {}).get(world) or {}
    cull = (getattr(staged, 'cull_reports', None) or {}).get(world) or {}
    return {
        'worldspace': world,
        'name': KNOWN_NAMES.get(world.lower(), world),
        'plugin': plugin,
        'options_file': world_options_name(world, plugin),
        'build_ba2': str((out / '_generation' / build_ba2_name(world)).resolve()),
        # the LOD blocks of the per-block lighting: from LODSettings, or every 4 cells from 0, 0
        'lod_blocks': (
            {'from': 'LODSettings', 'sw_cell': [lod.sw_x, lod.sw_y], 'stride': lod.stride}
            if lod is not None
            else {'from': 'every 4 cells from 0, 0'}
        ),
        **({'generation_seconds': gen['seconds']} if 'seconds' in gen else {}),
        **({'cull_seconds': cull['seconds'], 'grass_culled': cull.get('culled', 0)} if 'seconds' in cull else {}),
        'gid_cells': s.gid_cells,
        'instances': s.instances,
        'skipped_instances': s.skipped_instances,
        'excluded_instances': s.excluded_instances,
        'unique_models': s.unique_models,
        'billboard_textures': s.billboard_textures,
        'proxy_shapes': s.proxy_shapes,
        'vertices': s.vertices,
        'triangles': s.triangles,
        'build_ba2_bytes': s.build_ba2_bytes,
        'atlas': s.atlas,
        'bc7_check': s.bc7_check,
        'lod_thinning': s.lod_thinning,
        **({'lod8': s.lod8} if s.lod8 is not None else {}),
        'timings': s.timings,
    }


def _metered(build):
    """run_full_build's progress bar: ``on_progress`` becomes a progress.Meter, which stops
    (emits no more) once the build returns or fails."""

    @functools.wraps(build)
    def run(*args, on_progress=None, **kwargs):
        meter = _progress.Meter(on_progress) if on_progress else _progress.NoMeter()
        try:
            return build(*args, meter=meter, **kwargs)
        finally:
            meter.close()

    return run


def _gpu_installed() -> bool:
    from . import gpu_render

    return gpu_render.installed()


@_metered
def run_full_build(
    fo4edit_exe: str | Path,
    copy_script: str | Path,
    gid_dir: str | Path,
    output_root: str | Path,
    *,
    progress=None,
    status=None,
    workers: str | int = 'auto',
    worker_ram_reserve: float = 0.20,
    worker_status=None,
    billboard_progress=None,
    quality: str | None = None,
    adaptive_geometry: bool = True,
    triangle_allowance: float = TRIANGLE_ALLOWANCE,
    base_size: int = DEFAULT_BASE_SIZE,
    detail_strength: float = DEFAULT_DETAIL_STRENGTH,
    lod_grass_brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS,
    events=None,
    generate_gid: bool = False,
    game_ini_dir: str | Path | None = None,
    cull_grass: bool = False,
    cull_config: str | Path | None = None,
    cull_sealed: bool = False,
    cull_hidden: bool = False,
    visual: VisualSettings | None = None,
    renderer: str = 'cpu',
    resource_reader: str = 'check',
    rust: str = 'check',
    worlds=None,
    meter=None,
) -> BuildSummary:
    """Stage, bake and build. With ``generate_gid`` the grass cache is generated
    from the load order into ``<output>/_staging/GeneratedGrass`` and ``gid_dir`` is ignored.
    Both cache folders hold only .gid files; their reports are written to ``<output>``.
    With ``cull_grass`` grass inside objects is removed from the cache first; the
    culled copy goes to ``<output>/Runtime/Grass`` (shipped with the LOD) and ``cull_config`` may name a
    GrassControl.ini-style settings file; ``cull_sealed`` also removes the grass in sealed spaces
    (inside buildings that cannot be entered and inside rocks), and with it ``cull_hidden`` the covered
    grass that sees almost none of the sky. ``events`` (optional) receives what a live view needs:
    'models' once the grass cache is read, then the ``bake_runtime_textures`` events,
    then 'totals' with the finished build's counts.

    ``worlds``: the worldspaces (editor IDs, a list or a comma-separated string) that get grass
    LOD, the Commonwealth by default. Each gets its own LOD density, textures (atlas),
    proxies, build BA2 and xLODGen options file; generated and culled caches include their
    child worldspaces (no LOD). With more than one, the summary adds them all up and lists
    each in ``worldspaces``; the atlas, LOD density and BC7 check fields are the first one's.

    ``quality`` is as in ``bake_runtime_textures``. ``renderer`` defaults to the CPU here, whose
    output does not depend on the graphics card; the CLI and the WebUI default to the GPU.

    ``on_progress(percent, text, phase)`` (optional; _metered makes it the ``meter``): the
    progress bar (progress.Meter), from 0 to 99 % and never back, and what the build does
    now. ``status(phase, message)`` gets what the log should say on the way (the GPU used,
    the atlas built, the LOD density's report, ...)."""
    from .worldspaces import KNOWN_NAMES, normalize_selection

    t0 = time.perf_counter()
    worlds = normalize_selection(worlds)
    out = Path(output_root)
    stage = out / '_staging'
    runtime = out / 'Runtime'
    quality = resolve_quality(quality)
    from . import rust as rust_code

    rust_code.configure(rust)
    rust_code.parity_reset()
    gid_listings(reset=True)  # (the cache folders' listings: their time in the summary)
    # (the worker processes started from here on write this worldspace's files)
    naming.use_world(worlds[0])
    if str(renderer).lower() == 'gpu':
        # this process's GPU device and pipelines, made while staging runs: the bake
        # asks for them first thing (gpu_render.available waits for this if it is not done)
        from . import gpu_render

        threading.Thread(target=gpu_render.available, name='gpu-start', daemon=True).start()
    if base_size not in BASE_SIZES:
        raise ValueError(f'billboard base size must be one of {BASE_SIZES}, got {base_size}')
    if not 1.0 <= float(triangle_allowance) <= 5.0:
        raise ValueError(f'triangle allowance must be between 1.00 and 5.00, got {triangle_allowance}')
    if not 0.0 <= float(detail_strength) <= 3.0:
        raise ValueError(f'detail strength must be between 0.0 and 3.0, got {detail_strength}')
    if not BRIGHTNESS_MIN <= float(lod_grass_brightness) <= BRIGHTNESS_MAX:
        raise ValueError(
            f'Brightness must be between {BRIGHTNESS_MIN:g}% and {BRIGHTNESS_MAX:g}%, got {lod_grass_brightness}'
        )
    # Output\Runtime starts empty: the earlier build's textures and culled cache and
    # xLODGen's LOD go, so xLODGen's output in it is always this build's
    from .staging import reset_runtime

    left = reset_runtime(runtime)
    if left:
        shown = ', '.join(str(f.relative_to(runtime)) for f in left[:5]) + (', ...' if len(left) > 5 else '')
        print(
            f'WARNING: {len(left)} file{"s" if len(left) != 1 else ""} in Output\\Runtime could not be removed '
            f'(open in another program?) and stay{"s" if len(left) == 1 else ""}: {shown}',
            flush=True,
        )
    # The progress bar: every step's estimated cost, refined as the build learns the sizes.
    meter = meter or _progress.NoMeter()
    gpu_likely = str(renderer).lower() == 'gpu' and _gpu_installed()
    reads_order = bool(generate_gid or cull_grass or len(worlds) > 1)
    with_xedit = resource_reader != 'own'
    if reads_order or with_xedit:
        meter.expect('load', 1.5)
    for w in worlds:
        if generate_gid:
            meter.expect(f'gen:{w}', _progress.est_generate(_progress.guess_cells(w)))
        if cull_grass:
            meter.expect(f'cull:{w}', _progress.est_cull(_progress.guess_cells(w)))
    meter.expect('assets', _progress.est_assets(_progress.DEFAULT_MODELS + 8 * (len(worlds) - 1)))
    for w in worlds:
        meter.expect(f'world:{w}', _progress.est_world(_progress.DEFAULT_MODELS, _progress.guess_cells(w), gpu_likely))
    meter.expect('finish', 1.0)
    if reads_order or with_xedit:
        meter.begin(
            'load',
            ('Starting xEdit and reading the load order' if reads_order else 'Starting xEdit')
            if with_xedit
            else 'Reading the load order',
            'staging',
        )
    on_inventory = (lambda inventory: events(_inventory_event(inventory, quality))) if events else None
    extra = {'generate': GenerateRequest(str(game_ini_dir or ''), workers, report_dir=str(out))} if generate_gid else {}
    if worlds != (WORLDSPACE,):
        extra['worlds'] = worlds
    # The culled cache ships in Runtime\Grass (the game reads it as well); a stale one from an
    # earlier culled build is removed so it cannot ship with a build that did not cull.
    runtime_grass = runtime / 'Grass'
    if resource_reader != 'check':
        # where the game files come from; see resources.py
        extra['resources'] = resource_reader
    if not isinstance(meter, _progress.NoMeter):
        extra['meter'] = meter
    if cull_grass:
        extra['cull'] = CullRequest(
            str(cull_config or ''),
            workers,
            target_dir=str(runtime_grass),
            report_dir=str(out),
            sealed=cull_sealed,
            hidden=bool(cull_hidden and cull_sealed),
        )
        if generate_gid:
            extra['on_culled'] = lambda world, cache_dir, meshes: on_culled(world, cache_dir, meshes)
    elif not (gid_dir and Path(gid_dir).resolve() == runtime_grass.resolve()):
        clear_gid_folder(runtime_grass)
    timings: dict = {}
    look = visual or VisualSettings()
    # LOD density: the LOD is built from a thinned copy of the cache (the game's cache is
    # untouched). It starts as soon as the grass meshes are read, while their materials and
    # textures are still staged.
    # {worldspace (lower case): its LOD density started early}, in the order they run
    early_lod: dict = {}
    early_bake = _EarlyBakePool()
    dropping = _InOrder('bake-caches')  # (the bake's caches, removed beside the build's end)
    lod_worlds = {w.lower(): w for w in worlds}

    def start_early(world, cache_dir, meshes):
        # one worldspace's LOD density at a time: each starts once the one before has counted
        key = world.lower()
        if key not in lod_worlds or key in early_lod:
            return
        before = next(reversed(early_lod.values()), None) if early_lod else None
        early_lod[key] = start_lod_density_early(
            cache_dir, stage, meshes, look, None if early_lod else status, lod_worlds[key], after=before
        )

    def on_culled(world, cache_dir, meshes):
        # (with generation and culling: as soon as the worldspace is culled, while the others
        # are culled and the assets staged)
        start_early(world, cache_dir, meshes)

    def on_workers_free():
        # the bake's workers start as soon as staging's have ended, on a thread, while the assets
        # are staged, so they are ready when the first bake begins
        early_bake.start_beside(workers, renderer)

    def on_meshes(cache_dir, meshes):
        # (the cache is final for every worldspace: those not started yet, in their order)
        listed = discover_gid_worlds(cache_dir, worlds)
        for w in worlds:
            if listed[w].files:
                start_early(w, cache_dir, meshes)
        if not early_bake.asked:  # (a staging that did not say when its workers ended)
            early_bake.start_beside(workers, renderer)

    try:
        staged = stage_active_assets(
            fo4edit_exe,
            copy_script,
            gid_dir or '',
            stage,
            on_inventory=on_inventory,
            on_meshes=on_meshes,
            on_workers_free=on_workers_free,
            **extra,
        )
    except BaseException:
        early_bake.close()
        raise
    timings['staging'] = time.perf_counter() - t0
    timings.update({f'staging_{k}': v for k, v in (getattr(staged, 'timings', None) or {}).items()})
    gid_dir = getattr(staged, 'gid_dir', '') or gid_dir
    cull_report = getattr(staged, 'cull_report', None)
    built = list(staged.worlds) or [worlds[0]]
    several = len(built) > 1
    # (the worldspaces' bands with what staging found: their models and cells)
    meter.drop_all('load', 'gen:', 'cull:', 'assets')
    listed = _listing(staged, gid_dir, built)
    for w in built:
        wc = staged.worlds.get(w)
        meter.expect(
            f'world:{w}',
            _progress.est_world(
                len(wc.placements) if wc is not None else len(staged.meshes), len(listed[w].files), gpu_likely
            ),
        )
    # several worldspaces: one set of bake workers serves every bake
    bake_pool = _SharedBakePool(early_bake) if several else early_bake
    # several worldspaces: a model's renders are made once
    share = _SharedRenders.plan(stage / SHARED_RENDERS_DIR, staged, built, look) if several else None
    for model, reason in staged.excluded.items():
        _report_excluded(model, reason, events)
    billboard_worker_info = {}
    failed: dict[str, str] = {}
    entries: list[dict] = []
    parts: list[tuple[str, BuildSummary, dict]] = []  # (worldspace, summary, its bakes)

    def world_build(index: int, world: str):
        """One worldspace's LOD: LOD density, billboards (atlas), proxies."""
        naming.use_world(world)
        view = _world_view(staged, world) if several else staged
        wc = staged.worlds.get(world)
        tag = f'{KNOWN_NAMES.get(world.lower(), world)}: ' if several else ''

        def say(phase, text):
            if status:
                status(phase, tag + text)

        with_atlas = bool(look.build_atlas)
        meter.begin(
            f'world:{world}',
            KNOWN_NAMES.get(world.lower(), world) if several else '',
            'billboards',
            parts=(
                {'renders': 0.3, 'variations': 0.1, 'textures': 0.3, 'atlas': 0.05, 'proxies': 0.25}
                if with_atlas
                else {'textures': 0.75, 'proxies': 0.25}
            ),
            sep=': ',
        )
        meter.detail('rendering the billboards')

        def bake_progress(stage, i, n, model):
            if stage == 'render':
                meter.part('renders', i, n, f"rendering the billboards, {_progress.counted(i, n, 'models')}")
            elif stage == 'variations':
                meter.part('renders', 1)
                meter.part('variations', i, n, f"more billboard variations, {_progress.counted(i, n, 'models')}")
            elif stage == 'wait':
                meter.part('renders', 1)
                meter.detail('waiting for LOD density')
            elif stage == 'write':
                meter.part('renders', 1)
                meter.part('variations', 1)
                meter.detail('writing the billboard textures')
            elif stage == 'bake':
                meter.part('textures', i, n, f"writing the billboard textures, {_progress.counted(i, n, 'models')}")
            elif stage == 'atlas':
                meter.part('textures', 1)
                meter.part('atlas', i, n, 'writing the texture atlas' if i < n else None)
            if billboard_progress is not None and stage == 'bake':
                billboard_progress(stage, i, n, model)

        proxies_told: list = []

        def proxy_progress(fn):
            def call(i, n, name, size, c):
                proxies_told[:] = [True]
                meter.part('proxies', i, n, f"building the proxy meshes, {_progress.counted(i, n, 'cells')}")
                if fn is not None:
                    fn(i, n, name, size, c)

            return call

        early = early_lod.get(world.lower())
        lod = _LodDensity(
            gid_dir,
            stage,
            view,
            look,
            say if status else None,
            early=early,
            world=world,
            found=_listing(staged, gid_dir, [world])[world],
        )

        def others_held() -> int:
            # (the other worldspaces' LOD density, started early, while it runs)
            return sum(
                r.held_estimate
                for k, r in early_lod.items()
                if k != world.lower() and r is not None and r.thread.is_alive()
            )

        atlas_info: dict = {}
        # The Compare view's patches, beside the bake (joined before the next worldspace's)
        patches = _InOrder()
        patch_cells: dict = {}
        if not lod.active:
            patches.submit(
                _write_viewer_patches, stage / 'Preview', gid_dir, view, look, world=world, cells=patch_cells
            )

        def lod_done():
            # The variant plan ranks the models by the cards the LOD keeps; the Compare view
            # shows them.
            if lod.active and not lod.done:
                lod.finish()
                patches.submit(
                    _write_viewer_patches,
                    stage / 'Preview',
                    gid_dir,
                    view,
                    look,
                    masks=lod.masks,
                    world=world,
                    cells=patch_cells,
                )

        if index == 0 and status and str(renderer).lower() == 'gpu':
            from . import gpu_render

            ok, what = gpu_render.available()
            status(
                'billboards',
                f'Billboard renders on the GPU: {what}' if ok else f'GPU not available ({what}); rendering on the CPU',
            )
        # The proxies need only the finished cards (and the LOD's cache): they are built while the
        # atlas is written.
        alongside = _ProxiesAlongside()
        plugin = wc.plugin if wc is not None else ''
        lod_settings = wc.lod if wc is not None else None

        def proxies(folder, final_cards, progress_fn, status_fn, excluded_now, held=0, seen=None):
            return build_commonwealth(
                folder,
                final_cards,
                out / '_generation',
                progress=progress_fn,
                workers=workers,
                worker_ram_reserve=worker_ram_reserve,
                worker_status=status_fn,
                excluded=excluded_now,
                visual=visual,
                held_bytes=held,
                ram_seen=seen,
                world=world,
                lod=lod_settings,
                plugin=plugin,
                lod8_dir=lod.folder8,
            )

        def on_cards(final_cards, atlas_size):
            lod_done()
            lod.written()  # (the proxies read the LOD's copy of the cache)
            excluded_now = {**view.excluded, **{m: r for m, r in failed.items() if m in view.meshes}}
            held = int(atlas_size[0]) * int(atlas_size[1]) * ATLAS_BYTES_PER_TEXEL + others_held()
            # (read now, before the atlas is composed: the proxies choose their workers after
            # reading the cache, when the atlas may already have taken some of what ``held`` counts)
            seen = available_ram()
            alongside.start(
                lambda: proxies(
                    lod.folder,
                    final_cards,
                    proxy_progress(alongside.gate(progress)),
                    alongside.gate(worker_status),
                    excluded_now,
                    held,
                    seen,
                )
            )

        t_bake = time.perf_counter()
        bake_timings: dict = {}
        if share is not None:
            share.begin(index)
        try:
            cards, bills = bake_runtime_textures(
                view,
                stage,
                runtime,
                workers=workers,
                worker_ram_reserve=worker_ram_reserve,
                progress=bake_progress,
                worker_status=worker_status,
                worker_info=billboard_worker_info if index == 0 else {},
                quality=quality,
                adaptive_geometry=adaptive_geometry,
                triangle_allowance=triangle_allowance,
                base_size=base_size,
                detail_strength=detail_strength,
                lod_grass_brightness=lod_grass_brightness,
                events=events,
                failed=failed,
                visual=visual,
                preview_root=stage / 'Preview',
                atlas_info=atlas_info,
                viewer_root=stage / 'Preview',
                before_plan=lod_done,
                timings=bake_timings,
                held_bytes=lambda: lod.held_now() + others_held(),
                renderer=renderer,
                on_cards=on_cards,
                early_pool=bake_pool if index == 0 or several else None,
                plan_waits=lod.waits,
                check_gpu=index == 0,
                share=share,
            )
        except BaseException:
            bake_pool.close()
            if alongside.thread is not None:
                alongside.open()
                alongside.thread.join()  # (its own error, if any, gives way to this one)
            raise
        t_bake_end = time.perf_counter()
        wt: dict = {}
        if share is not None:
            if share.reused:
                bake_timings['shared_renders'] = float(sum(share.reused.values()))
                bake_timings['shared_models'] = float(len(share.reused))
                bake_timings['shared_calibrations'] = float(share.reused_views)
                say('billboards', share.text())
        if index == len(built) - 1:
            bake_pool.close()
            if share is not None:
                share.close()
                if share.bytes:
                    bake_timings['shared_renders_bytes'] = float(share.bytes)
                    say(
                        'billboards',
                        f'Billboard renders kept for the later worldspaces: {share.bytes / 1073741824:.2f} GB '
                        'in Output\\_staging, now removed',
                    )
            # The decoded source textures and the AO depth renders are only the bake's: about 2 GB
            # that stayed in the staging folder until the next build. Removed on a thread while the
            # build finishes.
            dropping.submit(_drop_bake_caches_saying, stage)
        lod_done()
        lod.written()
        lod_gid_dir, thin_report, thin_masks = lod.folder, lod.report, lod.masks
        wt['billboards'] = time.perf_counter() - t_bake
        wt.update({f'billboards_{k}': v for k, v in bake_timings.items()})
        if lod.active:
            wt['lod_density'] = lod.seconds
            wt['lod_density_write'] = lod.run.write_seconds
            wt['lod_density_early'] = 1.0 if lod.early else 0.0
            if lod.look.lod8:
                wt['lod8_density'] = lod.run.seconds8
        if atlas_info and status:
            if atlas_info.get('built'):
                w, h = atlas_info['width'], atlas_info['height']
                note = ''
                if max(w, h) > LARGE_ATLAS_SIDE:
                    # Diffuse + smooth/spec with full mip chains, about 8/3 bytes per texel; always loaded whole.
                    note = f'; large: about {w * h * 8 / 3 / 2**20:.0f} MB of video memory'
                say(
                    'billboards',
                    f"Built the grass texture atlas: {w} x {h} from {atlas_info['textures']} textures{note}",
                )
            else:
                say('billboards', f"Kept separate grass textures: no atlas, {atlas_info.get('reason')}")
        plan = (atlas_info or {}).get('variants')
        if plan:
            # The Compare view's patches with each model's own count.
            patches.submit(
                _write_viewer_patches,
                stage / 'Preview',
                gid_dir,
                view,
                look,
                plan['counts'],
                masks=thin_masks,
                world=world,
                cells=patch_cells,
            )
            say('billboards', variant_plan_text(plan))
        bc7_check = _recheck_totals(bills, atlas_info) if _texconv.active() else None
        if bc7_check:
            say('billboards', bc7_check['message'])
        # (the models of this worldspace that failed; ``failed`` holds every worldspace's)
        mine = {m: r for m, r in failed.items() if m in view.meshes}
        for model, reason in sorted(mine.items()):
            # The 'excluded' event was already sent by the bake.
            _report_excluded(model, reason, None)
        if mine and not cards:
            # Nothing to build: stop before xLODGen gets an empty grass archive.
            first = next(iter(sorted(mine.items())))
            raise RuntimeError(
                f'No grass model could be baked ({len(mine)} failed); the build stopped. First: {first[0]}: {first[1]}'
            )
        excluded = {**view.excluded, **mine}
        for name in ('renders', 'variations', 'textures', 'atlas'):  # (the bake is done)
            meter.part(name, 1)
        if not proxies_told:  # (the proxies built alongside the atlas say how far they are)
            meter.detail('building the proxy meshes')
        t_proxies = time.perf_counter()
        if alongside.thread is not None:
            summary = alongside.join()
            wt['proxies'] = alongside.seconds
            wt['proxies_alongside_atlas'] = _alongside_part(alongside.seconds, alongside.started, t_bake_end)
        else:
            summary = proxies(lod_gid_dir, cards, proxy_progress(progress), worker_status, excluded)
            wt['proxies'] = time.perf_counter() - t_proxies
        views = [v for b in bills.values() for v in b.views]
        summary.unique_models = len(cards)
        summary.billboard_textures = len(views)
        summary.atlas = atlas_info or None
        summary.bc7_check = bc7_check
        summary.lod_thinning = thin_report.to_dict() if thin_report else None
        if summary.lod8 is not None:
            summary.lod8['thinning'] = lod.report8.to_dict() if lod.report8 else None
        summary.terrain_brightness_models = sum(1 for b in bills.values() if b.card.terrain is not None)
        summary.raster_1024_views = sum(1 for v in views if v.raster_size == 1024)
        summary.raster_2048_views = sum(1 for v in views if v.raster_size == 2048)
        summary.billboard_texels = sum(v.canvas_width * v.canvas_height for v in views)
        summary.billboard_content_texels = sum(v.content_width * v.content_height for v in views)
        patches.join()
        wt['viewer_patches'] = patches.seconds  # (beside the bake, not on its path)
        summary.timings = {k: round(float(v), 2) for k, v in wt.items()}
        parts.append((world, summary, bills))
        return wt

    try:
        for i, w in enumerate(built):
            wt = world_build(i, w)
            if i == 0:
                timings.update(wt)
            else:
                # the other worldspaces' LOD, in all
                timings['worlds'] = (
                    timings.get('worlds', 0.0)
                    + wt['billboards']
                    + wt['proxies']
                    - wt.get('proxies_alongside_atlas', 0.0)
                )
    finally:
        if share is not None:
            share.close()  # (the renders kept for later worldspaces: removed, also when stopped)
    naming.use_world(built[0])
    meter.drop_all('world:')
    meter.begin('finish', 'Finishing the build: the reports and the build summary', 'finalizing')
    summary = parts[0][1]
    if several:
        for w, s, _b in parts:
            entries.append(_world_entry(w, s, staged.worlds[w].plugin, out, staged))
        for f in (
            'gid_cells',
            'instances',
            'proxy_shapes',
            'vertices',
            'triangles',
            'build_ba2_bytes',
            'skipped_instances',
            'triangle_instances',
            'mixed_instances',
            'quad_instances',
            'excluded_instances',
            'billboard_textures',
            'terrain_brightness_models',
            'raster_1024_views',
            'raster_2048_views',
            'billboard_texels',
            'billboard_content_texels',
        ):
            setattr(summary, f, sum(getattr(s, f) for _w, s, _b in parts))
        summary.unique_models = len({m.lower() for _w, _s, b in parts for m in b})
        if any(s.lod8 for _w, s, _b in parts):
            summary.lod8 = {
                f: sum(int((s.lod8 or {}).get(f, 0)) for _w, s, _b in parts)
                for f in ('cells', 'instances', 'proxy_shapes', 'vertices', 'triangles')
            }
        excluded_all: dict = {}
        for _w, s, _b in parts:
            excluded_all.update(s.excluded_models)
        summary.excluded_models = excluded_all
        summary.options_files = [f for _w, s, _b in parts for f in s.options_files]
        summary.worldspaces = entries
        summary.children = dict(staged.children)
    elif staged.children:
        summary.children = dict(staged.children)
    t = time.perf_counter()
    dropping.join()
    # (the earlier build's staging folder, removed beside this build: done long since)
    wait_for_removals()
    timings['removals_waiting'] = time.perf_counter() - t
    listed = gid_listings()
    timings['cache_listings'] = listed['seconds']
    timings['cache_listing_calls'] = listed['calls']
    summary.elapsed_seconds = time.perf_counter() - t0
    timings['total'] = summary.elapsed_seconds
    summary.timings = {k: round(float(v), 2) for k, v in timings.items()}
    summary.billboard_worker_selection = billboard_worker_info.get('selection')
    summary.renderer = billboard_worker_info.get('renderer')
    summary.quality = quality
    summary.adaptive_geometry = bool(adaptive_geometry)
    summary.triangle_allowance = float(triangle_allowance)
    summary.base_size = int(base_size)
    summary.detail_strength = float(detail_strength)
    summary.lod_grass_brightness = float(lod_grass_brightness)
    summary.visual = (visual or VisualSettings()).to_dict()
    summary.resource_reader = getattr(staged, 'resource_reader', None)
    if cull_report:
        summary.grass_cull = True
        reports = staged.cull_reports or {built[0]: cull_report}
        summary.grass_cull_blades = sum(int(r.get('blades', 0)) for r in reports.values())
        summary.grass_culled = sum(int(r.get('culled', 0)) for r in reports.values())
        summary.grass_sealed = sum(int((r.get('sealed') or {}).get('blades', 0)) for r in reports.values())
        summary.grass_hidden = sum(int((r.get('sealed') or {}).get('hidden', 0)) for r in reports.values())
        reader = cull_report.get('mesh_reader') or None
        if reader:
            summary.mesh_reader = {k: v for k, v in reader.items() if k != 'rust'}
            name_walk = reader.get('rust') or None
        else:
            name_walk = None
    else:
        name_walk = None
    # the Rust code: its setting, the library, and how every ported part went
    summary.rust = {**rust_code.report(), 'libm': rust_code.libm_report(), 'name_walk': name_walk}
    for line in rust_code.lines():
        print(line, flush=True)
    _write_rust_parity(out, summary.rust)
    diagnostics = []
    for w, _s, bills in parts:
        for model, b in sorted(bills.items()):
            entry = {
                'model': model,
                'topology': b.card.topology,
                'card_area_ratio': b.card.card_area_ratio,
                'quality': quality,
                'view_mode': ('orthogonal' if quality_texture_count(quality) > 1 else 'single'),
                'adaptive_geometry': bool(adaptive_geometry),
                'base_size': int(base_size),
                'triangle_allowance': float(triangle_allowance),
                'detail_strength': float(detail_strength),
                'lod_grass_brightness': float(lod_grass_brightness),
                'visual': (visual or VisualSettings()).to_dict(),
                'terrain_brightness': (None if b.card.terrain is None else asdict(b.card.terrain)),
                # Brightness reference Calibrated: the grass type's gain (percent_of_source: its
                # texture's brightness at Brightness 100 %) and what it was found from
                'calibration': b.calibration,
                'views': [asdict(v) for v in b.views],
            }
            if several:
                entry = {'worldspace': w, **entry}
            diagnostics.append(entry)
    (out / 'billboard_analysis.json').write_text(json.dumps(diagnostics, indent=2) + '\n', encoding='utf-8')
    for line in calibration_lines(diagnostics, float(lod_grass_brightness)):
        print(line, flush=True)
    from . import __version__

    # which version built it, first
    written = {'version': __version__, **asdict(summary)}
    if not several:
        written.pop('worldspaces', None)
    if not summary.children:
        written.pop('children', None)
    (out / 'build_summary.json').write_text(json.dumps(written, indent=2) + '\n', encoding='utf-8')
    if events:
        events(_totals_event(summary, parts))
    meter.part('', 1)
    if status:
        status('complete', 'Build complete')
    return summary
