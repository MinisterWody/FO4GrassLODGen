"""Shared grass textures: one normal map, and optionally one atlas for everything.

Shared normal map
    Every billboard uses the same constant tangent-space (0,-1,0) normal, so every proxy
    texture set points at one 4 x 4 BC5 (one block, 164 bytes): naming.shared_normal_texture().

Shared smooth/spec map
    With Specular strength 0, or with Light wrap above 0 (xLODGen keeps our shader but sets its
    specular colour to 0 and its glossiness to 80), every texel of the smooth/spec map would be
    the same. Every texture set then points at one 4 x 4 BC5 instead (naming.shared_specular_texture(),
    the atlas's ``_s`` name), and no texture has an ``_s`` of its own.

Build atlas (Advanced > Performance; on by default)
    Every billboard texture of the build goes into one diffuse texture and one smooth/spec
    texture (naming.atlas_texture() and its ``_s``), so LODGen can merge all grass of a BTO into
    as few shapes as its 65k-vertex limit allows.

    * Where the textures go: packing.py. A texture is a row of equal tiles (its billboard
      variants); a row may be cut between two tiles and go on elsewhere, and each card is
      remapped to the piece its tile is in.
    * Triangle cards reach outside their tiles. A card lies over transparent texels only: the
      gap between two textures in a line, the transparent texels of the line above or below, or
      past the atlas's edge, which the game clamps to the edge texels (one alignment step of
      transparent texels).
    * Pieces sit on aligned boundaries and the atlas's mip levels are assembled from each
      texture's own mip chain until the smallest texture is EXACT_MIN_TEXELS across, so every
      grass type keeps its own alpha coverage at distance.
    * An atlas larger than ATLAS_MAX_SIDE on a side is not built; the build keeps separate
      textures and says so.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
import os
import time
from pathlib import Path
import shutil

import numpy as np

from . import cardfit, rust, normalmap
from . import texconv as _texconv
from .dds import bc5_mip_chain, bleed_rgb, mip_chain, write_bc5_levels, write_dxt5_levels
from .geometry import CardSpec, _card_planes
from .naming import (
    atlas_texture,
    shared_normal_texture,
    shared_specular_texture,
    runtime_texture_path,
)
from . import packing
from .packing import ATLAS_ALIGN, ATLAS_MAX_SIDE
from .variants import to_atlas

# Above this side the build log notes the atlas's video memory.
LARGE_SIDE = 8192
# Threads that decode and check the atlas's textures, and that read them.
CHECK_THREADS = 16


def resource_file(root: str | Path, rel: str) -> Path:
    return Path(root) / Path(*rel.split('\\'))


def companion(rel: str, suffix: str) -> str:
    return rel[:-4] + suffix + '.dds'


# --------------------------------------------------------------------------- shared maps


def write_shared_normal(runtime_root: str | Path, *, plain: bool = False) -> Path:
    """The one 4 x 4 BC5 normal map every grass card samples: tangent-space (0,-1,0), the
    direction the Normal bake put in the card's frame. ``plain`` (Normal bake off): the
    ordinary flat map, the card's face."""
    path = resource_file(runtime_root, shared_normal_texture())
    block = np.empty((4, 4, 3), np.uint8)
    block[...] = normalmap.flat(plain)
    write_bc5_levels(path, [block], builtin=True)
    return path


def write_shared_specular(runtime_root: str | Path, *, gloss: int = 0) -> Path:
    """The one 4 x 4 BC5 smooth/spec map every grass card samples when the map would be the same
    everywhere (VisualSettings.shared_specular): R (specular) 0, G (gloss) ``gloss``.
    It has the atlas's smooth/spec name and takes its place."""
    path = resource_file(runtime_root, shared_specular_texture())
    block = np.zeros((4, 4, 3), np.uint8)
    block[..., 1] = int(min(max(int(gloss), 0), 255))
    write_bc5_levels(path, [block], builtin=True)
    return path


# ------------------------------------------------------------------------------ atlas


@dataclass(slots=True)
class AtlasTile:
    texture: str  # the model texture's resource path
    rgba: np.ndarray  # finished diffuse, before compression
    specular: np.ndarray  # smooth/spec RGB, before compression
    polygons: list  # every card polygon drawn from it, in its own UV space
    normal: np.ndarray | None = None  # its normal map (normalmap.relative_map), with Normal map on
    # texels the BC7 check erased that were visible when the model's normal map was
    # written (flat indices); None when not known
    unseen: np.ndarray | None = None
    tiles: int = 1  # equal tiles side by side (its billboard variants)
    slots: tuple = ()  # (tile, polygon in that tile's UV) of every card drawn from it


@dataclass(frozen=True, slots=True)
class AtlasPlan:
    width: int
    height: int
    # texture -> ((first column, columns, x, y), ...): its parts and where each goes
    pieces: dict
    sizes: dict  # texture -> (height, width)
    align: int = ATLAS_ALIGN  # every offset is a multiple of it

    @property
    def exact_levels(self) -> int:
        """Mip levels assembled texture by texture (offsets stay whole texels down to it)."""
        return int(math.log2(self.align))

    def transform(self, texture: str, u: float = 0.0) -> tuple[float, float, float, float]:
        """Texture UV -> atlas UV for the part of ``texture`` that holds ``u`` (in its UV)."""
        h, w = self.sizes[texture]
        col = u * w
        parts = self.pieces[texture]
        hit = next((p for p in parts if p[0] <= col < p[0] + p[1]), None)
        first, _n, x, y = hit if hit is not None else min(parts, key=lambda p: abs(p[0] + p[1] / 2 - col))
        return (w / self.width, h / self.height, (x - first) / self.width, y / self.height)


def pack_rows(tiles: list[AtlasTile], threshold: int) -> list[packing.Row]:
    """The textures as packing.Row: each tile's opaque texels and the cards drawn from it."""
    rows = []
    for t in tiles:
        h, width = t.rgba.shape[:2]
        n = max(1, int(t.tiles))
        w = width // n
        by_slot: dict = {}
        for slot, poly in t.slots:
            by_slot.setdefault(int(slot), []).append(np.asarray(poly, np.float64).reshape(-1, 2) * (w, h))
        opaque = t.rgba[..., 3] >= threshold
        rows.append(
            packing.Row(
                t.texture,
                w,
                h,
                tuple(packing.tile_of(opaque[:, s * w : (s + 1) * w], by_slot.get(s, ())) for s in range(n)),
            )
        )
    return rows


def plan_of(made: packing.Layout, tiles: list[AtlasTile]) -> AtlasPlan | None:
    """The plan of a packing.Layout of these textures, or None when it does not hold each of them
    whole (another build's layout)."""
    width_of = {t.texture: (t.rgba.shape[1], max(1, int(t.tiles))) for t in tiles}
    pieces: dict = {}
    held: dict = {}
    for p in made.pieces:
        if p.key not in width_of:
            return None
        width, n = width_of[p.key]
        w = width // n
        pieces.setdefault(p.key, []).append((p.start * w, p.count * w, p.x, p.y))
        held[p.key] = held.get(p.key, 0) + p.count
    if held != {k: n for k, (_w, n) in width_of.items()}:
        return None
    return AtlasPlan(
        made.width,
        made.height,
        {k: tuple(v) for k, v in pieces.items()},
        {t.texture: t.rgba.shape[:2] for t in tiles},
        made.align,
    )


def plan_atlas(
    tiles: list[AtlasTile],
    threshold: int = 128,
    *,
    size: tuple[int, int] | None = None,
    layout: packing.Layout | None = None,
    max_side: int = ATLAS_MAX_SIDE,
) -> AtlasPlan | None:
    """Where every texture goes, or None when the atlas would exceed ``max_side``.

    ``layout``: the layout the bake planned (pipeline._fit_planned_atlas), used when it holds
    these textures; ``size``: the atlas size it planned, tried first (either way round)."""
    if layout is not None:
        got = plan_of(layout, tiles)
        if got is not None:
            return got
    rows = pack_rows(tiles, threshold)
    made = None
    if size is not None:
        for W, H in dict.fromkeys((tuple(size), tuple(size)[::-1])):
            made = packing.layout(rows, W, H)
            if made is not None:
                break
    if made is None:
        made = packing.smallest(rows, max_side)
    return None if made is None else plan_of(made, tiles)


# Threads for the textures' own mip chains (each texture on its own; numpy and Pillow release
# the GIL for most of the work).
CHAIN_THREADS = 16


def _per_texture(tiles: list[AtlasTile], fn) -> dict:
    """``fn(tile)`` of every tile by its texture, on threads; the same for any number of them."""
    threads = max(1, min(CHAIN_THREADS, os.cpu_count() or 1, len(tiles)))
    if threads == 1:
        return {t.texture: fn(t) for t in tiles}
    with ThreadPoolExecutor(threads, thread_name_prefix='atlas') as ex:
        return dict(zip((t.texture for t in tiles), ex.map(fn, tiles)))


def _exact(plan: AtlasPlan, tiles: list[AtlasTile]) -> int:
    """The last mip level assembled texture by texture: the plan's, or the last where every
    texture is still a whole number of texels across."""
    return min([plan.exact_levels] + [int(math.log2(min(t.rgba.shape[:2]))) for t in tiles])


def _level_sizes(plan: AtlasPlan, levels: int) -> list[tuple[int, int]]:
    return [(max(1, plan.height >> k), max(1, plan.width >> k)) for k in range(levels)]


def _place(levels: list, plan: AtlasPlan, texture: str, chain: list, touched: list | None = None) -> None:
    """Put a texture's own levels at its pieces, in as many of the atlas's levels as ``levels``
    holds. ``touched``: the 4 x 4 blocks of each level that the pieces cover are marked in it."""
    for k, (level, own) in enumerate(zip(levels, chain)):
        h = own.shape[0]
        for first, n, x, y in plan.pieces[texture]:
            c0, c1 = first >> k, (first + n) >> k
            y0, x0 = y >> k, x >> k
            level[y0 : y0 + h, x0 : x0 + c1 - c0] = own[:, c0:c1, : level.shape[2]]
            if touched is not None:
                touched[k][y0 // 4 : -(-(y0 + h) // 4), x0 // 4 : -(-(x0 + c1 - c0) // 4)] = True


def compose_levels(
    plan: AtlasPlan, tiles: list[AtlasTile], threshold: int, *, specular: bool = True
) -> tuple[list, list | None]:
    """Diffuse and smooth/spec mip chains of the atlas.

    The first levels are assembled from each texture's own chain (coverage preserved per
    grass type, nothing erased); deeper levels, where a texture spans a few texels,
    continue from the assembled atlas. ``specular`` False: the diffuse chain alone
    (with a shared smooth/spec map the atlas's own is not written), and None for the other."""

    def chain(t):
        # No frame: cards reaching outside read the transparent texels around the texture.
        d = mip_chain(t.rgba, threshold=threshold)
        if not specular:
            return d, None
        return d, bc5_mip_chain(bleed_rgb(t.specular, t.rgba[..., 3] > 0))

    chains = _per_texture(tiles, chain)
    sizes = _level_sizes(plan, _exact(plan, tiles) + 1)
    diffuse = [np.zeros((h, w, 4), np.uint8) for h, w in sizes]
    spec = [np.zeros((h, w, 3), np.uint8) for h, w in sizes] if specular else None
    for t in tiles:
        _place(diffuse, plan, t.texture, chains[t.texture][0])
        if specular:
            _place(spec, plan, t.texture, chains[t.texture][1])
    diffuse += mip_chain(diffuse[-1], threshold=threshold, transparent_border=True)[1:]
    if not specular:
        return diffuse, None
    spec += bc5_mip_chain(spec[-1])[1:]
    return diffuse, spec


def _recompose(levels: list, plan: AtlasPlan, tiles: list[AtlasTile], changed: set, threshold: int) -> list:
    """compose_levels's diffuse ``levels``, made again in place after texels of the textures
    ``changed`` were erased: their own levels are put at their pieces again (no other piece lies
    there, at any assembled level) and the levels past the assembled ones are made again. Returns
    the 4 x 4 blocks of each assembled level that those pieces cover."""
    exact = _exact(plan, tiles)
    redone = [t for t in tiles if t.texture in changed]
    chains = _per_texture(redone, lambda t: mip_chain(t.rgba, threshold=threshold))
    first = levels[: exact + 1]
    touched = [np.zeros((-(-lv.shape[0] // 4), -(-lv.shape[1] // 4)), bool) for lv in first]
    for t in redone:
        _place(first, plan, t.texture, chains[t.texture], touched)
    levels[exact + 1 :] = mip_chain(levels[exact], threshold=threshold, transparent_border=True)[1:]
    return touched


def _plane_textures(model: str, card: CardSpec) -> list[str]:
    return [runtime_texture_path(model, p.key if card.separate_arm_textures else None) for p in _card_planes(card)]


def compose_normal_levels(
    plan: AtlasPlan, tiles: list[AtlasTile], *, plain: bool = False, smooth: bool = False
) -> list:
    """Normal-map mip chain of the atlas (Normal map on): like the smooth/spec chain, each
    texture's own levels first; the room between textures holds the flat direction
    (``plain``: that of Normal bake off). ``smooth``: the Normal map filtering mip rule."""
    chains = _per_texture(tiles, lambda t: normalmap.mip_chain(bleed_rgb(t.normal, t.rgba[..., 3] > 0), smooth=smooth))
    levels = []
    for h, w in _level_sizes(plan, _exact(plan, tiles) + 1):
        n = np.empty((h, w, 3), np.uint8)
        n[...] = normalmap.flat(plain)
        levels.append(n)
    for t in tiles:
        _place(levels, plan, t.texture, chains[t.texture])
    return levels + normalmap.mip_chain(levels[-1], smooth=smooth)[1:]


def card_polygons(model: str, card: CardSpec) -> dict[str, list]:
    """Every card polygon of a model (all variants), by the texture it samples, in that texture's UVs."""
    out: dict[str, list] = {}
    for vc in card.variants or (card,):
        for plane, tex in zip(_card_planes(vc), _plane_textures(model, vc)):
            t = plane.uv_transform or (1.0, 1.0, 0.0, 0.0)
            out.setdefault(tex, []).append(to_atlas(plane.tex, t))
    return out


def card_tiles(model: str, card: CardSpec) -> dict[str, tuple[int, list]]:
    """By texture: its tiles (equal, side by side) and (tile, polygon in that tile's UV) of every
    card polygon of the model drawn from it (all variants)."""
    out: dict[str, tuple[int, list]] = {}
    for vc in card.variants or (card,):
        for plane, tex in zip(_card_planes(vc), _plane_textures(model, vc)):
            su, _sv, ou, _ov = plane.uv_transform or (1.0, 1.0, 0.0, 0.0)
            n = max(1, int(round(1.0 / su))) if su > 0 else 1
            slot = int(round(ou / su)) if su > 0 else 0
            have = out.setdefault(tex, (n, []))
            have[1].append((slot, tuple(plane.tex)))
    return out


def remap_card(model: str, card: CardSpec, plan: AtlasPlan) -> CardSpec:
    """The card sampling the atlas: every plane's UV transform composed with its texture's place."""

    def one(vc: CardSpec) -> CardSpec:
        planes = _card_planes(vc)
        old = vc.uv_transforms or tuple((1.0, 1.0, 0.0, 0.0) for _ in planes)
        new = []
        for (su, sv, ou, ov), tex in zip(old, _plane_textures(model, vc)):
            au, av, bu, bv = plan.transform(tex, ou + su / 2)
            new.append((su * au, sv * av, ou * au + bu, ov * av + bv))
        return replace(vc, uv_transforms=tuple(new), texture_path=atlas_texture(), variants=())

    first = one(card)
    if not card.variants:
        return first
    return replace(first, variants=tuple(one(v) for v in card.variants))


@dataclass(slots=True)
class AtlasResult:
    built: bool
    width: int = 0
    height: int = 0
    textures: int = 0
    texels: int = 0  # the separate textures' texels
    reason: str = ''
    # With texconv: texels the BC7 atlas showed outside every card, erased (the atlas was
    # compressed again), and those still there after cardfit.BC7_CHECK_ROUNDS rounds.
    recheck_erased: int = 0
    recheck_cut: int = 0


def _base_reuse(plan: AtlasPlan, tiles: list[AtlasTile], level0: np.ndarray, files, expected=None):
    """The blocks of the atlas's base level ``level0`` that the models' own files already hold
    (bcreuse.Reuse), or None. A model texture's part of the base level is its own base
    level; texconv compressed it into the model's file, from the very texels the atlas has there
    unless ``expected(t)`` says otherwise. ``files(t)``: (the tile's file, 'bc7' or 'bc5').
    ``expected(t)``: the texels the file was made from where they can differ from the atlas's
    (None: they are the atlas's; False: not known, so nothing of that file is used): only blocks
    with the same texels are taken."""
    from . import bcreuse

    h0, w0 = level0.shape[:2]
    if h0 % 4 or w0 % 4:
        return None
    known = np.zeros((h0 // 4, w0 // 4), bool)
    blocks = np.zeros((h0 // 4, w0 // 4, 16), np.uint8)

    def one(t):
        h, width = t.rgba.shape[:2]
        if h % 4 or width % 4:
            return None
        given = expected(t) if expected is not None else None
        if given is False:
            return None
        path, fmt = files(t)
        got = bcreuse.file_blocks(path, width, h, fmt)
        if got is None:
            return None
        out = []
        for first, n, x, y in plan.pieces[t.texture]:
            if x % 4 or y % 4 or first % 4 or n % 4:
                continue
            region = level0[y : y + h, x : x + n]
            ok = (
                np.ones((h // 4, n // 4), bool)
                if given is None
                else bcreuse.same_blocks(given[:, first : first + n], region)
            )
            r0, c0 = y // 4, x // 4
            out.append((r0, c0, ok, got[:, first // 4 : (first + n) // 4], bcreuse.pick_samples(region, ok, r0, c0)))
        return out

    # the textures on threads (the normal map's expected texels are a bleed of each
    # texture), put together in their order
    threads = max(1, min(CHECK_THREADS, os.cpu_count() or 1, len(tiles)))
    if threads == 1:
        found = [one(t) for t in tiles]
    else:
        with ThreadPoolExecutor(threads, thread_name_prefix='atlas-reuse') as ex:
            found = list(ex.map(one, tiles))
    samples = []
    for f in found:
        for r0, c0, ok, got, picked in f or ():
            hb, wb = ok.shape
            known[r0 : r0 + hb, c0 : c0 + wb] = ok
            blocks[r0 : r0 + hb, c0 : c0 + wb] = got
            samples += picked
    if not known.any():
        return None
    return bcreuse.Reuse(known, blocks, np.array(samples, np.intp).reshape(-1, 2))


def _model_normal_base(t: AtlasTile):
    """The base level texconv was given for a model's own normal map: written once, before the BC7
    check erased texels, so with the texels visible then (_base_reuse's ``expected``)."""
    if t.unseen is None or t.normal is None:
        return False
    if not len(t.unseen):
        return None
    seen = t.rgba[..., 3] > 0
    seen.reshape(-1)[t.unseen] = True
    return normalmap.base_level(bleed_rgb(t.normal, seen))


def build_atlas(
    cards: dict[str, CardSpec],
    bakes: dict,
    preview_root: str | Path,
    runtime_root: str | Path,
    *,
    threshold: int,
    normal_maps: bool = False,
    plain_normals: bool = False,
    smooth_normals: bool = False,
    shared_specular: bool = False,
    timings: dict | None = None,
    on_cards=None,
    size: tuple[int, int] | None = None,
    layout: packing.Layout | None = None,
) -> tuple[dict[str, CardSpec], AtlasResult]:
    """Write the atlas into ``runtime_root`` and return the cards remapped to it.

    ``layout`` / ``size``: what the bake planned (plan_atlas).

    The models' own textures were baked into ``preview_root`` (each with an ``.npz`` of its
    uncompressed diffuse and smooth/spec). When the atlas cannot be built, those textures
    are copied to ``runtime_root`` instead and the cards are returned unchanged.

    ``on_cards`` is called with the remapped cards and the atlas's (width, height)
    as soon as the layout is planned, before the atlas is composed, compressed and checked: none of that moves a card
    (the BC7 check erases texels only), so the proxies can be built meanwhile."""
    t_load = time.perf_counter()
    wanted = []
    for model in sorted(bakes):
        polys = card_polygons(model, cards[model])
        by_tile = card_tiles(model, cards[model])
        for view in bakes[model].views:
            n, slots = by_tile.get(view.texture, (1, []))
            wanted.append((view.texture, polys.get(view.texture, []), n, tuple(slots)))

    def load(item):
        texture, polygons, n, slots = item
        with np.load(resource_file(preview_root, texture).with_suffix('.npz')) as data:
            normal = data['normal'] if normal_maps else None
            unseen = data['unseen'] if 'unseen' in data.files else None
            return AtlasTile(texture, data['rgba'], data['spec'], polygons, normal, unseen, n, slots)

    # the textures' files are read on threads, in their order
    threads = max(1, min(CHECK_THREADS, os.cpu_count() or 1, len(wanted)))
    if threads == 1:
        tiles = [load(w) for w in wanted]
    else:
        with ThreadPoolExecutor(threads, thread_name_prefix='atlas-read') as ex:
            tiles = list(ex.map(load, wanted))
    texels = sum(t.rgba.shape[0] * t.rgba.shape[1] for t in tiles)
    plan = plan_atlas(tiles, threshold, size=size, layout=layout) if tiles else None
    if plan is None:
        for t in tiles:
            for rel in (
                (t.texture,)
                + (() if shared_specular else (companion(t.texture, '_s'),))
                + ((companion(t.texture, '_n'),) if normal_maps else ())
            ):
                dst = resource_file(runtime_root, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(resource_file(preview_root, rel), dst)
        reason = 'no textures' if not tiles else f'it would be larger than {ATLAS_MAX_SIDE} x {ATLAS_MAX_SIDE}'
        return cards, AtlasResult(False, textures=len(tiles), texels=texels, reason=reason)
    marks = timings if timings is not None else {}
    marks['atlas_load'] = marks.get('atlas_load', 0.0) + time.perf_counter() - t_load
    clock = [time.perf_counter()]
    remapped = {m: remap_card(m, c, plan) for m, c in cards.items()}
    if on_cards is not None:
        on_cards(remapped, (plan.width, plan.height))

    def lap(name):
        now = time.perf_counter()
        marks[name] = marks.get(name, 0.0) + now - clock[0]
        clock[0] = now

    lap('atlas_read')
    path = resource_file(runtime_root, atlas_texture())

    def reuse(level0, fmt: str, suffix: str, expected=None) -> list:
        # the base level's blocks the models' own files already hold (bcreuse)
        if not _texconv.active() or rust.mode() == 'off':
            return []
        given = _base_reuse(
            plan,
            tiles,
            level0,
            lambda t: (resource_file(preview_root, companion(t.texture, suffix) if suffix else t.texture), fmt),
            expected,
        )
        return [] if given is None else [given]

    def colour(levels, spec_levels):
        t0 = time.perf_counter()
        given = reuse(levels[0], 'bc7', '')
        marks['atlas_colour_reuse'] = marks.get('atlas_colour_reuse', 0.0) + time.perf_counter() - t0
        write_dxt5_levels(path, levels, threshold=threshold, reuse=given)
        if not shared_specular:
            # (otherwise the shared smooth/spec map, written after the build, has this name)
            write_bc5_levels(
                path.with_name(path.stem + '_s' + path.suffix), spec_levels, reuse=reuse(spec_levels[0], 'bc5', '_s')
            )

    import threading

    made = threading.Event()  # the normal map does not read the textures' alpha
    normal_seconds = [0.0, 0.0, 0.0]  # in all, making the levels, finding the reused blocks

    def normal():
        # The atlas's normal map has the shared normal map's file name: it takes its place.
        t0 = time.perf_counter()
        try:
            levels = compose_normal_levels(plan, tiles, plain=plain_normals, smooth=smooth_normals)
            t1 = time.perf_counter()
            given = reuse(levels[0], 'bc5', '_n', _model_normal_base)
            normal_seconds[1] = t1 - t0
            normal_seconds[2] = time.perf_counter() - t1
        finally:
            made.set()
        write_bc5_levels(resource_file(runtime_root, shared_normal_texture()), levels, reuse=given)
        normal_seconds[0] = time.perf_counter() - t0

    def check(levels):
        return _recheck_atlas(path, plan, tiles, threshold, levels, made.wait) if _texconv.active() else (0, 0)

    if normal_maps:
        # The normal map is made and compressed while the colour is compressed:
        # separate files, the same as one after the other. The colour's BC7 check
        # runs while the normal map is still being compressed; it erases texels only once the
        # normal map has been made from them. The normal map starts before the colour's levels
        # are made (neither changes the textures).
        with ThreadPoolExecutor(1, thread_name_prefix='atlas-normal') as ex:
            pending = ex.submit(normal)
            try:
                diffuse, specular = compose_levels(plan, tiles, threshold, specular=not shared_specular)
                lap('atlas_mips')
                colour(diffuse, specular)
                del specular
                lap('atlas_compress')
                erased, cut = check(diffuse)
                del diffuse
                lap('atlas_check')
            finally:
                made.set()  # (when the colour failed, the check does not wait)
            pending.result()
        lap('atlas_normal_after')
        for key, v in zip(('atlas_normal_seconds', 'atlas_normal_levels', 'atlas_normal_reuse'), normal_seconds):
            marks[key] = marks.get(key, 0.0) + v
    else:
        made.set()  # (no normal map)
        diffuse, specular = compose_levels(plan, tiles, threshold, specular=not shared_specular)
        lap('atlas_mips')
        colour(diffuse, specular)
        del specular
        lap('atlas_compress')
        erased, cut = check(diffuse)
        del diffuse
        lap('atlas_check')
    return remapped, AtlasResult(
        True, plan.width, plan.height, len(tiles), texels, recheck_erased=erased, recheck_cut=cut
    )


def _covered(polygon: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Texels of the w x h region at (x0, y0) whose centres a card (convex polygon in atlas
    texels) covers."""
    p = np.asarray(polygon, np.float64).reshape(-1, 2)
    n = len(p)
    out = np.zeros((h, w), bool)
    twice = sum(p[i, 0] * p[(i + 1) % n, 1] - p[(i + 1) % n, 0] * p[i, 1] for i in range(n))
    if not twice:
        return out
    bx0 = max(x0, math.floor(p[:, 0].min() - 0.5))
    bx1 = min(x0 + w, math.ceil(p[:, 0].max() + 0.5))
    by0 = max(y0, math.floor(p[:, 1].min() - 0.5))
    by1 = min(y0 + h, math.ceil(p[:, 1].max() + 0.5))
    if bx0 >= bx1 or by0 >= by1:
        return out
    ys, xs = np.mgrid[by0:by1, bx0:bx1]
    cx, cy = xs + 0.5, ys + 0.5
    sign = 1.0 if twice > 0 else -1.0
    inside = np.ones(cx.shape, bool)
    for i in range(n):
        (ax, ay), (bx, by) = p[i], p[(i + 1) % n]
        inside &= sign * ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) >= 0
    out[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = inside
    return out


def _parts(plan: AtlasPlan, tiles: list[AtlasTile]) -> list[tuple]:
    """Every piece of every texture with its cards: (texture's tile, first column, columns, x, y,
    its cards in the piece's UV, the texels other pieces' cards lie over)."""
    out = []
    cards = []  # (piece index, polygon in atlas texels)
    for t in tiles:
        h, width = t.rgba.shape[:2]
        w = width // max(1, int(t.tiles))
        for first, n, x, y in plan.pieces[t.texture]:
            own = []
            for slot, poly in t.slots:
                if first <= slot * w < first + n:
                    q = np.asarray(poly, np.float64).reshape(-1, 2) * (w, h)
                    own.append(((q[:, 0] + slot * w - first) / n, q[:, 1] / h))
                    cards.append((len(out), q + (x + slot * w - first, y)))
            out.append([t, first, n, x, y, [np.stack(o, axis=1) for o in own], None])
    owners = np.array([owner for owner, _q in cards], np.intp)
    # (each card's x and y extent, to find those near a piece at once)
    boxes = np.array([(q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()) for _o, q in cards]).reshape(-1, 4)
    for k, part in enumerate(out):
        t, _first, n, x, y = part[:5]
        h = t.rgba.shape[0]
        near = (owners != k) & (boxes[:, 1] >= x) & (boxes[:, 0] <= x + n) & (boxes[:, 3] >= y) & (boxes[:, 2] <= y + h)
        over = np.zeros((h, n), bool)
        for i in np.flatnonzero(near):
            over |= _covered(cards[i][1], x, y, n, h)
        part[6] = over if over.any() else None
    return [tuple(p) for p in out]


def _kept_blocks(file, levels: list, touched: list) -> list:
    """A bcreuse.Reuse for each of the atlas's assembled levels from its file as written: every
    block but those ``touched`` keeps its bytes (texconv gives a block's texels the same bytes
    again), and a few of the base level's, in the lines of the touched ones, are compressed again
    to confirm it. Empty when the file is not texconv's BC7."""
    from . import bcreuse

    if file.layout.format != 'DXGI 98':
        return []
    out = []
    for k, (level, moved) in enumerate(zip(levels, touched)):
        h, w = level.shape[:2]
        if h % 4 or w % 4 or k >= len(file.layout.levels):
            break
        d = file.layout.levels[k]
        if (d.width, d.height) != (w, h):
            break
        blocks = np.frombuffer(file.raw, np.uint8, d.size, d.offset).reshape(h // 4, w // 4, 16)
        known = ~moved
        samples = []
        if k == 0:
            rows = np.flatnonzero(moved.any(axis=1))
            r0, r1 = int(rows[0]), int(rows[-1]) + 1
            samples = bcreuse.pick_samples(level[r0 * 4 : r1 * 4], known[r0:r1], r0, 0)
        out.append(bcreuse.Reuse(known, blocks, np.array(samples, np.intp).reshape(-1, 2)))
    return out


def _rewritten(part: tuple, before, now) -> bool:
    """Whether the base level's blocks under a piece have other bytes ``now`` than ``before``."""
    if before is None or now is None:
        return True
    t, _first, n, x, y = part[:5]
    h = t.rgba.shape[0]
    region = np.s_[y // 4 : -(-(y + h) // 4), x // 4 : -(-(x + n) // 4)]
    return not np.array_equal(before[region], now[region])


def _recheck_atlas(
    path: Path, plan: AtlasPlan, tiles: list[AtlasTile], threshold: int, levels: list, before_erasing=None
) -> tuple[int, int]:
    """Check every card against the BC7 atlas as written (see cardfit.BC7_CHECK_ROUNDS): the
    texels of each piece that no card of its own shows whole, and those another texture's card
    lies over, are erased where the BC7 atlas shows them.

    The models' own textures passed the first half of this check when they were baked, and the
    atlas holds the same 4 x 4 blocks, so this normally finds little. Returns (texels erased,
    texels still shown after the last round). Each piece's part of the atlas is decoded and checked
    on its own, on threads. ``before_erasing`` is called once before the first texel is erased (the
    atlas's normal map is made from the textures' alpha meanwhile).

    ``levels``: the diffuse levels the atlas was compressed from (compose_levels). After texels are
    erased they are made again in place for the textures erased in, and only the blocks those
    textures' pieces cover, and the levels past the assembled ones, go to texconv: the others keep
    the file's bytes (bcreuse). A round checks again the pieces cut in the round before and those
    whose blocks have other bytes now; every other piece decodes as before."""
    from .dds import CompressedLevel

    checked = [p for p in _parts(plan, tiles) if p[5] or p[6] is not None]
    erased = 0
    before = None  # the base level's blocks in the round before, and the cuts it found
    for done in range(cardfit.BC7_CHECK_ROUNDS + 1):
        level = CompressedLevel(path)
        if before is not None:
            checked = [p for p, cut in zip(checked, before[1]) if cut.any() or _rewritten(p, before[0], level.blocks)]
            before = None

        def cut_of(part, level=level):
            t, _first, n, x, y, own, over = part
            alpha = level.alpha(x, y, n, t.rgba.shape[0])
            cut = cardfit.cut_texels(alpha, own, threshold) if own else np.zeros(alpha.shape, bool)
            if over is not None:
                cut |= over & (alpha >= threshold)
            return cut

        threads = max(1, min(CHECK_THREADS, os.cpu_count() or 1, len(checked)))
        if threads == 1:
            cuts = [cut_of(p) for p in checked]
        else:
            with ThreadPoolExecutor(threads, thread_name_prefix='atlas-check') as ex:
                cuts = list(ex.map(cut_of, checked))
        del cut_of
        found = sum(int(c.sum()) for c in cuts)
        if not found:
            return erased, 0
        if before_erasing is not None:
            before_erasing()
            before_erasing = None
        changed = set()
        for (t, first, n, *_rest), cut in zip(checked, cuts):
            if cut.any():
                t.rgba[:, first : first + n][cut] = 0
                changed.add(t.texture)
        if done == cardfit.BC7_CHECK_ROUNDS:
            return erased, found
        erased += found
        touched = _recompose(levels, plan, tiles, changed, threshold)
        write_dxt5_levels(path, levels, threshold=threshold, reuse=_kept_blocks(level, levels, touched))
        before = level.blocks, cuts
        del level, touched
    return erased, 0
