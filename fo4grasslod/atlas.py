"""Shared grass textures: one normal map, and optionally one atlas for everything.

Shared normal map
    Every billboard uses the same constant tangent-space (0,-1,0) normal, so every proxy
    texture set points at one 4 x 4 BC5 (one block, 164 bytes): naming.shared_normal_texture().
    The per-model ``_n`` files are no longer written.

Shared smooth/spec map
    With Specular strength 0, or with Light wrap above 0 (xLODGen keeps our shader but sets its
    specular colour to 0 and its glossiness to 80), every texel of the smooth/spec map would be
    the same. Every texture set then points at one 4 x 4 BC5 instead (naming.shared_specular_texture(),
    the atlas's ``_s`` name), and no texture has an ``_s`` of its own.

Build atlas (Advanced > Performance; on in the shipped settings, off in the pipeline's own)
    Every billboard texture of the build goes into one diffuse texture and one smooth/spec
    texture (naming.atlas_texture() and its ``_s``), so LODGen can merge all grass of a BTO into
    as few shapes as its 65k-vertex limit allows. Measured on the 27 vanilla grass types
    (Documents/PATCH_NOTES.md, project doc texture-atlas-research):

    * Triangle cards reach outside their texture, where a texture of its own samples the
      clamped edge. In an atlas that would be another texture, so every texture keeps a
      transparent margin: its cards' overshoot plus ATLAS_MARGIN texels, which keeps cards
      clear of other textures through mip level 4.
    * Textures sit on aligned boundaries and the atlas's mip levels are assembled from each
      texture's own mip chain until the smallest texture is EXACT_MIN_TEXELS across, so
      every grass type keeps its own alpha coverage at distance. The alignment grows with
      the texture size (16 at size 64, 64 at size 512), so larger textures stay clean down
      to the same few texels.
    * A card reaching outside its texture reads that margin, never the texture's own edge
      texels, so the atlas erases nothing from any mip level. A texture of its
      own erases the edge texels its triangles read (cardfit.clamp_footprint).
    * An atlas larger than ATLAS_MAX_SIDE on a side is not built; the build keeps
      separate textures and says so.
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
    runtime_normal_texture_path,
    runtime_specular_texture_path,
    runtime_texture_path,
)
from .quality import VIEW_KEYS
from .variants import to_atlas

ATLAS_MARGIN = 8
ATLAS_ALIGN = 16  # the smallest alignment; plan_atlas raises it for large textures
# Atlas mip levels come from each texture's own chain until its smallest side is this small.
EXACT_MIN_TEXELS = 4
# Direct3D 11's largest 2D texture, and xLODGen's largest atlas option.
ATLAS_MAX_SIDE = 16384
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


def tidy_runtime_textures(
    runtime_root: str | Path, models, *, atlas_built: bool, normal_maps: bool = False, shared_specular: bool = False
) -> list[Path]:
    """Remove grass textures of this build's models that the build no longer uses.

    The per-model ``_n`` maps unless the build wrote them (Normal map on, no atlas), and their
    ``_s`` maps with the shared smooth/spec map. With an atlas the models' own diffuse and
    smooth/spec textures, without one a stale atlas (its ``_s`` only when the shared map, which
    has that name, is not in use). Other files in the folder are left alone."""
    stale = []
    for model in models:
        for view in (None,) + VIEW_KEYS:
            if atlas_built or not normal_maps:
                stale.append(runtime_normal_texture_path(model, view))
            if atlas_built:
                stale.append(runtime_texture_path(model, view))
            if atlas_built or shared_specular:
                stale.append(runtime_specular_texture_path(model, view))
    if not atlas_built:
        stale.append(atlas_texture())
        if not shared_specular:
            stale.append(companion(atlas_texture(), '_s'))
    removed = []
    for rel in stale:
        f = resource_file(runtime_root, rel)
        if f.is_file():
            f.unlink()
            removed.append(f)
    return removed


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


@dataclass(frozen=True, slots=True)
class AtlasPlan:
    width: int
    height: int
    offsets: dict  # texture -> (x, y) of its top-left texel
    sizes: dict  # texture -> (height, width)
    align: int = ATLAS_ALIGN  # every offset is a multiple of it

    @property
    def exact_levels(self) -> int:
        """Mip levels assembled texture by texture (offsets stay whole texels down to it)."""
        return int(math.log2(self.align))

    def transform(self, texture: str) -> tuple[float, float, float, float]:
        (x, y), (h, w) = self.offsets[texture], self.sizes[texture]
        return (w / self.width, h / self.height, x / self.width, y / self.height)


def _up(x: float, step: int = ATLAS_ALIGN) -> int:
    return int(-(-int(math.ceil(x)) // step) * step)


def _overshoot(tile: AtlasTile) -> tuple[float, float, float, float]:
    """Texels the cards reach past the texture: left, top, right, bottom."""
    h, w = tile.rgba.shape[:2]
    return overshoot(tile.polygons, w, h)


def overshoot(polygons, w: int, h: int) -> tuple[float, float, float, float]:
    """Texels cards (polygons in the texture's UVs) reach past a w x h texture: left, top,
    right, bottom."""
    if not polygons:
        return (0.0, 0.0, 0.0, 0.0)
    p = np.concatenate([np.asarray(q, np.float64).reshape(-1, 2) for q in polygons])
    return (
        max(0.0, -p[:, 0].min()) * w,
        max(0.0, -p[:, 1].min()) * h,
        max(0.0, p[:, 0].max() - 1.0) * w,
        max(0.0, p[:, 1].max() - 1.0) * h,
    )


def _pack(slots: list[tuple[str, int, int]], W: int, H: int) -> dict | None:
    """Shelf packing, tallest first; every slot origin stays on the alignment grid."""
    shelves = []  # [y, height, used width]
    top = 0
    pos = {}
    for key, sw, sh in sorted(slots, key=lambda s: (-s[2], -s[1], s[0])):
        if sw > W:
            return None
        for shelf in shelves:
            if sh <= shelf[1] and shelf[2] + sw <= W:
                pos[key] = (shelf[2], shelf[0])
                shelf[2] += sw
                break
        else:
            if top + sh > H:
                return None
            shelves.append([top, sh, sw])
            pos[key] = (0, top)
            top += sh
    return pos


def _alignment(smallest: int) -> int:
    """Offsets keep each texture whole down to the mip level where its smallest side is
    EXACT_MIN_TEXELS across (at least ATLAS_ALIGN). ``smallest``: the smallest side of all."""
    return max(ATLAS_ALIGN, 2 ** max(0, int(math.log2(max(1, smallest // EXACT_MIN_TEXELS)))))


def _place(entries, margin: int, max_side: int):
    """``entries``: (texture, width, height, overshoot left/top/right/bottom). The atlas size,
    the slot origins and each texture's pad, or None past ``max_side``."""
    align = _alignment(min(min(w, h) for _k, w, h, _o in entries)) if entries else ATLAS_ALIGN
    slots, pads = [], {}
    for key, w, h, over in entries:
        left, top, right, bottom = (_up(o + margin, align) for o in over)
        slots.append((key, _up(left + w + right, align), _up(top + h + bottom, align)))
        pads[key] = (left, top)
    need = sum(sw * sh for _k, sw, sh in slots)
    sides = [2**k for k in range(4, int(math.log2(max_side)) + 1)]
    for W, H in sorted(
        ((W, H) for W in sides for H in sides if W * H >= need), key=lambda s: (s[0] * s[1], max(s) / min(s), -s[0])
    ):
        pos = _pack(slots, W, H)
        if pos is not None:
            return W, H, pos, pads, align
    return None


def atlas_size(entries, *, margin: int = ATLAS_MARGIN, max_side: int = ATLAS_MAX_SIDE) -> tuple[int, int] | None:
    """The size plan_atlas would give textures of these sizes and card overshoots, without
    their pixels (Auto billboard variants). ``entries``: (texture, width, height,
    (left, top, right, bottom) overshoot in texels)."""
    placed = _place(list(entries), margin, max_side)
    return None if placed is None else placed[:2]


def plan_atlas(
    tiles: list[AtlasTile], *, margin: int = ATLAS_MARGIN, max_side: int = ATLAS_MAX_SIDE
) -> AtlasPlan | None:
    """Where every texture goes, or None when the atlas would exceed ``max_side``."""
    entries = [(t.texture, t.rgba.shape[1], t.rgba.shape[0], _overshoot(t)) for t in tiles]
    placed = _place(entries, margin, max_side)
    if placed is None:
        return None
    W, H, pos, pads, align = placed
    offsets = {k: (x + pads[k][0], y + pads[k][1]) for k, (x, y) in pos.items()}
    return AtlasPlan(W, H, offsets, {t.texture: t.rgba.shape[:2] for t in tiles}, align)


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


def compose_levels(
    plan: AtlasPlan, tiles: list[AtlasTile], threshold: int, *, specular: bool = True
) -> tuple[list, list | None]:
    """Diffuse and smooth/spec mip chains of the atlas.

    The first levels are assembled from each texture's own chain (coverage preserved per
    grass type, nothing erased); deeper levels, where a texture spans a few texels,
    continue from the assembled atlas. ``specular`` False: the diffuse chain alone
    (with a shared smooth/spec map the atlas's own is not written), and None for the other."""
    exact = plan.exact_levels

    def chain(t):
        # No frame: cards reaching outside read the transparent margin around the texture.
        d = mip_chain(t.rgba, threshold=threshold)
        if not specular:
            return d, None
        return d, bc5_mip_chain(bleed_rgb(t.specular, t.rgba[..., 3] > 0))

    chains = _per_texture(tiles, chain)
    for t in tiles:
        exact = min(exact, int(math.log2(min(t.rgba.shape[:2]))))
    diffuse, spec = [], []
    for k in range(exact + 1):
        H, W = max(1, plan.height >> k), max(1, plan.width >> k)
        d = np.zeros((H, W, 4), np.uint8)
        s = np.zeros((H, W, 3), np.uint8) if specular else None
        for t in tiles:
            x, y = plan.offsets[t.texture]
            dk = chains[t.texture][0][k]
            d[y >> k : (y >> k) + dk.shape[0], x >> k : (x >> k) + dk.shape[1]] = dk
            if specular:
                sk = chains[t.texture][1][k]
                s[y >> k : (y >> k) + sk.shape[0], x >> k : (x >> k) + sk.shape[1]] = sk[..., :3]
        diffuse.append(d)
        spec.append(s)
    diffuse += mip_chain(diffuse[-1], threshold=threshold, transparent_border=True)[1:]
    if not specular:
        return diffuse, None
    spec += bc5_mip_chain(spec[-1])[1:]
    return diffuse, spec


def _plane_textures(model: str, card: CardSpec) -> list[str]:
    return [runtime_texture_path(model, p.key if card.separate_arm_textures else None) for p in _card_planes(card)]


def compose_normal_levels(
    plan: AtlasPlan, tiles: list[AtlasTile], *, plain: bool = False, smooth: bool = False
) -> list:
    """Normal-map mip chain of the atlas (Normal map on): like the smooth/spec chain, each
    texture's own levels first; the room between textures holds the flat direction
    (``plain``: that of Normal bake off). ``smooth``: the Normal map filtering mip rule."""
    exact = plan.exact_levels
    chains = _per_texture(tiles, lambda t: normalmap.mip_chain(bleed_rgb(t.normal, t.rgba[..., 3] > 0), smooth=smooth))
    for t in tiles:
        exact = min(exact, int(math.log2(min(t.rgba.shape[:2]))))
    levels = []
    for k in range(exact + 1):
        n = np.empty((max(1, plan.height >> k), max(1, plan.width >> k), 3), np.uint8)
        n[...] = normalmap.flat(plain)
        for t in tiles:
            x, y = plan.offsets[t.texture]
            nk = chains[t.texture][k]
            n[y >> k : (y >> k) + nk.shape[0], x >> k : (x >> k) + nk.shape[1]] = nk
        levels.append(n)
    return levels + normalmap.mip_chain(levels[-1], smooth=smooth)[1:]


def card_polygons(model: str, card: CardSpec) -> dict[str, list]:
    """Every card polygon of a model (all variants), by the texture it samples, in that texture's UVs."""
    out: dict[str, list] = {}
    for vc in card.variants or (card,):
        for plane, tex in zip(_card_planes(vc), _plane_textures(model, vc)):
            t = plane.uv_transform or (1.0, 1.0, 0.0, 0.0)
            out.setdefault(tex, []).append(to_atlas(plane.tex, t))
    return out


def remap_card(model: str, card: CardSpec, plan: AtlasPlan) -> CardSpec:
    """The card sampling the atlas: every plane's UV transform composed with its texture's place."""

    def one(vc: CardSpec) -> CardSpec:
        planes = _card_planes(vc)
        old = vc.uv_transforms or tuple((1.0, 1.0, 0.0, 0.0) for _ in planes)
        new = []
        for (su, sv, ou, ov), tex in zip(old, _plane_textures(model, vc)):
            au, av, bu, bv = plan.transform(tex)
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
        x, y = plan.offsets[t.texture]
        h, w = t.rgba.shape[:2]
        if x % 4 or y % 4 or h % 4 or w % 4:
            return None
        given = expected(t) if expected is not None else None
        if given is False:
            return None
        path, fmt = files(t)
        got = bcreuse.file_blocks(path, w, h, fmt)
        if got is None:
            return None
        region = level0[y : y + h, x : x + w]
        ok = np.ones((h // 4, w // 4), bool) if given is None else bcreuse.same_blocks(given, region)
        r0, c0 = y // 4, x // 4
        return r0, c0, ok, got, bcreuse.pick_samples(region, ok, r0, c0)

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
        if f is None:
            continue
        r0, c0, ok, got, picked = f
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
) -> tuple[dict[str, CardSpec], AtlasResult]:
    """Write the atlas into ``runtime_root`` and return the cards remapped to it.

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
        for view in bakes[model].views:
            wanted.append((view.texture, polys.get(view.texture, [])))

    def load(item):
        texture, polygons = item
        with np.load(resource_file(preview_root, texture).with_suffix('.npz')) as data:
            normal = data['normal'] if normal_maps else None
            unseen = data['unseen'] if 'unseen' in data.files else None
            return AtlasTile(texture, data['rgba'], data['spec'], polygons, normal, unseen)

    # the textures' files are read on threads, in their order
    threads = max(1, min(CHECK_THREADS, os.cpu_count() or 1, len(wanted)))
    if threads == 1:
        tiles = [load(w) for w in wanted]
    else:
        with ThreadPoolExecutor(threads, thread_name_prefix='atlas-read') as ex:
            tiles = list(ex.map(load, wanted))
    texels = sum(t.rgba.shape[0] * t.rgba.shape[1] for t in tiles)
    plan = plan_atlas(tiles) if tiles else None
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

    def reuse(level0, fmt: str, suffix: str, expected=None):
        # the base level's blocks the models' own files already hold (bcreuse)
        if not _texconv.active() or rust.mode() == 'off':
            return None
        return _base_reuse(
            plan,
            tiles,
            level0,
            lambda t: (resource_file(preview_root, companion(t.texture, suffix) if suffix else t.texture), fmt),
            expected,
        )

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

    made = threading.Event()  # the normal map no longer reads the textures' alpha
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

    def check():
        return _recheck_atlas(path, plan, tiles, threshold, made.wait) if _texconv.active() else (0, 0)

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
                del diffuse, specular
                lap('atlas_compress')
                erased, cut = check()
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
        del diffuse, specular
        lap('atlas_compress')
        erased, cut = check()
        lap('atlas_check')
    return remapped, AtlasResult(
        True, plan.width, plan.height, len(tiles), texels, recheck_erased=erased, recheck_cut=cut
    )


def _recheck_atlas(
    path: Path, plan: AtlasPlan, tiles: list[AtlasTile], threshold: int, before_erasing=None
) -> tuple[int, int]:
    """Check every card against the BC7 atlas as written (see cardfit.BC7_CHECK_ROUNDS).

    The models' own textures passed this check when they were baked, and the atlas holds
    the same 4 x 4 blocks, so this normally finds nothing. Returns (texels erased, texels
    still cut by a card edge). Each texture's part of the atlas is decoded and checked on its
    own, on threads (before, the whole atlas was decoded, the room between the
    textures too, and the textures checked one after another); the result is the same.
    ``before_erasing`` is called once before the first texel is erased (the atlas's normal map
    is made from the textures' alpha meanwhile)."""
    from .dds import CompressedLevel

    checked = [t for t in tiles if t.polygons]
    erased = 0
    for done in range(cardfit.BC7_CHECK_ROUNDS + 1):
        level = CompressedLevel(path)

        def cut_of(t, level=level):
            x, y = plan.offsets[t.texture]
            h, w = t.rgba.shape[:2]
            return cardfit.cut_texels(level.alpha(x, y, w, h), t.polygons, threshold)

        threads = max(1, min(CHECK_THREADS, os.cpu_count() or 1, len(checked)))
        if threads == 1:
            cuts = [cut_of(t) for t in checked]
        else:
            with ThreadPoolExecutor(threads, thread_name_prefix='atlas-check') as ex:
                cuts = list(ex.map(cut_of, checked))
        del level, cut_of
        found = sum(int(c.sum()) for c in cuts)
        if not found:
            return erased, 0
        if before_erasing is not None:
            before_erasing()
            before_erasing = None
        for t, cut in zip(checked, cuts):
            if cut.any():
                t.rgba[cut] = 0
        if done == cardfit.BC7_CHECK_ROUNDS:
            return erased, found
        erased += found
        write_dxt5_levels(path, compose_levels(plan, tiles, threshold, specular=False)[0], threshold=threshold)
    return erased, 0
