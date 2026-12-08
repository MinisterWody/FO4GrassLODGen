"""Data for the WebUI's lit 3D preview. None of it is game output.

The preview lights a model's LOD cards the way the game does and can show the real grass
beside them. So that the lighting settings can be changed there without a build, it gets
the inputs of those settings instead of their results:

* per LOD texture, in ``<Preview>/viewer``:
  ``<name>_nd.png``  the baked card normal map (what Source detail is made from, and the
                     ridge mask of the specular);
  ``<name>_sp.png``  R, G: the smooth/spec map before the specular; B: the ridge mask;
  ``<name>_lk.npz`` what the Texture look settings start from: the texture
                     before Detail strength, Brightness, tint and darkening, with where its
                     renders lie, which texels the cards gave up and the card polygons;

also its alpha before Alpha boost;
* per model, ``<stem>.json``: the real grass (mesh, material values, source texture paths);
* per model, ``<stem>.patch.json``: placements of that model from the grass cache, a square
  of PATCH_SIZE game units cut from the cell where the model is densest.

The cards themselves, and what the Normal bake reads from them, travel in the build's
'model' events (geometry.card_preview).

The Texture look settings are not ported to the page: ``rebake_diffuse`` makes a texture
again with the build's own code (shading.py, dds.py) and the WebUI serves the result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image

from . import ao as ambient
from . import cardfit
from . import terrain as terrain_brightness
from .billboard import source_alpha_threshold
from .dds import BLEED_STEPS, boost_alpha, mip_chain
from .gid import CELL_SIZE, GidCell
from .materials import MaterialRecord, staged_path
from .naming import stable_stem
from .normalmap import DOME_REACH
from .shading import (
    DEFAULT_DETAIL_STRENGTH,
    DEFAULT_LOD_GRASS_BRIGHTNESS,
    SPEC_GLOSS_RANGE,
    SPEC_GLOSS_THRESHOLD,
    SPEC_MATTE_FLOOR,
    V_BASE_HORIZONTAL,
    V_BASE_UP,
    V_PROFILE_MAX,
    V_PROFILE_MIN,
    V_PROFILE_STRENGTH,
    apply_a8_diffuse,
    apply_tint_and_darkening,
    game_gloss_fold,
    rescale_brightness,
    specular_ridge_mask,
)
from .source_nif import SourceMesh
from .variants import variant_indices
from .visual import DEFAULT_CONTOUR_TILT

VIEWER_DIR = 'viewer'
# Game units, about 7.3 m: small enough that both patches fill the view from where the real
# grass is still drawn in full (its texture's smaller mip levels thin it out with distance).
PATCH_SIZE = 512.0
PATCH_MAX = 400  # placements; a denser patch is thinned evenly


def viewer_dir(root: str | Path) -> Path:
    return Path(root) / VIEWER_DIR


def aux_path(root: str | Path, texture: str, kind: str) -> Path:
    """File of a LOD texture's 'nd' or 'sp' image (``texture``: its resource path or file name)."""
    if kind not in ('nd', 'sp'):
        raise ValueError(kind)
    return viewer_dir(root) / f'{PureWindowsPath(texture).stem}_{kind}.png'


def look_path(root: str | Path, texture: str) -> Path:
    """File of what a LOD texture's Texture look settings start from (write_look_source)."""
    return viewer_dir(root) / f'{PureWindowsPath(texture).stem}_lk.npz'


def model_path(root: str | Path, model: str) -> Path:
    return viewer_dir(root) / f'{stable_stem(model)}.json'


def patch_path(root: str | Path, model: str) -> Path:
    return viewer_dir(root) / f'{stable_stem(model)}.patch.json'


def material_light(mat) -> dict:
    """What the LOD can take from this model's grass material: backlight power as the
    game stores it, subsurface rolloff, and the factors of Gloss matching. The preview shows
    them for the model on its own; a build averages backlight and rolloff over each LOD block."""
    spec_fold, gloss_fold = game_gloss_fold(mat)
    return {
        'backlight': min(max(float(mat.backlight_power), 0.0), 1.0),
        'rolloff': max(float(mat.subsurface_rolloff), 0.0) if mat.subsurface else 0.0,
        'spec_fold': float(spec_fold),
        'gloss_fold': float(gloss_fold),
    }


def look(
    visual,
    detail_strength: float = DEFAULT_DETAIL_STRENGTH,
    lod_grass_brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS,
    material=None,
) -> dict:
    """The build's lighting and Texture look settings and the constants the preview's own
    bake uses, for the 'model' event: the preview starts from these values."""
    return {
        'detail_strength': float(detail_strength),
        'brightness': float(lod_grass_brightness),
        'tint': [float(c) for c in visual.tint],
        'ambient_occlusion': float(visual.ambient_occlusion),
        'base_darkening': float(visual.base_darkening),
        'darkening_height': float(visual.darkening_height),
        'middle_darkening': float(visual.middle_darkening),
        'middle_width': float(visual.middle_width),
        'terrain_brightness': float(visual.terrain_brightness),
        'alpha_boost': float(visual.alpha_boost),
        'brightness_reference': visual.brightness_reference,
        'specular_spread': float(visual.specular_spread),
        'specular_gloss': float(visual.specular_gloss),
        'contour_tilt': float(visual.contour_tilt),
        'normal_bake': visual.normal_bake,
        'lean_angle': float(visual.lean_angle),
        'up_blend': float(visual.up_blend),
        'normal_map': visual.normal_map,
        'normal_map_strength': float(visual.normal_map_strength),
        'smooth_distant_normals': bool(visual.smooth_distant_normals),
        'backlight': float(visual.backlight),
        # the LOD shader and smooth/spec map from the grass material.
        'backlight_reference': visual.backlight_reference,
        'light_wrap': float(visual.light_wrap),
        'game_gloss': bool(visual.game_gloss),
        'sort_blades': bool(visual.sort_blades),
        'material': material_light(material) if material is not None else None,
        'lod_specular': float(visual.lod_specular),
        'alpha_cutoff': int(visual.alpha_threshold),
        'contour': {
            # (at default_tilt the bake uses base_up itself; at other tilts cos(tilt))
            'default_tilt': float(DEFAULT_CONTOUR_TILT),
            'base_up': float(V_BASE_UP),
            'base_horizontal': float(V_BASE_HORIZONTAL),
            'profile_min': float(V_PROFILE_MIN),
            'profile_max': float(V_PROFILE_MAX),
            'profile_strength': float(V_PROFILE_STRENGTH),
        },
        'specular': {
            'matte_floor': float(SPEC_MATTE_FLOOR),
            'gloss_threshold': float(SPEC_GLOSS_THRESHOLD),
            'gloss_range': float(SPEC_GLOSS_RANGE),
        },
        'dome_reach': float(DOME_REACH),
        'bleed_steps': int(BLEED_STEPS),
    }


def ridge_mask(detail: np.ndarray) -> np.ndarray:
    """The specular ridge mask of one baked tile, as 0..255."""
    return np.clip(np.floor(specular_ridge_mask(detail) * 255.0 + 0.5), 0, 255).astype(np.uint8)


def write_texture_aux(
    root: str | Path, texture: str, detail: np.ndarray, spec_raw: np.ndarray, mask: np.ndarray
) -> None:
    """The two preview images of one LOD texture, in the texture's layout (H x W)."""
    out = viewer_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(detail[..., :3], dtype=np.uint8), 'RGB').save(
        aux_path(root, texture, 'nd'), format='PNG', compress_level=3
    )
    sp = np.empty(detail.shape[:2] + (3,), np.uint8)
    sp[..., :2] = spec_raw[..., :2]
    sp[..., 2] = mask
    Image.fromarray(sp, 'RGB').save(aux_path(root, texture, 'sp'), format='PNG', compress_level=3)


def _rows(a, digits: int) -> list:
    return np.round(np.asarray(a, np.float64), digits).tolist()


def terrain_reference(mesh, blade_brightness) -> float | None:
    """The blade brightness a model's Terrain shading is measured against (terrain.py), or
    None when the model cannot have any: no vertex colours in its shader, or no usable
    brightness in the cache."""
    if blade_brightness is None or not getattr(mesh, 'shader_vertex_colors', False):
        return None
    hist = np.asarray(blade_brightness, np.float64)
    ref = terrain_brightness.reference_brightness(hist)
    return ref if hist.sum() > 0 and ref >= terrain_brightness.MIN_REFERENCE else None


def write_model(
    root: str | Path,
    model: str,
    mesh: SourceMesh,
    mat: MaterialRecord,
    staging_root: str | Path,
    blade_brightness=None,
) -> None:
    """The real grass model for the preview: mesh, material values and source textures.
    ``blade_brightness``: the model's brightness histogram over the cache (staging.py)."""
    n = len(mesh.vertices)

    def frame(a, fallback):
        return _rows(a if a is not None else np.broadcast_to(np.asarray(fallback, np.float32), (n, 3)), 5)

    def staged(resource: str) -> str:
        return resource if resource and staged_path(staging_root, resource).exists() else ''

    threshold = source_alpha_threshold(mesh, mat)
    data = {
        'model': model,
        'mesh': {
            'positions': _rows(mesh.vertices, 4),
            'uvs': _rows(mesh.uvs, 6),
            # T = +U, B = +V, as the billboard bake reads the source normal map.
            'normals': frame(mesh.normals, (0, 0, 1)),
            'tangents': frame(mesh.tangents, (1, 0, 0)),
            'bitangents': frame(mesh.bitangents, (0, 1, 0)),
            'colors': None if mesh.vertex_colors is None else _rows(mesh.vertex_colors, 4),
            'triangles': np.asarray(mesh.triangles, np.int64).tolist(),
        },
        'material': {
            'alpha_test': threshold is not None,
            'alpha_ref': int(threshold) if threshold is not None else 0,
            'alpha': float(np.clip(mat.alpha, 0, 1)),
            'uv_scale': [float(mat.u_scale), float(mat.v_scale)],
            'uv_offset': [float(mat.u_offset), float(mat.v_offset)],
            'tile': [bool(mat.tile_u), bool(mat.tile_v)],
            'two_sided': bool(mat.two_sided),
            'specular_multiplier': float(mat.specular_multiplier),
            'smoothness': float(mat.smoothness),
            'model_space_normals': bool(mat.model_space_normals),
            # The game multiplies vertex colours by the cache's blade brightness when the
            # shader has Vertex_Colors on.
            'vertex_colors': bool(mesh.shader_vertex_colors),
            'back_lighting': bool(mat.back_lighting),
            'backlight_power': float(mat.backlight_power),
            # for the game's shader: light wrapped round the blade, and the two
            # wetness values that decide how smoothness and specular multiplier are used
            # (-1 where the material and its templates have none).
            'subsurface': bool(mat.subsurface),
            'subsurface_rolloff': float(mat.subsurface_rolloff),
            'wetness_spec_scale': float(mat.wetness_spec_scale),
            'wetness_spec_power_scale': float(mat.wetness_spec_power_scale),
        },
        'textures': {
            'diffuse': staged(mat.diffuse),
            'normal': staged(mat.normal),
            'specular': staged(mat.specular) if mat.specular_enabled else '',
        },
        # Terrain shading on the LOD cards: vertex colour = 1 - strength * (1 - b / reference).
        'terrain_reference': terrain_reference(mesh, blade_brightness),
    }
    out = model_path(root, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')


def patch(cell: GidCell, model: str, variants: int, terrain=None, keep=None) -> dict | None:
    """Placements of ``model`` in the densest PATCH_SIZE square of ``cell``, or None.

    Every placement keeps its turn about the vertical axis, its scale and its brightness;
    its height and the tilt of a slope fit are dropped (the preview's ground is flat).
    'placements' rows: x, y (from the square's centre), yaw (radians), width scale, height
    scale, brightness, variation (0-based, as the proxies pick it), the LOD vertex colour
    (1 without Terrain shading) and 1 when the LOD has a card there, 0 when LOD
    density thinned it out. ``keep``: one mask per group of ``cell`` (LOD density), or None."""
    key = model.lower()
    rows = []
    for gi, g in enumerate(cell.groups):
        if g.model_path.lower() != key or not len(g.instances):
            continue
        inst = np.asarray(g.instances, np.float32)
        s = 1.0 + inst[:, 13]
        ws = s if g.uniform_scaling else np.ones(len(inst), np.float32)
        pick = variant_indices(cell.cell_x, cell.cell_y, inst, max(1, int(variants)), CELL_SIZE)
        colour = terrain.factor(inst[:, 3]) if terrain is not None else np.ones(len(inst), np.float32)
        yaw = np.arctan2(inst[:, 7], inst[:, 4])  # where the model's +X points
        lod = np.ones(len(inst), np.float32)
        if keep is not None and gi < len(keep) and len(keep[gi]) == len(inst):
            lod = np.asarray(keep[gi], np.float32)
        rows.append(np.column_stack([inst[:, 0], inst[:, 1], yaw, ws, s, inst[:, 3], pick, colour, lod]))
    if not rows:
        return None
    rows = np.concatenate(rows, axis=0).astype(np.float64)
    total = len(rows)
    bins = max(1, int(round(CELL_SIZE / PATCH_SIZE)))
    bx = np.clip((rows[:, 0] / PATCH_SIZE).astype(int), 0, bins - 1)
    by = np.clip((rows[:, 1] / PATCH_SIZE).astype(int), 0, bins - 1)
    counts = np.bincount(by * bins + bx, minlength=bins * bins)
    best = int(np.argmax(counts))
    rows = rows[by * bins + bx == best]
    in_square = len(rows)
    if in_square > PATCH_MAX:
        rows = rows[np.round(np.linspace(0, in_square - 1, PATCH_MAX)).astype(int)]
    rows[:, 0] -= (best % bins + 0.5) * PATCH_SIZE
    rows[:, 1] -= (best // bins + 0.5) * PATCH_SIZE
    digits = (2, 2, 5, 4, 4, 4, 0, 4, 0)
    return {
        'model': model,
        'cell': PureWindowsPath(cell.file_name).stem,
        'size': PATCH_SIZE,
        'in_cell': total,
        'in_square': in_square,
        'lod_cards': int(rows[:, 8].sum()),
        'placements': [[round(float(v), d) if d else int(v) for v, d in zip(r, digits)] for r in rows],
    }


def write_patch(root: str | Path, model: str, data: dict) -> None:
    out = patch_path(root, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')


def read_model_data(root: str | Path, model: str) -> dict:
    """What the preview asks for when it opens a model: the real grass and, once written,
    the patch. Raises FileNotFoundError until the model has been baked."""
    data = json.loads(model_path(root, model).read_text(encoding='utf-8'))
    p = patch_path(root, model)
    data['patch'] = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None
    return data


# ------------------------------------------------------------------- Texture look


@dataclass(frozen=True, slots=True)
class TextureLook:
    """The Texture look settings a texture can be made again with (not Billboard variants:
    those are other renders)."""

    detail_strength: float = DEFAULT_DETAIL_STRENGTH
    brightness: float = DEFAULT_LOD_GRASS_BRIGHTNESS
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    base_darkening: float = 5.0
    darkening_height: float = 20.0
    alpha_cutoff: int = 128
    terrain_brightness: float = 0.0
    alpha_boost: float = 100.0  # percent
    brightness_reference: str = 'calibrated'
    ambient_occlusion: float = 100.0  # percent
    middle_darkening: float = 20.0  # percent
    middle_width: float = 20.0  # percent of the tuft's half-width


def write_look_source(
    root: str | Path,
    texture: str,
    raw: np.ndarray,
    alpha: np.ndarray,
    matched: np.ndarray,
    occlusion: np.ndarray,
    offsets,
    tile_size: tuple[int, int],
    polygons,
    blade_brightness=None,
    crossings=None,
    calibration: float | None = None,
) -> None:
    """What ``rebake_diffuse`` needs for one LOD texture, in the texture's layout.

    ``raw``: the renders as reduced to the texture, before Detail strength, Brightness, tint
    and darkening (H x W x 4). ``alpha``: the finished texture's alpha (texels the cards gave
    up are 0). ``matched``: the alpha before Alpha boost. ``occlusion``: the baked ambient
    occlusion (ao.reduce; 255 = open). ``offsets``: top-left texel of every render; ``tile_size``: their (width,
    height). ``polygons``: the card polygons drawn from the texture, in its UVs.
    ``blade_brightness``: the model's brightness histogram, when it can have Terrain
    brightness. ``crossings``: every render's (column of the arms' crossing, half the tuft's
    width) in its own texels (shading.crossing_columns), for Core darkening. ``calibration``:
    the grass type's gain with Brightness reference Calibrated (calibration.py), when the build
    found one."""
    out = look_path(root, texture)
    out.parent.mkdir(parents=True, exist_ok=True)
    polys = [np.asarray(p, np.float64).reshape(-1, 2) for p in polygons]
    np.savez_compressed(
        out,
        raw=np.asarray(raw, np.uint8),
        alpha=np.asarray(alpha, np.uint8),
        matched=np.asarray(matched, np.uint8),
        occlusion=np.asarray(occlusion, np.uint8),
        offsets=np.asarray(offsets, np.int64).reshape(-1, 2),
        tile=np.asarray(tile_size, np.int64),
        poly=np.concatenate(polys, axis=0) if polys else np.zeros((0, 2), np.float64),
        poly_n=np.asarray([len(p) for p in polys], np.int64),
        hist=np.zeros(0, np.int64) if blade_brightness is None else np.asarray(blade_brightness, np.int64),
        cross=np.zeros((0, 2), np.float64) if crossings is None else np.asarray(crossings, np.float64).reshape(-1, 2),
        gain=np.asarray([] if calibration is None else [float(calibration)], np.float64),
    )


def rebake_diffuse(root: str | Path, texture: str, look: TextureLook) -> list[np.ndarray]:
    """The mip levels of a LOD texture (RGBA, before compression) for other Texture look
    settings, made by the code the build makes them with.

    At the build's own settings this is exactly what the build handed to the compressor.
    Detail strength, Brightness, tint, darkening and Terrain shading (its gain) only
    change colour, and the cards are fitted to alpha alone, so for those the result is what
    a build with these settings would compress. Alpha cutoff also moves the cards in a
    build; here the cards and the texels they gave up stay as built, and the mip levels keep
    their coverage at the new cutoff. Alpha boost works the same way: the texture's alpha is
    boosted again from the alpha before the boost, and the cards stay as built (a build fits
    them to the new alpha)."""
    with np.load(look_path(root, texture)) as src:
        raw, alpha, matched, occlusion = src['raw'], src['alpha'], src['matched'], src['occlusion']
        offsets, (tw, th) = src['offsets'], (int(x) for x in src['tile'])
        points, counts, hist = src['poly'], src['poly_n'], src['hist']
        # (empty when the bake gave no crossings: then the middle of each render's visible columns)
        cross = src['cross']
        # the grass type's gain with Calibrated (none from a build of another reference: 1)
        gain_cal = float(src['gain'][0]) if 'gain' in src.files and len(src['gain']) else 1.0
    with Image.open(aux_path(root, texture, 'nd'), formats=['PNG']) as im:
        detail = np.asarray(im.convert('RGB'))
    plan = terrain_brightness.plan(hist if len(hist) else None, look.terrain_brightness)
    gain = plan.gain if plan is not None else 1.0
    tint = tuple(float(c) * gain for c in look.tint)
    out = np.zeros_like(raw)
    calibrated = look.brightness_reference == 'calibrated'
    for i, (x, y) in enumerate(offsets):
        tile = (slice(int(y), int(y) + th), slice(int(x), int(x) + tw))
        rgba = apply_a8_diffuse(
            raw[tile],
            detail[tile],
            detail_strength=look.detail_strength,
            brightness_percent=100.0 if calibrated else look.brightness,
            reference=look.brightness_reference,
            occlusion=ambient.factor(occlusion[tile], float(look.ambient_occlusion) / 100.0),
        )
        rgba = apply_tint_and_darkening(
            rgba,
            tint,
            look.base_darkening,
            look.darkening_height,
            look.middle_darkening,
            look.middle_width,
            tuple(cross[i]) if i < len(cross) else None,
        )
        if calibrated:
            # made at 100 % of the source colour, then Brightness x the grass type's gain over
            # the texels the cards kept, as the build makes it (pipeline._finish_view_textures)
            kept = rgba.copy()
            kept[..., 3] = np.where(alpha[tile] == 0, 0, rgba[..., 3])
            rgba[..., :3] = rescale_brightness(kept, float(look.brightness) / 100.0 * gain_cal)[..., :3]
        out[tile] = rgba
    # (boosting keeps 0 at 0 and anything above 0 above it: the visible texels A8 and the
    # darkening read are the same at every boost)
    out[..., 3] = boost_alpha(matched, float(look.alpha_boost) / 100.0)
    out[alpha == 0] = 0  # the texels the cards gave up
    polygons, first = [], 0
    for n in counts:
        polygons.append([tuple(p) for p in points[first : first + int(n)]])
        first += int(n)
    threshold = int(look.alpha_cutoff)
    return mip_chain(out, threshold=threshold, erase=cardfit.footprint_eraser(polygons, threshold=threshold))


def reduced_level(levels, limit: int = 1024) -> int:
    """The first mip level of a source texture no larger than ``limit`` on its long side."""
    for lv in levels:
        if max(lv.width, lv.height) <= limit:
            return int(lv.level)
    return int(levels[-1].level) if levels else 0
