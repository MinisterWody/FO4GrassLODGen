"""Advanced visual settings: one definition shared by the CLI, WebUI and pipeline.

Texture look:      billboard variants, colour tint R/G/B, ambient occlusion, base darkening + height, alpha cutoff,
                   alpha boost, brightness reference, terrain shading.
Lighting response: Specular strength + specular coverage + gloss limit + game gloss (the grass
                   material's smoothness and specular multiplier used twice, as the game does),
                   backlight + backlight reference (a fixed value, or the grass material's)
                   + light wrap (the grass material's subsurface rolloff), normal bake
                   (Contour, Lean or Off) + contour tilt + lean angle,
                   up blend (the bake turned toward straight up), normal map (off, or a
                   per-texel map on top of the bake; with the bake off the map alone turns
                   the light away from the card's face) + normal map strength.
Blade sorting:     split blades by arm (High and Ultra: each arm renders the source triangles
                   that face its way).
LOD density:       the share of the grass cards the LOD keeps (thinning.py) and the
                   Culling settings that pick them: area weighting, cell weighting, type balance,
                   neighbour weight, footprint size, protect lone grass, remove duplicates.
                   LOD level: LOD4 (LOD density) or LOD4 and LOD8, each with its own density
                   (LOD4 density, LOD8 density; the LOD8 cards are taken from the LOD4 ones).
Performance:       card trim (smaller cards that give up stray texels), build atlas (one
                   diffuse + one smooth/spec texture for all grass), render scale (the
                   resolution grass is rendered at before it is reduced to its texture).
(Detail strength and Brightness predate this module and keep their own options.)

Two sets of defaults: ``VisualSettings()`` is the plain look, what the pipeline uses when given no settings. The options'
defaults (``Option.default``, :func:`shipped`) are what the WebUI and the command line start
from: the user's tested build (defaults.VISUAL).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass

from . import defaults as _shipped
from .shading import BRIGHTNESS_REFERENCES, SPEC_GLOSS_RANGE, V_BASE_UP
from .variants import MAX_VARIANTS

NORMAL_BAKES = ('contour', 'lean', 'off')  # off: the card's own frame
NORMAL_MAPS = ('off', 'detail', 'dome', 'both')  # normalmap.py
# Backlight source: what Backlight is a percentage of. 'fixed' is 1.0, the
# value every LOD shape had before; 'material' is the grass material's backlight power.
BACKLIGHT_REFERENCES = ('fixed', 'material')
CARD_TRIMS = ('off', 'light', 'medium', 'strong')  # cardfit.TRIM_LEVELS
RENDER_SCALES = {'full': 1, 'half': 2, 'quarter': 4}  # divisor of the render resolution
# LOD level: the object LOD levels that get grass. '4': LOD4 only, at LOD density; '4+8': LOD4
# and LOD8, at LOD4 density and LOD8 density.
LOD_LEVELS = ('4', '4+8')
# Contour tilt: the angle from straight up of a Contour card's outer corners. The
# default is the angle of the corner direction used (0.68 up); at that value
# the bake uses 0.68 itself, so a default build is unchanged.
DEFAULT_CONTOUR_TILT = round(math.degrees(math.acos(V_BASE_UP)), 1)  # 47.2
# name -> (allowed values, what to say when the value is not one of them)
CHOICES = {
    'normal_bake': (NORMAL_BAKES, 'Normal bake must be Contour, Lean or Off.'),
    'normal_map': (NORMAL_MAPS, 'Normal map must be off, detail, dome or both.'),
    'card_trim': (CARD_TRIMS, 'Card trim must be off, light, medium or strong.'),
    'render_scale': (tuple(RENDER_SCALES), 'Render scale must be full, half or quarter.'),
    'brightness_reference': (BRIGHTNESS_REFERENCES, 'Brightness reference must be calibrated, source or legacy.'),
    'backlight_reference': (BACKLIGHT_REFERENCES, 'Backlight source must be fixed or material.'),
    'lod_level': (LOD_LEVELS, 'LOD level must be 4 or 4+8.'),
}
SWITCHES = (
    'build_atlas',
    'game_gloss',
    'sort_blades',
    'smooth_distant_normals',
    'variants_auto',
    'protect_lone',
    'remove_duplicates',
)  # on/off options
# Auto billboard variants: every grass type starts at this many, and with Build atlas
# gets more, up to MAX_VARIANTS, while the atlas stays the size these need.
AUTO_VARIANTS_BASE = 4
_TRUE = ('1', 'true', 'on', 'yes')
_FALSE = ('0', 'false', 'off', 'no')


@dataclass(frozen=True)
class Option:
    name: str
    flag: str
    default: float | str | bool
    low: float | None = None
    high: float | None = None
    digits: int = 2
    label: str = ''
    unit: str = ''


OPTIONS: tuple[Option, ...] = (
    Option('variants_auto', '--variants-auto', False, label='Auto billboard variants'),
    Option('billboard_variants', '--billboard-variants', 4.0, 1.0, float(MAX_VARIANTS), 0, 'Billboard variants'),
    Option('tint_r', '--tint-r', 1.0, 0.5, 1.5, 2, 'Colour tint red'),
    Option('tint_g', '--tint-g', 1.0, 0.5, 1.5, 2, 'Colour tint green'),
    Option('tint_b', '--tint-b', 1.0, 0.5, 1.5, 2, 'Colour tint blue'),
    Option('ambient_occlusion', '--ambient-occlusion', 0.0, 0.0, 100.0, 0, 'Ambient occlusion', '%'),
    Option('base_darkening', '--base-darkening', 0.0, 0.0, 60.0, 0, 'Base darkening', '%'),
    Option('darkening_height', '--darkening-height', 40.0, 10.0, 100.0, 0, 'Darkening height', '%'),
    Option('middle_darkening', '--middle-darkening', 0.0, 0.0, 60.0, 0, 'Core darkening', '%'),
    Option('middle_width', '--middle-width', 30.0, 10.0, 100.0, 0, 'Core width', '%'),
    Option('alpha_cutoff', '--alpha-cutoff', 128.0, 64.0, 192.0, 0, 'Alpha cutoff'),
    Option('alpha_boost', '--alpha-boost', 100.0, 0.0, 100.0, 0, 'Alpha boost', '%'),
    Option('brightness_reference', '--brightness-reference', 'legacy', label='Brightness reference'),
    Option('terrain_brightness', '--terrain-brightness', 0.0, 0.0, 100.0, 0, 'Terrain shading', '%'),
    Option('lod_specular', '--lod-specular', 35.0, 0.0, 100.0, 0, 'Specular strength', '%'),
    Option('specular_spread', '--specular-spread', 0.0, 0.0, 100.0, 0, 'Specular coverage', '%'),
    Option('specular_gloss', '--specular-gloss', SPEC_GLOSS_RANGE, 0.0, 0.7, 2, 'Gloss limit'),
    Option('game_gloss', '--game-gloss', False, label='Gloss matching'),
    Option('backlight', '--backlight', 100.0, 0.0, 100.0, 0, 'Backlight', '%'),
    Option('backlight_reference', '--backlight-reference', 'fixed', label='Backlight source'),
    Option('light_wrap', '--light-wrap', 0.0, 0.0, 100.0, 0, 'Light wrap', '%'),
    Option('normal_bake', '--normal-bake', 'contour', label='Normal bake'),
    Option('contour_tilt', '--contour-tilt', DEFAULT_CONTOUR_TILT, 0.0, 85.0, 1, 'Contour tilt', ' degrees'),
    Option('lean_angle', '--lean-angle', 24.0, 10.0, 45.0, 1, 'Lean angle', ' degrees'),
    Option('up_blend', '--up-blend', 0.0, 0.0, 100.0, 0, 'Up blend', '%'),
    Option('normal_map', '--normal-map', 'off', label='Normal map'),
    Option('normal_map_strength', '--normal-map-strength', 100.0, 0.0, 400.0, 0, 'Normal map strength', '%'),
    Option('smooth_distant_normals', '--smooth-distant-normals', False, label='Normal map filtering'),
    Option('sort_blades', '--sort-blades', False, label='Split blades by arm'),
    Option('card_trim', '--card-trim', 'light', label='Card trim'),
    Option('render_scale', '--render-scale', 'full', label='Render scale'),
    Option('build_atlas', '--build-atlas', False, label='Build atlas'),
    # LOD density and Culling: 100 % keeps every card (no thinning).
    Option('lod_density', '--lod-density', 100.0, 10.0, 100.0, 0, 'LOD density', '%'),
    Option('area_density', '--area-density', 2.0, 0.0, 4.0, 1, 'Area weighting'),
    Option('cell_density', '--cell-density', 2.0, 0.0, 4.0, 1, 'Cell weighting'),
    Option('type_balance', '--type-balance', 0.0, 0.0, 100.0, 0, 'Type balance', '%'),
    Option('neighbour_weight', '--neighbour-weight', 15.0, 0.0, 50.0, 0, 'Neighbour weight', '%'),
    Option('footprint_size', '--footprint-size', 100.0, 50.0, 150.0, 0, 'Footprint size', '%'),
    Option('protect_lone', '--protect-lone', True, label='Protect lone grass'),
    Option('remove_duplicates', '--remove-duplicates', True, label='Remove duplicates'),
    Option('lod_level', '--lod-level', '4', label='LOD level'),
    Option('lod4_density', '--lod4-density', 100.0, 10.0, 100.0, 0, 'LOD4 density', '%'),
    Option('lod8_density', '--lod8-density', 25.0, 10.0, 100.0, 0, 'LOD8 density', '%'),
)
OPTIONS = tuple(
    Option(o.name, o.flag, _shipped.VISUAL.get(o.name, o.default), o.low, o.high, o.digits, o.label, o.unit)
    for o in OPTIONS
)
BY_NAME = {o.name: o for o in OPTIONS}


@dataclass(frozen=True)
class VisualSettings:
    variants_auto: bool = False
    billboard_variants: float = 4.0
    tint_r: float = 1.0
    tint_g: float = 1.0
    tint_b: float = 1.0
    ambient_occlusion: float = 0.0
    base_darkening: float = 0.0
    darkening_height: float = 40.0
    middle_darkening: float = 0.0
    middle_width: float = 30.0
    alpha_cutoff: float = 128.0
    alpha_boost: float = 100.0
    brightness_reference: str = 'legacy'
    terrain_brightness: float = 0.0
    lod_specular: float = 35.0
    specular_spread: float = 0.0
    specular_gloss: float = SPEC_GLOSS_RANGE
    game_gloss: bool = False
    backlight: float = 100.0
    backlight_reference: str = 'fixed'
    light_wrap: float = 0.0
    normal_bake: str = 'contour'
    contour_tilt: float = DEFAULT_CONTOUR_TILT
    lean_angle: float = 24.0
    up_blend: float = 0.0
    normal_map: str = 'off'
    normal_map_strength: float = 100.0
    smooth_distant_normals: bool = False
    sort_blades: bool = False
    card_trim: str = 'light'
    render_scale: str = 'full'
    build_atlas: bool = False
    lod_density: float = 100.0
    area_density: float = 2.0
    cell_density: float = 2.0
    type_balance: float = 0.0
    neighbour_weight: float = 15.0
    footprint_size: float = 100.0
    protect_lone: bool = True
    remove_duplicates: bool = True
    lod_level: str = '4'
    lod4_density: float = 100.0
    lod8_density: float = 25.0

    @property
    def lod8(self) -> bool:
        """True with LOD level LOD4 and LOD8: the grass gets an LOD8 level as well."""
        return self.lod_level == '4+8'

    @property
    def lod4_share(self) -> float:
        """The LOD4 level's density in %: LOD density, or LOD4 density with LOD4 and LOD8."""
        return float(self.lod4_density if self.lod8 else self.lod_density)

    @property
    def lod8_share(self) -> float | None:
        """The LOD8 level's density in % (never above LOD4's: its cards are taken from LOD4's),
        None without LOD8."""
        return min(float(self.lod8_density), self.lod4_share) if self.lod8 else None

    @property
    def thinning(self) -> bool:
        """True when the LOD4 level keeps fewer than all grass cards (its density below 100 %)."""
        return self.lod4_share < 100.0

    @property
    def lod8_thinning(self) -> bool:
        """True when there is an LOD8 level that keeps fewer cards than LOD4."""
        return self.lod8 and self.lod8_share < self.lod4_share

    @property
    def alpha_threshold(self) -> int:
        return int(round(self.alpha_cutoff))

    @property
    def lean_deg(self) -> float | None:
        """Edge lean for the Lean bake, None for the others."""
        return float(self.lean_angle) if self.normal_bake == 'lean' else None

    @property
    def boost(self) -> float:
        """Alpha boost as 0..1."""
        return float(self.alpha_boost) / 100.0

    @property
    def spread(self) -> float:
        """Specular coverage as 0..1."""
        return float(self.specular_spread) / 100.0

    @property
    def wrap(self) -> float:
        """Light wrap as 0..1: the share of the grass material's subsurface rolloff the LOD gets."""
        return float(self.light_wrap) / 100.0

    @property
    def lod_passthru(self) -> bool:
        """True with Light wrap above 0: xLODGen is told to keep the proxies' own shader."""
        return self.light_wrap > 0.0

    @property
    def variant_count(self) -> int:
        """Billboard variants of every grass type, or with Auto the count each starts at
        (with Build atlas the bake gives some more, pipeline.bake_runtime_textures)."""
        return AUTO_VARIANTS_BASE if self.variants_auto else max(1, int(self.billboard_variants))

    @property
    def auto_variants(self) -> bool:
        """Auto with Build atlas: the variants fill the atlas (without it there is no shared
        space to fill, and Auto is AUTO_VARIANTS_BASE)."""
        return self.variants_auto and self.build_atlas

    @property
    def shared_specular(self) -> bool:
        """True when every texel of the smooth/spec map would be the same: with LOD
        specular 0 (R and G are 0), or with Light wrap above 0, where xLODGen keeps our shader but
        sets its specular colour to 0 (R does nothing) and its glossiness to 80 (any G above a few
        levels saturates). Every texture set then points at one 4 x 4 map
        (naming.shared_specular_texture()), as the normal slot does without a Normal map."""
        return self.lod_passthru or self.lod_specular <= 0.0

    @property
    def shared_gloss_level(self) -> int:
        """G of the shared smooth/spec map: 1 (gloss 80 / 255 = 0.31 in the game, the step nearest
        the real grass's ~0.23) with Light wrap and Gloss matching; 0 (matte) otherwise."""
        return 1 if self.lod_passthru and self.game_gloss else 0

    @property
    def material_light(self) -> bool:
        """True when the LOD shader takes values from the grass materials (backlight or wrap):
        the proxies then carry one backlight and one rolloff per LOD block (pipeline.block_light)."""
        return self.backlight_reference == 'material' or self.light_wrap > 0.0

    @property
    def contour_up(self) -> float:
        """Up component of a Contour card's outer corner direction (cos of Contour tilt)."""
        return contour_up(self.contour_tilt)

    @property
    def bake_normals(self) -> bool:
        """False with Normal bake off: the cards keep their own frame (sideways, down the
        card, face) and the normal map is an ordinary one, flat on the card's face."""
        return self.normal_bake != 'off'

    @property
    def up_fraction(self) -> float:
        """Up blend as 0..1: how far the bake is turned toward straight up (nothing to turn
        with the bake off)."""
        return float(self.up_blend) / 100.0 if self.bake_normals else 0.0

    @property
    def normal_maps(self) -> bool:
        return self.normal_map != 'off'

    @property
    def render_divisor(self) -> int:
        return RENDER_SCALES[self.render_scale]

    @property
    def tint(self) -> tuple[float, float, float]:
        return (float(self.tint_r), float(self.tint_g), float(self.tint_b))

    def to_dict(self) -> dict:
        return asdict(self)


def contour_up(tilt_degrees: float) -> float:
    """cos(tilt), but exactly the long-standing 0.68 at the default tilt."""
    t = float(tilt_degrees)
    return V_BASE_UP if t == DEFAULT_CONTOUR_TILT else math.cos(math.radians(t))


def coerce(name: str, raw, *, strict: bool):
    """One option from user input. ``strict`` raises on a bad value, else returns the default."""
    o = BY_NAME[name]
    if raw in (None, ''):
        return o.default
    if name in SWITCHES:
        if isinstance(raw, bool):
            return raw
        value = str(raw).strip().lower()
        if value in _TRUE or value in _FALSE:
            return value in _TRUE
        if strict:
            raise ValueError(f'{o.label} must be on or off.')
        return o.default
    if name in CHOICES:
        allowed, message = CHOICES[name]
        value = str(raw).strip().lower()
        if value in allowed:
            return value
        if strict:
            raise ValueError(message)
        return o.default
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        value = None
    if value is not None and o.low <= value <= o.high:
        return round(value, o.digits)
    if strict:
        label = o.label or name
        unit = '%' if o.unit == '%' else ''
        raise ValueError(f'{label} must be between {o.low:g}{unit} and {o.high:g}{unit}.')
    return o.default


def from_mapping(data: dict, *, strict: bool) -> VisualSettings:
    return VisualSettings(**{o.name: coerce(o.name, data.get(o.name), strict=strict) for o in OPTIONS})


def add_arguments(ap) -> None:
    """CLI options for every visual setting (validated by :func:`from_args`)."""
    for o in OPTIONS:
        if o.name == 'normal_bake':
            ap.add_argument(
                o.flag,
                type=str.lower,
                choices=NORMAL_BAKES,
                default=o.default,
                help='Card shading: contour (follows each grass shape), lean '
                '(even, the same on both arms where they cross) or off (the plain card faces; '
                'with --normal-map the map alone shapes the light)',
            )
            continue
        if o.name == 'normal_map':
            ap.add_argument(
                o.flag,
                choices=NORMAL_MAPS,
                default=o.default,
                help='A normal map per grass texture on top of the normal bake: off (one flat map for all '
                'grass), detail (the grass normal map), dome (rounded like a ball) or both. '
                'With --normal-bake off it is an ordinary normal map of the card',
            )
            continue
        if o.name == 'card_trim':
            ap.add_argument(
                o.flag,
                choices=CARD_TRIMS,
                default=o.default,
                help='Smaller cards that give up stray texels at blade tips: off, light (default), medium or strong',
            )
            continue
        if o.name == 'brightness_reference':
            ap.add_argument(
                o.flag,
                choices=BRIGHTNESS_REFERENCES,
                default=o.default,
                help='What Brightness is a percentage of: calibrated (default; each grass type\'s own '
                'match to its full grass, worked out by the build), source (the grass texture\'s own colour) '
                'or legacy (the colour fitted in 0.2.9.12, darker and warmer than the source)',
            )
            continue
        if o.name == 'backlight_reference':
            ap.add_argument(
                o.flag,
                choices=BACKLIGHT_REFERENCES,
                default=o.default,
                help='What Backlight is a percentage of: fixed (default; 1.0 for all grass) or material '
                '(each grass material\'s own backlight power, at most 1, averaged over each LOD block)',
            )
            continue
        if o.name == 'lod_level':
            ap.add_argument(
                o.flag,
                choices=LOD_LEVELS,
                default=o.default,
                help='The object LOD levels that get grass: 4 (default; LOD4, at --lod-density) or 4+8 '
                '(LOD4 and LOD8, at --lod4-density and --lod8-density; the LOD8 cards are taken from the LOD4 '
                'ones, and xLODGen must generate object LOD level 8 too)',
            )
            continue
        if o.name == 'render_scale':
            ap.add_argument(
                o.flag,
                choices=tuple(RENDER_SCALES),
                default=o.default,
                help='Resolution grass is rendered at before it is reduced to its texture: '
                'full (default), half or quarter. Lower is faster; blade edges are sampled more coarsely',
            )
            continue
        if o.name in SWITCHES:
            # --x / --no-x (some are on by default)
            ap.add_argument(
                o.flag,
                action=argparse.BooleanOptionalAction,
                default=None,
                help=_SWITCH_HELP[o.name] + f' (default {"on" if o.default else "off"})',
            )
            continue
        unit = (o.unit or '').replace('%', '%%')  # argparse formats help strings with %
        ap.add_argument(
            o.flag, default=None, help=f'{o.label}, {o.low:g} to {o.high:g}{unit} (default {o.default:g}{unit})'
        )


_SWITCH_HELP = {
    'build_atlas': 'Pack every grass billboard into one diffuse and one smooth/spec texture (fewer draw calls)',
    'sort_blades': 'Quality High and Ultra: render on each card arm only the blades of the grass model that face '
    'that arm\'s way (the arms differ less where they cross)',
    'smooth_distant_normals': 'With a normal map: when it is reduced for distance (its mip levels), average the '
    'blades\' sideways tilt without left and right cancelling, for even shading at a distance with both arms lit '
    'alike; off gives each reduced texel the full tilt of whichever side wins (speckled at some sun angles)',
    'game_gloss': 'Use each grass material\'s smoothness and specular multiplier twice in the LOD smooth/spec '
    'map, as the game does for real grass (less gloss and specular)',
    'protect_lone': 'With a LOD density below 100: never remove a lone grass card (no card of its grass '
    'within three footprint radii in the cache), even if fewer cards are removed than asked',
    'remove_duplicates': 'With a LOD density below 100: first remove cards of one grass on the same spot',
    'variants_auto': 'Billboard variants chosen by the build: 4 per grass type, and with --build-atlas as many '
    'more (up to 8) as the atlas has room for, evenly first, then the most placed grass types',
}


def from_args(args) -> VisualSettings:
    data = {o.name: getattr(args, o.name, None) for o in OPTIONS}
    # A count given on the command line is meant to be used: it turns Auto off unless
    # --variants-auto is given too.
    if data.get('billboard_variants') is not None and data.get('variants_auto') is None:
        data['variants_auto'] = False
    return from_mapping(data, strict=True)


def cli_arguments(v: VisualSettings) -> list[str]:
    out = []
    for o in OPTIONS:
        value = getattr(v, o.name)
        if o.name in SWITCHES:
            out += [o.flag if value else '--no-' + o.flag[2:]]
        else:
            out += [o.flag, value if isinstance(value, str) else f'{value:g}']
    return out


def shipped() -> VisualSettings:
    """The settings a new build starts from (the options' defaults, defaults.VISUAL)."""
    return from_mapping({}, strict=False)
