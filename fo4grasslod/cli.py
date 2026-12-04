from __future__ import annotations
import argparse
import json
import sys
import threading
from pathlib import Path
from . import visual as visual_options
from .canvas_opt import BASE_SIZES, DEFAULT_BASE_SIZE, TRIANGLE_ALLOWANCE
from .pipeline import run_full_build, timings_text, variant_plan_text
from .lodgen import OPTIONS_NAME
from .gid import WORLDSPACE, discover_gid_files
from .worldspaces import KNOWN_NAMES, normalize_selection
from .postbuild import cleanup_xedit_artifacts, install_xlodgen_options, launch_xlodgen
from .filters import DEFAULT_BYPASS_MODEL_TOKENS, configure_bypass_model_tokens
from . import defaults as shipped
from .grasscull import CULL_LEVELS, cull_flags
from .quality import QUALITIES, QUALITY_HELP, QUALITY_LABELS
from .shading import BRIGHTNESS_MAX, BRIGHTNESS_MIN

_PROGRESS_PREFIX = '@@FO4GRASSLOD_PROGRESS '
_EVENT_PREFIX = '@@FO4GRASSLOD_EVENT '
# Events come from the billboard baking threads while the main thread reports progress.
# Each machine-readable line is written whole, under one lock, so lines never interleave.
_JSON_LINE_LOCK = threading.Lock()


def _write_json_line(text: str) -> None:
    with _JSON_LINE_LOCK:
        sys.stdout.write(text + '\n')
        sys.stdout.flush()


def _emit_json_progress(phase: str, percent: float, message: str, **extra) -> None:
    payload = {'phase': phase, 'percent': round(float(percent), 2), 'message': message}
    payload.update(extra)
    _write_json_line(_PROGRESS_PREFIX + json.dumps(payload, ensure_ascii=False))


def _emit_json_event(event: dict) -> None:
    """One build event for the WebUI's live panels. ASCII-only, so no console code page can break it."""
    _write_json_line(_EVENT_PREFIX + json.dumps(event, ensure_ascii=True, separators=(',', ':')))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='fo4grasslod',
        description='Fallout 4 GID -> Object LOD grass build-resource generator',
    )
    ap.add_argument('--fo4edit', required=True, help='Path to FO4Edit.exe/xEdit executable')
    ap.add_argument(
        '--gids', default=None, help='Grass cache folder containing <worldspace>*.gid (Commonwealth*.gid, ...)'
    )
    ap.add_argument(
        '--worldspaces',
        default=None,
        help='the worldspaces that get grass LOD, by editor ID, comma-separated (default: Commonwealth; '
        'for example Commonwealth,DLC03FarHarbor,NukaWorld). With --generate-gid their child worldspaces '
        'get a grass cache too',
    )
    ap.add_argument(
        '--generate-gid',
        action='store_true',
        help='Generate the grass cache from the load order (resolved by xEdit) into '
        'Output/_staging/GeneratedGrass instead of reading --gids (report: Output/generation_report.json)',
    )
    ap.add_argument(
        '--game-ini-dir',
        default=None,
        help='Folder with Fallout4.ini/Fallout4Custom.ini for [Grass] settings (default: My Games\\Fallout4)',
    )
    ap.add_argument(
        '--cull-grass',
        nargs='?',
        const='light',
        default=None,
        choices=CULL_LEVELS,
        metavar='LEVEL',
        help=f'Grass cache culling (only with --generate-gid): off, light, medium or strong (default '
        f'{shipped.CULL_GRASS}; --cull-grass alone is light). It removes grass that cannot be seen from the '
        'generated grass cache before any LOD is made; the culled cache goes to Output/Runtime/Grass, so '
        'the game uses it too. light: blades standing inside roads, rocks, rubble and buildings (No Grass '
        'In Objects\' test); medium: also the grass sealed inside buildings that cannot be entered and inside big '
        'rocks; strong: also grass under cover that sees almost none of the sky (report: '
        'Output/cull_report.json, with the places and console commands to each)',
    )
    ap.add_argument(
        '--no-cull-grass',
        dest='cull_grass',
        action='store_const',
        const='off',
        help='The same as --cull-grass off',
    )
    ap.add_argument(
        '--cull-config',
        default=None,
        help='GrassControl.ini-style file with [RayCastConfig] settings for --cull-grass '
        '(default: GrassCull.ini in the tool folder if present, else the No Grass In Objects defaults)',
    )
    ap.add_argument(
        '--workers',
        default='auto',
        help='auto or a positive integer; controls parallel billboard baking and proxy-cell generation',
    )
    ap.add_argument(
        '--renderer',
        choices=('cpu', 'gpu'),
        default='gpu',
        help='where the billboard renders run: gpu (default; needs the wgpu package and a Direct3D 12 or '
        'Vulkan GPU, and falls back to the CPU without them) or cpu. The GPU output differs slightly from the '
        'CPU output.',
    )
    ap.add_argument(
        '--resource-reader',
        choices=('check', 'own', 'xedit'),
        default='own',
        help='where the game files come from: own (default; the built-in reader, xEdit only '
        'as a fallback), check (xEdit, with the built-in reader run alongside and compared, see parity_report.json) or '
        'xedit (xEdit only)',
    )
    ap.add_argument(
        '--rust',
        '--native',  # its old name, still read
        dest='rust',
        choices=('check', 'on', 'off'),
        default='on',
        help='the Rust code: on (default; the Rust code, the Python as '
        'its fallback), check (the Rust code and the Python run side by side, the Python result is used and how '
        'they compare goes to parity_report.json) or off (Python only)',
    )
    ap.add_argument(
        '--worker-ram-reserve',
        type=float,
        default=20.0,
        help='Percent of total physical RAM reserved from Auto proxy-worker selection (0 to 90, default 20)',
    )
    ap.add_argument(
        '--texconv',
        default=None,
        help="Optional path to texconv.exe. Diffuse becomes BC7 quick and smooth/spec BC5 while preserving this tool's mip chain.",
    )
    ap.add_argument(
        '--xlodgen',
        default=None,
        help='Optional path to xLODGen/FO4LODGen executable. On success the options file is installed and xLODGen is launched into Output\\Runtime.',
    )
    ap.add_argument(
        '--quality',
        choices=QUALITIES,
        default=None,
        help='Textures and card planes per grass model: '
        + '; '.join(QUALITY_LABELS[q] for q in QUALITIES)
        + f' (default {shipped.QUALITY}). '
        + ' '.join(f'{q.title()}: {QUALITY_HELP[q]}' for q in QUALITIES),
    )
    ap.add_argument(
        '--no-adaptive-geometry',
        action='store_true',
        help='Disable tight triangle/quad card fitting and use rectangular crossed quads',
    )
    ap.add_argument(
        '--skip-generation', default=None, help='Comma-separated model-path keywords to skip. Empty disables skipping.'
    )
    ap.add_argument(
        '--triangle-allowance',
        type=float,
        default=TRIANGLE_ALLOWANCE,
        help=f'Adaptive-geometry triangle allowance, 1.00 to 5.00 (default {TRIANGLE_ALLOWANCE:.2f})',
    )
    ap.add_argument(
        '--base-size',
        type=int,
        choices=BASE_SIZES,
        default=None,
        help=f'Billboard texture size: every texture holds between N*N/2 and N*N texels in the power-of-two shape that fits best (default {DEFAULT_BASE_SIZE})',
    )
    ap.add_argument(
        '--detail-strength',
        type=float,
        default=shipped.DETAIL_STRENGTH,
        help=f'A8 normal-derived diffuse detail strength, 0.0 to 3.0 (default {shipped.DETAIL_STRENGTH:g})',
    )
    ap.add_argument(
        '--lod-grass-brightness',
        type=float,
        default=shipped.LOD_GRASS_BRIGHTNESS,
        help=f'Brightness: LOD grass diffuse brightness in percent of the Brightness reference, {BRIGHTNESS_MIN:g} to {BRIGHTNESS_MAX:g} (default {shipped.LOD_GRASS_BRIGHTNESS:g})',
    )
    visual_options.add_arguments(ap)
    ap.add_argument('--output', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--progress-json', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    from . import __version__

    # the log's first line says which version built it
    print(f'FO4GrassLODGen {__version__}', flush=True)
    if not args.generate_gid and not args.gids:
        ap.error('--gids is required unless --generate-gid is given')
    if not 1.0 <= args.triangle_allowance <= 5.0:
        ap.error('--triangle-allowance must be between 1.00 and 5.00')
    if not 0.0 <= args.worker_ram_reserve <= 90.0:
        ap.error('--worker-ram-reserve must be between 0 and 90')
    if not 0.0 <= args.detail_strength <= 3.0:
        ap.error('--detail-strength must be between 0.0 and 3.0')
    if not BRIGHTNESS_MIN <= args.lod_grass_brightness <= BRIGHTNESS_MAX:
        ap.error(f'--lod-grass-brightness (Brightness) must be between {BRIGHTNESS_MIN:g} and {BRIGHTNESS_MAX:g}')
    try:
        visual = visual_options.from_args(args)
    except ValueError as e:
        ap.error(str(e))
    quality = args.quality or shipped.QUALITY
    base_size = args.base_size if args.base_size is not None else DEFAULT_BASE_SIZE

    skip_tokens = (
        DEFAULT_BYPASS_MODEL_TOKENS
        if args.skip_generation is None
        else tuple(x.strip() for x in args.skip_generation.split(',') if x.strip())
    )
    skip_tokens = configure_bypass_model_tokens(skip_tokens)
    print('Skip generation: ' + (', '.join(skip_tokens) if skip_tokens else 'off'), flush=True)
    print(f'Quality: {QUALITY_LABELS[quality]}', flush=True)
    print(f'Triangle allowance: {args.triangle_allowance:.2f}', flush=True)
    if visual.lod8:
        print(
            f'LOD level: LOD4 and LOD8 (LOD4 density {visual.lod4_share:g}%, LOD8 density {visual.lod8_share:g}%)',
            flush=True,
        )
    density = f'{"LOD4 density" if visual.lod8 else "LOD density"}: {visual.lod4_share:g}%'
    if visual.thinning or visual.lod8_thinning:
        print(
            f'{density} (area weighting {visual.area_density:g}, cell weighting '
            f'{visual.cell_density:g}, type balance {visual.type_balance:g}%, neighbour weight '
            f'{visual.neighbour_weight:g}%, footprint size {visual.footprint_size:g}%, lone grass '
            f'{"protected" if visual.protect_lone else "not protected"}, duplicates '
            f'{"removed" if visual.remove_duplicates else "kept"})',
            flush=True,
        )
    else:
        print(f'{density} (every grass card)', flush=True)
    print(f'LOD detail strength: {args.detail_strength:g}', flush=True)
    print(f'Brightness: {args.lod_grass_brightness:g}% of the {visual.brightness_reference} colour', flush=True)
    print(
        f'LOD look: {"auto" if visual.variants_auto else f"{visual.billboard_variants:g}"} billboard variants, '
        f'tint {visual.tint_r:g}/{visual.tint_g:g}/{visual.tint_b:g}, '
        f'ambient occlusion {visual.ambient_occlusion:g}%, '
        f'base darkening {visual.base_darkening:g}% over {visual.darkening_height:g}%, '
        + (
            f'core darkening {visual.middle_darkening:g}% over {visual.middle_width:g}%, '
            if visual.middle_darkening > 0
            else ''
        )
        + f'alpha cutoff {visual.alpha_threshold}, alpha boost {visual.alpha_boost:g}%, '
        f'terrain shading {visual.terrain_brightness:g}%, '
        f'specular {visual.lod_specular:g}% (coverage {visual.specular_spread:g}%, gloss limit {visual.specular_gloss:g}'
        + (', gloss matching' if visual.game_gloss else '')
        + '), '
        f'backlight {visual.backlight:g}%'
        + (' of the grass material\'s' if visual.backlight_reference == 'material' else '')
        + (f', light wrap {visual.light_wrap:g}%' if visual.light_wrap > 0 else '')
        + ', normal bake '
        + (
            'Off'
            if not visual.bake_normals
            else (f'Lean {visual.lean_angle:g} degrees' if visual.normal_bake == 'lean' else 'Contour')
            + f', up blend {visual.up_blend:g}%'
        )
        + f', normal map {visual.normal_map}'
        + (f' at {visual.normal_map_strength:g}%' if visual.normal_maps else '')
        + (', normal map filtering' if visual.normal_maps and visual.smooth_distant_normals else '')
        + (f', contour tilt {visual.contour_tilt:g} degrees' if visual.normal_bake == 'contour' else ''),
        flush=True,
    )
    print(f'Card trim: {visual.card_trim}', flush=True)
    if visual.lod_passthru:
        print(
            'Light wrap: the options file tells xLODGen to keep the grass proxies\' own shader '
            '(PassThruMeshMask), so the wrap reaches the LOD; specular is off there and every card '
            f'samples one smooth/spec map (gloss {visual.shared_gloss_level * 80 / 255:.2f})',
            flush=True,
        )
    elif visual.shared_specular:
        print('Specular strength 0: every card samples one smooth/spec map', flush=True)
    if visual.sort_blades:
        print(
            'Split blades by arm: on'
            + ('' if quality in ('high', 'ultra') else ' (no effect at this Quality: both arms share one texture)'),
            flush=True,
        )
    print(f'Render scale: {visual.render_scale}', flush=True)
    print(f'Renderer: {args.renderer.upper()}', flush=True)
    print(
        'Game file reader: '
        + {
            'check': 'xEdit, verified by the built-in reader',
            'own': 'built-in reader, xEdit as fallback',
            'xedit': 'xEdit only',
        }[args.resource_reader],
        flush=True,
    )
    print(
        'Rust code: '
        + {
            'check': 'run beside the Python and compared (the Python result is used)',
            'on': 'on, the Python as fallback',
            'off': 'off (Python only)',
        }[args.rust],
        flush=True,
    )
    print(
        'Grass textures: '
        + ('one atlas (Build atlas)' if visual.build_atlas else 'one per model and view')
        + (', each with its own normal map' if visual.normal_maps else ', one shared normal map'),
        flush=True,
    )
    print(f'RAM reserve: {args.worker_ram_reserve:g}%', flush=True)
    try:
        worlds = normalize_selection(args.worldspaces)
    except ValueError as e:
        print(f'ERROR: --worldspaces: {e}', flush=True)
        return 2
    if worlds != (WORLDSPACE,):
        print('Worldspaces: ' + ', '.join(worlds), flush=True)
    if args.generate_gid:
        print('Grass cache: generated from the load order', flush=True)
    else:
        founds = [discover_gid_files(Path(args.gids).expanduser(), w) for w in worlds]
        if not any(f.files for f in founds):
            names = ', '.join(f'{f.worldspace}*.gid' for f in founds)
            print(f'ERROR: no {names} files under {founds[0].root}', flush=True)
            return 2
        for found in founds:
            print(f'Grass cache: {len(found.files):,} {found.worldspace} cell files', flush=True)
        if len(founds) == 1 and founds[0].skipped_text():
            print(founds[0].skipped_text(), flush=True)

    # Grass cache culling: a level (shipped.CULL_GRASS by default), and only with a generated cache.
    asked = args.cull_grass
    level = shipped.CULL_GRASS if asked is None else asked
    if not args.generate_gid:
        if asked not in (None, 'off'):
            print('Grass cache culling: off; it runs only with --generate-gid', flush=True)
        level = 'off'
    args.cull_level = level
    args.cull_grass, args.cull_sealed, args.cull_hidden = cull_flags(level)
    cull_config = None
    if args.cull_grass:
        from .grasscull import CONFIG_NAME, read_settings

        default_config = Path(__file__).resolve().parent.parent / CONFIG_NAME
        if args.cull_config:
            cull_config = Path(args.cull_config).expanduser()
            if not cull_config.is_file():
                print(f'ERROR: grass cache culling settings file not found: {cull_config}', flush=True)
                return 2
        elif default_config.is_file():
            cull_config = default_config
        problems = read_settings(cull_config, log=lambda m: print(m, flush=True)).problems()
        if problems:
            print('ERROR: grass cache culling settings: ' + '; '.join(problems), flush=True)
            return 2
        what = {
            'light': 'grass inside objects',
            'medium': 'grass inside objects and sealed inside buildings and rocks',
            'strong': 'grass inside objects, sealed inside buildings and rocks, and under cover that sees '
            'almost none of the sky',
        }[level]
        print(
            f'Grass cache culling: {level.capitalize()} ({what}); settings: '
            + (str(cull_config.resolve()) if cull_config else 'No Grass In Objects defaults'),
            flush=True,
        )

    if args.xlodgen:
        xlodgen_path = Path(args.xlodgen).expanduser()
        if not xlodgen_path.is_file() or xlodgen_path.suffix.lower() != '.exe':
            print(f'ERROR: xLODGen executable not found: {xlodgen_path}', flush=True)
            return 2
        args.xlodgen = str(xlodgen_path.resolve())

    if args.texconv:
        from . import texconv

        try:
            msg = texconv.self_test(args.texconv)
            texconv.configure(args.texconv)
        except texconv.TexconvError as exc:
            print(f'ERROR: texconv.exe is not usable: {exc}', flush=True)
            return 2
        print(
            f'Texture compression: texconv ({texconv.path()}): diffuse BC7 quick, smooth/spec BC5 [{msg}]', flush=True
        )
    else:
        print('Texture compression: built-in (DXT5 diffuse, BC5 smooth/spec)', flush=True)

    script = Path(__file__).resolve().parent / 'data' / 'FO4GrassLOD_Copy.pas'
    tool_root = Path(__file__).resolve().parent.parent
    output = Path(args.output).expanduser() if args.output else (tool_root / 'Output')
    last = [0]

    # What the build says on the way goes to the log. The progress bar (--progress-json)
    # is the build's own (progress.Meter: never back, one text of what it does now).
    told: list[str] = []

    def status(phase, message):
        if phase != 'complete':
            told.append(message)
            print(message, flush=True)

    def untold(line):
        """Not said on the way already (a worldspace's line starts with its name)."""
        return not any(t == line or t.endswith(': ' + line) for t in told)

    def worker_status(selection, phase='proxies'):
        label = 'Billboard workers' if phase == 'billboards' else 'Proxy workers'
        print(f'{label}: {selection.chosen} (requested: {selection.requested}); {selection.reason}', flush=True)

    def billboard_progress(stage, i, n, model):
        if not args.progress_json:
            print(f'[{i}/{n}] baked {model}', flush=True)

    def progress(i, n, name, size, c):
        if i == 1 or i == n or i - last[0] >= 100:
            if not args.progress_json:
                print(f'[{i}/{n}] {c["instances"]:,} grass instances -> {name}', flush=True)
            last[0] = i

    if args.progress_json:
        _emit_json_progress('starting', 0.0, 'Starting FO4 Grass LOD build')
    try:
        s = run_full_build(
            args.fo4edit,
            script,
            args.gids,
            output,
            progress=progress,
            status=status,
            workers=args.workers,
            worker_ram_reserve=args.worker_ram_reserve / 100.0,
            worker_status=worker_status,
            billboard_progress=billboard_progress,
            quality=quality,
            adaptive_geometry=not args.no_adaptive_geometry,
            triangle_allowance=args.triangle_allowance,
            base_size=base_size,
            detail_strength=args.detail_strength,
            lod_grass_brightness=args.lod_grass_brightness,
            visual=visual,
            events=_emit_json_event if args.progress_json else None,
            generate_gid=args.generate_gid,
            game_ini_dir=args.game_ini_dir,
            cull_grass=args.cull_grass,
            cull_config=cull_config,
            cull_sealed=args.cull_sealed,
            cull_hidden=args.cull_hidden,
            renderer=args.renderer,
            resource_reader=args.resource_reader,
            rust=args.rust,
            worlds=worlds,
            on_progress=(lambda pct, text, phase: _emit_json_progress(phase, pct, text))
            if args.progress_json
            else None,
        )
    finally:
        removed = cleanup_xedit_artifacts(args.fo4edit)
        if removed:
            print(f'[xEdit] cleaned {len(removed)} FO4GrassLODGen temporary file(s) from Edit Scripts', flush=True)

    final_message = 'Build complete'
    if args.xlodgen:
        if args.progress_json:
            _emit_json_progress('xlodgen', 99.0, 'Installing the grass options and launching xLODGen')
        names = list(getattr(s, 'options_files', None) or [OPTIONS_NAME])
        options = output / '_generation' / names[0]
        # The build itself is finished here. A handoff problem is reported as such and
        # does not turn a complete build into a failed one.
        installed = None
        try:
            for name in names:
                options = output / '_generation' / name
                installed = install_xlodgen_options(args.xlodgen, options)
                print(f'[xLODGen] installed options: {installed}', flush=True)
            proc = launch_xlodgen(args.xlodgen, output / 'Runtime')
            print(f'[xLODGen] launched PID {proc.pid}; output: {(output / "Runtime").resolve()}', flush=True)
            entries = getattr(s, 'worldspaces', None)
            if entries:
                shown = ', '.join(e['name'] for e in entries)
            else:
                shown = 'the Commonwealth' if worlds == (WORLDSPACE,) else KNOWN_NAMES.get(worlds[0].lower(), worlds[0])
            print(
                f'[xLODGen] finish generation in the xLODGen window (select {shown} and Objects LOD, then Generate)',
                flush=True,
            )
            final_message = 'Build complete - finish generation in the xLODGen window'
        except (OSError, ValueError) as exc:
            print(f'WARNING: the build is complete, but the xLODGen handoff failed: {exc}', flush=True)
            if installed is None:
                print(f'[xLODGen] options file to install by hand: {options.resolve()}', flush=True)
            else:
                print('[xLODGen] the options file is installed; start xLODGen yourself to generate', flush=True)
            final_message = 'Build complete - xLODGen handoff failed (see log)'
    else:
        print('[xLODGen] path not configured; automatic launch skipped', flush=True)

    print(f'Done: {s.gid_cells:,} cells, {s.instances:,} instances, {s.proxy_shapes:,} shapes', flush=True)
    lod8 = getattr(s, 'lod8', None)
    if lod8:
        print(
            f"LOD8: {lod8['cells']:,} cells, {lod8['instances']:,} instances, {lod8['proxy_shapes']:,} shapes, "
            f"{lod8['triangles']:,} triangles (LOD4: {s.triangles:,} triangles)",
            flush=True,
        )
    for e in getattr(s, 'worldspaces', None) or ():
        atlas = e.get('atlas') or {}
        tex = (
            f"atlas {atlas['width']} x {atlas['height']}"
            if atlas.get('built')
            else f"{e['billboard_textures']} textures"
        )
        print(
            f"  {e['name']}: {e['gid_cells']:,} cells, {e['instances']:,} instances, {e['proxy_shapes']:,} shapes, "
            f"{tex}; xLODGen options {e['options_file']}",
            flush=True,
        )
    children = getattr(s, 'children', None) or {}
    if children:
        print('Child worldspaces with a grass cache (no LOD): ' + ', '.join(sorted(children)), flush=True)
    if s.excluded_models:
        print(
            f'WARNING: {len(s.excluded_models):,} model(s) left out of the build '
            f'({s.excluded_instances:,} placements); see the WARNING lines above',
            flush=True,
        )
    if args.generate_gid:
        print(f'Generated grass cache: {(output / "_staging" / "GeneratedGrass").resolve()}', flush=True)
    if args.cull_grass:
        blades, culled = getattr(s, 'grass_cull_blades', 0), getattr(s, 'grass_culled', 0)
        share = 100.0 * culled / blades if blades else 0.0
        print(
            f'Grass cache culling: removed {culled:,} of {blades:,} blades ({share:.2f}%); '
            f'culled cache: {(output / "Runtime" / "Grass").resolve()}',
            flush=True,
        )
        if args.cull_sealed:
            print(
                f"  of them {getattr(s, 'grass_sealed', 0):,} sealed inside buildings and rocks; the places, "
                f'with teleports: "sealed" in {(output / "cull_report.json").resolve()}',
                flush=True,
            )
        if args.cull_hidden:
            print(
                f"  and {getattr(s, 'grass_hidden', 0):,} under cover that sees almost none of the sky; the "
                'places, with teleports: "hidden_places" under "sealed" in the same report',
                flush=True,
            )
    thin = getattr(s, 'lod_thinning', None)
    if thin:
        share = 100.0 * thin['kept'] / thin['cards'] if thin['cards'] else 100.0
        print(
            f"LOD density: the LOD has {thin['kept']:,} of {thin['cards']:,} grass cards ({share:.1f}%)",
            flush=True,
        )
    print(f'Build BA2: {s.build_ba2_bytes / 1e9:.3f} GB', flush=True)
    print(f'Runtime textures: {s.billboard_textures}', flush=True)
    atlas, bc7_check = getattr(s, 'atlas', None), getattr(s, 'bc7_check', None)
    if atlas:
        if atlas.get('built'):
            print(
                f"Grass texture atlas: {atlas['width']} x {atlas['height']} from {atlas['textures']} textures",
                flush=True,
            )
        else:
            print(f"Grass texture atlas: not built, {atlas.get('reason')}; separate textures kept", flush=True)
        plan = atlas.get('variants')
        if plan and plan.get('auto') and untold(variant_plan_text(plan)):
            print(variant_plan_text(plan), flush=True)
    if bc7_check and untold(bc7_check['message']):
        print(bc7_check['message'], flush=True)
    rend = getattr(s, 'renderer', None)
    if rend and rend.get('requested') == 'gpu':
        if rend.get('used') == 'gpu':
            print(f"Billboard renders: GPU ({rend.get('device')})", flush=True)
            if rend.get('check'):
                from . import gpu_render

                print(gpu_render.check_text(rend['check']), flush=True)
        else:
            print(f"Billboard renders: CPU (the GPU could not be used: {rend.get('reason')})", flush=True)
    if getattr(s, 'timings', None):
        print(timings_text(s.timings), flush=True)
    if args.progress_json:
        _emit_json_progress(
            'complete',
            100.0,
            final_message,
            cells=s.gid_cells,
            instances=s.instances,
            shapes=s.proxy_shapes,
            runtime_textures=s.billboard_textures,
            build_ba2_bytes=s.build_ba2_bytes,
            elapsed_seconds=s.elapsed_seconds,
            workers=s.worker_selection,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
