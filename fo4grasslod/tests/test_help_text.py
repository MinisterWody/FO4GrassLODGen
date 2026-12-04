"""The help window's texts: one per setting, and their defaults are the shipped ones."""

import json
from pathlib import Path

from fo4grasslod import defaults, visual

HELP = json.loads((Path(__file__).resolve().parents[1] / 'data' / 'help.json').read_text(encoding='utf-8'))


def test_every_visual_setting_has_help():
    names = {o.name for o in visual.OPTIONS} - {'tint_r', 'tint_g', 'tint_b', 'variants_auto'}
    assert names <= set(HELP)
    assert {'tint', 'quality', 'base_size', 'detail_strength', 'lod_grass_brightness'} <= set(HELP)
    for key, h in HELP.items():
        assert h['title'] and h['text'] and isinstance(h['tags'], list), key
        assert '  ' not in h['text'] and not h['text'].endswith(' '), key


def test_defaults_in_the_help_are_the_shipped_ones():
    for o in visual.OPTIONS:
        h = HELP.get(o.name)
        if not h or 'default' not in h or o.name == 'billboard_variants':
            continue
        if o.name in visual.SWITCHES:
            assert h['default'] == ('on' if o.default else 'off'), o.name
        elif isinstance(o.default, float):
            unit = o.unit.strip() if o.unit else ''
            unit = '°' if 'degree' in unit else unit
            assert h['default'].startswith(f'{o.default:g}{unit}'), (o.name, h['default'])
        else:
            # (choices by the words the page shows: 'detail' is "Source detail")
            assert o.default.lower()[:4] in h['default'].lower(), (o.name, h['default'])
    assert HELP['billboard_variants']['default'] == ('Auto' if visual.shipped().variants_auto else '4')
    assert HELP['quality']['default'].lower() == defaults.QUALITY
    assert HELP['detail_strength']['default'] == f'{defaults.DETAIL_STRENGTH:g}'
    assert HELP['lod_grass_brightness']['default'].startswith(f'{defaults.LOD_GRASS_BRIGHTNESS:g}%')
    assert HELP['base_size']['default'] == str(defaults.BASE_SIZE)
