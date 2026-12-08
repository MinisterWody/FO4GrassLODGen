"""The Quality setting and the billboard views it uses.

Quality decides how many views of a grass model are rendered (one texture set each)
and how many card planes draw them:

    low     1 texture,  1 plane    the model's wider side on a single plane
    medium  1 texture,  2 planes   the wider side on both arms of an X
    high    2 textures, 2 planes   an X whose two arms each show their own view
    ultra   4 textures, 4 planes   a star: that X plus a second X turned 45 degrees

Views
-----
A view is an orthographic render of the model along a horizontal direction, drawn on
the vertical card plane that faces it.

    Y    looks along Y; drawn on the X/Z plane
    X    looks along X; drawn on the Y/Z plane
    D1   the Y view turned 45 degrees about Z; its plane runs along +X+Y
    D2   the X view turned 45 degrees about Z; its plane runs along -X+Y

Y and X are the two arms of the first X. D1 and D2 are exactly that pair turned 45
degrees, so the second X is what the first would be for the model turned by -45.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .defaults import QUALITY as DEFAULT_QUALITY

QUALITY_LOW = 'low'
QUALITY_MEDIUM = 'medium'
QUALITY_HIGH = 'high'
QUALITY_ULTRA = 'ultra'
QUALITIES = (QUALITY_LOW, QUALITY_MEDIUM, QUALITY_HIGH, QUALITY_ULTRA)

# The text shown for each choice, in the WebUI and on the command line.
QUALITY_LABELS = {
    QUALITY_LOW: 'Low - 1 texture, 1 side mesh',
    QUALITY_MEDIUM: 'Medium - 1 texture, 2 side mesh',
    QUALITY_HIGH: 'High - 2 textures, 2 side mesh',
    QUALITY_ULTRA: 'Ultra - 4 textures, 4 side mesh',
}

# One line on what each choice gives, shown under the WebUI dropdown and in --help.
QUALITY_HELP = {
    QUALITY_LOW: "One view, the model's wider side, on a single plane. Cheapest; "
    'the card is edge-on when seen from the side.',
    QUALITY_MEDIUM: "One view, the model's wider side, on both arms of an X. Each arm is as long as "
    'the model along its own axis, so on a narrow model the short arm shows the same '
    'picture squeezed; High gives each arm its own view.',
    QUALITY_HIGH: 'An X whose two arms each show their own view (along X and along Y).',
    QUALITY_ULTRA: 'Two X meshes, the second turned 45 degrees, each plane with its own view.',
}

_TEXTURES = {QUALITY_LOW: 1, QUALITY_MEDIUM: 1, QUALITY_HIGH: 2, QUALITY_ULTRA: 4}
# Views of the qualities that render a fixed set. Low and Medium render one view,
# the model's wider side, so theirs depends on the model.
_FIXED_VIEWS = {QUALITY_HIGH: ('Y', 'X'), QUALITY_ULTRA: ('Y', 'X', 'D1', 'D2')}


@dataclass(slots=True, frozen=True)
class ViewFrame:
    """Horizontal directions of one view, as (x, y)."""

    name: str
    tangent: tuple[float, float]  # +U of the view and the direction of its card plane
    toward: tuple[float, float]  # of two fragments, the one further along this is in front
    normal: tuple[float, float]  # front normal of the card plane: tangent x (0, 0, -1)


_R = math.sqrt(0.5)
VIEW_FRAMES = {
    'Y': ViewFrame('Y', (1.0, 0.0), (0.0, 1.0), (0.0, 1.0)),
    'X': ViewFrame('X', (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0)),
    'D1': ViewFrame('D1', (_R, _R), (-_R, _R), (-_R, _R)),
    'D2': ViewFrame('D2', (-_R, _R), (_R, _R), (-_R, -_R)),
}
AXIS_VIEWS = ('Y', 'X')
DIAGONAL_VIEWS = ('D1', 'D2')
VIEWS = AXIS_VIEWS + DIAGONAL_VIEWS
# Lower-case view names key the card planes and the texture file names
# (``<name>_y.dds`` ...). None of them may be 'n' or 's': those suffixes are the
# normal and smooth/spec companions of a texture.
VIEW_KEYS = tuple(v.lower() for v in VIEWS)
DIAGONAL_KEYS = tuple(v.lower() for v in DIAGONAL_VIEWS)


def normalize_quality(value) -> str:
    """A quality name in its canonical lower-case form. Raises ValueError for anything else."""
    key = str(value).strip().lower() if value is not None else ''
    if key not in QUALITIES:
        raise ValueError(f"quality must be one of {', '.join(QUALITIES)}, got {value!r}")
    return key


def resolve_quality(quality=None) -> str:
    """The quality setting, or the default when none is given."""
    return DEFAULT_QUALITY if quality is None else normalize_quality(quality)


def quality_texture_count(quality: str) -> int:
    """Texture sets (views) per grass model."""
    return _TEXTURES[normalize_quality(quality)]


def fixed_views(quality: str) -> tuple[str, ...]:
    """The views every model gets at this quality; empty when the view depends on the model."""
    return _FIXED_VIEWS.get(normalize_quality(quality), ())


def quality_views(quality: str, wide_view: str) -> tuple[str, ...]:
    """Views rendered for a model whose wider side is seen in ``wide_view`` ('Y' or 'X')."""
    if wide_view not in AXIS_VIEWS:
        raise ValueError(f'unknown wide view: {wide_view!r}')
    return fixed_views(quality) or (wide_view,)
