"""The plain look: every extra of the look off (no ambient occlusion, darkening, normal map,
atlas or thinning; the Contour bake; the source colour), as the tests that pin exact textures,
cards and renders were written for. VisualSettings() is the shipped look."""

from fo4grasslod.visual import VisualSettings

PLAIN = dict(
    ambient_occlusion=0.0,
    base_darkening=0.0,
    darkening_height=40.0,
    middle_darkening=0.0,
    middle_width=30.0,
    brightness_reference='source',
    lod_specular=35.0,
    game_gloss=False,
    light_wrap=0.0,
    normal_bake='contour',
    normal_map='off',
    normal_map_strength=100.0,
    smooth_distant_normals=False,
    sort_blades=False,
    build_atlas=False,
    lod_density=100.0,
    lod4_density=100.0,
)


def plain(**changes) -> VisualSettings:
    """The plain look with ``changes``."""
    return VisualSettings(**{**PLAIN, **changes})
