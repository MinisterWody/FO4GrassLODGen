"""What a new build gets: the defaults of the WebUI and the command line.

They are the settings of the build the user tested in game (build_summary of 2026-11-20, with
the changes of 2026-11-27): Quality High, Normal bake Off with Source detail at 400 % and blades
sorted by arm, Light wrap 100 %, ambient occlusion, a little base and core darkening,
Build atlas with Auto billboard variants, and Grass cache culling Strong. Brightness is 100 % of the
calibrated colour (0.2.9.88: each grass type matched to its full grass seen looking toward the sun,
with these settings; the user's tested build had 66 % of the source colour). 0.2.9.89: Normal map
filtering on (the normal map's mip levels averaged without left and right cancelling).

The pipeline's own defaults (``VisualSettings()``, ``bake_runtime_textures`` with no settings,
shading.DEFAULT_DETAIL_STRENGTH and DEFAULT_LOD_GRASS_BRIGHTNESS, quality.DEFAULT_QUALITY) stay
the plain look, everything extra off, so a build of the earlier defaults can still be made and
compared byte for byte.
"""

from __future__ import annotations

QUALITY = 'high'
BASE_SIZE = 64
DETAIL_STRENGTH = 0.25
LOD_GRASS_BRIGHTNESS = 100.0
TRIANGLE_ALLOWANCE = 1.45
# Grass cache culling's level (grasscull.CULL_LEVELS); it runs only on a generated cache.
CULL_GRASS = 'strong'

# Visual settings that differ from VisualSettings()'s plain values.
VISUAL = {
    'variants_auto': True,
    'ambient_occlusion': 100.0,
    'base_darkening': 5.0,
    'darkening_height': 20.0,
    'middle_darkening': 20.0,
    'middle_width': 20.0,
    'brightness_reference': 'calibrated',
    'lod_specular': 0.0,
    'game_gloss': True,
    'light_wrap': 100.0,
    'normal_bake': 'off',
    'normal_map': 'detail',
    'normal_map_strength': 400.0,
    'smooth_distant_normals': True,
    'sort_blades': True,
    'build_atlas': True,
    # the LOD keeps three quarters of the grass cards, densest areas thinned first.
    'lod_density': 75.0,
    # LOD level LOD4 and LOD8 (LOD4 by default): LOD4 as LOD density, LOD8 a quarter of the cards.
    'lod4_density': 75.0,
}
