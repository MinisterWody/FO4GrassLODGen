"""What a build gets when a setting is not given: the defaults of the pipeline, the WebUI and
the command line. The visual settings' defaults are in visual.py (VisualSettings).

They are the settings of the build the user tested in game: Quality High, Normal bake Off with
Source detail at 400 % and blades sorted by arm, Normal map filtering, Light wrap 100 %, ambient
occlusion, a little base and core darkening, Build atlas, LOD density 75 % and Grass cache
culling Strong. Brightness is 100 % of the calibrated colour (each grass type matched to its full
grass seen looking toward the sun, with these settings).
"""

from __future__ import annotations

QUALITY = 'high'
BASE_SIZE = 64
DETAIL_STRENGTH = 0.25
LOD_GRASS_BRIGHTNESS = 100.0
TRIANGLE_ALLOWANCE = 1.45
# Grass cache culling's level (grasscull.CULL_LEVELS); it runs only on a generated cache.
CULL_GRASS = 'strong'
