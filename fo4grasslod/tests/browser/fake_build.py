"""The real CLI with xEdit staging replaced by synthetic models (browser tests only).

usage: python fake_build.py CLI-ARGS...   (FAKE_BUILD_MODELS sets the model count)
Run by the WebUI in place of ``python -m fo4grasslod``.
"""

import dataclasses
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(1, str(HERE))

import fo4grasslod.pipeline as pipeline  # noqa: E402
from fo4grasslod import cli, staging  # noqa: E402
import synthetic_assets  # noqa: E402


def fake_stage(
    _exe, _script, gid_dir, staging_root, *, on_inventory=None, on_meshes=None, resources=None, meter=None, **_more
):
    if meter is not None:  # (as real staging does: the progress bar's assets step)
        meter.begin('assets', 'Staging the grass assets', 'staging')
    densest = {}
    inventory = staging.inventory_gid_models(gid_dir, None, densest)
    if on_inventory:
        on_inventory(inventory)
    staged = synthetic_assets.make_models(Path(staging_root), int(os.environ.get('FAKE_BUILD_MODELS', '6')), 7)
    if on_meshes:  # (as real staging does once the meshes are read: LOD density starts)
        on_meshes(gid_dir, dict(staged.meshes))
    # As real staging does: the cell where each model is densest (the 3D preview's patch).
    return dataclasses.replace(staged, densest_cells=densest)


# Small rasters keep the run short; the page does not care about raster size.
_real_size = pipeline.select_analysis_render_size
pipeline.select_analysis_render_size = lambda m, mat, root: (256, *_real_size(m, mat, root)[1:])
pipeline.ANALYSIS_RENDER_MAX = 256
pipeline.stage_active_assets = fake_stage
# FAKE_BUILD_TIGHT_PLAN: the variant plan gives every grass type more variations than the atlas
# holds, so the finished cards need more room and variants are dropped again.
if os.environ.get('FAKE_BUILD_TIGHT_PLAN'):
    _plan = pipeline.plan_variant_counts

    def _generous(rendered, look, priority, keys):
        counts, pad, info = _plan(rendered, look, priority, keys)
        return {m: n + 6 for m, n in counts.items()}, pad, info

    pipeline.plan_variant_counts = _generous

if __name__ == '__main__':
    raise SystemExit(cli.main(sys.argv[1:]))
