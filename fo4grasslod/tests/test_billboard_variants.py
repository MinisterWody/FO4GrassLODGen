"""Billboard variants: several renders per texture, picked per blade."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from PIL import Image

from fo4grasslod import variants
from fo4grasslod.geometry import CardSpec, build_proxy
from fo4grasslod.gid import CELL_SIZE, read_gid
from fo4grasslod.pipeline import bake_runtime_textures
from test_pipeline_bake import MODEL, _files, _stage, _write_gid, small_view_raster  # noqa: F401
from plain_look import plain

TRI = ((-0.15, 1.0), (1.15, 1.0), (0.5, -0.1))


def _dds_size(path):
    h, w = struct.unpack_from('<II', path.read_bytes(), 12)
    return w, h


def test_angles_split_the_range_the_views_leave():
    assert variants.variant_angles(1, 1) == (0.0,)
    # every count's angles hold the smaller counts' (nested); 1, 2, 4 and 8 are even.
    assert variants.variant_angles(3, 1) == (0.0, 45.0, 90.0)
    assert variants.variant_angles(4, 1) == (0.0, 45.0, 90.0, 135.0)
    assert variants.variant_angles(8, 2) == tuple(k * 11.25 for k in range(8))
    for n in range(1, 8):
        assert set(variants.variant_angles(n, 2)) <= set(variants.variant_angles(n + 1, 2))
    assert variants.variant_angles(2, 2) == (0.0, 45.0)  # High: Y and X already 90 apart
    assert variants.variant_angles(2, 4) == (0.0, 22.5)  # Ultra


def test_row_keeps_every_tile_whole_and_edge_to_edge():
    alpha = np.zeros((32, 64), np.uint8)
    alpha[8:24, 16:48] = 255
    quad = ((0.2, 0.8), (0.8, 0.8), (0.8, 0.2), (0.2, 0.2))
    layout, order, borrowed = variants.plan_row([alpha] * 4, [quad] * 4)
    assert (layout.width, layout.height) == (256, 32) and borrowed == 0 and order == (0, 1, 2, 3)
    assert layout.offsets == ((0, 0), (64, 0), (128, 0), (192, 0))
    assert layout.transforms[2] == (0.25, 1.0, 0.5, 0.0)
    three, _, _ = variants.plan_row([alpha] * 3, [quad] * 3)
    assert (three.width, three.height) == (256, 32)  # power of two: the fourth slot stays empty
    one, order, _ = variants.plan_row([alpha], [TRI])
    assert (one.width, one.height, one.transforms, order) == (64, 32, ((1.0, 1.0, 0.0, 0.0),), (0,))
    with pytest.raises(ValueError, match='canvas size'):
        variants.plan_row([alpha, np.zeros((64, 64), np.uint8)], [quad, quad])


def test_row_order_keeps_triangle_corners_off_neighbouring_grass():
    # Tile 0's triangle reaches 15% past both sides at its base. Tile 1 has grass right
    # against its left edge, tile 2 against its right edge, tile 3 is a narrow clump.
    h, w = 32, 64
    left, right, narrow = (np.zeros((h, w), np.uint8) for _ in range(3))
    left[16:31, 1:40] = 255
    right[16:31, 24:63] = 255
    narrow[16:31, 24:40] = 255
    tri = ((-0.15, 1.0), (1.15, 1.0), (0.5, -0.1))
    inside = ((0.3, 0.97), (0.7, 0.97), (0.5, 0.4))
    tiles, uvs = [narrow, left, right, narrow], [tri, inside, inside, inside]
    b = variants.borrowed_matrix(tiles, uvs)
    assert b[0, 1, 3 + 1] > 0  # left-heavy grass right of the triangle is reached
    assert b[0, 2, 3 - 1] > 0  # right-heavy grass left of it too
    assert b[0, 3, 3 + 1] == 0 and b[1, 0, 3 + 1] == 0  # narrow clumps and inner cards are safe
    baked = sum(b[k, j, (j - k) + 3] for k in range(4) for j in range(4) if j != k)
    layout, order, borrowed = variants.plan_row(tiles, uvs)
    assert baked > 0 and borrowed == 0
    slot = order.index(0)
    # The triangle ends up beside clumps it cannot reach, or at an end of the row (clamped edge).
    for s in (slot - 1, slot + 1):
        if 0 <= s < 4:
            assert order[s] == 3 or (order[s] == 1 and s < slot) or (order[s] == 2 and s > slot)
    assert layout.offsets[0] == (slot * w, 0)


def test_variant_pick_is_stable_and_spread():
    rng = np.random.default_rng(3)
    inst = np.zeros((4000, 14), np.float32)
    inst[:, 0:2] = rng.uniform(0, 4096, (4000, 2))
    pick = variants.variant_indices(5, -7, inst, 3, CELL_SIZE)
    assert np.array_equal(pick, variants.variant_indices(5, -7, inst, 3, CELL_SIZE))
    counts = np.bincount(pick, minlength=3)
    assert counts.min() > 1100  # about a third each
    # The pick depends on the world position, not on the cell a blade is filed under.
    moved = inst.copy()
    moved[:, 0] += CELL_SIZE
    # (float32 rounding can move a blade sitting exactly on a half-unit edge)
    assert np.mean(variants.variant_indices(4, -7, moved, 3, CELL_SIZE) == pick) > 0.995
    assert (variants.variant_indices(5, -7, inst, 1, CELL_SIZE) == 0).all()


def test_rotate_mesh_turns_geometry_and_bounds(tmp_path):
    mesh = _stage(tmp_path / 'stage').meshes[MODEL]
    turned = variants.rotate_mesh(mesh, 90.0)
    assert np.allclose(turned.vertices[:, 0], -mesh.vertices[:, 1], atol=1e-5)
    assert np.allclose(turned.normals[:4], [[-1, 0, 0]] * 4, atol=1e-6)
    assert np.allclose(turned.bounds_max - turned.bounds_min, [40, 100, 50], atol=1e-4)
    assert variants.rotate_mesh(mesh, 0.0) is mesh


@pytest.mark.parametrize('quality', ['low', 'medium', 'high', 'ultra'])
def test_bake_packs_variants_into_one_texture_per_view(tmp_path, quality):
    staged = _stage(tmp_path / 'stage')
    look = plain(billboard_variants=3)
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality=quality, visual=look
    )
    card = cards[MODEL]
    # (a minimum of three fills the texture's fourth slot too)
    assert len(card.variants) == 4 and card.variants[0].uv_transforms == card.uv_transforms
    # Turned renders give different cards (the tuft is 100 x 40, so its widths change).
    assert len({round(v.width_x, 3) for v in card.variants}) >= 2
    for view in bakes[MODEL].views:
        rel = view.texture
        d = tmp_path / 'rt' / rel.replace('\\', '/')
        assert _dds_size(d) == (view.canvas_width, view.canvas_height)
        # Four renders of one canvas in one row.
        tile_w = view.canvas_width // 4
        assert view.canvas_height <= 64 and tile_w in (16, 32, 64, 128)
        assert sorted(view.variant_order) == [1, 2, 3, 4] and view.borrowed_texels >= 0
        img = np.asarray(Image.open(d).convert('RGBA'))
        # Every variant's card centre lands on its own visible render.
        for i, v in enumerate(card.variants):
            plane = 0 if quality in ('low', 'medium') else [x.view for x in bakes[MODEL].views].index(view.view)
            uv = variants.to_atlas(_plane_uv(v, plane), v.uv_transforms[plane])
            c = np.mean(np.asarray(uv), axis=0)
            px = img[int(c[1] * img.shape[0]), int(c[0] * img.shape[1])]
            assert px[3] > 0, (quality, view.view, i)


def _plane_uv(card: CardSpec, index: int):
    if index == 0:
        return card.texture_uv
    if index == 1:
        return card.secondary_texture_uv or card.texture_uv
    return card.extra_planes[index - 2].texture_uv


def test_proxy_blades_use_their_variant_without_extra_triangles(tmp_path):
    staged = _stage(tmp_path / 'stage')
    one, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt1', workers=1, quality='medium', visual=plain(billboard_variants=1)
    )
    three, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt3', workers=1, quality='medium', visual=plain(billboard_variants=3)
    )
    gid = tmp_path / 'Commonwealthx0001y0002.gid'
    _write_gid(gid, MODEL, 600)
    cell = read_gid(gid)
    a, b = build_proxy(cell, one), build_proxy(cell, three)
    assert b.instance_count == a.instance_count == 600
    tri_a = sum(len(s.triangles) for s in a.shapes)
    tri_b = sum(len(s.triangles) for s in b.shapes)
    card = three[MODEL]
    per = {len(v.position_uv) for v in card.variants}
    if per == {len(one[MODEL].position_uv)}:
        assert tri_b == tri_a  # same polygon type: same triangles
    assert len(b.shapes) == len(a.shapes)  # the variants share the shapes
    # The UVs of the blades fall in the slot of the variant their position picks.
    pick = variants.variant_indices(cell.cell_x, cell.cell_y, cell.groups[0].instances, 4, CELL_SIZE)
    assert len(set(pick.tolist())) == 4 == len(card.variants)
    shape = b.shapes[0]
    vpi = shape.vertices_per_instance
    blade_uv = shape.uvs.reshape(-1, vpi, 2).mean(axis=1)
    order = np.sort(pick, kind='stable')  # placements are grouped by variant
    centres = [np.mean(variants.to_atlas(v.texture_uv, v.uv_transforms[0]), axis=0) for v in card.variants]
    nearest = np.argmin([[np.linalg.norm(u - c) for c in centres] for u in blade_uv], axis=1)
    assert np.array_equal(nearest, order)


def test_one_variant_is_the_previous_bake(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='medium', visual=plain(billboard_variants=1)
    )
    card = cards[MODEL]
    assert card.variants == () and card.uv_transforms == ()
    assert _dds_size(_files(tmp_path / 'rt', None)[0]) == (64, 32)


def test_setting():
    assert plain().billboard_variants == 4
    from fo4grasslod.visual import from_mapping

    assert from_mapping({'billboard_variants': '1'}, strict=True).billboard_variants == 1
    assert from_mapping({'billboard_variants': '8'}, strict=True).billboard_variants == 8
    with pytest.raises(ValueError, match='Minimum billboard variants'):
        from_mapping({'billboard_variants': 9}, strict=True)


def test_events_point_the_preview_at_variation_1_and_carry_every_card(tmp_path):
    from fo4grasslod import pipeline

    staged = _stage(tmp_path / 'stage')
    events = []
    cards, bakes = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'rt',
        workers=1,
        quality='medium',
        visual=plain(billboard_variants=3),
        events=events.append,
    )
    card, view = cards[MODEL], bakes[MODEL].views[0]
    tex = next(e for e in events if e['type'] == 'texture')
    x, y, w, h = tex['tile']
    assert tex['variants'] == 4 and (y, h) == (0, view.canvas_height) and w * 4 == view.canvas_width
    assert x == (view.variant_order.index(1)) * w  # variation 1's slot in the row
    su, sv, ou, ov = card.uv_transforms[0]
    assert (ou * view.canvas_width, su * view.canvas_width) == pytest.approx((x, w))
    model = events[-1]
    assert model['type'] == 'model' and len(model['variants']) == 4
    assert model['variants'][0] == model['planes'] == pipeline._preview_planes(MODEL, card)
    for v, planes in zip(card.variants, model['variants']):
        assert planes == pipeline._preview_planes(MODEL, v)
