import numpy as np
import pytest

from fo4grasslod.canvas_opt import (
    BASE_SIZES,
    BORDER,
    MIN_SIDE,
    SHAPE_QUAD,
    SHAPE_RECT,
    SHAPE_TRIANGLE,
    bake_material_maps,
    bake_view,
    choose_shape,
    decode_runtime,
    fit_card,
    canvas_shapes,
    plan_canvas,
    visible_content,
    write_view_textures,
)


def _is_pot(n):
    return n >= MIN_SIDE and n & (n - 1) == 0


def _blob(size=256, x=(0.1, 0.9), y=(0.3, 0.95)):
    """Opaque tapered tuft: wide at the base, narrow at the top."""
    img = np.zeros((size, size, 4), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size] / size
    t = np.clip((yy - y[0]) / (y[1] - y[0]), 0, 1)
    half = (x[1] - x[0]) * 0.5 * t
    m = (yy >= y[0]) & (yy < y[1]) & (np.abs(xx - (x[0] + x[1]) * 0.5) < half)
    img[m] = (90, 140, 60, 255)
    return img


@pytest.mark.parametrize('base', BASE_SIZES)
def test_square_object_gets_the_square_base_canvas(base):
    p = plan_canvas(100.0, 100.0, base)
    assert (p.width, p.height) == (base, base)
    assert (p.content_width, p.content_height) == (base - 2, base - 2)


def test_allowed_shapes_for_base_64():
    assert set(canvas_shapes(64)) == {
        (64, 64),
        (128, 32),
        (32, 128),
        (256, 16),
        (16, 256),
        (512, 8),
        (8, 512),
        (1024, 4),
        (4, 1024),
        (64, 32),
        (32, 64),
        (128, 16),
        (16, 128),
        (256, 8),
        (8, 256),
        (512, 4),
        (4, 512),
    }


@pytest.mark.parametrize('base', BASE_SIZES)
def test_every_plan_is_pot_bordered_and_within_the_texel_range(base):
    for aspect in np.exp(np.linspace(np.log(1 / 60), np.log(60), 1201)):
        p = plan_canvas(aspect, 1.0, base)
        assert _is_pot(p.width) and _is_pot(p.height)
        assert base * base // 2 <= p.width * p.height <= base * base
        assert p.left >= BORDER and p.top >= BORDER
        assert p.left + p.content_width <= p.width - BORDER
        assert p.top + p.content_height <= p.height - BORDER
        assert p.content_width >= 1 and p.content_height >= 1
        # Uniform scale: one axis fills the interior, the other follows the aspect.
        assert p.content_width == p.width - 2 or p.content_height == p.height - 2
        assert abs(p.content_width - aspect * p.density) <= 0.5 + 1e-6 or p.content_width == p.width - 2
        assert abs(p.content_height - p.density) <= 0.5 + 1e-6 or p.content_height == p.height - 2


def test_shape_follows_the_proportions():
    def shape(w, h):
        return (plan_canvas(w, h, 64).width, plan_canvas(w, h, 64).height)

    assert shape(100, 50) == (64, 32)
    assert shape(50, 100) == (32, 64)
    assert shape(100, 25) == (128, 32)
    assert shape(100, 12) == (128, 16)
    assert shape(100, 6) == (256, 16)


def test_no_allowed_canvas_wastes_less_than_the_chosen_one():
    for aspect in np.exp(np.linspace(np.log(1 / 20), np.log(20), 301)):
        p = plan_canvas(aspect, 1.0, 64)
        for w, h in canvas_shapes(64):
            d = min((w - 2) / aspect, (h - 2) / 1.0)
            assert aspect * d * d / (w * h) <= p.density**2 * aspect / (p.width * p.height) + 1e-9


def test_plan_depends_only_on_proportions_and_is_deterministic():
    assert plan_canvas(61.3, 27.9, 128) == plan_canvas(61.3, 27.9, 128)
    a, b = plan_canvas(10.0, 4.0, 64), plan_canvas(250.0, 100.0, 64)
    assert (a.width, a.height, a.content_width, a.content_height) == (
        b.width,
        b.height,
        b.content_width,
        b.content_height,
    )


def test_unknown_base_size_is_rejected():
    with pytest.raises(ValueError):
        plan_canvas(10, 10, 48)


def test_visible_content_measures_world_size_of_the_crop():
    hi = np.zeros((100, 200, 4), np.uint8)
    hi[20:60, 50:150, 3] = 255
    c = visible_content(hi, 400.0, 100.0)
    assert c.crop == (49, 19, 151, 61)
    assert c.world_width == pytest.approx(102 / 200 * 400.0)
    assert c.world_height == pytest.approx(42 / 100 * 100.0)


@pytest.mark.parametrize('base', (16, 64, 128))
def test_bake_keeps_transparent_border_and_mapping_round_trips(base):
    hi = _blob()
    content = visible_content(hi, 120.0, 60.0)
    plan = plan_canvas(content.world_width, content.world_height, base)
    view = bake_view(hi, content, plan)
    assert view.rgba.shape == (plan.height, plan.width, 4)
    edge = np.concatenate([view.rgba[0, :, 3], view.rgba[-1, :, 3], view.rgba[:, 0, 3], view.rgba[:, -1, 3]])
    assert int(edge.max()) == 0
    decode_runtime(view.rgba)  # raises if BC3 breaks the border
    # Content rectangle corners map back onto the visible crop.
    x0, y0, x1, y1 = content.crop
    corners_tex = np.array(
        [
            [plan.left / plan.width, plan.top / plan.height],
            [(plan.left + plan.content_width) / plan.width, (plan.top + plan.content_height) / plan.height],
        ]
    )
    back = view.mapping.to_view(corners_tex)
    assert back[0] == pytest.approx([x0 / 256, y0 / 256])
    assert back[1] == pytest.approx([x1 / 256, y1 / 256])


def _inside(poly, pts):
    p = np.asarray(poly, float)
    ins = np.zeros(len(pts), bool)
    j = len(p) - 1
    for i in range(len(p)):
        xi, yi = p[i]
        xj, yj = p[j]
        ins ^= ((yi > pts[:, 1]) != (yj > pts[:, 1])) & (
            pts[:, 0] < (xj - xi) * (pts[:, 1] - yi) / (yj - yi + 1e-30) + xi
        )
        j = i
    return ins


@pytest.mark.parametrize('shape', (SHAPE_RECT, SHAPE_QUAD, SHAPE_TRIANGLE))
@pytest.mark.parametrize('base', (16, 64))
def test_card_encloses_every_opaque_texel(shape, base):
    hi = _blob()
    content = visible_content(hi, 100.0, 80.0)
    view = bake_view(hi, content, plan_canvas(content.world_width, content.world_height, base))
    decoded = decode_runtime(view.rgba)
    card = fit_card(decoded, view.mapping, shape)
    h, w = decoded.shape[:2]
    ys, xs = np.nonzero(decoded[..., 3] >= 128)
    centers = np.column_stack([(xs + 0.5) / w, (ys + 0.5) / h])
    assert card.shape == shape
    assert len(centers) and _inside(card.texture_uv, centers).all()
    assert len(card.position_uv) == len(card.texture_uv) == (3 if shape == SHAPE_TRIANGLE else 4)
    if shape != SHAPE_TRIANGLE:  # rectangles and quads stay inside the texture
        assert np.asarray(card.texture_uv).min() >= 0 and np.asarray(card.texture_uv).max() <= 1


def test_shape_follows_the_silhouette_and_the_allowance():
    tapered = _blob()
    content = visible_content(tapered, 100.0, 80.0)
    assert choose_shape(tapered, content) == SHAPE_TRIANGLE
    assert choose_shape(tapered, content, triangle_allowance=0.5) == SHAPE_QUAD
    box = np.zeros((256, 256, 4), np.uint8)
    box[40:220, 30:230] = (90, 140, 60, 255)
    assert choose_shape(box, visible_content(box, 100.0, 80.0)) == SHAPE_QUAD
    assert choose_shape(box, visible_content(box, 100.0, 80.0), triangle_allowance=2.5) == SHAPE_TRIANGLE


def test_shape_does_not_depend_on_raster_resolution():
    lo, hi = _blob(256), _blob(1024)
    assert choose_shape(lo, visible_content(lo, 100.0, 80.0)) == choose_shape(hi, visible_content(hi, 100.0, 80.0))


def test_material_maps_share_the_diffuse_layout(tmp_path):
    hi = _blob()
    content = visible_content(hi, 100.0, 80.0)
    view = bake_view(hi, content, plan_canvas(content.world_width, content.world_height, 64))
    normal_hi = np.zeros((256, 256, 3), np.uint8)
    normal_hi[...] = (255, 128, 128)
    spec_hi = np.zeros((256, 256, 3), np.uint8)
    spec_hi[...] = (200, 100, 0)
    n, s = bake_material_maps(view, hi, normal_hi, spec_hi)
    p = view.plan
    assert n.shape == s.shape == (p.height, p.width, 3)
    assert tuple(n[0, 0]) == (128, 128, 255) and tuple(s[0, 0]) == (0, 0, 0)
    cy, cx = p.top + p.content_height - 2, p.left + p.content_width // 2
    assert n[cy, cx, 0] > 250 and s[cy, cx, 0] == 200
    out = tmp_path / 'view.dds'
    write_view_textures(out, view, specular=s)
    for name in ('view.dds', 'view_s.dds'):
        assert (tmp_path / name).stat().st_size > 128
    assert not (tmp_path / 'view_n.dds').exists()  # the baked normal map is used in memory only
    # A full DXT5 mip chain: 128-byte header + 16 bytes per 4 x 4 block of every level.
    size, w, h = 128, p.width, p.height
    while True:
        size += max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
        if w == 1 and h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
    assert (tmp_path / 'view.dds').stat().st_size == size
