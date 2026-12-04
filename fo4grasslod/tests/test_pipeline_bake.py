"""End-to-end tests of the billboard bake and proxy build with synthetic assets.

No FO4 files are needed: a crossed-card tuft, its textures and a grass cache cell are
generated here and run through the same code a real build uses after staging.
"""

import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod.naming import SHARED_NORMAL_TEXTURE
from PIL import Image

from fo4grasslod.canvas_opt import BASE_SIZES
from fo4grasslod.dds import decode_dds_level
from fo4grasslod.geometry import CardSpec, build_proxy
from fo4grasslod.gid import read_gid, validate_cell
from fo4grasslod.materials import MaterialRecord
from fo4grasslod.naming import runtime_texture_path
from fo4grasslod.nif_proxy import build_proxy_nif, parse_proxy_nif
import fo4grasslod.pipeline as pipeline
from fo4grasslod.pipeline import bake_runtime_textures, build_commonwealth
from fo4grasslod.source_nif import SourceMesh
from fo4grasslod.staging import StagedAssets
from fo4grasslod.visual import VisualSettings

MODEL = r'landscape\grass\synthetictuft01.nif'
MATERIAL = r'materials\fake\tuft.bgsm'
TEST_RASTER = 256


@pytest.fixture(autouse=True)
def small_view_raster(monkeypatch):
    """Render test views at 256 instead of 1024/2048: layout does not depend on raster size."""
    real = pipeline.select_analysis_render_size

    def small(mesh, material, staging_root):
        _size, w, h, effective = real(mesh, material, staging_root)
        return TEST_RASTER, w, h, effective

    monkeypatch.setattr(pipeline, 'select_analysis_render_size', small)
    monkeypatch.setattr(pipeline, 'ANALYSIS_RENDER_MAX', TEST_RASTER)


def _tuft_texture(size=64, tapered=True):
    """Opaque tuft on a transparent background: tapered (triangle-like) or a full box."""
    img = np.zeros((size, size, 4), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    t = np.clip((yy - 4) / (size - 8), 0, 1)
    half = (size * 0.46) * (t if tapered else 1.0)
    m = (yy >= 4) & (yy < size - 2) & (np.abs(xx - (size - 1) / 2) <= half)
    img[m] = (70, 150, 60, 255)
    return img


def _stage(root: Path, *, tapered=True, width_x=100.0, width_y=40.0, height=50.0):
    """Write textures under ``root`` and return StagedAssets holding one crossed-card mesh."""
    tex = root / 'textures' / 'fake'
    tex.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_tuft_texture(tapered=tapered), 'RGBA').save(tex / 'tuft_d.dds', format='DDS')
    Image.new('RGB', (64, 64), (128, 128, 255)).save(tex / 'tuft_n.dds', format='DDS')
    Image.new('RGB', (64, 64), (40, 96, 0)).save(tex / 'tuft_s.dds', format='DDS')
    hx, hy = width_x / 2, width_y / 2
    verts = np.array(
        [
            [-hx, 0, 0],
            [hx, 0, 0],
            [hx, 0, height],
            [-hx, 0, height],
            [0, -hy, 0],
            [0, hy, 0],
            [0, hy, height],
            [0, -hy, height],
        ],
        np.float32,
    )
    tris = np.array([[0, 1, 2], [2, 3, 0], [4, 5, 6], [6, 7, 4]], np.uint32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]] * 2, np.float32)
    normals = np.array([[0, 1, 0]] * 4 + [[-1, 0, 0]] * 4, np.float32)
    tangents = np.array([[1, 0, 0]] * 4 + [[0, 1, 0]] * 4, np.float32)
    bitangents = np.array([[0, 0, -1]] * 8, np.float32)
    mesh = SourceMesh(
        'synthetic',
        verts,
        tris,
        verts.min(0),
        verts.max(0),
        CardSpec(width_x, height, 0),
        uv,
        MATERIAL,
        '',
        (0, 0),
        (1, 1),
        0,
        None,
        normals,
        tangents,
        bitangents,
    )
    mat = MaterialRecord(
        MATERIAL,
        'BGSM',
        '',
        r'textures\fake\tuft_d.dds',
        0,
        0,
        1,
        1,
        1,
        True,
        128,
        True,
        False,
        False,
        r'textures\fake\tuft_n.dds',
        r'textures\fake\tuft_s.dds',
    )
    return StagedAssets({MODEL: mesh}, {MATERIAL: mat}, {MATERIAL: mat}, (mat.diffuse,))


def _dds_size(path: Path):
    h, w = struct.unpack_from('<II', path.read_bytes(), 12)
    return w, h


def _files(runtime: Path, view):
    """A view's own textures: diffuse and smooth/spec (the normal map is shared)."""
    d = runtime / Path(*runtime_texture_path(MODEL, view).split('\\'))
    return d, d.with_name(d.stem + '_s.dds')


def _shared_normal(runtime: Path) -> Path:
    from fo4grasslod.naming import SHARED_NORMAL_TEXTURE

    return runtime / Path(*SHARED_NORMAL_TEXTURE.split('\\'))


def _write_gid(path: Path, model: str, count: int, *, seed=1):
    """Minimal grass-cache cell: one group, one block, identity placement matrices."""
    from fo4grasslod.gid import CACHE_BLOCK_CELLS, CELL_RE, CELL_SIZE

    cell_x, cell_y = map(int, CELL_RE.search(path.name).groups())
    rng = np.random.default_rng(seed)
    blades = np.zeros((count, 16), np.float16)
    # Positions are stored relative to the 12x12-cell cache block that holds the cell.
    blades[:, 0] = rng.uniform(64, 4032, count) + (cell_x % CACHE_BLOCK_CELLS) * CELL_SIZE
    blades[:, 1] = rng.uniform(64, 4032, count) + (cell_y % CACHE_BLOCK_CELLS) * CELL_SIZE
    blades[:, 4] = 1.0  # matrix rows are words (4,5,6), (8,9,10), (12,7,11)
    blades[:, 9] = 1.0
    blades[:, 11] = 1.0
    name = model.encode('utf-8') + b'\0'
    data = struct.pack('<I', 1) + struct.pack('<I', len(name)) + name
    data += struct.pack('<fI', 0.0, 0x1234) + bytes([0, 1, 0]) + struct.pack('<I', 1)
    data += struct.pack('<9I', 0, 0, 0, 0, 0, 0, 0, count, 16) + blades.astype('<f2').tobytes()
    path.write_bytes(data)


def test_single_view_writes_one_texture_set_within_the_texel_range(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, bakes = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1)
    card, bake = cards[MODEL], bakes[MODEL]
    assert len(bake.views) == 1 and bake.views[0].view == 'Y'  # the wider side is rendered
    assert card.secondary_position_uv is None and not card.separate_arm_textures
    d, s = _files(tmp_path / 'rt', None)
    n = _shared_normal(tmp_path / 'rt')
    assert d.read_bytes()[84:88] == b'DXT5' and n.read_bytes()[84:88] == b'ATI2' and s.read_bytes()[84:88] == b'ATI2'
    assert not d.with_name(d.stem + '_n.dds').exists()  # no per-model normal map
    assert _dds_size(n) == (4, 4) and len(n.read_bytes()) == 128 + 16  # one BC5 block
    w, h = _dds_size(d)
    assert _dds_size(s) == (w, h)
    assert 64 * 64 // 2 <= w * h <= 64 * 64
    assert (w, h) == (64, 32)  # 100 x 50 world units
    assert not _files(tmp_path / 'rt', 'y')[0].exists() and not _files(tmp_path / 'rt', 'x')[0].exists()
    assert bake.views[0].texture == runtime_texture_path(MODEL)


def test_orthogonal_views_get_their_own_textures_and_canvases(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, bakes = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high')
    card, bake = cards[MODEL], bakes[MODEL]
    assert [v.view for v in bake.views] == ['Y', 'X'] and card.separate_arm_textures
    sizes = {}
    for view in ('y', 'x'):
        d, s = _files(tmp_path / 'rt', view)
        assert d.exists() and s.exists()
        sizes[view] = _dds_size(d)
        assert _dds_size(s) == sizes[view]
        assert 2048 <= sizes[view][0] * sizes[view][1] <= 4096
    assert sizes['y'] == (64, 32)  # 100 wide x 50 tall
    assert sizes['x'] == (64, 64)  # 40 wide x 50 tall
    assert not _files(tmp_path / 'rt', None)[0].exists()
    assert [v.texture for v in bake.views] == [runtime_texture_path(MODEL, 'y'), runtime_texture_path(MODEL, 'x')]


def test_switching_view_mode_removes_only_this_models_other_mode_textures(tmp_path):
    staged = _stage(tmp_path / 'stage')
    rt = tmp_path / 'rt'
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1)
    unrelated = _files(rt, None)[0].with_name('someone_elses_texture.dds')
    unrelated.write_bytes(b'keep me')
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality='high')
    assert not any(q.exists() for q in _files(rt, None))
    assert all(q.exists() for v in ('y', 'x') for q in _files(rt, v))
    assert unrelated.read_bytes() == b'keep me'
    bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1)
    assert all(q.exists() for q in _files(rt, None))
    assert not any(q.exists() for v in ('y', 'x') for q in _files(rt, v))


@pytest.mark.parametrize('base', BASE_SIZES)
def test_every_base_size_stays_in_its_texel_range(tmp_path, base):
    staged = _stage(tmp_path / 'stage')
    _, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high', base_size=base
    )
    for v in bakes[MODEL].views:
        texels = v.canvas_width * v.canvas_height
        assert base * base // 2 <= texels <= base * base
        assert v.content_width <= v.canvas_width - 2 and v.content_height <= v.canvas_height - 2


def test_view_raster_grows_with_the_canvas_long_side(tmp_path, monkeypatch):
    monkeypatch.undo()  # the real 1024 / 2048 selection
    staged = _stage(tmp_path / 'stage')
    mesh = staged.meshes[MODEL]
    mat = staged.resolved_materials[MATERIAL]

    def size(view, base):
        return pipeline._raster_size(mesh, mat, str(tmp_path / 'stage'), view, base)[0]

    assert size('Y', 64) == 1024  # 64x32 canvas, 62 px long
    assert size('Y', 128) == 1024  # 126 px long x 8 = 1008
    assert size('Y', 256) == 2048  # 254 px long needs 2032
    assert size('Y', 512) == 2048  # capped
    flat = _stage(tmp_path / 'flat', width_x=400.0, height=25.0).meshes[MODEL]
    assert pipeline._raster_size(flat, mat, str(tmp_path / 'stage'), 'Y', 64)[0] == 2048  # 256x16 canvas


def test_unknown_base_size_is_rejected(tmp_path):
    staged = _stage(tmp_path / 'stage')
    with pytest.raises(ValueError):
        bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, base_size=48)


def test_triangle_allowance_range_is_enforced(tmp_path):
    staged = _stage(tmp_path / 'stage')
    with pytest.raises(ValueError):
        bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, triangle_allowance=5.01)


def test_adaptive_geometry_changes_the_card_but_not_the_textures(tmp_path):
    staged = _stage(tmp_path / 'stage')
    # Card trim off: with it, a card may erase stray texels, and triangles erase the edge
    # texels they read from outside at the mip levels (test_card_trim.py).
    plain = VisualSettings(billboard_variants=1.0, card_trim='off')
    on, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'on', workers=1, quality='high', visual=plain)
    off, _ = bake_runtime_textures(
        staged,
        tmp_path / 'stage',
        tmp_path / 'off',
        workers=1,
        quality='high',
        adaptive_geometry=False,
        visual=plain,
    )
    for view in ('y', 'x'):
        for a, b in zip(_files(tmp_path / 'on', view), _files(tmp_path / 'off', view)):
            # The base level is the same texture; only a triangle erases at the mip levels.
            assert decode_dds_level(a.read_bytes(), 0).tobytes() == decode_dds_level(b.read_bytes(), 0).tobytes()
    assert on[MODEL].topology == 'triangle' and on[MODEL].instance_topology == 'triangle'
    assert off[MODEL].topology == 'quad' and off[MODEL].instance_topology == 'quad'
    for uv in (off[MODEL].texture_uv, off[MODEL].secondary_texture_uv):
        a = np.asarray(uv)
        assert a.shape == (4, 2) and a.min() >= 0 and a.max() <= 1
        assert len(set(a[:, 0].round(6))) == 2 and len(set(a[:, 1].round(6))) == 2  # axis-aligned rectangle


def test_boxy_silhouette_stays_a_quad_with_adaptive_geometry(tmp_path):
    staged = _stage(tmp_path / 'stage', tapered=False)
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1)
    assert cards[MODEL].topology == 'quad' and len(cards[MODEL].position_uv) == 4


def test_bake_is_deterministic_and_independent_of_worker_count(tmp_path):
    staged = _stage(tmp_path / 'stage')
    a, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'a', workers=1, quality='high')
    b, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'b', workers=2, quality='high')
    assert a == b
    for view in ('y', 'x'):
        for p, q in zip(_files(tmp_path / 'a', view), _files(tmp_path / 'b', view)):
            assert p.read_bytes() == q.read_bytes()


def test_card_covers_the_visible_texels_in_world_space(tmp_path):
    """The card polygon, placed in the view, must contain every opaque runtime texel."""
    staged = _stage(tmp_path / 'stage')
    cards, bakes = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high')
    card = cards[MODEL]
    for view, pos, tex in (
        ('y', card.position_uv, card.texture_uv),
        ('x', card.secondary_position_uv, card.secondary_texture_uv),
    ):
        with Image.open(_files(tmp_path / 'rt', view)[0]) as im:
            alpha = np.asarray(im.convert('RGBA'))[..., 3]
        h, w = alpha.shape
        assert alpha[0].max() < 128 and alpha[-1].max() < 128 and alpha[:, 0].max() < 128 and alpha[:, -1].max() < 128
        ys, xs = np.nonzero(alpha >= 128)
        pts = np.column_stack([(xs + 0.5) / w, (ys + 0.5) / h])
        p = np.asarray(tex, float)
        inside = np.zeros(len(pts), bool)
        j = len(p) - 1
        for i in range(len(p)):
            xi, yi = p[i]
            xj, yj = p[j]
            inside ^= ((yi > pts[:, 1]) != (yj > pts[:, 1])) & (
                pts[:, 0] < (xj - xi) * (pts[:, 1] - yi) / (yj - yi + 1e-30) + xi
            )
            j = i
        assert len(pts) and inside.all()
        # Position and texture UVs are the same polygon up to one uniform scale and an offset.
        pos = np.asarray(pos, float)
        sx = (pos[1, 0] - pos[0, 0]) / (p[1, 0] - p[0, 0]) if abs(p[1, 0] - p[0, 0]) > 1e-9 else None
        assert np.isfinite(pos).all() and pos.shape == p.shape and (sx is None or sx > 0)


def test_orthogonal_card_builds_one_shape_per_arm_with_its_own_texture(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high')
    gid = tmp_path / 'Commonwealthx0000y0000.gid'
    _write_gid(gid, MODEL, 500)
    cell = read_gid(gid)
    validate_cell(cell)
    proxy = build_proxy(cell, cards)
    assert proxy.instance_count == 500 and [s.arm for s in proxy.shapes] == ['y', 'x']
    assert [s.texture_path for s in proxy.shapes] == [
        runtime_texture_path(MODEL, 'y'),
        runtime_texture_path(MODEL, 'x'),
    ]
    assert all(
        s.vertices_per_instance == 3 and len(s.vertices) == 1500 and len(s.triangles) == 500 for s in proxy.shapes
    )
    data, stats = build_proxy_nif(proxy)
    parsed = parse_proxy_nif(data)
    assert stats.texture_count == 2 and parsed.end_offset == len(data)
    sets = sorted(t[0] for t in parsed.textures.values())
    assert sets == sorted([runtime_texture_path(MODEL, 'x'), runtime_texture_path(MODEL, 'y')])
    for t in parsed.textures.values():
        assert t[1] == SHARED_NORMAL_TEXTURE and t[7] == t[0][:-4] + '_s.dds'
    # The Y arm lies in the X/Z plane through the placement, the X arm in the Y/Z plane.
    y, x = proxy.shapes
    assert np.ptp(y.vertices.reshape(500, 3, 3)[:, :, 1], axis=1).max() < 1e-3
    assert np.ptp(x.vertices.reshape(500, 3, 3)[:, :, 0], axis=1).max() < 1e-3


def test_single_view_card_keeps_both_arms_in_one_shape(tmp_path):
    staged = _stage(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1)
    gid = tmp_path / 'Commonwealthx0000y0000.gid'
    _write_gid(gid, MODEL, 300)
    proxy = build_proxy(read_gid(gid), cards)
    assert [s.arm for s in proxy.shapes] == ['both'] and proxy.shapes[0].vertices_per_instance == 6
    assert proxy.shapes[0].texture_path == runtime_texture_path(MODEL) and proxy.instance_count == 300


def test_arm_shapes_split_at_the_16_bit_vertex_limit():
    tri = ((0.0, 1.0), (1.0, 1.0), (0.5, 0.0))
    quad = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
    card = CardSpec(
        2.0,
        3.0,
        0.0,
        width_x=2.0,
        width_y=2.0,
        position_uv=tri,
        texture_uv=tri,
        secondary_position_uv=quad,
        secondary_texture_uv=quad,
    )
    from fo4grasslod.gid import GidCell, GrassGroup

    inst = np.zeros((30000, 14), np.float32)
    inst[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    inst[:, 0] = np.linspace(10, 4000, 30000)
    cell = GidCell(
        'synthetic', 'Commonwealthx0000y0000.gid', 0, 0, [GrassGroup(MODEL, 1, 0.0, False, True, False, inst)]
    )
    proxy = build_proxy(cell, {MODEL: card})
    assert proxy.instance_count == 30000
    y = [s for s in proxy.shapes if s.arm == 'y']
    x = [s for s in proxy.shapes if s.arm == 'x']
    assert [s.instance_count for s in y] == [21845, 8155]  # 65535 // 3
    assert [s.instance_count for s in x] == [16383, 13617]  # 65535 // 4
    assert all(len(s.vertices) <= 65535 and int(s.triangles.max()) < len(s.vertices) for s in proxy.shapes)
    assert len({s.part_index for s in proxy.shapes}) == 4
    data, _ = build_proxy_nif(proxy)
    assert len(parse_proxy_nif(data).shapes) == 4


@pytest.mark.parametrize('orthogonal', (False, True))
def test_bake_to_ba2_end_to_end(tmp_path, orthogonal):
    from fo4grasslod.ba2 import extract_ba2_entry, scan_ba2

    staged = _stage(tmp_path / 'stage')
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='high' if orthogonal else 'medium'
    )
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 1200, seed=1)
    _write_gid(gids / 'Commonwealthx0001y0000.gid', MODEL, 700, seed=2)
    summary = build_commonwealth(gids, cards, tmp_path / 'gen', workers=1)
    assert summary.gid_cells == 2 and summary.instances == 1900
    assert summary.triangle_instances == 1900 and summary.quad_instances == 0 and summary.mixed_instances == 0
    assert summary.vertices == 1900 * 6 and summary.triangles == 1900 * 2
    assert summary.proxy_shapes == (4 if orthogonal else 2)
    idx = scan_ba2(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2')
    assert len(idx) == 2
    expected = (
        {runtime_texture_path(MODEL, 'y'), runtime_texture_path(MODEL, 'x')}
        if orthogonal
        else {runtime_texture_path(MODEL)}
    )
    for entry in idx:
        parsed = parse_proxy_nif(extract_ba2_entry(tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2', entry))
        assert {t[0] for t in parsed.textures.values()} == expected
    # Every texture a proxy references was written by the bake.
    for rel in expected:
        assert (tmp_path / 'rt' / Path(*rel.split('\\'))).exists()


def test_webui_base_size_setting():
    spec = importlib.util.spec_from_file_location('fo4grasslod_webui', Path(__file__).resolve().parents[2] / 'webui.py')
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    assert webui._base_size({}, strict=True) == 64
    assert webui._base_size({'base_size': '128'}, strict=True) == 128
    # the size tier of settings saved by 0.2.8.10 and before is no longer read (0.2.9.71)
    assert webui._base_size({'texture_quality': 'high'}, strict=True) == 64
    assert webui._base_size({'base_size': 48}, strict=False) == 64
    with pytest.raises(ValueError):
        webui._base_size({'base_size': 48}, strict=True)
    assert tuple(webui.BASE_SIZES) == tuple(BASE_SIZES)
