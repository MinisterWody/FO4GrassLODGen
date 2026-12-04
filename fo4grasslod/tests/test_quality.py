"""The Quality setting: Low (1 texture, 1 plane), Medium (1, 2), High (2, 2), Ultra (4, 4).

The key test is geometric: every opaque runtime texel, carried through its card plane
into the world, must land on the source model as seen from that plane's view, and
the source model must be covered by the card's opaque texels. An asymmetric model
makes a mirrored, shifted or wrongly placed plane fail.
"""

import re
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fo4grasslod.naming import SHARED_NORMAL_TEXTURE
from PIL import Image

import fo4grasslod.pipeline as pipeline
from fo4grasslod import cli
from fo4grasslod.ba2 import extract_ba2_entry, scan_ba2
from fo4grasslod.geometry import CardPlane, CardSpec, _card_planes, _cards_for_instances, build_proxy
from fo4grasslod.gid import GidCell, GrassGroup, read_gid, validate_cell
from fo4grasslod.materials import MaterialRecord
from fo4grasslod.naming import runtime_texture_path
from fo4grasslod.nif_proxy import build_proxy_nif, parse_proxy_nif
from fo4grasslod.pipeline import bake_runtime_textures, build_commonwealth
from fo4grasslod.quality import (
    DEFAULT_QUALITY,
    QUALITIES,
    QUALITY_LABELS,
    VIEW_FRAMES,
    fixed_views,
    normalize_quality,
    quality_texture_count,
    quality_views,
    resolve_quality,
)
from fo4grasslod.source_nif import SourceMesh
from fo4grasslod.staging import StagedAssets

from test_pipeline_bake import MODEL, _stage, _write_gid, small_view_raster  # noqa: F401  (autouse fixture)

SCENE = r'landscape\grass\asymmetricclump01.nif'
SCENE_MATERIAL = r'materials\fake\clump.bgsm'
EXPECTED = {'low': (1, 1), 'medium': (1, 2), 'high': (2, 2), 'ultra': (4, 4)}


# --------------------------------------------------------------------------- settings


def _squash(text):
    """Text without whitespace: page markers are matched however app.js is formatted."""
    return re.sub(r'\s+', '', text)


def test_quality_definitions_match_the_requested_setting():
    assert QUALITIES == ('low', 'medium', 'high', 'ultra') and DEFAULT_QUALITY == 'medium'
    assert [QUALITY_LABELS[q] for q in QUALITIES] == [
        'Low - 1 texture, 1 side mesh',
        'Medium - 1 texture, 2 side mesh',
        'High - 2 textures, 2 side mesh',
        'Ultra - 4 textures, 4 side mesh',
    ]
    for q, (textures, _planes) in EXPECTED.items():
        assert quality_texture_count(q) == textures
    assert quality_views('low', 'X') == ('X',) and quality_views('medium', 'Y') == ('Y',)
    assert quality_views('high', 'X') == ('Y', 'X') and quality_views('ultra', 'X') == ('Y', 'X', 'D1', 'D2')
    assert fixed_views('low') == fixed_views('medium') == ()


def test_quality_names_and_the_old_switch():
    assert normalize_quality(' Ultra ') == 'ultra'
    for bad in ('', None, 'max', 2):
        with pytest.raises(ValueError):
            normalize_quality(bad)
    assert resolve_quality() == 'medium'
    assert resolve_quality('low') == 'low' and resolve_quality('High') == 'high'
    with pytest.raises(TypeError):
        resolve_quality('high', True)  # the pre-0.2.9.4 switch is gone


def test_view_frames_are_right_handed_and_the_diagonals_are_the_axis_pair_turned_45_degrees():
    turn = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)], [np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    for f in VIEW_FRAMES.values():
        t = np.array([*f.tangent, 0.0])
        n = np.array([*f.normal, 0.0])
        assert np.allclose(np.cross(t, [0, 0, -1]), n)  # T x B = N with B = -Z
        assert abs(np.dot(f.tangent, f.toward)) < 1e-12 and np.isclose(np.linalg.norm(f.toward), 1)
    for diagonal, axis in (('D1', 'Y'), ('D2', 'X')):
        for field in ('tangent', 'toward', 'normal'):
            assert np.allclose(turn @ getattr(VIEW_FRAMES[axis], field), getattr(VIEW_FRAMES[diagonal], field))


def test_card_spec_rejects_impossible_plane_sets():
    tri = ((0.0, 1.0), (1.0, 1.0), (0.5, 0.0))
    plane = CardPlane('d1', 0.0, 0.0, 1.0, tri, tri)
    with pytest.raises(ValueError):
        CardSpec(1, 1, 0, single_arm='z')
    with pytest.raises(ValueError):
        CardSpec(1, 1, 0, single_arm='y', secondary_position_uv=tri, secondary_texture_uv=tri)
    with pytest.raises(ValueError):
        CardSpec(1, 1, 0, extra_planes=(plane,))  # diagonals need the Y/X pair
    with pytest.raises(ValueError):
        CardSpec(1, 1, 0, secondary_position_uv=tri, secondary_texture_uv=tri, extra_planes=(plane, plane))
    with pytest.raises(ValueError):
        CardSpec(
            1,
            1,
            0,
            secondary_position_uv=tri,
            secondary_texture_uv=tri,
            extra_planes=(CardPlane('y', 0, 0, 1, tri, tri),),
        )
    card = CardSpec(
        1,
        1,
        0,
        position_uv=tri,
        texture_uv=tri,
        secondary_position_uv=tri,
        secondary_texture_uv=tri,
        extra_planes=(
            plane,
            CardPlane('d2', 0, 0, 1, ((0, 1), (1, 1), (1, 0), (0, 0)), ((0, 1), (1, 1), (1, 0), (0, 0))),
        ),
    )
    assert card.plane_vertex_counts == (3, 3, 3, 4) and card.vertices_per_instance == 13
    assert card.triangles_per_instance == 5 and card.instance_topology == 'mixed' and len(card.plane_vertex_counts) == 4
    assert CardSpec(1, 1, 0, position_uv=tri, texture_uv=tri, single_arm='x').plane_vertex_counts == (3,)


# ------------------------------------------------------------------------- the scene


def _scene(root: Path) -> StagedAssets:
    """An opaque, deliberately lopsided clump, off the origin, deeper than wide."""
    tex = root / 'textures' / 'fake'
    tex.mkdir(parents=True, exist_ok=True)
    Image.new('RGBA', (32, 32), (90, 160, 70, 255)).save(tex / 'clump_d.dds', format='DDS')
    Image.new('RGB', (32, 32), (128, 128, 255)).save(tex / 'clump_n.dds', format='DDS')
    Image.new('RGB', (32, 32), (40, 96, 0)).save(tex / 'clump_s.dds', format='DDS')
    #           centre x, y    angle   half width  height  lean
    blades = [
        ((14.0, 6.0), 0.35, 22.0, 70.0, 9.0),
        ((-9.0, 21.0), 1.95, 16.0, 38.0, -5.0),
        ((3.0, -17.0), 2.70, 12.0, 52.0, 4.0),
        ((25.0, 30.0), 1.10, 10.0, 24.0, 0.0),
    ]
    verts, tris, uvs, nrm, tan, bit = [], [], [], [], [], []
    for (cx, cy), a, half, h, lean in blades:
        d = np.array([np.cos(a), np.sin(a)])
        n2 = np.array([-d[1], d[0]])
        base = len(verts)
        for su, sv in ((-1, 0), (1, 0), (1, 1), (-1, 1)):
            p = np.array([cx, cy]) + d * half * su + n2 * lean * sv
            verts.append([p[0], p[1], 3.0 + h * sv])
            uvs.append([(su + 1) / 2, 1 - sv])
            nrm.append([n2[0], n2[1], 0.0])
            tan.append([d[0], d[1], 0.0])
            bit.append([0.0, 0.0, -1.0])
        tris += [[base, base + 1, base + 2], [base + 2, base + 3, base]]
    v = np.asarray(verts, np.float32)
    ext = v.max(0) - v.min(0)
    mesh = SourceMesh(
        'synthetic',
        v,
        np.asarray(tris, np.uint32),
        v.min(0),
        v.max(0),
        CardSpec(float(ext.max()), float(ext[2]), float(v.min(0)[2])),
        np.asarray(uvs, np.float32),
        SCENE_MATERIAL,
        '',
        (0, 0),
        (1, 1),
        0,
        None,
        np.asarray(nrm, np.float32),
        np.asarray(tan, np.float32),
        np.asarray(bit, np.float32),
    )
    mat = MaterialRecord(
        SCENE_MATERIAL,
        'BGSM',
        '',
        r'textures\fake\clump_d.dds',
        0,
        0,
        1,
        1,
        1,
        False,
        128,
        True,
        False,
        False,
        r'textures\fake\clump_n.dds',
        r'textures\fake\clump_s.dds',
    )
    return StagedAssets({SCENE: mesh}, {SCENE_MATERIAL: mat}, {SCENE_MATERIAL: mat}, (mat.diffuse,))


def _identity_group(n=1):
    inst = np.zeros((n, 14), np.float32)
    inst[:, 0:3] = [2048, 2048, 0]  # the cell reference sits at 2048, 2048
    inst[:, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    return GrassGroup(SCENE, 1, 0.0, False, True, False, inst), inst


def _plane_world(card, key):
    """Local (model-space) vertices and texture UVs of one card plane at an identity placement."""
    group, inst = _identity_group()
    v, uv, n, t, b, tri = _cards_for_instances(group, inst, card, key)
    return v.astype(np.float64), uv.astype(np.float64), n, t, b


def _in_triangles(points, tris2d):
    inside = np.zeros(len(points), bool)
    for a, b, c in tris2d:
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (points[:, 0] - c[0]) + (c[0] - b[0]) * (points[:, 1] - c[1])) / d
        w1 = ((c[1] - a[1]) * (points[:, 0] - c[0]) + (a[0] - c[0]) * (points[:, 1] - c[1])) / d
        inside |= (w0 >= -1e-9) & (w1 >= -1e-9) & (1 - w0 - w1 >= -1e-9)
    return inside


def _near(points, test, radius):
    """test(points) with every point allowed to move up to ``radius`` in any direction."""
    ok = test(points)
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        for r in (radius * 0.5, radius):
            ok |= test(points + r * np.array([np.cos(ang), np.sin(ang)]))
    return ok


def _check_plane_matches_its_view(mesh, card, key, texture_file, runtime):
    frame = VIEW_FRAMES[key.upper()]
    v, uv, normals, tangents, bitangents = _plane_world(card, key)
    along = v[:, :2] @ np.asarray(frame.tangent)
    z = v[:, 2]
    # Position and texture UVs of a plane are related per axis by one scale and offset.
    au, bu = np.polyfit(uv[:, 0], along, 1)
    av, bv = np.polyfit(uv[:, 1], z, 1)
    assert np.allclose(au * uv[:, 0] + bu, along, atol=1e-3) and np.allclose(av * uv[:, 1] + bv, z, atol=1e-3)
    assert au > 0 and av < 0  # not mirrored; image-down is world-down

    # The plane stands at the middle of the model's depth in that view and faces its normal.
    src_xy = mesh.vertices[:, :2].astype(np.float64)
    depth = src_xy @ np.asarray(frame.toward)
    assert np.allclose(v[:, :2] @ np.asarray(frame.toward), (depth.min() + depth.max()) / 2, atol=1e-3)
    # V keeps the geometric card normal unchanged, but deliberately replaces the
    # flat card T/B frame with the profile-shaped macro-normal basis.  Validate
    # that the renderer basis remains unit length and orthogonal instead of
    # requiring the now-obsolete flat tangent direction.
    assert np.allclose(normals, [*frame.normal, 0], atol=1e-5)
    assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(bitangents, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.sum(normals * tangents, axis=1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(normals * bitangents, axis=1), 0.0, atol=1e-5)
    assert np.allclose(np.sum(tangents * bitangents, axis=1), 0.0, atol=1e-5)

    with Image.open(texture_file) as im:
        alpha = np.asarray(im.convert('RGBA'))[..., 3] >= 128
    h, w = alpha.shape
    texel = max(abs(au) / w, abs(av) / h)  # world size of one runtime texel
    src = np.column_stack([src_xy @ np.asarray(frame.tangent), mesh.vertices[:, 2]])
    tris2d = src[mesh.triangles.astype(np.int64)]

    # 1. Every opaque runtime texel shows a piece of the model.
    ys, xs = np.nonzero(alpha)
    pts = np.column_stack([au * (xs + 0.5) / w + bu, av * (ys + 0.5) / h + bv])
    on_model = _near(pts, lambda p: _in_triangles(p, tris2d), 1.5 * texel)
    assert len(pts) > 20 and on_model.all(), f'{key}: {int((~on_model).sum())} of {len(pts)} texels off the model'

    # 2. Every part of the model is drawn by an opaque texel.
    rng = np.random.default_rng(3)
    samples = []
    for a, b, c in tris2d:
        r = rng.random((300, 2))
        r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
        samples.append(a + r[:, :1] * (b - a) + r[:, 1:] * (c - a))
    samples = np.concatenate(samples)

    def opaque(p):
        tx = np.floor((p[:, 0] - bu) / au * w).astype(int)
        ty = np.floor((p[:, 1] - bv) / av * h).astype(int)
        ok = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
        out = np.zeros(len(p), bool)
        out[ok] = alpha[ty[ok], tx[ok]]
        return out

    drawn = _near(samples, opaque, 1.5 * texel)
    # Card trim (light by default) may give up a stray texel for a smaller card.
    assert (~drawn).mean() <= 0.005, f'{key}: {int((~drawn).sum())} of {len(samples)} model samples not drawn'


@pytest.mark.parametrize('quality', QUALITIES)
@pytest.mark.parametrize('adaptive', (True, False))
def test_every_plane_shows_its_own_view_of_the_model(tmp_path, quality, adaptive):
    staged = _scene(tmp_path / 'stage')
    mesh = staged.meshes[SCENE]
    runtime = tmp_path / 'rt'
    cards, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', runtime, workers=1, quality=quality, adaptive_geometry=adaptive
    )
    card, bake = cards[SCENE], bakes[SCENE]
    textures, planes = EXPECTED[quality]
    assert len(bake.views) == textures and len(card.plane_vertex_counts) == planes
    wide = 'Y' if (mesh.bounds_max - mesh.bounds_min)[0] >= (mesh.bounds_max - mesh.bounds_min)[1] else 'X'
    assert wide == 'X'  # the scene is deeper than wide
    assert [v.view for v in bake.views] == list(quality_views(quality, wide))
    keys = [p.key for p in _card_planes(card)]
    assert keys == {'low': ['x'], 'medium': ['y', 'x'], 'high': ['y', 'x'], 'ultra': ['y', 'x', 'd1', 'd2']}[quality]
    # Planes that show their own view; Medium's second arm reuses the one view by design.
    checked = {'medium': ['x']}.get(quality, keys)
    for key in checked:
        view = next(v for v in bake.views if v.view.lower() == key)
        _check_plane_matches_its_view(mesh, card, key, runtime / Path(*view.texture.split('\\')), runtime)


@pytest.mark.parametrize('quality', QUALITIES)
def test_each_quality_writes_its_texture_sets_and_bakes_like_the_others(tmp_path, quality):
    staged = _stage(tmp_path / 'stage')
    rt = tmp_path / 'rt'
    cards, bakes = bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality=quality)
    views = [v.view.lower() for v in bakes[MODEL].views]
    names = {'low': [None], 'medium': [None], 'high': ['y', 'x'], 'ultra': ['y', 'x', 'd1', 'd2']}[quality]
    assert [v.texture for v in bakes[MODEL].views] == [runtime_texture_path(MODEL, n) for n in names]
    files = sorted(p.name for p in rt.rglob('*.dds'))
    assert len(files) == 2 * len(names) + 1  # D and S per view, one shared normal map
    for v in bakes[MODEL].views:
        texels = v.canvas_width * v.canvas_height
        assert 2048 <= texels <= 4096
    # The Y and X views are baked the same way whatever else is baked with them.
    high, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'high', workers=1, quality='high')
    if quality in ('high', 'ultra'):
        for n in ('y', 'x'):
            a = rt / Path(*runtime_texture_path(MODEL, n).split('\\'))
            b = tmp_path / 'high' / Path(*runtime_texture_path(MODEL, n).split('\\'))
            assert a.read_bytes() == b.read_bytes()
        assert cards[MODEL].position_uv == high[MODEL].position_uv
        assert cards[MODEL].secondary_texture_uv == high[MODEL].secondary_texture_uv
    if quality in ('low', 'medium'):
        assert views == ['y']  # the synthetic tuft is wider in X
        medium, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'medium', workers=1)
        assert (cards[MODEL].position_uv, cards[MODEL].texture_uv) == (
            medium[MODEL].position_uv,
            medium[MODEL].texture_uv,
        )


def test_switching_quality_leaves_exactly_the_current_textures(tmp_path):
    staged = _stage(tmp_path / 'stage')
    rt = tmp_path / 'rt'
    keep = rt / 'textures' / 'terrain' / 'commonwealth' / 'objects' / 'someone_elses_texture_d1.dds'
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b'keep me')
    expected = {'low': [None], 'medium': [None], 'high': ['y', 'x'], 'ultra': ['y', 'x', 'd1', 'd2']}
    for quality in ('ultra', 'low', 'high', 'ultra', 'medium', 'high', 'low'):
        bake_runtime_textures(staged, tmp_path / 'stage', rt, workers=1, quality=quality)
        want = set()
        for n in expected[quality]:
            d = runtime_texture_path(MODEL, n).split('\\')[-1]
            want |= {d, d[:-4] + '_s.dds'}
        want.add('commonwealth.grass_n.dds')  # the one shared normal map
        assert {p.name for p in rt.rglob('*.dds')} - {keep.name} == want, quality
    assert keep.read_bytes() == b'keep me'


def test_ultra_is_deterministic_and_independent_of_worker_count(tmp_path):
    staged = _scene(tmp_path / 'stage')
    a, ba = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'a', workers=1, quality='ultra')
    b, bb = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'b', workers=2, quality='ultra')
    assert a == b and ba == bb
    files = sorted(p.relative_to(tmp_path / 'a') for p in (tmp_path / 'a').rglob('*.dds'))
    assert len(files) == 9  # 4 views x (D, S) + the shared normal map
    for rel in files:
        assert (tmp_path / 'a' / rel).read_bytes() == (tmp_path / 'b' / rel).read_bytes()


@pytest.mark.parametrize('base', (16, 512))
def test_diagonal_views_stay_in_the_texel_range(tmp_path, base):
    staged = _scene(tmp_path / 'stage')
    _, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='ultra', base_size=base
    )
    assert [v.view for v in bakes[SCENE].views] == ['Y', 'X', 'D1', 'D2']
    for v in bakes[SCENE].views:
        assert base * base // 2 <= v.canvas_width * v.canvas_height <= base * base
        assert v.content_width <= v.canvas_width - 2 and v.content_height <= v.canvas_height - 2


# ---------------------------------------------------------------------- proxy meshes


def test_card_basis_and_winding_for_every_quality_and_a_rotated_slope_placement(tmp_path):
    staged = _scene(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality='ultra')
    ultra = cards[SCENE]
    a, t = 0.7, 0.3
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]
    )
    inst = np.zeros((3, 14), np.float32)
    inst[:, 0:3] = [[100, 200, 5], [2048, 2048, 0], [4000, 10, -40]]
    inst[:, 4:13] = rot.astype(np.float32).reshape(-1)
    inst[:, 13] = [0.0, 0.4, -0.2]
    for card in (
        ultra,
        CardSpec(
            ultra.width,
            ultra.height,
            ultra.shift_z,
            ultra.center_x,
            ultra.center_y,
            ultra.width_x,
            ultra.width_y,
            ultra.position_uv,
            ultra.texture_uv,
            single_arm='y',
        ),
        CardSpec(10, 20, 0),
    ):
        for uniform in (True, False):
            group = GrassGroup(SCENE, 1, 0.0, True, uniform, False, inst)
            v, uv, n, tg, b, tr = _cards_for_instances(group, inst, card)
            assert len(v) == 3 * card.vertices_per_instance and len(tr) == 3 * card.triangles_per_instance
            assert np.min(np.sum(np.cross(tg, b) * n, axis=1)) > 0.9999
            for tri in tr.astype(np.int64):
                face = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
                face /= np.linalg.norm(face)
                nn = n[tri].mean(axis=0)
                nn /= np.linalg.norm(nn)
                assert np.dot(face, nn) > 0.9999
            # Building each plane on its own gives exactly its slice of the whole card.
            first = 0
            for plane, count in zip(_card_planes(card), card.plane_vertex_counts):
                pv, puv, *_ = _cards_for_instances(group, inst, card, plane.key)
                whole = v.reshape(3, card.vertices_per_instance, 3)[:, first : first + count]
                assert np.allclose(pv.reshape(3, count, 3), whole, atol=1e-4)
                first += count


@pytest.mark.parametrize('quality', QUALITIES)
def test_proxy_shapes_textures_and_counts_per_quality(tmp_path, quality):
    staged = _scene(tmp_path / 'stage')
    cards, _ = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality=quality)
    card = cards[SCENE]
    gid = tmp_path / 'Commonwealthx0000y0000.gid'
    _write_gid(gid, SCENE, 400)
    cell = read_gid(gid)
    validate_cell(cell)
    proxy = build_proxy(cell, cards)
    textures = {'low': [None], 'medium': [None], 'high': ['y', 'x'], 'ultra': ['y', 'x', 'd1', 'd2']}[quality]
    arms = {'low': ['x'], 'medium': ['both'], 'high': ['y', 'x'], 'ultra': ['y', 'x', 'd1', 'd2']}[quality]
    assert [s.arm for s in proxy.shapes] == arms and [s.lead for s in proxy.shapes] == [True] + [False] * (
        len(arms) - 1
    )
    assert [s.texture_path for s in proxy.shapes] == [runtime_texture_path(SCENE, n) for n in textures]
    assert proxy.instance_count == 400
    assert sum(len(s.vertices) for s in proxy.shapes) == 400 * card.vertices_per_instance
    assert sum(len(s.triangles) for s in proxy.shapes) == 400 * card.triangles_per_instance
    data, stats = build_proxy_nif(proxy)
    parsed = parse_proxy_nif(data)
    assert stats.texture_count == len(textures) and parsed.end_offset == len(data)
    assert sorted(t[0] for t in parsed.textures.values()) == sorted(runtime_texture_path(SCENE, n) for n in textures)
    for t in parsed.textures.values():
        assert t[1] == SHARED_NORMAL_TEXTURE and t[7] == t[0][:-4] + '_s.dds'
    # The written vertices are the generated ones (half precision on disk).
    for s, p in zip(proxy.shapes, parsed.shapes):
        assert np.allclose(p.vertices, s.vertices, rtol=2e-3, atol=0.6) and np.array_equal(p.triangles, s.triangles)


def test_low_uses_the_wider_side_on_the_plane_that_faces_it(tmp_path):
    for name, kwargs, arm in (
        ('wide_x', {'width_x': 100.0, 'width_y': 40.0}, 'y'),
        ('wide_y', {'width_x': 40.0, 'width_y': 100.0}, 'x'),
    ):
        staged = _stage(tmp_path / name / 'stage', **kwargs)
        cards, bakes = bake_runtime_textures(
            staged, tmp_path / name / 'stage', tmp_path / name / 'rt', workers=1, quality='low'
        )
        card = cards[MODEL]
        assert card.single_arm == arm and [v.view for v in bakes[MODEL].views] == [arm.upper() if arm == 'x' else 'Y']
        assert card.vertices_per_instance == 3 and card.triangles_per_instance == 1
        group = GrassGroup(MODEL, 1, 0.0, False, True, False, _identity_group()[1])
        v, *_ = _cards_for_instances(group, group.instances, card)
        # The single plane lies in X/Z for the Y view and in Y/Z for the X view.
        assert np.ptp(v[:, 1 if arm == 'y' else 0]) < 1e-4 and np.ptp(v[:, 0 if arm == 'y' else 1]) > 30


def test_ultra_plane_shapes_split_at_the_16_bit_vertex_limit():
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
        extra_planes=(CardPlane('d1', 0.1, -0.2, 2.5, quad, quad), CardPlane('d2', 0.0, 0.0, 1.5, tri, tri)),
    )
    inst = np.zeros((30000, 14), np.float32)
    inst[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    inst[:, 0] = np.linspace(10, 4000, 30000)
    cell = GidCell(
        'synthetic', 'Commonwealthx0000y0000.gid', 0, 0, [GrassGroup(SCENE, 1, 0.0, False, True, False, inst)]
    )
    proxy = build_proxy(cell, {SCENE: card})
    assert proxy.instance_count == 30000
    by_arm = {a: [s.instance_count for s in proxy.shapes if s.arm == a] for a in ('y', 'x', 'd1', 'd2')}
    assert by_arm == {'y': [21845, 8155], 'x': [16383, 13617], 'd1': [16383, 13617], 'd2': [21845, 8155]}
    assert all(len(s.vertices) <= 65535 and int(s.triangles.max()) < len(s.vertices) for s in proxy.shapes)
    assert sum(s.lead for s in proxy.shapes) == 2 and len({s.part_index for s in proxy.shapes}) == 8
    data, stats = build_proxy_nif(proxy)
    assert len(parse_proxy_nif(data).shapes) == 8 and stats.texture_count == 4


def test_cell_worker_counts_low_and_ultra_placements_once(tmp_path, monkeypatch):
    tri = ((0.0, 1.0), (1.0, 1.0), (0.5, 0.0))
    quad = ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))
    cards = {
        r'Landscape\Grass\Low.nif': CardSpec(2, 3, 0, position_uv=tri, texture_uv=tri, single_arm='y'),
        r'Landscape\Grass\Ultra.nif': CardSpec(
            2,
            3,
            0,
            position_uv=quad,
            texture_uv=quad,
            secondary_position_uv=tri,
            secondary_texture_uv=tri,
            extra_planes=(CardPlane('d1', 0, 0, 2, quad, quad), CardPlane('d2', 0, 0, 2, quad, quad)),
        ),
    }
    inst = np.zeros((5, 14), np.float32)
    inst[:, 4:13] = np.eye(3, dtype=np.float32).reshape(1, 9)
    cell = GidCell(
        'synthetic', 'Commonwealthx0000y0000.gid', 0, 0, [GrassGroup(m, 1, 0.0, True, True, True, inst) for m in cards]
    )
    gid = tmp_path / 'Commonwealthx0000y0000.gid'
    gid.write_bytes(b'x')
    monkeypatch.setattr(pipeline, 'read_gid', lambda _p: cell)
    monkeypatch.setattr(pipeline, 'validate_cell', lambda _c: None)
    result = pipeline._build_cell_result(pipeline._CellJob(0, str(gid), 'x.nif', 10), cards)
    assert result.instances == 10 and result.shapes == 5
    assert (result.triangle_instances, result.mixed_instances, result.quad_instances) == (5, 5, 0)
    assert result.vertices == 5 * 3 + 5 * (4 + 3 + 4 + 4) and result.triangles == 5 * 1 + 5 * (2 + 1 + 2 + 2)


@pytest.mark.parametrize('quality', QUALITIES)
def test_bake_to_ba2_end_to_end_per_quality(tmp_path, quality):
    staged = _stage(tmp_path / 'stage')
    cards, bakes = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt', workers=1, quality=quality)
    gids = tmp_path / 'gids'
    gids.mkdir()
    _write_gid(gids / 'Commonwealthx0000y0000.gid', MODEL, 1200, seed=1)
    _write_gid(gids / 'Commonwealthx0001y0000.gid', MODEL, 700, seed=2)
    summary = build_commonwealth(gids, cards, tmp_path / 'gen', workers=1)
    card = cards[MODEL]
    assert summary.instances == 1900
    assert (
        summary.vertices == 1900 * card.vertices_per_instance
        and summary.triangles == 1900 * card.triangles_per_instance
    )
    assert summary.proxy_shapes == 2 * EXPECTED[quality][1] // (1 if quality != 'medium' else 2)
    assert summary.triangle_instances + summary.mixed_instances + summary.quad_instances == 1900
    expected = {v.texture for v in bakes[MODEL].views}
    ba2 = tmp_path / 'gen' / 'FO4GrassLOD_Build.ba2'
    for entry in scan_ba2(ba2):
        assert {t[0] for t in parse_proxy_nif(extract_ba2_entry(ba2, entry)).textures.values()} == expected
    for rel in expected:
        assert (tmp_path / 'rt' / Path(*rel.split('\\'))).exists()


# ---------------------------------------------------------------- CLI and the WebUI


def _cli_kwargs(monkeypatch, tmp_path, argv):
    seen = {}

    class Summary:
        gid_cells = instances = proxy_shapes = billboard_textures = build_ba2_bytes = 0
        elapsed_seconds = 0.0
        worker_selection = None
        excluded_models = {}
        excluded_instances = 0

    def fake_build(*_a, **kw):
        seen.update(kw)
        return Summary()

    monkeypatch.setattr(cli, 'run_full_build', fake_build)
    (tmp_path / 'Commonwealthx0000y0000.gid').touch()
    assert (
        cli.main(
            ['--fo4edit', str(tmp_path / 'FO4Edit64.exe'), '--gids', str(tmp_path), '--output', str(tmp_path / 'out')]
            + argv
        )
        == 0
    )
    return seen


def test_cli_quality_option_and_the_old_switch(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('FO4GRASSLOD_SKIP_GENERATION', '[]')
    assert _cli_kwargs(monkeypatch, tmp_path, [])['quality'] == 'high'  # 0.2.9.31
    for q in QUALITIES:
        assert _cli_kwargs(monkeypatch, tmp_path, ['--quality', q])['quality'] == q
    capsys.readouterr()
    _cli_kwargs(monkeypatch, tmp_path, ['--quality', 'ultra'])
    assert 'Quality: Ultra - 4 textures, 4 side mesh' in capsys.readouterr().out
    # The pre-0.2.9.4 flag was removed.
    for argv in (['--quality', 'max'], ['--orthogonal-views']):
        with pytest.raises(SystemExit):
            _cli_kwargs(monkeypatch, tmp_path, argv)
    assert 'orthogonal_views' not in _cli_kwargs(monkeypatch, tmp_path, [])


def _webui(tmp_path):
    spec = importlib.util.spec_from_file_location(
        'fo4grasslod_webui_quality', Path(__file__).resolve().parents[2] / 'webui.py'
    )
    webui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(webui)
    webui.SETTINGS_FILE = tmp_path / 'webui_settings.json'
    return webui


def test_webui_quality_dropdown_settings_and_command(tmp_path, monkeypatch):
    webui = _webui(tmp_path)
    html = webui.HTML
    assert '@@QUALITY_OPTIONS@@' not in html and 'id="orthogonal_views"' not in html
    assert (
        '<select id="quality"><option value="low">Low - 1 texture, 1 side mesh</option>'
        '<option value="medium">Medium - 1 texture, 2 side mesh</option>'
        '<option value="high" selected>High - 2 textures, 2 side mesh</option>'
        '<option value="ultra">Ultra - 4 textures, 4 side mesh</option></select>'
    ) in html
    assert _squash("quality:$('quality').value") in _squash(html) and 'live.ortho' not in html

    assert webui._quality({}, strict=True) == 'high'
    assert webui._quality({'quality': 'Ultra'}, strict=True) == 'ultra'
    # The switch of settings saved by 0.2.9.3 or older is no longer read.
    assert webui._quality({'orthogonal_views': True}, strict=True) == 'high'
    assert webui._quality({'quality': 'low', 'orthogonal_views': True}, strict=True) == 'low'
    assert webui._quality({'quality': 'max'}, strict=False) == 'high'
    with pytest.raises(ValueError):
        webui._quality({'quality': 'max'}, strict=True)

    # Old settings file: the old keys are dropped, and the old size tier is no longer read (0.2.9.71).
    monkeypatch.setattr(webui, 'discover_tool_paths', lambda _app, data: {})
    webui.SETTINGS_FILE.write_text('{"orthogonal_views": true, "texture_quality": "high"}', encoding='utf-8')
    loaded = webui._load_settings()
    assert loaded['quality'] == 'high' and loaded['base_size'] == 64
    assert 'orthogonal_views' not in loaded and 'texture_quality' not in loaded
    webui._save_settings({'quality': 'ultra', 'orthogonal_views': True})
    import json

    saved = json.loads(webui.SETTINGS_FILE.read_text(encoding='utf-8'))
    assert saved['quality'] == 'ultra' and 'orthogonal_views' not in saved
    assert webui._load_settings()['quality'] == 'ultra'

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    gids = tmp_path / 'Grass'
    gids.mkdir()
    (gids / 'Commonwealthx0000y0000.gid').write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    for payload, quality in (
        ({}, 'high'),
        ({'quality': 'low'}, 'low'),
        ({'quality': 'ultra'}, 'ultra'),
    ):
        cmd, _ = webui._validate_payload({'fo4edit': str(fo4), 'gids': str(gids), **payload})
        assert cmd[cmd.index('--quality') + 1] == quality and '--orthogonal-views' not in cmd
        # The command the WebUI builds is accepted by the CLI parser.
        argv = cmd[3:]
        assert argv[argv.index('--quality') + 1] in QUALITIES
    with pytest.raises(ValueError):
        webui._validate_payload({'fo4edit': str(fo4), 'gids': str(gids), 'quality': 'max'})
