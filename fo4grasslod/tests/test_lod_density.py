"""LOD density: the LOD keeps a share of the grass cards, densest areas first."""

from pathlib import Path

import numpy as np
import pytest

from fo4grasslod import gid as G
from fo4grasslod import grassgen, thinning, viewerdata, visual
from fo4grasslod.thinning import NEIGHBOUR_CELLS, ThinSettings, _Grid, eliminate, thin_cache
import plain_look

R = 40.0  # footprint radius of the test grass


def neighbour_pairs(x: np.ndarray, y: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair (i < j in the input order) closer than ``reach``: (i, j, distance), from the
    build's own grid; the fast paths' pairs are checked against it."""
    empty = (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float64))
    if len(x) < 2 or reach <= 0:
        return empty
    grid = _Grid(x, y, reach)
    found = [piece for dx, dy in NEIGHBOUR_CELLS for piece in grid.pairs(dx, dy)]
    if not found:
        return empty
    return tuple(np.concatenate([f[k] for f in found]) for k in range(3))


def _thin_for_lod(gid_dir, stage, staged, look, status=None):
    """LOD density, waited for: (folder the LOD is built from, ThinReport or None, keep masks)."""
    from fo4grasslod import pipeline

    lod = pipeline._LodDensity(gid_dir, stage, staged, look, status)
    lod.written()
    return lod.folder, lod.report, lod.masks


def _cards(seed=1):
    """A dense meadow (spacing 24), a sparse scatter (lone cards 400 apart) and one cluster."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(0, 1200, 24.0), np.arange(0, 1200, 24.0))
    dense = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-6, 6, (gx.size, 2))
    sx, sy = np.meshgrid(np.arange(3000, 6000, 400.0), np.arange(0, 3000, 400.0))
    sparse = np.c_[sx.ravel(), sy.ravel()]
    cluster = np.array([[8000.0, 0.0], [8030.0, 0.0], [8000.0, 30.0]])
    p = np.vstack([dense, sparse, cluster])
    return p[:, 0], p[:, 1], len(dense), len(sparse)


def _run(settings, **kw):
    x, y, nd, ns = _cards()
    keep, info = eliminate(x, y, np.zeros(len(x), np.int64), np.full(len(x), R), settings, **kw)
    return x, y, nd, ns, keep, info


def test_pairs_are_every_pair_within_reach_once():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 500, 400), rng.uniform(0, 500, 400)
    i, j, d = neighbour_pairs(x, y, 60.0)
    dd = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    want = {(a, b) for a, b in zip(*np.nonzero(np.triu(dd < 60.0, 1)))}
    assert set(zip(i.tolist(), j.tolist())) == want and len(i) == len(want)
    assert np.allclose(d, dd[i, j])


def test_keeps_the_share_asked_and_thins_dense_grass_first():
    x, y, nd, ns, keep, info = _run(ThinSettings(density=0.6))
    assert keep.sum() == info['target'] == round(0.6 * len(x))
    assert keep[nd : nd + ns].all()  # lone cards stay
    assert info['lone'] == ns
    assert keep[:nd].mean() < 0.6  # the meadow pays for it
    # A small clump far from other grass is spared (area and cell weighting).
    assert keep[-3:].all()


def _greedy(x, y, target):
    """Sample elimination one card at a time (the reference the rounds must match)."""
    import heapq

    from fo4grasslod.thinning import pair_weight, stable_hash

    h = stable_hash(x, y, np.zeros(len(x), np.int64))
    i, j, d = neighbour_pairs(x, y, 3 * R)
    w = pair_weight(d, np.full(len(d), R), 0.15)
    n = len(x)
    weight = np.bincount(i, w, n) + np.bincount(j, w, n) + 1e-9
    near = [[] for _ in range(n)]
    for a, b, ww in zip(i.tolist(), j.tolist(), w.tolist()):
        near[a].append((b, ww))
        near[b].append((a, ww))
    alive = np.ones(n, bool)
    heap = [(-weight[k], -h[k], -k) for k in range(n)]
    heapq.heapify(heap)
    for _ in range(n - target):
        while True:
            nw, nh, nk = heapq.heappop(heap)
            k = -nk
            if alive[k] and -nw == weight[k]:
                break
            if alive[k]:
                heapq.heappush(heap, (-weight[k], nh, nk))
        alive[k] = False
        for b, ww in near[k]:
            weight[b] -= ww
    return alive


@pytest.mark.parametrize('density', [0.6, 0.35])
def test_rounds_remove_the_same_cards_as_one_at_a_time(density):
    """Without the area and cell factors (which the rounds lower in steps) the rounds give exactly
    the cards sample elimination removes one at a time."""
    x, y, nd, ns = _cards()
    keep, _ = eliminate(
        x,
        y,
        np.zeros(len(x), np.int64),
        np.full(len(x), R),
        ThinSettings(density=density, area_density=0.0, cell_density=0.0),
    )
    assert np.array_equal(keep, _greedy(x, y, int(round(density * len(x)))))


def test_deterministic_and_off_at_full_density():
    a = _run(ThinSettings(density=0.5))[4]
    b = _run(ThinSettings(density=0.5))[4]
    assert np.array_equal(a, b)
    keep, info = _run(ThinSettings(density=1.0))[4:]
    assert keep.all() and info['rounds'] == 0 and info['duplicates_removed'] == 0


def test_duplicates_go_first_and_lone_grass_can_stop_the_thinning():
    x = np.array([0.0, 0.2, 0.0, 500.0, 900.0])
    y = np.array([0.0, 0.1, 50.0, 0.0, 0.0])
    keep, info = eliminate(x, y, np.zeros(5, np.int64), np.full(5, R), ThinSettings(density=0.2))
    assert info['duplicates_removed'] == 1
    assert keep[3] and keep[4]  # lone
    assert info['short'] == keep.sum() - info['target'] > 0
    keep, info = eliminate(x, y, np.zeros(5, np.int64), np.full(5, R), ThinSettings(density=0.2, protect_lone=False))
    assert keep.sum() == 1 and info['short'] == 0
    keep, info = eliminate(
        x, y, np.zeros(5, np.int64), np.full(5, R), ThinSettings(density=0.8, remove_duplicates=False)
    )
    assert info['duplicates_removed'] == 0 and keep.sum() == 4


def test_type_balance_and_area_density():
    rng = np.random.default_rng(5)
    # Type 0 dense, type 1 sparse but overlapping now and then.
    a = rng.uniform(0, 1000, (2500, 2))
    b = rng.uniform(0, 1000, (300, 2))
    x = np.r_[a[:, 0], b[:, 0]]
    y = np.r_[a[:, 1], b[:, 1]]
    kind = np.r_[np.zeros(2500, np.int64), np.ones(300, np.int64)]
    r = np.full(len(x), R)
    keep, _ = eliminate(x, y, kind, r, ThinSettings(density=0.5))
    assert keep[kind == 1].mean() > keep[kind == 0].mean() + 0.2  # global ranking: dense type pays
    keep, _ = eliminate(x, y, kind, r, ThinSettings(density=0.5, type_balance=1.0))
    assert keep[kind == 0].sum() == np.ceil(0.5 * 2500) and keep[kind == 1].sum() == 150
    # Area weighting: a dense patch next to a medium one loses more of its cards with it.
    m = rng.uniform(0, 600, (1500, 2))
    s = rng.uniform(0, 600, (300, 2)) + [3000, 0]
    x = np.r_[m[:, 0], s[:, 0]]
    y = np.r_[m[:, 1], s[:, 1]]
    k = np.zeros(len(x), np.int64)
    r = np.full(len(x), 25.0)
    flat, _ = eliminate(x, y, k, r, ThinSettings(density=0.6, area_density=0.0, cell_density=0.0))
    ranked, _ = eliminate(x, y, k, r, ThinSettings(density=0.6, area_density=2.0, cell_density=0.0))
    assert ranked[1500:].mean() > flat[1500:].mean()


def _cell(folder: Path, cx: int, cy: int, groups: dict) -> Path:
    """One cache cell: {model: (form, [(x, y) in the cell, ...])}."""
    bx, by = int(cx / 12) * 12 * 4096, int(cy / 12) * 12 * 4096
    out, sizes = {}, {}
    for model, (form, pts) in groups.items():
        rows = np.zeros((len(pts), 16), np.float32)
        pts = np.asarray(pts, np.float64)
        rows[:, 0] = pts[:, 0] + cx * 4096 - bx
        rows[:, 1] = pts[:, 1] + cy * 4096 - by
        rows[:, 3] = 0.5
        rows[:, 4] = rows[:, 9] = rows[:, 11] = 1.0
        out[form] = (grassgen.Grass(form, model), [rows.tolist(), [], [], []])
        sizes[model.lower()] = 5000
    data = grassgen.encode_cell(cx, cy, out, sizes)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / grassgen.cell_file_name(cx, cy)
    path.write_bytes(data)
    return path


def test_thin_cache_writes_the_lod_copy_and_leaves_other_grass_alone(tmp_path):
    src = tmp_path / 'src'
    gx, gy = np.meshgrid(np.arange(16, 2000, 16.0), np.arange(16, 2000, 16.0))
    meadow = list(zip(gx.ravel(), gy.ravel()))
    rocks = [(100.0, 100.0), (100.0, 100.0), (300.0, 300.0)]
    _cell(src, 0, 0, {'Landscape\\Grass\\Meadow.nif': (0x10, meadow), 'Landscape\\Rocks\\Rubble.nif': (0x11, rocks)})
    lone = _cell(src, 2, 0, {'Landscape\\Grass\\Meadow.nif': (0x10, [(100.0, 100.0)])})
    out = tmp_path / 'lod'
    report, masks = thin_cache(src, out, {'landscape\\grass\\meadow.nif': R}, ThinSettings(density=0.5), log=None)
    assert report.cards == len(meadow) + 1 and report.kept == report.target == round(0.5 * report.cards)
    assert report.cells == 2 and report.cells_changed == 1
    assert (out / lone.name).read_bytes() == lone.read_bytes()  # untouched cell copied as it is
    cell = G.read_gid(out / 'Commonwealthx0000y0000.gid')
    by = {g.model_path.lower(): g for g in cell.groups}
    assert len(by['landscape\\rocks\\rubble.nif'].instances) == 3  # not a LOD model: kept whole
    assert len(by['landscape\\grass\\meadow.nif'].instances) == report.kept - 1
    m = masks['commonwealthx0000y0000.gid']
    src_cell = G.read_gid(src / 'Commonwealthx0000y0000.gid')
    for g, mask in zip(src_cell.groups, m):
        assert len(mask) == len(g.instances)
        if g.model_path.lower().endswith('meadow.nif'):
            kept = g.instances[mask]
            assert np.array_equal(kept[:, :2], by['landscape\\grass\\meadow.nif'].instances[:, :2])
        else:
            assert mask.all()
    assert report.by_model['landscape\\grass\\meadow.nif']['kept'] == report.kept
    assert 'LOD density: kept' in report.text()

    # The Compare view's patch marks the placements the LOD has no card at.
    data = viewerdata.patch(src_cell, 'Landscape\\Grass\\Meadow.nif', 4, keep=m)
    lod = np.array([r[8] for r in data['placements']])
    assert set(lod.tolist()) <= {0, 1} and data['lod_cards'] == int(lod.sum()) < len(lod)
    assert viewerdata.patch(src_cell, 'Landscape\\Grass\\Meadow.nif', 4)['lod_cards'] == len(lod)


def test_settings():
    plain, shipped = plain_look.plain(), visual.VisualSettings()
    assert plain.lod_density == 100.0 and not plain.thinning
    assert shipped.lod_density == 75.0 and shipped.thinning
    t = ThinSettings.from_visual(shipped)
    assert t == ThinSettings(density=0.75)
    with pytest.raises(ValueError, match='LOD density'):
        visual.from_mapping({'lod_density': 5}, strict=True)
    v = visual.from_mapping({'lod_density': 40, 'protect_lone': 'off', 'type_balance': 30}, strict=True)
    args = visual.cli_arguments(v)
    assert '--lod-density' in args and args[args.index('--lod-density') + 1] == '40'
    assert '--no-protect-lone' in args and '--remove-duplicates' in args


def test_page_has_the_settings_where_the_user_asked():
    """Layout: main = Cache generation, Quality, Texture size, Skip generation, LOD
    density; Advanced = Diffuse, Normal, Specular, Shader, Mesh, Culling, Render (with
    Compression), Performance; Directories below Advanced."""
    root = Path(visual.__file__).resolve().parent / 'webui_static'
    page = (root / 'index.html').read_text(encoding='utf-8')
    js = (root / 'app.js').read_text(encoding='utf-8')
    main, rest = page.split('<summary>Advanced</summary>')
    main = main.split('<details')[0]
    order = [
        main.index(f'data-help="{k}"')
        for k in ('generate_gid', 'quality', 'base_size', 'skip_generation', 'lod_density')
    ]
    assert order == sorted(order) and 'use_texconv' not in main and 'data-help="gids"' not in main
    advanced, after = rest.split('</details>', 1)
    assert '<summary>Directories</summary>' in after and 'data-help="gids"' in after
    heads = [h.split('</div>')[0] for h in advanced.split('<div class="subhead">')[1:]]
    assert heads == ['Diffuse', 'Normal', 'Specular', 'Shader', 'Mesh', 'Culling', 'Render', 'Performance']
    groups = dict(zip(heads, advanced.split('<div class="subhead">')[1:]))
    assert 'id="use_texconv"' in groups['Render']
    for k in (
        'cull_grass',
        'area_density',
        'cell_density',
        'type_balance',
        'neighbour_weight',
        'footprint_size',
        'protect_lone',
        'remove_duplicates',
    ):
        assert f'id="{k}"' in groups['Culling'], k
    assert 'Grass cache culling' in groups['Culling'] and '<select id="cull_grass">' in groups['Culling']
    assert "for (const k of THINNING_FIELDS) setOff(k, full, 'density_full');" in js


def test_pipeline_builds_the_lod_from_the_thinned_copy(tmp_path):
    from types import SimpleNamespace

    from fo4grasslod.staging import StagedAssets

    src = tmp_path / 'src'
    gx, gy = np.meshgrid(np.arange(16, 1500, 16.0), np.arange(16, 1500, 16.0))
    _cell(src, 0, 0, {'Landscape\\Grass\\Meadow.nif': (0x10, list(zip(gx.ravel(), gy.ravel())))})
    mesh = SimpleNamespace(vertices=np.array([[-40.0, -40.0, 0.0], [40.0, 40.0, 50.0]]))
    staged = StagedAssets(
        meshes={'landscape\\grass\\meadow.nif': mesh},
        materials={},
        resolved_materials={},
        diffuse_resources=(),
        placements={'landscape\\grass\\meadow.nif': gx.size},
    )
    stage = tmp_path / '_staging'
    seen = []
    folder, report, masks = _thin_for_lod(
        str(src), stage, staged, visual.VisualSettings(), lambda phase, msg: seen.append(msg)
    )
    assert Path(folder) == stage / thinning.LOD_FOLDER and report.kept == round(0.75 * gx.size)
    assert staged.placements['landscape\\grass\\meadow.nif'] == report.kept  # the variant plan ranks by these
    assert any(m.startswith('LOD density: kept') for m in seen)
    assert G.read_gid(src / 'Commonwealthx0000y0000.gid').instance_count == gx.size  # source untouched
    assert G.read_gid(Path(folder) / 'Commonwealthx0000y0000.gid').instance_count == report.kept
    # 100 %: no copy, the LOD is built from the cache itself.
    assert _thin_for_lod(str(src), stage, staged, plain_look.plain(), None) == (str(src), None, None)
