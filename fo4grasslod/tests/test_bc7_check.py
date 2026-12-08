"""With texconv, every card is checked against its texture as written (BC7).

Cards are fitted to the texture as the built-in BC3 encoder stores it; BC7 decodes a little
differently. bc7_standin.py is a texconv stand-in that writes real BC7, and on request a bad
one that turns faint texels opaque.
"""

import sys

import numpy as np
import pytest
from PIL import Image

import bc7_standin
from fo4grasslod import atlas, cardfit, texconv
from fo4grasslod.dds import compressed_alpha
from fo4grasslod.naming import ATLAS_TEXTURE
from fo4grasslod.pipeline import _recheck_report, _recheck_totals, bake_runtime_textures

from test_pipeline_bake import MODEL, _stage, _tuft_texture, small_view_raster  # noqa: F401  (autouse fixture)
from plain_look import plain

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in is a Python script, not an .exe')

LOOK = dict(billboard_variants=2.0, card_trim='strong')


def _speckled(tmp_path):
    """The tuft with lone texels around it: too faint to be drawn, so no card encloses them."""
    staged = _stage(tmp_path / 'stage')
    img = _tuft_texture()
    for y, x in ((7, 3), (9, 58), (14, 6), (20, 2), (12, 61), (30, 1), (26, 62)):
        img[y, x] = (70, 150, 60, 255)
    Image.fromarray(img, 'RGBA').save(tmp_path / 'stage' / 'textures' / 'fake' / 'tuft_d.dds', format='DDS')
    return staged


def _bake(tmp_path, name, staged, monkeypatch, lift, **look):
    exe, log = bc7_standin.install(tmp_path, monkeypatch, lift)
    texconv.configure(str(exe))
    try:
        info = {}
        cards, bakes = bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            tmp_path / name / 'rt',
            workers=1,
            quality='high',
            base_size=32,
            visual=plain(**{**LOOK, **look}),
            preview_root=tmp_path / name / 'preview',
            atlas_info=info,
        )
    finally:
        texconv.configure(None)
    return cards, bakes, info, log.read_text().split()[::2]


def _runs(calls):
    """The texconv runs of each batch: a batch's formats run at the same time, so
    the log has them in either order."""
    return [tuple(sorted(calls[i : i + 2])) for i in range(0, len(calls), 2)]


BOTH = ('BC5_UNORM', 'BC7_UNORM')


def _cut(root, cards, bakes):
    """Texels of the written textures that a card edge cuts through, per texture."""
    polygons = atlas.card_polygons(MODEL, cards[MODEL])
    out = {}
    for view in bakes[MODEL].views:
        alpha = compressed_alpha(atlas.resource_file(root, view.texture))
        out[view.view] = int(cardfit.cut_texels(alpha, polygons[view.texture], 128).sum())
    return out


def test_nothing_to_fix_means_nothing_is_compressed_again(tmp_path, monkeypatch):
    staged = _stage(tmp_path / 'stage')
    cards, bakes, _info, calls = _bake(tmp_path, 'good', staged, monkeypatch, None, card_trim='off')
    assert [(v.recheck_erased, v.recheck_cut) for v in bakes[MODEL].views] == [(0, 0), (0, 0)]
    assert _runs(calls) == [BOTH] * 2  # one run per format and view
    assert _cut(tmp_path / 'good' / 'rt', cards, bakes) == {'Y': 0, 'X': 0}
    assert _recheck_report(bakes, None) == 'BC7 check: 2 textures read back, every card clears its compressed texture'
    totals = _recheck_totals(bakes, None)
    assert (totals['textures_checked'], totals['texels_erased'], totals['atlas_checked']) == (2, 0, False)


def test_bc7_and_bc3_disagree_even_with_a_good_compressor(tmp_path, monkeypatch):
    # BC3 stores eight alpha values per block and BC7 sixteen: a texel just under the cutoff
    # in one can be just over it in the other. Here one is, outside its (strongly trimmed) card.
    staged = _speckled(tmp_path)
    cards, bakes, _info, calls = _bake(tmp_path, 'good', staged, monkeypatch, None)
    assert [(v.recheck_erased, v.recheck_cut) for v in bakes[MODEL].views] == [(1, 0), (0, 0)]
    # Y and its second round, then X
    assert _runs(calls) == [BOTH] * 3
    assert _cut(tmp_path / 'good' / 'rt', cards, bakes) == {'Y': 0, 'X': 0}


def test_texels_the_compressor_brings_back_are_erased(tmp_path, monkeypatch):
    staged = _speckled(tmp_path)
    cards, bakes, _info, calls = _bake(tmp_path, 'lift', staged, monkeypatch, 24)
    views = bakes[MODEL].views
    assert sum(v.recheck_erased for v in views) > 0 and all(v.recheck_cut == 0 for v in views)
    # The textures were compressed again (both formats, one run each per round) ...
    assert _runs(calls)[0] == BOTH and len(calls) in (6, 8, 10, 12)
    # ... and in the files as written, no card edge cuts through an opaque texel.
    assert _cut(tmp_path / 'lift' / 'rt', cards, bakes) == {'Y': 0, 'X': 0}
    # The cards themselves are the ones a faithful compressor gets.
    good = _bake(tmp_path, 'good', staged, monkeypatch, None)[0]
    assert cards == good
    report = _recheck_report(bakes, None)
    totals = _recheck_totals(bakes, None)
    assert totals['texels_erased'] == sum(v.recheck_erased for v in views) and totals['message'] == report
    assert totals['textures_compressed_again'] >= 1 and totals['texels_still_cut'] == 0
    assert 'erased' in report and 'compressed again' in report and 'still cut' not in report

    # Without the check those texels are in the file: this is what it is for.
    monkeypatch.setattr('fo4grasslod.pipeline.BC7_CHECK_ROUNDS', 0)
    cards0, bakes0, _info, calls0 = _bake(tmp_path, 'unchecked', staged, monkeypatch, 24)
    assert _runs(calls0) == [BOTH] * 2
    left = _cut(tmp_path / 'unchecked' / 'rt', cards0, bakes0)
    assert sum(left.values()) > 0
    assert [v.recheck_cut for v in bakes0[MODEL].views] == [left['Y'], left['X']]


def test_a_compressor_that_cannot_be_satisfied_ends_the_check(tmp_path, monkeypatch):
    staged = _speckled(tmp_path)
    _cards, bakes, _info, calls = _bake(tmp_path, 'bad', staged, monkeypatch, 0)  # every texel opaque
    views = bakes[MODEL].views
    assert all(v.recheck_cut > 0 for v in views)
    assert calls.count('BC7_UNORM') == 2 * (1 + cardfit.BC7_CHECK_ROUNDS)  # per view
    assert 'still cut by a card edge' in _recheck_report(bakes, None)


def test_the_atlas_is_checked_too(tmp_path, monkeypatch):
    staged = _speckled(tmp_path)
    cards, bakes, info, _calls = _bake(tmp_path, 'atlas', staged, monkeypatch, 24, build_atlas=True)
    assert info['built']
    # The models' textures were fixed when they were baked; the atlas holds the same blocks.
    assert sum(v.recheck_erased for v in bakes[MODEL].views) > 0
    assert (info['recheck_erased'], info['recheck_cut']) == (0, 0)
    totals = _recheck_totals(bakes, info)
    assert totals['atlas_checked'] and totals['texels_erased'] > 0 and totals['atlas_texels_erased'] == 0
    assert '2 textures and the atlas read back' in totals['message']
    alpha = compressed_alpha(atlas.resource_file(tmp_path / 'atlas' / 'rt', ATLAS_TEXTURE))
    polygons = [p for ps in atlas.card_polygons(MODEL, cards[MODEL]).values() for p in ps]
    assert not cardfit.cut_texels(alpha, polygons, 128).any()

    # An atlas compressed differently from the models' textures is fixed as well.
    from fo4grasslod import dds

    real = dds.CompressedLevel
    seen = []

    class FirstTimeSpoiled(real):
        def __init__(self, path):
            super().__init__(path)
            self.spoiled = not seen
            seen.append(1)

        def alpha(self, x, y, w, h):
            a = super().alpha(x, y, w, h)
            if self.spoiled:
                a = a.copy()
                # a grid of opaque texels (on the atlas's grid): some lie outside the cards
                a[(-y) % 8 :: 8, (-x) % 8 :: 8] = 255
            return a

    monkeypatch.setattr(dds, 'CompressedLevel', FirstTimeSpoiled)
    _cards, _bakes, info, _calls = _bake(tmp_path, 'atlas2', staged, monkeypatch, 24, build_atlas=True)
    assert info['recheck_erased'] > 0 and info['recheck_cut'] == 0 and len(seen) == 2


def test_banded_decode_equals_the_whole(tmp_path, monkeypatch):
    exe, _log = bc7_standin.install(tmp_path, monkeypatch)
    texconv.configure(str(exe))
    try:
        from fo4grasslod.dds import write_dxt5_mipped

        rgba = np.random.default_rng(3).integers(0, 256, (64, 32, 4), dtype=np.uint8)
        write_dxt5_mipped(tmp_path / 't.dds', rgba, threshold=128)
    finally:
        texconv.configure(None)
    whole = compressed_alpha(tmp_path / 't.dds')
    assert whole.shape == (64, 32) and np.abs(whole.astype(int) - rgba[..., 3]).max() <= 12
    for rows in (4, 16, 30):
        assert np.array_equal(compressed_alpha(tmp_path / 't.dds', band_rows=rows), whole)


def test_a_full_build_reports_the_check(tmp_path, monkeypatch):
    import json

    from test_live_panels import _full_build

    built_in, _ = _full_build(tmp_path / 'plain', monkeypatch)
    assert built_in.bc7_check is None  # built-in compression: nothing to check
    assert json.loads((tmp_path / 'plain' / 'out' / 'build_summary.json').read_text())['bc7_check'] is None

    exe, _log = bc7_standin.install(tmp_path, monkeypatch)
    texconv.configure(str(exe))
    try:
        summary, _ = _full_build(tmp_path / 'tc', monkeypatch, visual=plain(build_atlas=True))
    finally:
        texconv.configure(None)
    saved = json.loads((tmp_path / 'tc' / 'out' / 'build_summary.json').read_text())['bc7_check']
    assert saved == summary.bc7_check
    assert saved['textures_checked'] == 1 and saved['atlas_checked'] and saved['atlas_texels_still_cut'] == 0
    assert saved['message'].startswith('BC7 check: 1 textures and the atlas read back')


def test_the_atlas_check_beside_the_normal_map(tmp_path, monkeypatch):
    """The atlas's BC7 check runs while its normal map is compressed, and erases texels
    only after the normal map was made from them: the normal map is that of a check that finds
    nothing, and the colour is fixed as before."""
    from fo4grasslod import dds

    SHARED_NORMAL_TEXTURE = ATLAS_TEXTURE[:-4] + '_n.dds'

    staged = _speckled(tmp_path)
    look = dict(build_atlas=True, normal_map='detail', normal_map_strength=100.0)
    _c, _b, info, _calls = _bake(tmp_path, 'clean', staged, monkeypatch, 24, **look)
    assert info['built'] and info['recheck_erased'] == 0
    clean = atlas.resource_file(tmp_path / 'clean' / 'rt', SHARED_NORMAL_TEXTURE).read_bytes()
    assert len(clean) > 1000  # the atlas's own normal map, not the shared 4 x 4 one

    real = dds.CompressedLevel
    seen = []

    class FirstTimeSpoiled(real):
        def __init__(self, path):
            super().__init__(path)
            self.spoiled = not seen
            seen.append(1)

        def alpha(self, x, y, w, h):
            a = super().alpha(x, y, w, h)
            if self.spoiled:
                a = a.copy()
                a[(-y) % 8 :: 8, (-x) % 8 :: 8] = 255
            return a

    monkeypatch.setattr(dds, 'CompressedLevel', FirstTimeSpoiled)
    _c, _b, info, _calls = _bake(tmp_path, 'spoiled', staged, monkeypatch, 24, **look)
    assert info['recheck_erased'] > 0 and len(seen) == 2
    assert atlas.resource_file(tmp_path / 'spoiled' / 'rt', SHARED_NORMAL_TEXTURE).read_bytes() == clean


# ----------------------------------------------------------------------- the atlas compressed again
def _old_parts(plan, tiles):
    """atlas._parts as it was: every card's extent compared with every piece, one by one."""
    out, cards = [], []
    for t in tiles:
        h, width = t.rgba.shape[:2]
        w = width // max(1, int(t.tiles))
        for first, n, x, y in plan.pieces[t.texture]:
            own = []
            for slot, poly in t.slots:
                if first <= slot * w < first + n:
                    q = np.asarray(poly, np.float64).reshape(-1, 2) * (w, h)
                    own.append(((q[:, 0] + slot * w - first) / n, q[:, 1] / h))
                    cards.append((len(out), q + (x + slot * w - first, y)))
            out.append([t, first, n, x, y, [np.stack(o, axis=1) for o in own], None])
    for k, part in enumerate(out):
        t, _first, n, x, y = part[:5]
        h = t.rgba.shape[0]
        over = np.zeros((h, n), bool)
        for owner, q in cards:
            if owner == k or q[:, 0].max() < x or q[:, 0].min() > x + n or q[:, 1].max() < y or q[:, 1].min() > y + h:
                continue
            over |= atlas._covered(q, x, y, n, h)
        part[6] = over if over.any() else None
    return [tuple(p) for p in out]


def _old_recheck(path, plan, tiles, threshold):
    """The atlas's BC7 check as it was: every round composes and compresses the whole atlas."""
    from fo4grasslod import dds

    checked = [p for p in _old_parts(plan, tiles) if p[5] or p[6] is not None]
    erased = 0
    for done in range(cardfit.BC7_CHECK_ROUNDS + 1):
        level = dds.CompressedLevel(path)
        cuts = []
        for t, _first, n, x, y, own, over in checked:
            alpha = level.alpha(x, y, n, t.rgba.shape[0])
            cut = cardfit.cut_texels(alpha, own, threshold) if own else np.zeros(alpha.shape, bool)
            if over is not None:
                cut |= over & (alpha >= threshold)
            cuts.append(cut)
        found = sum(int(c.sum()) for c in cuts)
        if not found:
            return erased, 0
        for (t, first, n, *_rest), cut in zip(checked, cuts):
            if cut.any():
                t.rgba[:, first : first + n][cut] = 0
        if done == cardfit.BC7_CHECK_ROUNDS:
            return erased, found
        erased += found
        dds.write_dxt5_levels(
            path, atlas.compose_levels(plan, tiles, threshold, specular=False)[0], threshold=threshold
        )
    return erased, 0


def _textures(speckled):
    """Six textures of two 32 x 32 tiles, each tile a hard-edged tuft with a card around it, the
    cards reaching past the tiles; the ``speckled`` ones have faint texels outside their cards."""
    tiles = []
    for name in 'abcdef':
        rgba = np.zeros((32, 64, 4), np.uint8)
        rgba[..., :3] = (60, 140, 50)
        slots = []
        for s in range(2):
            rgba[2:18, s * 32 + 10 : s * 32 + 22, 3] = 255
            slots.append((s, ((-0.15, 0.6), (1.15, 0.6), (0.5, -0.9))))
        if name in speckled:
            for y, x in ((1, 2), (2, 40), (4, 61), (24, 20)):
                rgba[y, x] = (60, 140, 50, 70)
        spec = np.zeros((32, 64, 3), np.uint8)
        tiles.append(atlas.AtlasTile(f'textures\\grass\\{name}.dds', rgba, spec, [], tiles=2, slots=tuple(slots)))
    return tiles


def _written_atlas(folder, tiles, threshold=128):
    plan = atlas.plan_atlas(tiles, threshold)
    levels = atlas.compose_levels(plan, tiles, threshold, specular=False)[0]
    path = folder / 'atlas.dds'
    from fo4grasslod.dds import write_dxt5_levels

    write_dxt5_levels(path, levels, threshold=threshold)
    return plan, levels, path


@pytest.mark.parametrize('lift', [24, 0])
@pytest.mark.parametrize('mode', ['on', 'check', 'off'])
def test_the_atlas_compressed_again_is_the_whole_atlas_compressed_again(tmp_path, monkeypatch, mode, lift):
    """Only the textures erased in go to texconv again (the rest of the atlas keeps the file's
    blocks), and a round checks again only what can have changed: the same texels erased and the
    same file as composing and compressing the whole atlas every round. Lift 0: a compressor that
    cannot be satisfied, so every round finds the same texels."""
    import copy

    from fo4grasslod import dds, rust

    exe, _log = bc7_standin.install(tmp_path, monkeypatch, lift)
    texconv.configure(str(exe))
    rust.configure(mode)
    try:
        tiles = _textures('c' if lift else 'abcdef')
        plan, levels, path = _written_atlas(tmp_path, tiles)
        before = copy.deepcopy(tiles)
        assert [p[:5] for p in atlas._parts(plan, tiles)] == [p[:5] for p in _old_parts(plan, tiles)]
        for a, b in zip(atlas._parts(plan, tiles), _old_parts(plan, tiles)):
            assert (a[6] is None) == (b[6] is None) and (a[6] is None or np.array_equal(a[6], b[6]))
        old = tmp_path / 'old'
        old.mkdir()
        (old / 'atlas.dds').write_bytes(path.read_bytes())
        expected = _old_recheck(old / 'atlas.dds', plan, before, 128)

        given = []
        real = dds._texconv.encode_textures

        def counted(textures, fmt):
            given.append(sum(lv.shape[0] * lv.shape[1] for levels_ in textures for lv in levels_))
            return real(textures, fmt)

        monkeypatch.setattr(dds._texconv, 'encode_textures', counted)
        rust.parity_reset()
        got = atlas._recheck_atlas(path, plan, tiles, 128, levels)
        parts = rust.parity()
    finally:
        texconv.configure(None)
        rust.configure(rust.DEFAULT_MODE)
        rust.parity_reset()
    assert got == expected and got[0] > 0
    assert (got[1] > 0) == (lift == 0)
    assert path.read_bytes() == (old / 'atlas.dds').read_bytes()
    for t, b in zip(tiles, before):
        assert np.array_equal(t.rgba, b.rgba)
    fresh = atlas.compose_levels(plan, tiles, 128, specular=False)[0]
    assert len(levels) == len(fresh) and all(np.array_equal(a, b) for a, b in zip(levels, fresh))
    tally = parts.get(dds.REUSE_PART)
    if mode == 'off':
        assert tally is None
    elif mode == 'check':
        assert tally['same'] == tally['calls'] > 0 and not tally['different']
    else:
        assert tally['used'] == tally['calls'] > 0
        if lift:
            # (one texture of six erased in: texconv was given its blocks, the levels past the
            # assembled ones and a few samples, far less than the atlas)
            assert len(given) == 1 and given[0] < plan.width * plan.height / 3
