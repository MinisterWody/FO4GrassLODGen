"""The billboard bake in worker processes: one task per render.

The other tests run the same tasks on a thread pool (conftest.py); these use the real,
spawned processes. What they bake must be, byte for byte, what one worker bakes.
"""

import sys

import pytest

import fo4grasslod.pipeline as pipeline
from fo4grasslod import texconv
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings

import bc7_standin
from test_pipeline_bake import MATERIAL, MODEL, TEST_RASTER, _stage, small_view_raster  # noqa: F401  (autouse fixture)

pytestmark = pytest.mark.real_processes


def _three_models(tmp_path):
    staged = _stage(tmp_path / 'stage')
    wide = _stage(tmp_path / 'stage', width_x=400.0, height=25.0).meshes[MODEL]
    deep = _stage(tmp_path / 'stage', width_x=30.0, width_y=90.0, height=60.0).meshes[MODEL]
    staged.meshes = {
        MODEL: staged.meshes[MODEL],
        r'landscape\grass\wide01.nif': wide,
        r'landscape\grass\deep01.nif': deep,
    }
    # (Auto billboard variants gives extra variants in this order)
    staged.placements = {r'landscape\grass\deep01.nif': 900, MODEL.lower(): 500, r'landscape\grass\wide01.nif': 100}
    return staged


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}


@pytest.mark.parametrize(
    'quality, look',
    [
        ('ultra', VisualSettings(billboard_variants=4.0)),
        ('high', VisualSettings(billboard_variants=3.0, card_trim='strong', build_atlas=True, normal_map='both')),
        ('medium', VisualSettings(billboard_variants=2.0, normal_map='detail')),
        ('low', VisualSettings(billboard_variants=1.0, card_trim='off')),
        # Auto billboard variants: two stages, the first variations rendered before the rest
        ('high', VisualSettings(variants_auto=True, build_atlas=True, normal_map='detail', card_trim='strong')),
    ],
)
def test_processes_bake_what_one_worker_bakes(tmp_path, quality, look):
    staged = _three_models(tmp_path)
    out = {}
    for n in (1, 2):
        events = []
        info = {}
        cards, bakes = bake_runtime_textures(
            staged,
            tmp_path / 'stage',
            tmp_path / f'w{n}' / 'rt',
            workers=n,
            quality=quality,
            visual=look,
            events=events.append,
            worker_info=info,
        )
        assert info['selection']['chosen'] == n
        out[n] = (cards, bakes, _files(tmp_path / f'w{n}'), events)
    cards, bakes, files, events = out[1]
    assert out[2][0] == cards and out[2][1] == bakes
    assert files and out[2][2] == files
    # Events: the same per model, in view order; models finish in any order.
    for model in staged.meshes:
        assert [e for e in out[2][3] if e['model'] == model] == [e for e in events if e['model'] == model]
    assert len(out[2][3]) == len(events)
    # Render sizes are decided by the caller (here the test's small raster), not in the workers.
    assert {v.raster_size for b in out[2][1].values() for v in b.views} == {TEST_RASTER}


@pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in is a Python script, not an .exe')
def test_texconv_reaches_the_worker_processes(tmp_path, monkeypatch):
    exe, log = bc7_standin.install(tmp_path, monkeypatch)
    staged = _three_models(tmp_path)
    texconv.configure(str(exe))
    try:
        out = {}
        for n in (1, 2):
            log.write_text('')
            bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / f'w{n}', workers=n, quality='high')
            out[n] = (_files(tmp_path / f'w{n}'), sorted(log.read_text().split('\n')[:-1]))
    finally:
        texconv.configure(None)
    assert out[1] == out[2]
    # One texconv run per format and view (each view is written on its own), in the
    # workers too.
    assert [c.split()[0] for c in out[2][1]] == ['BC5_UNORM'] * 6 + ['BC7_UNORM'] * 6


def test_a_model_that_fails_in_a_worker_is_left_out(tmp_path):
    staged = _three_models(tmp_path)
    bad = r'landscape\grass\broken01.nif'
    # Its normal map cannot be decoded: found out when a worker renders it, not before.
    (tmp_path / 'stage' / 'textures' / 'fake' / 'torn_n.dds').write_bytes(b'not a texture')
    staged.meshes[bad] = pipeline.replace(staged.meshes[MODEL], material_path=r'materials\fake\torn.bgsm')
    mat = staged.resolved_materials[MATERIAL]
    staged.resolved_materials[r'materials\fake\torn.bgsm'] = pipeline.replace(mat, normal=r'textures\fake\torn_n.dds')
    failed = {}
    events = []
    cards, _ = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'rt', workers=2, quality='high', failed=failed, events=events.append
    )
    assert sorted(cards) == sorted(m for m in staged.meshes if m != bad)
    assert list(failed) == [bad] and 'billboard bake failed' in failed[bad]
    assert [e['model'] for e in events if e['type'] == 'excluded'] == [bad]
    assert not [p for p in (tmp_path / 'rt').rglob('*broken01*')]
    with pytest.raises(Exception, match='torn_n|identify'):
        bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'rt2', workers=2, quality='high')


@pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in is a Python script, not an .exe')
@pytest.mark.parametrize('look', [VisualSettings(billboard_variants=2.0, card_trim='strong'), None])
def test_texture_writes_in_workers_report_their_rust_parts(tmp_path, monkeypatch, look):
    """A texture write's Rust parts (its mip chains, and the block reuse when the BC7
    check writes it again) are counted in the build's report when a worker did them; before,
    only a later render of the same worker handed them back."""
    from fo4grasslod import dds, rust

    if rust.load() is None:
        pytest.skip('the Rust library is not built here')
    exe, _log = bc7_standin.install(tmp_path, monkeypatch, 24)  # (brings texels back: rounds again)
    staged = _three_models(tmp_path)
    look = look or VisualSettings(variants_auto=True, build_atlas=True, normal_map='detail', card_trim='strong')
    files = {}
    for mode in ('check', 'on'):
        rust.configure(mode)
        rust.parity_reset()
        texconv.configure(str(exe))
        try:
            bake_runtime_textures(
                staged,
                tmp_path / 'stage',
                tmp_path / mode,
                workers=2,
                quality='high',
                visual=look,
                preview_root=tmp_path / mode / 'pv',
            )
        finally:
            texconv.configure(None)
        parts = rust.parity()
        again = parts[dds.AGAIN_PART]
        assert again['calls'] > 0 and again['same' if mode == 'check' else 'used'] == again['calls'], again
        assert parts['mip_chain']['calls'] > 0
        files[mode] = _files(tmp_path / mode)
    assert files['check'] == files['on']
    rust.configure(rust.DEFAULT_MODE)
    rust.parity_reset()
