"""The GPU renderer: the same renders as the CPU but for rounding in a
rare pixel, a CPU fallback, and the setting. The GPU tests need the wgpu package and an adapter
(a software one is enough: llvmpipe/lavapipe); they are skipped without."""

from __future__ import annotations

import numpy as np
import pytest

from fo4grasslod import ao, billboard, gpu_render, pipeline
from fo4grasslod.pipeline import bake_runtime_textures
from fo4grasslod.visual import VisualSettings

from test_pipeline_bake import MODEL, _stage, small_view_raster  # noqa: F401  (autouse fixture)
from PIL import Image

GPU, WHY = gpu_render.available()
needs_gpu = pytest.mark.skipif(not GPU, reason=f'no GPU: {WHY}')


def _maps(render, staged, root, size, view, turn=0.0):
    from fo4grasslod.variants import rotate_mesh

    mesh = staged.meshes[MODEL]
    mat = pipeline._material_for_mesh(mesh, staged)
    occ = ao.occluder(mesh, mat, root)
    if turn:
        mesh, occ = rotate_mesh(mesh, turn), ao.TurnedOccluder(occ, turn)
    extra = {}
    d, n, s, axis = render(mesh, mat, root, size, view_axis=view, occluder=occ, extra=extra)
    return d, n, s, extra['ao'], axis


@needs_gpu
@pytest.mark.parametrize('view,turn', [('Y', 0.0), ('X', 0.0), ('Y', 67.5)])
def test_gpu_renders_what_the_cpu_renders(tmp_path, view, turn):
    staged = _stage(tmp_path / 'stage')
    root = tmp_path / 'stage'
    cpu = _maps(billboard.rasterize_material_maps, staged, root, 512, view, turn)
    gpu = _maps(gpu_render.rasterize_material_maps, staged, root, 512, view, turn)
    assert cpu[4] == gpu[4] == view
    for a, b in zip(cpu[:4], gpu[:4]):
        assert a.shape == b.shape and a.dtype == b.dtype == np.uint8
    covered_cpu, covered_gpu = cpu[0][..., 3] > 0, gpu[0][..., 3] > 0
    assert covered_cpu.sum() > 5000
    # The CPU's coverage test and barycentrics in the shader: the same pixels (the last bit of
    # float rounding aside), and values a step apart in a rare pixel.
    assert (covered_cpu != covered_gpu).sum() <= 0.0002 * covered_cpu.sum()
    both = covered_cpu & covered_gpu
    for a, b in zip(cpu[:4], gpu[:4]):
        d = np.abs(a[both].astype(int) - b[both].astype(int))
        differ = (d.max(axis=-1) if d.ndim == 2 else d) > 1
        assert differ.mean() < 0.0005
    # where nothing is drawn: the CPU's defaults
    empty = ~covered_gpu
    assert (gpu[0][empty] == 0).all() and (gpu[1][empty] == (128, 128, 255)).all()
    assert (gpu[2][empty] == 0).all() and (gpu[3][empty] == 255).all()


@needs_gpu
def test_a_build_on_the_gpu(tmp_path):
    staged = _stage(tmp_path / 'stage')
    info = {}
    _, bakes = bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'g', workers=1, quality='high', renderer='gpu', worker_info=info
    )
    assert info['renderer']['used'] == 'gpu' and info['renderer']['device']
    check = info['renderer']['check']  # one view compared with the CPU's
    assert check['model'] == MODEL and check['view'] == 'Y' and check['pixels'] > 0, check
    assert check['coverage'] <= 0.0002 * check['pixels'] and check['colour'][1] <= 1
    _, plain = bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'c', workers=1, quality='high')
    # the same views and canvases
    shape = lambda b: [(v.view, v.canvas_width, v.canvas_height) for v in b.views]  # noqa: E731
    assert shape(bakes[MODEL]) == shape(plain[MODEL])
    names = lambda r: sorted(p.relative_to(r).as_posix() for p in r.rglob('*.dds'))  # noqa: E731
    assert names(tmp_path / 'g') == names(tmp_path / 'c') != []


def test_without_a_gpu_the_build_renders_on_the_cpu(tmp_path, monkeypatch):
    staged = _stage(tmp_path / 'stage')
    monkeypatch.setattr(gpu_render, 'available', lambda: (False, 'no GPU here'))
    info = {}
    bake_runtime_textures(
        staged, tmp_path / 'stage', tmp_path / 'g', workers=1, quality='high', renderer='gpu', worker_info=info
    )
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'c', workers=1, quality='high')
    assert info['renderer'] == {'requested': 'gpu', 'used': 'cpu', 'device': '', 'reason': 'no GPU here'}
    files = lambda r: {p.relative_to(r).as_posix(): p.read_bytes() for p in sorted(r.rglob('*.dds'))}  # noqa: E731
    assert files(tmp_path / 'g') == files(tmp_path / 'c')


def test_a_gpu_that_fails_mid_build_hands_its_renders_to_the_cpu(tmp_path, monkeypatch, capsys):
    staged = _stage(tmp_path / 'stage')
    monkeypatch.setattr(gpu_render, 'available', lambda: (True, 'a test GPU'))
    monkeypatch.setattr(pipeline, '_GPU_FAILED', [])

    def broken(*_a, **_k):
        raise RuntimeError('device lost')

    monkeypatch.setattr(gpu_render, 'rasterize_material_maps', broken)
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'g', workers=1, quality='high', renderer='gpu')
    bake_runtime_textures(staged, tmp_path / 'stage', tmp_path / 'c', workers=1, quality='high')
    files = lambda r: {p.relative_to(r).as_posix(): p.read_bytes() for p in sorted(r.rglob('*.dds'))}  # noqa: E731
    assert files(tmp_path / 'g') == files(tmp_path / 'c')
    assert 'GPU render failed (RuntimeError: device lost)' in capsys.readouterr().out


def test_gpu_is_the_default_and_the_setting_reaches_the_cli(tmp_path, monkeypatch):
    import webui

    from fo4grasslod import cli

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')
    monkeypatch.setattr(webui, 'OUTPUT_DIR', tmp_path / 'Output')
    base = {'fo4edit': str(fo4), 'gids': '', 'generate_gid': True}
    for payload, want in (({}, 'gpu'), ({'renderer': 'gpu'}, 'gpu'), ({'renderer': 'CPU'}, 'cpu')):
        cmd, _ = webui._validate_payload({**base, **payload})
        assert cmd.count('--renderer') == 1 and cmd[cmd.index('--renderer') + 1] == want
    assert webui._renderer({}) == 'gpu' and webui._renderer({'renderer': 'nonsense'}) == 'gpu'
    assert webui._renderer({'renderer': 'cpu'}) == 'cpu'
    with pytest.raises(SystemExit):
        cli.main(['--renderer', 'nope'])
    # the CLI without --renderer: the GPU
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(*a, **k):
        seen.update(k)
        raise Stop

    import fo4grasslod.pipeline as P

    monkeypatch.setattr(cli, 'run_full_build', fake_build, raising=False)
    monkeypatch.setattr(P, 'run_full_build', fake_build)
    for argv, want in (([], 'gpu'), (['--renderer', 'cpu'], 'cpu')):
        seen.clear()
        with pytest.raises((Stop, SystemExit)):
            cli.main(['--fo4edit', str(fo4), '--generate-gid', '--output', str(tmp_path / 'o'), *argv])
        assert seen.get('renderer') == want
    with pytest.raises(ValueError):
        bake_runtime_textures(_stage(tmp_path / 's'), tmp_path / 's', tmp_path / 'x', workers=1, renderer='tpu')
    assert VisualSettings()  # (the renderer is not a look setting)


@needs_gpu
def test_the_gpu_check_line(tmp_path):
    staged = _stage(tmp_path / 'stage')
    root = tmp_path / 'stage'
    mesh = staged.meshes[MODEL]
    mat = pipeline._material_for_mesh(mesh, staged)
    found = gpu_render.self_check(mesh, mat, root, 512, 'Y', ao.occluder(mesh, mat, root))
    assert {'size', 'pixels', 'coverage', 'colour', 'normal', 'specular', 'ao', 'seconds'} <= set(found)
    assert found['size'] == 512 and found['pixels'] > 5000
    text = gpu_render.check_text({'model': MODEL, 'view': 'Y', **found})
    assert text.startswith(
        f"GPU check (synthetictuft01.nif Y, 512 px): {found['coverage']} of {found['pixels']:,} pixels"
    )
    assert 'colour ' in text and 'ao ' in text
    assert gpu_render.check_text({'error': 'RuntimeError: no'}) == 'GPU check: could not run (RuntimeError: no)'


@needs_gpu
def test_division_is_rounded_as_numpys_even_where_the_gpu_divides_less_exactly():
    """div(): the GPU's quotient pushed 3 ulps off still comes back as numpy's."""
    import wgpu

    common = gpu_render._COMMON
    fns = common[common.index('fn mul(') : common.index('// w0 * a + w1 * b + w2 * c')]
    fns = fns.replace('let q0 = a / b;', 'let q0 = bitcast<f32>(bitcast<u32>(a / b) + P.off);')
    code = (
        'struct Params { zero: f32, off: u32, pad: vec2f, pad2: vec4f };\n'
        '@group(0) @binding(2) var<uniform> P: Params;\n'
        '@group(0) @binding(0) var<storage, read> A: array<f32>;\n'
        '@group(0) @binding(1) var<storage, read_write> O: array<f32>;\n'
        + fns
        + '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {\n'
        '  if (g.x < arrayLength(&O)) { O[g.x] = div(A[2u * g.x], A[2u * g.x + 1u]); }\n}\n'
    )
    gpu = gpu_render._Gpu.get()
    dev = gpu.device
    rng = np.random.default_rng(7)
    n = 1 << 14
    pairs = np.stack(
        [
            rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4, n),
            rng.standard_normal(n) * 10.0 ** rng.integers(-3, 7, n),
        ],
        axis=1,
    ).astype(np.float32)
    want = pairs[:, 0] / pairs[:, 1]
    pipe = dev.create_compute_pipeline(
        layout='auto', compute={'module': dev.create_shader_module(code=code), 'entry_point': 'main'}
    )
    inputs = dev.create_buffer_with_data(data=pairs.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    out = dev.create_buffer(size=4 * n, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    for off in (0, 1, 2, 3, -1, -2, -3):
        params = np.zeros(8, np.uint32)
        params[1] = off & 0xFFFFFFFF
        uniform = dev.create_buffer_with_data(data=params.tobytes(), usage=wgpu.BufferUsage.UNIFORM)
        bind = dev.create_bind_group(
            layout=pipe.get_bind_group_layout(0),
            entries=[
                {'binding': 0, 'resource': {'buffer': inputs}},
                {'binding': 1, 'resource': {'buffer': out}},
                {'binding': 2, 'resource': {'buffer': uniform}},
            ],
        )
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups(n // 64)
        cp.end()
        with gpu.lock:
            dev.queue.submit([enc.finish()])
            got = np.frombuffer(dev.queue.read_buffer(out), np.float32)
        assert (got == want).all(), (off, int((got != want).sum()))


def test_the_gpu_unpack_reads_each_plane_whole():
    # the layout the shade shader writes: RGBA words, then packed normal RGB,
    # packed specular RGB and occlusion bytes, each starting on a word
    from fo4grasslod import gpu_render

    rng = np.random.default_rng(4)
    for size in (37, 64):
        total = size * size
        d = rng.integers(0, 256, (size, size, 4), dtype=np.uint8)
        n = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        s = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        a = rng.integers(0, 256, (size, size), dtype=np.uint8)
        rgb = 4 * ((3 * total + 3) // 4)
        raw = np.zeros(4 * gpu_render._out_words(size), np.uint8)
        raw[: 4 * total] = d.ravel()
        raw[4 * total : 4 * total + 3 * total] = n.ravel()
        raw[4 * total + rgb : 4 * total + rgb + 3 * total] = s.ravel()
        raw[4 * total + 2 * rgb : 4 * total + 2 * rgb + total] = a.ravel()
        extra = {}
        got = gpu_render._unpack(raw, size, True, extra)
        for x, want in zip(got, (d, n, s)):
            assert np.array_equal(x, want) and x.flags.c_contiguous and x.flags.writeable
        assert np.array_equal(extra['ao'], a)


def _texture(path, seed=1):
    rgba = np.random.default_rng(seed).integers(0, 256, (16, 24, 4), dtype=np.uint8)
    Image.fromarray(rgba, 'RGBA').save(path, format='DDS')  # (uncompressed)
    return rgba


def test_gpu_textures_are_kept_by_size_newest_last(tmp_path, monkeypatch):
    # the GPU keeps source textures up to _TEXTURE_BYTES, least recently used out
    from fo4grasslod import gpu_render

    ok, why = gpu_render.available()
    if not ok:
        import pytest

        pytest.skip(f'no GPU: {why}')
    gpu = gpu_render._Gpu.get()
    gpu._textures.clear()
    monkeypatch.setattr(gpu_render, '_TEXTURE_BYTES', 3 * 16 * 24 * 4)
    paths = []
    for i in range(4):
        p = tmp_path / f't{i}.dds'
        _texture(p, i)
        paths.append(p)
    billboard._cached_texture.cache_clear()
    a = gpu.texture(paths[0], 'RGBA')
    gpu.texture(paths[1], 'RGBA')
    gpu.texture(paths[2], 'RGBA')
    assert gpu.texture(paths[0], 'RGBA') is a  # a hit, now the newest
    gpu.texture(paths[3], 'RGBA')  # pushes out t1, the least recently used
    held = [k[0][0] for k in gpu._textures]
    assert held == [str(paths[2]), str(paths[0]), str(paths[3])]
    assert (a.width, a.height) == (24, 16)
    gpu._textures.clear()


def test_the_gpu_reads_rgb_maps_as_rgbx_and_reports_its_set_up(tmp_path, monkeypatch):
    from fo4grasslod import gpu_render

    ok, why = gpu_render.available()
    if not ok:
        pytest.skip(f'no GPU: {why}')
    gpu = gpu_render._Gpu.get()
    gpu._textures.clear()
    rgba = np.random.default_rng(6).integers(0, 256, (16, 24, 4), dtype=np.uint8)
    path = tmp_path / 'n.dds'
    Image.fromarray(rgba, 'RGBA').save(path, format='DDS')  # (uncompressed)
    modes = []
    real = gpu_render._load_texture

    def spy(p, mode):
        modes.append(mode)
        return real(p, mode)

    monkeypatch.setattr(gpu_render, '_load_texture', spy)
    billboard._cached_texture.cache_clear()
    loads = gpu.loads
    gpu.texture(path, 'RGB')
    gpu.texture(path, 'RGB')  # kept: not read again
    gpu.texture(path, 'RGBA')
    assert modes == ['RGBX', 'RGBA'] and gpu.loads == loads + 2
    gpu._textures.clear()
    billboard._cached_texture.cache_clear()


def test_a_gpu_render_reports_its_parts(tmp_path):
    from fo4grasslod import gpu_render

    ok, why = gpu_render.available()
    if not ok:
        pytest.skip(f'no GPU: {why}')
    from test_pipeline_bake import _stage
    from test_gpu_render import MODEL

    staged = _stage(tmp_path / 'stage')
    mesh = staged.meshes[MODEL]
    mat = staged.resolved_materials[mesh.material_path.lower()] if hasattr(staged, 'resolved_materials') else None
    if mat is None:
        pytest.skip('no material')
    extra = {}
    gpu_render.rasterize_material_maps(mesh, mat, tmp_path / 'stage', 128, 'Y', None, extra)
    parts = extra['raster_parts']
    # and the set-up's parts, and the textures read
    assert set(parts) == {
        'gpu_setup',
        'gpu_setup_textures',
        'gpu_setup_tables',
        'gpu_setup_buffers',
        'gpu_texture_loads_count',
        'gpu_wait',
        'gpu_unpack',
    } and all(v >= 0 for v in parts.values())
    assert parts['gpu_setup'] >= parts['gpu_setup_textures'] and parts['gpu_texture_loads_count'] <= 3
