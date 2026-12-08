"""Output\\Runtime starts empty for every build (0.3): nothing of an earlier build or of xLODGen's
earlier output can end up beside this build's files, or in a pack."""

from __future__ import annotations

import os
from pathlib import Path

from fo4grasslod import naming, staging

from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)


def _old_runtime(root: Path) -> list[Path]:
    files = [
        root / 'meshes' / 'terrain' / 'commonwealth' / 'objects' / 'commonwealth.4.0.0.bto',
        root / 'textures' / 'terrain' / 'commonwealth' / 'objects' / 'Commonwealth.Grass.dds',
        root / 'Grass' / 'Commonwealth_x0_y0.gid',
        root / 'LODSettings' / 'Commonwealth.lod',
    ]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b'old')
    return files


def test_the_runtime_folder_is_renamed_and_removed_beside_the_build(tmp_path):
    runtime = tmp_path / 'Runtime'
    _old_runtime(runtime)
    assert staging.reset_runtime(runtime) == []
    assert runtime.is_dir() and not any(runtime.iterdir())
    staging.wait_for_removals()
    assert sorted(p.name for p in tmp_path.iterdir()) == ['Runtime']  # (the renamed copy is gone too)
    # (no folder yet: made empty)
    assert staging.reset_runtime(tmp_path / 'New') == [] and (tmp_path / 'New').is_dir()


def test_a_runtime_folder_that_cannot_be_renamed_is_emptied_in_place(tmp_path, monkeypatch):
    runtime = tmp_path / 'Runtime'
    files = _old_runtime(runtime)
    busy = files[1]

    def no_rename(self, target):
        raise PermissionError('in use')

    real_unlink = Path.unlink

    def unlink(self, missing_ok=False):
        if self == busy:
            raise PermissionError('open in another program')
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, 'rename', no_rename)
    monkeypatch.setattr(Path, 'unlink', unlink)
    assert staging.reset_runtime(runtime) == [busy]
    left = sorted(str(p.relative_to(runtime)) for p in runtime.rglob('*') if p.is_file())
    assert left == [str(busy.relative_to(runtime))]
    assert sorted(os.listdir(runtime)) == ['textures']  # (the emptied folders went)


def test_a_build_starts_with_an_empty_runtime_folder(tmp_path, monkeypatch, capsys):
    from test_worldspaces import _two_world_build

    out = tmp_path / 'out'
    old = _old_runtime(out / 'Runtime')
    # a Far Harbor file from an earlier build (the next build is the Commonwealth's only) goes too
    far = out / 'Runtime' / 'textures' / 'terrain' / 'dlc03farharbor' / 'objects' / 'DLC03FarHarbor.Grass.dds'
    far.parent.mkdir(parents=True)
    far.write_bytes(b'old')
    try:
        _two_world_build(tmp_path, monkeypatch, ('Commonwealth',), workers=1)
    finally:
        naming.use_world('Commonwealth')
    for f in old + [far]:
        assert not f.exists() or f.read_bytes() != b'old', f
    assert not (out / 'Runtime' / 'meshes').exists() and not (out / 'Runtime' / 'LODSettings').exists()
    assert (out / 'Runtime' / 'textures' / 'terrain' / 'commonwealth' / 'objects').is_dir()
    assert not [p for p in out.iterdir() if p.name.startswith('Runtime.old-')]
    assert 'could not be removed' not in capsys.readouterr().out
