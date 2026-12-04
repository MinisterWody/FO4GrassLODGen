"""The release documents: every version from 0.2.9.40 on has its patch notes and validation entry
in Documents, newest first, with no gaps, and the ones before are in Documents/history. (0.2.9.63
lost the later entries when the earlier ones moved.)"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import fo4grasslod

DOCS = Path(__file__).resolve().parents[2] / 'Documents'
FIRST_KEPT = 40  # 0.2.9.40; the entries before it are in history/

pytestmark = pytest.mark.skipif(not (DOCS / 'PATCH_NOTES.md').is_file(), reason='no Documents folder here')


def _entries(path: Path, title: str) -> list[str]:
    return re.findall(rf'^# {title} — (\d+\.\d+\.\d+\.\d+)$', path.read_text(encoding='utf-8'), re.M)


@pytest.mark.parametrize(('name', 'title'), [('PATCH_NOTES', 'Patch Notes'), ('VALIDATION', 'Validation')])
def test_every_release_has_its_entry(name, title):
    version = fo4grasslod.__version__
    major, last = version.rsplit('.', 1)
    kept = _entries(DOCS / f'{name}.md', title)
    assert kept == [f'{major}.{n}' for n in range(int(last), FIRST_KEPT - 1, -1)]
    old = _entries(DOCS / 'history' / f'{name}_TO_{major}.{FIRST_KEPT - 1}.md', title)
    assert old[0] == f'{major}.{FIRST_KEPT - 1}' and not set(old) & set(kept)


def test_the_version_is_the_same_everywhere():
    version = fo4grasslod.__version__
    project = tomllib.loads((DOCS.parent / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    assert project['version'] == version
    assert (DOCS / 'README.md').read_text(encoding='utf-8').splitlines()[0] == f'# FO4GrassLODGen {version}'
    assert (DOCS / 'PATCH_NOTES.md').read_text(encoding='utf-8').splitlines()[0] == f'# Patch Notes — {version}'


def test_batch_files_have_windows_line_endings():
    """cmd.exe can miss a ``call :label`` in a batch file with Unix line endings (0.2.9.64 to
    0.2.9.67 shipped START.bat so, and its wgpu install did not run)."""
    for name in ('START.bat', 'RUN_CLI.bat'):
        data = (DOCS.parent / name).read_bytes()
        assert data.count(b'\n') == data.count(b'\r\n') > 0, name
