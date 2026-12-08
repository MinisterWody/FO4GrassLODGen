"""The release documents: PATCH_NOTES and VALIDATION in Documents hold the public releases from
0.3 on, newest first; the test builds' entries are in Documents/history, 0.2.9.40 to 0.2.9.93 with
no gaps (and the ones before 0.2.9.40 in a file of their own)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import fo4grasslod

DOCS = Path(__file__).resolve().parents[2] / 'Documents'
# the public releases, oldest first; the newest is fo4grasslod.__version__
RELEASES = ('0.3', '0.3.1', '0.3.2', '0.3.3', '0.3.4', '0.3.5', '0.3.6')
TEST_BUILDS = (40, 93)  # 0.2.9.40 to 0.2.9.93, in history/

pytestmark = pytest.mark.skipif(not (DOCS / 'PATCH_NOTES.md').is_file(), reason='no Documents folder here')


def _entries(path: Path, title: str) -> list[str]:
    return re.findall(rf'^# {title} — (\d+(?:\.\d+)+)$', path.read_text(encoding='utf-8'), re.M)


@pytest.mark.parametrize(('name', 'title'), [('PATCH_NOTES', 'Patch Notes'), ('VALIDATION', 'Validation')])
def test_every_release_has_its_entry(name, title):
    assert RELEASES[-1] == fo4grasslod.__version__
    assert _entries(DOCS / f'{name}.md', title) == list(reversed(RELEASES))
    first, last = TEST_BUILDS
    builds = _entries(DOCS / 'history' / f'{name}_0.2.9.{first}_TO_0.2.9.{last}.md', title)
    assert builds == [f'0.2.9.{n}' for n in range(last, first - 1, -1)]
    older = _entries(DOCS / 'history' / f'{name}_TO_0.2.9.{first - 1}.md', title)
    assert older[0] == f'0.2.9.{first - 1}' and not set(older) & set(builds)


def test_the_version_is_the_same_everywhere():
    version = fo4grasslod.__version__
    project = tomllib.loads((DOCS.parent / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    assert project['version'] == version
    assert (DOCS / 'README.md').read_text(encoding='utf-8').splitlines()[0] == f'# FO4GrassLODGen {version}'
    assert (DOCS / 'PATCH_NOTES.md').read_text(encoding='utf-8').splitlines()[0] == f'# Patch Notes — {version}'


def test_batch_files_have_windows_line_endings():
    """cmd.exe can miss a ``call :label`` in a batch file with Unix line endings."""
    for name in ('START.bat', 'RUN_CLI.bat'):
        data = (DOCS.parent / name).read_bytes()
        assert data.count(b'\n') == data.count(b'\r\n') > 0, name
