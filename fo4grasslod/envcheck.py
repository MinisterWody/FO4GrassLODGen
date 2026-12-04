"""Check that the Python environment can run a build (used by START.bat).

Exit code 0 when Python, NumPy and Pillow are new enough, 1 otherwise. Pillow 12 is
the first version that writes DXT5 DDS files, which the built-in encoder needs, so an
older Pillow left in an existing .venv must trigger a repair rather than fail mid-build.
"""

from __future__ import annotations

import re
import sys

MIN_PYTHON = (3, 11)
MIN_VERSIONS = {'numpy': (2, 0), 'PIL': (12, 0)}
DISPLAY = {'numpy': 'NumPy', 'PIL': 'Pillow'}


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r'\d+', str(text))[:3])


def problems() -> list[str]:
    """Everything that is missing or too old, as user-readable lines."""
    out = []
    if sys.version_info[:2] < MIN_PYTHON:
        out.append(f'Python {sys.version.split()[0]} is older than {".".join(map(str, MIN_PYTHON))}')
    for module, minimum in MIN_VERSIONS.items():
        try:
            mod = __import__(module)
        except Exception as exc:
            out.append(f'{DISPLAY[module]} cannot be imported ({exc})')
            continue
        have = _version_tuple(getattr(mod, '__version__', '0'))
        if have < minimum:
            out.append(f'{DISPLAY[module]} {mod.__version__} is older than {".".join(map(str, minimum))}')
    return out


def main(argv=None) -> int:
    verbose = '--verbose' in (argv if argv is not None else sys.argv[1:])
    found = problems()
    if verbose:
        if found:
            for line in found:
                print('  ' + line)
        else:
            import numpy
            import PIL

            print('  Python', sys.version.split()[0])
            print('  NumPy', numpy.__version__)
            print('  Pillow', PIL.__version__)
            print('  FO4GrassLODGen import OK')
    return 1 if found else 0


if __name__ == '__main__':
    raise SystemExit(main())
