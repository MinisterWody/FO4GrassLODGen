from __future__ import annotations
import os
from pathlib import Path
from .gid import CellRef, CELL_SIZE
from .naming import cells_folder, proxy_archive_path


def options_name(plugin: str = 'Fallout4', worldspace: str = 'Commonwealth') -> str:
    """The extra options file xLODGen reads for a worldspace from its Edit Scripts folder: named
    after the plugin that defines the worldspace (without extension) and its editor ID (xEdit,
    wbLOD.pas wbLODExtraOptionsFileName)."""
    return f'FO4LODGen_{plugin}_{worldspace}_Options.txt'


# The Commonwealth's (the worldspace built by default)
OPTIONS_NAME = options_name()
# Light wrap: xLODGen writes its own shader for object LOD and copies only the backlight
# power over from ours, so the subsurface rolloff (the wrap) was lost. Models whose path contains a
# PassThruMeshMask keep their own shader. Every proxy of a worldspace lives under its folder
# (naming.cells_folder) and nothing else does; this is the Commonwealth's.
PASSTHRU_MASK = 'fo4grasslod\\commonwealth\\cells\\'


def _f(v: float) -> str:
    return format(v, '.9g')


def ref_row(refid: int, c: CellRef, model: str, model8: str = '') -> str:
    """A cell's reference: its proxy in the LOD4 model slot, ``model8`` (if any) in the LOD8 slot
    (the model fields of LODGen's reference rows are levels 4, 8, 16 and 32)."""
    fields = [
        f'{refid:08X}',
        '00000000',
        _f((c.cell_x + 0.5) * CELL_SIZE),
        _f((c.cell_y + 0.5) * CELL_SIZE),
        '0',
        '0',
        '0',
        '0',
        '1',
        f'FO4GrassLODCell_{c.cell_x}_{c.cell_y}',
        '00000000',
        '',
        '',
        model,
        model8,
        '',
        '',
    ]
    assert len(fields) == 17
    return '\t'.join(fields)


# The options file's encoding: the ANSI code page, as xEdit reads it (TStringList.LoadFromFile
# without a BOM) and passes it on to LODGen; UTF-8 elsewhere than Windows (the tests).
OPTIONS_ENCODING = 'mbcs' if os.name == 'nt' else 'utf-8'


def write_options(
    path: str | Path, build_ba2: str | Path, cells: list[CellRef], *, passthru: bool = False, lod8: dict | None = None
):
    """``passthru``: also tell xLODGen to keep the proxies' own shader (PassThruMeshMask). ``lod8``:
    {cell (x, y): its LOD8 model} for the cells that have one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'Resource={Path(build_ba2).resolve()}']
    if passthru:
        lines.append(f'PassThruMeshMask={cells_folder()}')
    rid = 0xFF000001
    for c in sorted(cells, key=lambda c: (c.cell_x, c.cell_y)):
        lines.append(ref_row(rid, c, proxy_archive_path(c), (lod8 or {}).get((c.cell_x, c.cell_y), '')))
        rid += 1
    path.write_text('\n'.join(lines) + '\n', encoding=OPTIONS_ENCODING, errors='replace')
