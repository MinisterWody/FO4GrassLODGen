"""Small, isolated post-build integration helpers for xEdit/xLODGen."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import re

from .lodgen import OPTIONS_NAME

COPY_PREFIX = 'FO4GrassLOD_Copy.'


def cleanup_xedit_artifacts(fo4edit_exe: str | Path) -> tuple[Path, ...]:
    """Remove only FO4GrassLODGen's own temporary xEdit script/protocol files."""
    exe = Path(fo4edit_exe).resolve()
    scripts = exe.parent / 'Edit Scripts'
    removed: list[Path] = []
    if not scripts.is_dir():
        return ()
    for p in scripts.glob(COPY_PREFIX + '*'):
        if not p.is_file():
            continue
        try:
            p.unlink()
            removed.append(p)
        except OSError:
            pass
    return tuple(removed)


def install_xlodgen_options(xlodgen_exe: str | Path, options_file: str | Path) -> Path:
    exe = Path(xlodgen_exe).resolve()
    src = Path(options_file).resolve()
    if not exe.is_file() or exe.suffix.lower() != '.exe':
        raise FileNotFoundError(f'xLODGen executable not found: {exe}')
    if not src.is_file():
        raise FileNotFoundError(f'xLODGen options file not found: {src}')
    scripts = exe.parent / 'Edit Scripts'
    scripts.mkdir(parents=True, exist_ok=True)
    # (the file has the name xLODGen looks for: lodgen.options_name)
    dst = scripts / src.name
    shutil.copyfile(src, dst)
    return dst


def installed_options_path(xlodgen_exe: str | Path, name: str = OPTIONS_NAME) -> Path:
    return Path(xlodgen_exe).resolve().parent / 'Edit Scripts' / name


_PASSTHRU = re.compile(r'PassThruMeshMask=fo4grasslod\\[^\\]+\\cells\\$', re.IGNORECASE)


def _is_our_options_file(path: Path) -> bool:
    """True for an options file this tool wrote: a Resource= line, perhaps our PassThruMeshMask, and
    our cell references."""
    try:
        with path.open('r', encoding='utf-8', errors='replace') as f:
            first = f.readline()
            second = f.readline()
            if _PASSTHRU.match(second.strip()):
                second = f.readline()
    except OSError:
        return False
    return first.startswith('Resource=') and (not second.strip() or '\tFO4GrassLODCell_' in second)


def remove_xlodgen_options(xlodgen_exe: str | Path) -> list[Path]:
    """Remove the grass options files this tool installed for xLODGen (one per worldspace).

    xLODGen reads a worldspace's file on every run for it, so once grass LOD is generated
    they can be removed to keep later object-LOD runs grass-free. A file that this tool did
    not write is left alone. Returns the removed paths (none when there was nothing to do).
    """
    exe = Path(xlodgen_exe).resolve()
    if not exe.is_file() or exe.suffix.lower() != '.exe':
        raise FileNotFoundError(f'xLODGen executable not found: {exe}')
    scripts = exe.parent / 'Edit Scripts'
    found = sorted(scripts.glob('FO4LODGen_*_Options.txt')) if scripts.is_dir() else []
    ours = [p for p in found if p.is_file() and _is_our_options_file(p)]
    if not ours and installed_options_path(exe).is_file():
        dst = installed_options_path(exe)
        raise ValueError(f'{dst.name} in Edit Scripts was not written by FO4GrassLODGen; it was left in place.')
    for p in ours:
        p.unlink()
    return ours


def xlodgen_command(xlodgen_exe: str | Path, runtime_root: str | Path) -> list[str]:
    exe = Path(xlodgen_exe).resolve()
    runtime = Path(runtime_root).resolve()
    return [str(exe), '-lodgen', '-FO4', f'-o:{runtime}']


def launch_xlodgen(xlodgen_exe: str | Path, runtime_root: str | Path) -> subprocess.Popen:
    exe = Path(xlodgen_exe).resolve()
    if not exe.is_file() or exe.suffix.lower() != '.exe':
        raise FileNotFoundError(f'xLODGen executable not found: {exe}')
    runtime = Path(runtime_root).resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    cmd = xlodgen_command(exe, runtime)
    flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) if os.name == 'nt' else 0
    return subprocess.Popen(
        cmd,
        cwd=exe.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=flags,
    )
