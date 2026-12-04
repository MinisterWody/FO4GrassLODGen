"""Best-effort discovery of the external Windows tools used by FO4GrassLODGen.

Automatic discovery deliberately selects 64-bit executables only. A saved user choice
wins whenever it still exists (a 32-bit name is upgraded to the 64-bit sibling beside
it), then explicit environment variables/PATH/App Paths, then a bounded scan of likely
modding/tool roots. It never changes or installs any tool.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

# Ordered by preference. Automatic discovery never selects the 32-bit siblings.
TOOL_NAMES = {
    'fo4edit': ('FO4Edit64.exe', 'xEdit64.exe'),
    'xlodgen': ('xLODGenx64.exe', 'FO4LODGenx64.exe'),
    'texconv': ('Texconvx64.exe',),
}
LEGACY_32_NAMES = {
    'fo4edit': ('FO4Edit.exe', 'xEdit.exe'),
    'xlodgen': ('xLODGen.exe', 'FO4LODGen.exe'),
    'texconv': ('Texconv.exe',),
}
ENV_NAMES = {
    'fo4edit': ('FO4EDIT_PATH', 'XEDIT_PATH'),
    'xlodgen': ('XLODGEN_PATH', 'FO4LODGEN_PATH'),
    'texconv': ('TEXCONV_PATH',),
}


def _valid_exe(value) -> Path | None:
    if not value:
        return None
    try:
        p = Path(str(value).strip().strip('"')).expanduser()
        return p.resolve() if p.is_file() and p.suffix.lower() == '.exe' else None
    except OSError:
        return None


def _preferred_x64(kind: str, value) -> Path | None:
    """Return a valid x64 tool path, upgrading a 32-bit sibling when possible."""
    p = _valid_exe(value)
    if p is None:
        return None
    allowed = {name.lower() for name in TOOL_NAMES[kind]}
    if p.name.lower() in allowed:
        return p
    # Old settings may contain the 32-bit executable selected by previous discovery.
    # If the corresponding x64 executable lives beside it, transparently upgrade it.
    if p.name.lower() in {name.lower() for name in LEGACY_32_NAMES[kind]}:
        for name in TOOL_NAMES[kind]:
            q = _valid_exe(p.parent / name)
            if q is not None:
                return q
    return None


def _user_choice(kind: str, value) -> Path | None:
    """A tool the user chose (saved setting): kept as long as it is an existing .exe.

    Only discovery is limited to the known 64-bit names. A saved choice may be a renamed
    or relocated build, or a 32-bit tool the user picked on purpose; a 32-bit name is
    still upgraded to the 64-bit executable when that sits beside it.
    """
    p = _valid_exe(value)
    if p is None:
        return None
    return _preferred_x64(kind, p) or p


def _remember_choice(found: dict[str, Path], kind: str, value) -> None:
    if kind not in found:
        p = _user_choice(kind, value)
        if p is not None:
            found[kind] = p


def _remember(found: dict[str, Path], kind: str, value) -> None:
    if kind in found:
        return
    p = _preferred_x64(kind, value)
    if p is not None:
        found[kind] = p


def _registry_candidates(kind: str):
    if os.name != 'nt':
        return
    try:
        import winreg
    except ImportError:
        return
    bases = (
        (winreg.HKEY_CURRENT_USER, r'Software\Microsoft\Windows\CurrentVersion\App Paths'),
        (winreg.HKEY_LOCAL_MACHINE, r'Software\Microsoft\Windows\CurrentVersion\App Paths'),
    )
    for hive, base in bases:
        for name in TOOL_NAMES[kind]:
            try:
                with winreg.OpenKey(hive, base + '\\' + name) as key:
                    yield winreg.QueryValueEx(key, None)[0]
            except OSError:
                pass


def _windows_drives() -> list[Path]:
    if os.name != 'nt':
        return []
    try:
        import ctypes

        mask = ctypes.windll.kernel32.GetLogicalDrives()
    except Exception:
        return []
    out = []
    for i in range(26):
        if mask & (1 << i):
            out.append(Path(f'{chr(65 + i)}:/'))
    return out


def _scan_roots(app_dir: Path) -> list[tuple[Path, int]]:
    """Return small, likely roots and a maximum recursion depth for each."""
    roots: list[tuple[Path, int]] = []
    seen: set[str] = set()

    def add(p: Path, depth: int) -> None:
        try:
            p = p.resolve()
        except OSError:
            return
        key = os.path.normcase(str(p))
        if key in seen or not p.is_dir():
            return
        seen.add(key)
        roots.append((p, depth))

    add(app_dir, 2)
    # Scan sibling tool folders, but never recurse from an entire drive root.
    if app_dir.parent != Path(app_dir.anchor):
        add(app_dir.parent, 3)
    for drive in _windows_drives():
        for rel, depth in (
            ('Modding', 5),
            ('Tools', 4),
            ('Modding/Tools', 4),
            ('Games/Tools', 3),
            ('MO2', 4),
            ('ModOrganizer', 4),
        ):
            add(drive / rel, depth)
    return roots


def _bounded_find(root: Path, wanted: tuple[str, ...], max_depth: int):
    """Yield matching files in deterministic preference order within each folder."""
    base_parts = len(root.parts)
    skip = {'.git', '.venv', '__pycache__', 'node_modules', 'Output', 'Runtime'}
    try:
        for current, dirs, files in os.walk(root):
            cur = Path(current)
            depth = len(cur.parts) - base_parts
            dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith('.'))
            if depth >= max_depth:
                dirs[:] = []
            lower = {f.lower(): f for f in files}
            for name in wanted:
                actual = lower.get(name.lower())
                if actual:
                    yield cur / actual
    except (OSError, PermissionError):
        return


def texconv_for_xlodgen(xlodgen_exe: str | Path | None) -> Path | None:
    """Return xLODGen's bundled 64-bit Texconv executable."""
    exe = _valid_exe(xlodgen_exe)
    if exe is None:
        return None
    return _preferred_x64('texconv', exe.parent / 'Edit Scripts' / 'Texconvx64.exe')


def _discover_kind(kind: str, app_dir: Path, found: dict[str, Path]) -> None:
    if kind in found:
        return
    for env_name in ENV_NAMES[kind]:
        _remember(found, kind, os.environ.get(env_name))
    for exe_name in TOOL_NAMES[kind]:
        _remember(found, kind, shutil.which(exe_name))
    for value in _registry_candidates(kind) or ():
        _remember(found, kind, value)
    if kind in found:
        return
    for root, depth in _scan_roots(app_dir):
        for candidate in _bounded_find(root, TOOL_NAMES[kind], depth):
            _remember(found, kind, candidate)
            if kind in found:
                return


def discover_tool_paths(app_dir: str | Path, existing: dict | None = None) -> dict[str, str]:
    app_dir = Path(app_dir).resolve()
    existing = existing if isinstance(existing, dict) else {}
    found: dict[str, Path] = {}

    # Keep every saved choice that still exists. A 32-bit name is upgraded to the x64
    # executable beside it when there is one.
    for kind in ('fo4edit', 'xlodgen'):
        _remember_choice(found, kind, existing.get(kind))

    _discover_kind('fo4edit', app_dir, found)
    _discover_kind('xlodgen', app_dir, found)

    # An explicitly selected x64 texconv wins. Otherwise prefer xLODGen's bundled
    # copy, then fall back to normal x64 discovery.
    _remember_choice(found, 'texconv', existing.get('texconv'))
    if 'texconv' not in found:
        bundled = texconv_for_xlodgen(found.get('xlodgen'))
        _remember(found, 'texconv', bundled)
    _discover_kind('texconv', app_dir, found)

    return {kind: str(path) for kind, path in found.items()}


def update_settings_file(settings_file: str | Path, app_dir: str | Path) -> dict:
    settings_file = Path(settings_file)
    try:
        data = json.loads(settings_file.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    discovered = discover_tool_paths(app_dir, data)
    for kind in ('fo4edit', 'xlodgen', 'texconv'):
        data[kind] = discovered.get(kind, '')
    if 'use_texconv' not in data:
        data['use_texconv'] = bool(data['texconv'])
    elif not data['texconv']:
        data['use_texconv'] = False
    settings_file.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Discover 64-bit FO4Edit/xLODGen/texconv tools')
    ap.add_argument('--settings', required=True)
    ap.add_argument('--app-dir', default='.')
    args = ap.parse_args(argv)
    data = update_settings_file(args.settings, args.app_dir)
    for kind in ('fo4edit', 'xlodgen', 'texconv'):
        print(f'  {kind}: {data.get(kind) or "not found"}')
    if data.get('texconv'):
        print(f'  texconv compression default: {"on" if data.get("use_texconv") else "off"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
