"""Fallout 4's Data folder, load order and resource archives, found the way xEdit finds them
.

Each step follows xEdit's own code (TES5Edit, MPL 2.0; written here from what it does, not
translated line for line):

- **Data folder** (``TwbGameContextSettings.FindDataPath``): the first folder that has
  ``Fallout4.exe`` and ``Data`` going up from xEdit's own folder, else the Steam library that
  has app 377160 (``wbSteamTools``), else the registry value
  ``HKLM\\SOFTWARE\\Bethesda Softworks\\Fallout4\\Installed Path``.
- **Settings files** (``DoInitPath``): ``Documents\\My Games\\Fallout4\\Fallout4.ini`` and
  ``Fallout4Custom.ini``, ``%LOCALAPPDATA%\\Fallout4\\Plugins.txt``, and ``Fallout4.ccc`` beside
  the Data folder.
- **Load order** (``TwbLoadingModuleList.LoadModules``, ``SimulateLoad``): every plugin file in
  Data, ordered by Fallout4.esm, the official DLCs, the Creation Club list, then masters before
  the rest, then Plugins.txt; active plugins and their masters are loaded, each master before
  the plugins that need it.
- **Archives** (``TLoaderThread.Execute``, ``FindBSAs``, ``HasBSAs``): the archives the INI files
  list (Fallout4Custom.ini's [Archive] keys over Fallout4.ini's), then for each plugin in load
  order the archives in Data whose names start with the plugin's (``<plugin>*.ba2``), then the
  Data folder itself.

On Windows the same system calls are used where xEdit's result depends on them (INI reading,
directory search order, special folders, registry). The build compares all of this with what
xEdit reports (``resources.CheckingSession``).
"""

from __future__ import annotations

import fnmatch
import functools
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

GAME_EXE = 'Fallout4.exe'
GAME_MASTER = 'Fallout4.esm'
OFFICIAL_DLC = (
    'DLCRobot.esm',
    'DLCworkshop01.esm',
    'DLCCoast.esm',
    'DLCworkshop02.esm',
    'DLCworkshop03.esm',
    'DLCNukaWorld.esm',
    'DLCUltraHighResolution.esm',
)
CCC_NAME = 'Fallout4.ccc'
STEAM_APP = '377160'
REGISTRY_KEY = r'SOFTWARE\Bethesda Softworks\Fallout4'
REGISTRY_VALUE = 'Installed Path'
ARCHIVE_KEYS = (
    'sResourceIndexFileList',
    'sResourceStartUpArchiveList',
    'sResourceArchiveList',
    'sResourceArchiveList2',
)
INI_BUFFER = 2048  # TIniFile.ReadString's buffer: values are cut at 2047 characters
ESM_FLAG = 0x1
LOW = -(2**31)
HIGH = 2**31 - 1

_UPPER = {c: c - 32 for c in range(ord('a'), ord('z') + 1)}


def compare_text(a: str, b: str) -> int:
    """Delphi CompareText: ordinal, ignoring ASCII case only."""
    x, y = a.translate(_UPPER), b.translate(_UPPER)
    return (x > y) - (x < y)


def same_text(a: str, b: str) -> bool:
    return a.translate(_UPPER) == b.translate(_UPPER)


def trim(s: str) -> str:
    """Delphi Trim: removes characters up to and including spaces (control characters too)."""
    i, j = 0, len(s)
    while i < j and s[i] <= ' ':
        i += 1
    while j > i and s[j - 1] <= ' ':
        j -= 1
    return s[i:j]


def include_trailing_delimiter(p: str) -> str:
    return p if p.endswith(('\\', '/')) else p + os.sep


def change_file_ext(name: str, ext: str) -> str:
    """Delphi ChangeFileExt: replaces the text from the last '.' after the last delimiter."""
    i = len(name) - 1
    while i >= 0 and name[i] not in '.\\:/':
        i -= 1
    if i >= 0 and name[i] == '.':
        return name[:i] + ext
    return name + ext


def make_data_file_name(name: str, data_path: str) -> str:
    """wbHelpers.MakeDataFileName."""
    if len(name) < 3:
        return ''
    if name[0] == '\\' or name[1] == ':':
        return name
    return data_path + name


def file_exists(p: str) -> bool:
    """Delphi FileExists: a file (not a folder)."""
    return bool(p) and os.path.isfile(p)


# ----------------------------------------------------------------------------- text files
def read_lines(path: str | Path) -> list[str]:
    """TStringList.LoadFromFile: a BOM picks the encoding, else the ANSI code page; lines end at
    CR, LF or CR LF, and a line break at the end makes no empty last line."""
    raw = Path(path).read_bytes()
    if raw.startswith(b'\xef\xbb\xbf'):
        text = raw[3:].decode('utf-8', 'replace')
    elif raw.startswith(b'\xff\xfe'):
        text = raw[2:].decode('utf-16-le', 'replace')
    elif raw.startswith(b'\xfe\xff'):
        text = raw[2:].decode('utf-16-be', 'replace')
    else:
        text = raw.decode('mbcs' if os.name == 'nt' else 'cp1252', 'replace')
    if not text:
        return []
    lines = re.split(r'\r\n|\r|\n', text)
    if lines and lines[-1] == '' and re.search(r'(\r\n|\r|\n)$', text):
        lines.pop()
    return lines


# ----------------------------------------------------------------------------- INI files
class IniFile:
    """TIniFile: GetPrivateProfileString on Windows (so a mod manager's virtual files are read
    as xEdit reads them), the same rules in Python elsewhere."""

    def __init__(self, path: str):
        self.path = path
        self._parsed: dict[str, list[tuple[str, str]]] | None = None

    # -- Windows
    def _win(self, section: str | None, key: str | None, size: int) -> str:
        import ctypes

        from ctypes import wintypes

        f = ctypes.WinDLL('kernel32').GetPrivateProfileStringW
        f.argtypes = [
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.LPCWSTR,
        ]
        f.restype = wintypes.DWORD
        buf = ctypes.create_unicode_buffer(size)
        n = f(section, key, '', buf, size, self.path)
        return buf[:n]

    # -- elsewhere: the Windows rules (first section and first key of a name, case ignored,
    # blanks trimmed, one pair of enclosing quotes removed)
    def _sections(self) -> dict[str, list[tuple[str, str]]]:
        if self._parsed is None:
            out: dict[str, list[tuple[str, str]]] = {}
            current = None
            try:
                lines = read_lines(self.path)
            except OSError:
                lines = []
            for line in lines:
                s = line.strip()
                if not s or s.startswith(';'):
                    continue
                if s.startswith('['):
                    name = s[1 : s.index(']')].strip() if ']' in s else s[1:].strip()
                    current = out.setdefault(name.lower(), []) if name.lower() not in out else None
                    continue
                if current is None or '=' not in s:
                    continue
                k, v = s.split('=', 1)
                current.append((k.strip(), v.strip()))
            self._parsed = out
        return self._parsed

    def read_string(self, section: str, key: str, default: str = '') -> str:
        if os.name == 'nt':
            return self._win(section, key, INI_BUFFER) or default
        for k, v in self._sections().get(section.lower(), []):
            if k.lower() == key.lower():
                if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
                    v = v[1:-1]
                return v[: INI_BUFFER - 1]
        return default

    def section_keys(self, section: str) -> list[str]:
        if os.name == 'nt':
            return [k for k in self._win(section, None, 1 << 16).split('\0') if k]
        return [k for k, _v in self._sections().get(section.lower(), [])]

    def section_exists(self, section: str) -> bool:
        return bool(self.section_keys(section))

    def value_exists(self, section: str, key: str) -> bool:
        return any(same_text(k, key) for k in self.section_keys(section))


def ini_archives(game_ini: str, custom_ini: str, data_path: str) -> tuple[list[str], list[str]]:
    """The archive names the INI files list that exist, and those that do not (FindBSAs)."""
    if not file_exists(game_ini):
        return [], []
    main = IniFile(game_ini)
    if file_exists(custom_ini) and IniFile(custom_ini).section_exists('Archive'):
        custom = IniFile(custom_ini)
        s = ''
        for k, key in enumerate(ARCHIVE_KEYS):
            if k and s != '':
                s += '\n'
            src = custom if custom.value_exists('Archive', key) else main
            s += src.read_string('Archive', key, '').replace(',', '\n')
        text = s
    else:
        text = ','.join(main.read_string('Archive', key, '') for key in ARCHIVE_KEYS).replace(',', '\n')
    found, missing = [], []
    for line in read_text_lines(text):
        s = trim(line)
        t = make_data_file_name(s, data_path)
        if t:
            (found if file_exists(t) else missing).append(s)
    return found, missing


def read_text_lines(text: str) -> list[str]:
    """TStrings.Text := text."""
    if not text:
        return []
    lines = re.split(r'\r\n|\r|\n', text)
    if lines[-1] == '':
        lines.pop()
    return lines


# ----------------------------------------------------------------------------- folder search
def find_files(pattern: str) -> list[str]:
    """FindFirst/FindNext names for ``pattern`` (folders included, as faAnyFile does), in the
    order Windows returns them; elsewhere sorted ignoring case."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class WIN32_FIND_DATAW(ctypes.Structure):
            _fields_ = [
                ('dwFileAttributes', wintypes.DWORD),
                ('ftCreationTime', wintypes.FILETIME),
                ('ftLastAccessTime', wintypes.FILETIME),
                ('ftLastWriteTime', wintypes.FILETIME),
                ('nFileSizeHigh', wintypes.DWORD),
                ('nFileSizeLow', wintypes.DWORD),
                ('dwReserved0', wintypes.DWORD),
                ('dwReserved1', wintypes.DWORD),
                ('cFileName', ctypes.c_wchar * 260),
                ('cAlternateFileName', ctypes.c_wchar * 14),
            ]

        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        first, nxt, close = k32.FindFirstFileW, k32.FindNextFileW, k32.FindClose
        # (handles are pointer-sized: without argtypes ctypes would pass them as 32-bit ints)
        first.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(WIN32_FIND_DATAW)]
        first.restype = wintypes.HANDLE
        nxt.argtypes = [wintypes.HANDLE, ctypes.POINTER(WIN32_FIND_DATAW)]
        nxt.restype = wintypes.BOOL
        close.argtypes = [wintypes.HANDLE]
        close.restype = wintypes.BOOL
        data = WIN32_FIND_DATAW()
        h = first(pattern, ctypes.byref(data))
        if h in (None, wintypes.HANDLE(-1).value):
            return []
        names = []
        try:
            while True:
                names.append(data.cFileName)
                if not nxt(h, ctypes.byref(data)):
                    break
        finally:
            close(h)
        return names
    folder, mask = os.path.split(pattern)
    try:
        names = os.listdir(folder or '.')
    except OSError:
        return []
    return sorted((n for n in names if fnmatch.fnmatch(n.lower(), mask.lower())), key=lambda n: n.translate(_UPPER))


# ----------------------------------------------------------------------------- plugin headers
def plugin_header(path: str) -> tuple[bool, list[str]]:
    """(ESM flag, masters) of a plugin; raises if it is not one."""
    from .grassgen import _header

    flags, masters = _header(path)
    return bool(flags & ESM_FLAG), masters


@dataclass
class _Module:
    name: str
    original: str
    is_esm: bool = False
    masters: list[str] = field(default_factory=list)
    master_mods: list = field(default_factory=list)
    mtime: int = 0
    official: int = HIGH
    cc: int = HIGH
    plugins_txt: int = HIGH
    active: bool = False
    masters_missing: bool = False
    hardcoded: bool = False
    order: int = 0


def load_order(data_path: str, plugins_txt: str, ccc: str) -> list[str]:
    """The plugins xEdit loads with -autoload, in load order."""
    data_path = include_trailing_delimiter(data_path)
    try:
        files = [e.name for e in os.scandir(data_path) if e.is_file()]
    except OSError:
        files = []
    files.sort(key=functools.cmp_to_key(compare_text))
    mods: list[_Module] = [_Module(GAME_EXE, GAME_EXE, is_esm=True, hardcoded=True)]
    for f in files:
        name = f
        if f.lower().endswith('.ghost'):
            name = f[:-6]
            if len(mods) > 1 and same_text(name, mods[-1].name):
                continue
        ext = name.lower().rsplit('.', 1)[-1] if '.' in name else ''
        if ext not in ('esm', 'esp', 'esu', 'esl'):
            continue
        try:
            is_esm, masters = plugin_header(data_path + f)
            mtime = os.stat(data_path + f).st_mtime_ns
        except (OSError, ValueError, struct.error):
            continue
        mods.append(
            _Module(name, f, is_esm=is_esm or ext in ('esm', 'esl'), masters=masters, mtime=mtime, order=len(mods))
        )
    by_name = {m.name.lower(): m for m in mods}

    def module(name: str):
        if name.lower().endswith('.ghost'):
            name = name[:-6]
        return by_name.get(name.lower()) if name else None

    for m in mods:
        m.master_mods = [module(x) for x in m.masters]
        m.masters_missing = any(x is None for x in m.master_mods)
    changed = True
    while changed:
        changed = False
        for m in mods:
            if not m.masters_missing and any(x is None or x.masters_missing for x in m.master_mods):
                m.masters_missing = changed = True
    if file_exists(plugins_txt):
        for i, line in enumerate(read_lines(plugins_txt)):
            s = line.split('#', 1)[0]
            s = trim(s)
            active = s.startswith('*')
            if active:
                s = trim(s[1:])
            m = module(s)
            if m is not None:
                m.plugins_txt = i
                if active:
                    m.active = True
    for m in mods:
        if m.masters_missing:
            m.active = False
    m = module(GAME_MASTER)
    if m is not None:
        m.official, m.active = LOW, True
    m = module(GAME_EXE)
    if m is not None:
        m.official = LOW + 1
    for i, name in enumerate(OFFICIAL_DLC):
        m = module(name)
        if m is not None:
            m.official, m.active = i, True
    if file_exists(ccc):
        for i, name in enumerate(read_lines(ccc)):
            m = module(name)
            if m is not None:
                m.cc, m.active = i + 1, True

    def compare(a: _Module, b: _Module) -> int:
        if a is b:
            return 0
        r = (a.official > b.official) - (a.official < b.official)
        if r:
            return r
        r = (a.cc > b.cc) - (a.cc < b.cc)
        if r:
            return r
        if a.is_esm != b.is_esm:
            return -1 if a.is_esm else 1
        r = (a.plugins_txt > b.plugins_txt) - (a.plugins_txt < b.plugins_txt)
        if r:
            return r
        r = (a.mtime > b.mtime) - (a.mtime < b.mtime)
        if r:
            return r
        r = compare_text(a.name, b.name)
        if r:
            return r
        return (a.order > b.order) - (a.order < b.order)

    ordered = sorted(mods, key=functools.cmp_to_key(compare))

    def activate(m: _Module) -> None:
        for x in reversed(m.master_mods):
            if x is not None and not x.active:
                x.active = True
                activate(x)

    for m in ordered:
        if m.active:
            activate(m)
    out: list[str] = []
    loaded: set[int] = set()
    loading: set[int] = set()

    def load(m: _Module) -> None:
        if id(m) in loaded:
            return
        if id(m) in loading:
            raise ValueError(f'Modules contain circular references. Cannot load "{m.name}"')
        loading.add(id(m))
        for i, x in enumerate(m.master_mods):
            if x is None:
                raise ValueError(f'Module "{m.name}" requires master "{m.masters[i]}" which can not be found')
            load(x)
        loading.discard(id(m))
        loaded.add(id(m))
        out.append(m.name)

    for m in ordered:
        if m.active:
            load(m)
    return [n for n in out if n.lower().endswith(('.esm', '.esp', '.esl', '.esu'))]


# ----------------------------------------------------------------------------- archives
def resource_containers(
    data_path: str, game_ini: str, custom_ini: str, plugins: list[str]
) -> tuple[list[str], set[int]]:
    """xEdit's ResourceContainerList: INI archives, plugin archives, the Data folder. Also the
    indices of the plugin archives (xEdit leaves one out when it fails to load)."""
    data_path = include_trailing_delimiter(data_path)
    out: list[str] = []
    optional: set[int] = set()

    def exists(name: str) -> bool:
        return any(same_text(c, name) for c in out)

    def add(name: str, opt: bool) -> None:
        if not exists(name):
            if opt:
                optional.add(len(out))
            out.append(name)

    found, _missing = ini_archives(game_ini, custom_ini, data_path)
    for s in found:
        add(make_data_file_name(s, data_path), False)
    for plugin in plugins:
        base = change_file_ext(plugin, '')
        names = []
        for fname in find_files(data_path + base + '*.ba2'):
            if exists(data_path + fname):
                continue
            t = make_data_file_name(fname, data_path)
            if t and file_exists(t) and not exists(t):
                names.append(fname)
        for fname in names:
            add(make_data_file_name(fname, data_path), True)
    add(data_path.rstrip('\\/') + ('\\' if os.name == 'nt' else '/'), False)
    return out, optional


# ----------------------------------------------------------------------------- where things are
def _shell_folder(csidl: int, env: str) -> str:
    if os.name == 'nt':
        import ctypes

        from ctypes import wintypes

        f = ctypes.WinDLL('shell32').SHGetFolderPathW
        f.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR]
        f.restype = ctypes.c_long
        buf = ctypes.create_unicode_buffer(260)
        if f(None, csidl, None, 0, buf) == 0 and buf.value:
            return include_trailing_delimiter(buf.value)
    v = os.environ.get(env, '')
    return include_trailing_delimiter(v) if v else ''


def documents_folder() -> str:
    return _shell_folder(5, 'FO4GRASSLOD_DOCUMENTS')  # CSIDL_PERSONAL


def local_appdata_folder() -> str:
    return _shell_folder(0x1C, 'LOCALAPPDATA')  # CSIDL_LOCAL_APPDATA


def _check_path(start: str) -> str:
    """FindDataPath's CheckPath: the first folder from ``start`` upwards with the game."""
    s = include_trailing_delimiter(start)
    while len(s) > 3:
        if os.path.isfile(s + GAME_EXE) and os.path.isdir(s + 'Data'):
            return s
        parent = os.path.dirname(s.rstrip('\\/'))
        if not parent or parent == s.rstrip('\\/'):
            break
        s = include_trailing_delimiter(parent)
    return ''


def _clean_path(p: str) -> str:
    """wbSteamTools.CleanPath."""
    r = trim(p.replace('"', '')).replace('/', '\\')
    if len(r) > 3:
        r = r.rstrip('\\')
    return r


def _registry_string(root: str, key: str, value: str, view: str) -> str:
    if os.name != 'nt':
        return ''
    try:
        import winreg

        flags = winreg.KEY_READ | {'32': winreg.KEY_WOW64_32KEY, '64': winreg.KEY_WOW64_64KEY, '': 0}[view]
        hive = {'HKLM': winreg.HKEY_LOCAL_MACHINE, 'HKCU': winreg.HKEY_CURRENT_USER}[root]
        with winreg.OpenKey(hive, key, 0, flags) as k:
            v, _t = winreg.QueryValueEx(k, value)
            return v if isinstance(v, str) else ''
    except OSError:
        return ''


_KV_TOKEN = re.compile(r'//[^\n]*|"((?:[^"\\]|\\.)*)"|([{}])|([^\s{}"]+)')


def _unescape(s: str) -> str:
    return re.sub(r'\\(.)', lambda m: {'n': '\n', 't': '\t'}.get(m.group(1), m.group(1)), s)


def parse_keyvalues(text: str) -> dict:
    """Valve KeyValues (libraryfolders.vdf, appmanifest .acf): nested dicts, keys lower-cased,
    the first of a repeated key kept."""
    stack: list[dict] = [{}]
    key = None
    for m in _KV_TOKEN.finditer(text):
        quoted, brace, bare = m.group(1), m.group(2), m.group(3)
        if quoted is None and brace is None and bare is None:
            continue  # a comment
        if brace == '{':
            d: dict = {}
            if key is not None:
                stack[-1].setdefault(key.lower(), d)
            stack.append(d)
            key = None
        elif brace == '}':
            if len(stack) > 1:
                stack.pop()
            key = None
        else:
            tok = _unescape(quoted) if quoted is not None else bare
            if key is None:
                key = tok
            else:
                stack[-1].setdefault(key.lower(), tok)
                key = None
    return stack[0]


def _steam_install(app: str = STEAM_APP) -> str:
    """wbSteamTools.GetInstallPathBySteamID."""
    steam = ''
    for cand in (
        _registry_string('HKLM', r'SOFTWARE\Valve\Steam', 'InstallPath', '32'),
        _registry_string('HKLM', r'SOFTWARE\Valve\Steam', 'InstallPath', '64'),
        _registry_string('HKCU', r'Software\Valve\Steam', 'SteamPath', ''),
    ):
        c = _clean_path(cand)
        if c and os.path.isdir(c):
            steam = c
            break
    if not steam:
        return ''
    libraries: list[str] = []

    def add_library(p: str, preferred: bool) -> None:
        p = _clean_path(p)
        if not p:
            return
        for i, x in enumerate(libraries):
            if same_text(x, p):
                if preferred and i > 0:
                    libraries.insert(0, libraries.pop(i))
                return
        libraries.insert(0, p) if preferred else libraries.append(p)

    try:
        doc = parse_keyvalues(
            Path(steam, 'steamapps', 'libraryfolders.vdf').read_text(encoding='utf-8', errors='replace')
        )
        for name, entry in (doc.get('libraryfolders') or {}).items():
            if isinstance(entry, dict):
                if 'path' in entry:
                    add_library(entry['path'], app in (entry.get('apps') or {}))
            elif name.isdigit():
                add_library(entry, False)
    except OSError:
        pass
    add_library(steam, False)
    for lib in libraries:
        manifest = os.path.join(include_trailing_delimiter(lib) + 'steamapps', f'appmanifest_{app}.acf')
        if not os.path.isfile(manifest):
            continue
        try:
            doc = parse_keyvalues(Path(manifest).read_text(encoding='utf-8', errors='replace'))
        except OSError:
            continue
        d = _clean_path((doc.get('appstate') or {}).get('installdir', ''))
        if not d:
            continue
        if re.match(r'^[A-Za-z]:|^\\\\', d):  # (ExtractFileDrive: already absolute)
            full = d
        else:
            full = _clean_path(include_trailing_delimiter(lib) + 'steamapps' + os.sep + 'common' + os.sep + d)
        if os.path.isdir(full):
            return full
    return ''


def find_data_path(xedit_exe: str | None) -> tuple[str, str]:
    """(Data folder with a trailing delimiter, where it was found) as FindDataPath finds it."""
    if xedit_exe:
        found = _check_path(str(Path(xedit_exe).resolve().parent))
        if found:
            return found + 'Data' + os.sep, "the folder above xEdit's"
    found = _steam_install()
    if found:
        return include_trailing_delimiter(found) + 'Data' + os.sep, 'Steam'
    for view in ('32', '64'):
        v = _registry_string('HKLM', REGISTRY_KEY, REGISTRY_VALUE, view).replace('"', '')
        if v:
            return include_trailing_delimiter(v) + 'Data' + os.sep, 'the registry'
    return '', ''


@dataclass
class GameSetup:
    data_path: str = ''
    data_from: str = ''
    my_games: str = ''
    game_ini: str = ''
    custom_ini: str = ''
    plugins_txt: str = ''
    ccc: str = ''
    plugins: list[str] = field(default_factory=list)
    containers: list[str] = field(default_factory=list)
    optional: set[int] = field(default_factory=set)
    error: str = ''
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            'data_path': self.data_path,
            'data_from': self.data_from,
            'game_ini': self.game_ini,
            'custom_ini': self.custom_ini,
            'plugins_txt': self.plugins_txt,
            'ccc': self.ccc,
            'plugins': len(self.plugins),
            'containers': len(self.containers),
            'error': self.error,
            'seconds': round(self.seconds, 2),
        }


def discover(
    xedit_exe: str | None = None,
    *,
    data_path: str | None = None,
    documents: str | None = None,
    local_appdata: str | None = None,
) -> GameSetup:
    """Everything xEdit works out before it loads the plugins; ``error`` when it cannot."""
    t = time.perf_counter()
    g = GameSetup()
    try:
        if data_path:
            g.data_path, g.data_from = include_trailing_delimiter(data_path), 'given'
        else:
            g.data_path, g.data_from = find_data_path(xedit_exe)
        if not g.data_path:
            g.error = 'the Fallout 4 folder was not found (xEdit folder, Steam, registry)'
            return g
        docs = documents if documents is not None else documents_folder()
        g.my_games = include_trailing_delimiter(docs) + 'My Games' + os.sep + 'Fallout4' + os.sep if docs else ''
        g.game_ini = g.my_games + 'Fallout4.ini'
        g.custom_ini = g.my_games + 'Fallout4Custom.ini'
        local = local_appdata if local_appdata is not None else local_appdata_folder()
        g.plugins_txt = include_trailing_delimiter(local) + 'Fallout4' + os.sep + 'Plugins.txt' if local else ''
        g.ccc = os.path.dirname(g.data_path.rstrip('\\/')) + os.sep + CCC_NAME
        g.plugins = load_order(g.data_path, g.plugins_txt, g.ccc)
        if not g.plugins:
            g.error = f'no plugins found in {g.data_path}'
            return g
        g.containers, g.optional = resource_containers(g.data_path, g.game_ini, g.custom_ini, g.plugins)
    except Exception as e:  # (reported; xEdit is used instead)
        g.error = f'{type(e).__name__}: {e}'
    finally:
        g.seconds = time.perf_counter() - t
    return g
