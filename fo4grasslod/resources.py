"""Where the build's game files come from: xEdit, the tool's built-in reader, or xEdit with
the built-in reader run alongside and compared.

Everything xEdit does for a build is: work out the Data folder and the load order, list its
resource archives, and copy the winning version of each file the build asks for (plugins Python
cannot see, grass and collision meshes, materials, textures). The built-in reader does the same in
Python (``gamesetup`` and ``archives``, which follow xEdit's source) without starting xEdit.

Modes (``--resource-reader``):

- ``check`` (default): xEdit does all of it, as before; the built-in reader does it too, and every
  step is compared with xEdit's answer: the Data folder, the load order, the archive list, and
  the bytes of every file xEdit copies. The build uses xEdit's files, so its output is the same
  as without the check. ``parity_report.json`` says which parts agree.
- ``own``: the built-in reader alone; xEdit is started only for what it cannot do (then it copies
  those files) or when the game cannot be found (then xEdit does everything).
- ``xedit``: xEdit alone.

The built-in reader's archive index lives in a helper process (``ResourceServer``), so its memory
and its work stay out of the build's process.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from . import archives
from .materials import norm_asset, staged_path
from .xedit_stage import CopyResult, open_copy_session

MODES = ('check', 'own', 'xedit')
DEFAULT_MODE = 'check'
REPORT_NAME = 'parity_report.json'
# a compared file's kind, by extension
KINDS = {'.nif': 'meshes', '.bgsm': 'materials', '.bgem': 'materials', '.dds': 'textures'}
PLUGIN_EXTENSIONS = ('.esm', '.esp', '.esl', '.esu')
EXAMPLES = 10
# Files the server copies at once (at most one per CPU). Reading a texture and inflating its
# chunks is nearly all of a copy, and both let the other threads run meanwhile.
COPY_THREADS = 8


def kind_of(resource: str) -> str:
    r = resource.lower()
    if r.endswith(PLUGIN_EXTENSIONS):
        return 'plugins'
    for ext, kind in KINDS.items():
        if r.endswith(ext):
            return kind
    return 'other'


# ----------------------------------------------------------------------------- the server
class ResourceServer:
    """An index of every name in a container list, and what xEdit's copy would give for it."""

    def __init__(self, containers: list[str], optional=(), use_rust: bool = True):
        self.index = archives.index_archives(list(containers), suffixes=(), optional=set(optional), use_rust=use_rust)

    def summary(self) -> dict:
        ix = self.index
        return {
            'usable': ix.usable,
            'reason': ix.reason(),
            'containers': [c for i, c in enumerate(ix.containers) if i not in ix.dropped],
            'dropped': {ix.containers[i]: why for i, why in ix.dropped.items()},
            'archives': sum(k not in ('folder', 'dropped') for k in ix.kinds),
            'names': ix.names,
            'index_seconds': round(ix.seconds, 2),
            'rust': dict(ix.rust),
        }

    def resolve(self, resources: list[str]) -> archives.Sources:
        return archives.resolve(self.index, list(resources))

    def _source(self, resources: list[str]) -> tuple[archives.Sources, archives.Reader]:
        src = self.resolve(resources)
        return src, archives.Reader(src)

    def copy(self, resources: list[str], stage: str) -> tuple[list[str], list[str], list[str]]:
        """Write each resource where xEdit's copy puts it; (copied, missing, through xEdit), each
        in name order. Up to COPY_THREADS files at once, each thread with its own open archives."""
        resources = sorted({norm_asset(r) for r in resources if norm_asset(r)})
        src = self.resolve(resources)
        todo = [i for i in range(len(resources)) if src.kind[i] != archives.THROUGH_XEDIT]
        local = threading.local()
        readers: list[archives.Reader] = []
        lock = threading.Lock()

        def one(i: int) -> bool:
            reader = getattr(local, 'reader', None)
            if reader is None:
                reader = local.reader = archives.Reader(src)
                with lock:
                    readers.append(reader)
            data = reader.read(i)
            if data is None:
                return False
            p = staged_path(stage, resources[i])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return True

        try:
            with ThreadPoolExecutor(max(1, min(COPY_THREADS, os.cpu_count() or 1, len(todo)))) as ex:
                got = list(ex.map(one, todo))
        finally:
            for reader in readers:
                reader.close()
        copied = [resources[i] for i, ok in zip(todo, got) if ok]
        missing = [resources[i] for i, ok in zip(todo, got) if not ok]
        through = [res for i, res in enumerate(resources) if src.kind[i] == archives.THROUGH_XEDIT]
        return copied, missing, through

    def compare(self, resources: list[str], stage: str, copied: list[str]) -> list[tuple[str, str, str]]:
        """Each resource's own bytes against the file xEdit copied: (resource, verdict, note)
        with verdict 'same', 'different', 'only_xedit', 'only_own', 'through_xedit'."""
        resources = sorted({norm_asset(r) for r in resources if norm_asset(r)})
        have = {norm_asset(r) for r in copied}
        src, reader = self._source(resources)
        out = []
        try:
            for i, res in enumerate(resources):
                p = staged_path(stage, res)
                theirs = p.read_bytes() if res in have and p.is_file() else None
                if src.kind[i] == archives.THROUGH_XEDIT:
                    out.append((res, 'through_xedit', src.why.get(i, '')))
                    continue
                mine = reader.read(i)
                where = _where(src, i)
                if mine == theirs:
                    out.append((res, 'same', ''))
                elif theirs is None:
                    out.append((res, 'only_own', where))
                elif mine is None:
                    out.append((res, 'only_xedit', where))
                else:
                    n = next((k for k, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
                    out.append(
                        (res, 'different', f'{where}; {len(mine)} against {len(theirs)} bytes, first at byte {n}')
                    )
        finally:
            reader.close()
        return out


def _where(src: archives.Sources, i: int) -> str:
    k = int(src.kind[i])
    if k == archives.LOOSE:
        return f'own: loose {src.loose.get(i, "")}'
    if k == archives.FROM_ARCHIVE:
        return f'own: {src.containers[int(src.container[i])]}'
    if k == archives.MISSING:
        return 'own: missing'
    return ''


_SERVERS: dict[tuple, ResourceServer] = {}


def server_open(key: tuple, containers: list[str], optional=(), use_rust: bool = True) -> dict:
    """In the helper process: index the containers and keep the server for ``key``."""
    _SERVERS[key] = ResourceServer(containers, optional, use_rust)
    return _SERVERS[key].summary()


def server_call(key: tuple, method: str, *args):
    return getattr(_SERVERS[key], method)(*args)


class ServerHandle:
    """A ``ResourceServer`` in the helper process, or here when there is none or it fails."""

    def __init__(self, containers: list[str], optional=(), helpers=None):
        self.containers = list(containers)
        self.optional = set(optional)
        self.key = (tuple(self.containers), tuple(sorted(self.optional)))
        self.helpers = helpers
        self.local: ResourceServer | None = None
        self.failure = ''
        self._lock = threading.Lock()
        self._opened: Future | None = None
        from . import rust

        # Rust code off: the name walk too
        self.use_rust = rust.setting() != 'off'
        if helpers is not None:
            try:
                self._opened = helpers.submit(
                    server_open, self.key, self.containers, sorted(self.optional), self.use_rust, kind='archives'
                )
            except Exception as e:  # (no helper: here)
                self.failure = repr(e)

    def _here(self, why: str = '') -> ResourceServer:
        with self._lock:
            if self.local is None:
                if why:
                    print(
                        f'[resources] the archive helper process failed ({why}); reading the archives here', flush=True
                    )
                    self.failure = why
                # (a helper that failed may have failed in the Rust library: not here)
                self.local = ResourceServer(self.containers, self.optional, use_rust=self.use_rust and not why)
            return self.local

    def summary(self) -> dict:
        if self.local is None and self._opened is not None:
            try:
                return self._opened.result()
            except Exception as e:
                self._here(repr(e))
        s = self._here(self.failure).summary()
        if self.failure:
            s['rust'] = dict(s['rust'], reason=f'the helper process failed ({self.failure})')
        return s

    def call(self, method: str, *args):
        if self.local is None and self._opened is not None:
            try:
                self._opened.result()
                return self.helpers.submit(server_call, self.key, method, *args, kind='archives').result()
            except Exception as e:
                from concurrent.futures.process import BrokenProcessPool

                if not isinstance(e, (BrokenProcessPool, RuntimeError)) or isinstance(e, NotImplementedError):
                    raise
                return getattr(self._here(repr(e)), method)(*args)
        return getattr(self._here(self.failure), method)(*args)

    def submit(self, method: str, *args) -> Future:
        """``call`` in the background."""
        f: Future = Future()

        def run():
            try:
                f.set_result(self.call(method, *args))
            except BaseException as e:
                f.set_exception(e)

        threading.Thread(target=run, name=f'resources-{method}', daemon=True).start()
        return f


# ----------------------------------------------------------------------------- parity
WINDOWS = os.name == 'nt'


def path_key(p, *, windows: bool | None = None) -> str:
    """A path as the file system tells paths apart: on Windows letter case and the slash's
    direction do not count (xEdit wrote ``SteamApps`` where the built-in reader wrote
    ``steamapps``)."""
    p = str(p)
    if WINDOWS if windows is None else windows:
        return p.replace('\\', '/').rstrip('/').lower()
    return p.rstrip('/') or p


def same_path(a, b, *, windows: bool | None = None) -> bool:
    return path_key(a, windows=windows) == path_key(b, windows=windows)


class Parity:
    """What the built-in reader got against what xEdit got."""

    def __init__(self):
        self.parts: dict = {}
        self.files: dict[str, dict] = {}
        self.setup: dict = {}
        self.errors: list[str] = []
        self.started = time.perf_counter()
        self._lock = threading.Lock()

    def compare_list(
        self, part: str, xedit: list[str], own: list[str], *, case_matters: bool = True, paths: bool = False
    ) -> None:
        def norm(xs):
            if paths:
                return [path_key(x) for x in xs]
            return list(xs) if case_matters else [x.lower() for x in xs]

        a, b = norm(xedit), norm(own)
        d: dict = {'xedit': len(xedit), 'own': len(own), 'same': a == b}
        if d['same'] and list(xedit) != list(own):
            d['same_ignoring_case'] = True
        if not d['same']:
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            d['first_difference'] = {
                'at': n,
                'xedit': xedit[n] if n < len(xedit) else None,
                'own': own[n] if n < len(own) else None,
            }
            la, lb = [x.lower() for x in xedit], [x.lower() for x in own]
            sa, sb = set(la), set(lb)
            d['only_xedit'] = [x for x, k in zip(xedit, la) if k not in sb][:EXAMPLES]
            d['only_own'] = [x for x, k in zip(own, lb) if k not in sa][:EXAMPLES]
            d['same_ignoring_case'] = la == lb
            d['same_files_in_another_order'] = la != lb and sorted(la) == sorted(lb)
        self.parts[part] = d

    def compare_value(self, part: str, xedit: str, own: str, *, path: bool = False) -> None:
        d = {'xedit': xedit, 'own': own, 'same': same_path(xedit, own) if path else xedit == own}
        if xedit != own and same_path(xedit, own, windows=True):
            d['same_ignoring_case'] = True
        self.parts[part] = d

    def add_files(self, results: list[tuple[str, str, str]]) -> None:
        with self._lock:
            for res, verdict, note in results:
                d = self.files.setdefault(kind_of(res), {'compared': 0, 'examples': []})
                d['compared'] += 1
                d[verdict] = d.get(verdict, 0) + 1
                if verdict != 'same' and len(d['examples']) < EXAMPLES:
                    d['examples'].append({'file': res, 'verdict': verdict, 'note': note})

    def error(self, what: str) -> None:
        with self._lock:
            self.errors.append(what)

    def verdicts(self) -> dict[str, str]:
        out = {}
        for part, d in self.parts.items():
            out[part] = 'same' if d['same'] else 'different'
        for kind, d in self.files.items():
            bad = sum(d.get(k, 0) for k in ('different', 'only_xedit', 'only_own'))
            out[kind] = 'same' if not bad else 'different'
            if not bad and d.get('through_xedit'):
                out[kind] = 'same (some through xEdit)'
        if self.errors:
            out['errors'] = f'{len(self.errors)}'
        return out

    def to_dict(self) -> dict:
        return {
            'verdict': self.verdicts(),
            'parts': self.parts,
            'files': self.files,
            'own_setup': self.setup,
            'errors': self.errors,
        }

    def lines(self) -> list[str]:
        out = []
        for part, d in self.parts.items():
            if d['same']:
                out.append(
                    f"[parity] {part.replace('_', ' ')}: the same"
                    + (f" ({d['xedit']})" if isinstance(d['xedit'], int) else '')
                    + (' (letter case aside, which Windows ignores)' if d.get('same_ignoring_case') else '')
                )
            else:
                extra = ' apart from letter case' if d.get('same_ignoring_case') else ''
                out.append(
                    f"[parity] {part.replace('_', ' ')}: DIFFERENT{extra} (xEdit {d['xedit']!s:.120}, own {d['own']!s:.120})"
                )
        for kind, d in sorted(self.files.items()):
            bad = {k: d[k] for k in ('different', 'only_xedit', 'only_own') if d.get(k)}
            through = d.get('through_xedit', 0)
            if bad:
                out.append(
                    f"[parity] {kind}: {d['compared']:,} compared, "
                    + ', '.join(f'{v:,} {k.replace("_", " ")}' for k, v in bad.items())
                )
            else:
                out.append(
                    f"[parity] {kind}: {d['compared']:,} compared, all the same"
                    + (f' ({through:,} left to xEdit)' if through else '')
                )
        for e in self.errors:
            out.append(f'[parity] error: {e}')
        v = self.verdicts()
        bad = [k for k, x in v.items() if x == 'different']
        if self.errors:
            out.append(f'[parity] built-in reader: {len(self.errors)} error(s); see {REPORT_NAME}')
        elif bad:
            out.append(f"[parity] built-in reader: differs from xEdit in {', '.join(bad)}; see {REPORT_NAME}")
        elif v:
            out.append('[parity] built-in reader: every part checked is the same as xEdit')
        return out


# ----------------------------------------------------------------------------- sessions
class OwnSession:
    """The ``XEditSession`` interface over the built-in reader; xEdit only where it is needed."""

    def __init__(self, fo4edit_exe, bundled_script, stage, helpers=None, *, xedit_factory=None):
        self.exe, self.script, self.stage, self.helpers = fo4edit_exe, bundled_script, Path(stage), helpers
        self.xedit_factory = xedit_factory or open_copy_session
        self.setup = None
        self.server: ServerHandle | None = None
        self.xedit = None
        self.rounds = self.launches = 0
        self.through_xedit: list[str] = []
        self.fallback = ''
        self._ready = threading.Event()
        self._thread = None

    # -- setup
    def start(self) -> None:
        if self._thread is not None:
            return

        def run():
            from . import gamesetup

            try:
                self.setup = gamesetup.discover(str(self.exe))
                if not self.setup.error:
                    print(
                        f'[resources] built-in reader: {len(self.setup.plugins)} plugins, '
                        f'{len(self.setup.containers)} archives and folders (Data: {self.setup.data_path}, '
                        f'found via {self.setup.data_from}) in {self.setup.seconds:.1f}s',
                        flush=True,
                    )
                    self.server = ServerHandle(self.setup.containers, self.setup.optional, self.helpers)
            except Exception as e:  # (reported, then xEdit)
                from .gamesetup import GameSetup

                self.setup = GameSetup(error=repr(e))
            finally:
                self._ready.set()

        self._thread = threading.Thread(target=run, name='own-reader-setup', daemon=True)
        self._thread.start()

    def wait(self):
        self.start()
        self._ready.wait()
        return self.setup

    def _xedit(self):
        if self.xedit is None:
            print('[resources] starting xEdit for what the built-in reader leaves to it', flush=True)
            self.xedit = self.xedit_factory(self.exe, self.script, self.stage)
            self.xedit.start()
            self.launches += 1
        return self.xedit

    # -- the session interface
    def load_order(self) -> CopyResult:
        setup = self.wait()
        if setup.error:
            self.fallback = setup.error
            print(
                f'[resources] WARNING: the built-in reader cannot set up ({setup.error}); xEdit does it all', flush=True
            )
            return self._xedit().load_order()
        self.rounds += 1
        return CopyResult((), (), tuple(setup.plugins), setup.data_path, tuple(self._containers()))

    def _containers(self) -> list[str]:
        if self.server is None:
            return list(self.setup.containers)
        s = self.server.summary()
        return list(s['containers'])

    def copy(self, resources, *, allow_missing: bool = False) -> CopyResult:
        if self.fallback:
            return self._xedit().copy(resources, allow_missing=allow_missing)
        self.wait()
        requested = sorted({norm_asset(x) for x in resources if norm_asset(x)})
        if not requested:
            return CopyResult((), ())
        self.rounds += 1
        summary = self.server.summary()
        if not summary['usable']:
            self.fallback = summary['reason']
            print(
                f"[resources] WARNING: the built-in reader cannot read the archives ({summary['reason']}); xEdit copies",
                flush=True,
            )
            return self._xedit().copy(requested, allow_missing=allow_missing)
        copied, missing, through = self.server.call('copy', requested, str(self.stage))
        if through:
            self.through_xedit.extend(through)
            got = self._xedit().copy(through, allow_missing=True)
            copied += list(got.copied)
            missing += list(got.missing)
        if missing and not allow_missing:
            raise FileNotFoundError('not found in the load order: ' + ', '.join(missing[:20]))
        return CopyResult(tuple(copied), tuple(missing))

    def server_for(self, containers: list[str]) -> ServerHandle | None:
        """The own server when its containers are these."""
        if self.server is not None and list(containers) == self._containers():
            return self.server
        return None

    def close(self) -> None:
        if self.xedit is not None:
            self.xedit.close()

    def abort(self) -> None:
        if self.xedit is not None:
            self.xedit.abort()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()


class CheckingSession:
    """xEdit does the work; the built-in reader does it too and is compared (``Parity``)."""

    def __init__(self, xedit, own: OwnSession):
        self.xedit, self.own = xedit, own
        self.parity = Parity()
        self._pending: list[Future] = []
        self._lock = threading.Lock()

    @property
    def rounds(self):
        return self.xedit.rounds

    @property
    def launches(self):
        return self.xedit.launches

    def start(self) -> None:
        self.xedit.start()
        self.own.start()

    def load_order(self) -> CopyResult:
        got = self.xedit.load_order()
        try:
            setup = self.own.wait()
            self.parity.setup = setup.to_dict()
            if setup.error:
                self.parity.error(f'own setup: {setup.error}')
            else:
                self.parity.compare_value('data_path', got.data_path, setup.data_path, path=True)
                xp = [
                    n for n in got.plugins if n.lower().endswith(PLUGIN_EXTENSIONS) and '.hardcoded.' not in n.lower()
                ]
                self.parity.compare_list('load_order', xp, setup.plugins)
                if got.containers:
                    self.parity.compare_list('archives', list(got.containers), self.own._containers(), paths=True)
                    s = self.own.server.summary() if self.own.server else {}
                    if s.get('dropped'):
                        self.parity.parts['archives']['own_left_out'] = s['dropped']
                    if s:
                        self.parity.setup['archive_index'] = {
                            k: s[k] for k in ('usable', 'reason', 'archives', 'names', 'index_seconds', 'rust')
                        }
                else:
                    self.parity.error('xEdit listed no resource containers')
        except Exception as e:
            self.parity.error(f'load order: {e!r}')
        return got

    def copy(self, resources, *, allow_missing: bool = False) -> CopyResult:
        got = self.xedit.copy(resources, allow_missing=allow_missing)
        if not resources:
            return got
        requested = sorted({norm_asset(x) for x in resources if norm_asset(x)})
        try:
            setup = self.own.wait()
            if setup.error or self.own.server is None:
                return got
            f = self.own.server.submit('compare', requested, str(self.own.stage), list(got.copied))
            with self._lock:
                self._pending.append(f)
        except Exception as e:
            self.parity.error(f'compare: {e!r}')
        return got

    def drain(self) -> None:
        """Wait for the comparisons so far (before xEdit's copies are removed)."""
        with self._lock:
            pending, self._pending = self._pending, []
        for f in pending:
            try:
                self.parity.add_files(f.result())
            except Exception as e:
                self.parity.error(f'compare: {e!r}')

    def server_for(self, containers: list[str]):
        return self.own.server_for(containers)

    def __enter__(self):
        self.xedit.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            try:
                self.drain()
            except Exception as e:  # (never the build's failure)
                self.parity.error(f'compare: {e!r}')
        return self.xedit.__exit__(exc_type, exc, tb)


def open_session(mode: str, fo4edit_exe, bundled_script, stage, helpers=None, *, xedit_factory=None):
    """The session for ``mode`` (see the module text). ``xedit_factory`` makes the xEdit
    session (``xedit_stage.open_copy_session``)."""
    if mode not in MODES:
        raise ValueError(f'resource reader must be one of {MODES}, got {mode!r}')
    factory = xedit_factory or open_copy_session
    if mode == 'xedit':
        return factory(fo4edit_exe, bundled_script, stage)
    own = OwnSession(fo4edit_exe, bundled_script, stage, helpers, xedit_factory=factory)
    if mode == 'own':
        return own
    return CheckingSession(factory(fo4edit_exe, bundled_script, stage), own)
