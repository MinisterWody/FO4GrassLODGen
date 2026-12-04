from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os
import secrets
import shutil
import subprocess
import threading
import time

from .materials import norm_asset

# Session protocol 2: one xEdit launch serves every staging round.

#   <Edit Scripts>\FO4GrassLOD_Copy.session.txt           TOKEN=<id>, OUT=<staging root>
#   <Edit Scripts>\FO4GrassLOD_Copy.<id>.job.<n>.txt      RESOURCE=<path> lines, optional QUIT=1
#   <Edit Scripts>\FO4GrassLOD_Copy.<id>.result.<n>.txt   COPIED=/MISSING= lines, END=<n> last

# The bundled Pascal script loops inside one xEdit process: it waits for job <n>,
# copies the winning resources, writes result <n>, and repeats until a job says
# QUIT=1. Python still performs all NIF/BGSM parsing between jobs, so the staged
# tree is identical to the old one-launch-per-round behaviour.
FILE_PREFIX = 'FO4GrassLOD_Copy.'
SESSION_NAME = FILE_PREFIX + 'session.txt'
SCRIPT_NAME = FILE_PREFIX + 'pas'
PROTOCOL_VERSION = 2
# The first result of a process includes xEdit start-up and load-order loading.
FIRST_RESULT_TIMEOUT = 600.0
# Later jobs are answered by an already-loaded xEdit, so only copy time is left. Kept as
# generous as before: a pass may copy gigabytes of loose high-resolution textures.
NEXT_RESULT_TIMEOUT = 600.0
SESSION_ENV = 'FO4GRASSLOD_XEDIT_SESSION'


@dataclass(slots=True, frozen=True)
class CopyResult:
    copied: tuple[str, ...]
    missing: tuple[str, ...]
    # Only for a job with LOADORDER=1: every module xEdit loaded, in load order, and its Data folder.
    plugins: tuple[str, ...] = ()
    data_path: str = ''
    # Only for LOADORDER=1: xEdit's resource containers (archives and the Data
    # folder) in the order it asks them; the last one that has a file wins.
    containers: tuple[str, ...] = ()


def job_path(scripts_dir: str | Path, token: str, seq: int) -> Path:
    return Path(scripts_dir) / f'{FILE_PREFIX}{token}.job.{seq}.txt'


def result_path(scripts_dir: str | Path, token: str, seq: int) -> Path:
    return Path(scripts_dir) / f'{FILE_PREFIX}{token}.result.{seq}.txt'


def _write_atomic(path: Path, lines) -> None:
    # UTF-8 with BOM: Delphi's TStringList.LoadFromFile detects the BOM, so staging
    # roots containing non-ASCII characters survive. VERSION= is always line 1, so
    # no meaningful line ever starts at the BOM position.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    os.replace(tmp, path)


def write_session_file(path: str | Path, token: str, staging_root: str | Path) -> None:
    _write_atomic(Path(path), [f'VERSION={PROTOCOL_VERSION}', f'TOKEN={token}', f'OUT={Path(staging_root).resolve()}'])


def write_copy_job(path: str | Path, resources, *, quit: bool = False, load_order: bool = False) -> None:
    """Write one job. The file appears atomically, so the script never reads a partial job."""
    resources = sorted({norm_asset(x) for x in resources if norm_asset(x)})
    lines = [f'VERSION={PROTOCOL_VERSION}'] + [f'RESOURCE={x}' for x in resources]
    if load_order:
        lines.append('LOADORDER=1')
    if quit:
        lines.append('QUIT=1')
    _write_atomic(Path(path), lines)


def _read_result_text(path: str | Path) -> str:
    data = Path(path).read_bytes()
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        # Delphi SaveToFile uses the ANSI code page when a name is not pure ASCII.
        return data.decode('mbcs' if os.name == 'nt' else 'cp1252', 'replace')


def parse_copy_result(path: str | Path) -> CopyResult:
    copied = []
    missing = []
    plugins = []
    containers = []
    data_path = ''
    for raw in _read_result_text(path).splitlines():
        if raw.startswith('COPIED='):
            copied.append(norm_asset(raw[7:]))
        elif raw.startswith('MISSING='):
            missing.append(norm_asset(raw[8:]))
        elif raw.startswith('PLUGIN='):
            plugins.append(raw[7:].strip())
        elif raw.startswith('DATAPATH='):
            data_path = raw[9:].strip()
        elif raw.startswith('CONTAINER='):
            containers.append(raw[10:].strip())
    return CopyResult(tuple(copied), tuple(missing), tuple(plugins), data_path, tuple(containers))


def read_complete_result(path: str | Path, seq: int) -> CopyResult | None:
    """Return the result only when the script has finished writing it (END=<seq> is last)."""
    p = Path(path)
    try:
        if not p.exists():
            return None
        lines = [x.strip() for x in _read_result_text(p).splitlines() if x.strip()]
    except OSError:
        return None
    if not lines or lines[-1] != f'END={seq}':
        return None
    return parse_copy_result(p)


def install_copy_script(fo4edit_exe: str | Path, bundled_script: str | Path) -> tuple[Path, Path]:
    """Copy the bundled script into xEdit's Edit Scripts folder. Returns (script, scripts_dir)."""
    exe = Path(fo4edit_exe).resolve()
    scripts = exe.parent / 'Edit Scripts'
    scripts.mkdir(parents=True, exist_ok=True)
    script = scripts / SCRIPT_NAME
    shutil.copyfile(bundled_script, script)
    return script, scripts


def _auto_accept_xedit_startup_dialogs(proc: subprocess.Popen) -> tuple[str, ...]:
    """Auto-confirm xEdit startup selectors for this helper process on Windows.

    -autoload is supposed to suppress Module/ModGroup Selection. Some xEdit builds or
    launch environments still show them.  The resource-copy helper always wants the
    current active load order, so accepting the dialog's default OK selection is the
    same semantic choice as -autoload, just without user interaction.
    """
    if os.name != 'nt' or not getattr(proc, 'pid', None):
        return ()
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        EnumChildProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        wanted = ('Module Selection', 'ModGroup Selection')
        accepted = []

        def window_text(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            return buf.value

        def top_cb(hwnd, lparam):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value != proc.pid or not user32.IsWindowVisible(hwnd):
                return True
            title = window_text(hwnd).strip()
            if not any(title.startswith(x) for x in wanted):
                return True

            ok = []

            def child_cb(child, lp):
                if user32.IsWindowVisible(child) and window_text(child).strip().replace('&', '').lower() == 'ok':
                    ok.append(child)
                    return False
                return True

            user32.EnumChildWindows(hwnd, EnumChildProc(child_cb), 0)
            if ok:
                # BM_CLICK activates the actual Delphi OK button; safer than global key injection.
                user32.SendMessageW(ok[0], 0x00F5, 0, 0)
            else:
                # Fallback to Enter on the dialog if a custom xEdit build exposes no child button text.
                user32.PostMessageW(hwnd, 0x0100, 0x0D, 0)  # WM_KEYDOWN / VK_RETURN
                user32.PostMessageW(hwnd, 0x0101, 0x0D, 0)  # WM_KEYUP / VK_RETURN
            accepted.append(title)
            return True

        user32.EnumWindows(EnumWindowsProc(top_cb), 0)
        return tuple(accepted)
    except Exception:
        # Never let best-effort UI compatibility handling break normal -autoload operation.
        return ()


def _close_finished_xedit(proc: subprocess.Popen, *, grace_seconds: float = 1.5) -> bool:
    """Let xEdit exit normally, then close it if script mode remains at the finished UI.

    Some xEdit builds display "You can close this application now." even when -autoexit
    was supplied.  At this point our copy script has already written and closed the result file,
    and it never edits plugins, so terminating the finished helper process is safe.
    Returns True when a fallback terminate/kill was required.
    """
    try:
        proc.wait(timeout=grace_seconds)
        return False
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        return True


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def _session_enabled_by_env() -> bool:
    return os.environ.get(SESSION_ENV, '').strip().lower() not in ('0', 'false', 'off', 'no')


class _SessionLost(Exception):
    def __init__(self, reason: str, returncode: int | None = None):
        super().__init__(reason)
        self.returncode = returncode


class XEditSession:
    """One xEdit process that serves every resource-copy round of a build.

    persistent=True (default): xEdit is launched once; each copy() hands the running
    script a new job and gets the result back in milliseconds.

    persistent=False: one launch per copy(), the 0.2.8.2-and-earlier behaviour. The session
    switches to this automatically if a running xEdit stops answering jobs, so the
    worst case is the old speed, never a different result.
    """

    def __init__(
        self,
        fo4edit_exe: str | Path,
        bundled_script: str | Path,
        staging_root: str | Path,
        *,
        persistent: bool | None = None,
    ):
        self.exe = Path(fo4edit_exe).resolve()
        self.bundled_script = Path(bundled_script)
        self.staging_root = Path(staging_root)
        self.persistent = _session_enabled_by_env() if persistent is None else bool(persistent)
        self.launches = 0
        self.rounds = 0
        self._proc: subprocess.Popen | None = None
        self._scripts: Path | None = None
        self._token = ''
        self._answered = 0  # jobs answered by the current process
        self._watch_stop: threading.Event | None = None
        self._closed = False

    # -- context manager -------------------------------------------------
    def __enter__(self) -> XEditSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    # -- process handling ------------------------------------------------
    def _purge_files(self) -> None:
        if self._scripts is None:
            return
        for p in self._scripts.glob(FILE_PREFIX + '*'):
            if p.name.lower() == SCRIPT_NAME.lower():
                continue
            try:
                p.unlink()
            except OSError:
                pass

    def _stop_dialog_watch(self) -> None:
        if self._watch_stop is not None:
            self._watch_stop.set()
            self._watch_stop = None

    def _start_dialog_watch(self, proc: subprocess.Popen) -> None:
        # -autoload should suppress Module/ModGroup Selection, but some builds still show
        # them. Confirm them from a helper thread so start-up is never left waiting while
        # Python is busy reading the grass cache.
        self._stop_dialog_watch()
        stop = threading.Event()
        self._watch_stop = stop

        def run():
            announced = set()
            while not stop.is_set() and proc.poll() is None:
                for title in _auto_accept_xedit_startup_dialogs(proc):
                    if title not in announced:
                        print(f'[xEdit] auto-confirmed {title}', flush=True)
                        announced.add(title)
                stop.wait(0.10)

        threading.Thread(target=run, name='xedit-dialog-watch', daemon=True).start()

    def _launch(self, first_job=None, *, quit: bool = False, load_order: bool = False) -> None:
        script, scripts = install_copy_script(self.exe, self.bundled_script)
        self._scripts = scripts
        self._purge_files()
        self._token = secrets.token_hex(4)
        self._answered = 0
        write_session_file(scripts / SESSION_NAME, self._token, self.staging_root)
        if first_job is not None:
            write_copy_job(job_path(scripts, self._token, 1), first_job, quit=quit, load_order=load_order)
        # -nobuildrefs: script mode otherwise builds/loads reference info for the whole
        # load order before the script may start. The copy script reads no records, and
        # resource containers are registered before that step, so the winners are identical.
        cmd = [str(self.exe), '-FO4', f'-script:{script}', '-autoload', '-autoexit', '-nobuildrefs']
        self._proc = subprocess.Popen(cmd, cwd=self.exe.parent)
        self.launches += 1
        self._start_dialog_watch(self._proc)

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        """Launch xEdit now so it loads the load order while Python does other work."""
        if self.persistent and not self._closed and self._proc is None:
            print('[xEdit] starting single staging session', flush=True)
            self._launch()

    def _wait_result(self, seq: int) -> CopyResult:
        proc = self._proc
        assert proc is not None and self._scripts is not None
        res = result_path(self._scripts, self._token, seq)
        first = self._answered == 0
        deadline = time.monotonic() + (FIRST_RESULT_TIMEOUT if first else NEXT_RESULT_TIMEOUT)
        interval = 0.10 if first else 0.01
        while time.monotonic() < deadline:
            out = read_complete_result(res, seq)
            if out is not None:
                return out
            rc = proc.poll()
            if rc is not None:
                # The result may have been completed just before the process ended.
                out = read_complete_result(res, seq)
                if out is not None:
                    return out
                raise _SessionLost(f'xEdit resource staging exited with code {rc} without creating {res}', rc)
            time.sleep(interval)
        raise _SessionLost('xEdit resource staging timed out before the copy script produced a result')

    def _finish_one_shot(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        forced = _close_finished_xedit(proc)
        if forced:
            print('[xEdit] pass complete; closed finished xEdit helper automatically', flush=True)
        else:
            rc = proc.returncode
            if rc not in (0, None):
                raise RuntimeError(f'xEdit resource staging failed with exit code {rc}')
            print('[xEdit] pass complete', flush=True)

    # -- public API ------------------------------------------------------
    def load_order(self) -> CopyResult:
        """Ask the running xEdit for its loaded modules (``plugins``) and Data folder (``data_path``)."""
        return self.copy((), allow_missing=True, load_order=True)

    def copy(self, resources, *, allow_missing: bool = False, load_order: bool = False) -> CopyResult:
        if self._closed:
            raise RuntimeError('xEdit staging session is closed')
        requested = sorted({norm_asset(x) for x in resources if norm_asset(x)})
        if not requested and not load_order:
            return CopyResult((), ())
        out = None
        while out is None:
            persistent = self.persistent
            what = 'load order' if load_order and not requested else f'{len(requested)} resource(s)'
            print(f'[xEdit] staging pass {self.rounds + 1}: {what}', flush=True)
            if self._alive() and persistent:
                seq = self._answered + 1
                write_copy_job(job_path(self._scripts, self._token, seq), requested, load_order=load_order)
            else:
                if self._proc is not None:
                    _terminate(self._proc)
                    self._proc = None
                seq = 1
                self._launch(requested, quit=not persistent, load_order=load_order)
            try:
                out = self._wait_result(seq)
            except _SessionLost as e:
                self._stop_dialog_watch()
                if self._proc is not None:
                    _terminate(self._proc)
                    self._proc = None
                timed_out = e.returncode is None
                # A time-out before xEdit ever answered means it never got as far as running
                # the script (for example it is waiting on an error dialog). Launching again
                # would only double the wait, so report it exactly as before.
                if not persistent or (timed_out and self.rounds == 0):
                    if timed_out:
                        raise TimeoutError(str(e)) from None
                    raise RuntimeError(str(e)) from None
                # The running xEdit stopped answering. Nothing is lost: earlier passes are
                # already on disk. Repeat this pass, and do the rest, one launch at a time.
                self.persistent = False
                print(
                    f'[xEdit] single-session staging unavailable ({e}); continuing with one xEdit launch per pass',
                    flush=True,
                )
        self._stop_dialog_watch()
        self._answered = seq
        self.rounds += 1
        if not self.persistent:
            self._finish_one_shot()
        if out.missing and not allow_missing:
            raise FileNotFoundError('xEdit could not resolve: ' + ', '.join(out.missing[:20]))
        return out

    def close(self) -> None:
        """End the session: tell the script to quit and let xEdit exit."""
        if self._closed:
            return
        self._closed = True
        self._stop_dialog_watch()
        proc = self._proc
        self._proc = None
        try:
            if proc is None or proc.poll() is not None:
                return
            if self._answered == 0:
                # Started but never used (nothing needed staging): no need to wait for it to load.
                _terminate(proc)
                return
            seq = self._answered + 1
            write_copy_job(job_path(self._scripts, self._token, seq), (), quit=True)
            res = result_path(self._scripts, self._token, seq)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and proc.poll() is None and read_complete_result(res, seq) is None:
                time.sleep(0.01)
            forced = _close_finished_xedit(proc)
            rc = proc.returncode
            if forced:
                print('[xEdit] staging complete; closed finished xEdit helper automatically', flush=True)
            elif rc not in (0, None):
                print(f'[xEdit] staging complete (xEdit exit code {rc})', flush=True)
            else:
                print('[xEdit] staging complete', flush=True)
        finally:
            self._purge_files()
            if self.rounds:
                print(f'[xEdit] {self.rounds} staging pass(es) used {self.launches} xEdit launch(es)', flush=True)

    def abort(self) -> None:
        """Stop xEdit immediately after an error elsewhere in staging."""
        self._closed = True
        self._stop_dialog_watch()
        proc = self._proc
        self._proc = None
        try:
            if proc is not None:
                _terminate(proc)
        finally:
            self._purge_files()


def open_copy_session(fo4edit_exe: str | Path, bundled_script: str | Path, staging_root: str | Path) -> XEditSession:
    return XEditSession(fo4edit_exe, bundled_script, staging_root)
