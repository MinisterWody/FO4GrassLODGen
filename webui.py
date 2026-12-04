#!/usr/bin/env python3
"""Small local browser UI for FO4GrassLODGen.

The server binds to 127.0.0.1 only. Builds are executed by the installed CLI in a
subprocess, so the WebUI does not implement or duplicate generation logic. The live
texture preview and mesh statistics are drawn from the events that subprocess reports.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import re
import os
import struct
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from PIL import Image

from fo4grasslod import __version__
from fo4grasslod.tool_paths import discover_tool_paths, texconv_for_xlodgen
from fo4grasslod.filters import DEFAULT_BYPASS_MODEL_TOKENS
from fo4grasslod import viewerdata
from fo4grasslod.gamelight import LIGHTING_FILE
from fo4grasslod import visual as visual_options
from fo4grasslod.canvas_opt import TRIANGLE_ALLOWANCE as DEFAULT_TRIANGLE_ALLOWANCE
from fo4grasslod import defaults as shipped
from fo4grasslod.grasscull import CULL_LEVELS
from fo4grasslod.quality import QUALITIES, QUALITY_LABELS
from fo4grasslod.dds import dds_layout, decode_dds_level
from fo4grasslod import worldspaces
from fo4grasslod.gid import WORLDSPACE, discover_gid_files

APP_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = APP_DIR / "webui_settings.json"
OUTPUT_DIR = APP_DIR / "Output"
PROGRESS_PREFIX = "@@FO4GRASSLOD_PROGRESS "
EVENT_PREFIX = "@@FO4GRASSLOD_EVENT "
MAX_EVENTS = 50_000
# Job ids stay unique across WebUI restarts, so a page left open never mistakes a new
# build for the one it was showing.
_BOOT_TOKEN = f"{time.time_ns():x}"


def _runtime_texture_file(resource, location=None) -> Path | None:
    """Local file of a runtime texture resource such as ``textures\\terrain\\...\\x.dds``.

    With Build atlas the models' own textures are baked into the preview folder
    (``location`` 'preview'); the Runtime folder holds the atlas."""
    if not isinstance(resource, str):
        return None
    parts = resource.replace("/", "\\").split("\\")
    if len(parts) < 2 or parts[0].lower() != "textures" or not parts[-1].lower().endswith(".dds"):
        return None
    if any(not part or part in (".", "..") or ":" in part or "\0" in part for part in parts):
        return None
    root = OUTPUT_DIR / "_staging" / "Preview" if location == "preview" else OUTPUT_DIR / "Runtime"
    return root.joinpath(*parts)


class JobState:
    def __init__(self):
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.state = "idle"
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self.progress = {"phase": "idle", "percent": 0.0, "message": "Ready"}
        self.logs: list[str] = []
        self.exit_code: int | None = None
        self.output: str | None = None
        self.command: list[str] = []
        # 'build' or 'pack' (Clean up and pack): the words of the closing message
        self.kind = "build"
        self.job_seq = 0
        self.job_id = f"{_BOOT_TOKEN}-0"
        # What the build reported for the live panels, in order, and the textures it
        # wrote (file name -> local path). Both belong to the current job only.
        self.events: list[dict] = []
        self.textures: dict[str, Path] = {}

    def begin_job(self) -> None:
        """Start a new job's event stream. Call with the lock held."""
        self.job_seq += 1
        self.job_id = f"{_BOOT_TOKEN}-{self.job_seq}"
        self.events = []
        self.textures = {}

    def add_event(self, event: dict) -> None:
        with self.lock:
            if len(self.events) >= MAX_EVENTS:
                return
            if event.get("type") == "texture":
                name = event.get("file")
                path = _runtime_texture_file(event.get("texture"), event.get("location"))
                if path is None or path.name != name:
                    return
                self.textures[name] = path
            self.events.append(event)

    def texture_path(self, name: str) -> Path | None:
        with self.lock:
            return self.textures.get(name)

    def append_log(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 2500:
                del self.logs[:500]

    def snapshot(self, since: int = 0, job: str | None = None) -> dict:
        """Current state plus the events a page has not seen yet.

        A page passes the job id and event count it already has. It gets the events
        after that, or all of them when it is showing a different job.
        """
        with self.lock:
            start = since if job == self.job_id and 0 <= since <= len(self.events) else 0
            return {
                "state": self.state,
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "progress": dict(self.progress),
                "logs": list(self.logs[-600:]),
                "exit_code": self.exit_code,
                "output": self.output,
                "command": list(self.command),
                "job_id": self.job_id,
                "events_from": start,
                "events": self.events[start:],
            }


JOB = JobState()


def _clean_path(value) -> str:
    s = str(value or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def _is_windows() -> bool:
    return os.name == "nt"


BASE_SIZES = (16, 32, 64, 128, 256, 512)
DEFAULT_BASE_SIZE = shipped.BASE_SIZE
DEFAULT_QUALITY = shipped.QUALITY
DEFAULT_DETAIL_STRENGTH = shipped.DETAIL_STRENGTH
DEFAULT_LOD_GRASS_BRIGHTNESS = shipped.LOD_GRASS_BRIGHTNESS
TRIANGLE_ALLOWANCE_MIN = 1.0
TRIANGLE_ALLOWANCE_MAX = 2.0
WORKER_RAM_RESERVE_DEFAULT = 20.0
WORKER_RAM_RESERVE_MIN = 0.0
WORKER_RAM_RESERVE_MAX = 90.0
DETAIL_STRENGTH_MIN = 0.0
DETAIL_STRENGTH_MAX = 3.0
LOD_GRASS_BRIGHTNESS_MIN = 10.0
LOD_GRASS_BRIGHTNESS_MAX = 160.0


def _base_size(data: dict, *, strict: bool) -> int:
    """Billboard base size from a settings/request dict."""
    raw = data.get("base_size")
    if raw in (None, ""):
        return DEFAULT_BASE_SIZE
    try:
        value = int(str(raw).strip())
    except ValueError:
        value = None
    if value in BASE_SIZES:
        return value
    if strict:
        raise ValueError("Texture size must be one of " + ", ".join(str(x) for x in BASE_SIZES) + ".")
    return DEFAULT_BASE_SIZE


def _quality(data: dict, *, strict: bool) -> str:
    """Quality from a settings/request dict (the default when it has none)."""
    raw = data.get("quality")
    if raw in (None, ""):
        return DEFAULT_QUALITY
    value = str(raw).strip().lower()
    if value in QUALITIES:
        return value
    if strict:
        raise ValueError("Quality must be one of " + ", ".join(q.capitalize() for q in QUALITIES) + ".")
    return DEFAULT_QUALITY


def _cull_grass(data: dict, *, strict: bool = False) -> str:
    """Grass cache culling's level from a settings/request dict: off, light, medium or strong
    (the default when it has none). Settings saved before 0.2.9.82 have three switches instead:
    culling, Sealed spaces and Hidden grass, which give the matching level."""
    raw = data.get("cull_grass")
    if raw in (None, ""):
        return shipped.CULL_GRASS
    value = str(raw).strip().lower()
    if value in CULL_LEVELS:
        return value
    if isinstance(raw, bool) or value in {"1", "0", "true", "false", "yes", "no", "on"}:
        if not _as_bool(raw):
            return "off"
        if not _as_bool(data.get("cull_sealed"), False):
            return "light"
        return "strong" if _as_bool(data.get("cull_hidden"), False) else "medium"
    if strict:
        raise ValueError("Grass cache culling must be Off, Light, Medium or Strong.")
    return shipped.CULL_GRASS


def _load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    discovered = discover_tool_paths(APP_DIR, data)
    for kind in ("fo4edit", "xlodgen", "texconv"):
        data[kind] = discovered.get(kind, "")
    if "use_texconv" not in data:
        data["use_texconv"] = bool(data["texconv"])
    elif not data["texconv"]:
        data["use_texconv"] = False
    data["base_size"] = _base_size(data, strict=False)
    data["quality"] = _quality(data, strict=False)
    data["skip_generation"] = _skip_keywords(data)
    data["triangle_allowance"] = _triangle_allowance(data, strict=False)
    data["worker_ram_reserve"] = _worker_ram_reserve(data, strict=False)
    data["detail_strength"] = _detail_strength(data, strict=False)
    data["lod_grass_brightness"] = _lod_grass_brightness(data, strict=False)
    # Grass cache culling is on by default; settings saved before it (they have no
    # LOD density) still carry the old default, off, and get today's.
    if "lod_density" not in data:
        data["cull_grass"] = shipped.CULL_GRASS
    data["cull_grass"] = _cull_grass(data)
    data.pop("cull_sealed", None)
    data.pop("cull_hidden", None)
    # the Rust code setting was saved as 'native' before
    if "rust" not in data and "native" in data:
        data["rust"] = data["native"]
    data.pop("native", None)
    # Settings saved before a default changed hold the old default, which moves to the
    # new one once; a setting chosen after the change is kept.
    saved_with = _version_key(data.get("pipeline_defaults"))
    if saved_with < (0, 2, 9, 51):
        # the own pipeline became the default: 'check' was the old default
        if str(data.get("resource_reader") or "check").strip().lower() == "check":
            data["resource_reader"] = "own"
        if str(data.get("rust") or "check").strip().lower() == "check":
            data["rust"] = "on"
    if saved_with < (0, 2, 9, 64):
        # the GPU renderer became the default: 'cpu' was the old default
        if str(data.get("renderer") or "cpu").strip().lower() == "cpu":
            data["renderer"] = "gpu"
    data["pipeline_defaults"] = PIPELINE_DEFAULTS
    data["renderer"] = _renderer(data)
    data["resource_reader"] = _resource_reader(data)
    data["rust"] = _rust(data)
    try:
        data["worldspaces"] = list(_worldspaces(data))
    except ValueError:
        data["worldspaces"] = [WORLDSPACE]
    data["world_options"] = _world_options(data)
    data.update(visual_options.from_mapping(data, strict=False).to_dict())
    # keys of old settings files that nothing reads (texture_quality: 0.2.8.10 and before,
    # orthogonal_views: 0.2.9.3 and before)
    data.pop("texture_quality", None)
    data.pop("orthogonal_views", None)
    return data


def _as_bool(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _triangle_allowance(data: dict, *, strict: bool) -> float:
    raw = data.get("triangle_allowance")
    if raw in (None, ""):
        return DEFAULT_TRIANGLE_ALLOWANCE
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        value = None
    if value is not None and TRIANGLE_ALLOWANCE_MIN <= value <= TRIANGLE_ALLOWANCE_MAX:
        return round(value, 2)
    if strict:
        raise ValueError(
            f"Triangle allowance must be between {TRIANGLE_ALLOWANCE_MIN:.2f} and {TRIANGLE_ALLOWANCE_MAX:.2f}."
        )
    return DEFAULT_TRIANGLE_ALLOWANCE


def _worker_ram_reserve(data: dict, *, strict: bool) -> float:
    raw = data.get("worker_ram_reserve")
    if raw in (None, ""):
        return WORKER_RAM_RESERVE_DEFAULT
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        value = None
    if value is not None and WORKER_RAM_RESERVE_MIN <= value <= WORKER_RAM_RESERVE_MAX:
        return round(value, 1)
    if strict:
        raise ValueError(f"RAM reserve must be between {WORKER_RAM_RESERVE_MIN:g}% and {WORKER_RAM_RESERVE_MAX:g}%.")
    return WORKER_RAM_RESERVE_DEFAULT


def _detail_strength(data: dict, *, strict: bool) -> float:
    raw = data.get("detail_strength")
    if raw in (None, ""):
        return DEFAULT_DETAIL_STRENGTH
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        value = None
    if value is not None and DETAIL_STRENGTH_MIN <= value <= DETAIL_STRENGTH_MAX:
        return round(value, 2)
    if strict:
        raise ValueError(f"Detail strength must be between {DETAIL_STRENGTH_MIN:g} and {DETAIL_STRENGTH_MAX:g}.")
    return DEFAULT_DETAIL_STRENGTH


def _lod_grass_brightness(data: dict, *, strict: bool) -> float:
    raw = data.get("lod_grass_brightness")
    if raw in (None, ""):
        return DEFAULT_LOD_GRASS_BRIGHTNESS
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        value = None
    if value is not None and LOD_GRASS_BRIGHTNESS_MIN <= value <= LOD_GRASS_BRIGHTNESS_MAX:
        return round(value, 1)
    if strict:
        raise ValueError(f"Brightness must be between {LOD_GRASS_BRIGHTNESS_MIN:g}% and {LOD_GRASS_BRIGHTNESS_MAX:g}%.")
    return DEFAULT_LOD_GRASS_BRIGHTNESS


def _skip_keywords(data: dict) -> list[str]:
    raw = data.get("skip_generation")
    if raw is None:
        values = DEFAULT_BYPASS_MODEL_TOKENS
    elif isinstance(raw, (list, tuple)):
        values = raw
    else:
        values = str(raw).replace(";", ",").replace("\n", ",").split(",")
    out = []
    seen = set()
    for value in values:
        token = str(value).strip().lower()
        if not token or token in seen:
            continue
        if len(token) > 128:
            raise ValueError("Skip-generation keywords must be 128 characters or fewer.")
        seen.add(token)
        out.append(token)
    if len(out) > 128:
        raise ValueError("Skip generation supports at most 128 keywords.")
    return out


def _renderer(data: dict) -> str:
    """Where the billboard renders run: 'gpu' (default) or 'cpu'."""
    value = str(data.get("renderer") or "gpu").strip().lower()
    return value if value in ("cpu", "gpu") else "gpu"


# The version whose defaults the saved settings hold. 0.2.9.51: the own pipeline (the own
# reader and the Rust code agreed with xEdit and Python in every part checked). 0.2.9.64: the
# GPU renderer. Settings saved before a change carry the old default.
PIPELINE_DEFAULTS = "0.2.9.64"


def _version_key(value) -> tuple:
    """'0.2.9.51' as (0, 2, 9, 51); anything else (not saved, or unreadable) as ()."""
    try:
        return tuple(int(part) for part in str(value).strip().split("."))
    except ValueError:
        return ()


def _resource_reader(data: dict) -> str:
    """Where the game files come from: 'own', 'check' or 'xedit'."""
    value = str(data.get("resource_reader") or "own").strip().lower()
    return value if value in ("check", "own", "xedit") else "own"


def _rust(data: dict) -> str:
    """The Rust code: 'on', 'check' or 'off'."""
    value = str(data.get("rust") or "on").strip().lower()
    return value if value in ("check", "on", "off") else "on"


def _save_settings(data: dict) -> None:
    allowed = {k: _clean_path(data.get(k)) for k in ("fo4edit", "xlodgen", "texconv", "gids", "workers")}
    if not allowed["workers"]:
        allowed["workers"] = "auto"
    allowed["use_texconv"] = _as_bool(data.get("use_texconv"), False)
    allowed["renderer"] = _renderer(data)
    try:
        allowed["worldspaces"] = list(_worldspaces(data))
    except ValueError:
        allowed["worldspaces"] = [WORLDSPACE]
    allowed["world_options"] = _world_options(data)
    allowed["resource_reader"] = _resource_reader(data)
    allowed["rust"] = _rust(data)
    allowed["pipeline_defaults"] = PIPELINE_DEFAULTS
    allowed["quality"] = _quality(data, strict=False)
    allowed["adaptive_geometry"] = _as_bool(data.get("adaptive_geometry"), True)
    allowed["generate_gid"] = _as_bool(data.get("generate_gid"), False)
    allowed["cull_grass"] = _cull_grass(data)
    allowed["skip_generation"] = _skip_keywords(data)
    allowed["triangle_allowance"] = _triangle_allowance(data, strict=False)
    allowed["worker_ram_reserve"] = _worker_ram_reserve(data, strict=False)
    allowed["detail_strength"] = _detail_strength(data, strict=False)
    allowed["lod_grass_brightness"] = _lod_grass_brightness(data, strict=False)
    allowed.update(visual_options.from_mapping(data, strict=False).to_dict())
    allowed["base_size"] = _base_size(data, strict=False)
    try:
        SETTINGS_FILE.write_text(json.dumps(allowed, indent=2) + "\n", encoding="utf-8")
    except OSError as e:  # (the build still runs; the settings are not remembered)
        print(f"WARNING: the settings could not be saved to {SETTINGS_FILE} ({e})", flush=True)


def _browse_initial_directory(kind: str, current: str = "", xlodgen: str = "") -> str:
    """Best existing folder to open for a browse dialog."""
    candidates: list[Path] = []
    if current:
        p = Path(current).expanduser()
        candidates.append(p if p.is_dir() else p.parent)
    if kind == "texconv" and xlodgen:
        x = Path(xlodgen).expanduser()
        if x.is_file():
            candidates.extend((x.parent / "Edit Scripts", x.parent))
    for p in candidates:
        try:
            if p.is_dir():
                return str(p.resolve())
        except OSError:
            pass
    return ""


def _browse_windows(kind: str, current: str = "", xlodgen: str = "") -> str:
    if not _is_windows():
        return ""
    initial = _browse_initial_directory(kind, current, xlodgen)
    common = r'''
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$initial = [Environment]::GetEnvironmentVariable('FO4GRASSLOD_BROWSE_DIR')
'''
    if kind == "gids":
        script = (
            common
            + r'''
$d = New-Object System.Windows.Forms.FolderBrowserDialog
$d.Description = 'Select grass cache folder containing Commonwealth*.gid'
if ($initial -and (Test-Path -LiteralPath $initial -PathType Container)) { $d.SelectedPath = $initial }
if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($d.SelectedPath) }
'''
        )
    elif kind == "xlodgen":
        script = (
            common
            + r'''
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Filter = '64-bit xLODGen executables (xLODGenx64.exe;FO4LODGenx64.exe)|xLODGenx64.exe;FO4LODGenx64.exe|Executable files (*.exe)|*.exe|All files (*.*)|*.*'
$d.CheckFileExists = $true
if ($initial -and (Test-Path -LiteralPath $initial -PathType Container)) { $d.InitialDirectory = $initial }
if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($d.FileName) }
'''
        )
    elif kind == "texconv":
        script = (
            common
            + r'''
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Filter = '64-bit texconv (Texconvx64.exe)|Texconvx64.exe|Executable files (*.exe)|*.exe|All files (*.*)|*.*'
$d.CheckFileExists = $true
if ($initial -and (Test-Path -LiteralPath $initial -PathType Container)) { $d.InitialDirectory = $initial }
if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($d.FileName) }
'''
        )
    else:
        script = (
            common
            + r'''
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Filter = '64-bit xEdit executables (FO4Edit64.exe;xEdit64.exe)|FO4Edit64.exe;xEdit64.exe|Executable files (*.exe)|*.exe|All files (*.*)|*.*'
$d.CheckFileExists = $true
if ($initial -and (Test-Path -LiteralPath $initial -PathType Container)) { $d.InitialDirectory = $initial }
if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($d.FileName) }
'''
        )
    try:
        env = os.environ.copy()
        env["FO4GRASSLOD_BROWSE_DIR"] = initial
        cp = subprocess.run(
            ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=120,
            env=env,
        )
        return cp.stdout.strip()
    except Exception:
        return ""


def _validate_payload(data: dict) -> tuple[list[str], str]:
    fo4edit_raw = _clean_path(data.get("fo4edit"))
    xlodgen_raw = _clean_path(data.get("xlodgen"))
    texconv_raw = _clean_path(data.get("texconv"))
    use_texconv = _as_bool(data.get("use_texconv"), False)
    gids_raw = _clean_path(data.get("gids"))
    generate_gid = _as_bool(data.get("generate_gid"), False)
    # Grass cache culling's level (Strong by default), only with a generated cache.
    cull_grass = _cull_grass(data, strict=True)
    workers_raw = _clean_path(data.get("workers")) or "auto"
    quality = _quality(data, strict=True)
    adaptive_geometry = _as_bool(data.get("adaptive_geometry"), True)
    skip_generation = _skip_keywords(data)
    triangle_allowance = _triangle_allowance(data, strict=True)
    worker_ram_reserve = _worker_ram_reserve(data, strict=True)
    detail_strength = _detail_strength(data, strict=True)
    lod_grass_brightness = _lod_grass_brightness(data, strict=True)
    visual = visual_options.from_mapping(data, strict=True)
    base_size = _base_size(data, strict=True)
    if not fo4edit_raw:
        raise ValueError("Choose FO4Edit/xEdit executable.")
    if not gids_raw and not generate_gid:
        raise ValueError("Choose the Grass cache folder under Directories, or tick Generate from load order.")
    fo4edit = Path(fo4edit_raw).expanduser()
    xlodgen = Path(xlodgen_raw).expanduser() if xlodgen_raw else None
    texconv = Path(texconv_raw).expanduser() if texconv_raw else None
    gids = Path(gids_raw).expanduser() if gids_raw else None
    output = OUTPUT_DIR
    if workers_raw.lower() != "auto":
        try:
            if int(workers_raw) < 1:
                raise ValueError
        except Exception:
            raise ValueError("CPU workers must be Auto or a positive integer.") from None

    if not fo4edit.is_file() or fo4edit.suffix.lower() != ".exe":
        raise ValueError("FO4Edit must be an existing .exe file.")
    if xlodgen is not None and (not xlodgen.is_file() or xlodgen.suffix.lower() != ".exe"):
        raise ValueError("xLODGen must be an existing .exe file, or leave the path empty to skip automatic launch.")
    if use_texconv:
        if texconv is None:
            raise ValueError("Choose the 64-bit texconv executable or untick texconv compression.")
        if not texconv.is_file() or texconv.suffix.lower() != ".exe":
            raise ValueError("texconv must be an existing .exe file.")
        if not _is_windows():
            raise ValueError("texconv.exe can only be used on Windows. Untick it to use the built-in encoders.")
    worlds = _worldspaces(data)
    if not generate_gid:
        if not gids.is_dir():
            raise ValueError("Grass cache path must be an existing folder.")
        if not any(discover_gid_files(gids, w).files for w in worlds):
            names = ", ".join(f"{w}*.gid" for w in worlds)
            raise ValueError(f"No {names} files were found under the selected grass cache folder.")
    output.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "fo4grasslod",
        "--fo4edit",
        str(fo4edit.resolve()),
        "--workers",
        workers_raw,
        "--worker-ram-reserve",
        f"{worker_ram_reserve:g}",
        "--base-size",
        str(base_size),
        "--quality",
        quality,
        "--skip-generation",
        ",".join(skip_generation),
        "--triangle-allowance",
        f"{triangle_allowance:.2f}",
        "--detail-strength",
        f"{detail_strength:g}",
        "--lod-grass-brightness",
        f"{lod_grass_brightness:g}",
        *visual_options.cli_arguments(visual),
        "--progress-json",
    ]
    if xlodgen is not None:
        cmd += ["--xlodgen", str(xlodgen.resolve())]
    if use_texconv and texconv is not None:
        cmd += ["--texconv", str(texconv.resolve())]
    if not adaptive_geometry:
        cmd.append("--no-adaptive-geometry")
    if generate_gid:
        cmd.append("--generate-gid")
    else:
        cmd[5:5] = ["--gids", str(gids.resolve())]
    if generate_gid:
        # The CLI picks up GrassCull.ini from the tool folder when it exists.
        cmd += ["--cull-grass", cull_grass]
    cmd += ["--renderer", _renderer(data)]
    cmd += ["--resource-reader", _resource_reader(data)]
    cmd += ["--rust", _rust(data)]
    if worlds != (WORLDSPACE,):
        cmd += ["--worldspaces", ",".join(worlds)]
    return cmd, str(output.resolve())


def _worldspaces(data: dict) -> tuple[str, ...]:
    """The ticked worldspaces (editor IDs); the Commonwealth when none is given."""
    value = data.get("worldspaces")
    if value is not None and not isinstance(value, (list, tuple, str)):
        raise ValueError("Worldspaces must be a list of editor IDs.")
    if isinstance(value, (list, tuple)) and len(value) > 64:
        raise ValueError("Pick at most 64 worldspaces.")
    if isinstance(value, (list, tuple)) and not value:
        raise ValueError("Tick at least one worldspace.")
    return worldspaces.normalize_selection(value)


def _world_options(data: dict) -> list[dict]:
    """The worldspaces the list shows (as Detect found them), kept with the settings."""
    out = []
    for item in data.get("world_options") or []:
        if not isinstance(item, dict):
            continue
        try:
            (edid,) = worldspaces.normalize_selection([item.get("edid")])
        except ValueError:
            continue
        children = [c for c in item.get("children") or [] if isinstance(c, str)][:64]
        out.append({"edid": edid, "name": str(item.get("name") or edid)[:80], "children": children})
    return out[:64]


def _texture_log_line(event: dict) -> str | None:
    """Compact human-readable line for a texture whose final card is fitted."""
    if event.get("type") != "mesh":
        return None
    name = event.get("file")
    width, height = event.get("width"), event.get("height")
    if not isinstance(name, str) or not isinstance(width, int) or not isinstance(height, int):
        return None
    geometry = "Triangle" if event.get("vertices") == 3 else "Quad"
    return f"{name} | {width}×{height} | {geometry}"


def _consume_line(line: str) -> None:
    """Route one line of build output: progress, a live-panel event, or the log."""
    for prefix in (PROGRESS_PREFIX, EVENT_PREFIX):
        # The marker normally starts the line. If ordinary output was cut off in front
        # of it, that text still goes to the log and the payload is still used.
        at = line.find(prefix)
        if at < 0:
            continue
        try:
            payload = json.loads(line[at + len(prefix) :])
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if at:
            JOB.append_log(line[:at])
        if prefix == PROGRESS_PREFIX:
            with JOB.lock:
                JOB.progress = payload
        else:
            JOB.add_event(payload)
            texture_line = _texture_log_line(payload)
            if texture_line:
                JOB.append_log(texture_line)
        return
    JOB.append_log(line)


def _reader_thread(proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    with proc.stdout:
        for raw in proc.stdout:
            _consume_line(raw.rstrip("\r\n"))

    code = proc.wait()
    with JOB.lock:
        JOB.exit_code = code
        JOB.ended_at = time.time()
        JOB.process = None
        what = "Packing" if JOB.kind == "pack" else "Build"
        if JOB.state == "stopping":
            JOB.state = "stopped"
            JOB.progress = {"phase": "stopped", "percent": JOB.progress.get("percent", 0), "message": f"{what} stopped"}
        elif code == 0:
            JOB.state = "complete"
            # Keep the job's own closing message (it says whether the xLODGen handoff worked,
            # or what was packed).
            last = JOB.progress.get("message") if JOB.progress.get("phase") == "complete" else None
            JOB.progress = {"phase": "complete", "percent": 100.0, "message": last or f"{what} complete"}
        else:
            JOB.state = "error"
            last = JOB.progress.get("message") if JOB.progress.get("phase") == "error" else None
            JOB.progress = {
                "phase": "error",
                "percent": JOB.progress.get("percent", 0),
                "message": last or f"{what} failed (exit code {code})",
            }


def _build_environment() -> dict[str, str]:
    """The build's environment: this one, with the build's output in UTF-8, as it is read.

    Python 3.11 to 3.14 on Windows write to a pipe in the ANSI code page (cp1250 on Polish
    Windows), so letters outside ASCII came out garbled in the log, and a character outside
    that code page stopped the build with UnicodeEncodeError. (3.15 writes UTF-8 already.)"""
    return {**os.environ, "PYTHONIOENCODING": "utf-8:backslashreplace"}


def _start_job(data: dict) -> None:
    cmd, output = _validate_payload(data)
    with JOB.lock:
        if JOB.process is not None:
            raise ValueError("A build is already running.")
        JOB.state = "running"
        JOB.started_at = time.time()
        JOB.ended_at = None
        JOB.exit_code = None
        JOB.output = output
        JOB.command = list(cmd)
        JOB.kind = "build"
        JOB.logs = []
        JOB.begin_job()
        JOB.progress = {"phase": "starting", "percent": 0.0, "message": "Starting build"}
    _save_settings(data)
    _launch(cmd)


def _launch(cmd: list[str]) -> None:
    """Run ``cmd`` as the current job; its output feeds the log, progress and events."""
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=APP_DIR,
            env=_build_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        with JOB.lock:
            JOB.state = "error"
            JOB.ended_at = time.time()
            JOB.process = None
        raise
    with JOB.lock:
        JOB.process = proc
    threading.Thread(target=_reader_thread, args=(proc,), daemon=True).start()


def _pack_command(data: dict) -> list[str]:
    """Clean up and pack: ``python -m fo4grasslod.pack`` for the Output folder. The grass cache
    when Output\\Runtime\\Grass has none: the generated one with Cache generation, else the
    Grass cache folder."""
    xlodgen = _clean_path(data.get("xlodgen"))
    if xlodgen and (not Path(xlodgen).expanduser().is_file() or Path(xlodgen).suffix.lower() != ".exe"):
        raise ValueError("xLODGen must be an existing .exe file, or leave the path empty.")
    if not (OUTPUT_DIR / "Runtime").is_dir():
        raise ValueError("There is nothing to pack yet: build the LOD and run xLODGen first.")
    cmd = [sys.executable, "-m", "fo4grasslod.pack", "--output", str(OUTPUT_DIR), "--json-progress"]
    if xlodgen:
        cmd += ["--xlodgen", str(Path(xlodgen).expanduser().resolve())]
    if data.get("generate_gid"):
        grass = OUTPUT_DIR / "_staging" / "GeneratedGrass"
    else:
        grass = Path(_clean_path(data.get("gids"))).expanduser() if _clean_path(data.get("gids")) else None
    if grass is not None:
        cmd += ["--grass", str(grass)]
    return cmd


def _start_pack_job(data: dict) -> None:
    """Clean up and pack, as a job: the build's live panels stay, its log goes on below."""
    cmd = _pack_command(data)
    with JOB.lock:
        if JOB.process is not None:
            raise ValueError("Wait until the build has finished.")
        JOB.state = "running"
        JOB.started_at = time.time()
        JOB.ended_at = None
        JOB.exit_code = None
        JOB.command = list(cmd)
        JOB.kind = "pack"
        if JOB.logs:
            JOB.logs.append("")
        JOB.logs.append("---- Clean up and pack ----")
        JOB.progress = {"phase": "starting", "percent": 0.0, "message": "Starting to pack"}
    _launch(cmd)


def _stop_job() -> None:
    with JOB.lock:
        proc = JOB.process
        if proc is None:
            return
        JOB.state = "stopping"
    try:
        if _is_windows():
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=15,
            )
        else:
            proc.terminate()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _texture_png(name: str, mip: int = 0) -> bytes:
    """A generated billboard texture as PNG, for the preview panel and the 3D preview.

    Only textures the current build reported are served, read from where it wrote them.
    Pillow decodes the base level of both the built-in DXT5 and the texconv BC7 files;
    ``mip`` above 0 cuts that level out of the file first (``dds.decode_dds_level``).
    """
    path = JOB.texture_path(name)
    if path is None:
        raise FileNotFoundError(name)
    if mip:
        rgba = decode_dds_level(path.read_bytes(), int(mip))
    else:
        with Image.open(path, formats=["DDS"]) as im:
            im.load()
            rgba = im.convert("RGBA")
    out = io.BytesIO()
    rgba.save(out, format="PNG", compress_level=3)
    return out.getvalue()


def _texture_mips(name: str) -> dict:
    """The mip levels of a reported texture: format and the size of every level."""
    path = JOB.texture_path(name)
    if path is None:
        raise FileNotFoundError(name)
    layout = dds_layout(path.read_bytes())
    return {
        "file": name,
        "format": layout.format,
        "levels": [{"level": lv.level, "width": lv.width, "height": lv.height} for lv in layout.levels],
    }


def _viewer_root() -> Path:
    return OUTPUT_DIR / "_staging" / "Preview"


def _viewer_aux(name: str, kind: str) -> bytes:
    """One of a reported texture's two lit-preview images (viewerdata.py): 'nd' or 'sp'."""
    if JOB.texture_path(name) is None:
        raise FileNotFoundError(name)
    return viewerdata.aux_path(_viewer_root(), name, kind).read_bytes()


# Textures made again for the preview's Texture look settings: (job, file, settings) -> body.
_LOOK_CACHE: collections.OrderedDict = collections.OrderedDict()
_LOOK_CACHE_SIZE = 12
_LOOK_LOCK = threading.Lock()
# Query name -> (setting, how it is read): the Texture look settings the preview can change.
_LOOK_QUERY = (
    ("ds", "detail_strength"),
    ("br", "lod_grass_brightness"),
    ("tr", "tint_r"),
    ("tg", "tint_g"),
    ("tb", "tint_b"),
    ("bd", "base_darkening"),
    ("dh", "darkening_height"),
    ("ac", "alpha_cutoff"),
    ("te", "terrain_brightness"),
    ("ab", "alpha_boost"),
    ("rf", "brightness_reference"),
    ("ao", "ambient_occlusion"),
    ("md", "middle_darkening"),
    ("mw", "middle_width"),
)


def _texture_look(query: dict) -> viewerdata.TextureLook:
    """The Texture look settings of a preview request, checked like the form's own."""
    v = {}
    for short, name in _LOOK_QUERY:
        raw = query.get(short, [""])[0]
        if raw == "":
            raise ValueError(f"missing {name}")
        if name == "detail_strength":
            v[name] = _detail_strength({name: raw}, strict=True)
        elif name == "lod_grass_brightness":
            v[name] = _lod_grass_brightness({name: raw}, strict=True)
        else:
            v[name] = visual_options.coerce(name, raw, strict=True)
    return viewerdata.TextureLook(
        v["detail_strength"],
        v["lod_grass_brightness"],
        (v["tint_r"], v["tint_g"], v["tint_b"]),
        v["base_darkening"],
        v["darkening_height"],
        int(round(v["alpha_cutoff"])),
        v["terrain_brightness"],
        v["alpha_boost"],
        v["brightness_reference"],
        v["ambient_occlusion"],
        v["middle_darkening"],
        v["middle_width"],
    )


def _viewer_look(name: str, look: viewerdata.TextureLook) -> bytes:
    """A reported texture made again with other Texture look settings (viewerdata.rebake_diffuse),
    every mip level, uncompressed: 'FGLK', the level count, each level's width and height
    (uint32, little-endian), then the levels' RGBA bytes one after the other."""
    if JOB.texture_path(name) is None:
        raise FileNotFoundError(name)
    # (a texture written again during the build has a new look source: a new key)
    source = viewerdata.look_path(_viewer_root(), name)
    key = (JOB.job_id, name, look, source.stat().st_mtime_ns if source.is_file() else 0)
    with _LOOK_LOCK:
        body = _LOOK_CACHE.get(key)
        if body is not None:
            _LOOK_CACHE.move_to_end(key)
            return body
    levels = viewerdata.rebake_diffuse(_viewer_root(), name, look)
    head = b"FGLK" + struct.pack("<I", len(levels))
    head += b"".join(struct.pack("<II", lv.shape[1], lv.shape[0]) for lv in levels)
    body = head + b"".join(lv.tobytes() for lv in levels)
    with _LOOK_LOCK:
        _LOOK_CACHE[key] = body
        while len(_LOOK_CACHE) > _LOOK_CACHE_SIZE:
            _LOOK_CACHE.popitem(last=False)
    return body


def _source_texture_file(resource) -> Path:
    """Staged file of a source texture resource (``textures\\...\\x.dds``), for the lit preview."""
    if not isinstance(resource, str):
        raise FileNotFoundError(resource)
    parts = resource.replace("/", "\\").split("\\")
    if len(parts) < 2 or parts[0].lower() != "textures" or not parts[-1].lower().endswith(".dds"):
        raise FileNotFoundError(resource)
    if any(not part or part in (".", "..") or ":" in part or "\0" in part for part in parts):
        raise FileNotFoundError(resource)
    path = (OUTPUT_DIR / "_staging").joinpath(*parts)
    if not path.is_file():
        raise FileNotFoundError(resource)
    return path


def _source_texture_mips(resource) -> dict:
    """The mip levels of a source texture the lit preview uses for the real grass: the file's
    own, from the first no larger than 1024 on its long side (enough for the preview)."""
    layout = dds_layout(_source_texture_file(resource).read_bytes())
    first = viewerdata.reduced_level(layout.levels)
    return {
        "format": layout.format,
        "levels": [
            {"level": lv.level, "width": lv.width, "height": lv.height} for lv in layout.levels if lv.level >= first
        ],
    }


def _source_texture_png(resource, mip: int = 0) -> bytes:
    """One mip level of a staged source texture as PNG. Converted once, then read from disk."""
    src = _source_texture_file(resource)
    stat = src.stat()
    key = hashlib.sha256(f"{resource.lower()}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()[:20]
    cached = viewerdata.viewer_dir(_viewer_root()) / f"src_{key}_{int(mip)}.png"
    if cached.is_file():
        return cached.read_bytes()
    rgba = decode_dds_level(src.read_bytes(), int(mip))
    out = io.BytesIO()
    rgba.save(out, format="PNG", compress_level=3)
    body = out.getvalue()
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(body)
    except OSError:
        pass
    return body


def _open_output() -> None:
    p = OUTPUT_DIR
    if not p.exists():
        raise ValueError("Output folder does not exist yet.")
    if _is_windows():
        os.startfile(str(p))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


STATIC_DIR = APP_DIR / "fo4grasslod" / "webui_static"


def _page_source() -> str:
    """The page: fo4grasslod/webui_static/index.html with style.css and app.js inlined (one request)."""
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    style = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    if "</script" in script.lower() or "</style" in style.lower():
        raise RuntimeError(
            "fo4grasslod/webui_static: a closing tag inside app.js or style.css would end the inline block"
        )
    return page.replace("@@STYLE@@", style.rstrip("\n")).replace("@@SCRIPT@@", script.rstrip("\n"))


HTML = _page_source()
# Random per launch. The page sends it with every POST; a page from another site can't
# read it (same-origin policy, and the Host check below stops DNS rebinding).
API_TOKEN = secrets.token_urlsafe(24)
TOKEN_HEADER = "X-FO4GrassLOD-Token"


HTML = HTML.replace("@@API_TOKEN@@", API_TOKEN).replace("@@VERSION@@", __version__)
# Help for every setting: the help window's texts.
HELP_FILE = APP_DIR / "fo4grasslod" / "data" / "help.json"
HTML = re.sub(
    r"/\*@@HELP@@\*/\s*\{\}",
    lambda _m: json.dumps(json.loads(HELP_FILE.read_text(encoding="utf-8")), ensure_ascii=False).replace("</", "<\\/"),
    HTML,
)
# The lit 3D preview's lighting: frames captured in the game (fo4grasslod/data/lighting.json).
HTML = re.sub(
    r"/\*@@LIGHTING@@\*/\s*\{\}",
    lambda _m: json.dumps(json.loads(LIGHTING_FILE.read_text(encoding="utf-8")), separators=(",", ":")).replace(
        "</", "<\\/"
    ),
    HTML,
)
HTML = HTML.replace(
    "@@QUALITY_OPTIONS@@",
    "".join(
        f'<option value="{q}"{" selected" if q == DEFAULT_QUALITY else ""}>{QUALITY_LABELS[q]}</option>'
        for q in QUALITIES
    ),
)


class Handler(BaseHTTPRequestHandler):
    server_version = f"FO4GrassLODGenWebUI/{__version__}"

    def log_message(self, fmt, *args):
        return

    def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        # No other site may show this page in a frame (clickjacking: a framed WebUI could be
        # clicked through without the user seeing it), and no type sniffing.
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status=200) -> None:
        self._send(status, _json_bytes(value), "application/json; charset=utf-8")

    def _own_origins(self) -> set[str]:
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _refuse_foreign(self, post: bool) -> bool:
        """Answer 403 and return True unless the request comes from this WebUI's own page.

        Any web page open in the same browser can send requests to 127.0.0.1. Requests are
        accepted only with this server's own Host (stops DNS rebinding), with no Origin or
        this server's own Origin, and, for POST, with a JSON body and the per-launch token
        (a cross-site page can neither read the token nor send the header without a CORS
        preflight, which this server never approves).
        """
        own = self._own_origins()
        host = (self.headers.get("Host") or "").strip().lower()
        origin = (self.headers.get("Origin") or "").strip().lower()
        why = ""
        if host not in own:
            why = "unexpected Host header"
        elif origin and origin not in {"http://" + o for o in own}:
            why = "cross-origin request"
        elif post:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                why = "JSON request body required"
            elif not secrets.compare_digest(self.headers.get(TOKEN_HEADER) or "", API_TOKEN):
                why = "missing or wrong request token"
        if not why:
            return False
        self._json({"error": f"Request refused: {why}. Open the WebUI from the address START.bat prints."}, 403)
        return True

    def _read_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if n < 0 or n > 1_000_000:
            raise ValueError("Invalid request size")
        raw = self.rfile.read(n) if n else b"{}"
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("JSON object required")
        return obj

    def do_GET(self):
        if self._refuse_foreign(post=False):
            return
        url = urlparse(self.path)
        path = url.path
        query = parse_qs(url.query)
        if path == "/":
            self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/status":
            try:
                since = int(query.get("since", ["0"])[0])
            except ValueError:
                since = 0
            self._json(JOB.snapshot(since, query.get("job", [None])[0]))
        elif path == "/api/texture":
            try:
                mip = int(query.get("mip", ["0"])[0] or 0)
                if mip < 0:
                    raise ValueError(mip)
                body = _texture_png(query.get("file", [""])[0], mip)
            except Exception:
                self._json({"error": "Texture preview not available"}, 404)
                return
            # The address carries the job id, and a job writes each texture once.
            self._send(200, body, "image/png", cache="private, max-age=86400")
        elif path == "/api/mips":
            try:
                self._json(_texture_mips(query.get("file", [""])[0]))
            except Exception:
                self._json({"error": "Texture not available"}, 404)
        elif path == "/api/viewer-data":
            # The lit 3D preview: the real grass model and its patch of placements.
            try:
                self._json(viewerdata.read_model_data(_viewer_root(), query.get("model", [""])[0]))
            except Exception:
                self._json({"error": "Preview data not available"}, 404)
        elif path == "/api/viewer-aux":
            try:
                body = _viewer_aux(query.get("file", [""])[0], query.get("kind", [""])[0])
            except Exception:
                self._json({"error": "Preview image not available"}, 404)
                return
            self._send(200, body, "image/png", cache="private, max-age=86400")
        elif path == "/api/viewer-look":
            # The lit 3D preview: a texture with other Texture look settings.
            try:
                body = _viewer_look(query.get("file", [""])[0], _texture_look(query))
            except Exception:
                self._json({"error": "Texture look not available"}, 404)
                return
            self._send(200, body, "application/octet-stream", cache="private, max-age=86400")
        elif path == "/api/source-mips":
            try:
                self._json(_source_texture_mips(query.get("res", [""])[0]))
            except Exception:
                self._json({"error": "Source texture not available"}, 404)
        elif path == "/api/source-texture":
            try:
                mip = int(query.get("mip", ["0"])[0] or 0)
                if mip < 0:
                    raise ValueError(mip)
                body = _source_texture_png(query.get("res", [""])[0], mip)
            except Exception:
                self._json({"error": "Source texture not available"}, 404)
                return
            self._send(200, body, "image/png", cache="private, max-age=86400")
        elif path == "/api/settings":
            from fo4grasslod import gpu_render

            # (not a setting: whether Renderer GPU can work at all, for the page's notice)
            self._json({**_load_settings(), "wgpu": gpu_render.installed()})
        else:
            self._json({"error": "Not found"}, 404)

    def do_POST(self):
        if self._refuse_foreign(post=True):
            return
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/browse":
                kind = str(data.get("kind", ""))
                if kind not in ("fo4edit", "xlodgen", "texconv", "gids"):
                    raise ValueError("Invalid browse target")
                self._json(
                    {
                        "path": _browse_windows(
                            kind,
                            _clean_path(data.get("current")),
                            _clean_path(data.get("xlodgen")),
                        )
                    }
                )
            elif path == "/api/worldspaces":
                fo4edit = _clean_path(data.get("fo4edit"))
                found = worldspaces.detect(fo4edit or None)
                self._json({"ok": not found["error"], **found})
            elif path == "/api/resolve-texconv":
                bundled = texconv_for_xlodgen(_clean_path(data.get("xlodgen")))
                self._json({"path": str(bundled) if bundled else ""})
            elif path == "/api/start":
                _start_job(data)
                self._json({"ok": True})
            elif path == "/api/stop":
                _stop_job()
                self._json({"ok": True})
            elif path == "/api/pack":
                _start_pack_job(data)
                self._json({"ok": True})
            elif path == "/api/open-output":
                _open_output()
                self._json({"ok": True})
            else:
                self._json({"error": "Not found"}, 404)
        except Exception as exc:
            self._json({"error": str(exc)}, 400)


class _Server(ThreadingHTTPServer):
    # SO_REUSEADDR as Python's own socket.create_server sets it: not on Windows, where it lets
    # a socket bind a port that another socket is listening on (elsewhere it only allows a port
    # left in TIME_WAIT). _find_port tests the port without it.
    allow_reuse_address = os.name != "nt"


def _find_port(preferred: int) -> int:
    for p in [preferred] + list(range(preferred + 1, preferred + 20)):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("Could not find a free local port")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FO4GrassLODGen local WebUI")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    port = _find_port(args.port)
    server = _Server(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"FO4GrassLODGen {__version__} WebUI: {url}", flush=True)
    print("Press Ctrl+C in this window to stop the WebUI server.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
