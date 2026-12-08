from __future__ import annotations

from dataclasses import dataclass, asdict
import ctypes
import os
from collections.abc import Iterable

# The proxy builder is NumPy-heavy but every worker also owns Python/NIF temporary
# structures. Measurements on the real Commonwealth corpus showed the largest
# 16,213-instance cell peaking around 120 MiB RSS on the validation host. This
# deliberately conservative model adds process/import headroom plus a linear
# per-instance allowance and is used only for Auto worker selection.
_BASE_WORKER_BYTES = 96 * 1024**2
_BYTES_PER_INSTANCE = 4096
# The Rust code builds the proxies on threads of the build's own process: a thread has no
# interpreter of its own, only its cell's placements and the proxy it writes (measured: a few
# MiB a thread for cells of 6,324 placements). The per-placement allowance is the process one.
_BASE_THREAD_BYTES = 8 * 1024**2
_DEFAULT_RESERVE_FRACTION = 0.20


@dataclass(slots=True, frozen=True)
class WorkerSelection:
    requested: str
    chosen: int
    cpu_count: int
    total_ram_gib: float | None
    available_ram_gib: float | None
    reserve_fraction: float
    reserve_gib: float
    worker_budget_gib: float | None
    estimated_per_worker_gib: float
    memory_limited_workers: int | None
    max_cell_instances: int
    pending_limit: int
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _physical_memory_info_bytes() -> tuple[int | None, int | None]:
    """Return (total, available) physical memory without adding dependencies."""
    if os.name == 'nt':

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys), int(st.ullAvailPhys)
        except Exception:
            pass
        return None, None

    # Linux/container validation path.
    try:
        values = {}
        with open('/proc/meminfo', encoding='ascii') as f:
            for line in f:
                key, value = line.split(':', 1)
                if key in ('MemTotal', 'MemAvailable'):
                    values[key] = int(value.strip().split()[0]) * 1024
        if 'MemTotal' in values and 'MemAvailable' in values:
            return values['MemTotal'], values['MemAvailable']
    except Exception:
        pass

    try:
        page = os.sysconf('SC_PAGE_SIZE')
        total = os.sysconf('SC_PHYS_PAGES') * page
        avail = os.sysconf('SC_AVPHYS_PAGES') * page
        return int(total), int(avail)
    except Exception:
        return None, None


@dataclass(slots=True, frozen=True)
class _Machine:
    """CPU count, physical RAM and the Auto reserve, measured once per selection."""

    cpu: int
    total_ram: int | None
    available_ram: int | None
    reserve_fraction: float
    reserve: int

    @property
    def budget(self) -> int | None:
        """RAM Auto may plan with: available minus the reserve (None when unknown)."""
        return None if self.available_ram is None else max(0, self.available_ram - self.reserve)


def available_ram() -> int | None:
    """The physical RAM available now (bytes), or None when it cannot be measured."""
    return _physical_memory_info_bytes()[1]


def _machine(reserve_fraction: float, available: int | None = None) -> _Machine:
    reserve_fraction = float(reserve_fraction)
    if not 0.0 <= reserve_fraction <= 0.90:
        raise ValueError('RAM reserve fraction must be between 0.00 and 0.90')
    total_ram, available_ram = _physical_memory_info_bytes()
    if available is not None:
        available_ram = available
    reserve = int(total_ram * reserve_fraction) if total_ram is not None else 2 * 1024**3
    return _Machine(max(1, int(os.cpu_count() or 1)), total_ram, available_ram, reserve_fraction, reserve)


def _requested_count(requested: str | int) -> int | None:
    """The worker count asked for, or None for Auto."""
    req_text = str(requested).strip().lower()
    if req_text == 'auto':
        return None
    try:
        req = int(req_text)
    except Exception as exc:
        raise ValueError('workers must be auto or a positive integer') from exc
    if req < 1:
        raise ValueError('workers must be auto or a positive integer')
    return req


def _selection(
    requested,
    chosen: int,
    m: _Machine,
    *,
    budget: int | None,
    per_worker: int,
    max_by_mem: int | None,
    max_cell_instances: int,
    pending_limit: int,
    reason: str,
) -> WorkerSelection:
    return WorkerSelection(
        requested=str(requested),
        chosen=int(chosen),
        cpu_count=m.cpu,
        total_ram_gib=None if m.total_ram is None else m.total_ram / 1024**3,
        available_ram_gib=None if m.available_ram is None else m.available_ram / 1024**3,
        reserve_fraction=m.reserve_fraction,
        reserve_gib=m.reserve / 1024**3,
        worker_budget_gib=None if budget is None else budget / 1024**3,
        estimated_per_worker_gib=per_worker / 1024**3,
        memory_limited_workers=None if max_by_mem is None else int(max_by_mem),
        max_cell_instances=max_cell_instances,
        pending_limit=pending_limit,
        reason=reason,
    )


def estimate_worker_bytes(max_cell_instances: int, threads: bool = False) -> int:
    """Peak memory of a proxy worker building a cell of ``max_cell_instances`` placements: a
    process of its own, or a thread of the build's process (``threads``)."""
    max_cell_instances = max(0, int(max_cell_instances))
    return (_BASE_THREAD_BYTES if threads else _BASE_WORKER_BYTES) + max_cell_instances * _BYTES_PER_INSTANCE


def choose_worker_count(
    requested: str | int,
    instance_counts: Iterable[int],
    reserve_fraction: float = _DEFAULT_RESERVE_FRACTION,
    held_bytes: int = 0,
    available: int | None = None,
    threads: bool = False,
) -> WorkerSelection:
    """Proxy-cell workers: Auto fits the largest cell's estimate into available RAM. The workers
    are processes, or threads of this process with ``threads`` (the Rust code's).

    ``held_bytes``: memory something else is about to take meanwhile (the atlas,
    written alongside the proxies), left out of Auto's budget. ``available``: the RAM available
    as read before that started (available_ram()), so what it has taken by now is not left out a
    second time."""
    max_instances = max((int(x) for x in instance_counts), default=0)
    m = _machine(reserve_fraction, available)
    per_worker = estimate_worker_bytes(max_instances, threads)
    req = _requested_count(requested)
    if req is None:
        if m.available_ram is None:
            chosen = min(m.cpu, 4)
            budget = None
            max_by_mem = chosen
            reason = 'physical RAM availability could not be measured; fallback to 4 workers'
        else:
            budget = max(0, m.budget - int(held_bytes))
            max_by_mem = max(1, budget // max(1, per_worker))
            chosen = max(1, min(m.cpu, int(max_by_mem)))
            reason = (
                f'RAM-driven Auto: {m.available_ram / 1024**3:.1f} GiB available; '
                f'reserving {m.reserve / 1024**3:.1f} GiB; '
                f'~{per_worker / 1024**2:.0f} MiB estimated per {"thread" if threads else "worker"}'
            )
            if held_bytes:
                reason += f'; {held_bytes / 1024**3:.1f} GiB left for the atlas written meanwhile'
    else:
        chosen = min(m.cpu, req)
        budget = m.budget
        max_by_mem = None if budget is None else max(1, budget // max(1, per_worker))
        reason = 'explicit user selection; RAM safety limit is not enforced for manual worker counts'

    # Bounded in-flight work mirrors LOD Blender. Proxy results can be a few MiB
    # each, so three jobs per worker keeps CPUs fed without permitting an
    # unbounded completed-result buffer behind one slow cell.
    return _selection(
        requested,
        chosen,
        m,
        budget=budget,
        per_worker=per_worker,
        max_by_mem=max_by_mem,
        max_cell_instances=max_instances,
        pending_limit=max(2, int(chosen) * 3),
        reason=reason,
    )


# Billboard baking runs in worker processes, one task per render (threads
# before). Every render in flight holds its own rasters, decoded source textures and float
# temporaries, so the peak memory of the step grows with the number of renders in flight.
# Measured peaks of a worker process (real 2048x2048 D/N/S sources, the whole
# process): 174 MiB for a render at 1024 and 318 MiB at 2048, of which about 40 MiB is the
# interpreter and 40 MiB the decoded source textures; a worker keeps the textures of the
# last few models (billboard.TEXTURE_CACHE_FILES), up to about 100 MiB. The estimate:
# fixed allowance for the process + rasters and temporaries + decoded sources.
_TEXTURE_BASE_BYTES = 128 * 1024**2
_TEXTURE_BYTES_PER_RASTER_PIXEL = 64
_TEXTURE_BYTES_PER_SOURCE_TEXEL = 16


def estimate_billboard_bytes(raster_size: int, source_texels: int = 0) -> int:
    """Peak memory of a worker process rendering one view at ``raster_size``."""
    r = max(0, int(raster_size))
    return (
        _TEXTURE_BASE_BYTES
        + r * r * _TEXTURE_BYTES_PER_RASTER_PIXEL
        + max(0, int(source_texels)) * _TEXTURE_BYTES_PER_SOURCE_TEXEL
    )


def billboard_cpu_limit(cpu: int) -> int:
    """Auto billboard workers: half the logical CPUs, at least 4 (as many as there
    are, below that). The renders make many passes over large arrays and are limited by memory
    speed: on 28 logical CPUs, 14 workers rendered as fast as 28 (198 s against 213 s; 8: 220 s)."""
    cpu = max(1, int(cpu))
    # FO4GRASSLOD_BILLBOARD_CPUS: another limit, for measuring (the measure above was
    # taken with the CPU renderer, before the Rust code)
    given = os.environ.get('FO4GRASSLOD_BILLBOARD_CPUS', '').strip()
    if given.isdigit() and int(given) > 0:
        return min(cpu, int(given))
    return min(cpu, max(4, cpu // 2))


def choose_texture_worker_count(
    requested: str | int,
    model_count: int,
    reserve_fraction: float = _DEFAULT_RESERVE_FRACTION,
    model_bytes: Iterable[int] | None = None,
) -> WorkerSelection:
    """Billboard worker (process) count. ``model_count`` is the number of renders.

    Auto uses up to one worker per logical CPU and per render, limited by RAM: available
    RAM minus the reserve, divided by the smallest per-render estimate. The bake then
    admits a render only while the estimates of the renders in flight fit that budget
    (``worker_budget_gib``), so a few large models cannot oversubscribe it. An explicit
    count is used as given (up to CPUs and models), as for proxy workers.
    """
    model_count = max(0, int(model_count))
    estimates = [max(1, int(x)) for x in (model_bytes or ())]
    largest = max(estimates, default=estimate_billboard_bytes(1024))
    smallest = min(estimates, default=largest)
    m = _machine(reserve_fraction)
    req = _requested_count(requested)
    max_by_mem: int | None
    if req is None:
        if m.available_ram is None:
            chosen = max(1, min(m.cpu, model_count or 1, 4))
            budget = None
            max_by_mem = None
            reason = 'billboard Auto: physical RAM availability could not be measured; fallback to at most 4 workers'
        else:
            budget = m.budget
            max_by_mem = max(1, budget // smallest)
            chosen = max(1, min(billboard_cpu_limit(m.cpu), model_count or 1, int(max_by_mem)))
            reason = (
                f'billboard RAM-driven Auto: at most {billboard_cpu_limit(m.cpu)} of {m.cpu} CPUs '
                '(the renders are limited by memory speed); '
                f'{m.available_ram / 1024**3:.1f} GiB available; '
                f'reserving {m.reserve / 1024**3:.1f} GiB; '
                + (
                    f'~{largest / 1024**2:.0f} MiB'
                    if smallest == largest
                    else f'~{smallest / 1024**2:.0f}-{largest / 1024**2:.0f} MiB'
                )
                + ' estimated per render in flight'
            )
    else:
        chosen = max(1, min(m.cpu, model_count or 1, req))
        budget = None
        max_by_mem = None
        reason = 'explicit billboard worker selection; limited by CPU count and model count; RAM safety limit is not enforced for manual worker counts'

    return _selection(
        requested,
        chosen,
        m,
        budget=budget,
        per_worker=largest,
        max_by_mem=max_by_mem,
        max_cell_instances=0,
        pending_limit=max(2, int(chosen) * 2),
        reason=reason,
    )


def lower_process_priority() -> None:
    """Run this process one step below normal priority (Windows: below normal; elsewhere: nice
    +5). For worker processes, so that the build's own process gets the CPU it asks for first."""
    try:
        if os.name == 'nt':
            kernel = ctypes.windll.kernel32
            kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:
        pass  # (only a preference)
