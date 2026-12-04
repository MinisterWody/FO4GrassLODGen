"""One pool of worker processes for the grass cache's generation and its culling.

Each of the two used to start its own spawned workers (all cores but one), and starting them
took seconds: a fresh Python per worker that imports numpy and this package (on the user's
machine about 4.6 s of the culling's survey, most of it starting its 27 workers). The pool is
started when staging begins, so the workers start while the load order and the plugins are
read; generation and culling then use the same workers in turn.

What a worker needs (``_init_worker``'s arguments) goes through a file: a task names its
context, and a worker loads a context the first time it sees it, so every worker runs the same
initialisation as it did in a pool of its own, once, before its first task. The tasks and their
results are the same as before.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil
import tempfile

# In a worker: module -> the context file its initialisation was run with.
_LOADED: dict = {}


def _worker_init() -> None:
    from .workers import lower_process_priority

    # (as the generation's own workers did: the reads that run alongside come first)
    lower_process_priority()


def _warm() -> int:
    """A worker's first task: the modules it will run (numpy, the Rust library)."""
    from . import grasscull, grassgen, rust  # noqa: F401

    rust.load()
    return os.getpid()


def _in_context(ctx: tuple, fn, *args):
    module, init, path = ctx
    if _LOADED.get(module) != path:
        for other in [m for m in _LOADED if m != module]:
            # (what the earlier work holds, such as the generation's mapped plugin files)
            release = getattr(importlib.import_module(other), '_release_worker', None)
            if release is not None:
                release()
            del _LOADED[other]
        with open(path, 'rb') as f:
            initargs = pickle.load(f)
        getattr(importlib.import_module(module), init)(*initargs)
        _LOADED[module] = path
    return fn(*args)


class Context:
    """The pool's ``map`` and ``submit`` with every task run after a context's initialisation,
    as a ProcessPoolExecutor with that initializer would (``shutdown`` leaves the pool running)."""

    def __init__(self, pool: ProcessPoolExecutor, ctx: tuple):
        self._pool = pool
        self._ctx = ctx

    def map(self, fn, iterable, chunksize: int = 1):
        return self._pool.map(partial(_in_context, self._ctx, fn), iterable, chunksize=chunksize)

    def submit(self, fn, *args):
        return self._pool.submit(_in_context, self._ctx, fn, *args)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass


class StagingPool:
    """``workers`` spawned processes, started now (each first loads its modules)."""

    def __init__(self, workers: int):
        self.workers = int(workers)
        self._folder = Path(tempfile.mkdtemp(prefix='fo4grass_pool_'))
        # what the build's culling decoded once for every worldspace (grasscull.CollisionStore,
        # in a folder of the pool's: it goes when the pool closes and its workers have let go)
        self.collision_store = None
        self._pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context('spawn'), initializer=_worker_init)
        self._warm = [self._pool.submit(_warm) for _ in range(self.workers)]
        self._count = 0

    @property
    def folder(self) -> Path:
        return self._folder

    def context(self, module: str, init: str, initargs: tuple) -> Context:
        """Tasks run after ``module.init(*initargs)`` in each worker (once per worker)."""
        self._count += 1
        path = self._folder / f'context_{self._count}.pickle'
        with open(path, 'wb') as f:
            pickle.dump(tuple(initargs), f, protocol=pickle.HIGHEST_PROTOCOL)
        return Context(self._pool, (module, init, str(path)))

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(self._folder, ignore_errors=True)
