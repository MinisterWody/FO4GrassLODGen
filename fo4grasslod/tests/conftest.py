"""Shared test setup."""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor

import pytest

# These modules pin what one render per view produces (canvas sizes, texel ranges, exact
# card UVs): they run with a single billboard variant; test_billboard_variants.py covers more.
SINGLE_VARIANT_MODULES = {'test_live_panels', 'test_pipeline_bake', 'test_preview_3d', 'test_quality'}


@pytest.fixture(autouse=True)
def _plain_look(request, monkeypatch):
    """Where a test gives the pipeline no visual settings, it uses the plain look the tests pin
    their textures, cards and renders with (plain_look.py); a test of the shipped look gives
    VisualSettings()."""
    from fo4grasslod import pipeline
    from fo4grasslod.visual import VisualSettings
    from plain_look import PLAIN

    one = {'billboard_variants': 1.0} if request.module.__name__.rsplit('.', 1)[-1] in SINGLE_VARIANT_MODULES else {}
    monkeypatch.setattr(pipeline, 'VisualSettings', functools.partial(VisualSettings, **PLAIN, **one))


@pytest.fixture(autouse=True)
def _bake_pool_in_threads(request, monkeypatch):
    """The billboard bake hands its renders to worker processes. Tests patch the pipeline
    (render sizes, a texconv stand-in, a model that fails) and patches do not reach a
    spawned process, so here the pool is a thread pool running the same tasks. Tests marked
    ``real_processes`` (test_bake_processes.py) use the real pool."""
    if request.node.get_closest_marker('real_processes'):
        return
    from fo4grasslod import pipeline

    monkeypatch.setattr(pipeline, '_bake_executor', lambda workers: ThreadPoolExecutor(max_workers=workers))


@pytest.fixture(autouse=True)
def _rust_parity_holds():
    """Every test runs with the Rust code setting 'check' (the default): wherever the Rust
    code and its Python twin both ran, they must have agreed."""
    from fo4grasslod import rust

    rust.configure(rust.DEFAULT_MODE)
    rust.parity_reset()
    yield
    bad = {k: v for k, v in rust.parity().items() if str(v.get('verdict', '')).startswith('DIFFERENT')}
    rust.configure(rust.DEFAULT_MODE)
    rust.parity_reset()
    assert not bad, f'Rust code and Python differ: {bad}'
