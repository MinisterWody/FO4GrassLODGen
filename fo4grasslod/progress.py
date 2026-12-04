"""The build's progress bar: one share of the build done that only goes forward, and one text
that says what the build is doing now.

The build is a row of steps ("bands"): reading the load order, generating each worldspace's
grass cache, culling each, staging the grass assets, each worldspace's billboards and proxies,
and the finish. Every band has an estimate of its cost (about seconds on a fast machine; only
their ratios matter): see the ``est_*`` functions. A band gets its stretch of the bar when it
begins, from what is left of the bar and its cost against the cost of every band still to
come. So the bar never goes back, and a band that turns out bigger or smaller than its
estimate changes only how fast the rest of the bar moves, not where it is.

Inside a band the bar follows the band's parts (cells generated, models rendered, ...): each
part has a weight and a share done. While nothing is reported (reading the load order, xEdit
copying the meshes, waiting for LOD density) the first part not done creeps slowly towards its
end, never reaching it, over about the time its share of the band's cost says; so the bar does
not stand still for long, and a part that is reported done at once does not jump far.
"""

from __future__ import annotations

import math
import threading
import time

TOP = 99.0  # the build's end; the command line's xLODGen handoff and "complete" take the rest
CREEP = 0.9  # the most of a part the bar creeps through on time alone
TICK = 0.5  # seconds between the creeping bar's updates
EVERY = 0.15  # seconds at least between two updates (but a band's start); the ticker sends the rest


def est_generate(cells: int) -> float:
    """Generating one worldspace's grass cache."""
    return 0.5 + 0.0013 * max(0, cells)


def est_cull(cells: int) -> float:
    """Culling one worldspace's grass cache."""
    return 0.5 + 0.003 * max(0, cells)


def est_assets(models: int) -> float:
    """Reading the caches and staging every grass model's mesh, materials and textures."""
    return 2.0 + 0.17 * max(0, models)


def est_world(models: int, cells: int, gpu: bool = True) -> float:
    """One worldspace's billboards (on the CPU several times as long) and proxies."""
    return (3.0 + 0.35 * max(0, models)) * (1.0 if gpu else 4.0) + 0.0008 * max(0, cells)


# The grass cells of a worldspace whose size is not known yet: the Commonwealth's, another
# worldspace's (about Far Harbor's), a child worldspace's.
DEFAULT_CELLS = {'commonwealth': 3800}
OTHER_CELLS = 1500
CHILD_CELLS = 80
DEFAULT_MODELS = 27  # one worldspace's grass models, until the cache is read


def guess_cells(world: str, child: bool = False) -> int:
    return CHILD_CELLS if child else DEFAULT_CELLS.get(world.lower(), OTHER_CELLS)


class Meter:
    """The bar. ``emit(percent, text, phase)`` is called with every change (from any thread).

    ``expect(key, cost)`` adds or changes a band still to come, ``drop(key)`` (``drop_all``)
    removes one that will not run; ``begin(key, text, phase, parts)`` starts one (the band
    before ends there); ``part(name, done, total, detail)`` moves the current band's part;
    ``detail(text)`` changes only the text. ``close()`` stops it: nothing is emitted after.

    ``clock`` (seconds) and ``tick`` (the creeping bar's updates; 0: none) are for the tests."""

    def __init__(self, emit=None, top: float = TOP, clock=time.monotonic, tick: float = TICK):
        self._emit = emit
        self.top = float(top)
        self._clock = clock
        self._tick = float(tick)
        self._lock = threading.RLock()
        self._future: dict[str, float] = {}
        self._percent = 0.0
        self._band = None
        self._sent = (None, None)
        self._sent_at = 0.0
        self._closed = False
        self._ticker = None
        self._wake = threading.Event()

    # -- the plan

    def expect(self, key: str, cost: float) -> None:
        with self._lock:
            if self._band is None or self._band['key'] != key:
                self._future[key] = max(0.0, float(cost))

    def drop(self, key: str) -> None:
        with self._lock:
            self._future.pop(key, None)

    def drop_all(self, *prefixes: str) -> None:
        """Drop every band still to come whose key starts with one of ``prefixes`` (none:
        every band): the steps that can no longer run once the build is past them."""
        with self._lock:
            for key in [k for k in self._future if not prefixes or k.startswith(prefixes)]:
                del self._future[key]

    def cost(self, key: str, default: float = 0.0) -> float:
        with self._lock:
            return self._future.get(key, default)

    # -- the current band

    def begin(
        self, key: str, text: str, phase: str, parts: dict | None = None, cost: float | None = None, sep: str = ', '
    ) -> None:
        """Start band ``key``: ``parts`` maps each part's name to its weight (none: the band
        is one part, moved by time alone or by ``part('', ...)``). The text shown is ``text``,
        then ``sep`` and the detail (``part``, ``detail``); with no ``text``, the detail alone."""
        with self._lock:
            if self._closed:
                return
            self._percent = self._shown()
            own = self._future.pop(key, None)
            if cost is not None:
                own = float(cost)
            if own is None:
                own = 1.0
            rest = sum(self._future.values())
            room = max(0.0, self.top - self._percent)
            span = room * own / (own + rest) if own + rest > 0 else room
            self._band = {
                'key': key,
                'text': text,
                'phase': phase,
                'start': self._percent,
                'span': span,
                'cost': max(own, 0.2),
                'moved': self._clock(),  # (when a part last moved)
                'high': 0.0,  # (the most of the band shown so far)
                'parts': {name: [float(w), 0.0] for name, w in (parts or {'': 1.0}).items()},
                'detail': '',
                'sep': sep,
            }
            self._send(force=True)
            self._start_ticker()

    def part(self, name: str, done: float, total: float = 1.0, detail: str | None = None) -> None:
        with self._lock:
            band = self._band
            if band is None or self._closed:
                return
            p = band['parts'].get(name)
            if p is not None and total > 0:
                f = min(1.0, float(done) / float(total))
                if f > p[1]:
                    p[1] = f
                    band['moved'] = self._clock()
            if detail is not None:
                band['detail'] = detail
            self._send()

    def detail(self, text: str) -> None:
        with self._lock:
            if self._band is not None and not self._closed:
                self._band['detail'] = text
                self._send()

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._band is not None:
                self._send(force=True)  # (what the spacing held back: the build's last state)
            self._closed = True
        self._wake.set()
        t = self._ticker
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)

    @property
    def percent(self) -> float:
        with self._lock:
            return self._shown()

    @property
    def text(self) -> str:
        with self._lock:
            return self._text()

    # -- inside

    def _fraction(self) -> float:
        band = self._band
        parts = band['parts'].values()
        weight = sum(w for w, _f in parts)
        if weight <= 0:
            return band['high']
        done = sum(w * f for w, f in parts) / weight
        # The creep: since a part last moved, the first part not done goes on towards its end
        # (at most CREEP of what is left of it), over about the time its share of the cost says.
        creep = 0.0
        for w, f in parts:
            if f < 1.0:
                share = w / weight
                t = self._clock() - band['moved']
                creep = (1.0 - f) * share * CREEP * (1.0 - math.exp(-t / (1.5 * max(0.2, share * band['cost']))))
                break
        # (a report behind the creep does not move the bar back)
        band['high'] = max(band['high'], min(1.0, done + creep))
        return band['high']

    def _shown(self) -> float:
        band = self._band
        if band is None:
            return self._percent
        return max(self._percent, band['start'] + band['span'] * self._fraction())

    def _text(self) -> str:
        band = self._band
        if band is None:
            return ''
        text, detail = band['text'], band['detail']
        if not text:
            return detail[:1].upper() + detail[1:]
        return f"{text}{band['sep']}{detail}" if detail else text

    def _send(self, force: bool = False) -> None:
        percent = round(self._shown(), 1)
        text = self._text()
        if (percent, text) == self._sent or self._emit is None:
            return
        now = self._clock()
        if not force and now - self._sent_at < EVERY:
            return
        self._sent, self._sent_at = (percent, text), now
        self._emit(percent, text, self._band['phase'] if self._band else 'starting')

    def _start_ticker(self) -> None:
        if self._ticker is not None or self._emit is None or self._tick <= 0:
            return

        def tick():
            while not self._wake.wait(self._tick):
                with self._lock:
                    if self._closed:
                        return
                    self._send()

        self._ticker = threading.Thread(target=tick, name='progress', daemon=True)
        self._ticker.start()


class NoMeter:
    """A Meter that shows nothing (no ``emit``): staging and the bake call it the same way."""

    percent = 0.0
    text = ''

    def expect(self, key, cost):
        pass

    def drop(self, key):
        pass

    def drop_all(self, *prefixes):
        pass

    def cost(self, key, default=0.0):
        return default

    def begin(self, key, text, phase, parts=None, cost=None, sep=', '):
        pass

    def part(self, name, done, total=1.0, detail=None):
        pass

    def detail(self, text):
        pass

    def close(self):
        pass


def counted(done: int, total: int, what: str) -> str:
    """'1,200 of 3,800 cells'."""
    return f'{done:,} of {total:,} {what}'
