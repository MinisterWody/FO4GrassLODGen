"""The build's progress bar (progress.Meter): it only goes forward, its steps share the bar by
their estimated costs, and one text says what the build does now. Then the bar of staging with
real cache generation and culling, of a whole build of two worldspaces, and the command line's
progress lines."""

from __future__ import annotations

import inspect
import json
import threading
import time

import pytest

from fo4grasslod import progress
from fo4grasslod.progress import Meter, NoMeter

from test_pipeline_bake import small_view_raster  # noqa: F401  (autouse fixture)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _meter(top=100.0):
    """A meter on a clock of the test's own, without the ticker; and what it sent."""
    sent = []
    clock = Clock()
    m = Meter(lambda pct, text, phase: sent.append((pct, text, phase)), top=top, clock=clock, tick=0)
    return m, sent, clock


def test_steps_share_the_bar_by_their_costs():
    m, sent, _clock = _meter()
    m.expect('a', 1.0)
    m.expect('b', 3.0)
    m.begin('a', 'Step A', 'one')
    assert m.percent == 0.0 and sent == [(0.0, 'Step A', 'one')]
    m.part('', 1, 2)
    assert m.percent == pytest.approx(12.5)  # half of a's quarter
    m.part('', 2, 2)
    assert m.percent == pytest.approx(25.0)
    m.begin('b', 'Step B', 'two')
    m.part('', 1, 3)
    assert m.percent == pytest.approx(50.0)
    m.part('', 3, 3)
    assert m.percent == pytest.approx(100.0)


def test_a_step_that_ends_early_hands_its_rest_on_and_nothing_goes_back():
    m, _sent, _clock = _meter()
    for k in 'abc':
        m.expect(k, 1.0)
    m.begin('a', 'A', 'x')
    m.part('', 0.3)
    assert m.percent == pytest.approx(10.0)
    m.begin('b', 'B', 'x')  # (what is left, 90, shared by b and c)
    assert m.percent == pytest.approx(10.0)
    m.part('', 1)
    assert m.percent == pytest.approx(55.0)
    m.part('', 0.5)  # a part never goes back
    assert m.percent == pytest.approx(55.0)
    m.begin('c', 'C', 'x', cost=9.0)  # (bigger than expected: the last anyway)
    m.part('', 1)
    assert m.percent == pytest.approx(100.0)


def test_parts_move_the_step_by_their_weights():
    m, _sent, _clock = _meter()
    m.begin('w', '', 'billboards', parts={'renders': 0.3, 'textures': 0.7})
    m.part('renders', 5, 10)
    assert m.percent == pytest.approx(15.0)
    m.part('textures', 1, 2)
    assert m.percent == pytest.approx(50.0)
    m.part('proxies', 1)  # (a part the step does not have: nothing moves)
    assert m.percent == pytest.approx(50.0)


def test_steps_that_will_not_run_give_their_share_to_the_rest():
    m, _sent, _clock = _meter()
    for k in ('load', 'gen:A', 'cull:A', 'gen:B', 'assets'):
        m.expect(k, 1.0)
    m.begin('load', 'Load', 'x')
    m.part('', 1)
    assert m.percent == pytest.approx(20.0)
    m.drop('gen:B')
    m.drop_all('gen:', 'cull:')
    assert m.cost('gen:A', -1.0) == -1.0 and m.cost('assets') == 1.0
    m.begin('assets', 'Assets', 'x')
    m.part('', 1)
    assert m.percent == pytest.approx(100.0)
    m.expect('x', 1.0)
    m.drop_all()
    assert m.cost('x', -1.0) == -1.0


def test_a_step_that_reports_nothing_creeps_but_never_ends():
    m, _sent, clock = _meter()
    m.expect('wait', 2.0)
    m.expect('next', 2.0)
    m.begin('wait', 'Waiting', 'x')  # its stretch: 0 to 50
    shown = []
    for _ in range(60):
        clock.t += 1.0
        shown.append(m.percent)
    assert shown == sorted(shown) and 0.0 < shown[0] < shown[-1]
    assert 50.0 * progress.CREEP * 0.99 < shown[-1] <= 50.0 * progress.CREEP
    m.part('', 0.1)  # a report behind the creep does not pull it back
    assert m.percent == shown[-1]
    m.part('', 1)  # the step done: its end
    assert m.percent == pytest.approx(50.0)


def test_a_part_reported_only_when_done_creeps_meanwhile():
    """As the assets' meshes (xEdit copies them all at once): the bar does not stand still,
    and the part's end is a short step."""
    m, _sent, clock = _meter()
    m.begin('assets', 'Assets', 'staging', parts={'inventory': 0.4, 'meshes': 0.6}, cost=10.0)
    clock.t += 1.0
    m.part('inventory', 1)
    assert m.percent == pytest.approx(40.0)
    shown = []
    for _ in range(10):
        clock.t += 1.0
        shown.append(m.percent)
    assert shown == sorted(shown) and 40.0 < shown[0] and shown[-1] < 40.0 + 60.0 * progress.CREEP
    assert shown[4] > 40.0 + 60.0 * 0.3  # (its expected time, 6 s, about half gone in 5)
    m.part('meshes', 1)
    assert m.percent == pytest.approx(100.0)


def test_one_text_says_what_the_build_does():
    m, _sent, _clock = _meter()
    m.begin('world:A', '', 'billboards', parts={'renders': 1.0})
    m.detail('rendering the billboards')
    assert m.text == 'Rendering the billboards'
    m.part('renders', 3, 27, f"rendering the billboards, {progress.counted(3, 27, 'models')}")
    assert m.text == 'Rendering the billboards, 3 of 27 models'
    m.begin('world:B', 'Far Harbor', 'billboards', sep=': ')
    assert m.text == 'Far Harbor'
    m.detail(f"building the proxy meshes, {progress.counted(1200, 3800, 'cells')}")
    assert m.text == 'Far Harbor: building the proxy meshes, 1,200 of 3,800 cells'
    m.begin('gen:NukaWorld', 'Generating the grass cache: Nuka-World', 'staging')
    m.part('', 5, 10, progress.counted(5, 10, 'cells'))
    assert m.text == 'Generating the grass cache: Nuka-World, 5 of 10 cells'


def test_updates_are_spaced_and_stop_when_closed():
    m, sent, clock = _meter()
    m.begin('a', 'A', 'one')
    for i in range(1, 11):
        m.part('', i, 10)  # all at once: only the step's start was sent
    assert sent == [(0.0, 'A', 'one')]
    clock.t += progress.EVERY
    m.detail('')
    assert sent[-1] == (100.0, 'A', 'one') and len(sent) == 2
    clock.t += 1.0
    m.part('', 10, 10)  # nothing new to say
    assert len(sent) == 2
    m.begin('b', 'B', 'two')  # a step's start is always sent
    assert sent[-1] == (100.0, 'B', 'two')
    m.part('', 1)
    m.close()  # what was held back goes out; then nothing more
    m.begin('c', 'C', 'three')
    m.detail('more')
    assert sent[-1][1] == 'B' and len(sent) == 3


def test_close_sends_the_last_state():
    m, sent, _clock = _meter(top=99.0)
    m.begin('finish', 'Finishing the build', 'finalizing')
    m.part('', 1)  # (at once after the start: held back)
    assert sent[-1][0] == 0.0
    m.close()
    assert sent[-1] == (99.0, 'Finishing the build', 'finalizing')


def test_the_ticker_sends_the_creeping_bar():
    got = []
    enough = threading.Event()

    def emit(pct, _text, _phase):
        got.append(pct)
        if len(got) >= 4:
            enough.set()

    m = Meter(emit, tick=0.02)
    m.begin('slow', 'Slow', 'x', cost=0.1)  # (a short time: the creep moves at once)
    assert enough.wait(10)
    m.close()
    n = len(got)
    time.sleep(0.1)
    assert len(got) == n and got == sorted(got) and got[-1] > got[0]


def test_no_meter_takes_every_call_a_meter_takes():
    for name, member in inspect.getmembers(Meter):
        if name.startswith('_'):
            continue
        assert hasattr(NoMeter, name), name
        if inspect.isfunction(member):
            assert list(inspect.signature(member).parameters) == list(
                inspect.signature(getattr(NoMeter, name)).parameters
            ), name


# ---------------------------------------------------------------------------- in a build


class _Recording(Meter):
    """A Meter that keeps the steps begun, and every (percent, text) it shows on the way
    (sent or not)."""

    def __init__(self):
        self.steps = []
        self.seen = []
        super().__init__(lambda *_a: None, tick=0)

    def begin(self, key, text, phase, parts=None, cost=None, sep=', '):
        self.steps.append((key, text))
        super().begin(key, text, phase, parts, cost, sep)
        self.seen.append((self.percent, self.text))

    def part(self, name, done, total=1.0, detail=None):
        super().part(name, done, total, detail)
        self.seen.append((self.percent, self.text))

    def detail(self, text):
        super().detail(text)
        self.seen.append((self.percent, self.text))


def test_staging_begins_a_step_for_each_worldspaces_generation_and_culling(tmp_path, monkeypatch):
    """Cache generation and culling of two worldspaces and a child (as in test_worldspaces)."""
    from fo4grasslod import grassgen, staging
    from fo4grasslod.materials import staged_path
    from fo4grasslod.xedit_stage import CopyResult

    from test_grasscull import box_nif
    from test_worldspaces import _culling_plugin

    monkeypatch.setattr(grassgen, 'game_ini_dir', lambda: None)
    data = tmp_path / 'Data'
    data.mkdir()
    (data / 'Test.esm').write_bytes(_culling_plugin())
    stage = tmp_path / 'stage'

    class FakeSession:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def load_order(self):
            return CopyResult((), (), ('Fallout4.exe', 'Test.esm'), str(data))

        def copy(self, requested, **_kw):
            for res in requested:
                if res == 'meshes\\test\\box.nif':
                    p = staged_path(stage, res)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(box_nif(half=(300.0, 300.0, 5000.0), centre=(0.0, 0.0, 0.0)))
            return CopyResult((), tuple(requested))

    monkeypatch.setattr(staging, 'open_copy_session', FakeSession)
    worlds = ('Commonwealth', 'Coast')
    m = _Recording()
    m.expect('load', 1.5)
    for w in worlds:
        m.expect(f'gen:{w}', 5.0)
        m.expect(f'cull:{w}', 5.0)
    m.expect('assets', 5.0)
    for w in worlds:
        m.expect(f'world:{w}', 10.0)
    m.begin('load', 'Starting xEdit and reading the load order', 'staging')
    staging.stage_active_assets(
        'fake.exe',
        'fake.pas',
        '',
        stage,
        worlds=worlds,
        resources='xedit',
        generate=staging.GenerateRequest(workers=1, report_dir=str(tmp_path)),
        cull=staging.CullRequest(workers=1, report_dir=str(tmp_path)),
        meter=m,
    )
    assert m.steps == [
        ('load', 'Starting xEdit and reading the load order'),
        ('gen:Commonwealth', 'Generating the grass cache: Commonwealth'),
        ('gen:Coast', 'Generating the grass cache: Coast'),
        ('gen:Market', 'Generating the grass cache: Market'),
        ('cull:Commonwealth', 'Removing grass inside objects: Commonwealth'),
        ('cull:Coast', 'Removing grass inside objects: Coast'),
        ('cull:Market', 'Removing grass inside objects: Market'),
        ('assets', 'Staging the grass assets'),
    ]
    # what is left for the build: the worldspaces' LOD
    assert [k for k in ('load', 'gen:Coast', 'cull:Coast', 'assets') if m.cost(k, -1.0) != -1.0] == []
    assert m.cost('world:Coast') == 10.0
    shown = [p for p, _t in m.seen]
    assert shown == sorted(shown) and shown[-1] < 99.0 * 0.5  # (the LOD's steps are still to come)
    texts = [t for _p, t in m.seen]
    assert 'Generating the grass cache: Commonwealth, reading the plugins' in texts
    assert 'Removing grass inside objects: Coast, reading the plugins' in texts
    assert any(t.startswith('Staging the grass assets, ') for t in texts)


def test_a_whole_builds_bar_only_goes_forward(tmp_path, monkeypatch):
    from test_worldspaces import _two_world_build

    monkeypatch.setattr(progress, 'EVERY', 0.0)  # (every change sent)
    got = []
    _two_world_build(tmp_path, monkeypatch, ('Commonwealth', 'DLC03FarHarbor'), on_progress=lambda *a: got.append(a))
    shown = [p for p, _t, _ph in got]
    assert shown == sorted(shown) and shown[0] == 0.0 and shown[-1] == 99.0, got
    texts = [t for _p, t, _ph in got]
    assert all(t and '\n' not in t for t in texts)
    assert texts[0] == 'Starting xEdit and reading the load order'
    assert 'Staging the grass assets' in texts
    assert any(t.startswith('Commonwealth: ') for t in texts) and any(t.startswith('Far Harbor: ') for t in texts)
    assert any(t.startswith('Far Harbor: building the proxy meshes, ') for t in texts)
    assert texts[-1] == 'Finishing the build: the reports and the build summary'
    assert {ph for _p, _t, ph in got} <= {'staging', 'billboards', 'finalizing'}


def test_the_command_lines_progress_lines_are_the_builds(tmp_path, monkeypatch, capsys):
    """--progress-json: the bar's lines come from the build (on_progress); what the build says
    on the way (status) goes to the log."""
    from fo4grasslod import cli

    fo4 = tmp_path / 'FO4Edit.exe'
    fo4.write_bytes(b'')

    class Stop(Exception):
        pass

    def fake_build(*_a, **k):
        k['on_progress'](42.5, 'Staging the grass assets, their textures', 'staging')
        k['status']('billboards', 'Billboard renders on the GPU: Test')
        k['billboard_progress']('bake', 1, 2, 'a.nif')
        raise Stop

    monkeypatch.setattr(cli, 'run_full_build', fake_build)
    with pytest.raises(Stop):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--output', str(tmp_path / 'o'), '--progress-json'])
    lines = capsys.readouterr().out.splitlines()
    marked = [json.loads(ln.split(' ', 1)[1]) for ln in lines if ln.startswith('@@FO4GRASSLOD_PROGRESS ')]
    assert [(p['phase'], p['percent'], p['message']) for p in marked] == [
        ('starting', 0.0, 'Starting FO4 Grass LOD build'),
        ('staging', 42.5, 'Staging the grass assets, their textures'),
    ]
    assert 'Billboard renders on the GPU: Test' in lines
    assert not any('baked a.nif' in ln for ln in lines)  # (the bar says it)
    # without --progress-json there is no bar: on_progress is None
    seen = {}

    def plain_build(*_a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(cli, 'run_full_build', plain_build)
    with pytest.raises(Stop):
        cli.main(['--fo4edit', str(fo4), '--generate-gid', '--output', str(tmp_path / 'o')])
    assert seen['on_progress'] is None


def test_estimates_grow_with_the_work():
    assert progress.est_generate(3800) > progress.est_generate(80) > 0
    assert progress.est_cull(3800) > progress.est_cull(80) > 0
    assert progress.est_assets(43) > progress.est_assets(27) > 0
    assert progress.est_world(27, 3800, gpu=False) > progress.est_world(27, 3800) > progress.est_world(5, 100) > 0
    assert (
        progress.guess_cells('Commonwealth')
        > progress.guess_cells('DLC03FarHarbor')
        > progress.guess_cells('Market', child=True)
    )
