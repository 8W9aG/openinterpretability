"""The slots of ``explain --run --parallel N`` share their draws (#7389)."""

import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.explain.running import explain_slots
from openinterpretability.explain.running.explain_slots import SharedDraws
from openinterpretability.loops import experiment_loop
from openinterpretability.loops.experiment_loop import Finished
from openinterpretability.planning.explanation_targets import WAIT_SECONDS, TargetedDraws
from tests.test_explanation_targets import A, B, registry  # noqa: F401 - a fixture

DEAD = 2**22 + 12345  # a pid that no process has here


@pytest.fixture
def dead_pid(monkeypatch):
    """Make DEAD the only pid that doesn't run."""
    monkeypatch.setattr(explain_slots, "alive", lambda pid: pid != DEAD)


def test_alive_knows_a_running_process_from_a_gone_one():
    assert explain_slots.alive(os.getpid())
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)  # fmt: skip
    assert not explain_slots.alive(int(done.stdout))


def test_alive_counts_a_process_of_another_user(monkeypatch):
    def denied(pid, sig):
        raise PermissionError

    monkeypatch.setattr(explain_slots.os, "kill", denied)
    assert explain_slots.alive(1)


def test_a_slot_holds_its_unit_and_counts_the_attempt(tmp_path):
    one, two = SharedDraws(tmp_path, pid=os.getpid()), SharedDraws(tmp_path, pid=os.getppid())
    with one.locked() as state:
        one.take(state, "u")
    with two.locked() as state:
        assert two.others(state) == {"u"} and one.others(state) == set()
        assert state["attempts"] == {"u": 1}
        two.take(state, "u")
    with one.locked() as state:
        assert state == {
            "holds": {"u": os.getppid()},
            "attempts": {"u": 2},
            "started": 2,
            "reached": False,
        }


def test_a_new_take_drops_the_slots_old_hold(tmp_path):
    one = SharedDraws(tmp_path, pid=1)
    with one.locked() as state:
        one.take(state, "u")
        one.take(state, "v")
        assert state["holds"] == {"v": 1}


def test_a_dead_slots_hold_doesnt_count(tmp_path, dead_pid):
    with SharedDraws(tmp_path, pid=DEAD).locked() as state:
        SharedDraws(tmp_path, pid=DEAD).take(state, "u")
    with SharedDraws(tmp_path, pid=1).locked() as state:
        assert SharedDraws(tmp_path, pid=1).others(state) == set()


def test_give_back_returns_an_attempt_and_the_hold(tmp_path):
    one, two = SharedDraws(tmp_path, pid=1), SharedDraws(tmp_path, pid=2)
    with one.locked() as state:
        one.take(state, "u")
    with two.locked() as state:
        two.take(state, "w")
    one.give_back("u")
    one.give_back("v")  # no attempt to give back
    with one.locked() as state:
        assert state == {
            "holds": {"w": 2},
            "attempts": {"u": 0, "w": 1},
            "started": 1,
            "reached": False,
        }


def test_from_env_and_the_slot(monkeypatch, tmp_path):
    monkeypatch.delenv(explain_slots.RUN_DIR_ENV, raising=False)
    monkeypatch.delenv(explain_slots.SLOT_ENV, raising=False)
    assert explain_slots.from_env() is None and explain_slots.slot() == 0
    monkeypatch.setenv(explain_slots.RUN_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(explain_slots.SLOT_ENV, "3")
    assert explain_slots.from_env().root == tmp_path and explain_slots.slot() == 3


def test_slot_two_and_up_get_their_own_worktree(monkeypatch):
    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop._git", lambda *a: "/r/repo/.git")
    monkeypatch.setenv(explain_slots.SLOT_ENV, "1")
    assert explain_slots.slot_worktree() is None
    monkeypatch.setenv(explain_slots.SLOT_ENV, "2")
    assert explain_slots.slot_worktree() == Path("/r/repo-loop-2")


def test_child_args_leave_out_parallel_but_not_the_prompt():
    assert explain_slots.child_args(["a", "--parallel", "2", "b"]) == ["a", "b"]
    assert explain_slots.child_args(["a", "--parallel=2"]) == ["a"]
    assert explain_slots.child_args(["a", "--", "--parallel", "2"]) == [
        "a",
        "--",
        "--parallel",
        "2",
    ]


@contextmanager
def _fake_worker(log, seen=None):
    """A shared worker that runs nothing, and records its log path and its end."""
    if seen is not None:
        seen.append(("start", log))
    try:
        yield {"OI_TEST_SHARED": "yes"}
    finally:
        if seen is not None:
            seen.append(("stop", log))


PLENTY = lambda: 64 * 2**30  # noqa: E731 - free memory that never makes a slot wait


def _no_wait(seconds):
    """A slot's sleep that ends the test: with PLENTY free, no slot may wait."""
    pytest.fail("a slot waited for memory")


def test_wait_for_memory_returns_at_once_with_enough_or_unknown_memory(monkeypatch):
    explain_slots.wait_for_memory(PLENTY, _no_wait, 1)
    explain_slots.wait_for_memory(lambda: None, _no_wait, 1)


def test_wait_for_memory_flushes_its_one_message(monkeypatch):
    printed = []
    monkeypatch.setattr(explain_slots, "print", lambda *a, **k: printed.append((a, k)),
                        raising=False)  # fmt: skip
    readings = iter([0, 0, 64 * 2**30])
    explain_slots.wait_for_memory(lambda: next(readings), lambda s: None, 2)
    assert printed == [(("slot 2: waits for 4 GiB of free memory (0.0 GiB free)",),
                        {"flush": True})]  # fmt: skip


def test_run_slots_starts_each_slot_and_returns_the_worst_code(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    started, seen = [], []

    def popen(args, env, stdout, stderr):
        started.append((args, env[explain_slots.SLOT_ENV], env[explain_slots.RUN_DIR_ENV],
                        Path(stdout.name).name, Path(stderr.name).name,
                        env["OI_TEST_SHARED"]))  # fmt: skip
        return SimpleNamespace(wait=lambda: len(started) % 2)

    when = datetime(2026, 11, 28, 20, 0, 0, tzinfo=UTC)
    code = explain_slots.run_slots(2, ["oi", "explain", "--parallel", "2", "--run"], popen, when,
                                   lambda log: _fake_worker(log, seen), PLENTY,
                                   _no_wait)  # fmt: skip
    root = str(tmp_path.resolve() / "logs" / "explain-run-20261128T200000Z")
    assert started == [
        (["oi", "explain", "--run"], "1", root, "slot-1.out", "slot-1.err", "yes"),
        (["oi", "explain", "--run"], "2", root, "slot-2.out", "slot-2.err", "yes"),
    ]
    log = Path(root) / "worker.log"
    assert seen == [("start", log), ("stop", log)]  # one worker for the run, stopped at its end
    assert code == 0  # each wait() reads len(started) == 2, so both exit 0
    out = capsys.readouterr().out
    assert f"slot 1: {root}/slot-1.out" in out and "slot 2 exited 0" in out


def test_run_slots_returns_a_failed_slots_code(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    codes = iter([0, 3])

    def popen(args, **kw):
        code = next(codes)
        return SimpleNamespace(wait=lambda: code)

    assert (
        explain_slots.run_slots(2, ["oi"], popen, worker=_fake_worker, free=PLENTY, sleep=_no_wait)
        == 3
    )
    assert "slot 2 exited 3" in capsys.readouterr().out


def test_two_slots_draw_two_different_units(registry, tmp_path):  # noqa: F811
    one, two = SharedDraws(tmp_path, pid=os.getpid()), SharedDraws(tmp_path, pid=os.getppid())
    first = TargetedDraws([A, B], reviewer="rev/model", shared=one)
    second = TargetedDraws([A, B], reviewer="rev/model", shared=two)
    assert first(tmp_path, claims=[]).choice.slug == A.slug
    assert second(tmp_path, claims=[]).choice.slug == B.slug
    assert first.attempts == {A.slug: 1} and second.attempts == {A.slug: 1, B.slug: 1}


def test_a_slot_waits_while_another_holds_the_last_target(registry, tmp_path):  # noqa: F811
    waits = []
    other = SharedDraws(tmp_path, pid=os.getppid())  # a live process
    with other.locked() as state:
        other.take(state, A.slug)

    def wait(seconds):
        waits.append(seconds)
        with other.locked() as state:
            other.release(state)  # the other slot's session ends

    draws = TargetedDraws([A], reviewer="rev/model", shared=SharedDraws(tmp_path, pid=1),
                          wait=wait)  # fmt: skip
    assert draws(tmp_path, claims=[]).choice.slug == A.slug
    assert waits == [WAIT_SECONDS]
    assert draws.attempts == {A.slug: 2}  # the other slot's attempt counts too


def test_a_slot_finishes_when_no_target_is_left(registry, tmp_path):  # noqa: F811
    registry.states = {A.slug: SimpleNamespace(standing=("VERIFIED", None), history=[])}
    draws = TargetedDraws([A], reviewer="rev/model", shared=SharedDraws(tmp_path, pid=1),
                          wait=lambda s: pytest.fail("no wait"))  # fmt: skip
    with pytest.raises(Finished, match="L1/N2\\+ VERIFIED"):
        draws(tmp_path, claims=[])


def test_a_session_that_ran_nothing_gives_back_the_shared_attempt(registry, tmp_path):  # noqa: F811
    shared = SharedDraws(tmp_path, pid=1)
    draws = TargetedDraws([A], reviewer="rev/model", shared=shared)
    draws(tmp_path, claims=[])
    draws.unstart(A.slug)
    with shared.locked() as state:
        assert state == {"holds": {}, "attempts": {A.slug: 0}, "started": 0, "reached": False}
    assert draws.attempts == {A.slug: 0} and draws.started == 0


def test_shared_limit_counts_experiments_across_slots(registry, tmp_path):  # noqa: F811
    from openinterpretability.planning.explanation_targets import Target

    c_target = Target("m/L2/N9-positive", "m", 2, "open-interpretability audit c", "L2/N9+")
    one, two = SharedDraws(tmp_path, pid=os.getpid()), SharedDraws(tmp_path, pid=os.getppid())
    first = TargetedDraws([A, B, c_target], reviewer="rev/model", limit=2, shared=one)
    second = TargetedDraws([A, B, c_target], reviewer="rev/model", limit=2, shared=two)
    assert first(tmp_path, claims=[]).choice.slug == A.slug
    assert one.check_stop(2, 0.9) is None
    assert second(tmp_path, claims=[]).choice.slug == B.slug
    assert one.check_stop(2, 0.9) == "ran 2 experiments."
    with pytest.raises(Finished, match="ran 2 experiments"):
        first(tmp_path, claims=[])
    # Also hits the in-lock stop check when another live slot exhausts the limit mid-wait.
    one2, two2 = (
        SharedDraws(tmp_path / "r", pid=os.getpid()),
        SharedDraws(tmp_path / "r", pid=os.getppid()),
    )
    with two2.locked() as st:
        two2.take(st, A.slug)

    def wait_then_finish(_sec):
        with two2.locked() as st:
            two2.take(st, B.slug)

    racer = TargetedDraws([A], reviewer="rev/model", limit=2, shared=one2, wait=wait_then_finish)
    with pytest.raises(Finished, match="ran 2 experiments"):
        racer(tmp_path, claims=[])


def test_shared_target_reached_stops_other_slots(registry, tmp_path):  # noqa: F811
    one, two = SharedDraws(tmp_path, pid=os.getpid()), SharedDraws(tmp_path, pid=os.getppid())
    first = TargetedDraws([A, B], reviewer="rev/model", meter=lambda: 0.92, target=0.9, shared=one)
    with pytest.raises(Finished, match="reached the target 90%"):
        first(tmp_path, claims=[])
    second = TargetedDraws(
        [A, B],
        reviewer="rev/model",
        meter=lambda: pytest.fail("meter should not run once target reached"),
        target=0.9,
        shared=two,
    )
    with pytest.raises(Finished, match="reached the target 90%"):
        second(tmp_path, claims=[])


def test_cleanup_worktrees_removes_extra_slots(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    wt1, wt2, wt4 = tmp_path / "repo-loop-1", tmp_path / "repo-loop-2", tmp_path / "repo-loop-4"
    for d in (wt1, wt2, wt4):
        d.mkdir(parents=True)
    calls = []
    removed = explain_slots.cleanup_worktrees(
        3,
        repo=repo,
        run_git=lambda cmd, **kw: calls.append((cmd, kw)),
    )
    assert removed == [wt2]  # skips slot 1, missing slot 3, and out-of-range slot 4
    assert calls == [
        (
            ["git", "worktree", "remove", "--force", str(wt2)],
            {"check": False, "capture_output": True},
        )
    ]
    assert explain_slots.cleanup_worktrees(1, repo=repo) == []

    # Resolves repo through _git when repo is None, and returns [] cleanly outside a git repo.
    git_args = []
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_loop._git",
        lambda *a: git_args.append(a) or str(repo / ".git"),
    )
    calls2 = []
    assert explain_slots.cleanup_worktrees(
        2, run_git=lambda cmd, **kw: calls2.append((cmd, kw))
    ) == [wt2]
    assert git_args == [("rev-parse", "--path-format=absolute", "--git-common-dir")]
    assert len(calls2) == 1

    import click

    def fail_git(*_a):
        raise click.ClickException("not a git repo")

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop._git", fail_git)
    assert explain_slots.cleanup_worktrees(2) == []


def test_run_slots_cleans_up_worktrees_on_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cleaned = []
    monkeypatch.setattr(explain_slots, "cleanup_worktrees", lambda n: cleaned.append(n) or [])
    code = explain_slots.run_slots(
        2,
        ["oi", "explain", "--parallel", "2", "--run"],
        popen=lambda *_a, **_kw: SimpleNamespace(wait=lambda: 0),
        worker=_fake_worker,
        free=PLENTY,
        sleep=_no_wait,
    )
    assert code == 0 and cleaned == [2]


def test_run_slots_waits_for_memory_before_each_slot(tmp_path, monkeypatch, capsys):
    """A slot starts only when SLOT_MIN_FREE_GIB is free (#9224)."""
    monkeypatch.chdir(tmp_path)
    limit = explain_slots.SLOT_MIN_FREE_GIB * 2**30
    readings = iter([limit, limit - 1, limit - 1, limit])  # slot 1 starts; slot 2 waits twice
    events = []

    def popen(args, env, **kw):
        events.append(("start", env[explain_slots.SLOT_ENV]))
        return SimpleNamespace(wait=lambda: 0)

    code = explain_slots.run_slots(2, ["oi"], popen, worker=_fake_worker,
                                   free=lambda: next(readings),
                                   sleep=lambda s: events.append(("sleep", s)))  # fmt: skip
    wait = explain_slots.MEMORY_POLL_SECONDS
    assert code == 0
    assert events == [("start", "1"), ("sleep", wait), ("sleep", wait), ("start", "2")]
    out = capsys.readouterr().out
    assert out.count("slot 2: waits for 4 GiB of free memory (4.0 GiB free)") == 1


def test_run_slots_stops_the_worker_when_a_slot_fails_to_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []

    def popen(*a, **kw):
        raise OSError("no such program")

    with pytest.raises(OSError):
        explain_slots.run_slots(1, ["oi"], popen, worker=lambda log: _fake_worker(log, seen),
                                free=PLENTY, sleep=_no_wait)  # fmt: skip
    assert [step for step, _ in seen] == ["start", "stop"]


def test_a_slots_progress_lines_name_it(monkeypatch, capsys):
    monkeypatch.setenv(explain_slots.SLOT_ENV, "2")
    experiment_loop.say("drew x")
    monkeypatch.delenv(explain_slots.SLOT_ENV)
    experiment_loop.say("drew y")
    assert capsys.readouterr().out == "loop[2]: drew x\nloop: drew y\n"


ALONE = "--parallel takes --run alone: no --complete, --record, --local or --patch"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--record"], ALONE),
        (["--run", "--complete"], ALONE),
        (["--run", "--local"], ALONE),
    ],
)
def test_parallel_is_refused_outside_a_run(extra, message):
    result = CliRunner().invoke(cli, ["explain", "--parallel", "2", *extra, "--", "a b"])
    assert result.exit_code == 2 and message in " ".join(result.output.split())


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--proposer", "x/y"],
        ["--reviewer", "x/y"],
        ["--provider", "deepseek"],
    ],
)
def test_parallel_runs_the_slots(monkeypatch, extra):
    calls = []
    monkeypatch.setattr(explain_slots, "run_slots", lambda n, argv: calls.append((n, argv)) or 4)
    result = CliRunner().invoke(cli, ["explain", "--parallel", "2", "--run", *extra, "--", "a b"])
    assert calls == [(2, sys.argv)] and result.exit_code == 4


def test_a_slot_holds_its_target_not_its_follow_ups_slug(registry, tmp_path):  # noqa: F811
    from tests.test_explanation_targets import _candidate, _state

    registry.states = {B.slug: _state("NEEDS_REVISION")}
    registry.follow = [_candidate("revise", 0.9)]  # its slug is A's
    shared = SharedDraws(tmp_path, pid=os.getpid())
    draws = TargetedDraws([B], reviewer="rev/model", shared=shared)
    plan = draws(tmp_path, claims=[])
    assert plan.choice.slug == A.slug and plan.candidates == [plan.choice]
    with shared.locked() as state:
        assert state["holds"] == {B.slug: os.getpid()}


def test_a_draw_hands_the_claims_to_the_follow_ups(registry, tmp_path, monkeypatch):  # noqa: F811
    from openinterpretability.planning import planner
    from tests.test_explanation_targets import _candidate, _state

    seen = []
    registry.states = {A.slug: _state("NEEDS_REVISION")}
    follow = [_candidate("revise", 0.9)]
    monkeypatch.setattr(planner, "candidates_for", lambda s, slugs, claims, now: seen.append(
        (claims, type(now))) or iter(follow))  # fmt: skip
    for shared in (None, SharedDraws(tmp_path, pid=os.getpid())):
        TargetedDraws([A], reviewer="rev/model", shared=shared)(tmp_path, claims=["x"])
    assert seen == [(["x"], datetime), (["x"], datetime)]


def test_bare_parallel_uses_default_and_child_args_and_prefix(tmp_path, monkeypatch):
    from contextlib import contextmanager

    assert explain_slots.DEFAULT_PARALLEL == 2
    assert explain_slots.child_args(["loop", "--parallel", "--ask", "d"]) == ["loop", "--ask", "d"]
    assert explain_slots.child_args(["loop", "--ask", "d", "--parallel"]) == ["loop", "--ask", "d"]

    orig_run_slots = explain_slots.run_slots
    calls = []
    monkeypatch.setattr(explain_slots, "run_slots", lambda n, argv: calls.append(n) or 0)
    res = CliRunner().invoke(cli, ["explain", "--parallel", "--run", "--", "a b"])
    assert res.exit_code == 0 and calls == [explain_slots.DEFAULT_PARALLEL]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(explain_slots, "cleanup_worktrees", lambda n: [])
    monkeypatch.setattr(explain_slots, "run_slots", orig_run_slots)
    when = datetime(2026, 12, 7, 10, 0, 0, tzinfo=UTC)

    @contextmanager
    def fake_worker(log):
        yield {"OPENINTERPRETABILITY_WORKER": str(tmp_path / "w.sock")}

    class FakeProc:
        def wait(self):
            return 0

    code = explain_slots.run_slots(
        1,
        ["oi", "loop", "--parallel"],
        popen=lambda *a, **k: FakeProc(),
        now=when,
        worker=fake_worker,
        free=lambda: None,
        sleep=lambda s: None,
        prefix="loop-run",
    )
    assert code == 0 and (tmp_path / "logs" / "loop-run-20261207T100000Z").is_dir()
