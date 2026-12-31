"""`loop --priority-only` draws only priority units, and waits while all are claimed (#10581)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import experiment_loop_helpers as helpers

REAL_REST_UNIT = helpers.rest_unit  # saved before the autouse fixture stubs it


def _plans(*locked):
    plans = iter([SimpleNamespace(choice=SimpleNamespace(locked=v)) for v in locked])
    return lambda: next(plans)


def test_a_free_priority_unit_is_drawn_at_once():
    waits, said = [], []
    plan = helpers.priority_draw(_plans(True), waits.append, said.append)
    assert plan.choice.locked and waits == [] and said == []


def test_the_loop_waits_while_every_priority_unit_is_claimed():
    waits, said = [], []
    plan = helpers.priority_draw(_plans(False, False, True), waits.append, said.append)
    assert plan.choice.locked and waits == [helpers.PRIORITY_WAIT_SECONDS] * 2
    assert said == ["no priority unit is free; drawing again in 5 min"] * 2


def test_no_priority_unit_for_an_hour_ends_the_draw():
    waits = []
    draw_once = _plans(*[False] * helpers.PRIORITY_WAITS, True)
    assert helpers.priority_draw(draw_once, waits.append, lambda s: None) is None
    assert waits == [300] * 12 and helpers.PRIORITY_WAITS * helpers.PRIORITY_WAIT_SECONDS == 3600


@pytest.fixture
def drawn(monkeypatch):
    """Stub the iteration up to its draw; record whether the priority draw ran."""
    seen = []
    monkeypatch.setattr(el, "reset", lambda: None)
    monkeypatch.setattr(el, "draw", lambda *a, **k: seen.append("draw") or "PLAN")
    monkeypatch.setattr(el, "draw_slug", lambda choice: (_ for _ in ()).throw(StopIteration))
    return seen


def test_a_priority_only_loop_stops_when_no_priority_unit_comes(monkeypatch, drawn):
    monkeypatch.setattr(el, "priority_draw", lambda once, sleep, say, stopped: None)
    options = el.Options("p", "r", priority_only=True)
    with pytest.raises(el.LoopError, match="^no priority unit was free for an hour"):
        el.iteration(options, None, lambda: [])


def test_a_priority_only_loop_draws_through_priority_draw(monkeypatch, drawn):
    calls = []
    monkeypatch.setattr(
        el, "priority_draw", lambda once, sleep, say, stopped: calls.extend([sleep, say]) or once()
    )
    options = el.Options("p", "r", priority_only=True)
    with pytest.raises(AttributeError):  # the stub plan has no choice: the draw is reached
        el.iteration(options, None, lambda: [])
    assert drawn == ["draw"] and calls == [el.time.sleep, el.say]


def test_each_redraw_while_waiting_resets_to_a_fresh_main_first(monkeypatch, drawn):
    monkeypatch.setattr(el, "reset", lambda: drawn.append("reset"))
    monkeypatch.setattr(el, "priority_draw", lambda once, sleep, say, stopped: once() and once())
    with pytest.raises(AttributeError):
        el.iteration(el.Options("p", "r", priority_only=True), None, lambda: [])
    assert drawn == ["reset", "draw", "reset", "draw"]  # #11631


def test_a_plain_loop_draws_once_as_before(monkeypatch, drawn):
    monkeypatch.setattr(el, "priority_draw", lambda *a: pytest.fail("waited"))
    with pytest.raises(AttributeError):
        el.iteration(el.Options("p", "r"), None, lambda: [])
    assert drawn == ["draw"]


def test_the_flag_reaches_the_loops_options(monkeypatch):
    seen = {}
    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop",
                        lambda *a, **k: seen.update(k) or 0)  # fmt: skip
    for key in ("DEEPSEEK_API_KEY", "ZAI_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(key, "k")
    out = CliRunner().invoke(cli, ["loop", "--ask", "deepseek", "--ask-reviewer", "zai",
                                   "--priority-only"])  # fmt: skip
    assert out.exit_code == 0, out.output
    assert seen.get("priority_only") is True
    seen.clear()
    out = CliRunner().invoke(cli, ["loop", "--ask", "deepseek", "--ask-reviewer", "zai"])
    assert out.exit_code == 0, out.output
    assert "priority_only" not in seen  # run_loop's default, False, applies


def test_run_loop_puts_the_flag_in_the_options(monkeypatch, tmp_path):
    from openinterpretability.cli.runs import cli_loop

    made = {}

    class Loop:
        def __init__(self, options, *args):
            made["options"] = options

        def run(self):
            return 0

    monkeypatch.setattr(el, "Loop", Loop)
    monkeypatch.chdir(tmp_path)
    batch = SimpleNamespace(flush=lambda pending: None)
    assert cli_loop.run_loop("p", "r", None, local=True, priority_only=True, batch=batch,
                             asks="ASKS") == 0  # fmt: skip
    options = made["options"]
    assert (options.priority_only, options.batch, options.asks) == (True, batch, "ASKS")
    assert cli_loop.run_loop("p", "r", None, local=True) == 0
    assert made["options"].priority_only is False


def test_a_wait_ends_at_once_when_the_loop_must_stop():
    waits = []
    plan = helpers.priority_draw(_plans(False, True), waits.append, print, lambda: True)
    assert plan is None and waits == []  # #11895


def test_a_stopped_wait_finishes_the_loop_instead_of_failing(monkeypatch, drawn, tmp_path):
    stop = tmp_path / "stop"
    stop.touch()
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(stop))
    monkeypatch.setattr(el, "priority_draw", lambda once, sleep, say, stopped: stopped() and None)
    with pytest.raises(el.Finished, match="exists"):
        el.iteration(el.Options("p", "r", priority_only=True), None, lambda: [])


def _fail_draw(monkeypatch, error):
    """Run an iteration whose draw fails with ``error`` before its claim; return the releases."""
    from openinterpretability.loops import experiment_run
    from openinterpretability.planning import planner_claims

    released = []
    plan = SimpleNamespace(choice=SimpleNamespace(locked=True, kind="explore", model="m"))
    monkeypatch.setattr(el, "priority_draw", lambda once, sleep, say, stopped: plan)
    monkeypatch.setattr(el, "draw_slug", lambda choice: "m/L0/N1-positive")
    monkeypatch.setattr(planner_claims, "release_lock", released.append)

    def fail(options, plan):
        raise error

    monkeypatch.setattr(experiment_run, "draw_work", fail)
    with pytest.raises(type(error)):
        el.iteration(el.Options("p", "r", priority_only=True), None, lambda: [])
    return released


def test_a_draw_that_fails_on_the_network_before_its_claim_releases_its_lock(
    monkeypatch, drawn, _no_unit_rest
):
    error = el.LoopError("push")
    error.__cause__ = OSError("Could not resolve host: github.com")
    assert _fail_draw(monkeypatch, error) == [el.claim_key("m/L0/N1-positive")]
    assert _no_unit_rest == []


def test_a_draw_that_fails_otherwise_before_its_claim_keeps_its_unit_locked(
    monkeypatch, drawn, _no_unit_rest
):
    error = el.LoopError("branch exists")
    assert _fail_draw(monkeypatch, error) == []
    assert _no_unit_rest == [(el.claim_key("m/L0/N1-positive"), error)]  # #12273


def test_the_lock_stays_after_a_claim(monkeypatch, _no_unit_rest):
    from openinterpretability.planning import planner_claims

    released = []
    monkeypatch.setattr(planner_claims, "release_lock", released.append)
    with helpers.lock_released_on_failure(SimpleNamespace(locked=True), "k"):
        pass
    assert released == [] and _no_unit_rest == []


def test_a_transient_failure_without_a_lock_neither_releases_nor_rests(monkeypatch, _no_unit_rest):
    from openinterpretability.planning import planner_claims

    released = []
    monkeypatch.setattr(planner_claims, "release_lock", released.append)
    with pytest.raises(OSError), helpers.lock_released_on_failure(SimpleNamespace(), "k"):
        raise OSError("Connection refused")
    assert released == [] and _no_unit_rest == []


def test_rest_unit_locks_only_after_a_lasting_failure(monkeypatch):
    from openinterpretability.planning import planner_claims

    taken = []
    monkeypatch.setattr(planner_claims, "take_lock", taken.append)
    REAL_REST_UNIT("a", ValueError("evidence blob x is not in y"))
    REAL_REST_UNIT("b", OSError("Connection timed out"))
    REAL_REST_UNIT("c", RuntimeError("429 Too Many Requests"))
    assert taken == ["a"]
