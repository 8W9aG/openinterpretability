"""Spending caps of `open-interpretability loop` (#3512)."""

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_loop
from openinterpretability.core.costs import LEDGER_ENV
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops.loop_budget import Budget, costs_ledger, spent, todays_logs

TODAY, YESTERDAY = "20261214", "20261213"


def _ledger(path: Path, *costs) -> Path:
    """Append one entry with an LLM call per cost (None: unpriced) to the ledger at ``path``."""
    calls = [{"cost_usd": c} for c in costs]
    with open(path, "a") as fh:
        fh.write(json.dumps({"command": "audit", "llm_calls": calls}) + "\n")
    return path


def _session(path: Path, cost) -> Path:
    path.write_text(json.dumps({"result": "done", "total_cost_usd": cost}))
    return path


def test_the_ledger_is_set_for_the_block_and_the_old_value_comes_back(monkeypatch, tmp_path):
    monkeypatch.delenv(LEDGER_ENV, raising=False)
    with costs_ledger(tmp_path / "a.costs.jsonl"):
        assert os.environ[LEDGER_ENV] == str(tmp_path / "a.costs.jsonl")
    assert LEDGER_ENV not in os.environ
    monkeypatch.setenv(LEDGER_ENV, "mine.jsonl")
    with pytest.raises(RuntimeError), costs_ledger(tmp_path / "b.costs.jsonl"):
        raise RuntimeError("the iteration failed")
    assert os.environ[LEDGER_ENV] == "mine.jsonl"


def test_todays_logs_are_every_loops_ledgers_and_sessions_from_that_day(tmp_path):
    ours = _ledger(tmp_path / f"{TODAY}T010000Z.costs.jsonl", 1.0)
    shells = _ledger(tmp_path / f"{TODAY}T020000Z-3.costs.jsonl", 1.0)
    session = _session(tmp_path / f"{TODAY}T020000Z-3.json", 1.0)
    _ledger(tmp_path / f"{YESTERDAY}T230000Z.costs.jsonl", 9.0)
    _session(tmp_path / f"{YESTERDAY}T230000Z-1.json", 9.0)
    (tmp_path / f"{TODAY}T010000Z.log").write_text("RESULT: none\n")
    assert todays_logs(tmp_path, TODAY) == ([ours, shells], [session])


def test_spent_sums_priced_calls_and_sessions_and_counts_the_rest(tmp_path):
    ledger = _ledger(tmp_path / "a.costs.jsonl", 0.5, None, 0.25)
    session = _session(tmp_path / "s-1.json", 2.0)
    unpriced = _session(tmp_path / "s-2.json", None)
    assert spent([ledger, tmp_path / "missing.costs.jsonl"], [session, unpriced]) == (2.75, 2)
    assert spent([]) == (0, 0)


def test_the_total_cap_waits_for_the_loops_first_ledger(tmp_path):
    assert Budget(total=0).reason([], tmp_path, TODAY) is None
    own = [_ledger(tmp_path / f"{TODAY}T010000Z.costs.jsonl", 2.0)]
    assert Budget(total=0).reason(own, tmp_path, TODAY) == (
        "this loop spent $2.0000, at or over --budget $0"
    )


def test_the_total_cap_stops_at_the_cap_and_not_below_it(tmp_path):
    own = [_ledger(tmp_path / f"{TODAY}T010000Z.costs.jsonl", 2.0, 1.0)]
    assert Budget(total=3.5).reason(own, tmp_path, TODAY) is None
    assert Budget(total=3).reason(own, tmp_path, TODAY) == (
        "this loop spent $3.0000, at or over --budget $3"
    )
    _ledger(tmp_path / f"{TODAY}T020000Z.costs.jsonl", 50.0)  # another loop's: not counted
    assert Budget(total=3.5).reason(own, tmp_path, TODAY) is None


def test_the_daily_cap_counts_every_loop_today_and_not_yesterday(tmp_path):
    _ledger(tmp_path / f"{TODAY}T010000Z.costs.jsonl", 1.0)
    _session(tmp_path / f"{TODAY}T020000Z-1.json", 1.5)
    _ledger(tmp_path / f"{YESTERDAY}T230000Z.costs.jsonl", 40.0)
    assert Budget(daily=3).reason([], tmp_path, TODAY) is None
    assert Budget(daily=2.5).reason([], tmp_path, TODAY) == (
        "loops spent $2.5000 today (UTC), at or over --daily-budget $2.5"
    )
    assert Budget(daily=0).reason([], tmp_path / "none", TODAY) == (
        "loops spent $0.0000 today (UTC), at or over --daily-budget $0"
    )


def test_the_daily_cap_reads_today_by_default(tmp_path):
    from openinterpretability.loops.loop_budget import utc_day

    day = utc_day()
    assert len(day) == 8 and day.isdigit()
    _ledger(tmp_path / f"{day}T000000Z.costs.jsonl", 1.0)
    assert Budget(daily=1).reason([], tmp_path) is not None


def test_no_cap_never_stops(tmp_path):
    own = [_ledger(tmp_path / f"{TODAY}T010000Z.costs.jsonl", 1000.0)]
    assert Budget().reason(own, tmp_path, TODAY) is None


def test_unpriced_calls_give_a_warning(tmp_path, capsys):
    own = [_ledger(tmp_path / f"{TODAY}T010000Z.costs.jsonl", 1.0, None)]
    Budget(total=5).reason(own, tmp_path, TODAY)
    assert capsys.readouterr().err == "warning: the budget skips 1 unpriced calls or sessions\n"
    Budget(daily=5).reason([], tmp_path, TODAY)
    assert "skips 1 unpriced" in capsys.readouterr().err
    _ledger(tmp_path / "priced.costs.jsonl", 1.0)
    Budget(total=5).reason([tmp_path / "priced.costs.jsonl"], tmp_path, TODAY)
    assert capsys.readouterr().err == ""


@pytest.fixture
def no_stop(tmp_path, monkeypatch):
    """No stop file and no pause, so the loop runs until its budget stops it."""
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(tmp_path / "no-stop"))
    monkeypatch.setattr(el.Loop, "_wait_while_paused", lambda self: None)
    monkeypatch.delenv(LEDGER_ENV, raising=False)


def test_the_loop_stops_between_experiments_once_it_reaches_its_budget(
    tmp_path, monkeypatch, capsys, no_stop
):
    seen = []

    def iteration(options, plan_next, claims):  # each experiment spends $3
        seen.append(os.environ[LEDGER_ENV])
        _ledger(Path(os.environ[LEDGER_ENV]), 3.0)
        return el.Result("m/L0/N1-positive", "VERIFIED", "https://pr", False)

    monkeypatch.setattr(el, "iteration", iteration)
    loop = el.Loop(el.Options("p", "r"), tmp_path / "logs", max_experiments=5,
                   budget=Budget(total=5))  # fmt: skip  # --max: a loop that ignores it ends
    assert loop.run() == 0
    assert len(loop.results) == 2  # the second crosses the cap and still finishes
    assert all(Path(p).parent == tmp_path / "logs" for p in seen)
    assert all(p.endswith(".costs.jsonl") for p in seen)
    assert [str(p) for p in loop.ledgers] == list(dict.fromkeys(seen))
    assert LEDGER_ENV not in os.environ  # the iteration's ledger is not left set
    assert "Stopping: this loop spent $6.0000, at or over --budget $5." in capsys.readouterr().out


def test_a_loop_with_no_budget_still_writes_a_ledger_per_experiment(tmp_path, monkeypatch, no_stop):
    monkeypatch.setattr(
        el, "iteration",
        lambda *a: _ledger(Path(os.environ[LEDGER_ENV]), 1.0) and el.Result(None, "idle"),
    )  # fmt: skip
    loop = el.Loop(el.Options("p", "r"), tmp_path, max_experiments=1)
    assert loop.run() == 0 and loop.budget is None
    assert spent(loop.ledgers) == (1.0, 0)


def test_the_daily_budget_stops_the_loop_before_its_first_experiment(
    tmp_path, monkeypatch, capsys, no_stop
):
    from openinterpretability.loops.loop_budget import utc_day

    _ledger(tmp_path / f"{utc_day()}T000000Z-1.costs.jsonl", 10.0)  # a shell loop's
    monkeypatch.setattr(el, "iteration", lambda *a: pytest.fail("ran over the daily budget"))
    loop = el.Loop(el.Options("p", "r"), tmp_path, budget=Budget(daily=10))
    assert loop.run() == 0
    assert "at or over --daily-budget $10." in capsys.readouterr().out


def test_the_cli_passes_the_caps_to_the_loop(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli_loop, "run_loop", lambda *a, **kw: seen.update(kw) or 0)
    base = ["loop", "--proposer", "a/p", "--reviewer", "b/r"]
    res = CliRunner().invoke(cli, [*base, "--budget", "5", "--daily-budget", "20"])
    assert res.exit_code == 0, res.output
    assert seen["budget"] == Budget(total=5.0, daily=20.0)
    seen.clear()
    assert CliRunner().invoke(cli, [*base, "--daily-budget", "2.5"]).exit_code == 0
    assert seen["budget"] == Budget(daily=2.5)
    seen.clear()
    assert CliRunner().invoke(cli, base).exit_code == 0
    assert "budget" not in seen
    bad = CliRunner().invoke(cli, [*base, "--budget", "-1"])
    assert bad.exit_code == 2


def test_a_total_budget_cant_go_with_parallel_slots(monkeypatch):
    from openinterpretability.explain.running import explain_slots

    monkeypatch.setattr(explain_slots, "run_slots", lambda *a, **kw: 0)
    res = CliRunner().invoke(cli, ["loop", "--parallel", "2", "--budget", "5"])
    assert res.exit_code == 2 and "--budget can't go with --parallel" in res.output
    ok = CliRunner().invoke(cli, ["loop", "--parallel", "2", "--daily-budget", "5"])
    assert ok.exit_code == 0, ok.output


def test_run_loop_gives_the_loop_its_budget(tmp_path, monkeypatch):
    stop = tmp_path / "stop"
    stop.touch()
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(stop))
    from openinterpretability import runner_cache

    monkeypatch.setattr(runner_cache, "_runners", None)  # restored after the test
    monkeypatch.setattr(cli_loop, "loop_worktree", lambda w: (tmp_path, tmp_path))
    monkeypatch.chdir(tmp_path)
    out = {}
    assert cli_loop.run_loop("a/p", "b/r", None, out=out, budget=Budget(total=1)) == 0
    assert out["loop"].budget == Budget(total=1)
    assert cli_loop.run_loop("a/p", "b/r", None, out=out) == 0
    assert out["loop"].budget is None
