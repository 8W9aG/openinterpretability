"""``explain --run``: the run's target and the agents it hands to the loop."""

import json
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.explain.running.explain_run import _reachable
from openinterpretability.sessions import providers
from tests.test_explain import PROMPT, TEXTS


def test_an_unreachable_target_stops_at_the_reach_and_names_the_circuits_left_out(capsys):
    reach = {"now": 0.1, "reach": 0.4, "target": 0.8, "experiments": None}
    planned = SimpleNamespace(blocked=0.05)
    assert _reachable(reach, planned, ["C1"]) == 0.4
    out = capsys.readouterr().out
    assert "Not run: circuit C1. No prompt text ends at the explained position." in out
    assert "The target 80% is out of reach, so the run stops at 40.0%" in out


def test_a_run_with_only_a_provider_takes_the_providers_model(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_explain._load_runner", lambda *a, **k: toy_runner
    )
    seen = {}

    def run_loop(
        proposer, reviewer, plan_next, out=None, local=False, sessions=None, worktree=None
    ):
        seen.update(proposer=proposer, reviewer=reviewer, worktree=worktree)
        return 0

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", run_loop)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    args = ["explain", PROMPT, "--model", "toy", "--corpus", str(corpus), "--mean-tokens", "200",
            "--wiki-dir", str(tmp_path / "wiki"), "--edges", "0", "--run", "1", "--yes",
            "--provider", "anthropic", "--worktree", str(tmp_path / "own")]  # fmt: skip
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    model = providers.load("anthropic").litellm_model
    assert model and seen == {"proposer": model, "reviewer": model,
                              "worktree": tmp_path / "own"}  # #14996  # fmt: skip


def test_worktree_and_parallel_do_not_go_together():  # #14996: each slot has its own
    from openinterpretability.cli import cli

    args = ["explain", PROMPT, "--run", "--parallel", "2", "--worktree", "w"]
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 2 and "--worktree can't go with --parallel" in out.output


# #5831: with no LiteLLM model, `explain --run` picks Claude Code sessions, or says why not.


def _run_args(toy_runner, tmp_path, monkeypatch, *extra):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_explain._load_runner", lambda *a, **k: toy_runner
    )
    monkeypatch.delenv("CLAUDECODE", raising=False)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)  # no API key at all
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    return [
        "explain",
        PROMPT,
        "--model",
        "toy",
        "--corpus",
        str(corpus),
        "--mean-tokens",
        "200",
        "--wiki-dir",
        str(tmp_path / "wiki"),
        "--edges",
        "0",
        "--run",
        "2",
        "--yes",
        *extra,
    ]


def _claude_on_path(tmp_path, monkeypatch):
    path = tmp_path / "claude"
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(path))


def test_a_run_with_no_model_and_claude_on_path_runs_sessions(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli
    from openinterpretability.loops.loop_sessions import SUBAGENTS

    _claude_on_path(tmp_path, monkeypatch)
    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.loop_worktree",
                        lambda *a: (tmp_path / "repo", tmp_path / "wt"))  # fmt: skip
    seen = {}

    def run_loop(
        proposer, reviewer, plan_next, out=None, local=False, sessions=None, worktree=None
    ):
        seen.update(agents=(proposer, reviewer), sessions=sessions)
        return 0

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", run_loop)
    out = CliRunner().invoke(cli, _run_args(toy_runner, tmp_path, monkeypatch))
    assert out.exit_code == 0, out.output
    assert seen["agents"] == (SUBAGENTS, SUBAGENTS)
    assert seen["sessions"].log_dir == tmp_path / "repo" / "logs" / "explain"
    assert "headless Claude Code session" in out.output


@pytest.mark.parametrize(
    ("claude_code", "says"),
    [(False, "or install Claude Code"), (True, "run the explain skill")],
)
def test_a_run_with_no_model_and_no_claude_says_what_to_do(toy_runner, tmp_path, monkeypatch,
                                                            claude_code, says):  # fmt: skip
    from openinterpretability.cli import cli

    args = _run_args(toy_runner, tmp_path, monkeypatch)
    monkeypatch.setenv("CLAUDE_BIN", str(tmp_path / "no-such-claude"))
    if claude_code:
        monkeypatch.setenv("CLAUDECODE", "1")
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 2 and says in out.output


def test_local_with_sessions_is_refused(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli

    _claude_on_path(tmp_path, monkeypatch)
    out = CliRunner().invoke(cli, _run_args(toy_runner, tmp_path, monkeypatch, "--local"))
    assert out.exit_code == 2 and "--local needs a LiteLLM model" in out.output


def test_a_run_with_a_runner_measures_the_causal_coverage(tmp_path):
    from types import SimpleNamespace

    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.explain.running.explain_run import _meter
    from openinterpretability.planning.explanation_targets import CoverageMeter, ShareMeter

    kept, other = GroupDef("circuit", "C1", "C1", ()), GroupDef("circuit", "C2", "C2", ())
    result = SimpleNamespace(groups=[kept], order=[((1, 2, "positive"), 1.0, "", False)],
                             token_id=7)  # fmt: skip
    found = SimpleNamespace(result=result, groups=[kept, other])
    ask = SimpleNamespace(model="m/x", prompt="p", position=-1)
    share = _meter(found, ask, (None, None), tmp_path)
    assert isinstance(share, ShareMeter) and share.groups == [kept]  # only the answer's groups
    causal = _meter(found, ask, ("runner", "means"), tmp_path)
    assert isinstance(causal, CoverageMeter) and causal.groups == [kept]


def test_run_plan_forwards_judge_and_batch_and_validates_conflicts(tmp_path, monkeypatch):
    import click

    from openinterpretability.explain.running.explain_run import Prepared, run_plan
    from openinterpretability.loops.loop_batch import Batch

    seen = {}

    def fake_run_loop(proposer, reviewer, plan_next, **kwargs):
        seen.update(proposer=proposer, reviewer=reviewer, draws=plan_next, kwargs=kwargs)
        return 0

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", fake_run_loop)
    monkeypatch.setattr("openinterpretability.planning.planner.configured_windows", lambda: {})
    ask = SimpleNamespace(model="toy")
    plan = Prepared([], 0.9, lambda: 0.9, [], 0.9)
    batch = Batch(5, 10.0)
    run_plan(
        None,
        ask,
        ("a/p", "b/r", ""),
        3,
        5,
        tmp_path,
        prepared=plan,
        judge="typesafe/jev-latest",
        batch=batch,
        rank="expected",
        max_total_attempts=2,
    )
    assert seen["kwargs"]["judge"] == "typesafe/jev-latest"
    assert seen["kwargs"]["batch"] is batch
    assert seen["draws"].rank == "expected" and seen["draws"].max_total_attempts == 2

    # Default rank and max_total_attempts preserve existing behavior.
    run_plan(None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, prepared=plan)
    assert seen["draws"].rank == "first" and seen["draws"].max_total_attempts == 0

    with pytest.raises(click.BadParameter, match="external/j"):
        run_plan(None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, prepared=plan, judge="external/j")

    with pytest.raises(click.UsageError, match="--local and --batch"):
        run_plan(
            None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, local=True, prepared=plan, batch=batch
        )

    _claude_on_path(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_loop.loop_worktree", lambda *a: (tmp_path, tmp_path)
    )
    with pytest.raises(click.UsageError, match="--batch needs a LiteLLM model"):
        run_plan(None, ask, ("", "", ""), 3, 5, tmp_path, prepared=plan, batch=batch)
    with pytest.raises(click.UsageError, match="--judge-model needs a LiteLLM model"):
        run_plan(
            None, ask, ("", "", ""), 3, 5, tmp_path, prepared=plan, judge="typesafe/jev-latest"
        )


def test_order_by_layer_and_parallel_run_plan(tmp_path, monkeypatch):
    from openinterpretability.explain.running import explain_slots
    from openinterpretability.explain.running.explain_run import Prepared, order_by_layer, run_plan

    items = [
        SimpleNamespace(model="m1", layer=2, label="a"),
        SimpleNamespace(model="m1", layer=5, label="b"),
        SimpleNamespace(model="m2", layer=2, label="c"),
        SimpleNamespace(model="m1", layer=2, label="d"),
        SimpleNamespace(model="m1", layer=5, label="e"),
    ]
    assert [x.label for x in order_by_layer(items)] == ["a", "d", "b", "e", "c"]

    seen = {}
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_loop.run_loop",
        lambda p, r, draws, **kw: seen.update(labels=[t.label for t in draws.targets]) or 0,
    )
    monkeypatch.setattr("openinterpretability.planning.planner.configured_windows", lambda: {})
    ask = SimpleNamespace(model="m1", prompt="a b", position=-1)
    plan = Prepared(items, 0.9, lambda: 0.9, [], 0.9)

    # Single-process run preserves plan order.
    run_plan(None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, prepared=plan)
    assert seen["labels"] == ["a", "b", "c", "d", "e"]

    # Parallel run groups targets by (model, layer).
    monkeypatch.setenv(explain_slots.RUN_DIR_ENV, str(tmp_path / "run"))
    run_plan(None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, prepared=plan)
    assert seen["labels"] == ["a", "d", "b", "e", "c"]


def test_run_plan_passes_window_and_returns_recorded_shares(tmp_path, monkeypatch):
    from openinterpretability.explain.running.explain_run import Prepared, prepare, run_plan
    from openinterpretability.planning.explanation_targets import ShareMeter

    seen = {}

    def fake_run_loop(proposer, reviewer, draws, **kw):
        seen["window"] = draws.window
        seen["standby"] = draws.standby
        draws.shares.append(0.42)
        return 0

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", fake_run_loop)
    monkeypatch.setattr(
        "openinterpretability.planning.planner.configured_windows", lambda: {"m1": 64}
    )
    ask = SimpleNamespace(model="m1", prompt="a b", position=-1)
    plan = Prepared([], 0.9, lambda: 0.9, ["s1"], 0.9)
    ran, code, _ = run_plan(None, ask, ("a/p", "b/r", ""), 3, 5, tmp_path, prepared=plan)
    assert code == 0 and seen == {"window": 64, "standby": ["s1"]} and ran.shares == [0.42]

    res = SimpleNamespace(order=[], groups=[])
    pl = SimpleNamespace(experiments=[], groups=[], blocked=0.0)
    reach = {"now": 0.0, "reach": 0.5, "target": 0.5, "experiments": 1}
    with_cov = SimpleNamespace(
        result=res, planned=pl, groups=[], reach=reach, coverage={"coverage": 0.4}
    )
    prep = prepare(with_cov, ask, (None, None), tmp_path)
    assert prep.before == 0.4 and prep.standby == [] and isinstance(prep.meter, ShareMeter)

    without_cov = SimpleNamespace(result=res, planned=pl, groups=[], reach=reach, coverage={})
    assert prepare(without_cov, ask, (None, None), tmp_path).before == 0.0


def test_a_planned_circuit_is_a_target_with_the_prompt_up_to_the_position(tmp_path, capsys):
    from openinterpretability.explain.running.explain_run import prepare

    circuit = SimpleNamespace(entity="circuit", target="C4", gain=0.2)
    found = SimpleNamespace(
        result=SimpleNamespace(order=[], groups=[], token_id=1), groups=[], coverage={},
        planned=SimpleNamespace(experiments=[], groups=[circuit], blocked=0.0),
        reach={"now": 0.0, "reach": 0.5, "target": 0.5, "experiments": 1},
    )  # fmt: skip
    tok = SimpleNamespace(encode=list, decode=lambda ids, **_: "".join(ids))
    ask = SimpleNamespace(model="m/x", prompt="abcd", position=1)
    (t,) = prepare(found, ask, (SimpleNamespace(tokenizer=tok), None), tmp_path).chosen
    assert (t.slug, t.prompt, t.gain) == ("m--x/circuits/C4", "ab", 0.2)
    assert "Not run" not in capsys.readouterr().out
    assert prepare(found, ask, (None, None), tmp_path).chosen == []  # no tokenizer to cut it
    assert "Not run: circuit C4." in capsys.readouterr().out


def test_prepare_interleaves_planned_groups_by_gain_preserving_unit_order(tmp_path):
    from openinterpretability.explain.running.explain_run import prepare

    u1 = SimpleNamespace(entity="head", target="L0/H1", units=[(0, 1, "head")], gain=0.2,
                         commands=["open-interpretability audit m --head 1"])  # fmt: skip
    u2 = SimpleNamespace(entity="head", target="L0/H2", units=[(0, 2, "head")], gain=0.05,
                         commands=["open-interpretability audit m --head 2"])  # fmt: skip
    u3 = SimpleNamespace(entity="head", target="L0/H3", units=[(0, 3, "head")], gain=None,
                         commands=["open-interpretability audit m --head 3"])  # fmt: skip
    c_high = SimpleNamespace(entity="circuit", target="C1", gain=0.1)
    c_none = SimpleNamespace(entity="circuit", target="C2", gain=None)
    found = SimpleNamespace(
        result=SimpleNamespace(order=[], groups=[], token_id=1), groups=[], coverage={},
        planned=SimpleNamespace(experiments=[u1, u2, u3], groups=[c_none, c_high], blocked=0.0),
        reach={"now": 0.0, "reach": 0.5, "target": 0.5, "experiments": 1},
    )  # fmt: skip
    ask = SimpleNamespace(model="m/x", prompt="a b", position=-1)
    labels = [t.label for t in prepare(found, ask, (None, None), tmp_path).chosen]
    assert labels == ["L0/H1", "C1", "L0/H2", "L0/H3", "C2"]
