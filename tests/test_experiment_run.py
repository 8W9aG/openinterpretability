"""Draws with no driving session: each agent answers in an ``ask`` session (#9215)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.agents.token_check import prompt_path
from openinterpretability.cli import cli
from openinterpretability.loops import draw_steps
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import experiment_run as er
from openinterpretability.loops.draw_review import ASKED_PROPOSER, ASKED_REVIEWER, Step
from openinterpretability.planning.planner import Candidate, Plan
from openinterpretability.sessions.ask_run_state import (
    INPUT_FLAGS,
    RUN_STATE,
    command_inputs,
    command_output,
    is_fresh,
    run_workdir,
)

ASKS = er.Asks("muse", "deepseek", "typesafe/jev-latest")


def _plan(kind="explore", record=None):
    choice = Candidate(kind, "m/a", 1.0, "r", [], slug="m/a/L0/N1-positive", record=record,
                       audit="--model m/a --layer 0 --neuron 1 --pole positive")  # fmt: skip
    return Plan(seed=1, choice=choice, explored=False, candidates=[])


def _work(plan):
    _claim, *work, _post = draw_steps.steps(plan, "c.jsonl", None, None, **ASKS.step_options())
    return work


def test_an_explore_draws_steps_ask_both_agents_and_use_the_judge_model():
    commands = [c for step in _work(_plan()) for c in step.commands]
    ask = "uv run open-interpretability ask --provider"
    out = "exchange/m-a-L0-N1-positive"
    assert f"{ask} muse --agent neuron-proposer {out}/ev.prompt.md" in commands
    assert f"{ask} deepseek --agent neuron-reviewer {out}/review.prompt.md" in commands
    assert f"{ask} deepseek --agent neuron-reviewer {out}/review.check.prompt.md" in commands
    (submit,) = [c for c in commands if " audit " in c and "--hypothesis" in c]
    assert f"--agent-model {ASKED_PROPOSER} --out" in submit
    assert any("--judge-model typesafe/jev-latest" in c for c in commands)
    (review,) = [c for c in commands if " review " in c and "--probes" in c]
    assert f"--agent-model {ASKED_REVIEWER} " in review
    assert not any("usage <" in c for c in commands)  # ask records each answer's usage


def test_a_proposer_without_a_provider_is_still_a_subagent():
    scan, agent, mock, _ = draw_steps._scan(_plan().choice, "x", "c", None, "s.json")
    assert agent.title.startswith("Ask `neuron-proposer`")
    assert mock.title.startswith("Mock-review the draft")


def test_the_proposer_ask_step_says_which_model_to_record():
    step = draw_steps._ask("neuron-proposer", "x/ev.prompt.md", "muse")
    assert step.title == (
        "Have muse answer as `neuron-proposer`: `ask` answers x/ev.prompt.md, with plain API "
        "calls or a Claude Code session"
    )
    assert step.commands == [
        "uv run open-interpretability ask --provider muse --agent neuron-proposer x/ev.prompt.md"
    ]
    assert step.note == "It prints `model: external/<id>`. Record that model as the proposer."


class Fake:
    """``sh`` and the in-process commands, logged; ``ask`` prints a model per agent."""

    def __init__(self, models=None, rewrite=0, probes=None, skip=False):
        self.ran: list[str] = []
        self.skip = skip  # the check command writes no prompt, as on a skip (#9225)
        default = {"neuron-proposer": "external/p", "neuron-reviewer": "external/r"}
        self.models = default if models is None else models
        self.rewrite = rewrite  # how many `ask` runs on the check prompt change the probes
        self.probes = probes

    def sh(self, args):
        self.ran.append(" ".join(args))
        agent = args[args.index("--agent") + 1]
        if args[-1].endswith("check.prompt.md") and self.rewrite:
            self.rewrite -= 1
            self.probes.write_text(self.probes.read_text() + "x")
        model = self.models.get(agent)
        return f"model: {model}\nWrote usage" if model else "no model line"

    def command(self, command):
        self.ran.append(command)
        if "--check-probes" in command and self.probes and not self.skip:
            prompt_path(self.probes).write_text("check")


def _runner(fake):
    return er.Runner(sh=fake.sh, command=fake.command)


def test_the_runner_fills_in_each_model_that_ask_printed():
    fake = Fake()
    run = _runner(fake)
    oi = "uv run open-interpretability"
    run.run(Step("p", [f"{oi} ask --provider m --agent neuron-proposer ev.prompt.md"]))
    run.run(Step("s", [f"{oi} audit --agent-model {ASKED_PROPOSER} --out s.json"]))
    run.run(Step("r", [f"{oi} ask --provider m --agent neuron-reviewer review.prompt.md",
                       f"{oi} usage <reviewer agent ID> --answer r.json",
                       f"{oi} review --agent-model {ASKED_REVIEWER}"]))  # fmt: skip
    assert fake.ran == [
        "uv run open-interpretability ask --provider m --agent neuron-proposer ev.prompt.md",
        f"{oi} audit --agent-model external/p --out s.json",
        "uv run open-interpretability ask --provider m --agent neuron-reviewer review.prompt.md",
        f"{oi} review --agent-model external/r",
    ]


def test_an_ask_by_another_agent_fills_in_nothing():
    fake = Fake(models={"explanation-judge": "external/j"})
    run = _runner(fake)
    run.run_command("uv run open-interpretability ask --provider m --agent explanation-judge d.md")
    assert run.models == {}


def test_a_value_that_nobody_gave_stops_the_run():
    fake = Fake()
    with pytest.raises(el.LoopError, match="no value for a placeholder"):
        _runner(fake).run_command(f"uv run open-interpretability review --agent-model "
                                  f"{ASKED_REVIEWER}")  # fmt: skip
    assert fake.ran == []


def test_an_ask_that_prints_no_model_stops_the_run():
    fake = Fake(models={})
    with pytest.raises(el.LoopError, match="`ask --agent neuron-reviewer` printed no model"):
        _runner(fake).run_command(
            "uv run open-interpretability ask --provider m --agent neuron-reviewer r.md"
        )


def test_a_comparison_in_a_command_is_not_a_placeholder():
    fake = Fake()
    _runner(fake).run_command("git commit -m 'a<b'")
    _runner(fake).run_command("git commit -m usage")
    assert fake.ran == ["git commit -m 'a<b'", "git commit -m usage"]


def _check_step(probes: Path) -> Step:
    oi = "uv run open-interpretability"
    return Step("Show the reviewer its probes as tokens (every review)", [
        f"{oi} review --audit-file s.json --check-probes {probes}",
        f"{oi} ask --provider m --agent neuron-reviewer review.check.prompt.md",
    ])  # fmt: skip


@pytest.mark.parametrize("cap, rewrite, rounds", [(3, 0, 1), (3, 1, 2), (3, 2, 3), (3, 5, 3),
                                                   (1, 0, 1), (1, 5, 1)])  # fmt: skip
def test_the_token_check_repeats_while_the_reviewer_changes_its_probes(
    tmp_path, monkeypatch, cap, rewrite, rounds
):
    said = []
    monkeypatch.setattr(el, "say", said.append)
    monkeypatch.setattr(er, "TOKEN_CHECK_ROUNDS", cap)
    probes = tmp_path / "review.probes.json"
    probes.write_text("{}")
    fake = Fake(rewrite=rewrite, probes=probes)
    _runner(fake).run(_check_step(probes))
    assert len(fake.ran) == 2 * rounds == 2 * min(rewrite + 1, er.TOKEN_CHECK_ROUNDS)
    assert said == ["the reviewer changed its probes: check them again"] * min(rewrite, cap - 1)


def test_the_loop_checks_the_probes_once():
    assert er.TOKEN_CHECK_ROUNDS == 1  # each round costs about a review


def test_a_skipped_token_check_asks_no_reviewer(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(el, "say", said.append)
    probes = tmp_path / "review.probes.json"
    probes.write_text("{}")
    fake = Fake(rewrite=1, probes=probes, skip=True)
    _runner(fake).run(_check_step(probes))
    assert fake.ran == [_check_step(probes).commands[0]]
    assert said == ["Token check skipped: the reviewer is not asked again"]


def test_a_check_with_no_ask_runs_once():
    step = Step("t", ["uv run open-interpretability review --check-probes p.json"])
    assert er._checked_probes(step) is None


def test_the_loop_runs_each_step_through_the_runner(monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    seen = []
    run = SimpleNamespace(run=seen.append)
    steps = [Step("a", ["x"]), Step("b", ["y"])]
    el.run_steps(steps, run)
    assert seen == steps


def test_ask_options_choose_the_steps_and_a_runner():
    plain = el.Options("a/p", "b/r", judge="j/m")
    asked = el.Options("external/p", "external/r", asks=ASKS)
    assert er.step_options(plain) == {"judge": "j/m"}
    assert er.step_options(el.Options("a/p", "b/r")) == {}
    assert er.step_options(asked) == ASKS.step_options()
    assert er.runner(plain) is None
    assert isinstance(er.runner(asked), er.Runner)


def test_an_asked_loop_draws_again_past_draws_that_need_a_driver():
    plans = iter([_plan("explanation"), _plan("circuit"), _plan("explore")])
    options = el.Options("external/p", "external/r", asks=ASKS)
    assert el.draw(options, lambda *a, **k: next(plans), lambda: []).choice.kind == "explore"
    # Without --ask an API loop runs explanation draws (with an API narrator).
    plans = iter([_plan("explanation")])
    plan = el.draw(el.Options("a/p", "b/r"), lambda *a, **k: next(plans), lambda: [])
    assert plan.choice.kind == "explanation"


@pytest.fixture
def loop_args(monkeypatch):
    seen = {}

    def run_loop(proposer, reviewer, plan_next, *args, **kw):
        seen.update(proposer=proposer, reviewer=reviewer, **kw)
        return 0

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", run_loop)
    return seen


def test_loop_ask_runs_the_agents_in_sessions_with_jev(loop_args, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    out = CliRunner().invoke(cli, ["loop", "--ask", "zai", "--ask-reviewer", "deepseek"])
    assert out.exit_code == 0, out.output
    assert loop_args["asks"] == er.Asks("zai", "deepseek", "typesafe/jev-latest")
    assert loop_args["proposer"] == "external/glm-5.3-flash"
    assert loop_args["reviewer"].startswith("external/deepseek")


def test_loop_ask_reviews_with_the_same_provider_by_default(loop_args):
    args = ["loop", "--ask", "zai", "--judge-model", "j/m"]
    assert CliRunner().invoke(cli, args).exit_code == 0
    assert loop_args["asks"] == er.Asks("zai", "zai", "j/m")


def test_loop_ask_can_give_the_mock_review_to_another_provider(loop_args, tmp_path):
    args = ["loop", "--ask", "deepseek", "--ask-mock-reviewer", "zai", "--judge-model", "j/m"]
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    assert loop_args["asks"] == er.Asks("deepseek", "deepseek", "j/m", "zai")
    assert er.runner(el.Options("a/p", "b/r", asks=loop_args["asks"])).mock_reviewer == "zai"
    assert er.runner(el.Options("a/p", "b/r", asks=ASKS)).mock_reviewer == ""
    args = ["loop", "--ask", "deepseek", "--ask-session-proposer", "--judge-model", "j/m"]
    assert CliRunner().invoke(cli, args).exit_code == 0 and loop_args["asks"].session
    args = ["loop", "--resume", str(tmp_path), "--ask-mock-reviewer", "zai"]
    assert (
        "--ask-mock-reviewer, --ask-session-proposer and --batch"
        in CliRunner().invoke(cli, args).output
    )


@pytest.mark.parametrize("extra, message", [
    (["--ask", "zai", "--proposer", "a/b"], "drop --proposer"),
    (["--ask", "zai", "--provider", "zai"], "drop --proposer"),
    (["--ask", "zai", "--batch", "2"], "drop --proposer"),
    (["--ask-reviewer", "zai", "--provider", "zai"], "--ask-reviewer needs --ask"),
    (["--ask-mock-reviewer", "zai", "--provider", "zai"], "--ask-mock-reviewer needs --ask"),
    (["--ask", "nope", "--judge-model", "j/m"], "unknown provider"),
    (["--ask", "zai", "--ask-mock-reviewer", "nope", "--judge-model", "j/m"], "unknown provider"),
    (["--ask", "zai", "--ask-reviewer", "nope", "--judge-model", "j/m"], "unknown provider"),
])  # fmt: skip
def test_loop_ask_refuses_options_it_cannot_use(loop_args, extra, message):
    out = CliRunner().invoke(cli, ["loop", *extra])
    assert out.exit_code == 2 and message in out.output
    assert loop_args == {}


def test_the_messages_name_each_option_to_drop(tmp_path):
    import click

    from openinterpretability.cli.runs import cli_loop_helpers as clh

    with pytest.raises(click.UsageError) as mixed:
        clh._resolve_agents("a/b", "", "", "zai", "", "", 0, "", False)
    assert mixed.value.message == (
        "--ask runs the agents in sessions: drop --proposer, --reviewer, --provider and --batch"
    )
    for given, message in (
        (("zai", ""), "--ask-reviewer needs --ask"),
        (("", "zai"), "--ask-mock-reviewer needs --ask"),
        (("", "", True), "--ask-session-proposer needs --ask"),
    ):
        with pytest.raises(click.UsageError) as alone:
            session = given[2:] == (True,)
            clh._resolve_agents("", "", "deepseek", "", given[0], "", 0, given[1], session)
        assert alone.value.message == message
    for k in range(8):  # each option on its own
        options = ["zai" if i == k else "" for i in range(8)]
        with pytest.raises(click.UsageError) as resumed:
            clh._resume_command(tmp_path, *options)
        assert resumed.value.message == (
            "--resume replays the saved run: drop --proposer, --reviewer, --provider, "
            "--ask, --ask-reviewer, --ask-mock-reviewer, --ask-session-proposer and --batch"
        )


def test_loop_ask_needs_a_judge_model(loop_args, monkeypatch):
    from openinterpretability.core.exceptions import AgentError

    def no_key(env=None):
        raise AgentError("no key")

    monkeypatch.setattr("openinterpretability.agents.jev.api_key", no_key)
    out = CliRunner().invoke(cli, ["loop", "--ask", "zai"])
    assert out.exit_code == 2 and "--ask needs a judge model" in out.output
    assert "TYPESAFE_API_KEY" in out.output


def test_an_asked_loops_later_turns_run_through_a_runner(monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    monkeypatch.setattr(el, "next_turn", lambda slug, wiki: _plan("revise"))
    runs = []
    monkeypatch.setattr(
        el, "run_work", lambda w, k, key, run=None, ready=True: runs.append(run) or "VERIFIED"
    )
    options = el.Options("external/p", "external/r", until_verified=True, max_turns=2, asks=ASKS)
    assert el.more_turns(options, "explore", "m/a/L0/N1-positive", "NEEDS_REVISION") == "VERIFIED"
    assert len(runs) == 1 and isinstance(runs[0], er.Runner)


# #9218: a hook runs checks on the draft before the reviewer's prompt is written.

EMIT = (
    "uv run open-interpretability review --audit-file submissions/s.json "
    "--emit-prompt exchange/s/review.prompt.md"
)


def test_the_checks_before_the_review_see_the_submission_and_pass():
    ran, seen = [], []
    run = er.Runner(command=ran.append, pre_review=(lambda path: seen.append(path),))
    run.run(Step("Write the reviewer prompt", [EMIT]))
    assert seen == [Path("submissions/s.json")] and ran == [EMIT]


def test_a_check_that_fails_the_draft_stops_before_the_reviewer():
    ran = []
    checks = (lambda path: None, lambda path: "too broad", lambda path: "never asked")
    run = er.Runner(command=ran.append, pre_review=checks)
    with pytest.raises(er.DraftRejected, match="^too broad$"):
        run.run(Step("Write the reviewer prompt", [EMIT]))
    assert ran == []  # no prompt, so no reviewer and no judge


def test_the_checks_run_only_before_the_reviewer_prompt():
    seen = []
    run = er.Runner(command=lambda c: None, pre_review=(seen.append,))
    run.run(Step("Review", ["uv run open-interpretability review --audit-file s.json --probes p"]))
    run.run(Step("Scan", ["uv run open-interpretability audit --emit-prompt x"]))
    assert seen == [] and er.Runner().pre_review == ()


# #9215: --resume skips finished steps and recovers models from run.json or the provider.


def test_save_and_load_run_round_trip(tmp_path):
    nested = tmp_path / "a" / "b"
    steps = [Step("Scan", ["uv run open-interpretability audit --evidence-out ev.json"], "note")]
    saved = er.save_run(nested, steps, {ASKED_PROPOSER: "external/p"})
    assert saved == nested / RUN_STATE
    raw = saved.read_text()
    assert raw.endswith("\n") and "\n  " in raw
    # Saving again into the same directory succeeds (exist_ok=True).
    er.save_run(nested, steps, {ASKED_PROPOSER: "external/p"})
    loaded_steps, loaded_models = er.load_run(nested)
    assert loaded_steps == steps
    assert loaded_models == {ASKED_PROPOSER: "external/p"}
    # Omitted optional keys default to empty note and empty models.
    saved.write_text('{"steps": [{"title": "T", "commands": ["git status"]}]}\n')
    bare_steps, bare_models = er.load_run(nested)
    assert bare_steps == [Step("T", ["git status"], "")] and bare_models == {}


def test_load_run_errors_when_missing_or_invalid(tmp_path):
    with pytest.raises(el.LoopError, match="nothing to resume"):
        er.load_run(tmp_path)
    (tmp_path / RUN_STATE).write_text("{not json")
    with pytest.raises(el.LoopError, match="cannot read"):
        er.load_run(tmp_path)


def test_runner_start_and_ask_persist_run_state(tmp_path):
    fake = Fake()
    oi = "uv run open-interpretability"
    steps = [Step("p", [f"{oi} ask --provider zai --agent neuron-proposer ev.prompt.md"])]
    run = er.Runner(sh=fake.sh, command=fake.command, exchange_dir=tmp_path)
    el.run_steps(steps, run)
    loaded_steps, loaded_models = er.load_run(tmp_path)
    assert loaded_steps == steps
    assert loaded_models == {ASKED_PROPOSER: "external/p"}
    # With no exchange_dir, start() leaves nothing on disk.
    el.run_steps([Step("t", ["git status"])], er.Runner(command=lambda c: None))
    # With exchange_dir set but start() not called (_steps empty), _ask does not write run.json.
    unstarted = tmp_path / "unstarted"
    er.Runner(sh=fake.sh, command=fake.command, exchange_dir=unstarted).run_command(
        f"{oi} ask --provider zai --agent neuron-proposer ev.prompt.md"
    )
    assert not (unstarted / RUN_STATE).exists()


def test_resume_skips_finished_outputs_and_recovers_asked_models(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(el, "say", said.append)
    ev = tmp_path / "ev.json"
    ev.write_text("{}")
    hyp = tmp_path / "ev.hypothesis.json"
    hyp.write_text("{}")
    sub = tmp_path / "sub.json"
    sub.write_text("{}")
    rev_prompt = tmp_path / "review.prompt.md"
    rev_prompt.write_text("prompt")
    probes = tmp_path / "review.probes.json"
    probes.write_text("{}")
    scores = tmp_path / "score.scores.json"
    scores.write_text("{}")
    oi = "uv run open-interpretability"
    ev_prompt = tmp_path / "ev.prompt.md"
    steps = [
        Step("Scan", [f"{oi} audit --evidence-out {ev}"]),
        Step("Propose", [f"{oi} ask --provider zai --agent neuron-proposer {ev_prompt}"]),
        Step("Submit", [f"{oi} audit --agent-model {ASKED_PROPOSER} --out {sub}"]),
        Step("Emit", [f"{oi} review --audit-file {sub} --emit-prompt {rev_prompt}"]),
        Step("Review ask", [f"{oi} ask --provider deepseek --agent neuron-reviewer {rev_prompt}"]),
        Step("Score", [f"{oi} score --audit-file {sub} --out {scores}"]),
        Step(
            "Final",
            [f"{oi} review --audit-file {sub} --probes {probes} --agent-model {ASKED_REVIEWER}"],
        ),
    ]
    er.save_run(tmp_path, steps, {})
    fake = Fake()
    injected = er.Runner(sh=fake.sh, command=fake.command)
    er.resume_run(tmp_path, runner_obj=injected)
    assert injected.exchange_dir == tmp_path
    # Only the final review ran; all finished steps were skipped and models recovered.
    assert len(fake.ran) == 1
    assert "--agent-model external/deepseek" in fake.ran[0]
    assert any("skipping finished step" in msg for msg in said)
    assert any("keeping existing" in msg for msg in said)


def test_resume_runs_missing_outputs_and_uses_saved_model(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    (tmp_path / "ev.hypothesis.json").write_text("{}")
    oi = "uv run open-interpretability"
    ev_prompt = tmp_path / "ev.prompt.md"
    steps = [
        Step("Propose", [f"{oi} ask --provider zai --agent neuron-proposer {ev_prompt}"]),
        Step("Submit", [f"{oi} audit --agent-model {ASKED_PROPOSER} --out {tmp_path}/sub.json"]),
    ]
    er.save_run(tmp_path, steps, {ASKED_PROPOSER: "external/saved-p"})
    fake = Fake()
    er.resume_run(tmp_path, runner_obj=er.Runner(sh=fake.sh, command=fake.command))
    assert fake.ran == [f"{oi} audit --agent-model external/saved-p --out {tmp_path}/sub.json"]


def test_resume_default_runner_and_unknown_agent_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    ran = []
    monkeypatch.setattr(el, "sh", lambda args: ran.append(args) or "")
    done_out = tmp_path / "done.json"
    done_out.write_text("{}")
    oi = "uv run open-interpretability"
    steps = [
        Step("Done", [f"{oi} audit --out {done_out}"]),
        Step("Push", [f"echo {ASKED_PROPOSER}"]),
    ]
    er.save_run(tmp_path, steps, {ASKED_PROPOSER: "external/p"})
    saved_dirs = []
    orig_save = er.save_run
    monkeypatch.setattr(er, "save_run", lambda d, s, m: saved_dirs.append(d) or orig_save(d, s, m))
    er.resume_run(tmp_path)
    assert ran == [["echo", "external/p"]]
    assert saved_dirs == [tmp_path]
    # An unknown prompt name or non-placeholder agent is not skipped or recovered.
    assert er._ask_answer(["ask", "--agent", "x", "other.prompt.md"]) is None
    run = er.Runner(resume=True)
    args = ["ask", "--provider", "zai", "--agent", "explanation-judge", "d.md"]
    run._recover_model("explanation-judge", args)
    assert run.models == {}


def test_draw_work_sets_exchange_dir_for_known_and_unknown_slug():
    options = el.Options("external/p", "external/r", asks=ASKS)
    _, run = er.draw_work(options, _plan())
    assert run is not None and run.exchange_dir == Path("exchange/m-a-L0-N1-positive")
    unknown = Candidate(
        "explore", "m/unknown", 1.0, "r", [], slug=None, audit="--model m/unknown --random"
    )
    plan_unknown = Plan(seed=1, choice=unknown, explored=True, candidates=[])
    _, run_unknown = er.draw_work(options, plan_unknown)
    assert run_unknown is not None and run_unknown.exchange_dir is None


def test_loop_resume_cli_success_and_errors(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("openinterpretability.loops.experiment_run.resume_run", seen.append)
    out = CliRunner().invoke(cli, ["loop", "--resume", str(tmp_path)])
    assert out.exit_code == 0 and f"Resumed {tmp_path}." in out.output
    assert seen == [tmp_path]
    bad = CliRunner().invoke(cli, ["loop", "--resume", str(tmp_path), "--ask", "zai"])
    assert bad.exit_code == 2 and "--resume replays the saved run" in bad.output

    def fail(_path):
        raise el.LoopError("broken run")

    monkeypatch.setattr("openinterpretability.loops.experiment_run.resume_run", fail)
    err = CliRunner().invoke(cli, ["loop", "--resume", str(tmp_path)])
    assert err.exit_code == 1 and "broken run" in err.output


def test_next_steps_proposer_provider_and_invalid_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    monkeypatch.setattr("openinterpretability.planning.planner.plan_next", lambda *a, **k: _plan())
    # Read no claims from GitHub: CI's gh has no token, and a failed read stops a draw (#12446).
    monkeypatch.setattr("openinterpretability.planning.planner_claims.unit_claims", lambda: [])
    monkeypatch.setattr(
        "openinterpretability.cli.archive.cli_registry.record_draw_entry",
        lambda *a, **k: "wiki/ledger/x.json",
    )
    monkeypatch.setattr(
        "openinterpretability.cli.archive.cli_registry._refuse_while_paused", lambda: None
    )
    cmd = [
        "next",
        "--wiki-dir",
        str(tmp_path),
        "--steps",
        "--proposer-provider",
        "zai",
        "--reviewer-provider",
        "deepseek",
    ]
    out = CliRunner().invoke(cli, cmd)
    assert out.exit_code == 0, out.output
    assert "Judge: typesafe/jev-latest\n" in out.output
    hint = "No-driver loop: uv run open-interpretability loop --ask zai --ask-reviewer deepseek"
    assert hint in out.output
    assert "ask --provider zai --agent neuron-proposer" in out.output
    single = CliRunner().invoke(
        cli,
        [
            "next",
            "--wiki-dir",
            str(tmp_path),
            "--steps",
            "--proposer-provider",
            "zai",
            "--judge",
            "none",
        ],
    )
    assert single.exit_code == 0
    assert "Judge: the subagent judges\n" in single.output
    assert "No-driver loop: uv run open-interpretability loop --ask zai\n" in single.output
    bad = CliRunner().invoke(
        cli, ["next", "--wiki-dir", str(tmp_path), "--steps", "--proposer-provider", "nope"]
    )
    assert (
        bad.exit_code == 2
        and "--proposer-provider" in bad.output
        and "unknown provider" in bad.output
    )
    bad_rev = CliRunner().invoke(
        cli, ["next", "--wiki-dir", str(tmp_path), "--steps", "--reviewer-provider", "nope"]
    )
    assert (
        bad_rev.exit_code == 2
        and "--reviewer-provider" in bad_rev.output
        and "unknown provider" in bad_rev.output
    )


def _touch(path: Path, mtime: int, text: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (mtime, mtime))
    return path


def test_freshness_helpers_check_all_input_and_output_flags(tmp_path):
    assert command_output(["review", "--probes", "p.json"]) is None
    for flag in ("--evidence-out", "--emit-prompt", "--out"):
        assert command_output(["cmd", flag, "out.json"]) == Path("out.json")
    assert command_inputs(["git", "status"]) == []
    args = ["cmd", *[tok for i, f in enumerate(INPUT_FLAGS) for tok in (f, f"in{i}.json")]]
    assert command_inputs(args) == [Path(f"in{i}.json") for i in range(len(INPUT_FLAGS))]
    missing = tmp_path / "missing.json"
    out = _touch(tmp_path / "out.json", 2000)
    older = _touch(tmp_path / "older.json", 1000)
    same = _touch(tmp_path / "same.json", 2000)
    newer = _touch(tmp_path / "newer.json", 3000)
    assert not is_fresh(missing, (older,))
    assert is_fresh(out, ())
    assert is_fresh(out, (older, same, missing))
    assert not is_fresh(out, (older, newer))


def test_resume_reruns_stale_outputs_from_an_earlier_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    oi = "uv run open-interpretability"
    sub = _touch(tmp_path / "sub.json", 2000)
    rev_prompt = _touch(tmp_path / "review.prompt.md", 2010, "turn 2 prompt")
    probes = _touch(tmp_path / "review.probes.json", 1040)  # stale from turn 1
    scores = _touch(tmp_path / "score.scores.json", 1050)  # stale from turn 1
    steps = [
        Step("Emit", [f"{oi} review --audit-file {sub} --emit-prompt {rev_prompt}"]),
        Step("Review ask", [f"{oi} ask --provider deepseek --agent neuron-reviewer {rev_prompt}"]),
        Step("Score", [f"{oi} score --audit-file {sub} --out {scores}"]),
        Step("Final", [f"{oi} review --audit-file {sub} --probes {probes} "
                       f"--agent-model {ASKED_REVIEWER} --explanation-scores {scores}"]),
    ]  # fmt: skip
    er.save_run(tmp_path, steps, {})
    fake = Fake()
    er.resume_run(tmp_path, runner_obj=er.Runner(sh=fake.sh, command=fake.command))
    # Emit is fresh (2010 >= 2000) and skipped; stale probes ask, stale score, and final review run.
    assert len(fake.ran) == 3
    assert fake.ran[0].startswith(f"{oi} ask --provider deepseek --agent neuron-reviewer")
    assert f"score --audit-file {sub} --out {scores}" in fake.ran[1]
    assert f"--explanation-scores {scores}" in fake.ran[2]


def test_resume_works_from_any_directory_and_restores_cwd(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    worktree = tmp_path / "wt"
    other = tmp_path / "other"
    other.mkdir()
    exchange = worktree / "exchange" / "m-a-L0-N1-positive"
    _touch(worktree / "wiki" / "experiments" / "rec.json", 2000)
    _touch(exchange / "ev.json", 1000)  # stale relative to rec.json
    oi = "uv run open-interpretability"
    steps = [
        Step(
            "Scan",
            [
                f"{oi} audit --reuse-scan wiki/experiments/rec.json "
                " --evidence-out exchange/m-a-L0-N1-positive/ev.json"
            ],
        )
    ]
    er.save_run(exchange, steps, {}, cwd=worktree)
    monkeypatch.chdir(other)
    seen_cwds: list[Path] = []

    def fake_command(cmd: str) -> None:
        seen_cwds.append(Path.cwd())
        assert Path("wiki/experiments/rec.json").is_file()

    rel_exchange = Path(os.path.relpath(exchange, other))
    er.resume_run(rel_exchange, runner_obj=er.Runner(command=fake_command))
    assert seen_cwds == [worktree.resolve()]
    assert Path.cwd() == other.resolve()


def test_run_workdir_fallback_and_missing_saved_cwd(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    worktree = tmp_path / "wt"
    exchange = worktree / "exchange" / "unit-key"
    exchange.mkdir(parents=True)
    # Older run.json with no "cwd" under exchange/<key> infers the worktree root.
    (exchange / RUN_STATE).write_text('{"steps": [], "models": {}}\n')
    assert run_workdir(exchange) == worktree.resolve()
    # Moved worktree (saved cwd missing) under exchange/<key> falls back to the worktree root.
    er.save_run(exchange, [], {}, cwd=tmp_path / "deleted-wt")
    assert run_workdir(exchange) == worktree.resolve()
    # Older run.json outside exchange/ returns None and resumes in place.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / RUN_STATE).write_text('{"steps": [{"title": "t", "commands": ["echo hi"]}]}\n')
    assert run_workdir(plain) is None
    ran: list[str] = []
    er.resume_run(plain, runner_obj=er.Runner(command=ran.append))
    assert ran == ["echo hi"]
    # Missing saved cwd outside exchange/ raises LoopError.
    er.save_run(plain, [], {}, cwd=tmp_path / "gone")
    with pytest.raises(el.LoopError, match="saved working directory does not exist"):
        run_workdir(plain)
