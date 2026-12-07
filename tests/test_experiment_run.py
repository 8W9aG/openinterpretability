"""Draws with no driving session: each agent answers in an ``ask`` session (#9215)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import draw_steps
from openinterpretability import experiment_loop as el
from openinterpretability import experiment_run as er
from openinterpretability.agents.token_check import prompt_path
from openinterpretability.cli import cli
from openinterpretability.draw_review import ASKED_PROPOSER, ASKED_REVIEWER, Step
from openinterpretability.planner import Candidate, Plan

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
    (submit,) = [c for c in commands if "--hypothesis" in c]
    assert f"--agent-model {ASKED_PROPOSER} --out" in submit
    assert any("--judge-model typesafe/jev-latest" in c for c in commands)
    (review,) = [c for c in commands if "--probes" in c and "--check-probes" not in c]
    assert f"--agent-model {ASKED_REVIEWER} " in review
    assert not any("usage <" in c for c in commands)  # ask records each answer's usage


def test_a_proposer_without_a_provider_is_still_a_subagent():
    scan, agent, mock, _ = draw_steps._scan(_plan().choice, "x", "c", None, "s.json")
    assert agent.title.startswith("Ask `neuron-proposer`")
    assert mock.title.startswith("Mock-review the draft")


def test_the_proposer_ask_step_says_which_model_to_record():
    step = draw_steps._ask("neuron-proposer", "x/ev.prompt.md", "muse")
    assert step.title == (
        "Have muse answer as `neuron-proposer`: its own Claude Code session answers x/ev.prompt.md"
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
    assert fake.ran == ["git commit -m 'a<b'"]


def _check_step(probes: Path) -> Step:
    oi = "uv run open-interpretability"
    return Step("Show the reviewer its probes as tokens (every review)", [
        f"{oi} review --audit-file s.json --check-probes {probes}",
        f"{oi} ask --provider m --agent neuron-reviewer review.check.prompt.md",
    ])  # fmt: skip


@pytest.mark.parametrize("rewrite, rounds", [(0, 1), (1, 2), (2, 3), (5, 3)])
def test_the_token_check_repeats_while_the_reviewer_changes_its_probes(
    tmp_path, monkeypatch, rewrite, rounds
):
    said = []
    monkeypatch.setattr(el, "say", said.append)
    probes = tmp_path / "review.probes.json"
    probes.write_text("{}")
    fake = Fake(rewrite=rewrite, probes=probes)
    _runner(fake).run(_check_step(probes))
    assert len(fake.ran) == 2 * rounds == 2 * min(rewrite + 1, er.TOKEN_CHECK_ROUNDS)
    assert said == ["the reviewer changed its probes: check them again"] * min(rewrite, 3)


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

    monkeypatch.setattr("openinterpretability.cli_loop.run_loop", run_loop)
    return seen


def test_loop_ask_runs_the_agents_in_sessions_with_jev(loop_args, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    out = CliRunner().invoke(cli, ["loop", "--ask", "muse", "--ask-reviewer", "deepseek"])
    assert out.exit_code == 0, out.output
    assert loop_args["asks"] == er.Asks("muse", "deepseek", "typesafe/jev-latest")
    assert loop_args["proposer"] == "external/muse-spark-1.3"
    assert loop_args["reviewer"].startswith("external/deepseek")


def test_loop_ask_reviews_with_the_same_provider_by_default(loop_args):
    args = ["loop", "--ask", "muse", "--judge-model", "j/m"]
    assert CliRunner().invoke(cli, args).exit_code == 0
    assert loop_args["asks"] == er.Asks("muse", "muse", "j/m")


@pytest.mark.parametrize("extra, message", [
    (["--ask", "muse", "--proposer", "a/b"], "drop --proposer"),
    (["--ask", "muse", "--provider", "muse"], "drop --proposer"),
    (["--ask", "muse", "--batch", "2"], "drop --proposer"),
    (["--ask-reviewer", "muse", "--provider", "muse"], "--ask-reviewer needs --ask"),
    (["--ask", "nope", "--judge-model", "j/m"], "unknown provider"),
    (["--ask", "muse", "--ask-reviewer", "nope", "--judge-model", "j/m"], "unknown provider"),
])  # fmt: skip
def test_loop_ask_refuses_options_it_cannot_use(loop_args, extra, message):
    out = CliRunner().invoke(cli, ["loop", *extra])
    assert out.exit_code == 2 and message in out.output
    assert loop_args == {}


def test_loop_ask_needs_a_judge_model(loop_args, monkeypatch):
    from openinterpretability.core.exceptions import AgentError

    def no_key(env=None):
        raise AgentError("no key")

    monkeypatch.setattr("openinterpretability.agents.jev.api_key", no_key)
    out = CliRunner().invoke(cli, ["loop", "--ask", "muse"])
    assert out.exit_code == 2 and "--ask needs a judge model" in out.output
    assert "TYPESAFE_API_KEY" in out.output


def test_an_asked_loops_later_turns_run_through_a_runner(monkeypatch):
    monkeypatch.setattr(el, "say", lambda text: None)
    monkeypatch.setattr(el, "next_turn", lambda slug, wiki: _plan("revise"))
    runs = []
    monkeypatch.setattr(el, "run_work", lambda w, k, key, run=None: runs.append(run) or "VERIFIED")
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
