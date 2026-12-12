"""A draw's steps with Jev as the judge and another provider reviewing (#8425)."""

from openinterpretability import draw_steps
from openinterpretability.draw_steps import Others, _review


def _text(steps) -> str:
    return "\n".join([s.title for s in steps] + [c for s in steps for c in s.commands])


def test_an_api_judge_replaces_the_judge_subagents():
    steps = _review("sub.json", "ex/k", "c.jsonl", None, False, Others(judge="typesafe/jev-latest"))
    text = _text(steps)
    assert ("score --audit-file sub.json --corpus c.jsonl --judge-model typesafe/jev-latest "
            "--out ex/k/score.scores.json") in text  # fmt: skip
    assert "explanation-judge" not in text and "--emit-task" not in text
    scored = next(s for s in steps if s.title == "Score the explanation with typesafe/jev-latest")
    assert scored.note == (
        "This command replaces the `explanation-judge` subagents: don't start them."
    )
    assert "--explanation-scores ex/k/score.scores.json" in steps[-1].commands[0]
    assert "neuron-reviewer" in steps[1].title and "external/<reviewer model ID>" in text


def test_another_provider_reviews_in_its_own_session():
    jev = Others(judge="typesafe/jev-latest", reviewer_provider="muse")
    text = _text(_review("sub.json", "ex/k", "c.jsonl", None, False, jev))
    assert ("ask --provider muse --agent neuron-reviewer ex/k/review.prompt.md") in text
    assert "--agent-model external/<model that `ask` printed>" in text
    judged = _text(_review("sub.json", "ex/k", "c.jsonl", None, False, Others(None, "muse")))
    assert "ask --provider muse" in judged and "explanation-judge" in judged  # judges stay
    assert "score --task ex/k/score.task.json" in judged


def test_without_others_the_steps_are_unchanged():
    old = _text(_review("sub.json", "ex/k", "c.jsonl", None, False))
    assert "neuron-reviewer" in old and "explanation-judge" in old and " ask " not in old
    api = _text(_review("sub.json", "ex/k", "c.jsonl", "m/x", False, Others("typesafe/jev-latest")))
    want = "--agent-model m/x --judge-model typesafe/jev-latest"
    assert "verify --audit-file sub.json --corpus c.jsonl " + want in api
    assert Others() == draw_steps.NO_OTHERS


def _plan():
    from openinterpretability.planner import Candidate, Plan

    c = Candidate(kind="explore", model="Qwen/Qwen2.5-0.5B", slug=None, weight=1.0,
                  rationale="why", commands=[],
                  audit="--model Qwen/Qwen2.5-0.5B --random --seed 1 --pole positive")  # fmt: skip
    return Plan(1, c, True, [c])


def test_steps_pass_the_reviewing_provider_and_the_judge_through():
    text = draw_steps.render(
        draw_steps.steps(_plan(), judge="typesafe/jev-latest", reviewer_provider="muse")
    )
    assert "ask --provider muse --agent neuron-reviewer" in text
    assert "--judge-model typesafe/jev-latest --out" in text


def test_the_notes_tell_the_driver_what_to_record():
    from openinterpretability.draw_review import (
        _ask_reviewer,
        _parallel_review_and_judges,
        _reviewer_only,
    )

    assert _reviewer_only("ex", None).note == (
        "Give it only its own path. Note the model ID it reports."
    )
    assert _ask_reviewer("ex", "muse").note == (
        "It prints `model: external/<id>`. Record that model as the reviewer. Don't start a "
        "local `neuron-reviewer` subagent in its place: it runs on this session's provider, "
        "so it is not the review that the loop asked for."
    )
    both = _parallel_review_and_judges("ex", "muse")
    assert both.commands[0] == (
        "uv run open-interpretability ask --provider muse --agent neuron-reviewer "
        "ex/review.prompt.md"
    )
    assert both.title.startswith("Have muse review: `ask` answers ex/")
    assert _parallel_review_and_judges("ex", "muse").note == (
        "Run `ask` in the background and start both judges in the same turn. "
        "Record the model that `ask` prints as the reviewer."
    )


def test_next_prints_the_judge_and_checks_the_reviewing_provider(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from openinterpretability import providers
    from openinterpretability.cli import cli

    monkeypatch.setattr(providers, "dotenv_paths", lambda: [])
    base = ["next", "--wiki-dir", str(tmp_path), "--no-claims", "--steps"]
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    auto = CliRunner().invoke(cli, [*base, "--reviewer-provider", "muse"])
    assert auto.exit_code == 0, auto.output
    assert "Judge: typesafe/jev-latest" in auto.output
    assert (
        "ask --provider muse" in auto.output and "--judge-model typesafe/jev-latest" in auto.output
    )
    monkeypatch.delenv("TYPESAFE_API_KEY")
    none = CliRunner().invoke(cli, base)
    assert "Judge: the subagent judges" in none.output and "explanation-judge" in none.output
    bad = CliRunner().invoke(cli, [*base, "--reviewer-provider", "nope"])
    assert bad.exit_code == 2 and "Invalid value for --reviewer-provider:" in bad.output
    assert "unknown provider 'nope'" in bad.output


def test_steps_use_the_week_they_are_given():
    rendered = draw_steps.render(draw_steps.steps(_plan(), weekly_corpus=True, week="2026-W40"))
    assert "Qwen--Qwen2-5-0-5B-2026-W40.jsonl" in rendered


def test_every_review_path_shows_the_reviewer_its_tokens():
    """The token check stays when a judge model scores, and runs through `ask` (#3258)."""
    check = "review --audit-file sub.json --check-probes ex/k/review.probes.json"
    ask = "ask --provider muse --agent neuron-reviewer ex/k/review.check.prompt.md"
    jev = _review("sub.json", "ex/k", "c.jsonl", None, False, Others("typesafe/jev-latest"))
    assert jev[2].title == "Show the reviewer its probes as tokens (every review)"
    assert check in jev[2].commands[0] and "with SendMessage" in jev[2].note
    for others in (Others("typesafe/jev-latest", "muse"), Others(None, "muse")):
        step = next(s for s in _review("sub.json", "ex/k", "c.jsonl", None, False, others)
                    if s.title.startswith("Show the reviewer"))  # fmt: skip
        assert check in step.commands[0] and step.commands[1].endswith(ask)
        assert step.note.startswith("A new muse session answers ex/k/review.check.prompt.md; ")
        assert "SendMessage" not in step.note and "Run the check once:" in step.note


def test_the_token_check_note_follows_its_rounds(monkeypatch):
    """One round says to check once; more rounds say to check again, with the count."""
    from openinterpretability.agents import token_check
    from openinterpretability.draw_review import _token_check

    once = _token_check("sub.json", "ex/k").note
    assert "Run the check once: don't check the rewritten probes again (#12827). " in once
    assert "run the check again" not in once
    monkeypatch.setattr(token_check, "TOKEN_CHECK_ROUNDS", 3)
    more = _token_check("sub.json", "ex/k").note
    assert (
        "If it changed any probe, run the check again, so new probes are checked too, "
        "until it changes none (at most 3 rounds). If the command prints"
    ) in more
    assert "Run the check once" not in more


def test_each_review_path_prints_exactly_its_steps():
    """Every title, command and note of each review path, as reviewed for #3258."""
    import json
    from pathlib import Path

    cases = json.loads((Path(__file__).parent / "fixtures/draw_review_steps.json").read_text())
    assert len(cases) == 6
    for name, case in cases.items():
        others = Others(case["judge"], case["provider"])
        steps = _review("sub.json", "ex/k", "c.jsonl", case["reviewer"], case["independent"],
                        others)  # fmt: skip
        got = [{"title": s.title, "commands": s.commands, "note": s.note} for s in steps]
        assert got == case["steps"], name
