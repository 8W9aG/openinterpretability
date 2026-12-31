"""The exact steps of a scan draw, for each kind and each way to propose (#9514)."""

from __future__ import annotations

import pytest

from openinterpretability.loops import draw_steps_helpers as dsh
from openinterpretability.loops.draw_review import ASKED_PROPOSER, Step
from openinterpretability.planning.planner import Candidate
from openinterpretability.sessions.ask_mock_review import mock_step

UNIT = "--model m/a --layer 0 --neuron 1 --pole positive"
CLI = "uv run open-interpretability"
AUDIT = f"{CLI} audit {UNIT} --corpus c.jsonl"
MOCK_NOTE = (
    "If the mock reviewer ran, add --mock-probes <path> (repeat per round) and "
    "--mock-reviewer-model external/<mock reviewer model ID> so provenance.costs records it."
)
# Each kind's options on the scan and on the submission.
KINDS = [
    ("explore", "", ""),
    ("revise", " --reuse-scan r.json", " --supersedes r.json"),
    ("new_hypothesis", " --reuse-scan r.json", " --supersedes r.json"),
    ("rescan", "", " --supersedes r.json"),
    ("sister", "", " --sister-of r.json"),
]


def _choice(kind: str, audit: str | None = UNIT) -> Candidate:
    return Candidate(kind, "m/a", 1.0, "r", [], slug="m/a/L0/N1-positive", record="r.json",
                     audit=audit)  # fmt: skip


def _submit(who: str, link: str, note: str) -> Step:
    command = (f"{CLI} audit --evidence x/ev.json --hypothesis x/ev.hypothesis.json "
               f"--agent-model {who}{link} --out s.json")  # fmt: skip
    return Step("Submit the hypothesis", [command], note)


@pytest.mark.parametrize(("kind", "reuse", "link"), KINDS)
def test_the_steps_with_a_driving_session(kind, reuse, link):
    sister = kind == "sister"
    assert dsh._scan(_choice(kind), "x", "c.jsonl", None, "s.json") == [
        Step(f"Scan ({dsh._SLOW})", [f"{AUDIT}{reuse} --evidence-out x/ev.json"],
             dsh._STOPPED_CHOSEN),
        dsh._agent("neuron-proposer", "x/ev.prompt.md", "x/ev.hypothesis.json"),
        *([] if sister else [dsh._mock_review("x")]),
        _submit("external/<proposer model ID>", link, "" if sister else MOCK_NOTE),
    ]  # fmt: skip


@pytest.mark.parametrize(("kind", "reuse", "link"), KINDS)
def test_the_steps_with_a_proposer_provider(kind, reuse, link):
    assert dsh._scan(_choice(kind), "x", "c.jsonl", None, "s.json", "deepseek") == [
        Step(f"Scan ({dsh._SLOW})", [f"{AUDIT}{reuse} --evidence-out x/ev.json"],
             dsh._STOPPED_CHOSEN),
        dsh._ask("neuron-proposer", "x/ev.prompt.md", "deepseek"),
        *([] if kind == "sister" else [mock_step("x", "deepseek")]),
        _submit(ASKED_PROPOSER, link, ""),
    ]  # fmt: skip


@pytest.mark.parametrize(("kind", "reuse", "link"), KINDS)
def test_the_step_with_an_api_proposer(kind, reuse, link):
    once = "" if kind == "sister" else link  # a sister's link is in its audit options already
    command = f"{AUDIT}{reuse} --agent-model a/p{once} --out s.json"
    assert dsh._scan(_choice(kind), "x", "c.jsonl", "a/p", "s.json") == [
        Step(f"Scan and propose ({dsh._SLOW})", [command], dsh._STOPPED_CHOSEN)
    ]


@pytest.mark.parametrize(
    ("audit", "note"),
    [
        (f"{UNIT} --random", dsh._STOPPED),
        (f"{UNIT} --selection random", dsh._STOPPED),
        (f"{UNIT} --selection attribution", dsh._STOPPED_CHOSEN),
        (UNIT, dsh._STOPPED_CHOSEN),
        (None, dsh._STOPPED_CHOSEN),
    ],
)
def test_only_a_random_draw_gets_the_random_draws_note(audit, note):
    assert dsh._scan(_choice("explore", audit), "x", "c", None, "s.json")[0].note == note


def test_the_mock_step_is_the_first_round_with_its_rule():
    assert mock_step("x", "deepseek") == Step(
        "Mock-review the draft in its own sessions (at most 2 rounds)",
        [
            f"{CLI} review --evidence x/ev.json --hypothesis x/ev.hypothesis.json "
            "--emit-prompt x/mock/round-1.prompt.md",
            f"{CLI} ask --provider deepseek --agent neuron-reviewer x/mock/round-1.prompt.md",
            f"{CLI} measure x/ev.json --probes x/mock/round-1.probes.json --json",
        ],
        "If the draft misses a gate, have the proposer revise it with the measured probes, "
        "then run the next round. Never give the mock probes to the real reviewer.",
    )


@pytest.mark.parametrize(
    ("audit", "options"),
    [
        (UNIT, f"{UNIT} --window-tokens 1024"),  # a record from before its model's window
        (f"{UNIT} --window-tokens 64", f"{UNIT} --window-tokens 64"),  # the record's own wins
    ],
)
def test_a_scan_gets_the_models_window_when_it_has_none(monkeypatch, audit, options):
    from openinterpretability.planning import planner

    monkeypatch.setattr(planner, "configured_windows", lambda: {"m/a": 1024})
    scan = dsh._scan(_choice("revise", audit), "x", "c.jsonl", None, "s.json")[0]
    assert scan.commands == [
        f"{CLI} audit {options} --corpus c.jsonl --reuse-scan r.json --evidence-out x/ev.json"
    ]


def test_a_scan_of_a_model_with_no_window_gets_none(monkeypatch):
    from openinterpretability.planning import planner

    monkeypatch.setattr(planner, "configured_windows", lambda: {"other/model": 1024})
    assert dsh._with_window("m/a", UNIT) == UNIT
    assert dsh._with_window("m/a", None) is None
