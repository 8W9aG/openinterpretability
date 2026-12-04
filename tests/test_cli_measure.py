"""`open-interpretability measure`: a proposer measures its own texts (#8945)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from openinterpretability import claude_sessions, cli_measure, model_worker
from openinterpretability.cli import cli
from openinterpretability.core.schemas import (
    ActivatingExample,
    NeuronIdentifier,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.harness.units import NeuronUnit, peak_strength

IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="positive")
HIGH, LOW = "aaaa", "mmm"  # the toy neuron peaks at 0.67 and 0.01 on these


def _evidence(scale: float, floor: bool | None = False) -> ScanEvidence:
    example = ActivatingExample(
        text="ab", tokens=["a", "b"], activations=[0.0, scale], max_activation=scale,
        max_token_index=1,
    )  # fmt: skip
    return ScanEvidence(identifier=IDENT, top_examples=[example], first_token_floor=floor)


@pytest.fixture
def loaded(monkeypatch, toy_runner):
    calls = []

    def load(*args):
        calls.append(args)
        return toy_runner

    monkeypatch.setattr("openinterpretability.cli._load_runner", load)
    return toy_runner, calls


def _peaks(runner, skip_first: bool = False) -> tuple[float, float]:
    unit = NeuronUnit(IDENT, skip_first)
    high, low = peak_strength(runner, unit, HIGH), peak_strength(runner, unit, LOW)
    assert high > 4 * low  # far apart, so the line can fall between them
    return high, low


def _write(tmp_path, evidence: ScanEvidence):
    path = tmp_path / "ev.json"
    path.write_text(evidence.model_dump_json())
    return path


def _invoke(*args, stdin: str | None = None):
    return CliRunner().invoke(cli, ["measure", *map(str, args)], input=stdin)


def test_text_report_puts_the_policy_line_between_two_texts(tmp_path, loaded):
    runner, calls = loaded
    peak, quiet = _peaks(runner)
    line = ReviewPolicy().activation_threshold
    scale = (peak + quiet) / (2 * line)  # the line falls half way between the two peaks
    texts = (HIGH, LOW)
    path = _write(tmp_path, _evidence(scale))
    result = _invoke(path, "--text", texts[0], "--text", texts[1])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == (
        f"{IDENT}: recorded max {scale:.4g}; active at or above {line:g} × max "
        f"({line * scale:.4g})."
    )
    policy = ReviewPolicy()
    assert lines[1] == (
        f"The review needs specificity >= {policy.min_specificity:g} and sensitivity >= "
        f"{policy.min_sensitivity:g}."
    )
    assert lines[2].startswith(f"{peak / scale:.3f}  active      ")
    assert lines[2].endswith(repr(texts[0]))
    assert lines[3].startswith(f"{quiet / scale:.3f}  inactive    ")
    assert lines[4] == "1 of 2 measured texts active."
    assert calls == [("toy/model", "cpu", "float32", None, None)]  # the CPU by default


def test_json_skips_the_first_token_of_a_floored_unit(tmp_path, loaded):
    runner, _ = loaded
    peak, _quiet = _peaks(runner, skip_first=True)
    path = _write(tmp_path, _evidence(peak, floor=True))
    result = _invoke(path, "--text", "a", "--file", "-", "--json", stdin=f"{HIGH}\n\n  \n{LOW}\n")
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["unit"] == str(IDENT)
    assert report["max_activation"] == peak
    assert report["activation_threshold"] == ReviewPolicy().activation_threshold
    assert report["first_token_floor"] is True
    assert report["min_specificity"] == ReviewPolicy().min_specificity
    assert report["min_sensitivity"] == ReviewPolicy().min_sensitivity
    one, *rest = report["texts"]
    assert one == {"text": "a", "measured": False}  # one token, and the first is skipped
    assert [row["text"] for row in rest] == [HIGH, LOW]
    unit = NeuronUnit(IDENT, skip_first=True)
    for row in rest:
        strength = peak_strength(runner, unit, row["text"])
        assert row["strength"] == round(strength, 6)
        assert row["fraction"] == round(strength / peak, 4)
        assert row["peak_position"] >= 1
        assert row["active"] == (strength / peak >= ReviewPolicy().activation_threshold)
    assert max(row["fraction"] for row in rest) == 1.0


def test_text_file_lines_follow_the_text_options(tmp_path, loaded):
    runner, _ = loaded
    texts = tmp_path / "texts.txt"
    texts.write_text(f"{LOW}\n\n{HIGH}\n")
    path = _write(tmp_path, _evidence(1.0))
    result = _invoke(path, "--text", "abc", "--file", texts, "--json")
    assert result.exit_code == 0, result.output
    assert [r["text"] for r in json.loads(result.stdout)["texts"]] == ["abc", LOW, HIGH]


def test_no_text_is_a_usage_error(tmp_path, loaded):
    _, calls = loaded
    result = _invoke(_write(tmp_path, _evidence(1.0)))
    assert result.exit_code == 2
    assert "Give at least one text with --text or --file." in result.output
    assert calls == []  # no model loaded


def test_no_positive_max_is_an_error(tmp_path, loaded):
    result = _invoke(_write(tmp_path, _evidence(0.0)), "--text", HIGH)
    assert result.exit_code == 1
    assert "The evidence has no positive max activation." in result.output


def test_a_peak_exactly_on_the_line_is_active(monkeypatch):
    line = ReviewPolicy().activation_threshold
    readings = {"on": (line * 8.0, "x", 1), "under": (line * 8.0 - 1e-6, "y", 2)}
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: readings[text],
    )
    evidence = SimpleNamespace(
        identifier=IDENT, first_token_floor=None, head_profile=None, dictionary_profile=None,
        top_examples=[SimpleNamespace(max_activation=2.0), SimpleNamespace(max_activation=8.0)],
    )  # fmt: skip
    report = cli_measure.measure_texts(None, evidence, ["on", "under"], ReviewPolicy())
    assert report["max_activation"] == 8.0  # the largest top example
    assert report["first_token_floor"] is False
    on, under = report["texts"]
    assert on == {"text": "on", "measured": True, "fraction": round(line, 4),
                  "strength": round(line * 8.0, 6), "peak_token": "x", "peak_position": 1,
                  "active": True}  # fmt: skip
    assert under["active"] is False


def test_a_loop_session_may_run_measure_through_the_worker():
    allowed, denied = claude_sessions.TOOLS["experiment"]
    command = "uv run open-interpretability measure ev.json --file -"

    def matches(pattern: str) -> bool:
        return pattern.startswith("Bash(") and command.startswith(pattern[5:].rstrip(":*)"))

    assert any(matches(p) for p in allowed)
    assert not any(matches(p) for p in denied)
    assert model_worker.command_of(["measure", "ev.json"]) in model_worker.FORWARDED


def test_evidence_with_no_top_examples_is_an_error():
    with pytest.raises(click.ClickException, match=r"^The evidence has no positive max"):
        cli_measure.measure_texts(None, SimpleNamespace(top_examples=[]), ["a b"], ReviewPolicy())


def test_text_report_lists_an_unmeasured_text_then_goes_on(tmp_path, loaded):
    runner, _ = loaded
    peak, _quiet = _peaks(runner, skip_first=True)
    path = _write(tmp_path, _evidence(peak, floor=True))
    result = _invoke(path, "--text", "a", "--text", HIGH)
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[1] == "The first token is not measured."
    assert lines[3] == "  -    unmeasured          'a'"
    reading = peak_strength(runner, NeuronUnit(IDENT, skip_first=True), HIGH)
    token = runner.tokenizer.decode(runner.tokenizer.encode("a"))  # every token of HIGH is "a"
    assert lines[4] == f"{reading / peak:.3f}  active      {token!r}@1  {HIGH!r}"
    assert lines[5] == "1 of 1 measured texts active."
