"""`open-interpretability measure`: a proposer measures its own texts (#8945)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import click
import pytest
from click.testing import CliRunner

from openinterpretability import model_worker
from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    SelfCheckDraft,
)
from openinterpretability.cli import cli
from openinterpretability.cli.auditing import cli_measure
from openinterpretability.core.schemas import (
    ActivatingExample,
    NeuronIdentifier,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.harness.units import NeuronUnit, peak_strength
from openinterpretability.sessions import claude_sessions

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
    assert (
        "Give at least one text with --text or --file, a pair with --pair, "
        "pass --hypothesis, pass --probes, or pass --simulate." in result.output
    )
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


def _write_hypothesis(
    tmp_path,
    checks,
    pairs=None,
    name="ev.hypothesis.json",
    explanation="fires on a",
    drafts_considered=None,
):
    if pairs is None:
        pairs = [
            CounterfactualDraft(
                base_prompt="a b", counterfactual_prompt="a c", expected_delta=0.5, rationale="r"
            )
        ] * 3
    draft = HypothesisDraft(
        explanation=explanation,
        activating_tokens=["a"],
        mechanism="retrospective",
        counterfactuals=pairs,
        self_checks=checks,
        drafts_considered=drafts_considered,
    )
    path = tmp_path / name
    path.write_text(draft.model_dump_json(), encoding="utf-8")
    return path


def test_measure_hypothesis_text_and_json(tmp_path, loaded):
    runner, calls = loaded
    peak, quiet = _peaks(runner, skip_first=True)
    line = ReviewPolicy().activation_threshold
    scale = (peak + quiet) / (2 * line)
    ev_path = _write(tmp_path, _evidence(scale, floor=True))
    delta = round((peak - quiet) / scale, 4)
    pairs = [
        CounterfactualDraft(
            base_prompt=HIGH, counterfactual_prompt=LOW, expected_delta=delta, rationale="drops"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=HIGH, expected_delta=-delta, rationale="rises"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=LOW, expected_delta=0.0, rationale="control"
        ),
    ]
    hyp_path = _write_hypothesis(
        tmp_path,
        [
            SelfCheckDraft(text="a", predicted_active=False),  # unmeasured on floor unit
            SelfCheckDraft(text=HIGH, predicted_active=False),  # fired near miss -> FAIL
            SelfCheckDraft(text=LOW, predicted_active=False),  # quiet near miss -> PASS
            SelfCheckDraft(text=HIGH, predicted_active=True),  # active -> PASS
        ],
        pairs=pairs,
        drafts_considered=4,
    )
    res_text = _invoke(ev_path, "--hypothesis", hyp_path)
    assert res_text.exit_code == 0, res_text.output
    assert res_text.stdout.startswith(f"{IDENT}: recorded max ")
    assert "The first token is not measured." in res_text.stdout
    assert "  -    unmeasured  pred inactive        'a'" in res_text.stdout
    assert "pred inactive  FAIL" in res_text.stdout
    assert "pred active    PASS" in res_text.stdout
    assert (
        "Self-check: balanced accuracy 0.75, specificity 0.50 (1/2), sensitivity 1.00 (1/1) "
        "(best of 4 drafts)." in res_text.stdout
    )
    assert "Warning: Self-check specificity 0.50 is below the review gate (0.8)." in res_text.stdout
    assert "Counterfactuals (delta tolerance max(0.1, 0.5 × |expected|); need >= 0.75):" in (
        res_text.stdout
    )
    assert "Counterfactuals: 3/3 agree (1.00; need >= 0.75, PASS)." in res_text.stdout

    res_json = _invoke(ev_path, "--hypothesis", hyp_path, "--json")
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    policy = ReviewPolicy()
    assert data["unit"] == str(IDENT)
    assert data["first_token_floor"] is True
    assert data["min_specificity"] == policy.min_specificity
    assert data["min_sensitivity"] == policy.min_sensitivity
    assert data["min_counterfactual_reproduction"] == policy.min_counterfactual_reproduction
    assert data["delta_abs_tolerance"] == policy.delta_abs_tolerance
    assert data["delta_rel_tolerance"] == policy.delta_rel_tolerance
    assert data["specificity"] == 0.5
    assert data["sensitivity"] == 1.0
    assert data["balanced_accuracy"] == 0.75
    assert data["drafts_considered"] == 4
    assert data["counterfactual_agreed"] == 3
    assert data["counterfactual_measured"] == 3
    assert data["counterfactual_reproduction"] == 1.0
    assert data["counterfactual_passed"] is True
    assert len(data["counterfactuals"]) == 3
    assert all(row["agrees"] is True for row in data["counterfactuals"])
    assert data["warnings"] == ["Self-check specificity 0.50 is below the review gate (0.8)."]
    assert len(data["readings"]) == 4
    assert calls == [("toy/model", "cpu", "float32", None, None)] * 2


def test_measure_hypothesis_without_self_checks_still_checks_pairs(tmp_path, loaded, monkeypatch):
    from openinterpretability.core.runtime import self_check

    measure = Mock(wraps=self_check.measure_self_checks)
    monkeypatch.setattr(self_check, "measure_self_checks", measure)
    runner, calls = loaded
    peak, quiet = _peaks(runner)
    scale = peak
    delta = round((peak - quiet) / scale, 4)
    ev_path = _write(tmp_path, _evidence(scale))
    pairs = [
        CounterfactualDraft(
            base_prompt=HIGH, counterfactual_prompt=LOW, expected_delta=delta, rationale="drops"
        ),
        CounterfactualDraft(
            base_prompt=HIGH, counterfactual_prompt=LOW, expected_delta=-0.8, rationale="wrong sign"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=LOW, expected_delta=0.0, rationale="control"
        ),
    ]
    hyp_path = _write_hypothesis(
        tmp_path, [], pairs=pairs, name="no-checks.hypothesis.json", drafts_considered=3
    )

    res_text = _invoke(ev_path, "--hypothesis", hyp_path)
    assert res_text.exit_code == 0, res_text.output
    assert measure.call_args.args[1] == NeuronUnit(IDENT)
    assert (
        "Self-check: balanced accuracy n/a, specificity n/a (0/0), sensitivity n/a (0/0) "
        "(best of 3 drafts)." in res_text.stdout
    )
    assert "Warning: Draft has no self_checks;" in res_text.stdout
    assert "disagree" in res_text.stdout
    assert "Counterfactuals: 2/3 agree (0.67; need >= 0.75, FAIL)." in res_text.stdout
    assert (
        "Warning: Counterfactual reproduction 0.67 is below the review gate (0.75)."
        in res_text.stdout
    )

    res_json = _invoke(ev_path, "--hypothesis", hyp_path, "--json")
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["readings"] == []
    assert data["specificity"] is None
    assert data["sensitivity"] is None
    assert data["balanced_accuracy"] is None
    assert data["drafts_considered"] == 3
    assert data["counterfactual_agreed"] == 2
    assert data["counterfactual_measured"] == 3
    assert data["counterfactual_passed"] is False
    assert data["warnings"] == [
        "Draft has no self_checks; include the texts you measured, labelled by the final claim.",
        "Counterfactual reproduction 0.67 is below the review gate (0.75).",
    ]
    assert len(calls) == 2


def test_measure_pair_option_text_and_json(tmp_path, loaded):
    runner, calls = loaded
    peak, quiet = _peaks(runner, skip_first=True)
    scale = peak
    delta = round((peak - quiet) / scale, 4)
    ev_path = _write(tmp_path, _evidence(scale, floor=True))

    res_text = _invoke(
        ev_path,
        "--pair", HIGH, LOW, str(delta),
        "--pair", LOW, HIGH, str(-delta),
        "--pair", "a", LOW, "0.5",
        "--pair", HIGH, LOW, "-0.5",
    )  # fmt: skip
    assert res_text.exit_code == 0, res_text.output
    text_lines = res_text.stdout.splitlines()
    assert text_lines[0] == (
        f"{IDENT}: recorded max {scale:.4g}; delta tolerance max(0.1, 0.5 × |expected|)."
    )
    assert text_lines[1] == "The first token is not measured."
    assert text_lines[2] == "The review needs counterfactual reproduction >= 0.75."
    assert "agree" in res_text.stdout
    assert "disagree" in res_text.stdout
    assert "unmeasured" in res_text.stdout
    assert "Counterfactuals: 2/3 agree (0.67; need >= 0.75, FAIL)." in text_lines
    assert "Warning: 1 counterfactual pair was unmeasured." in text_lines
    assert (
        "Warning: Counterfactual reproduction 0.67 is below the review gate (0.75)." in text_lines
    )

    res_json = _invoke(
        ev_path,
        "--pair", HIGH, LOW, str(delta),
        "--pair", LOW, LOW, "0.0",
        "--json",
    )  # fmt: skip
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["unit"] == str(IDENT)
    assert data["first_token_floor"] is True
    assert data["agreed"] == 2
    assert data["measured"] == 2
    assert data["reproduction"] == 1.0
    assert data["passed"] is True
    assert data["warnings"] == []
    assert [row["agrees"] for row in data["pairs"]] == [True, True]
    assert len(calls) == 2
    assert calls[0][2] == "float32"

    res_fp16 = _invoke(ev_path, "--pair", HIGH, LOW, str(delta), "--dtype", "float16", "--json")
    assert res_fp16.exit_code == 0, res_fp16.output
    assert calls[2][2] == "float16"


def test_echo_hypothesis_check_uses_given_policy(capsys):
    from openinterpretability.core.runtime.self_check import SelfCheck, SelfCheckReading

    ev = _evidence(4.0, floor=False)
    check = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[
            SelfCheckReading(
                text="café",
                predicted_active=False,
                fraction=0.1,
                strength=0.4,
                peak_token="caf",
                peak_position=0,
                active=False,
                passed=True,
            )
        ],
        specificity=0.85,
        sensitivity=None,
    )
    strict = ReviewPolicy(
        min_specificity=0.95,
        min_sensitivity=0.9,
        min_counterfactual_reproduction=0.9,
        delta_abs_tolerance=0.05,
        delta_rel_tolerance=0.25,
    )
    cli_measure._echo_hypothesis_check(ev, check, strict, as_json=True)
    raw = capsys.readouterr().out
    assert "café" in raw  # ensure_ascii=False preserves UTF-8
    data = json.loads(raw)
    assert data["min_specificity"] == 0.95
    assert data["min_sensitivity"] == 0.9
    assert "counterfactuals" not in data
    assert data["warnings"] == ["Self-check specificity 0.85 is below the review gate (0.95)."]

    cli_measure._echo_hypothesis_check(ev, check, strict, as_json=False)
    text_out = capsys.readouterr().out
    assert "The review needs specificity >= 0.95 and sensitivity >= 0.9." in text_out
    assert "Warning: Self-check specificity 0.85 is below the review gate (0.95)." in text_out

    pair_report = {
        "unit": str(IDENT),
        "max_activation": 4.0,
        "first_token_floor": False,
        "delta_abs_tolerance": 0.05,
        "delta_rel_tolerance": 0.25,
        "min_counterfactual_reproduction": 0.9,
        "pairs": [
            {
                "base_prompt": "café",
                "counterfactual_prompt": "tea",
                "expected_delta": 0.5,
                "measured": True,
                "base_fraction": 0.6,
                "base_peak_token": "caf",
                "base_peak_position": 0,
                "counterfactual_fraction": 0.1,
                "counterfactual_peak_token": "tea",
                "counterfactual_peak_position": 0,
                "observed_delta": 0.5,
                "agrees": True,
            },
            {
                "base_prompt": "a",
                "counterfactual_prompt": "b",
                "expected_delta": 0.5,
                "measured": True,
                "base_fraction": 0.2,
                "base_peak_token": "a",
                "base_peak_position": 0,
                "counterfactual_fraction": 0.2,
                "counterfactual_peak_token": "b",
                "counterfactual_peak_position": 0,
                "observed_delta": 0.0,
                "agrees": False,
            },
        ],
        "agreed": 1,
        "measured": 2,
        "reproduction": 0.5,
        "passed": False,
        "warnings": ["Counterfactual reproduction 0.50 is below the review gate (0.9)."],
    }
    cli_measure._echo_hypothesis_check(ev, check, strict, as_json=True, pairs=pair_report)
    with_pairs = json.loads(capsys.readouterr().out)
    assert with_pairs["min_counterfactual_reproduction"] == 0.9
    assert with_pairs["delta_abs_tolerance"] == 0.05
    assert with_pairs["delta_rel_tolerance"] == 0.25
    assert with_pairs["counterfactual_reproduction"] == 0.5
    assert with_pairs["counterfactual_passed"] is False
    assert with_pairs["warnings"] == [
        "Self-check specificity 0.85 is below the review gate (0.95).",
        "Counterfactual reproduction 0.50 is below the review gate (0.9).",
    ]

    cli_measure._echo_hypothesis_check(ev, check, strict, as_json=False, pairs=pair_report)
    text_pairs_lines = capsys.readouterr().out.splitlines()
    assert (
        "Counterfactuals (delta tolerance max(0.05, 0.25 × |expected|); need >= 0.9):"
        in text_pairs_lines
    )
    assert "Counterfactuals: 1/2 agree (0.50; need >= 0.9, FAIL)." in text_pairs_lines


def test_measure_mode_and_input_errors(tmp_path, loaded):
    _, calls = loaded
    ev_path = _write(tmp_path, _evidence(1.0))
    empty_hyp = _write_hypothesis(tmp_path, [])

    mix_msg = (
        "Use --simulate, --hypothesis, --probes, --pair, or --text / --file alone, not together."
    )
    for bad_args in (
        (ev_path, "--hypothesis", empty_hyp, "--text", HIGH),
        (ev_path, "--hypothesis", empty_hyp, "--pair", HIGH, LOW, "0.5"),
        (ev_path, "--pair", HIGH, LOW, "0.5", "--text", HIGH),
        (ev_path, "--pair", HIGH, LOW, "0.5", "--file", "-"),
        (ev_path, "--simulate", "fires on x", "--text", HIGH),
        (ev_path, "--simulate", "fires on x", "--hypothesis", empty_hyp),
    ):
        res = _invoke(*bad_args, stdin=f"{HIGH}\n")
        assert res.exit_code == 2
        assert mix_msg in res.output

    for extra in (("--hypothesis", empty_hyp), ("--simulate", "x"), ("--jev",)):
        res = _invoke(ev_path, "--disagreements", empty_hyp, *extra)
        assert res.exit_code == 2
        assert (
            "--disagreements takes --probes, --pair, --text and --file, "
            "not --hypothesis, --simulate or --jev.\n"
        ) in res.output

    for bad_jev in (
        (ev_path, "--jev", "--text", HIGH),
        (ev_path, "--jev", "--hypothesis", empty_hyp),
    ):
        res = _invoke(*bad_jev)
        assert res.exit_code == 2
        assert "Error: --jev requires two or more --hypothesis files.\n" in res.output

    blank_sim = _invoke(ev_path, "--simulate", "   ")
    assert blank_sim.exit_code == 2
    assert "--simulate requires a non-empty explanation." in blank_sim.output

    for bad_delta in ("nan", "inf", "-inf"):
        res = _invoke(ev_path, "--pair", HIGH, LOW, bad_delta)
        assert res.exit_code == 2
        assert "Expected delta must be finite, got" in res.output
        res = _invoke(ev_path, "--disagreements", empty_hyp, "--pair", HIGH, LOW, bad_delta)
        assert res.exit_code == 2
        assert "Expected delta must be finite, got" in res.output
    assert calls == []  # none of those errors load the model

    zero_ev = _write(tmp_path, _evidence(0.0))
    no_max_pair = _invoke(zero_ev, "--pair", HIGH, LOW, "0.5")
    assert no_max_pair.exit_code == 1
    assert "The evidence has no positive max activation." in no_max_pair.output

    hyp = _write_hypothesis(tmp_path, [SelfCheckDraft(text=HIGH, predicted_active=True)])
    no_max_hyp = _invoke(zero_ev, "--hypothesis", hyp)
    assert no_max_hyp.exit_code == 1
    assert "The evidence has no positive max activation." in no_max_hyp.output

    with pytest.raises(click.ClickException, match=r"^The hypothesis draft has no self_checks\.$"):
        cli_measure.measure_hypothesis(
            None,
            _evidence(1.0),
            SimpleNamespace(self_checks=[]),
            ReviewPolicy(),
        )
    with pytest.raises(click.ClickException, match=r"^The evidence has no positive max"):
        cli_measure.measure_hypothesis(
            None,
            _evidence(0.0),
            SimpleNamespace(self_checks=[SelfCheckDraft(text=HIGH, predicted_active=True)]),
            ReviewPolicy(),
        )

    small_ev = _write(tmp_path, _evidence(0.5))
    small = _invoke(small_ev, "--hypothesis", hyp, "--json")
    assert small.exit_code == 0, small.output
    assert json.loads(small.stdout)["scale"] == 0.5


def test_measure_multiple_hypotheses_cli_text_json_and_validation(tmp_path, loaded):
    runner, calls = loaded
    peak, quiet = _peaks(runner)
    line = ReviewPolicy().activation_threshold
    scale = (peak + quiet) / (2 * line)
    delta = round((peak - quiet) / scale, 4)
    ev_path = _write(tmp_path, _evidence(scale))

    good_pairs = [
        CounterfactualDraft(
            base_prompt=HIGH, counterfactual_prompt=LOW, expected_delta=delta, rationale="drops"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=HIGH, expected_delta=-delta, rationale="rises"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=LOW, expected_delta=0.0, rationale="control"
        ),
    ]
    bad_pairs = [
        CounterfactualDraft(
            base_prompt=HIGH, counterfactual_prompt=LOW, expected_delta=-0.9, rationale="wrong"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=HIGH, expected_delta=0.9, rationale="wrong"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=LOW, expected_delta=0.0, rationale="control"
        ),
    ]
    d1 = _write_hypothesis(
        tmp_path,
        [
            SelfCheckDraft(text=HIGH, predicted_active=False),
            SelfCheckDraft(text=LOW, predicted_active=False),
        ],
        pairs=good_pairs,
        name="d1.json",
        explanation="narrow draft",
    )
    d2 = _write_hypothesis(
        tmp_path,
        [
            SelfCheckDraft(text=HIGH, predicted_active=True),
            SelfCheckDraft(text=LOW, predicted_active=False),
        ],
        pairs=good_pairs,
        name="d2.json",
        explanation="winning draft",
    )
    d3 = _write_hypothesis(
        tmp_path,
        [
            SelfCheckDraft(text=HIGH, predicted_active=True),
            SelfCheckDraft(text=LOW, predicted_active=False),
        ],
        pairs=bad_pairs,
        name="d3.json",
        explanation="broken counterfactuals draft",
    )

    res_text = _invoke(ev_path, "--hypothesis", d1, "--hypothesis", d2, "--hypothesis", d3)
    assert res_text.exit_code == 0, res_text.output
    assert f"2. {d2}  BA 1.00  spec 1.00  sens 1.00  cf 3/3 (1.00, PASS)  <- WINNER" in (
        res_text.stdout
    )
    assert f"Winner: draft 2 ({d2}), balanced accuracy 1.00 across 3 drafts." in res_text.stdout
    assert (
        "Submit it with up to 3 other drafts' explanations in rivals and drafts_considered=3."
        in res_text.stdout
    )
    assert calls == [("toy/model", "cpu", "float32", None, None)]  # one model load for all 3 drafts

    res_json = _invoke(
        ev_path, "--hypothesis", d1, "--hypothesis", d2, "--hypothesis", d3, "--json"
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["drafts_considered"] == 3
    assert data["same_test_set"] is True
    assert data["winner_index"] == 1
    assert data["winner_path"] == str(d2)
    assert data["warnings"] == []
    assert [row["eligible"] for row in data["drafts"]] == [True, True, False]
    assert calls == [("toy/model", "cpu", "float32", None, None)] * 2

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"explanation": "incomplete"}', encoding="utf-8")
    res_bad = _invoke(ev_path, "--hypothesis", d1, "--hypothesis", bad_json)
    assert res_bad.exit_code != 0
    assert len(calls) == 2  # failed schema validation before loading the model


def test_measure_simulate_and_drafts_jev_cli(tmp_path, loaded, monkeypatch):
    from openinterpretability.agents import jev
    from openinterpretability.core.exceptions import AgentError

    runner, calls = loaded
    peak, quiet = _peaks(runner)
    line = ReviewPolicy().activation_threshold
    scale = (peak + quiet) / (2 * line)
    delta = round((peak - quiet) / scale, 4)
    ev_path = _write(tmp_path, _evidence(scale))
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text(
        "\n".join([HIGH, LOW, f"{HIGH} one", f"{LOW} one", f"{HIGH} two", f"{LOW} two"]) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(jev.API_KEY_ENV, "test-key")
    monkeypatch.setattr(
        "openinterpretability.agents.jev._post_systemone",
        lambda payload, _k: {
            "answers": {
                f"t{i}": {
                    "noul": 0.8 if HIGH in payload["state"].splitlines()[-1] or i == 1 else 0.1
                }
                for i in range(1, len(payload["questions"]) + 1)
            }
        },
    )

    sim_text = _invoke(
        ev_path,
        "--simulate",
        "fires on high",
        "--corpus",
        corpus_file,
        "--windows",
        "4",
        "--seed",
        "1",
    )
    assert sim_text.exit_code == 0, sim_text.output
    assert "Jev draft simulation (typesafe/jev-latest, threshold 0.45)." in sim_text.stdout
    assert "corpus corpus.txt" in sim_text.stdout

    sim_json = _invoke(
        ev_path, "--simulate", "fires on high", "--corpus", corpus_file, "--windows", "4", "--json"
    )
    assert sim_json.exit_code == 0, sim_json.output
    sim_data = json.loads(sim_json.stdout)
    assert sim_data["unit"] == str(IDENT)
    assert sim_data["model"] == jev.MODEL
    assert sim_data["threshold"] == jev.SIMULATION_THRESHOLD
    assert sim_data["n_windows"] == 4

    good_pairs = [
        CounterfactualDraft(
            base_prompt=HIGH, counterfactual_prompt=LOW, expected_delta=delta, rationale="r"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=HIGH, expected_delta=-delta, rationale="r"
        ),
        CounterfactualDraft(
            base_prompt=LOW, counterfactual_prompt=LOW, expected_delta=0.0, rationale="r"
        ),
    ]
    d1 = _write_hypothesis(
        tmp_path,
        [SelfCheckDraft(text=HIGH, predicted_active=True)],
        pairs=good_pairs,
        name="j1.json",
        explanation="draft one",
    )
    d2 = _write_hypothesis(
        tmp_path,
        [SelfCheckDraft(text=HIGH, predicted_active=True)],
        pairs=good_pairs,
        name="j2.json",
        explanation="draft two",
    )

    drafts_jev = _invoke(
        ev_path,
        "--hypothesis",
        d1,
        "--hypothesis",
        d2,
        "--jev",
        "--corpus",
        corpus_file,
        "--windows",
        "4",
        "--json",
    )
    assert drafts_jev.exit_code == 0, drafts_jev.output
    dj = json.loads(drafts_jev.stdout)
    assert dj["jev_simulation"]["threshold"] == jev.SIMULATION_THRESHOLD
    assert all("jev_auroc" in row for row in dj["drafts"])

    # AgentError from Jev is turned into a clean ClickException (exit code 1).
    def fail_post(_p, _k):
        raise AgentError("jev unreachable")

    monkeypatch.setattr("openinterpretability.agents.jev._post_systemone", fail_post)
    sim_err = _invoke(
        ev_path, "--simulate", "fires on high", "--corpus", corpus_file, "--windows", "4"
    )
    assert sim_err.exit_code == 1
    assert "jev unreachable" in sim_err.output

    drafts_err = _invoke(
        ev_path,
        "--hypothesis",
        d1,
        "--hypothesis",
        d2,
        "--jev",
        "--corpus",
        corpus_file,
        "--windows",
        "4",
    )
    assert drafts_err.exit_code == 1
    assert "jev unreachable" in drafts_err.output

    # --probes routes through _run_probes_mode with device, dtype and policy.
    from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet

    probes_file = tmp_path / "mock.probes.json"
    probes = ProbeSet(
        probes=[
            *[
                AdversarialProbe(
                    kind="hard_negative", text=f"{LOW} {i}", expected_active=False, rationale="n"
                )
                for i in range(6)
            ],
            *[
                AdversarialProbe(
                    kind="positive_holdout", text=f"{HIGH} {i}", expected_active=True, rationale="p"
                )
                for i in range(4)
            ],
        ]
    )
    probes_file.write_text(probes.model_dump_json(), encoding="utf-8")
    options = ("--device", "mps", "--dtype", "float16", "--json")  # the loader is a fake
    probes_res = _invoke(ev_path, "--probes", probes_file, *options)
    assert probes_res.exit_code == 0, probes_res.output
    probes_data = json.loads(probes_res.stdout)
    assert probes_data["unit"] == str(IDENT)
    assert len(calls) == 6
    assert calls[-1][1:3] == ("mps", "float16")


def test_pair_mode_loads_the_model_on_the_given_device(tmp_path, loaded):
    _, calls = loaded
    path = _write(tmp_path, _evidence(1.0))
    result = _invoke(path, "--pair", HIGH, LOW, "0.5", "--device", "mps", "--dtype", "float16")
    assert result.exit_code == 0, result.output
    assert calls == [("toy/model", "mps", "float16", None, None)]  # the loader is a fake


def test_measure_loads_evidence_model_revision(tmp_path, loaded):
    from openinterpretability.core.schemas import ExperimentProvenance, HeadIdentifier, HeadProfile

    _, calls = loaded
    prov = ExperimentProvenance(
        model_revision="stage2-rev",
        dtype="float32",
        corpus="toy",
        n_snippets=1,
        tokens_scanned=10,
        selection="random",
        harness_version="0.10.0",
    )
    ev = _evidence(1.0).model_copy(update={"provenance": prov})
    path = _write(tmp_path, ev)
    result = _invoke(path, "--text", HIGH)
    assert result.exit_code == 0, result.output
    assert calls == [("toy/model", "cpu", "float32", "stage2-rev", None)]

    head_ev = _evidence(1.0).model_copy(
        update={
            "identifier": HeadIdentifier(model_name="toy/model", layer=1, head_idx=0),
            "head_profile": HeadProfile(
                mean_output=[0.0],
                strength_floor=0.0,
                mean_tokens=1,
                previous_token_score=0.0,
                duplicate_token_score=0.0,
                induction_score=0.0,
                pattern_sequences=1,
                pattern_length=4,
                pattern_seed=0,
            ),
        }
    )
    cli_measure._load_evidence_runner(_write(tmp_path, head_ev), "cpu", "float32")
    assert calls[-1] == ("toy/model", "cpu", "float32", None, "eager")
