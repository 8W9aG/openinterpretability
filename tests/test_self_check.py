"""Proposer self-check: draft field, re-measurement, record schema and warnings (#9205)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    SelfCheckDraft,
)
from openinterpretability.agents.proposer_method import PROPOSER_METHOD
from openinterpretability.agents.reviewer import ReviewerAgent
from openinterpretability.core.schemas import (
    AuditRecord,
    NeuronIdentifier,
    ReviewPolicy,
)
from openinterpretability.core.self_check import (
    MAX_SELF_CHECKS,
    SelfCheck,
    SelfCheckReading,
    format_self_check_report,
    format_self_check_summary,
    measure_self_checks,
    self_check_warnings,
)
from openinterpretability.harness.units import NeuronUnit, peak_strength

ROOT = Path(__file__).resolve().parents[1]
IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="positive")
NEG_IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="negative")


def _draft(self_checks=(), drafts_considered=None):
    pair = CounterfactualDraft(
        base_prompt="a b", counterfactual_prompt="a c", expected_delta=0.5, rationale="r"
    )
    return HypothesisDraft(
        explanation="fires on a",
        activating_tokens=["a"],
        mechanism="retrospective",
        counterfactuals=[pair] * 3,
        self_checks=list(self_checks),
        drafts_considered=drafts_considered,
    )


def test_hypothesis_draft_self_checks_defaults_empty_and_enforces_limit():
    raw = json.loads(_draft().model_dump_json())
    del raw["self_checks"]
    del raw["drafts_considered"]
    loaded = HypothesisDraft.model_validate(raw)
    assert loaded.self_checks == []
    assert loaded.drafts_considered is None

    assert _draft(drafts_considered=4).drafts_considered == 4
    with pytest.raises(ValidationError):
        _draft(drafts_considered=0)
    with pytest.raises(ValidationError):
        SelfCheck(scale=4.0, activation_threshold=0.25, readings=[], drafts_considered=0)

    items = [
        SelfCheckDraft(text=f"text {i}", predicted_active=bool(i % 2))
        for i in range(MAX_SELF_CHECKS)
    ]
    valid = _draft(items)
    assert len(valid.self_checks) == MAX_SELF_CHECKS

    with pytest.raises(ValidationError):
        _draft([*items, SelfCheckDraft(text="extra", predicted_active=False)])


def test_measure_self_checks_computes_exact_shares_and_boundary(monkeypatch):
    policy = ReviewPolicy(activation_threshold=0.25)
    readings = {
        "on_line_pos": (2.0, "a", 1),  # 0.25 -> active, pred True -> PASS
        "below_pos": (2.0 - 1e-6, "b", 1),  # < 0.25 -> inactive, pred True -> FAIL
        "quiet_neg": (0.81234567, "c", 2),  # 0.1015 -> inactive, pred False -> PASS
        "fired_neg": (4.0, "d", 0),  # 0.50 -> active, pred False -> FAIL
        "unmeasured": None,
    }
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: readings[text],
    )
    checks = [
        SelfCheckDraft(text="on_line_pos", predicted_active=True),
        SelfCheckDraft(text="below_pos", predicted_active=True),
        SelfCheckDraft(text="quiet_neg", predicted_active=False),
        SelfCheckDraft(text="fired_neg", predicted_active=False),
        SelfCheckDraft(text="unmeasured", predicted_active=False),
    ]
    result = measure_self_checks(None, None, 8.0, checks, policy, drafts_considered=4)
    assert result.scale == 8.0
    assert result.activation_threshold == 0.25
    assert result.specificity == 0.5
    assert result.sensitivity == 0.5
    assert result.balanced_accuracy == 0.5
    assert result.drafts_considered == 4
    assert [r.passed for r in result.readings] == [True, False, True, False, None]
    assert [r.active for r in result.readings] == [True, False, False, True, None]
    assert result.readings[0] == SelfCheckReading(
        text="on_line_pos",
        predicted_active=True,
        measured=True,
        fraction=0.25,
        strength=2.0,
        peak_token="a",
        peak_position=1,
        active=True,
        passed=True,
    )
    assert (
        result.readings[1].fraction == 0.25
    )  # raw fraction < threshold even though rounded is 0.25
    assert result.readings[1].active is False
    assert result.readings[2].strength == 0.812346
    assert result.readings[2].fraction == 0.1015
    assert result.readings[4] == SelfCheckReading(
        text="unmeasured", predicted_active=False, measured=False
    )

    # Actual-class balanced accuracy differs from (specificity + sensitivity) / 2 when
    # predictions are skewed: 1/3 actual active caught (TPR=1/3), 2/2 actual inactive (TNR=1).
    skewed_readings = {
        "a1": (4.0, "a", 0),
        "a2": (4.0, "a", 0),
        "a3": (4.0, "a", 0),
        "q1": (0.4, "q", 0),
        "q2": (0.4, "q", 0),
    }
    calls: list[str] = []

    def custom_reader(text: str):
        calls.append(text)
        return skewed_readings[text]

    skewed = measure_self_checks(
        None,
        None,
        8.0,
        [
            SelfCheckDraft(text="a1", predicted_active=True),
            SelfCheckDraft(text="a2", predicted_active=False),
            SelfCheckDraft(text="a3", predicted_active=False),
            SelfCheckDraft(text="q1", predicted_active=False),
            SelfCheckDraft(text="q2", predicted_active=False),
        ],
        policy,
        read_peak=custom_reader,
    )
    assert calls == ["a1", "a2", "a3", "q1", "q2"]
    assert skewed.specificity == 0.5
    assert skewed.sensitivity == 1.0
    assert skewed.balanced_accuracy == round((1 / 3 + 1.0) / 2, 6)


def test_measure_self_checks_edge_cases(monkeypatch):
    with pytest.raises(ValueError, match=r"^scale must be positive$"):
        measure_self_checks(None, None, 0.0, [])
    with pytest.raises(ValueError, match=r"^scale must be positive$"):
        measure_self_checks(None, None, -1.0, [])

    empty = measure_self_checks(None, None, 4.0, [])
    assert empty.readings == []
    assert empty.specificity is None
    assert empty.sensitivity is None
    assert empty.balanced_accuracy is None
    assert empty.drafts_considered is None
    assert empty.activation_threshold == ReviewPolicy().activation_threshold

    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, _text: None,
    )
    unmeasured = measure_self_checks(
        None, None, 4.0, [SelfCheckDraft(text="x", predicted_active=False)]
    )
    assert unmeasured.specificity is None
    assert unmeasured.sensitivity is None
    assert unmeasured.balanced_accuracy is None
    assert unmeasured.readings[0].measured is False


def test_measure_self_checks_on_toy_runner_positive_negative_and_floor(toy_runner):
    for ident in (IDENT, NEG_IDENT):
        unit = NeuronUnit(ident, skip_first=True)
        high, low = peak_strength(toy_runner, unit, "aaaa"), peak_strength(toy_runner, unit, "mmm")
        scale = max(high, low, 0.5)
        checks = [
            SelfCheckDraft(text="a", predicted_active=False),  # 1 token, skipped on floor unit
            SelfCheckDraft(text="aaaa", predicted_active=True),
            SelfCheckDraft(text="mmm", predicted_active=False),
        ]
        result = measure_self_checks(toy_runner, unit, scale, checks)
        assert result.readings[0].measured is False
        assert result.readings[1].measured is True
        assert result.readings[1].peak_position >= 1
        assert result.readings[2].measured is True
        assert result.readings[2].peak_position >= 1


def test_self_check_warnings_and_formatting():
    policy = ReviewPolicy(min_specificity=0.8, min_sensitivity=0.6)
    missing = (
        "Draft has no self_checks; include the texts you measured, labelled by the final claim."
    )
    assert self_check_warnings(None, policy) == [missing]
    empty = SelfCheck(scale=4.0, activation_threshold=0.25, readings=[])
    assert self_check_warnings(empty, policy) == [missing]

    unmeasured = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[SelfCheckReading(text="a", predicted_active=False, measured=False)],
    )
    assert self_check_warnings(unmeasured, policy) == ["No self-check text was measured."]

    passing = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[
            SelfCheckReading(
                text="good neg",
                predicted_active=False,
                fraction=0.1,
                strength=0.4,
                peak_token="good",
                peak_position=0,
                active=False,
                passed=True,
            ),
            SelfCheckReading(
                text="good pos",
                predicted_active=True,
                fraction=0.5,
                strength=2.0,
                peak_token="pos",
                peak_position=1,
                active=True,
                passed=True,
            ),
        ],
        specificity=0.8,
        sensitivity=0.6,
        balanced_accuracy=0.7,
        drafts_considered=4,
    )
    assert self_check_warnings(passing, policy) == []
    assert format_self_check_summary(passing) == (
        "Self-check: balanced accuracy 0.70, specificity 0.80 (1/1), sensitivity 0.60 (1/1) "
        "(best of 4 drafts)."
    )
    one_draft = passing.model_copy(update={"drafts_considered": 1})
    assert format_self_check_summary(one_draft) == (
        "Self-check: balanced accuracy 0.70, specificity 0.80 (1/1), sensitivity 0.60 (1/1) "
        "(best of 1 draft)."
    )
    passing_report = format_self_check_report("m L1/N2+", False, passing, policy).splitlines()
    assert passing_report[2] == "0.100  inactive    pred inactive  PASS  'good'@0  'good neg'"
    assert passing_report[3] == "0.500  active      pred active    PASS  'pos'@1  'good pos'"

    pos_only = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[passing.readings[1]],
        specificity=None,
        sensitivity=1.0,
        balanced_accuracy=None,
    )
    assert format_self_check_summary(pos_only) == (
        "Self-check: balanced accuracy n/a, specificity n/a (0/0), sensitivity 1.00 (1/1)."
    )

    failing = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[
            SelfCheckReading(
                text="fired neg",
                predicted_active=False,
                fraction=0.5,
                strength=2.0,
                peak_token="neg",
                peak_position=1,
                active=True,
                passed=False,
            ),
            SelfCheckReading(
                text="quiet pos",
                predicted_active=True,
                fraction=0.1,
                strength=0.4,
                peak_token="pos",
                peak_position=1,
                active=False,
                passed=False,
            ),
            SelfCheckReading(text="x", predicted_active=False, measured=False),
        ],
        specificity=0.0,
        sensitivity=0.0,
        balanced_accuracy=0.0,
    )
    warnings = self_check_warnings(failing, policy)
    assert warnings == [
        "Self-check specificity 0.00 is below the review gate (0.8).",
        "Self-check sensitivity 0.00 is below the review gate (0.6).",
    ]
    report = format_self_check_report("m L1/N2+", True, failing, policy)
    lines = report.splitlines()
    assert lines[0] == "m L1/N2+: recorded max 4; active at or above 0.25 × max (1)."
    assert lines[1] == "The first token is not measured."
    assert lines[2] == "The review needs specificity >= 0.8 and sensitivity >= 0.6."
    assert lines[3] == "0.500  active      pred inactive  FAIL  'neg'@1  'fired neg'"
    assert lines[4] == "0.100  inactive    pred active    FAIL  'pos'@1  'quiet pos'"
    assert lines[5] == "  -    unmeasured  pred inactive        'x'"
    assert lines[6] == (
        "Self-check: balanced accuracy 0.00, specificity 0.00 (0/1), sensitivity 0.00 (0/1)."
    )
    assert lines[7] == "Warning: Self-check specificity 0.00 is below the review gate (0.8)."
    assert lines[8] == "Warning: Self-check sensitivity 0.00 is below the review gate (0.6)."


def test_submission_self_check_round_trips_and_never_reaches_reviewer(record):
    old_data = json.loads(record.model_dump_json())
    old_data["submission"].pop("self_check", None)
    loaded_old = AuditRecord.model_validate_json(json.dumps(old_data))
    assert loaded_old.submission.self_check is None

    secret_text = "UNIQUE_SELF_CHECK_NEAR_MISS_9205"
    check = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[
            SelfCheckReading(
                text=secret_text,
                predicted_active=False,
                fraction=0.1,
                strength=0.4,
                peak_token="UNIQUE",
                peak_position=0,
                active=False,
                passed=True,
            )
        ],
        specificity=1.0,
        sensitivity=None,
        balanced_accuracy=1.0,
        drafts_considered=3,
    )
    sub = record.submission.model_copy(update={"self_check": check})
    round_tripped = AuditRecord.model_validate_json(
        record.model_copy(update={"submission": sub}).model_dump_json()
    )
    assert round_tripped.submission.self_check == check

    # A legacy self_check without balanced_accuracy or drafts_considered still validates.
    legacy = json.loads(round_tripped.model_dump_json())
    legacy["submission"]["self_check"].pop("balanced_accuracy")
    legacy["submission"]["self_check"].pop("drafts_considered")
    loaded_legacy = AuditRecord.model_validate_json(json.dumps(legacy))
    assert loaded_legacy.submission.self_check.balanced_accuracy is None
    assert loaded_legacy.submission.self_check.drafts_considered is None

    prompt = ReviewerAgent.probe_prompt(sub)
    assert secret_text not in prompt


def test_proposer_method_and_agent_state_near_miss_and_broad_rules():
    assert "self_checks" in PROPOSER_METHOD
    assert "exception class" in PROPOSER_METHOD
    assert "concretely enough" in PROPOSER_METHOD

    agent_doc = (ROOT / ".claude" / "agents" / "neuron-proposer.md").read_text(encoding="utf-8")
    assert "self_checks" in agent_doc
    assert "exception class" in agent_doc
    assert "concretely enough" in agent_doc
    assert "--hypothesis" in agent_doc
