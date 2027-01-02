"""Multi-draft scoring, ranking, caching and proposer instructions (#9211)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    SelfCheckDraft,
)
from openinterpretability.core.analysis.rivals import MAX_RIVALS
from openinterpretability.core.schemas import (
    ActivatingExample,
    NeuronIdentifier,
    ReviewPolicy,
    ScanEvidence,
)
from openinterpretability.scans.measure_drafts import (
    _fmt_rate,
    _pick_winner,
    _same_test_set,
    format_drafts_report,
    measure_drafts,
)

ROOT = Path(__file__).resolve().parents[1]
IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="positive")


def _evidence(scale: float, floor: bool | None = False) -> ScanEvidence:
    example = ActivatingExample(
        text="ab", tokens=["a", "b"], activations=[0.0, scale], max_activation=scale,
        max_token_index=1,
    )  # fmt: skip
    return ScanEvidence(identifier=IDENT, top_examples=[example], first_token_floor=floor)


def _draft(
    explanation: str,
    checks: list[tuple[str, bool]],
    pairs: list[tuple[str, str, float]],
) -> HypothesisDraft:
    return HypothesisDraft(
        explanation=explanation,
        activating_tokens=["a"],
        mechanism="retrospective",
        counterfactuals=[
            CounterfactualDraft(
                base_prompt=b, counterfactual_prompt=c, expected_delta=d, rationale="r"
            )
            for b, c, d in pairs
        ],
        self_checks=[SelfCheckDraft(text=t, predicted_active=p) for t, p in checks],
    )


def test_helpers_format_rate_same_test_set_and_tie_breaking():
    assert _fmt_rate(None) == "n/a"
    assert _fmt_rate(0.876) == "0.88"

    pairs = [("a", "b", 0.5)] * 3
    empty = _draft("e", [], pairs)
    d1 = _draft("d1", [("x", True), ("y", False)], pairs)
    d2 = _draft("d2", [("y", True), ("x", False)], pairs)
    d3 = _draft("d3", [("x", True), ("z", False)], pairs)

    assert _same_test_set([]) is False
    assert _same_test_set([("empty", empty), ("d1", d1)]) is False
    assert _same_test_set([("d1", d1), ("d2", d2)]) is True
    assert _same_test_set([("d1", d1), ("d3", d3)]) is False

    assert _pick_winner([]) is None
    assert _pick_winner([{"eligible": False, "balanced_accuracy": 1.0}]) is None

    # Tie-breaking: BA > specificity > sensitivity (measured over None) > earlier order.
    rows = [
        {"eligible": False, "balanced_accuracy": 1.0, "specificity": 1.0, "sensitivity": 1.0},
        {"eligible": True, "balanced_accuracy": 0.8, "specificity": None, "sensitivity": 1.0},
        {"eligible": True, "balanced_accuracy": 0.8, "specificity": 0.0, "sensitivity": None},
        {"eligible": True, "balanced_accuracy": 0.8, "specificity": 0.0, "sensitivity": 0.0},
        {"eligible": True, "balanced_accuracy": 0.8, "specificity": 0.0, "sensitivity": 0.0},
    ]
    assert _pick_winner(rows) == 3  # spec 0.0 > None, sens 0.0 > None, earlier index 3 > 4

    rows_sens = [
        {"eligible": True, "balanced_accuracy": 0.8, "specificity": 0.8, "sensitivity": 0.6},
        {"eligible": True, "balanced_accuracy": 0.8, "specificity": 0.8, "sensitivity": 0.9},
    ]
    assert _pick_winner(rows_sens) == 1

    rows_ba = [
        {"eligible": True, "balanced_accuracy": 0.7, "specificity": 1.0, "sensitivity": 1.0},
        {"eligible": True, "balanced_accuracy": 0.9, "specificity": 0.8, "sensitivity": 1.0},
    ]
    assert _pick_winner(rows_ba) == 1


def test_measure_drafts_caches_texts_and_picks_best_eligible(monkeypatch):
    readings = {
        "pos1": (3.2, "p", 1),  # 0.80 -> active
        "pos2": (2.0, "p", 1),  # 0.50 -> active
        "neg1": (0.4, "n", 1),  # 0.10 -> inactive
        "neg2": (0.2, "n", 1),  # 0.05 -> inactive
    }
    calls: list[str] = []

    def fake_peak(_runner, _unit, text):
        calls.append(text)
        return readings[text]

    monkeypatch.setattr("openinterpretability.agents.proposer_refine.peak_reading", fake_peak)
    good_pairs = [("pos1", "neg1", 0.7), ("pos2", "neg2", 0.45), ("neg1", "neg1", 0.0)]
    bad_pairs = [("pos1", "neg1", -0.8), ("pos2", "neg2", -0.8), ("neg1", "neg1", 0.0)]
    d_narrow = _draft(
        "narrow",
        [("pos1", True), ("pos2", False), ("neg1", False), ("neg2", False)],
        good_pairs,
    )
    d_best = _draft(
        "exact",
        [("pos1", True), ("pos2", True), ("neg1", False), ("neg2", False)],
        good_pairs,
    )
    d_bad_cf = _draft(
        "bad cf",
        [("pos1", True), ("pos2", True), ("neg1", False), ("neg2", False)],
        bad_pairs,
    )
    policy = ReviewPolicy()
    report = measure_drafts(
        None,
        _evidence(4.0, floor=True),
        [("d1.json", d_narrow), ("d2.json", d_best), ("d3.json", d_bad_cf)],
        policy,
    )
    # Each unique text across all self_checks and counterfactuals runs once.
    assert sorted(calls) == ["neg1", "neg2", "pos1", "pos2"]
    assert report["unit"] == str(IDENT)
    assert report["max_activation"] == 4.0
    assert report["activation_threshold"] == policy.activation_threshold
    assert report["first_token_floor"] is True
    assert report["min_specificity"] == policy.min_specificity
    assert report["min_sensitivity"] == policy.min_sensitivity
    assert report["min_counterfactual_reproduction"] == policy.min_counterfactual_reproduction
    assert report["drafts_considered"] == 3
    assert report["same_test_set"] is True
    assert report["winner_index"] == 1
    assert report["winner_path"] == "d2.json"
    assert report["warnings"] == []
    assert [r["balanced_accuracy"] for r in report["drafts"]] == [0.75, 1.0, 1.0]
    assert [r["eligible"] for r in report["drafts"]] == [True, True, False]
    assert [r["explanation"] for r in report["drafts"]] == ["narrow", "exact", "bad cf"]
    assert report["drafts"][0]["warnings"] == [
        "Self-check specificity 0.67 is below the review gate (0.8)."
    ]
    assert report["drafts"][1]["warnings"] == []
    assert report["drafts"][2]["warnings"] == [
        "Counterfactual reproduction 0.33 is below the review gate (0.75)."
    ]

    text = format_drafts_report(report)
    lines = text.splitlines()
    assert lines[0] == f"{IDENT}: recorded max 4; active at or above 0.25 × max (1)."
    assert lines[1] == "The first token is not measured."
    assert lines[2] == "Gates: specificity >= 0.8, sensitivity >= 0.6, counterfactuals >= 0.75."
    assert "1. d1.json  BA 0.75  spec 0.67  sens 1.00  cf 3/3 (1.00, PASS)" in lines
    assert (
        "   Warning (d1.json): Self-check specificity 0.67 is below the review gate (0.8)." in lines
    )
    assert "2. d2.json  BA 1.00  spec 1.00  sens 1.00  cf 3/3 (1.00, PASS)  <- WINNER" in lines
    assert "3. d3.json  BA 1.00  spec 1.00  sens 1.00  cf 1/3 (0.33, FAIL)" in lines
    assert (
        "   Warning (d3.json): Counterfactual reproduction 0.33 is below the review gate (0.75)."
        in lines
    )
    assert "Winner: draft 2 (d2.json), balanced accuracy 1.00 across 3 drafts." in lines
    assert (
        f"Submit it with up to {MAX_RIVALS} other drafts' explanations in rivals "
        "and drafts_considered=3." in lines
    )

    # Custom activation_threshold flows into measure_self_checks (pos2=0.50 drops below 0.6).
    strict_policy = ReviewPolicy(activation_threshold=0.6)
    strict = measure_drafts(
        None,
        _evidence(4.0, floor=False),
        [("d1.json", d_narrow), ("d2.json", d_best)],
        strict_policy,
    )
    assert strict["winner_index"] == 0
    assert strict["drafts"][0]["balanced_accuracy"] == 1.0
    assert strict["drafts"][1]["balanced_accuracy"] == round((1.0 + 2 / 3) / 2, 6)


def test_measure_drafts_warns_on_mismatched_sets_no_winner_and_non_positive_scale(monkeypatch):
    with pytest.raises(click.ClickException, match=r"^The evidence has no positive max activation"):
        measure_drafts(None, SimpleNamespace(top_examples=[]), [], ReviewPolicy())

    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, _text: None,
    )
    pairs = [("a", "b", 0.5)] * 3
    d1 = _draft("one", [("a", True)], pairs)
    d2 = _draft("two", [("b", False)], pairs)
    report = measure_drafts(
        None, _evidence(4.0, floor=False), [("d1.json", d1), ("d2.json", d2)], ReviewPolicy()
    )
    assert report["first_token_floor"] is False
    assert report["same_test_set"] is False
    assert report["winner_index"] is None
    assert report["winner_path"] is None
    assert report["warnings"] == [
        "Drafts do not share the same non-empty self_checks test set; "
        "score every draft on the same texts.",
        "No draft passed the counterfactual check with measured self_checks; "
        "fix or replace failing drafts and run again.",
    ]
    text = format_drafts_report(report)
    assert "The first token is not measured." not in text
    assert "1. d1.json  BA n/a  spec n/a  sens n/a  cf 0/0 (n/a, FAIL)" in text
    assert "Winner: none (0 of 2 drafts eligible)." in text
    assert (
        "Warning: Drafts do not share the same non-empty self_checks test set; "
        "score every draft on the same texts." in text
    )
    assert (
        "Warning: No draft passed the counterfactual check with measured self_checks; "
        "fix or replace failing drafts and run again." in text
    )


def test_measure_drafts_with_jev_ranks_by_auroc_and_reuses_sample(monkeypatch):
    from openinterpretability.agents import jev

    readings = {"pos1": (0.4, "p", 1), "neg1": (0.025, "n", 1)}
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _r, _u, text: readings[text],
    )
    sample_calls: list[tuple] = []

    def fake_sample(_r, _ev, _pol, *, corpus_path=None, n_windows=100, seed=0):
        sample_calls.append((corpus_path, n_windows, seed))
        return {
            "unit": str(IDENT),
            "corpus": "demo",
            "scale": 4.0,
            "threshold": 1.0,
            "n_top": 1,
            "n_weak": 1,
            "n_inactive": 2,
            "windows": [
                {"text": "t", "tokens": ["t"], "peak": 3.5, "active": True, "bucket": "top"},
                {"text": "w", "tokens": ["w"], "peak": 1.4, "active": True, "bucket": "weak_band"},
                {
                    "text": "i1",
                    "tokens": ["i1"],
                    "peak": 0.1,
                    "active": False,
                    "bucket": "inactive",
                },
                {
                    "text": "i2",
                    "tokens": ["i2"],
                    "peak": 0.0,
                    "active": False,
                    "bucket": "inactive",
                },
            ],
        }

    monkeypatch.setattr(
        "openinterpretability.scans.measure_drafts.sample_scan_windows", fake_sample
    )
    monkeypatch.setenv(jev.API_KEY_ENV, "test-key")

    # Draft 1 has higher self_check BA (1.0), draft 2 has empty self_checks but better Jev AUROC.
    # Draft 3 has perfect Jev AUROC but fails counterfactuals -> ineligible.
    probs_by_expl = {
        "d1_expl": [0.6, 0.4, 0.5, 0.2],  # AUROC 0.75
        "d2_expl": [0.9, 0.7, 0.2, 0.1],  # AUROC 1.00
        "d3_expl": [0.95, 0.8, 0.1, 0.05],  # AUROC 1.00 (fails cf)
    }

    def transport(payload: dict, _key: str) -> dict:
        for expl, probs in probs_by_expl.items():
            if expl in payload["state"]:
                return {"answers": {f"t{i}": {"noul": p} for i, p in enumerate(probs, 1)}}
        raise AssertionError("unexpected explanation")

    good_pairs = [("pos1", "neg1", 0.75), ("neg1", "pos1", -0.75), ("neg1", "neg1", 0.0)]
    bad_pairs = [("pos1", "neg1", -0.75), ("neg1", "pos1", 0.75), ("neg1", "neg1", 0.0)]
    d1 = _draft("d1_expl", [("pos1", True), ("neg1", False)], good_pairs)
    d2 = _draft("d2_expl", [], good_pairs)
    d3 = _draft("d3_expl", [("pos1", True), ("neg1", False)], bad_pairs)

    from openinterpretability.core.runtime import self_check as sc_mod

    seen_counts: list[int | None] = []
    real_measure_sc = sc_mod.measure_self_checks

    def spy_measure_sc(*args, **kwargs):
        seen_counts.append(kwargs.get("drafts_considered"))
        return real_measure_sc(*args, **kwargs)

    monkeypatch.setattr(
        "openinterpretability.core.runtime.self_check.measure_self_checks", spy_measure_sc
    )
    report = measure_drafts(
        None,
        _evidence(0.5, floor=False),
        [("d1.json", d1), ("d2.json", d2), ("d3.json", d3)],
        ReviewPolicy(),
        use_jev=True,
        n_windows=4,
        seed=9,
        jev_transport=transport,
    )
    assert seen_counts == [3, 3, 3]
    assert sample_calls == [(None, 4, 9)]  # sampled once for all drafts
    assert report["jev_simulation"] == {
        "model": jev.MODEL,
        "threshold": jev.SIMULATION_THRESHOLD,
        "corpus": "demo",
        "n_windows": 4,
        "n_top": 1,
        "n_weak": 1,
        "n_inactive": 2,
    }
    assert report["winner_index"] == 1
    assert report["winner_path"] == "d2.json"
    assert [r["eligible"] for r in report["drafts"]] == [True, True, False]
    assert [r["jev_auroc"] for r in report["drafts"]] == [0.75, 1.0, 1.0]

    text = format_drafts_report(report)
    assert "2. d2.json  jev AUROC 1.00 BA 1.00  BA n/a" in text
    assert "Winner: draft 2 (d2.json), Jev AUROC 1.00 (BA 1.00) across 3 drafts." in text

    # Tie-breaker with use_jev=True: Jev AUROC > None, then BA > spec > sens > order.
    tie_rows = [
        {
            "eligible": True,
            "jev_auroc": None,
            "balanced_accuracy": 1.0,
            "specificity": 1.0,
            "sensitivity": 1.0,
        },
        {
            "eligible": True,
            "jev_auroc": 0.8,
            "balanced_accuracy": 0.5,
            "specificity": 0.5,
            "sensitivity": 0.5,
        },
        {
            "eligible": True,
            "jev_auroc": 0.8,
            "balanced_accuracy": 0.9,
            "specificity": 0.8,
            "sensitivity": 0.9,
        },
    ]
    assert _pick_winner(tie_rows, use_jev=True) == 2


def test_neuron_proposer_describes_best_of_several_drafts():
    claude_doc = (ROOT / ".claude" / "agents" / "neuron-proposer.md").read_text(encoding="utf-8")
    agy_doc = (ROOT / ".agents" / "agents" / "neuron-proposer.md").read_text(encoding="utf-8")
    for doc in (claude_doc, agy_doc):
        assert "3–5" in doc
        assert "<name>.draft-1.json" in doc
        assert "balanced accuracy" in doc
        assert "drafts_considered" in doc
        assert "rivals" in doc
        assert "--hypothesis <name>.draft-1.json" in doc
        assert "--simulate" in doc
        assert "--jev" in doc
