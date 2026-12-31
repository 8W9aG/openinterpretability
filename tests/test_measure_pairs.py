"""Counterfactual pair checking for `open-interpretability measure` (#9210)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from openinterpretability.agents.review_measurements import _delta_agrees
from openinterpretability.core.schemas import NeuronIdentifier, ReviewPolicy
from openinterpretability.scans import measure_pairs as mp

ROOT = Path(__file__).resolve().parents[1]
IDENT = NeuronIdentifier(model_name="toy/model", layer=1, neuron_idx=5, pole="positive")


def _evidence(scales: list[float], floor: bool | None = False) -> SimpleNamespace:
    return SimpleNamespace(
        identifier=IDENT,
        first_token_floor=floor,
        head_profile=None,
        dictionary_profile=None,
        superposition_profile=None,
        top_examples=[SimpleNamespace(max_activation=s) for s in scales],
    )


def test_measure_pairs_reuses_review_delta_agreement_and_tolerances(monkeypatch):
    # Scale is 10.0 so strengths divide cleanly into fractions.
    readings = {
        "base_ok": (8.0, "a", 1),
        "cf_ok": (3.0, "b", 1),
        "base_ctrl": (2.0, "c", 1),
        "cf_ctrl": (2.5, "d", 1),
        "base_bad": (6.0, "e", 1),
        "cf_bad": (5.0, "f", 1),
        "base_neg": (1.0, "g", 1),
        "cf_neg": (6.0, "h", 1),
    }
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: readings[text],
    )
    policy = ReviewPolicy(
        delta_abs_tolerance=0.1,
        delta_rel_tolerance=0.5,
        min_counterfactual_reproduction=0.75,
    )
    pairs = [
        ("base_ok", "cf_ok", 0.5),  # observed +0.5 -> agree
        ("base_ctrl", "cf_ctrl", 0.0),  # observed -0.05 within abs_tol -> agree
        ("base_bad", "cf_bad", 0.5),  # observed +0.1 vs +0.5 (tol 0.25) -> disagree
        ("base_neg", "cf_neg", -0.5),  # observed -0.5 -> agree
    ]
    report = mp.measure_pairs(None, _evidence([4.0, 10.0], floor=None), pairs, policy)
    assert report["unit"] == str(IDENT)
    assert report["max_activation"] == 10.0
    assert report["first_token_floor"] is False
    assert report["delta_abs_tolerance"] == 0.1
    assert report["delta_rel_tolerance"] == 0.5
    assert report["min_counterfactual_reproduction"] == 0.75
    assert report["agreed"] == 3
    assert report["measured"] == 4
    assert report["reproduction"] == 0.75
    assert report["passed"] is True  # exact gate boundary passes
    assert report["warnings"] == []

    for row in report["pairs"]:
        assert row["measured"] is True
        expected = _delta_agrees(row["expected_delta"], row["observed_delta"], policy)
        assert row["agrees"] is expected
    assert [row["agrees"] for row in report["pairs"]] == [True, True, False, True]
    assert report["pairs"][0] == {
        "base_prompt": "base_ok",
        "counterfactual_prompt": "cf_ok",
        "expected_delta": 0.5,
        "measured": True,
        "base_fraction": 0.8,
        "base_strength": 8.0,
        "base_peak_token": "a",
        "base_peak_position": 1,
        "counterfactual_fraction": 0.3,
        "counterfactual_strength": 3.0,
        "counterfactual_peak_token": "b",
        "counterfactual_peak_position": 1,
        "observed_delta": 0.5,
        "agrees": True,
    }


def test_measure_pairs_checks_unrounded_delta_and_sign_rule(monkeypatch):
    # Scale 10.0; observed = 0.0999999 vs expected 0.20 (tol 0.10): diff 0.1000001 > 0.10 -> False.
    # Also test sign mismatch when rel_tol is wide: observed -0.05 vs expected +0.20 -> False.
    readings = {
        "b_edge": (0.999999, "x", 1),
        "c_edge": (0.0, "y", 1),
        "b_sign": (0.0, "x", 1),
        "c_sign": (0.5, "y", 1),
    }
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: readings[text],
    )
    wide = ReviewPolicy(delta_abs_tolerance=0.1, delta_rel_tolerance=2.0)
    report = mp.measure_pairs(
        None,
        _evidence([10.0]),
        [("b_edge", "c_edge", 0.2), ("b_sign", "c_sign", 0.2)],
        wide,
    )
    # With wide rel_tol=2.0, tol=0.4 so b_edge passes, while b_sign fails the sign check.
    assert [r["agrees"] for r in report["pairs"]] == [True, False]
    assert report["reproduction"] == 0.5
    assert report["passed"] is False

    # Under default policy (abs_tol=0.1, rel_tol=0.5), tol for 0.2 is 0.1.
    # Rounded observed would be 0.1 (agrees), while unrounded 0.0999999 disagrees.
    default_report = mp.measure_pairs(
        None, _evidence([10.0]), [("b_edge", "c_edge", 0.2)], ReviewPolicy()
    )
    assert default_report["pairs"][0]["observed_delta"] == 0.1
    assert default_report["pairs"][0]["agrees"] is False
    assert default_report["passed"] is False
    assert default_report["warnings"] == [
        "Counterfactual reproduction 0.00 is below the review gate (0.75)."
    ]

    # Custom gate passes through to measure_pairs warnings too.
    strict_report = mp.measure_pairs(
        None,
        _evidence([10.0]),
        [("b_edge", "c_edge", 0.2), ("b_sign", "c_sign", 0.2)],
        ReviewPolicy(
            delta_abs_tolerance=0.1, delta_rel_tolerance=2.0, min_counterfactual_reproduction=0.9
        ),
    )
    assert strict_report["warnings"] == [
        "Counterfactual reproduction 0.50 is below the review gate (0.9)."
    ]


def test_measure_pairs_handles_unmeasured_pairs_and_empty_input(monkeypatch):
    readings = {
        "ok": (5.0, "k", 1),
        "quiet": (1.0, "q", 1),
        "one": None,
    }
    monkeypatch.setattr(
        "openinterpretability.agents.proposer_refine.peak_reading",
        lambda _runner, _unit, text: readings[text],
    )
    ev = _evidence([10.0], floor=True)

    empty = mp.measure_pairs(None, ev, [], ReviewPolicy())
    assert empty["pairs"] == []
    assert empty["agreed"] == 0
    assert empty["measured"] == 0
    assert empty["reproduction"] is None
    assert empty["passed"] is False
    assert empty["warnings"] == ["No counterfactual pair was measured."]

    # 1 measured agreeing pair + 2 unmeasured pairs (base missing, cf missing, both missing -> 3).
    mixed = mp.measure_pairs(
        None,
        ev,
        [
            ("ok", "quiet", 0.4),
            ("one", "quiet", 0.4),
            ("ok", "one", 0.4),
        ],
        ReviewPolicy(),
    )
    assert mixed["measured"] == 1
    assert mixed["agreed"] == 1
    assert mixed["reproduction"] == 1.0
    assert mixed["passed"] is True
    assert mixed["warnings"] == ["2 counterfactual pairs were unmeasured."]
    assert "base_fraction" not in mixed["pairs"][1]
    assert mixed["pairs"][1]["counterfactual_fraction"] == 0.1
    assert mixed["pairs"][2]["base_fraction"] == 0.5
    assert "counterfactual_fraction" not in mixed["pairs"][2]

    # Single unmeasured pair uses singular wording.
    one_missing = mp.measure_pairs(
        None, ev, [("ok", "quiet", 0.4), ("one", "one", 0.0)], ReviewPolicy()
    )
    assert one_missing["warnings"] == ["1 counterfactual pair was unmeasured."]
    assert "base_fraction" not in one_missing["pairs"][1]
    assert "counterfactual_fraction" not in one_missing["pairs"][1]


def test_measure_pairs_rejects_non_positive_scale():
    with pytest.raises(click.ClickException, match=r"^The evidence has no positive max"):
        mp.measure_pairs(None, _evidence([]), [], ReviewPolicy())
    with pytest.raises(click.ClickException, match=r"^The evidence has no positive max"):
        mp.measure_pairs(None, _evidence([0.0]), [], ReviewPolicy())


def test_pair_check_warnings_uses_passed_policy():
    report = {"pairs": [{}] * 4, "agreed": 3, "measured": 4}
    assert mp.pair_check_warnings(report) == []
    strict = ReviewPolicy(min_counterfactual_reproduction=0.9)
    assert mp.pair_check_warnings(report, strict) == [
        "Counterfactual reproduction 0.75 is below the review gate (0.9)."
    ]


def test_format_pairs_report_renders_agree_disagree_unmeasured_and_floor():
    report = {
        "unit": str(IDENT),
        "max_activation": 4.0,
        "first_token_floor": False,
        "delta_abs_tolerance": 0.1,
        "delta_rel_tolerance": 0.5,
        "min_counterfactual_reproduction": 0.75,
        "pairs": [
            {
                "base_prompt": "a cat",
                "counterfactual_prompt": "a dog",
                "expected_delta": 0.5,
                "measured": True,
                "base_fraction": 0.75,
                "base_peak_token": "cat",
                "base_peak_position": 1,
                "counterfactual_fraction": 0.25,
                "counterfactual_peak_token": "dog",
                "counterfactual_peak_position": 1,
                "observed_delta": 0.5,
                "agrees": True,
            },
            {
                "base_prompt": "a fox",
                "counterfactual_prompt": "a rat",
                "expected_delta": 0.5,
                "measured": True,
                "base_fraction": 0.3,
                "base_peak_token": "fox",
                "base_peak_position": 1,
                "counterfactual_fraction": 0.25,
                "counterfactual_peak_token": "rat",
                "counterfactual_peak_position": 1,
                "observed_delta": 0.05,
                "agrees": False,
            },
        ],
        "agreed": 1,
        "measured": 2,
        "reproduction": 0.5,
        "passed": False,
        "warnings": ["Counterfactual reproduction 0.50 is below the review gate (0.75)."],
    }
    text = mp.format_pairs_report(report)
    lines = text.splitlines()
    assert lines[0] == (f"{IDENT}: recorded max 4; delta tolerance max(0.1, 0.5 × |expected|).")
    assert "The first token is not measured." not in text
    assert lines[1] == "The review needs counterfactual reproduction >= 0.75."
    assert lines[2] == (
        "observed +0.500  expected +0.500  agree       "
        "base 0.750 ('cat'@1) 'a cat' -> cf 0.250 ('dog'@1) 'a dog'"
    )
    assert lines[3] == (
        "observed +0.050  expected +0.500  disagree    "
        "base 0.300 ('fox'@1) 'a fox' -> cf 0.250 ('rat'@1) 'a rat'"
    )
    assert lines[4] == "Counterfactuals: 1/2 agree (0.50; need >= 0.75, FAIL)."
    assert lines[5] == "Warning: Counterfactual reproduction 0.50 is below the review gate (0.75)."


def test_measure_pairs_uses_custom_read_peak():
    seen: list[str] = []
    readings = {"base": (3.1234567, "b", 0), "cf": (1.1234567, "c", 0)}

    def custom_read(text: str):
        seen.append(text)
        return readings[text]

    report = mp.measure_pairs(
        None,
        _evidence([4.0]),
        [("base", "cf", 0.5)],
        ReviewPolicy(),
        read_peak=custom_read,
    )
    assert seen == ["base", "cf"]
    assert report["agreed"] == 1
    assert report["passed"] is True
    assert report["pairs"][0]["base_strength"] == 3.123457
    assert report["pairs"][0]["counterfactual_strength"] == 1.123457


def test_neuron_proposer_requires_counterfactual_pair_checks():
    claude_doc = (ROOT / ".claude" / "agents" / "neuron-proposer.md").read_text(encoding="utf-8")
    agy_doc = (ROOT / ".agents" / "agents" / "neuron-proposer.md").read_text(encoding="utf-8")
    for doc in (claude_doc, agy_doc):
        assert "--pair" in doc
        assert "--hypothesis" in doc
        assert "counterfactual" in doc
        assert "agree" in doc and "disagree" in doc
        assert "Fix or replace each pair that disagrees" in doc
