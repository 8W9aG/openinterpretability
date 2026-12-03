"""The census of two-concept claims and failure shapes (scripts/two_concept_census.py, #3216)."""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import two_concept_census as tc  # noqa: E402

PASS = {"specificity": True, "sensitivity": True}


def _record(status: str, claim: str, gates: dict, misfires=(), peak: float = 2.0) -> dict:
    """Return a minimal experiment record with failed hard negatives at ``misfires``."""
    tests = [{"kind": "hard_negative", "passed": False, "activation": a} for a in misfires] + [
        {"kind": "hard_negative", "passed": True, "activation": 9.0},
        {"kind": "positive_holdout", "passed": False, "activation": 9.0},
    ]
    return {
        "submission": {"natural_language_explanation": claim, "max_activation": peak},
        "verdict": {"status": status, "adversarial_test_results": tests,
                    "metrics": {"gates": gates}},
    }  # fmt: skip


@pytest.mark.parametrize(
    ("gates", "shape"),
    [
        ({"specificity": False, "sensitivity": True}, "too_narrow"),
        ({"specificity": True, "sensitivity": False}, "too_broad"),
        ({"specificity": False, "sensitivity": False}, "both"),
        (PASS, "other"),
        ({}, "other"),
    ],
)
def test_failure_shape(gates, shape):
    assert tc.failure_shape(gates) == shape


@pytest.mark.parametrize(
    ("claim", "two"),
    [
        ("Topic detector for two domains: cars and music.", True),
        ("A weaker second job fires on code newlines.", True),
        ("Polysemantic detector with three triggers.", True),
        ("Fires on music words depending on context.", True),
        ("Fires on the word 'to' in any sentence.", False),
        ("Fires on two tokens in a row.", False),
    ],
)
def test_two_concept_screen(claim, two):
    assert bool(tc.TWO_CONCEPT.search(claim)) is two


def test_census_row_counts_strong_misfires_only():
    record = _record("REJECTED", "one claim", {"specificity": False, "sensitivity": True},
                     misfires=(1.0, 0.99, 1.5))  # fmt: skip
    row = tc.census_row(Path("wiki/experiments/m/L1/N2-positive/20260101T000000Z.json"), record)
    assert row == {
        "path": "wiki/experiments/m/L1/N2-positive/20260101T000000Z.json",
        "unit": "wiki/experiments/m/L1/N2-positive",
        "timestamp": "20260101T000000Z",
        "status": "REJECTED",
        "two_concept": False,
        "failure": "too_narrow",
        "misfires": 3,
        "strong_misfires": 2,
    }


def test_census_row_verified_has_no_failure_and_zero_peak_no_strong():
    record = _record("VERIFIED", "two jobs here", PASS, misfires=(1.0,), peak=0.0)
    row = tc.census_row(Path("u/T.json"), record)
    assert row["failure"] is None
    assert row["two_concept"] is True
    assert row["strong_misfires"] == 0


def _row(unit, ts, status, two):
    return {"unit": unit, "timestamp": ts, "status": status, "two_concept": two}


def test_chains_compare_first_verified_with_failed_record_before_it():
    rows = [
        _row("a", "2", "VERIFIED", True), _row("a", "1", "REJECTED", False),
        _row("a", "3", "VERIFIED", False),  # after the first VERIFIED: ignored
        _row("b", "1", "VERIFIED", False), _row("b", "2", "REJECTED", True),  # verified first
        _row("c", "1", "NEEDS_REVISION", True), _row("c", "2", "VERIFIED", False),
        _row("d", "1", "REJECTED", True),  # never verified
    ]  # fmt: skip
    assert tc.chains(rows) == {"one->two": 1, "two->one": 1}


def test_summarise():
    rows = [
        {**_row("a", "1", "REJECTED", False), "failure": "too_narrow", "strong_misfires": 2},
        {**_row("a", "2", "VERIFIED", True), "failure": None, "strong_misfires": 0},
        {**_row("b", "1", "NEEDS_REVISION", True), "failure": "too_narrow", "strong_misfires": 1},
    ]
    assert tc.summarise(rows) == {
        "records": 3,
        "by_status": {"REJECTED": 1, "VERIFIED": 1, "NEEDS_REVISION": 1},
        "two_concept_by_status": {"VERIFIED": 1, "NEEDS_REVISION": 1},
        "failure_shapes": {"too_narrow": 2},
        "too_narrow_with_strong_misfires": 1,
        "chains": {"one->two": 1},
    }


def test_main_writes_one_row_per_record(tmp_path):
    unit = tmp_path / "wiki" / "m" / "L0" / "N1-positive"
    unit.mkdir(parents=True)
    claim = "two domains: cars and music"
    record = _record("NEEDS_REVISION", claim, {"specificity": True, "sensitivity": False})
    (unit / "20260101T000000Z.json").write_text(json.dumps(record))
    out = tmp_path / "out.jsonl"
    result = CliRunner().invoke(tc.main, ["--wiki", str(tmp_path / "wiki"), "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["failure"] for r in rows] == ["too_broad"]
    assert json.loads(result.output)["records"] == 1
