"""The cost account of the copy family's explanations (scripts/explanation_cost.py, #5240)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import explanation_cost as ec  # noqa: E402
import figures_explanation_cost as fec  # noqa: E402

A = ec.Attempt


def _record(prompt: str, written: str, units: list[str], coverage: float = 0.9) -> dict:
    """An explanation record with only the fields that the account reads."""
    return {"prompt": prompt, "written": written, "prompt_coverage": coverage,
            "coverage_detail": {"minimal_units": units}}  # fmt: skip


def test_a_time_becomes_the_file_name_form():
    assert ec.stamp("2026-12-16T06:15:15.490538Z") == "20261216T061515Z"


def test_unit_labels_map_to_experiment_folders():
    assert ec.unit_dir("L2/H3") == "L2/H3"
    assert ec.unit_dir("L4/N1700+") == "L4/N1700-positive"
    assert ec.unit_dir("L3/N1183\u2212") == "L3/N1183-negative"
    assert ec.unit_dir("L3/N1183-") == "L3/N1183-negative"
    with pytest.raises(ValueError, match="not a unit"):
        ec.unit_dir("blocks.3")
    with pytest.raises(ValueError, match="needs a sign"):
        ec.unit_dir("L3/N5")


def test_each_prompt_gets_its_first_record_after_the_freeze():
    records = [
        _record("p", "2026-12-01T00:00:00Z", ["L0/H0"]),  # before the freeze
        _record("p", "2026-12-17T00:00:00Z", ["L0/H2"]),
        _record("p", "2026-12-16T00:00:00Z", ["L0/H1"]),
        _record("q", "2026-12-16T00:00:00Z", ["L0/H3"]),
        _record("other", "2026-12-16T00:00:00Z", ["L0/H4"]),
    ]
    got = ec.select_records(records, ["p", "q"], "20261212T202400Z")
    assert list(got) == ["p", "q"]
    assert got["p"]["coverage_detail"]["minimal_units"] == ["L0/H1"]
    with pytest.raises(KeyError, match="1 prompts"):
        ec.select_records(records, ["p", "missing"], "20261212T202400Z")


def test_the_first_verified_time_ignores_other_verdicts():
    attempts = [A("u", "3", "VERIFIED"), A("u", "2", "REJECTED"), A("u", "4", "VERIFIED"),
                A("v", "1", "NEEDS_REVISION")]  # fmt: skip
    assert ec.first_verified(attempts) == {"u": "3"}


def test_the_cost_splits_reused_new_and_unverified_units():
    selected = {
        "p": _record("p", "", ["L0/H0", "L1/N2+"], 0.85),
        "q": _record("q", "", ["L0/H0", "L2/N3\u2212", "L3/H1"], 0.79),
    }
    attempts = [
        A("L0/H0", "20261101T000000Z", "VERIFIED"),  # reused: verified before the start
        A("L0/H0", "20261201T000000Z", "VERIFIED"),
        A("L1/N2-positive", "20261201T000000Z", "REJECTED"),
        A("L1/N2-positive", "20261202T000000Z", "VERIFIED"),  # new
        A("L2/N3-negative", "20261101T000000Z", "REJECTED"),  # never verified
        A("L9/H9", "20261203T000000Z", "VERIFIED"),  # in the window, on no used unit
        A("L3/H1", "20261220T000000Z", "VERIFIED"),  # after the end: not counted
    ]
    got = ec.cost_summary(selected, attempts, "20261126T000000Z", "20261212T000000Z", 0.8)
    assert got["prompts"] == 2 and got["at_target"] == 1
    assert got["coverage_min"] == 0.79 and got["coverage_mean"] == 0.82
    assert got["unit_uses"] == 5 and got["distinct_units"] == 4 and got["distinct_heads"] == 2
    assert got["units_per_prompt_min"] == 2 and got["units_per_prompt_max"] == 3
    assert got["units_in_every_prompt"] == 1 and got["units_in_one_prompt"] == 3
    assert (got["reused_units"], got["new_units"], got["unverified_units"]) == (1, 1, 2)
    assert got["experiments_before"] == 2 and got["experiments_before_on_units"] == 2
    assert got["experiments_window"] == 4 and got["verified_window"] == 3
    assert got["experiments_window_on_units"] == 3
    assert got["experiments_per_prompt"] == 2.0 and got["experiments_per_new_unit"] == 3.0


def test_the_cost_has_no_rate_per_new_unit_without_new_units():
    selected = {"p": _record("p", "", ["L0/H0"])}
    got = ec.cost_summary(selected, [], "20261126T000000Z", "20261212T000000Z", 0.8)
    assert got["new_units"] == 0 and got["experiments_per_new_unit"] is None


def test_the_footprint_counts_studied_and_stopped_units():
    fix = {
        "chosen": {
            "setting": "F-full",
            "interference": {"footprint": 10, "unstudied": 6},
            "reproduction": {
                "heldout_right": 7,
                "heldout": 9,
                "unseen_right": 20,
                "unseen": 30,
            },  # fmt: skip
        },
        "evidence": [{"after": " a", "target": " a"}, {"after": " b", "target": " a"}],
        "stopped_footprint": ["M/L1/N2-positive", "M/L5/N1-positive"],
    }
    got = ec.footprint_summary(fix, {"L1/N2-positive"})
    assert (got["footprint"], got["studied"], got["studied_share"]) == (10, 4, 0.4)
    assert got["stopped"] == 2 and got["stopped_in_explanations"] == 1
    assert (got["fixed_train"], got["train"]) == (1, 2)
    assert (got["fixed_heldout"], got["heldout"], got["fixed_unseen"]) == (7, 9, 20)


def test_days_count_only_the_window():
    attempts = [A("u", "20261127T010000Z", "VERIFIED"), A("u", "20261127T020000Z", "REJECTED"),
                A("u", "20261125T000000Z", "VERIFIED"), A("u", "20261129T000000Z", "VERIFIED"),
                A("u", "20261213T000000Z", "VERIFIED")]  # fmt: skip
    got = ec.daily(attempts, "20261126T000000Z", "20261212T000000Z")
    assert got == [{"day": "20261127", "experiments": 2, "verified": 1},
                   {"day": "20261129", "experiments": 1, "verified": 1}]  # fmt: skip


def test_records_load_with_their_folder_time_and_verdict(tmp_path):
    folder = tmp_path / "L3" / "N5-positive"
    folder.mkdir(parents=True)
    (folder / "20261201T000000Z.json").write_text(json.dumps({"verdict": {"status": "VERIFIED"}}))
    (folder / "README.json").write_text("{}")  # not a record: no time in its name
    assert ec.load_attempts(tmp_path) == [A("L3/N5-positive", "20261201T000000Z", "VERIFIED")]


def test_the_running_totals_start_at_zero_and_skip_empty_days():
    days = [{"day": "20261129", "experiments": 3, "verified": 1},
            {"day": "20261127", "experiments": 2, "verified": 2}]  # fmt: skip
    assert fec.cumulative(days) == ([0, 1, 3], [0, 2, 5], [0, 2, 3])


def test_the_figure_names_the_totals():
    rows = [
        {"table": "explanation_cost", "prompts": 2, "experiments_window": 5, "new_units": 1,
         "distinct_units": 4, "reused_units": 1},
        {"table": "explanation_cost_day", "day": "20261127", "experiments": 2, "verified": 2},
        {"table": "explanation_cost_day", "day": "20261129", "experiments": 3, "verified": 1},
    ]  # fmt: skip
    svg = fec.build(rows)["explanation-cost.svg"].render()
    assert "took 5 experiments in 3 days, for 1 new units" in svg
    assert "all: 5" in svg and "passed: 3" in svg and "4 units used" in svg
