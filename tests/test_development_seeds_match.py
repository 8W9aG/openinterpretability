"""``scripts/development_seeds_match.py``: matching seed poles to the original run (#16473)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import development_seeds_match as seeds  # noqa: E402


def test_parse_pole_and_selection_slugs(tmp_path):
    assert seeds.parse_pole("m-seed1/L3/N7-negative") == (3, 7, "negative")
    path = tmp_path / "results.jsonl"
    rows = [
        {"table": "pole", "slug": "a"}, {"table": "loss", "step": 0},
        {"table": "pole", "slug": "a"}, {"table": "pole", "slug": "b"},
    ]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert seeds.selection_slugs(path) == ["a", "b"]


def _match(layer, neuron, pole, pearson):
    return SimpleNamespace(layer=layer, neuron_idx=neuron, pole=pole, pearson=pearson)


def test_match_row_flags_a_same_index_mutual_match():
    unit = (1, 7, "positive")
    sisters = SimpleNamespace(
        matches=[_match(1, 7, "positive", 0.9)], back=[_match(1, 7, "positive", 0.9)],
        rotated=0.3,
    )  # fmt: skip
    row = seeds.match_row(1, "m-seed1", "m-seed1/L1/N7-positive", unit, sisters)
    assert row["same_index"] and row["mutual"] and row["above_rotated"]
    assert row["pearson"] == 0.9 and row["rotated"] == 0.3


def test_match_row_flags_a_match_at_another_index():
    unit = (1, 7, "positive")
    sisters = SimpleNamespace(
        matches=[_match(2, 4, "negative", 0.2)], back=[_match(0, 3, "positive", 0.2)],
        rotated=0.4,
    )  # fmt: skip
    row = seeds.match_row(1, "m-seed1", "m-seed1/L1/N7-positive", unit, sisters)
    assert not row["same_index"] and not row["mutual"] and not row["above_rotated"]
    assert row["match_layer"] == 2 and row["match_neuron"] == 4 and row["match_pole"] == "negative"


def test_seed_summary_counts_matches_and_correlation_bands():
    rows = [
        {"seed": 1, "pearson": 0.4, "rotated": 0.2, "same_index": False,
         "above_rotated": True, "mutual": True},
        {"seed": 1, "pearson": 0.2, "rotated": 0.3, "same_index": False,
         "above_rotated": False, "mutual": False},
    ]  # fmt: skip
    same = {0: {"median": 0.01, "p90": 0.15, "high_share": 0.0}, 1: {"median": -0.01,
            "p90": 0.19, "high_share": 0.0}}  # fmt: skip
    out = seeds.seed_summary(1, "m-seed1", rows, same)
    assert out["poles"] == 2 and out["above_rotated"] == 1 and out["mutual"] == 1
    assert out["same_index_matches"] == 0
    assert out["median_pearson"] == 0.3 and out["median_rotated"] == 0.25
    assert out["same_index_corr_median"] == 0.0
    assert out["same_index_corr_p90"] == pytest.approx(0.186)


def test_seed_summary_handles_no_poles():
    out = seeds.seed_summary(2, "m-seed2", [], {})
    assert out["poles"] == 0 and out["median_pearson"] is None
