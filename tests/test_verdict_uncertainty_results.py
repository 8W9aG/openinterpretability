"""Tests for verdict_uncertainty_results.py (#8225)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import verdict_uncertainty_results as results  # noqa: E402


def _calibration():
    return {
        "unit": {
            "n": 10,
            "verified": 4,
            "brier_by_knowledge_tercile": [0.1, 0.2, 0.3],
            "brier_by_independent_knowledge_tercile": [0.15, 0.2, 0.25],
            "uncertainty_vs_error": {
                "knowledge": 0.2,
                "independent_knowledge": 0.4,
                "spread": 0.5,
                "independent_spread": 0.6,
                "width": 0.1,
            },
            "fold_seconds": [
                {"virtual_seconds": 10.0, "independent_seconds": 40.0},
                {"virtual_seconds": 12.0, "independent_seconds": 44.0},
            ],
        }
    }


def test_rows_from_calibration_has_both_estimates_and_costs():
    rows = results.rows_from(_calibration())
    uncertainty = [r for r in rows if r["table"] == "uncertainty"]
    assert {r["estimate"] for r in uncertainty} == {"virtual", "independent"}
    virtual = next(r for r in uncertainty if r["estimate"] == "virtual")
    independent = next(r for r in uncertainty if r["estimate"] == "independent")
    assert virtual["terciles"] == [0.1, 0.2, 0.3]
    assert virtual["spearman"] == 0.2
    assert virtual["spread_spearman"] == 0.5
    assert independent["terciles"] == [0.15, 0.2, 0.25]
    assert independent["spearman"] == 0.4
    assert independent["spread_spearman"] == 0.6
    assert independent["width_spearman"] == 0.1
    costs = [r for r in rows if r["table"] == "cost"]
    assert [r["virtual_seconds"] for r in costs] == [10.0, 12.0]
    assert [r["independent_seconds"] for r in costs] == [40.0, 44.0]
    assert [r["fold"] for r in costs] == [0, 1]


def test_rows_from_weighting_has_scores_and_knowledge():
    weighting = {
        "poles": 100,
        "labelled": 20,
        "stopped": 0,
        "scores": {
            "sweep": {"auc": 0.7, "brier": 0.1, "ece": 0.02, "n": 20, "verified": 5},
            "scan": {"auc": 0.6, "brier": 0.2, "ece": 0.03, "n": 20, "verified": 5},
            "layer": {"auc": 0.5, "brier": 0.3, "ece": 0.04, "n": 20, "verified": 5},
        },
        "weighting": {
            "knowledge": {"mean": 0.02, "median": 0.01, "max": 0.05},
            "scores": [
                {
                    "mode": "none",
                    "strength": 0.0,
                    "auc": 0.7,
                    "top_decile_rate": 0.5,
                    "top_decile_knowledge": 0.01,
                    "top_decile_chance": 0.4,
                    "top_decile_n": 2,
                    "n": 20,
                    "verified": 5,
                }
            ],
        },
    }
    rows = results.rows_from(_calibration(), weighting)
    sweep = [r for r in rows if r["table"] == "sweep_scores"]
    assert {r["kind"] for r in sweep} == {"sweep", "scan", "layer"}
    meta = next(r for r in rows if r["table"] == "weighting_knowledge")
    assert meta == {
        "table": "weighting_knowledge",
        "n": 20,
        "verified": 5,
        "mean": 0.02,
        "median": 0.01,
        "max": 0.05,
    }
    weighted = next(r for r in rows if r["table"] == "weighting")
    assert weighted["mode"] == "none"
    assert weighted["top_decile_rate"] == 0.5


def test_main_writes_jsonl(tmp_path):
    from click.testing import CliRunner

    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(_calibration()), encoding="utf-8")
    weighting = tmp_path / "weighting.json"
    weighting.write_text(
        json.dumps(
            {
                "poles": 100,
                "labelled": 20,
                "stopped": 0,
                "scores": {
                    "sweep": {"auc": 0.7, "brier": 0.1, "ece": 0.02, "n": 20, "verified": 5}
                },
                "weighting": {
                    "knowledge": {"mean": 0.02, "median": 0.01, "max": 0.05},
                    "scores": [
                        {
                            "mode": "none",
                            "strength": 0.0,
                            "auc": 0.7,
                            "top_decile_rate": 0.5,
                            "top_decile_knowledge": 0.01,
                            "top_decile_chance": 0.4,
                            "top_decile_n": 2,
                            "n": 20,
                            "verified": 5,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    rows_file = tmp_path / "verdicts.jsonl"
    rows_file.write_text('{"unit": "u", "after_verified": 0, "verified": 1}\n', encoding="utf-8")
    out = tmp_path / "results.jsonl"
    result = CliRunner().invoke(
        results.main,
        [
            "--calibration",
            str(calibration),
            "--weighting",
            str(weighting),
            "--rows",
            str(rows_file),
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {row["table"] for row in rows} == {
        "uncertainty",
        "cost",
        "sweep_scores",
        "weighting_knowledge",
        "weighting",
        "dataset",
    }
