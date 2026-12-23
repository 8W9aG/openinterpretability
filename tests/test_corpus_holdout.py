"""``scripts/corpus_holdout.py``: VERIFIED explanations scored on another genre (#3206)."""

import importlib.util
import sys
from pathlib import Path

import pytest

_DIR = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_DIR))
_SPEC = importlib.util.spec_from_file_location("corpus_holdout", _DIR / "corpus_holdout.py")
ch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ch)


def _pilot_row(record: str, seed: int, detection, fuzzing=None) -> dict:
    return {"record": record, "seed": seed, "detection": detection, "fuzzing": fuzzing}


def test_home_scores_keep_seed_order_and_skip_missing_kinds():
    rows = [_pilot_row("r", 1, 0.7, None), _pilot_row("r", 0, 0.6, 0.8)]
    assert ch.home_scores(rows) == {"r": {"detection": [0.6, 0.7], "fuzzing": [0.8]}}


def test_the_draw_takes_only_verified_records_with_two_detection_seeds():
    pilot = [{"record": f"v{i}", "status": "VERIFIED", "model": "a"} for i in range(5)]
    pilot += [{"record": "x", "status": "REJECTED", "model": "a"},
              {"record": "one", "status": "VERIFIED", "model": "a"}]  # fmt: skip
    home = {f"v{i}": {"detection": [0.6, 0.6]} for i in range(5)}
    home |= {"x": {"detection": [0.6, 0.6]}, "one": {"detection": [0.6]}}
    first = ch.draw(pilot, home, size=3)
    assert len(first) == 3
    assert {r["record"] for r in first} <= {f"v{i}" for i in range(5)}
    assert first == ch.draw(pilot, home, size=3)


def test_bootstrap_mean_brackets_the_mean():
    out = ch.bootstrap_mean([0.1, 0.2, 0.3, 0.4])
    assert out["mean"] == pytest.approx(0.25)
    assert out["ci"][0] <= 0.25 <= out["ci"][1]


def test_kind_report_counts_drops_beyond_seed_noise():
    sample = [{"record": r} for r in ("a", "b", "c", "d")]
    home = {r: {"detection": [0.8, 0.8]} for r in ("a", "b", "c")}
    home["c"]["detection"] = [0.70, 0.74]  # seed SD = sqrt(0.04**2 / 2)
    rows = {r: {"detection": s, "active_windows": 9}
            for r, s in (("a", 0.5), ("b", 0.81), ("c", None))}  # fmt: skip
    out = ch.kind_report(sample, rows, home, "detection")
    assert out["records"] == 2  # c has no away score, d no home score
    seed_sd = (0.04**2 / 3 / 2) ** 0.5
    assert out["seed_sd"] == pytest.approx(seed_sd)
    assert out["drop_floor"] == pytest.approx(2 * 1.5**0.5 * seed_sd)
    assert out["dropped_beyond_noise"] == 1
    assert out["rose_beyond_noise"] == 0
    assert out["away_minus_home"]["mean"] == pytest.approx((-0.3 + 0.01) / 2)
    assert out["home_near_chance"] == 0
    assert out["away_near_chance"] == 1


def test_kind_report_leaves_out_a_record_with_no_active_window():
    sample = [{"record": "a"}, {"record": "b"}]
    home = {r: {"detection": [0.8, 0.8]} for r in ("a", "b")}
    rows = {"a": {"detection": 1.0, "active_windows": 0},
            "b": {"detection": 0.6, "active_windows": 3}}  # fmt: skip
    out = ch.kind_report(sample, rows, home, "detection")
    assert out["records"] == 1
    assert out["away"]["mean"] == pytest.approx(0.6)


def test_kind_report_with_no_pairs_says_so():
    assert ch.kind_report([{"record": "a"}], {}, {}, "fuzzing") == {"records": 0}


def test_task_dir_mirrors_the_record_path():
    record = "wiki/experiments/m/L1/N2-positive/20261115T045157Z.json"
    assert ch.task_dir(record) == ch.WORK / "m/L1/N2-positive/20261115T045157Z"


def test_task_dir_and_files_of_another_genre_add_its_name():
    record = "wiki/experiments/m/L1/N2-positive/20261115T045157Z.md"
    assert ch.task_dir(record, "maths") == ch.WORK / "maths/m/L1/N2-positive/20261115T045157Z"
    assert ch.genre_files("code") == (ch.WORK, ch.ROWS, ch.REPORT)
    work, rows, report = ch.genre_files("mixed")
    assert work == ch.WORK / "mixed"
    assert rows.name == "corpus-holdout-mixed.jsonl"
    assert report.name == "corpus-holdout-mixed.json"
