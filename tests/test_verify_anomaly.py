"""Tests for scripts/verify_anomaly.py: analysis 3's label-free scores and tests (#3536)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "verify_anomaly", ROOT / "scripts" / "verify_anomaly.py"
)
assert spec and spec.loader
va = importlib.util.module_from_spec(spec)
sys.modules["verify_anomaly"] = va
spec.loader.exec_module(va)


def test_a_score_that_orders_the_passes_has_an_interval_above_half():
    scores = np.arange(200, dtype=float)
    labels = (scores >= 100).astype(int)
    assert va.auc(scores, labels) == 1.0
    low, high = va.auc_interval(scores, labels)
    assert low > 0.5 and high == 1.0


def test_the_kind_test_finds_a_kind_that_fills_the_top_tenth():
    kinds = ["rare"] * 10 + ["common"] * 90
    scores = np.array([100.0] * 10 + list(range(90)), float)
    found = va.kind_test(scores, kinds)
    assert found["p"] < va.ALPHA and found["v"] > 0.9
    assert next(iter(found["over"])) == "rare"


def test_a_score_with_no_link_to_the_kind_finds_nothing():
    rng = np.random.default_rng(1)
    kinds = list(rng.choice(["a", "b", "c"], 400))
    found = va.kind_test(rng.random(400), kinds)
    assert found["p"] > va.ALPHA


def test_the_synthetic_copy_keeps_each_columns_values():
    data = {"x": np.array([1.0, 2.0, 3.0]), "model": np.array(["m", "n", "m"])}
    fake = va.synthetic(data, np.random.default_rng(0))
    assert sorted(fake["x"]) == [1.0, 2.0, 3.0] and sorted(fake["model"]) == ["m", "m", "n"]


def test_the_summary_says_whether_any_test_passed():
    rows = [{"passed": i % 2 == 0, "kind": "a" if i < 10 else "b"} for i in range(100)]
    strong = np.array([100.0 - i for i in range(100)])  # the "a" poles score highest
    result = va.summary(rows, {"score": strong})
    assert result["score"]["kind_passes"] and result["structure"]
    assert len(result["score"]["pass_rate_by_quintile"]) == 5


def test_the_outlyingness_averages_the_draws_before_taking_the_nearest():
    first = np.array([[0.0, 4.0, 9.0]])
    second = np.array([[4.0, 0.0, 9.0]])
    assert va.outlyingness([first, second]).tolist() == [13.0 / 3]
    assert va.outlyingness([first]).tolist() == [np.sort([0.0, 4.0, 9.0])[:5].mean()]
