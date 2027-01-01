"""Tests for independent ensembles in verdict_calibration.py (#8225)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import verdict_calibration as vc  # noqa: E402


def test_ensemble_summary_computes_mutual_information():
    members = [0.2, 0.4, 0.9]
    got = vc.ensemble_summary(members)
    mean = sum(members) / len(members)
    spread = sum((q - mean) ** 2 for q in members) / len(members)
    knowledge = vc.entropy(mean) - sum(map(vc.entropy, members)) / len(members)
    assert got["mean"] == pytest.approx(mean)
    assert got["spread"] == pytest.approx(spread)
    assert got["knowledge"] == pytest.approx(knowledge)


def test_brier_by_tercile_orders_by_the_named_uncertainty():
    rows = [
        {"knowledge": 0.0, "independent_knowledge": 5.0, "p": 0.1, "y": 0},
        {"knowledge": 1.0, "independent_knowledge": 4.0, "p": 0.2, "y": 0},
        {"knowledge": 2.0, "independent_knowledge": 3.0, "p": 0.9, "y": 1},
        {"knowledge": 3.0, "independent_knowledge": 2.0, "p": 0.8, "y": 1},
        {"knowledge": 4.0, "independent_knowledge": 1.0, "p": 0.7, "y": 1},
        {"knowledge": 5.0, "independent_knowledge": 0.0, "p": 0.6, "y": 1},
    ]
    assert vc.brier_by_tercile(rows, "knowledge", "p") == pytest.approx([0.025, 0.025, 0.125])
    assert vc.brier_by_tercile(rows, "independent_knowledge", "p") == pytest.approx(
        [0.125, 0.025, 0.025]
    )


def test_independent_members_fits_one_seeded_model_per_member(monkeypatch):
    np = pytest.importorskip("numpy")
    calls = []

    class FakeModel:
        def __init__(self, seed):
            self.seed = seed

        def fit(self, pool):
            self.fit_pool = pool

        def predict_proba(self, pool):
            value = (self.seed - vc.SEED) / 10
            return np.array([[1 - value, value] for _ in range(3)])

    def fake_regularised(seed, threads):
        calls.append((seed, threads))
        return FakeModel(seed)

    monkeypatch.setattr(vc, "regularised_model", fake_regularised)
    got = vc.independent_members("fit-pool", "test-pool", 2)
    assert calls == [(vc.SEED + 1 + k, 2) for k in range(vc.MEMBERS)]
    assert len(got) == vc.MEMBERS
    assert got[0] == pytest.approx([0.1] * 3)


def test_regularised_model_uses_the_tuned_configuration():
    pytest.importorskip("catboost")
    model = vc.regularised_model(123, 2)
    params = model.get_params()
    assert params["iterations"] == 300
    assert params["depth"] == 5
    assert params["learning_rate"] == 0.05
    assert params["random_strength"] == 8.0
    assert params["l2_leaf_reg"] == 3.0
    assert params["random_seed"] == 123
    assert params["thread_count"] == 2


def test_report_includes_both_uncertainty_estimates():
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    pytest.importorskip("numpy")
    rows = []
    for i in range(12):
        y = i % 2
        p = 0.2 + 0.05 * i
        rows.append(
            {
                "row": i,
                "y": y,
                "raw": p,
                "ensemble": p,
                "venn_abers": p,
                "knowledge": i / 12,
                "independent_knowledge": (11 - i) / 12,
                "spread": 0.01 * i,
                "independent_spread": 0.01 * i,
                "p0": p - 0.1,
                "p1": p + 0.1,
                "alpha": 2.0 + i % 3,
                "beta": 2.0 + i % 2,
            }
        )
    result = vc.report(rows)
    assert result["brier_by_knowledge_tercile"] == pytest.approx(
        vc.brier_by_tercile(rows, "knowledge")
    )
    assert result["brier_by_independent_knowledge_tercile"] == pytest.approx(
        vc.brier_by_tercile(rows, "independent_knowledge")
    )
    assert "independent_knowledge" in result["uncertainty_vs_error"]
    assert "independent_spread" in result["uncertainty_vs_error"]
    assert "width" in result["uncertainty_vs_error"]
    assert not math.isnan(result["uncertainty_vs_error"]["independent_knowledge"])
