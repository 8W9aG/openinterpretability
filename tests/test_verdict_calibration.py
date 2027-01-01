"""Tests for independent ensembles in verdict_calibration.py (#8225)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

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


def test_fit_fold_records_independent_ensemble_and_seconds(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    import pandas as pd

    seeds = []
    classifiers = []
    pools = []

    class FakePool:
        def __init__(self, data, labels=None, cat_features=None):
            self.data = data

    class FakeClassifier:
        def __init__(self, **kwargs):
            self.seed = kwargs["random_seed"]
            self.posterior = kwargs.get("posterior_sampling", False)
            self.member_values = {}
            classifiers.append(self)

        def fit(self, pool):
            self.fit_rows = len(pool.data)

        def predict_proba(self, pool):
            n = len(pool.data)
            if self.posterior:
                values = np.linspace(0.2, 0.6, n) if n else np.array([])
            else:
                values = np.full(n, 0.1 + (self.seed % 5) * 0.1)
            return np.stack([1 - values, values], axis=1) if n else np.zeros((0, 2))

        def virtual_ensembles_predict(self, pool, prediction_type, virtual_ensembles_count):
            n = len(pool.data)
            logits = np.zeros((n, virtual_ensembles_count, 2))
            for k in range(virtual_ensembles_count):
                logits[:, k, 0] = -1.0 + 0.1 * k
            return logits

    class FakeIndependent:
        def __init__(self, seed):
            self.seed = seed

        def fit(self, pool):
            self.rows = len(pool.data)

        def predict_proba(self, pool):
            n = len(pool.data)
            value = 0.2 + 0.05 * (self.seed - vc.SEED)
            values = np.full(n, value)
            return np.stack([1 - values, values], axis=1)

    def fake_pool(data, labels=None, cat_features=None):
        pool = FakePool(data, labels, cat_features)
        pools.append(pool)
        return pool

    def fake_regularised(seed, threads):
        seeds.append((seed, threads))
        return FakeIndependent(seed)

    monkeypatch.setitem(
        sys.modules,
        "catboost",
        SimpleNamespace(CatBoostClassifier=FakeClassifier, Pool=fake_pool),
    )
    monkeypatch.setattr(vc, "regularised_model", fake_regularised)

    rows = []
    categories = {
        "model": "m",
        "kind": "pole",
        "protocol": "1",
        "proposer": "p",
        "reviewer": "r",
        "selection": "draw",
        "prev_status": "none",
    }
    for i in range(20):
        rows.append(
            {
                **categories,
                "x": float(i),
                "unit": f"u{i // 2}",
                "verified": i % 2,
            }
        )
    frame = pd.DataFrame(rows)
    out, seconds = vc.fit_fold(frame, list(range(16)), list(range(16, 20)), 1)
    assert len(out) == 4
    assert all(math.isfinite(r["independent_knowledge"]) for r in out)
    assert all(0.0 <= r["independent_ensemble"] <= 1.0 for r in out)
    assert "virtual_seconds" in seconds and "independent_seconds" in seconds
    assert seconds["virtual_seconds"] >= 0 and seconds["independent_seconds"] >= 0
    assert [c.posterior for c in classifiers] == [True]
    assert seeds == [(vc.SEED + 1 + k, 1) for k in range(vc.MEMBERS)]


def test_main_records_fold_seconds(monkeypatch, tmp_path):
    from click.testing import CliRunner

    class Frame:
        unit = type("S", (), {"iloc": staticmethod(lambda rows: [])})()
        path = unit

    def fake_fit_fold(frame, train, test, threads):
        return [{"row": 0}], {"virtual_seconds": 1.5, "independent_seconds": 4.5}

    def fake_report(rows):
        return {
            "n": len(rows),
            "verified": 1,
            "scores": {},
            "uncertainty_vs_error": {},
            "brier_by_knowledge_tercile": [0.1, 0.2, 0.3],
            "brier_by_independent_knowledge_tercile": [0.15, 0.2, 0.25],
            "beta_bins": [{"inside": True}],
        }

    monkeypatch.setattr(vc, "load", lambda rows: Frame())
    monkeypatch.setattr(vc, "splits", lambda frame: {"unit": [([], [])], "time": [([], [])]})
    monkeypatch.setattr(vc, "fit_fold", fake_fit_fold)
    monkeypatch.setattr(vc, "report", fake_report)
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text("{}\n", encoding="utf-8")
    out = tmp_path / "calibration.json"
    result = CliRunner().invoke(vc.main, ["--rows", str(rows_file), "--out", str(out)])
    assert result.exit_code == 0, result.output
    found = json.loads(out.read_text(encoding="utf-8"))
    assert found["unit"]["fold_seconds"] == [{"virtual_seconds": 1.5, "independent_seconds": 4.5}]
    assert found["time"]["brier_by_independent_knowledge_tercile"] == [0.15, 0.2, 0.25]
