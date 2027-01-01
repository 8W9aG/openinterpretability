"""Tests for knowledge-uncertainty weighting in sweep_predict.py (#8225)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import sweep_predict as sp  # noqa: E402
import sweep_weight as sw  # noqa: E402


def test_weighted_lifts_chance_with_knowledge():
    assert sw.weighted([0.2, 0.2, 0.2], [0.0, 0.5, 1.0], 0.2) == pytest.approx([0.2, 0.22, 0.24])


def test_weight_results_reports_baseline_and_weighted_scores():
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    frame = SimpleNamespace(verified=np.array([0, 0, 1, 1, 1, 1, 0, 1, 1, 0]))
    chance = [0.1 + 0.08 * i for i in range(10)]
    knowledge = [0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.6, 0.05, 0.01, 0.02]
    got = sw.weight_results(frame, chance, knowledge)
    assert got["knowledge"] == pytest.approx({"mean": 0.218, "median": 0.15, "max": 0.6})
    modes = [(r["mode"], r["strength"]) for r in got["scores"]]
    assert modes == [
        ("none", 0.0),
        ("raw", 1.0),
        ("raw", 4.0),
        ("relative", 0.5),
        ("relative", 1.0),
        ("relative", 2.0),
        ("relative", 4.0),
    ]
    assert all(0.0 <= r["auc"] <= 1.0 for r in got["scores"])
    assert all(0.0 <= r["top_decile_rate"] <= 1.0 for r in got["scores"])
    assert got["scores"][0]["top_decile_knowledge"] >= 0.0


def test_knowledge_of_fits_an_independent_ensemble_per_fold(monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    import pandas as pd

    rows = []
    for i in range(10):
        rows.append(
            {
                "unit": f"u{i}",
                "verified": i % 2,
                "stopped": False,
                "layer": i % 3,
                "depth": 0.5,
                "pole": "positive",
                "family": "claude",
                "model": "m",
                **{c: 0.1 for c in sp.SWEEP},
            }
        )
    frame = pd.DataFrame(rows)
    seeds = []

    class FakePool:
        def __init__(self, data, *args, **kwargs):
            self.data = data

    class FakeModel:
        def __init__(self, seed):
            self.seed = seed

        def fit(self, pool):
            self.n = len(pool.data)

        def predict_proba(self, pool):
            base = 0.1 + ((self.seed % 7) + 1) * 0.05
            values = base + np.arange(len(pool.data)) * 0.001
            return np.stack([1 - values, values], axis=1)

    def fake_regularised(seed, threads):
        seeds.append((seed, threads))
        return FakeModel(seed)

    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(Pool=FakePool))
    monkeypatch.setattr(sw, "regularised_model", fake_regularised)
    got = sw.knowledge_of(frame, 2)
    assert len(got) == len(frame)
    assert all(value > 0 for value in got)
    assert len(seeds) == 5 * sw.MEMBERS
    assert {seed for seed, _ in seeds} == {sp.SEED + 1 + k for k in range(sw.MEMBERS)}


def test_weight_knowledge_flag_adds_weighting(monkeypatch, tmp_path):
    from click.testing import CliRunner

    sweep = tmp_path / "sweep.jsonl"
    sweep.write_text("{}", encoding="utf-8")
    rows = tmp_path / "verdicts.jsonl"
    rows.write_text("{}", encoding="utf-8")
    calls = []

    class Summable(list):
        def sum(self):
            return sum(self)

    class Labelled(list):
        verified = Summable([1])
        stopped = Summable([0])

    def fake_load(sweeps, rows, draws=()):
        return [], Labelled()

    def fake_held_out(frame, kind, threads):
        return {"auc": 0.7, "brier": 0.1, "ece": 0.01, "chance": [0.5]}

    def fake_knowledge(frame, threads):
        calls.append("knowledge")
        return [0.01]

    def fake_weight(frame, chance, knowledge):
        calls.append("weight")
        return {
            "knowledge": {"mean": 0.01, "median": 0.01, "max": 0.01},
            "scores": [],
        }

    monkeypatch.setattr(sp, "load", fake_load)
    monkeypatch.setattr(sp, "held_out", fake_held_out)
    monkeypatch.setattr(sp, "deciles", lambda frame, chance: [])
    monkeypatch.setattr(sw, "knowledge_of", fake_knowledge)
    monkeypatch.setattr(sw, "weight_results", fake_weight)
    monkeypatch.setattr(sp, "rank", lambda poles, labelled, threads: [])

    runner = CliRunner()
    out_weighted = tmp_path / "weighted.json"
    ranking = tmp_path / "ranking.jsonl"
    result = runner.invoke(
        sp.main,
        [
            "--sweep",
            str(sweep),
            "--rows",
            str(rows),
            "--out",
            str(out_weighted),
            "--ranking",
            str(ranking),
            "--weight-knowledge",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "weighting" in json.loads(out_weighted.read_text(encoding="utf-8"))
    assert calls == ["knowledge", "weight"]

    calls.clear()
    out_plain = tmp_path / "plain.json"
    result = runner.invoke(
        sp.main,
        [
            "--sweep",
            str(sweep),
            "--rows",
            str(rows),
            "--out",
            str(out_plain),
            "--ranking",
            str(ranking),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "weighting" not in json.loads(out_plain.read_text(encoding="utf-8"))
    assert calls == []
