"""The verify predictor's features and scores (scripts/verify_predictor.py, issue #3372)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import verify_predictor as vp  # noqa: E402


def test_the_active_share_counts_bins_above_a_quarter_of_the_top():
    hist = {"bin_edges": [0.0, 1.0, 2.0, 3.0, 4.0], "counts": [6, 2, 1, 1]}
    got = vp.histogram_features(hist)
    assert got["active_share"] == pytest.approx(0.4)  # the bins from 1.0 = 0.25 of 4.0
    assert got["floor_share"] == pytest.approx(0.6)
    assert vp.histogram_features(None) == {"active_share": None, "floor_share": None}


def test_auc_and_the_gain_over_the_base_rate():
    y = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    perfect = torch.tensor([0.9, 0.8, 0.2, 0.1, 0.1], dtype=torch.float64)
    assert vp.auc(perfect, y) == 1.0
    assert vp.auc(torch.full_like(y, 0.3), y) == 0.5
    gain = vp.gain_interval(perfect, 0.4, y)
    assert gain["brier_gain"][0] > 0 and gain["log_gain"][0] > 0
    assert gain["brier_gain"][1] <= gain["brier_gain"][0] <= gain["brier_gain"][2]


def test_the_fit_recovers_a_clear_signal():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 1, generator=g, dtype=torch.float64)
    y = (torch.rand(400, generator=g, dtype=torch.float64) < torch.sigmoid(3 * x[:, 0])).double()
    w = vp.fit(x, y, penalty=0.01)
    assert 2.0 < float(w[1]) < 4.0


def _units(n):
    """Units that verify more often when their maximum is larger, oldest first."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(n, 6, generator=g, dtype=torch.float64)
    chance = torch.sigmoid(2 * x[:, 4])
    verified = torch.rand(n, generator=g, dtype=torch.float64) < chance
    return [
        {**dict(zip(vp.FEATURES, x[i, :5].tolist(), strict=True)), "depth": float(x[i, 5]),
         "model_name": f"m{i % 2}", "layer": i % 3, "pole": ("negative", "positive")[i % 5 > 2],
         "verified": bool(verified[i])}
        for i in range(n)
    ]  # fmt: skip


def test_the_draw_ranking_scores_a_pole_as_the_fitted_model_does(monkeypatch):
    from openinterpretability.planning.planner_steered import pole_score

    monkeypatch.setattr(vp, "BOOTSTRAP", 50)
    rows = _units(400)
    rows[3]["token_r2"] = None
    found = vp.draw_ranking(rows)
    assert found["units"] == 400
    assert found["held_out"]["test_units"] == 120 and found["held_out"]["auc"] > 0.75
    numeric = (*vp.FEATURES, "depth")
    y = torch.tensor([float(r["verified"]) for r in rows], dtype=torch.float64)
    w = vp.fit(vp.design(rows, rows, (), numeric), y, found["penalty"])
    # Two units of one model and one depth differ by the draw's score alone.
    a, b = rows[0], {**rows[7], "model_name": rows[0]["model_name"], "depth": rows[0]["depth"]}
    pair = torch.logit(vp.predict(w, vp.design([a, b], rows, (), numeric)))
    scores = [pole_score(found, r["pole"], r) for r in (a, b)]
    assert scores[0] - scores[1] == pytest.approx(float(pair[0] - pair[1]), abs=1e-6)


def test_the_layer_auc_pairs_units_of_one_layer_only():
    row = {"model_name": "m", "layer": 0, "verified": True}
    rows = [row, row | {"verified": False}, row | {"layer": 1, "verified": False}]
    rows += [row | {"verified": False}]
    p = torch.tensor([0.5, 0.2, 0.9, 0.5])
    assert vp.layer_auc(p, rows) == {"auc": 0.75, "pairs": 2}
    assert vp.layer_auc(p[:1], rows[:1]) == {"auc": None, "pairs": 0}


def test_the_command_writes_the_weights_or_asks_for_one_output(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    monkeypatch.setattr(vp, "BOOTSTRAP", 50)
    monkeypatch.setattr(vp, "load_units", lambda site_dir: _units(200))
    out = tmp_path / "new" / "ranking.json"
    run = CliRunner().invoke(vp.main, ["--site-dir", str(tmp_path), "--draw-ranking", str(out)])
    assert run.exit_code == 0, run.output
    assert json.loads(out.read_text())["units"] == 200
    neither = CliRunner().invoke(vp.main, ["--site-dir", str(tmp_path)])
    assert neither.exit_code == 2 and "one of --out and --draw-ranking" in neither.output
