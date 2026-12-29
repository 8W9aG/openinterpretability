"""Tests for scripts/coverage_program_sim.py (#15129)."""

from __future__ import annotations

import json

import pytest

import scripts.coverage_program_sim as cps


def test_unpack_batches_validates_and_writes_programs(tmp_path):
    batches = tmp_path / "batches"
    batches.mkdir()
    (batches / "L0.json").write_text(
        json.dumps(
            {
                "L0-N1-positive": "def predict(tokens): return 1.0 if tokens[-1] == 'The' else 0.0",
                "L0-N2-negative": "def predict(tokens): return False",
            }
        )
    )
    out = tmp_path / "programs"
    cps.unpack_batches(batches, out)
    assert sorted(p.name for p in out.iterdir()) == ["L0-N1-positive.json", "L0-N2-negative.json"]
    assert "def predict" in json.loads((out / "L0-N1-positive.json").read_text())["source"]


def test_unpack_batches_rejects_invalid_pole_name(tmp_path):
    batches = tmp_path / "batches"
    batches.mkdir()
    (batches / "L0.json").write_text(json.dumps({"../escape": "def predict(tokens): return False"}))
    with pytest.raises(ValueError, match="invalid pole name: '../escape'"):
        cps.unpack_batches(batches, tmp_path / "programs")


def test_weighted_share_and_mean_valid():
    assert cps._mean_valid([None, None]) is None
    assert cps._mean_valid([0.2, None, 0.4]) == pytest.approx(0.3)
    rows = [
        {"loss_clean": 1.0, "loss_ablated": 3.0, "recovered_program": 0.5},
        {"loss_clean": 1.0, "loss_ablated": 2.0, "recovered_program": 0.2},
        {"loss_clean": 2.0, "loss_ablated": 1.0, "recovered_program": 0.9},
    ]
    assert cps._weighted_share(rows, "recovered_program") == pytest.approx(0.4)
    assert cps._weighted_share(rows, "missing") is None


def test_eval_layer_measures_program_and_both_nulls(toy_runner, tmp_path):
    from openinterpretability.coverage import mean_loss, windows
    from tests.test_coverage import TEXTS

    fit, test = windows(toy_runner, TEXTS, 4, 16, seed=0)
    test_tokens = [[toy_runner.tokenizer.decode([int(i)]) for i in row] for row in test]
    clean = mean_loss(toy_runner, test, batch=2)
    prog_dir = tmp_path / "progs"
    prog_dir.mkdir()
    (prog_dir / "L1-N0-positive.json").write_text(
        json.dumps({"source": "def predict(t): return 0.5 if len(t) % 2 else 0.0"})
    )
    exps = {(1, 0, "positive"): ("odd positions", 2.0)}
    ctx = cps.LayerCtx(toy_runner, fit, test, test_tokens, clean, batch=2, seed=0, draws=2)
    row = cps._eval_layer(ctx, 1, exps, prog_dir, None, ablation="resample")
    assert row["verified_poles"] == 1
    assert isinstance(row["loss_kept_program"], float)
    assert len(row["recovered_shuffled_draws"]) == 2
    assert len(row["recovered_random_token_set_draws"]) == 2
    assert row["program_mean_firing_rate"] == pytest.approx(0.5)
    assert "recovered_judge" not in row


def test_eval_layer_returns_early_when_layer_has_no_verified_poles(toy_runner, tmp_path):
    from openinterpretability.coverage import mean_loss, windows
    from tests.test_coverage import TEXTS

    fit, test = windows(toy_runner, TEXTS, 2, 16, seed=0)
    test_tokens = [[toy_runner.tokenizer.decode([int(i)]) for i in row] for row in test]
    clean = mean_loss(toy_runner, test, batch=2)
    ctx = cps.LayerCtx(toy_runner, fit, test, test_tokens, clean, batch=2, seed=0, draws=1)
    row = cps._eval_layer(ctx, 0, {}, tmp_path, None, ablation="mean")
    assert row["verified_poles"] == 0
    assert "recovered_program" not in row
