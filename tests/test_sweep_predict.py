"""Tests for dead/default-on draw inclusion in sweep_predict.py and fast Venn–ABERS (#8113)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import sweep_predict as sp  # noqa: E402
import verdict_calibration as vc  # noqa: E402


def _write_draw(
    path: Path,
    model: str,
    layer: int,
    neuron: int,
    pole: str,
    outcome: str,
    kind: str = "mlp_neuron_pole",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "identifier": {
            "model_name": model,
            "layer": layer,
            "kind": kind,
            "neuron_idx": neuron,
            "pole": pole,
        },
        "outcome": outcome,
    }
    path.write_text(json.dumps(record), encoding="utf-8")


def test_load_stops_filters_dead_and_default_on_neuron_poles(tmp_path):
    draws = tmp_path / "draws"
    _write_draw(draws / "a.json", "EleutherAI/pythia-70m", 1, 2, "positive", "default_on")
    _write_draw(draws / "a_dup.json", "EleutherAI/pythia-70m", 1, 2, "positive", "default_on")
    _write_draw(draws / "b.json", "EleutherAI/pythia-70m", 2, 3, "negative", "dead")
    _write_draw(
        draws / "head.json", "EleutherAI/pythia-70m", 0, 1, "positive", "dead", kind="attn_head"
    )
    _write_draw(draws / "other.json", "EleutherAI/pythia-70m", 3, 4, "positive", "auditable")
    got = sp.load_stops((draws,))
    assert got == {
        "EleutherAI--pythia-70m/L1/N2-positive",
        "EleutherAI--pythia-70m/L2/N3-negative",
    }


def test_load_joins_unseen_stops_and_training_frame_weights_families(tmp_path):
    pytest.importorskip("pandas")
    sweep_file = tmp_path / "sweep.jsonl"
    sweep_rows = []
    for neuron in (0, 1, 2):
        sweep_rows.append(
            {
                "model": "EleutherAI/pythia-70m",
                "layer": 1,
                "neuron": neuron,
                "pole": "positive",
                "max_activation": 1.0,
                "active_share": 0.1 if neuron == 0 else 0.7,
                "hist_mean": 0.2,
                "hist_std": 0.1,
                "hist_top_half": 0.05,
                "token_r2": 0.3,
                "position_r2": 0.01,
                "frequency_correlation": 0.0,
                "output_norm": 1.0,
                "logit_kurtosis": 3.0,
            }
        )
    sweep_file.write_text("\n".join(json.dumps(r) for r in sweep_rows) + "\n", encoding="utf-8")
    verdicts_file = tmp_path / "verdicts.jsonl"
    verdict_row = {
        "unit": "EleutherAI--pythia-70m/L1/N0-positive",
        "attempt": 1,
        "verified": True,
        "proposer": "deepseek/deepseek-flash",
        "protocol": "1.0",
        **{c: 0.1 for c in sp.SCAN},
    }
    verdicts_file.write_text(json.dumps(verdict_row) + "\n", encoding="utf-8")
    draws = tmp_path / "draws"
    # N0 overlaps with audited (must be ignored); N1 is a new stop (must join as verified=0).
    _write_draw(draws / "overlap.json", "EleutherAI/pythia-70m", 1, 0, "positive", "default_on")
    _write_draw(draws / "stop.json", "EleutherAI/pythia-70m", 1, 1, "positive", "default_on")

    _, without_draws = sp.load((sweep_file,), verdicts_file)
    assert len(without_draws) == 1 and not without_draws.stopped.any()
    fit_no_stops = sp._training_frame(without_draws)
    assert list(fit_no_stops._weight) == [1.0]

    _, with_draws = sp.load((sweep_file,), verdicts_file, (draws,))
    assert len(with_draws) == 2
    assert int(with_draws.verified.sum()) == 1 and int(with_draws.stopped.sum()) == 1
    fit_with_stops = sp._training_frame(with_draws)
    # 1 audited row (weight 1.0) + len(COST) expanded family copies for the 1 stop (sum weight 1.0).
    assert len(fit_with_stops) == 1 + len(sp.COST)
    assert float(fit_with_stops._weight.sum()) == pytest.approx(2.0)
    stop_families = set(fit_with_stops[fit_with_stops.stopped].family)
    assert stop_families == set(sp.COST)


def test_fast_venn_abers_matches_naive_isotonic_reference():
    iso_mod = pytest.importorskip("sklearn.isotonic")
    cal_x = [0.1, 0.2, 0.2, 0.5, 0.8, 0.9]
    cal_y = [0, 0, 1, 0, 1, 1]
    test_x = [-0.5, 0.05, 0.1, 0.15, 0.2, 0.35, 0.5, 0.65, 0.85, 0.9, 1.2, 0.65]
    got = vc.venn_abers(cal_x, cal_y, test_x)
    want = []
    for s in test_x:
        pair = []
        for label in (0, 1):
            iso = iso_mod.IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit([*cal_x, s], [*cal_y, label])
            pair.append(float(iso.predict([s])[0]))
        want.append((pair[0], pair[1]))
    assert got == want
