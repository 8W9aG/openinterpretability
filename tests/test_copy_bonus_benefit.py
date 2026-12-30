"""Tests for benefit-targeted copy-bonus gate utilities (#16284)."""

from __future__ import annotations

import math

import pytest
import torch

from openinterpretability.capability.definitions import Question
from scripts.copy_bonus_benefit import (
    _dist_weight_summary,
    _extract_benefit_features,
    _pack_benefit_outputs,
    _score_benefit_gates,
)
from scripts.copy_bonus_benefit_stats import (
    batch_dist_features,
    eval_mean_matched_constant,
    fit_shifted_nll_gate,
    mean_prob,
    missed_copy_labels,
    missed_copy_metrics,
    select_best_c_nll,
    shifted_nll_delta,
)
from scripts.copy_bonus_gate_stats import LogisticGate, batch_token_stats
from scripts.copy_bonus_stats import TokenStats, eval_choice, eval_greedy


def test_missed_copy_labels_and_metrics() -> None:
    """Missed-copy labels select only copyable tokens that miss base top-1."""
    stats = [
        TokenStats(True, True, 0.2, False, 1.0, 1.0, 1.5),  # missed copy
        TokenStats(True, True, -0.5, True, 2.0, 2.0, 1.0),  # easy copy
        TokenStats(False, True, 0.4, True, 2.0, 1.0, 2.0),  # non-copy
    ]
    labels = missed_copy_labels(stats)
    assert labels.tolist() == [1.0, 0.0, 0.0]

    items = [[st] for st in stats]
    probs = [[0.8], [0.2], [0.1]]
    m = missed_copy_metrics(items, probs, threshold=0.5)
    assert m["missed_copy_auroc"] == pytest.approx(1.0)
    assert m["missed_copy_ap"] == pytest.approx(1.0)
    assert m["missed_copy_recall"] == pytest.approx(1.0)
    assert m["easy_copy_open_rate"] == pytest.approx(0.0)
    assert m["non_copy_open_rate"] == pytest.approx(0.0)
    assert m["missed_copy_mean_prob"] == pytest.approx(0.8)
    assert m["easy_copy_mean_prob"] == pytest.approx(0.2)

    empty = missed_copy_metrics([], [], threshold=0.5)
    assert empty["missed_copy_base_rate"] == 0.0
    assert empty["missed_copy_recall"] == 0.0
    assert empty["easy_copy_open_rate"] == 0.0
    assert empty["non_copy_open_rate"] == 0.0
    assert empty["missed_copy_mean_prob"] == 0.0
    assert empty["easy_copy_mean_prob"] == 0.0


def test_batch_dist_features_exact_values() -> None:
    """Distribution features match exact prefix mass, entropy, top-1, margin and flip band."""
    # Row 0: outside top-1 (tok 2, logit 2.0); prefix {0,1} max 1.6 -> margin -0.4 in (-0.6, 0].
    # Row 1: prefix top-1 (tok 0, logit 3.0); outside max 1.0 -> margin +2.0 outside flip band.
    scores = torch.tensor([[1.6, 0.0, 2.0, -1.0], [3.0, 0.0, 1.0, 0.5]], dtype=torch.float32)
    prefixes = [torch.tensor([0, 1, 0]), torch.tensor([0])]
    feats = batch_dist_features(scores, prefixes, bonus=0.6)
    assert feats.shape == (2, 5)
    probs0 = torch.softmax(scores[0], dim=-1)
    p_in0 = float(probs0[0] + probs0[1])
    ent0 = float(-(probs0 * probs0.log()).sum())
    assert feats[0, 0].item() == pytest.approx(math.log(p_in0 / (1.0 - p_in0)), rel=1e-4)
    assert feats[0, 1].item() == pytest.approx(ent0, rel=1e-5)
    assert feats[0, 2].item() == pytest.approx(float(probs0.max()), rel=1e-5)
    assert feats[0, 3].item() == pytest.approx(-0.4, abs=1e-5)
    assert feats[0, 4].item() == pytest.approx(1.0)
    assert feats[1, 3].item() == pytest.approx(2.0, abs=1e-5)
    assert feats[1, 4].item() == pytest.approx(0.0)


def test_shifted_nll_delta_and_gate_fit() -> None:
    """Shifted-NLL gate lowers validation NLL relative to zero and separates copy benefit."""
    assert shifted_nll_delta([], []) == 0.0
    # Construct 40 synthetic positions: half missed copies (x > 0), half non-copies (x < 0).
    scores_list, prefixes, targets, xs = [], [], [], []
    for i in range(40):
        if i < 20:
            scores_list.append([1.5, 2.0, 0.0, 0.0])  # token 0 in prefix, token 1 leads
            prefixes.append(torch.tensor([0]))
            targets.append(0)
            xs.append([2.0, -1.0])
        else:
            scores_list.append([1.5, 2.0, 0.0, 0.0])
            prefixes.append(torch.tensor([0]))
            targets.append(1)
            xs.append([-2.0, 1.0])
    stats, _ = batch_token_stats(torch.tensor(scores_list, dtype=torch.float32), prefixes, targets)
    x_mat = torch.tensor(xs, dtype=torch.float32)
    assert shifted_nll_delta(stats, [0.0] * len(stats)) == 0.0

    gate, best_delta = select_best_c_nll(x_mat, stats, x_mat, stats, bonus=0.6)
    probs = gate.predict_proba(x_mat).tolist()
    assert best_delta < 0.0
    assert sum(probs[:20]) / 20 > 0.85
    assert sum(probs[20:]) / 20 < 0.15

    # Direct fit check, tie-breaking branch and empty candidate guard.
    direct = fit_shifted_nll_gate(x_mat, stats, bonus=0.6, reg_c=1.0)
    assert direct.reg_c == 1.0
    tie_gate, _ = select_best_c_nll(x_mat, stats, x_mat, stats, bonus=0.6, candidates=(1.0, 1.0))
    assert tie_gate.reg_c == 1.0
    with pytest.raises(ValueError, match="non-empty"):
        select_best_c_nll(x_mat, stats, x_mat, stats, bonus=0.6, candidates=())


def test_mean_prob_and_constant_control() -> None:
    """Mean-matched constant control applies each benchmark's mean soft bonus uniformly."""
    assert mean_prob([]) == 0.0
    assert mean_prob([0.2, 0.4]) == pytest.approx(0.3)
    assert mean_prob([[[0.2, 0.6], [0.4]]]) == pytest.approx(0.4)

    g_items = [
        [TokenStats(True, True, 0.2, False, 1.0, 1.0, 1.5)],
        [TokenStats(False, True, 0.5, True, 2.0, 1.0, 2.0)],
    ]
    c_items = [
        (
            [
                [TokenStats(True, True, 0.1, True, 1.0, 1.0, 0.5)],
                [TokenStats(False, True, 0.5, False, 0.5, 0.2, 0.8)],
            ],
            0,
        )
    ]
    stats_map = {
        "g": ("greedy", g_items, [True, False]),
        "g_nocp": ("greedy", g_items, []),
        "c": ("choice", c_items, []),
    }
    probs_map = {
        "g": [[0.8], [0.2]],
        "g_nocp": [[0.8], [0.2]],
        "c": [[[0.5], [0.5]]],
    }
    base_bits = {
        "g": eval_greedy(g_items, 0.0),
        "g_nocp": eval_greedy(g_items, 0.0),
        "c": eval_choice(c_items, 0.0),
    }
    res = eval_mean_matched_constant(
        stats_map, probs_map, base_bits, [0.3, 0.5], [0.4, 0.6], bonus=0.6
    )
    assert res["kl_mean_gate"] == pytest.approx(0.5)
    assert res["kl"] > 0.0
    assert res["benchmarks"]["g"]["mean_gate"] == pytest.approx(0.5)
    assert res["benchmarks"]["g"]["effective_bonus"] == pytest.approx(0.3)
    assert res["benchmarks"]["g"]["net"] == 1
    assert "copyable" in res["benchmarks"]["g"]
    assert "copyable" not in res["benchmarks"]["g_nocp"]
    assert res["benchmarks"]["c"]["right"] == 1


def test_feature_packing_and_dist_weight_summary() -> None:
    """Feature assembly, gate scoring, output packing and weight summaries work end to end."""
    h = torch.ones(2, 4)
    hp = torch.zeros(2, 3)
    df = torch.ones(2, 5)
    feats = _extract_benefit_features(h, hp, df)
    assert feats["combined_probe"].shape == (2, 12)

    g_dist = LogisticGate(
        torch.zeros(5, dtype=torch.float64),
        torch.ones(5, dtype=torch.float64),
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float64),
        -0.25,
        1.0,
    )
    scored = _score_benefit_gates({"missed_copy:dist_features": g_dist}, feats)
    assert len(scored["missed_copy:dist_features"]) == 2

    summary = _dist_weight_summary(g_dist)
    assert summary["logit_p_in"] == 0.1
    assert summary["in_flip_band"] == 0.5
    assert summary["bias"] == -0.25

    st = TokenStats(True, True, 0.1, False, 1.0, 1.0, 1.2)
    q_g = [Question("ctx", (" a",), 0)]
    g_stats, g_cp, g_probs = _pack_benefit_outputs(
        "greedy", q_g, [[st]], {"missed_copy:dist_features": [[0.6]]}
    )
    assert g_stats == [[st]]
    assert g_cp == [True]
    assert g_probs["missed_copy:dist_features"] == [[0.6]]

    q_c = [Question("ctx", (" a", " b"), 1)]
    c_stats, c_cp, c_probs = _pack_benefit_outputs(
        "choice", q_c, [[st], [st]], {"missed_copy:dist_features": [[0.3], [0.7]]}
    )
    assert c_cp == []
    assert c_stats == [([[st], [st]], 1)]
    assert c_probs["missed_copy:dist_features"] == [[[0.3], [0.7]]]
