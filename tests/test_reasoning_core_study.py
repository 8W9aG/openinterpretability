"""Unit tests for scripts/reasoning_core_study.py (#15322)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reasoning_core_study as rcs


def test_map_functional_family_covers_all_codebook_categories():
    for coarse in ("concept", "topic", "token", "subword", "chunk", "register"):
        assert rcs.map_functional_family(coarse) == "encyclopedic"
    for coarse in ("syntax", "format", "position", "reference", "prediction", "nonselective"):
        assert rcs.map_functional_family(coarse) == "reasoning_core"
    assert rcs.map_functional_family("other") == "other"
    assert rcs.map_functional_family("unclear") == "other"
    # Sensitivity check: chunk.slot moves to reasoning_core when flag is set
    assert rcs.map_functional_family("chunk", "chunk.slot") == "encyclopedic"
    assert rcs.map_functional_family("chunk", "chunk.slot", chunk_slot_as_core=True) == (
        "reasoning_core"
    )


def test_match_by_norm_pairs_nearest_norms():
    src = [{"id": "a", "out_norm": 1.0}, {"id": "b", "out_norm": 5.0}]
    tgt = [
        {"id": "x", "out_norm": 0.9},
        {"id": "y", "out_norm": 2.5},
        {"id": "z", "out_norm": 5.1},
    ]
    ms, mt = rcs.match_by_norm(src, tgt)
    assert [u["id"] for u in ms] == ["a", "b"]
    assert [u["id"] for u in mt] == ["x", "z"]
    # Reversed argument order still returns matched_source, matched_target
    mt2, ms2 = rcs.match_by_norm(tgt, src)
    assert len(mt2) == 2 and len(ms2) == 2


def test_accumulation_curve_and_pairwise_jaccard():
    sets = [{(0, 1, "positive"), (0, 2, "positive")}, {(0, 2, "positive"), (0, 3, "positive")}]
    curve = rcs.accumulation_curve(sets, permutations=20, seed=1)
    assert curve == [2.0, 3.0]
    assert rcs.accumulation_curve([]) == []

    j_within = rcs.pairwise_jaccard(sets)
    assert np.isclose(j_within[0], 1 / 3)
    j_cross = rcs.pairwise_jaccard([sets[0]], [sets[1]])
    assert np.isclose(j_cross[0], 1 / 3)


def test_statistical_helpers():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert rcs.roc_auc_score(y, s) == 1.0
    assert rcs.roc_auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert rcs.roc_auc_score(np.array([0, 0]), np.array([0.1, 0.2])) == 0.5

    p_mwu = rcs.mann_whitney_u_pvalue([1.0, 2.0, 3.0, 4.0], [10.0, 11.0, 12.0, 13.0])
    assert p_mwu < 0.05
    assert rcs.mann_whitney_u_pvalue([], [1.0]) == 1.0

    p_fish = rcs.fisher_exact_pvalue(10, 0, 0, 10)
    assert p_fish < 0.001
    assert rcs.fisher_exact_pvalue(0, 0, 0, 0) == 1.0

    p_perm = rcs.permutation_diff_pvalue(
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], [5.0, 5.1, 5.2, 5.3, 5.4, 5.5], n_perm=200, seed=1
    )
    assert p_perm < 0.05


def test_logistic_fit_and_predict():
    x = np.array([[-2.0, 0.0], [-1.5, 0.1], [1.5, -0.1], [2.0, 0.0]])
    y = np.array([0, 0, 1, 1])
    w, mean, std = rcs._fit_logistic(x, y, l2=0.5)
    preds = rcs._predict_logistic(x, w, mean, std)
    assert preds[0] < 0.3 and preds[3] > 0.7


def test_fast_mean_ablation_respects_pole_and_position_zero():
    means = SimpleNamespace(neurons={0: torch.tensor([10.0, -10.0, 5.0])})
    hooks = rcs._fast_mean_ablation([(0, 0, "positive"), (0, 1, "negative")], means)
    act = torch.tensor([[[1.0, -1.0, 2.0], [3.0, -3.0, 4.0], [-2.0, 2.0, 6.0]]])
    out = hooks[0](act)
    # Position 0 untouched
    assert torch.allclose(out[0, 0], act[0, 0])
    # Position 1: neuron 0 (>0) -> 10.0, neuron 1 (<0) -> -10.0, neuron 2 untouched
    assert torch.allclose(out[0, 1], torch.tensor([10.0, -10.0, 4.0]))
    # Position 2: neuron 0 (<0, not positive) untouched, neuron 1 (>0, not negative) untouched
    assert torch.allclose(out[0, 2], act[0, 2])
