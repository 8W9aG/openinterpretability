"""Unit tests for the non-linear and jointly tuned copy-bonus gate scripts (#16298)."""

from __future__ import annotations

import math

import pytest
import torch

from scripts.copy_bonus_gate_stats import LogisticGate
from scripts.copy_bonus_nonlinear import (
    GATE_CONFIGS,
    GateConfig,
    _fit_one_config,
    _scope_weight_summary,
)
from scripts.copy_bonus_nonlinear_features import (
    _extract_nonlinear_features,
    _score_nonlinear_gates,
)
from scripts.copy_bonus_nonlinear_stats import (
    SCOPE_FEATURE_NAMES,
    _inv_softplus,
    batch_scope_features,
    calibrate_joint_bonus_threshold,
    fit_joint_linear_nll,
    fit_mlp_nll,
    select_best_joint_linear_nll,
    select_best_mlp_bce,
    select_best_mlp_nll,
)
from scripts.copy_bonus_stats import TokenStats


def test_inv_softplus_roundtrip_and_large() -> None:
    """Inverse softplus matches torch softplus across small and large inputs."""
    for val in (0.05, 0.6, 2.5):
        beta = _inv_softplus(val)
        assert math.isclose(math.log1p(math.exp(beta)), val, rel_tol=1e-6)
    assert _inv_softplus(25.0) == 25.0


def test_batch_scope_features_columns_and_recency() -> None:
    """Scope features extract distribution, recency, frequency and concentration."""
    scores = torch.tensor(
        [
            [2.0, 2.2, 0.0, -1.0],  # prefix=[0, 2, 0] -> v*=0, out_max=2.2 (outside)
            [3.0, 1.0, 0.0, -1.0],  # prefix=[0, 1, 2] -> v*=0 (inside global max), out_max=-1
        ],
        dtype=torch.float32,
    )
    prefixes = [torch.tensor([0, 2, 0]), torch.tensor([0, 1, 2])]
    feats = batch_scope_features(scores, prefixes, bonus=0.5, local_window=2)
    assert feats.shape == (2, len(SCOPE_FEATURE_NAMES))
    # Row 0: v*=0 at last index (recency=0), freq=2, uniq=2, len=3, io_margin=-0.2 in flip band.
    assert math.isclose(feats[0, 3].item(), -0.2, abs_tol=1e-5)
    assert feats[0, 4].item() == 1.0
    assert math.isclose(feats[0, 5].item(), 0.0, abs_tol=1e-5)
    assert math.isclose(feats[0, 6].item(), math.log1p(2), abs_tol=1e-5)
    assert math.isclose(feats[0, 7].item(), math.log1p(2), abs_tol=1e-5)
    assert math.isclose(feats[0, 8].item(), 2.0 / 3.0, abs_tol=1e-5)
    # Row 1: v*=0 at index 0 of length 3 -> recency=2, io_margin=4.0 not in flip band.
    assert math.isclose(feats[1, 3].item(), 4.0, abs_tol=1e-5)
    assert feats[1, 4].item() == 0.0
    assert math.isclose(feats[1, 5].item(), math.log1p(2), abs_tol=1e-5)
    assert 0.0 < feats[1, 10].item() <= 1.0


def test_mlp_bce_separates_xor_and_empty_candidates() -> None:
    """Two-layer GELU MLP learns a non-linear XOR boundary that linear gates miss."""
    pts = torch.tensor(
        [[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [2.0, -2.0]] * 8,
        dtype=torch.float32,
    )
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0] * 8, dtype=torch.float32)
    gate, auc = select_best_mlp_bce(pts, labels, pts, labels, bonus=0.6, hidden_dim=8, steps=120)
    assert auc > 0.99
    assert gate.n_params == 2 * 8 + 8 + 8 + 1
    probs = gate.predict_proba(pts[:4]).tolist()
    assert probs[2] > probs[0] and probs[3] > probs[1]
    with pytest.raises(ValueError, match="non-empty"):
        select_best_mlp_bce(pts, labels, pts, labels, bonus=0.6, candidates=())


def test_mlp_nll_and_joint_linear_nll() -> None:
    """Shifted-NLL MLP and joint linear gates reduce NLL and adjust bonus scale."""
    x = torch.tensor([[-2.0, 0.0], [-1.5, 0.5], [1.5, -0.5], [2.0, 0.0]] * 6, dtype=torch.float32)
    stats = [
        TokenStats(False, True, 0.5, True, 1.0, 0.0, 1.0),
        TokenStats(False, True, 0.5, True, 1.0, 0.0, 1.0),
        TokenStats(True, True, 0.4, False, 0.5, 0.5, 1.0),
        TokenStats(True, True, 0.4, False, 0.5, 0.5, 1.0),
    ] * 6
    mlp_fixed = fit_mlp_nll(x, stats, bonus=0.6, joint_bonus=False, hidden_dim=8, steps=80)
    assert mlp_fixed.bonus == 0.6
    mlp_joint, delta_mlp = select_best_mlp_nll(
        x, stats, x, stats, bonus=0.6, joint_bonus=True, hidden_dim=8, steps=80
    )
    assert delta_mlp < 0.0
    assert mlp_joint.bonus > 0.0
    lin_gate, lin_b = fit_joint_linear_nll(x, stats, bonus=0.6, reg_c=1.0)
    assert lin_b > 0.0
    best_lin, best_b, delta_lin = select_best_joint_linear_nll(x, stats, x, stats, bonus=0.6)
    assert delta_lin < 0.0 and best_b > 0.0
    assert best_lin.predict_proba(x[2:3]).item() > best_lin.predict_proba(x[0:1]).item()
    with pytest.raises(ValueError, match="non-empty"):
        select_best_mlp_nll(x, stats, x, stats, bonus=0.6, candidates=())
    with pytest.raises(ValueError, match="non-empty"):
        select_best_joint_linear_nll(x, stats, x, stats, bonus=0.6, candidates=())


def test_calibrate_joint_bonus_threshold() -> None:
    """Joint calibration selects a larger bonus when needed to clear the margin."""
    stats = [
        TokenStats(True, True, 0.8, False, 0.0, 0.0, 0.8),
        TokenStats(False, True, 2.0, True, 2.0, 0.0, 2.0),
    ]
    probs = [0.9, 0.1]
    eff_b, tau, net = calibrate_joint_bonus_threshold(
        stats, probs, base_bonus=0.6, multipliers=(0.5, 1.0, 2.0), grid=(0.0, 0.5, 1.0)
    )
    assert math.isclose(eff_b, 1.2)
    assert tau == 0.5
    assert net == 1


def test_feature_assembly_scoring_and_fit_one_config() -> None:
    """Feature assembly, scoring, weight summaries and all four arm branches work."""
    h = torch.randn(16, 4)
    push = torch.randn(16, 3)
    scope = torch.randn(16, 11)
    feats = _extract_nonlinear_features(h, push, scope)
    assert feats["dist_features"].shape == (16, 5)
    assert feats["dist_scope"].shape == (16, 11)
    assert feats["combined_scope"].shape == (16, 18)

    y_miss = torch.tensor([0.0, 1.0] * 8)
    stats = [
        TokenStats(False, True, 0.5, True, 1.0, 0.0, 1.0)
        if i % 2 == 0
        else TokenStats(True, True, 0.3, False, 0.5, 0.5, 1.0)
        for i in range(16)
    ]
    assert len(GATE_CONFIGS) == 18
    for cfg in (
        GateConfig("linear_fixed", "missed_copy", "dist_scope"),
        GateConfig("linear_joint", "missed_copy", "dist_scope"),
        GateConfig("mlp_fixed", "missed_copy", "dist_scope"),
        GateConfig("linear_fixed", "shifted_nll", "dist_scope"),
        GateConfig("linear_joint", "shifted_nll", "dist_scope"),
        GateConfig("mlp_joint", "shifted_nll", "dist_scope"),
    ):
        gate, eff_b, tau, _, n_params, _, _ = _fit_one_config(
            cfg, 0.6, scope, y_miss, stats, scope, y_miss, stats
        )
        assert eff_b > 0.0 and 0.0 <= tau <= 1.0 and n_params > 0
        scored = _score_nonlinear_gates({cfg.key: (cfg.feature_set, gate)}, feats)
        assert len(scored[cfg.key]) == 16
        if isinstance(gate, LogisticGate):
            summary = _scope_weight_summary(gate)
            assert set(summary) == set(SCOPE_FEATURE_NAMES) | {"bias"}
