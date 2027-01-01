"""Local-scope distance features and joint linear gate utilities (#16298)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from scripts.copy_bonus_benefit_stats import BENEFIT_THRESHOLD_GRID, shifted_nll_delta
from scripts.copy_bonus_gate_stats import (
    REG_CANDIDATES,
    LogisticGate,
    calibrate_threshold,
    logit_prob,
)
from scripts.copy_bonus_nonlinear_mlp import (  # noqa: F401 - re-exported for callers
    MAX_JOINT_BONUS,
    MLP_HIDDEN_DIM,
    MLP_LR,
    MLP_STEPS,
    MLP_WD_CANDIDATES,
    MlpGate,
    _inv_softplus,
    _standardise,
    fit_mlp_bce,
    fit_mlp_nll,
    select_best_mlp_bce,
    select_best_mlp_nll,
)
from scripts.copy_bonus_stats import TokenStats

NL_OBJECTIVES = ("missed_copy", "shifted_nll")
LOCAL_WINDOW_LEN = 16
BONUS_SCALE_MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)

SCOPE_FEATURE_NAMES = (
    "logit_p_in",
    "entropy",
    "top1_prob",
    "io_margin",
    "in_flip_band",
    "log_recency",
    "log_freq",
    "log_uniq",
    "ttr",
    "logit_p_local",
    "lead_conc",
)


def _one_scope_row(
    row: torch.Tensor,
    prefix: torch.Tensor,
    lse_val: float,
    entropy: float,
    top1_prob: float,
    g_val: float,
    g_idx: int,
    bonus: float,
    local_window: int,
) -> list[float]:
    """Compute 11 distribution and local-scope features for one token position.

    Args:
        row: 1D float32 logit vector ``[V]``.
        prefix: 1D integer prefix token-ID tensor.
        lse_val: Precomputed log-sum-exp over all vocabulary logits.
        entropy: Base next-token entropy in nats.
        top1_prob: Base greedy top-1 probability.
        g_val: Maximum logit over the vocabulary.
        g_idx: Argmax token ID over the vocabulary.
        bonus: Base scalar copy bonus ``b_0``.
        local_window: Number of trailing prefix tokens forming the local window.

    Returns:
        List of 11 float feature values matching ``SCOPE_FEATURE_NAMES``.
    """
    uniq = torch.unique(prefix)
    in_vals = row[uniq]
    in_max_idx = int(in_vals.argmax())
    v_star, in_max = int(uniq[in_max_idx]), float(in_vals[in_max_idx])
    lse_in = float(torch.logsumexp(in_vals, dim=0))
    p_in = math.exp(min(lse_in - lse_val, 0.0))
    # Compute outside max without allocating a full vocabulary mask tensor.
    if g_idx not in set(uniq.tolist()):
        out_max = g_val
    else:
        saved = in_vals.clone()
        row[uniq] = float("-inf")
        out_max = float(row.max())
        row[uniq] = saved
    io_margin = in_max - out_max
    in_flip = 1.0 if (-bonus < io_margin <= 0.0) else 0.0
    matches = (prefix == v_star).nonzero(as_tuple=False).view(-1)
    prefix_len = max(int(prefix.shape[0]), 1)
    recency = (prefix_len - 1) - int(matches[-1].item())
    freq = int(matches.shape[0])
    local_uniq = torch.unique(prefix[-local_window:])
    lse_local = float(torch.logsumexp(row[local_uniq], dim=0))
    p_local = math.exp(min(lse_local - lse_val, 0.0))
    p_lead = math.exp(min(in_max - lse_val, 0.0))
    return [
        logit_prob(p_in),
        entropy,
        top1_prob,
        io_margin,
        in_flip,
        math.log1p(recency),
        math.log1p(freq),
        math.log1p(int(uniq.shape[0])),
        float(uniq.shape[0]) / prefix_len,
        logit_prob(p_local),
        min(p_lead / max(p_in, 1e-6), 1.0),
    ]


def batch_scope_features(
    batch_scores: torch.Tensor,
    prefixes: Sequence[torch.Tensor],
    bonus: float,
    local_window: int = LOCAL_WINDOW_LEN,
) -> torch.Tensor:
    """Extract 11 label-free distribution and local-scope features per position.

    Args:
        batch_scores: 2D float32 logit tensor ``[N, V]`` on CPU.
        prefixes: Sequence of ``N`` 1D integer prefix token-ID tensors.
        bonus: Fixed scalar copy bonus ``b_0`` defining the flip band.
        local_window: Number of trailing prefix tokens in the local scope.

    Returns:
        Float32 tensor of shape ``[N, 11]``.
    """
    lse_all = torch.logsumexp(batch_scores, dim=-1)
    log_probs = batch_scores - lse_all.unsqueeze(-1)
    probs = log_probs.exp()
    entropies = (-(probs * log_probs).sum(dim=-1)).tolist()
    top1_probs, g_idxs = probs.max(dim=-1)
    g_vals = batch_scores.max(dim=-1).values.tolist()
    top1_list, g_idxs_list, lse_list = top1_probs.tolist(), g_idxs.tolist(), lse_all.tolist()
    # Extract all 11 features per position using precomputed batch entropy and log-sum-exp.
    rows = [
        _one_scope_row(
            batch_scores[i],
            prefix,
            lse_list[i],
            entropies[i],
            top1_list[i],
            g_vals[i],
            g_idxs_list[i],
            bonus,
            local_window,
        )
        for i, prefix in enumerate(prefixes)
    ]
    return torch.tensor(rows, dtype=torch.float32)


def fit_joint_linear_nll(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    bonus: float,
    reg_c: float = 1.0,
    max_iter: int = 100,
) -> tuple[LogisticGate, float]:
    """Jointly fit a linear gate and positive bonus scale through shifted NLL.

    Args:
        x_train: 2D float feature matrix ``[N, F]``.
        stats_train: Matching sequence of ``N`` :class:`TokenStats`.
        bonus: Initial scalar copy bonus ``b_0``.
        reg_c: Inverse L2 regularisation strength.
        max_iter: Maximum L-BFGS iterations.

    Returns:
        Tuple of ``(fitted_gate, learned_bonus_scale)``.
    """
    normed, mean, std = _standardise(x_train)
    n_samples, n_features = normed.shape
    lse_in = torch.tensor([st.lse_in for st in stats_train], dtype=torch.float64)
    lse_out = torch.tensor([st.lse_out for st in stats_train], dtype=torch.float64)
    base_lse = torch.logaddexp(lse_in, lse_out)
    y_in = torch.tensor([1.0 if st.y_in else 0.0 for st in stats_train], dtype=torch.float64)
    weight = torch.zeros(n_features, dtype=torch.float64, requires_grad=True)
    # Parameterise the positive bonus scale with softplus so L-BFGS stays unconstrained.
    bias = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    beta = torch.tensor(_inv_softplus(bonus), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [weight, bias, beta], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )
    l2_scale = 1.0 / (2.0 * reg_c * n_samples)

    def closure() -> torch.Tensor:
        """Evaluate regularised joint shifted NLL delta for L-BFGS.

        Returns:
            Scalar objective value.
        """
        opt.zero_grad()
        b_scale = F.softplus(beta).clamp(max=MAX_JOINT_BONUS)
        b_vec = b_scale * torch.sigmoid(normed @ weight + bias)
        shift_lse = torch.logaddexp(b_vec + lse_in, lse_out)
        nll = (shift_lse - base_lse - b_vec * y_in).mean()
        loss = nll + l2_scale * (weight * weight).sum()
        loss.backward()
        return loss

    opt.step(closure)
    learned_b = float(F.softplus(beta).clamp(max=MAX_JOINT_BONUS).item())
    gate = LogisticGate(mean.detach(), std.detach(), weight.detach(), float(bias.item()), reg_c)
    return gate, learned_b


def select_best_joint_linear_nll(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    x_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
    bonus: float,
    candidates: Sequence[float] = REG_CANDIDATES,
) -> tuple[LogisticGate, float, float]:
    """Select ``C`` for a jointly scaled linear NLL gate on corpus validation.

    Args:
        x_train: Training feature matrix.
        stats_train: Training :class:`TokenStats`.
        x_val: Validation feature matrix.
        stats_val: Validation :class:`TokenStats`.
        bonus: Initial scalar copy bonus ``b_0``.
        candidates: Candidate ``C`` values in ascending order.

    Returns:
        Tuple of ``(best_gate, learned_bonus_scale, best_val_nll_delta)``.
    """
    best_gate: LogisticGate | None = None
    best_b = bonus
    best_delta = float("inf")
    # Scan C ascending so ties favour stronger L2 regularisation.
    for reg_c in candidates:
        gate, learned_b = fit_joint_linear_nll(x_train, stats_train, bonus, reg_c=reg_c)
        val_b = [learned_b * p for p in gate.predict_proba(x_val).tolist()]
        delta = shifted_nll_delta(stats_val, val_b)
        if delta < best_delta:
            best_delta, best_gate, best_b = delta, gate, learned_b
    if best_gate is None:
        raise ValueError("candidates must be non-empty")
    return best_gate, best_b, best_delta


def calibrate_joint_bonus_threshold(
    stats_val: Sequence[TokenStats],
    probs_val: Sequence[float],
    base_bonus: float,
    multipliers: Sequence[float] = BONUS_SCALE_MULTIPLIERS,
    grid: Sequence[float] = BENEFIT_THRESHOLD_GRID,
) -> tuple[float, float, int]:
    """Jointly choose bonus scale and hard threshold on corpus validation.

    Args:
        stats_val: Corpus-validation :class:`TokenStats`.
        probs_val: Gate probabilities aligned with ``stats_val``.
        base_bonus: Fixed missed-set copy bonus ``b_0``.
        multipliers: Scale multipliers applied to ``base_bonus``.
        grid: Candidate hard thresholds.

    Returns:
        Tuple of ``(best_bonus, best_threshold, best_val_net_gain)``.
    """
    best_b, best_tau, best_net = base_bonus, 1.0, -(10**9)
    # Scan smaller bonus scales first so ties prefer lower KL interference.
    for mult in sorted(multipliers):
        b_cand = base_bonus * mult
        tau, net = calibrate_threshold(stats_val, probs_val, b_cand, grid=grid)
        if net > best_net or (net == best_net and tau > best_tau):
            best_b, best_tau, best_net = b_cand, tau, net
    return best_b, best_tau, best_net
