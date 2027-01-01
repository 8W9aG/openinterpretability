"""Non-linear MLP, local-scope distance and joint-scale gate utilities (#16298)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from scripts.copy_bonus_benefit_stats import BENEFIT_THRESHOLD_GRID, shifted_nll_delta
from scripts.copy_bonus_gate_stats import (
    GATE_SEED,
    REG_CANDIDATES,
    LogisticGate,
    auroc,
    calibrate_threshold,
    logit_prob,
)
from scripts.copy_bonus_stats import TokenStats

NL_OBJECTIVES = ("missed_copy", "shifted_nll")
LOCAL_WINDOW_LEN = 16
BONUS_SCALE_MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
MLP_HIDDEN_DIM = 32
MLP_WD_CANDIDATES = (1e-3, 1e-2, 1e-1)
MLP_STEPS = 250
MLP_LR = 0.03
MAX_JOINT_BONUS = 5.0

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


@dataclass(frozen=True)
class MlpGate:
    """Two-layer GELU MLP gate over standardised features."""

    mean: torch.Tensor
    std: torch.Tensor
    w1: torch.Tensor
    b1: torch.Tensor
    w2: torch.Tensor
    b2: float
    weight_decay: float
    bonus: float

    @property
    def n_params(self) -> int:
        """Count trainable weights and biases in the two-layer MLP.

        Returns:
            Total scalar parameter count.
        """
        return int(self.w1.numel() + self.b1.numel() + self.w2.numel() + 1)

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """Predict gate probabilities in ``(0, 1)`` for a feature matrix.

        Args:
            features: 2D float tensor of shape ``[n_samples, n_features]``.

        Returns:
            1D float64 tensor of probabilities in ``(0, 1)``.
        """
        normed = (features.to(torch.float64) - self.mean) / self.std
        hidden = F.gelu(normed @ self.w1 + self.b1)
        return torch.sigmoid(hidden @ self.w2 + self.b2)


def _inv_softplus(value: float) -> float:
    """Compute the inverse softplus for a positive scalar.

    Args:
        value: Positive target value.

    Returns:
        Scalar ``beta`` satisfying ``softplus(beta) == value``.
    """
    clamped = max(float(value), 1e-4)
    if clamped > 20.0:
        return clamped
    return math.log(math.expm1(clamped))


def _standardise(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standardise a 2D feature tensor in float64.

    Args:
        features: 2D float feature matrix ``[N, F]``.

    Returns:
        Tuple of ``(normed, mean, std)`` in float64.
    """
    x64 = features.to(torch.float64)
    mean = x64.mean(dim=0)
    std = x64.std(dim=0, unbiased=False).clamp(min=1e-6)
    return (x64 - mean) / std, mean, std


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


def _init_mlp_params(
    n_features: int, hidden_dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create deterministically initialised float32 MLP parameters.

    Args:
        n_features: Input feature dimension.
        hidden_dim: Hidden layer width.
        seed: RNG seed for weight initialisation.

    Returns:
        Tuple of ``(w1, b1, w2, b2)`` leaf tensors with gradients enabled.
    """
    gen = torch.Generator().manual_seed(seed)
    scale1 = math.sqrt(2.0 / max(n_features, 1))
    scale2 = math.sqrt(1.0 / max(hidden_dim, 1))
    w1 = (torch.randn(n_features, hidden_dim, generator=gen) * scale1).requires_grad_(True)
    b1 = torch.zeros(hidden_dim, requires_grad=True)
    w2 = (torch.randn(hidden_dim, generator=gen) * scale2).requires_grad_(True)
    b2 = torch.tensor(0.0, requires_grad=True)
    return w1, b1, w2, b2


def fit_mlp_bce(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    bonus: float,
    weight_decay: float = 1e-2,
    hidden_dim: int = MLP_HIDDEN_DIM,
    steps: int = MLP_STEPS,
    lr: float = MLP_LR,
    seed: int = GATE_SEED,
) -> MlpGate:
    """Fit a two-layer GELU MLP gate with L2-regularised binary cross-entropy.

    Args:
        x_train: 2D float feature matrix ``[N, F]``.
        y_train: 1D binary target tensor ``[N]``.
        bonus: Scalar copy bonus stored with the gate.
        weight_decay: L2 penalty coefficient on MLP weights.
        hidden_dim: Hidden layer width.
        steps: Full-batch Adam steps.
        lr: Initial learning rate.
        seed: Deterministic initialisation seed.

    Returns:
        Fitted :class:`MlpGate`.
    """
    normed64, mean, std = _standardise(x_train)
    x32 = normed64.to(torch.float32)
    y32 = y_train.to(torch.float32)
    w1, b1, w2, b2 = _init_mlp_params(x32.shape[1], hidden_dim, seed)
    opt = torch.optim.Adam([w1, b1, w2, b2], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    # Use full-batch cosine-annealed Adam so small-width MLPs converge deterministically.
    for _ in range(steps):
        opt.zero_grad()
        logits = F.gelu(x32 @ w1 + b1) @ w2 + b2
        bce = F.binary_cross_entropy_with_logits(logits, y32)
        reg = 0.5 * weight_decay * ((w1 * w1).mean() + (w2 * w2).mean())
        (bce + reg).backward()
        opt.step()
        sched.step()
    return MlpGate(
        mean.detach(),
        std.detach(),
        w1.detach().to(torch.float64),
        b1.detach().to(torch.float64),
        w2.detach().to(torch.float64),
        float(b2.item()),
        weight_decay,
        bonus,
    )


def select_best_mlp_bce(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    bonus: float,
    candidates: Sequence[float] = MLP_WD_CANDIDATES,
    hidden_dim: int = MLP_HIDDEN_DIM,
    steps: int = MLP_STEPS,
) -> tuple[MlpGate, float]:
    """Select the MLP weight decay maximising corpus-validation AUROC.

    Args:
        x_train: Training feature matrix.
        y_train: Training binary labels.
        x_val: Validation feature matrix.
        y_val: Validation binary labels.
        bonus: Scalar copy bonus stored with the gate.
        candidates: Candidate weight-decay values.
        hidden_dim: Hidden layer width.
        steps: Training steps per candidate.

    Returns:
        Tuple of ``(best_gate, best_val_auroc)``.
    """
    y_val_list = [int(v) for v in y_val.tolist()]
    best_gate: MlpGate | None = None
    best_auc = -1.0
    # Scan stronger regularisation first so ties favour smoother decision boundaries.
    for wd in sorted(candidates, reverse=True):
        gate = fit_mlp_bce(
            x_train, y_train, bonus, weight_decay=wd, hidden_dim=hidden_dim, steps=steps
        )
        auc = auroc(y_val_list, gate.predict_proba(x_val).tolist())
        if auc > best_auc:
            best_auc, best_gate = auc, gate
    if best_gate is None:
        raise ValueError("candidates must be non-empty")
    return best_gate, best_auc


def fit_mlp_nll(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    bonus: float,
    weight_decay: float = 1e-2,
    joint_bonus: bool = False,
    hidden_dim: int = MLP_HIDDEN_DIM,
    steps: int = MLP_STEPS,
    lr: float = MLP_LR,
    seed: int = GATE_SEED,
) -> MlpGate:
    """Fit a two-layer GELU MLP gate via shifted next-token cross-entropy.

    Args:
        x_train: 2D float feature matrix ``[N, F]``.
        stats_train: Matching sequence of ``N`` :class:`TokenStats`.
        bonus: Initial or fixed scalar copy bonus ``b_0``.
        weight_decay: L2 penalty coefficient on MLP weights.
        joint_bonus: When True, jointly optimise the scalar bonus scale with the MLP.
        hidden_dim: Hidden layer width.
        steps: Full-batch Adam steps.
        lr: Initial learning rate.
        seed: Deterministic initialisation seed.

    Returns:
        Fitted :class:`MlpGate` carrying the fixed or learned bonus scale.
    """
    normed64, mean, std = _standardise(x_train)
    x32 = normed64.to(torch.float32)
    lse_in = torch.tensor([st.lse_in for st in stats_train], dtype=torch.float32)
    lse_out = torch.tensor([st.lse_out for st in stats_train], dtype=torch.float32)
    base_lse = torch.logaddexp(lse_in, lse_out)
    y_in = torch.tensor([1.0 if st.y_in else 0.0 for st in stats_train], dtype=torch.float32)
    w1, b1, w2, b2 = _init_mlp_params(x32.shape[1], hidden_dim, seed)
    beta = torch.tensor(_inv_softplus(bonus), dtype=torch.float32, requires_grad=joint_bonus)
    params = [w1, b1, w2, b2, beta] if joint_bonus else [w1, b1, w2, b2]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    # Optimise shifted NLL directly so gradients focus on uncertain missed copies.
    for _ in range(steps):
        opt.zero_grad()
        b_scale = F.softplus(beta).clamp(max=MAX_JOINT_BONUS) if joint_bonus else bonus
        b_vec = b_scale * torch.sigmoid(F.gelu(x32 @ w1 + b1) @ w2 + b2)
        shift_lse = torch.logaddexp(b_vec + lse_in, lse_out)
        nll = (shift_lse - base_lse - b_vec * y_in).mean()
        reg = 0.5 * weight_decay * ((w1 * w1).mean() + (w2 * w2).mean())
        (nll + reg).backward()
        opt.step()
        sched.step()
    learned_b = float(F.softplus(beta).clamp(max=MAX_JOINT_BONUS).item()) if joint_bonus else bonus
    return MlpGate(
        mean.detach(),
        std.detach(),
        w1.detach().to(torch.float64),
        b1.detach().to(torch.float64),
        w2.detach().to(torch.float64),
        float(b2.item()),
        weight_decay,
        learned_b,
    )


def select_best_mlp_nll(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    x_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
    bonus: float,
    joint_bonus: bool = False,
    candidates: Sequence[float] = MLP_WD_CANDIDATES,
    hidden_dim: int = MLP_HIDDEN_DIM,
    steps: int = MLP_STEPS,
) -> tuple[MlpGate, float]:
    """Select the MLP weight decay minimising corpus-validation shifted NLL delta.

    Args:
        x_train: Training feature matrix.
        stats_train: Training :class:`TokenStats`.
        x_val: Validation feature matrix.
        stats_val: Validation :class:`TokenStats`.
        bonus: Base scalar copy bonus ``b_0``.
        joint_bonus: Whether to jointly optimise the scalar bonus scale.
        candidates: Candidate weight-decay values.
        hidden_dim: Hidden layer width.
        steps: Training steps per candidate.

    Returns:
        Tuple of ``(best_gate, best_val_nll_delta)``.
    """
    best_gate: MlpGate | None = None
    best_delta = float("inf")
    # Scan stronger regularisation first so ties prefer smoother gates.
    for wd in sorted(candidates, reverse=True):
        gate = fit_mlp_nll(
            x_train,
            stats_train,
            bonus,
            weight_decay=wd,
            joint_bonus=joint_bonus,
            hidden_dim=hidden_dim,
            steps=steps,
        )
        val_b = [gate.bonus * p for p in gate.predict_proba(x_val).tolist()]
        delta = shifted_nll_delta(stats_val, val_b)
        if delta < best_delta:
            best_delta, best_gate = delta, gate
    if best_gate is None:
        raise ValueError("candidates must be non-empty")
    return best_gate, best_delta


def fit_joint_linear_nll(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    bonus: float,
    reg_c: float = 1.0,
    max_iter: int = 100,
) -> tuple[LogisticGate, float]:
    """Jointly fit a linear gate and positive bonus scale via shifted NLL.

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
