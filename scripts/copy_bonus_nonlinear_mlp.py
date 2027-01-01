"""Two-layer GELU MLP gate models and fitting helpers for #16298."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from scripts.copy_bonus_benefit_stats import shifted_nll_delta
from scripts.copy_bonus_gate_stats import GATE_SEED, auroc
from scripts.copy_bonus_stats import TokenStats

MLP_HIDDEN_DIM = 32
MLP_WD_CANDIDATES = (1e-3, 1e-2, 1e-1)
MLP_STEPS = 250
MLP_LR = 0.03
MAX_JOINT_BONUS = 5.0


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
    """Fit a two-layer GELU MLP gate through shifted next-token cross-entropy.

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
