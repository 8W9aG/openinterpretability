"""Pure benefit-targeted gate fitting, NLL and control utilities for #16284."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

from scripts.copy_bonus_gate_stats import (
    REG_CANDIDATES,
    LogisticGate,
    auroc,
    average_precision,
    eval_kl_gated,
    logit_prob,
)
from scripts.copy_bonus_stats import (
    TokenStats,
    eval_choice,
    eval_greedy,
    logaddexp,
    paired_counts,
    subset_bits,
)

OBJECTIVE_NAMES = ("copyability", "missed_copy", "shifted_nll")
FEATURE_NAMES = ("dist_features", "hidden_probe", "head_probe", "combined_probe")
BENEFIT_THRESHOLD_GRID = (
    0.0,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
)


def missed_copy_labels(stats: Sequence[TokenStats]) -> torch.Tensor:
    """Build binary labels marking missed copies (``y in S`` and not base top-1).

    Args:
        stats: Sequence of per-position :class:`TokenStats`.

    Returns:
        1D float32 tensor with ``1.0`` for missed copies and ``0.0`` otherwise.
    """
    return torch.tensor([1.0 if (st.y_in and not st.base_top) else 0.0 for st in stats])


def batch_dist_features(
    batch_scores: torch.Tensor,
    prefixes: Sequence[torch.Tensor],
    bonus: float,
) -> torch.Tensor:
    """Extract five label-free frozen-distribution features per token position.

    Args:
        batch_scores: 2D float32 logit tensor of shape ``[N, V]`` on CPU.
        prefixes: Sequence of ``N`` 1D integer prefix token-ID tensors.
        bonus: Fixed scalar copy bonus ``b_0`` defining the flip band ``(-b_0, 0]``.

    Returns:
        Float32 tensor of shape ``[N, 5]`` with columns
        ``[logit(p_in), entropy, top1_prob, io_margin, in_flip_band]``.
    """
    lse_all = torch.logsumexp(batch_scores, dim=-1)
    log_probs = batch_scores - lse_all.unsqueeze(-1)
    probs = log_probs.exp()
    entropies = (-(probs * log_probs).sum(dim=-1)).tolist()
    top1_probs, g_idxs = probs.max(dim=-1)
    g_vals = batch_scores.max(dim=-1).values.tolist()
    top1_list, g_idxs_list = top1_probs.tolist(), g_idxs.tolist()
    lse_list = lse_all.tolist()
    rows: list[list[float]] = []
    # Compute prefix mass and in-vs-out top-logit margin using only unique prefix IDs.
    for i, prefix in enumerate(prefixes):
        row = batch_scores[i]
        uniq = torch.unique(prefix)
        in_vals = row[uniq]
        in_max = float(in_vals.max())
        lse_in = float(torch.logsumexp(in_vals, dim=0))
        p_in = math.exp(min(lse_in - lse_list[i], 0.0))
        if g_idxs_list[i] not in set(uniq.tolist()):
            out_max = g_vals[i]
        else:
            saved = in_vals.clone()
            row[uniq] = float("-inf")
            out_max = float(row.max())
            row[uniq] = saved
        io_margin = in_max - out_max
        in_flip_band = 1.0 if (-bonus < io_margin <= 0.0) else 0.0
        rows.append([logit_prob(p_in), entropies[i], top1_list[i], io_margin, in_flip_band])
    return torch.tensor(rows, dtype=torch.float32)


def shifted_nll_delta(stats: Sequence[TokenStats], bonuses: Sequence[float]) -> float:
    """Compute mean next-token NLL change (nats) relative to the frozen base model.

    Args:
        stats: Sequence of per-position :class:`TokenStats`.
        bonuses: Per-position scalar copy bonus ``b_i = g(x_i) * b_0``.

    Returns:
        Mean NLL delta in nats (negative values improve over the frozen model).
    """
    if not stats:
        return 0.0
    total = 0.0
    # Use the two-partition normaliser identity so base target logits cancel exactly.
    for st, b in zip(stats, bonuses, strict=True):
        if b != 0.0:
            base_lse = logaddexp(st.lse_in, st.lse_out)
            shift_lse = logaddexp(b + st.lse_in, st.lse_out)
            total += (shift_lse - base_lse) - (b if st.y_in else 0.0)
    return total / len(stats)


def fit_shifted_nll_gate(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    bonus: float,
    reg_c: float = 1.0,
    max_iter: int = 80,
) -> LogisticGate:
    """Fit a soft gate by minimising shifted next-token cross-entropy on frozen logits.

    Args:
        x_train: 2D float feature matrix ``[N, F]``.
        stats_train: Matching sequence of ``N`` :class:`TokenStats`.
        bonus: Fixed scalar copy bonus ``b_0``.
        reg_c: Inverse L2 regularisation strength.
        max_iter: Maximum L-BFGS iterations.

    Returns:
        Fitted :class:`LogisticGate` whose ``predict_proba`` gives ``g_theta(x)``.
    """
    x64 = x_train.to(torch.float64)
    mean = x64.mean(dim=0)
    std = x64.std(dim=0, unbiased=False).clamp(min=1e-6)
    normed = (x64 - mean) / std
    n_samples, n_features = normed.shape
    lse_in = torch.tensor([st.lse_in for st in stats_train], dtype=torch.float64)
    lse_out = torch.tensor([st.lse_out for st in stats_train], dtype=torch.float64)
    base_lse = torch.logaddexp(lse_in, lse_out)
    y_in = torch.tensor([1.0 if st.y_in else 0.0 for st in stats_train], dtype=torch.float64)
    weight = torch.zeros(n_features, dtype=torch.float64, requires_grad=True)
    # Start at zero bias (g = 0.5) where sigmoid slope is maximal for L-BFGS.
    bias = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [weight, bias], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )
    l2_scale = 1.0 / (2.0 * reg_c * n_samples)

    def closure() -> torch.Tensor:
        """Evaluate regularised shifted next-token NLL delta for L-BFGS.

        Returns:
            Scalar objective value.
        """
        opt.zero_grad()
        b_vec = bonus * torch.sigmoid(normed @ weight + bias)
        shift_lse = torch.logaddexp(b_vec + lse_in, lse_out)
        nll_delta = (shift_lse - base_lse - b_vec * y_in).mean()
        loss = nll_delta + l2_scale * (weight * weight).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return LogisticGate(mean.detach(), std.detach(), weight.detach(), float(bias.item()), reg_c)


def select_best_c_nll(
    x_train: torch.Tensor,
    stats_train: Sequence[TokenStats],
    x_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
    bonus: float,
    candidates: Sequence[float] = REG_CANDIDATES,
) -> tuple[LogisticGate, float]:
    """Select the regularisation strength minimising corpus-validation shifted NLL delta.

    Args:
        x_train: Training feature matrix.
        stats_train: Training :class:`TokenStats`.
        x_val: Validation feature matrix.
        stats_val: Validation :class:`TokenStats`.
        bonus: Fixed scalar copy bonus ``b_0``.
        candidates: Candidate ``C`` values in ascending order.

    Returns:
        Tuple of ``(best_gate, best_val_nll_delta)``.
    """
    best_gate: LogisticGate | None = None
    best_delta = float("inf")
    # Scan C ascending so ties favour stronger L2 regularisation.
    for reg_c in candidates:
        gate = fit_shifted_nll_gate(x_train, stats_train, bonus, reg_c=reg_c)
        val_bonuses = [bonus * p for p in gate.predict_proba(x_val).tolist()]
        delta = shifted_nll_delta(stats_val, val_bonuses)
        if delta < best_delta:
            best_delta, best_gate = delta, gate
    if best_gate is None:
        raise ValueError("candidates must be non-empty")
    return best_gate, best_delta


def mean_prob(probs) -> float:
    """Compute the mean scalar probability across a nested probability structure.

    Args:
        probs: Nested list of scalar probabilities (depth 1, 2, or 3).

    Returns:
        Arithmetic mean in ``[0, 1]``, or ``0.0`` when empty.
    """
    flat: list[float] = []

    def _walk(node) -> None:
        """Flatten nested probability lists into ``flat``.

        Args:
            node: Scalar probability or nested sequence.
        """
        if isinstance(node, (int, float)):
            flat.append(float(node))
        else:
            for item in node:
                _walk(item)

    _walk(probs)
    return sum(flat) / len(flat) if flat else 0.0


def eval_mean_matched_constant(
    stats_map: Mapping[str, tuple[str, list, list[bool]]],
    probs_map: Mapping[str, list],
    base_bits: Mapping[str, str],
    kl_probs: Sequence[float],
    kl_gate_probs: Sequence[float],
    bonus: float,
) -> dict:
    """Evaluate a uniform constant bonus matched to each benchmark's soft-gate mean.

    Args:
        stats_map: Mapping of benchmark name to ``(kind, stats, copyable_flags)``.
        probs_map: Mapping of benchmark name to nested soft-gate probabilities.
        base_bits: Baseline outcome bitstrings.
        kl_probs: Base prefix probability mass values for corpus KL.
        kl_gate_probs: Soft-gate probabilities aligned with ``kl_probs``.
        bonus: Base scalar copy bonus ``b_0``.

    Returns:
        Evaluation dictionary with KL and per-benchmark paired counts.
    """
    kl_mean = mean_prob(list(kl_gate_probs))
    kl_val = eval_kl_gated(kl_probs, [bonus * kl_mean] * len(kl_probs))
    benchmarks: dict[str, dict] = {}
    # Apply each benchmark's mean soft bonus uniformly to isolate context dependence.
    for name, (kind, stats, copyable) in stats_map.items():
        m_prob = mean_prob(probs_map[name])
        eff_bonus = bonus * m_prob
        bits = eval_greedy(stats, eff_bonus) if kind == "greedy" else eval_choice(stats, eff_bonus)
        entry = paired_counts(base_bits[name], bits)
        entry["mean_gate"] = m_prob
        entry["effective_bonus"] = eff_bonus
        if kind == "greedy" and copyable:
            not_copy = [not c for c in copyable]
            entry["copyable"] = paired_counts(
                subset_bits(base_bits[name], copyable), subset_bits(bits, copyable)
            )
            entry["non_copyable"] = paired_counts(
                subset_bits(base_bits[name], not_copy), subset_bits(bits, not_copy)
            )
        benchmarks[name] = entry
    return {"kl_mean_gate": kl_mean, "kl": kl_val, "benchmarks": benchmarks}


def missed_copy_metrics(
    stats: Sequence[Sequence[TokenStats]],
    probs: Sequence[Sequence[float]],
    threshold: float,
) -> dict[str, float]:
    """Measure how well a gate targets missed copies over easy copies and non-copies.

    Args:
        stats: Greedy benchmark item statistics (one token list per item).
        probs: Matching per-token gate probabilities.
        threshold: Hard gate threshold for recall and open-rate metrics.

    Returns:
        Dictionary of missed-copy AUROC, AP, recall, and easy-copy / non-copy open rates.
    """
    first_stats = [item[0] for item in stats]
    first_probs = [item[0] for item in probs]
    total = len(first_stats)
    miss_labels = [1 if (st.y_in and not st.base_top) else 0 for st in first_stats]
    easy_flags = [st.y_in and st.base_top for st in first_stats]
    non_flags = [not st.y_in for st in first_stats]
    n_miss = sum(miss_labels)
    n_easy = sum(easy_flags)
    n_non = sum(non_flags)
    # Separate missed copies from already-right easy copies to detect easy-copy miscalibration.
    miss_open = sum(
        1 for y, p in zip(miss_labels, first_probs, strict=True) if y == 1 and p >= threshold
    )
    easy_open = sum(1 for e, p in zip(easy_flags, first_probs, strict=True) if e and p >= threshold)
    non_open = sum(1 for n, p in zip(non_flags, first_probs, strict=True) if n and p >= threshold)
    miss_mean = (
        sum(p for y, p in zip(miss_labels, first_probs, strict=True) if y == 1) / n_miss
        if n_miss
        else 0.0
    )
    easy_mean = (
        sum(p for e, p in zip(easy_flags, first_probs, strict=True) if e) / n_easy
        if n_easy
        else 0.0
    )
    return {
        "n": total,
        "missed_copy_auroc": auroc(miss_labels, first_probs),
        "missed_copy_ap": average_precision(miss_labels, first_probs),
        "missed_copy_base_rate": n_miss / total if total else 0.0,
        "missed_copy_recall": miss_open / n_miss if n_miss else 0.0,
        "easy_copy_open_rate": easy_open / n_easy if n_easy else 0.0,
        "non_copy_open_rate": non_open / n_non if n_non else 0.0,
        "missed_copy_mean_prob": miss_mean,
        "easy_copy_mean_prob": easy_mean,
    }
