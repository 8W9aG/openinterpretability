"""Pure gate fitting, calibration, classification and token-stat utilities for #16258."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from scripts.copy_bonus_stats import TokenStats, logaddexp, paired_counts

GATE_SEED = 16258
NULL_DRAWS = 100
REG_CANDIDATES = (0.01, 0.1, 1.0)
THRESHOLD_GRID = tuple(round(i * 0.05, 2) for i in range(21))


@dataclass(frozen=True)
class LogisticGate:
    """Standardised L2-regularised logistic classifier for next-token copyability."""

    mean: torch.Tensor
    std: torch.Tensor
    weight: torch.Tensor
    bias: float
    reg_c: float

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """Predict copyability probabilities for a feature matrix.

        Args:
            features: 2D float tensor of shape ``[n_samples, n_features]``.

        Returns:
            1D float64 tensor of probabilities in ``(0, 1)``.
        """
        normed = (features.to(torch.float64) - self.mean) / self.std
        return torch.sigmoid(normed @ self.weight + self.bias)


def logit_prob(prob: float, eps: float = 1e-6) -> float:
    """Compute the clipped log-odds of a probability.

    Args:
        prob: Probability in ``[0, 1]``.
        eps: Clipping margin away from 0 and 1.

    Returns:
        Finite log-odds scalar.
    """
    clipped = min(max(float(prob), eps), 1.0 - eps)
    return math.log(clipped / (1.0 - clipped))


def token_top(stat: TokenStats, bonus: float) -> bool:
    """Check whether ``stat`` is the greedy top-1 prediction at ``bonus``.

    Args:
        stat: Precomputed target token statistics.
        bonus: Scalar logit shift applied to distinct prefix tokens.

    Returns:
        True when the target token is top-1 under ``bonus``.
    """
    if bonus == 0.0:
        return stat.base_top
    if not stat.wins_own:
        return False
    return (bonus > stat.margin) if stat.y_in else (bonus < stat.margin)


def batch_token_stats(
    batch_scores: torch.Tensor,
    prefixes: Sequence[torch.Tensor],
    targets: Sequence[int],
) -> tuple[list[TokenStats], list[int]]:
    """Compute exact TokenStats and leading prefix tokens for a batch of positions.

    Args:
        batch_scores: 2D float32 logit tensor of shape ``[N, V]`` on CPU.
        prefixes: Sequence of ``N`` 1D integer prefix token-ID tensors.
        targets: Sequence of ``N`` integer target token IDs.

    Returns:
        Tuple of ``(stats_list, leading_prefix_tokens)``.
    """
    lse_all = torch.logsumexp(batch_scores, dim=-1).tolist()
    g_vals, g_idxs = batch_scores.max(dim=-1)
    g_vals_list, g_idxs_list = g_vals.tolist(), g_idxs.tolist()
    out: list[TokenStats] = []
    v_stars: list[int] = []
    # Mask only unique prefix tokens in-place when global top-1 or near-1 mass falls in prefix.
    for i, (prefix, target) in enumerate(zip(prefixes, targets, strict=True)):
        row = batch_scores[i]
        uniq = torch.unique(prefix)
        in_vals = row[uniq]
        in_max_idx = int(in_vals.argmax())
        v_star, in_max = int(uniq[in_max_idx]), float(in_vals[in_max_idx])
        v_stars.append(v_star)
        uniq_set = set(uniq.tolist())
        y_in, y_logit = target in uniq_set, float(row[target])
        lse_in = float(torch.logsumexp(in_vals, dim=0))
        diff = lse_in - lse_all[i]
        if diff < -1e-6:
            lse_out = lse_all[i] + math.log1p(-math.exp(diff))
        else:
            saved = in_vals.clone()
            row[uniq] = float("-inf")
            lse_out = float(torch.logsumexp(row, dim=0))
            row[uniq] = saved
        if g_idxs_list[i] not in uniq_set:
            out_argmax, out_max = g_idxs_list[i], g_vals_list[i]
        else:
            saved = in_vals.clone()
            row[uniq] = float("-inf")
            out_argmax = int(row.argmax())
            out_max = float(row[out_argmax])
            row[uniq] = saved
        wins_own = (v_star if y_in else out_argmax) == target
        margin = (out_max - y_logit) if y_in else (y_logit - in_max)
        out.append(
            TokenStats(y_in, wins_own, margin, g_idxs_list[i] == target, y_logit, lse_in, lse_out)
        )
    return out, v_stars


def eval_greedy_gated(
    items: Sequence[Sequence[TokenStats]], bonuses: Sequence[Sequence[float]]
) -> str:
    """Evaluate a greedy benchmark with per-token copy bonuses.

    Args:
        items: One sequence of :class:`TokenStats` per benchmark item.
        bonuses: Matching per-token bonus values for each item.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
    bits = []
    # Every sub-token of a greedy target word must be top-1 under its own gated bonus.
    for item, item_bonuses in zip(items, bonuses, strict=True):
        ok = all(token_top(st, b) for st, b in zip(item, item_bonuses, strict=True))
        bits.append("1" if ok else "0")
    return "".join(bits)


def eval_choice_gated(
    items: Sequence[tuple[Sequence[Sequence[TokenStats]], int]],
    bonuses: Sequence[Sequence[Sequence[float]]],
) -> str:
    """Evaluate a multiple-choice benchmark with per-token copy bonuses.

    Args:
        items: Pairs of ``(option_stats, right_index)``.
        bonuses: Matching per-option, per-token bonus values for each item.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
    bits = []
    # Sum shifted option token log-probabilities; ties go to the lowest option index.
    for (options, right), opt_bonuses in zip(items, bonuses, strict=True):
        scores = [
            sum(
                st.y_logit + (b if st.y_in else 0.0) - logaddexp(b + st.lse_in, st.lse_out)
                for st, b in zip(opt, ob, strict=True)
            )
            for opt, ob in zip(options, opt_bonuses, strict=True)
        ]
        best = max(range(len(scores)), key=lambda i: scores[i])
        bits.append("1" if best == right else "0")
    return "".join(bits)


def eval_kl_gated(p_in_values: Sequence[float], bonuses: Sequence[float]) -> float:
    """Compute exact mean token KL divergence under per-position bonuses.

    Args:
        p_in_values: Base prefix probability mass at each token position.
        bonuses: Scalar copy bonus applied at each token position.

    Returns:
        Mean KL divergence in nats.
    """
    if not p_in_values:
        return 0.0
    total = 0.0
    # Use the exact two-partition KL identity per position so zero-bonus steps add zero KL.
    for p_in, bonus in zip(p_in_values, bonuses, strict=True):
        if bonus != 0.0:
            total += math.log(math.exp(bonus) * p_in + (1.0 - p_in)) - bonus * p_in
    return total / len(p_in_values)


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact tie-aware AUROC through average ranks.

    Args:
        labels: Binary ground-truth labels (0 or 1).
        scores: Continuous classifier scores.

    Returns:
        Area under the ROC curve, or ``0.5`` when only one class is present.
    """
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum = 0.0
    idx = 0
    # Assign mid-ranks to tied scores so discrete gates receive exact Mann-Whitney AUROC.
    while idx < len(order):
        end = idx + 1
        while end < len(order) and scores[order[end]] == scores[order[idx]]:
            end += 1
        mid_rank = 0.5 * (idx + 1 + end)
        pos_in_tie = sum(1 for k in range(idx, end) if labels[order[k]] == 1)
        rank_sum += pos_in_tie * mid_rank
        idx = end
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute step-wise average precision (area under precision-recall curve).

    Args:
        labels: Binary ground-truth labels (0 or 1).
        scores: Continuous classifier scores.

    Returns:
        Average precision in ``[0, 1]``, or ``0.0`` when no positives exist.
    """
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return 0.0
    # Sort descending by score; break ties conservatively by putting negatives first.
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], labels[i]))
    tp = 0
    ap_sum = 0.0
    for rank, idx in enumerate(order, start=1):
        if labels[idx] == 1:
            tp += 1
            ap_sum += tp / rank
    return ap_sum / n_pos


def gate_classification_metrics(
    labels: Sequence[int], probs: Sequence[float], threshold: float
) -> dict[str, float]:
    """Compute discrimination and operating-point rates for a context gate.

    Args:
        labels: Binary copyability labels (1 when target is in prefix).
        probs: Predicted copyability probabilities.
        threshold: Hard threshold above which the gate opens.

    Returns:
        Dictionary with AUROC, AP, base rate, open rate, recall, false-copy rate and precision.
    """
    total = len(labels)
    pos = sum(1 for y in labels if y == 1)
    neg = total - pos
    tp = sum(1 for y, p in zip(labels, probs, strict=True) if y == 1 and p >= threshold)
    fp = sum(1 for y, p in zip(labels, probs, strict=True) if y == 0 and p >= threshold)
    opened = tp + fp
    # Return zero for undefined ratios when a class or open set is empty.
    return {
        "n": total,
        "auroc": auroc(labels, probs),
        "ap": average_precision(labels, probs),
        "base_rate": pos / total if total else 0.0,
        "open_rate": opened / total if total else 0.0,
        "true_copy_recall": tp / pos if pos else 0.0,
        "false_copy_rate": fp / neg if neg else 0.0,
        "precision": tp / opened if opened else 0.0,
    }


def fit_logistic_gate(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    reg_c: float = 1.0,
    max_iter: int = 80,
) -> LogisticGate:
    """Fit an L2-regularised logistic regression gate using deterministic L-BFGS.

    Args:
        x_train: 2D float tensor of shape ``[n_samples, n_features]``.
        y_train: 1D binary label tensor of shape ``[n_samples]``.
        reg_c: Inverse L2 regularisation strength (matches scikit-learn ``C``).
        max_iter: Maximum L-BFGS iterations.

    Returns:
        Fitted :class:`LogisticGate`.
    """
    x64, y64 = x_train.to(torch.float64), y_train.to(torch.float64)
    mean = x64.mean(dim=0)
    std = x64.std(dim=0, unbiased=False).clamp(min=1e-6)
    normed = (x64 - mean) / std
    n_samples, n_features = normed.shape
    weight = torch.zeros(n_features, dtype=torch.float64, requires_grad=True)
    # Initialise bias to empirical log-odds so L-BFGS starts at the calibrated intercept.
    bias = torch.tensor(
        logit_prob(float(y64.mean().item())), dtype=torch.float64, requires_grad=True
    )
    opt = torch.optim.LBFGS(
        [weight, bias], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )
    l2_scale = 1.0 / (2.0 * reg_c * n_samples)

    def closure() -> torch.Tensor:
        """Evaluate regularised logistic loss and gradients for L-BFGS.

        Returns:
            Scalar objective value.
        """
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(normed @ weight + bias, y64)
        loss = loss + l2_scale * (weight * weight).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return LogisticGate(mean.detach(), std.detach(), weight.detach(), float(bias.item()), reg_c)


def select_best_c(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    candidates: Sequence[float] = REG_CANDIDATES,
) -> tuple[LogisticGate, float]:
    """Select the regularisation strength maximising corpus-validation AUROC.

    Args:
        x_train: Training feature matrix.
        y_train: Training binary labels.
        x_val: Validation feature matrix.
        y_val: Validation binary labels.
        candidates: Candidate ``C`` values to evaluate.

    Returns:
        Tuple of ``(best_gate, best_val_auroc)``.
    """
    val_labels = [int(v) for v in y_val.tolist()]
    best_gate: LogisticGate | None = None
    best_score = -1.0
    # Prefer stronger regularisation (smaller C) on ties by scanning candidates in ascending order.
    for reg_c in candidates:
        gate = fit_logistic_gate(x_train, y_train, reg_c=reg_c)
        score = auroc(val_labels, gate.predict_proba(x_val).tolist())
        if score > best_score:
            best_score, best_gate = score, gate
    if best_gate is None:
        raise ValueError("candidates must be non-empty")
    return best_gate, best_score


def calibrate_threshold(
    val_stats: Sequence[TokenStats],
    val_probs: Sequence[float],
    bonus: float,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> tuple[float, int]:
    """Choose the hard gate threshold maximising corpus-validation net greedy gain.

    Args:
        val_stats: Single-token :class:`TokenStats` on corpus-validation positions.
        val_probs: Predicted copyability probabilities on those positions.
        bonus: Base scalar copy bonus ``b_0``.
        grid: Candidate threshold values in ``[0, 1]``.

    Returns:
        Tuple of ``(best_threshold, best_val_net_gain)``.
    """
    items = [[st] for st in val_stats]
    base_bits = eval_greedy_gated(items, [[0.0] for _ in val_stats])
    best_tau, best_net = 1.0, -(10**9)
    # Break ties toward a higher threshold (lower false-copy rate and lower KL interference).
    for tau in grid:
        bonuses = [[bonus if p >= tau else 0.0] for p in val_probs]
        net = paired_counts(base_bits, eval_greedy_gated(items, bonuses))["net"]
        if net >= best_net:
            best_net, best_tau = net, tau
    return best_tau, best_net


def load_fitted_bonuses(results_path: Path) -> dict[str, float]:
    """Load each model's fitted missed-set copy bonus from #16208 results.

    Args:
        results_path: Path to ``papers/copy-bonus-confirmation/results.jsonl``.

    Returns:
        Mapping of Hugging Face model ID to fitted missed-set scalar bonus.
    """
    bonuses: dict[str, float] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("table") == "arm" and row.get("arm") == "missed":
            bonuses[row["model"]] = float(row["bonus"])
    return bonuses
