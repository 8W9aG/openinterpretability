"""Evaluators and calibration for token-selective copy-bonus mechanisms (#16413)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from scripts.copy_bonus_selective_stats import (
    SCALE_GRID,
    SelectiveKlPosition,
    SelectivePosition,
)
from scripts.copy_bonus_stats import logaddexp, paired_counts, subset_bits


def selective_token_top(pos: SelectivePosition, mechanism: str, bonus: float) -> bool:
    """Check whether the target token is greedy top-1 under ``mechanism`` at ``bonus``.

    Args:
        pos: Precomputed :class:`SelectivePosition`.
        mechanism: Name of the weight vector in ``pos.weights``.
        bonus: Scalar multiplier applied to the per-token weight vector.

    Returns:
        True when ``pos.target_id`` wins greedy argmax.
    """
    if bonus == 0.0:
        return pos.base_top
    w = pos.weights[mechanism]
    best_logit = pos.max_out_logit
    best_id = pos.max_out_id
    # Match PyTorch argmax tie-breaking: smallest token ID wins equal logits.
    for tok_id, base_logit, weight in zip(pos.prefix_ids, pos.prefix_logits, w, strict=True):
        shifted = base_logit + bonus * weight
        if shifted > best_logit or (shifted == best_logit and tok_id < best_id):
            best_logit = shifted
            best_id = tok_id
    return best_id == pos.target_id


def token_oracle_top(pos: SelectivePosition, bonus: float) -> bool:
    """Check greedy top-1 under the single-token target oracle ``b * 1[v == y in S]``.

    Args:
        pos: Precomputed :class:`SelectivePosition`.
        bonus: Scalar copy bonus added solely to ``pos.target_id`` when in prefix.

    Returns:
        True when ``pos.target_id`` wins greedy argmax.
    """
    if bonus == 0.0 or pos.target_in_idx < 0:
        return pos.base_top
    shifted_target = pos.target_logit + bonus
    best_logit = pos.max_out_logit
    best_id = pos.max_out_id
    for idx, (tok_id, base_logit) in enumerate(zip(pos.prefix_ids, pos.prefix_logits, strict=True)):
        cand = shifted_target if idx == pos.target_in_idx else base_logit
        if cand > best_logit or (cand == best_logit and tok_id < best_id):
            best_logit = cand
            best_id = tok_id
    return best_id == pos.target_id


def uniform_oracle_top(pos: SelectivePosition, bonus: float) -> bool:
    """Check greedy top-1 under the uniform prefix oracle ``b * 1[y in S] * 1[v in S]``.

    Args:
        pos: Precomputed :class:`SelectivePosition`.
        bonus: Scalar copy bonus applied to all prefix tokens iff ``y in S``.

    Returns:
        True when ``pos.target_id`` wins greedy argmax.
    """
    if pos.target_in_idx < 0:
        return pos.base_top
    return selective_token_top(pos, "uniform", bonus)


def selective_token_logprob(pos: SelectivePosition, mechanism: str, bonus: float) -> float:
    """Compute exact shifted log-probability of ``pos.target_id``.

    Args:
        pos: Precomputed :class:`SelectivePosition`.
        mechanism: Name of the weight vector in ``pos.weights``.
        bonus: Scalar multiplier applied to the per-token weight vector.

    Returns:
        Exact shifted log-probability in nats.
    """
    if bonus == 0.0:
        return pos.target_logit - pos.lse_all
    w = pos.weights[mechanism]
    shifted_in = [s + bonus * wt for s, wt in zip(pos.prefix_logits, w, strict=True)]
    hi = max(shifted_in)
    lse_in = hi + math.log(sum(math.exp(v - hi) for v in shifted_in))
    lse_new = logaddexp(lse_in, pos.lse_out)
    target_shift = bonus * w[pos.target_in_idx] if pos.target_in_idx >= 0 else 0.0
    return (pos.target_logit + target_shift) - lse_new


def selective_nll_delta(
    positions: Sequence[SelectivePosition],
    mechanism: str,
    bonuses: Sequence[float] | float,
) -> float:
    """Compute mean shifted next-token NLL change relative to the base model.

    Args:
        positions: Target positions.
        mechanism: Name of the weight vector in each position.
        bonuses: Either a scalar bonus or one bonus per position.

    Returns:
        Mean NLL delta in nats (negative means lower cross-entropy than base).
    """
    if not positions:
        return 0.0
    b_list = [bonuses] * len(positions) if isinstance(bonuses, (int, float)) else list(bonuses)
    total = 0.0
    for pos, b in zip(positions, b_list, strict=True):
        base_lp = pos.target_logit - pos.lse_all
        new_lp = selective_token_logprob(pos, mechanism, float(b))
        total += base_lp - new_lp
    return total / len(positions)


def eval_selective_greedy(
    items: Sequence[Sequence[SelectivePosition]],
    mechanism: str,
    bonuses: Sequence[Sequence[float]] | float,
) -> str:
    """Evaluate a greedy benchmark under a token-selective mechanism.

    Args:
        items: One sequence of :class:`SelectivePosition` per item.
        mechanism: Mechanism name.
        bonuses: Scalar bonus or nested per-position bonuses.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
    if isinstance(bonuses, (int, float)):
        b_val = float(bonuses)
        return "".join(
            "1" if all(selective_token_top(p, mechanism, b_val) for p in item) else "0"
            for item in items
        )
    return "".join(
        "1"
        if all(selective_token_top(p, mechanism, b) for p, b in zip(item, item_b, strict=True))
        else "0"
        for item, item_b in zip(items, bonuses, strict=True)
    )


def eval_selective_oracle(
    items: Sequence[Sequence[SelectivePosition]],
    bonus: float,
    kind: str,
) -> str:
    """Evaluate either the ``uniform`` or ``token`` oracle on a greedy benchmark.

    Args:
        items: One sequence of :class:`SelectivePosition` per item.
        bonus: Scalar bonus.
        kind: Either ``"uniform"`` or ``"token"``.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
    fn = token_oracle_top if kind == "token" else uniform_oracle_top
    return "".join("1" if all(fn(p, bonus) for p in item) else "0" for item in items)


def eval_selective_choice(
    items: Sequence[tuple[Sequence[Sequence[SelectivePosition]], int]],
    mechanism: str,
    bonuses: Sequence[Sequence[Sequence[float]]] | float,
) -> str:
    """Evaluate a multiple-choice benchmark under a token-selective mechanism.

    Args:
        items: Pairs of ``(option_positions, right_index)``.
        mechanism: Mechanism name.
        bonuses: Scalar bonus or nested per-option-token bonuses.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
    bits: list[str] = []
    scalar = isinstance(bonuses, (int, float))
    for idx, (options, right) in enumerate(items):
        if scalar:
            b_val = float(bonuses)
            scores = [
                sum(selective_token_logprob(p, mechanism, b_val) for p in opt) for opt in options
            ]
        else:
            opt_bonuses = bonuses[idx]
            scores = [
                sum(selective_token_logprob(p, mechanism, b) for p, b in zip(opt, ob, strict=True))
                for opt, ob in zip(options, opt_bonuses, strict=True)
            ]
        best = max(range(len(scores)), key=lambda i: scores[i])
        bits.append("1" if best == right else "0")
    return "".join(bits)


def eval_selective_kl(
    kl_positions: Sequence[SelectiveKlPosition],
    mechanism: str,
    bonuses: Sequence[float] | float,
) -> float:
    """Compute exact mean token KL divergence from base to token-selective shifted model.

    Args:
        kl_positions: Corpus KL positions with base prefix probabilities and weights.
        mechanism: Mechanism name.
        bonuses: Scalar bonus or one bonus per position.

    Returns:
        Mean KL divergence in nats.
    """
    if not kl_positions:
        return 0.0
    b_list = (
        [float(bonuses)] * len(kl_positions)
        if isinstance(bonuses, (int, float))
        else [float(b) for b in bonuses]
    )
    total = 0.0
    # Compute exact KL from non-prefix mass plus shifted per-token prefix weights.
    for pos, b in zip(kl_positions, b_list, strict=True):
        if b == 0.0:
            continue
        w = pos.weights[mechanism]
        exp_sum = max(0.0, 1.0 - pos.p_in)
        mean_bw = 0.0
        for p_v, wt in zip(pos.prefix_probs, w, strict=True):
            bw = b * wt
            exp_sum += p_v * math.exp(bw)
            mean_bw += p_v * bw
        total += math.log(max(exp_sum, 1e-30)) - mean_bw
    return total / len(kl_positions)


def calibrate_mechanism_scale(
    val_positions: Sequence[SelectivePosition],
    mechanism: str,
    base_bonus: float,
    scale_grid: Sequence[float] = SCALE_GRID,
) -> tuple[float, float, int]:
    """Select bonus scale strictly on corpus-val by minimising shifted NLL delta.

    Args:
        val_positions: Corpus validation :class:`SelectivePosition` items.
        mechanism: Mechanism name.
        base_bonus: Model's base bonus ``b_0``.
        scale_grid: Candidate multipliers of ``b_0``.

    Returns:
        Tuple of ``(best_scale, best_nll_delta, val_net_gain)``.
    """
    base_bits = eval_selective_greedy([[p] for p in val_positions], mechanism, 0.0)
    best_scale = 0.0
    best_nll = 0.0
    best_net = 0
    # Include 0.0 (no bonus) so a harmful mechanism is allowed to stay off.
    for scale in (0.0, *scale_grid):
        b = scale * base_bonus
        nll = selective_nll_delta(val_positions, mechanism, b)
        if nll < best_nll - 1e-12:
            bits = eval_selective_greedy([[p] for p in val_positions], mechanism, b)
            best_scale = scale
            best_nll = nll
            best_net = paired_counts(base_bits, bits)["net"]
    return best_scale, best_nll, best_net


def summarize_benchmark_bits(
    base_bits: str,
    new_bits: str,
    copy_flags: Sequence[bool],
) -> dict[str, int]:
    """Compute overall, copyable, and non-copyable paired counts.

    Args:
        base_bits: Baseline outcome bitstring.
        new_bits: Modified outcome bitstring.
        copy_flags: Boolean flag marking copyable items.

    Returns:
        Dictionary of overall, copyable, and non-copyable counts.
    """
    overall = paired_counts(base_bits, new_bits)
    # Separate copyable and non-copyable flips to expose prose error trade-offs.
    cp_base = subset_bits(base_bits, copy_flags)
    cp_new = subset_bits(new_bits, copy_flags)
    nc_flags = [not c for c in copy_flags]
    nc_base = subset_bits(base_bits, nc_flags)
    nc_new = subset_bits(new_bits, nc_flags)
    cp = paired_counts(cp_base, cp_new)
    nc = paired_counts(nc_base, nc_new)
    return {
        "items": overall["items"],
        "base_right": overall["base_right"],
        "right": overall["right"],
        "gains": overall["gains"],
        "losses": overall["losses"],
        "net": overall["net"],
        "copyable_gains": cp["gains"],
        "copyable_losses": cp["losses"],
        "copyable_net": cp["net"],
        "noncopy_gains": nc["gains"],
        "noncopy_losses": nc["losses"],
        "noncopy_net": nc["net"],
    }
