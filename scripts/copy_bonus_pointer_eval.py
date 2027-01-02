"""Exact evaluation, KL divergence, calibration, and diagnostics for pointer heads (#16465)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from scripts.copy_bonus_gate_stats import auroc
from scripts.copy_bonus_stats import logaddexp


@dataclass(frozen=True)
class PointerPosition:
    """Exact per-position summary for evaluating one pointer head at any strength."""

    target_id: int
    target_logit: float
    base_top: bool
    max_out_id: int
    max_out_logit: float
    lse_all: float
    lse_out: float
    prefix_ids: tuple[int, ...]
    prefix_logits: tuple[float, ...]
    target_in_idx: int
    ptr_mass: tuple[float, ...]
    sentinel_g: float
    head_mode: str
    bonus_scale: float


@dataclass(frozen=True)
class PointerKlPosition:
    """Exact per-position summary for computing corpus KL divergence."""

    p_base_in: tuple[float, ...]
    p_base_prefix_sum: float
    ptr_mass: tuple[float, ...]
    sentinel_g: float
    head_mode: str
    bonus_scale: float


def aggregate_prefix_mass(
    prefix_ids_seq: Sequence[int],
    alpha: Sequence[float],
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Aggregate per-position pointer probabilities by unique prefix token ID.

    Args:
        prefix_ids_seq: Token IDs at positions ``0..t``.
        alpha: Pointer probability mass at positions ``0..t``.

    Returns:
        Sorted unique ``(prefix_ids, summed_ptr_mass)`` tuples.
    """
    totals: dict[int, float] = {}
    for tok_id, weight in zip(prefix_ids_seq, alpha, strict=True):
        totals[tok_id] = totals.get(tok_id, 0.0) + float(weight)
    uniq = tuple(sorted(totals))
    return uniq, tuple(totals[tok_id] for tok_id in uniq)


@dataclass(frozen=True)
class BasePositionStats:
    """Model-independent base logit summary shared across all pointer heads at one token."""

    target_id: int
    target_logit: float
    base_top: bool
    max_out_id: int
    max_out_logit: float
    lse_all: float
    lse_out: float
    prefix_ids: tuple[int, ...]
    prefix_logits: tuple[float, ...]
    target_in_idx: int


def extract_base_position_stats(
    scores: torch.Tensor,
    prefix_ids_seq: Sequence[int],
    target_id: int,
) -> BasePositionStats:
    """Extract base logit statistics once per token for reuse across all heads.

    Args:
        scores: 1D float32 base logit tensor over the vocabulary.
        prefix_ids_seq: Prefix token IDs ``x_{0:t}``.
        target_id: Ground-truth target token ID ``y_t``.

    Returns:
        :class:`BasePositionStats` shared across every pointer head.
    """
    uniq = tuple(sorted(set(prefix_ids_seq)))
    uniq_t = torch.tensor(uniq, dtype=torch.long)
    in_logits = scores[uniq_t]
    lse_all = float(torch.logsumexp(scores, dim=0))
    lse_in = float(torch.logsumexp(in_logits, dim=0))
    diff = lse_in - lse_all
    # Mask prefix tokens explicitly only when prefix mass approaches 1 to avoid cancellation.
    if diff < -1e-6:
        lse_out = lse_all + math.log1p(-math.exp(diff))
    else:
        masked = scores.clone()
        masked[uniq_t] = float("-inf")
        lse_out = float(torch.logsumexp(masked, dim=0))
    g_id = int(scores.argmax())
    uniq_set = set(uniq)
    if g_id not in uniq_set:
        max_out_id, max_out_logit = g_id, float(scores[g_id])
    else:
        masked = scores.clone()
        masked[uniq_t] = float("-inf")
        max_out_id = int(masked.argmax())
        max_out_logit = float(masked[max_out_id])
    target_in_idx = uniq.index(target_id) if target_id in uniq_set else -1
    return BasePositionStats(
        target_id=target_id,
        target_logit=float(scores[target_id]),
        base_top=g_id == target_id,
        max_out_id=max_out_id,
        max_out_logit=max_out_logit,
        lse_all=lse_all,
        lse_out=lse_out,
        prefix_ids=uniq,
        prefix_logits=tuple(float(v) for v in in_logits.tolist()),
        target_in_idx=target_in_idx,
    )


def build_pointer_position_from_base(
    base: BasePositionStats,
    prefix_ids_seq: Sequence[int],
    alpha: Sequence[float],
    sentinel_g: float,
    head_mode: str,
    bonus_scale: float = 1.0,
) -> PointerPosition:
    """Combine precomputed base stats with one head's pointer output.

    Args:
        base: Precomputed :class:`BasePositionStats` for this token.
        prefix_ids_seq: Prefix token IDs ``x_{0:t}``.
        alpha: Pointer probabilities over ``0..t``.
        sentinel_g: Sentinel probability ``g_t``.
        head_mode: Either ``"mixture"`` or ``"logit_bonus"``.
        bonus_scale: Learned scalar bonus multiplier for ``"logit_bonus"`` mode.

    Returns:
        :class:`PointerPosition` ready for exact evaluation across all strengths.
    """
    _, ptr_mass = aggregate_prefix_mass(prefix_ids_seq, alpha)
    return PointerPosition(
        target_id=base.target_id,
        target_logit=base.target_logit,
        base_top=base.base_top,
        max_out_id=base.max_out_id,
        max_out_logit=base.max_out_logit,
        lse_all=base.lse_all,
        lse_out=base.lse_out,
        prefix_ids=base.prefix_ids,
        prefix_logits=base.prefix_logits,
        target_in_idx=base.target_in_idx,
        ptr_mass=ptr_mass,
        sentinel_g=float(sentinel_g),
        head_mode=head_mode,
        bonus_scale=float(bonus_scale),
    )


def build_pointer_kl_position(
    probs: torch.Tensor,
    prefix_ids_seq: Sequence[int],
    alpha: Sequence[float],
    sentinel_g: float,
    head_mode: str,
    bonus_scale: float = 1.0,
) -> PointerKlPosition:
    """Pack base probabilities and pointer outputs for exact corpus KL computation.

    Args:
        probs: 1D float32 base next-token probability vector.
        prefix_ids_seq: Prefix token IDs ``x_{0:t}``.
        alpha: Pointer probabilities over ``0..t``.
        sentinel_g: Sentinel probability ``g_t``.
        head_mode: Either ``"mixture"`` or ``"logit_bonus"``.
        bonus_scale: Learned scalar bonus multiplier for ``"logit_bonus"`` mode.

    Returns:
        :class:`PointerKlPosition` for exact KL evaluation.
    """
    uniq, ptr_mass = aggregate_prefix_mass(prefix_ids_seq, alpha)
    p_in = tuple(float(probs[tok_id]) for tok_id in uniq)
    return PointerKlPosition(
        p_base_in=p_in,
        p_base_prefix_sum=min(sum(p_in), 1.0),
        ptr_mass=ptr_mass,
        sentinel_g=float(sentinel_g),
        head_mode=head_mode,
        bonus_scale=float(bonus_scale),
    )


def rescale_sentinel(sentinel_g: float, strength: float) -> tuple[float, float]:
    """Rescale sentinel probability and pointer multiplier by ``strength``.

    Args:
        sentinel_g: Base sentinel probability ``g`` at ``strength = 1.0``.
        strength: Non-negative multiplier on pointer odds.

    Returns:
        Tuple ``(g_scaled, ptr_factor)`` where ``ptr_mass_scaled = ptr_factor * ptr_mass``.
    """
    if strength == 0.0:
        return 1.0, 0.0
    g = min(max(sentinel_g, 1e-12), 1.0)
    denom = g + strength * (1.0 - g)
    return g / denom, strength / denom


def pointer_token_top(pos: PointerPosition, strength: float = 1.0) -> bool:
    """Check whether ``pos.target_id`` wins greedy argmax at ``strength``.

    Args:
        pos: Precomputed :class:`PointerPosition`.
        strength: Non-negative pointer strength multiplier.

    Returns:
        True when ``pos.target_id`` is top-1.
    """
    if strength == 0.0:
        return pos.base_top
    if pos.head_mode == "mixture":
        g_eff, ptr_fac = rescale_sentinel(pos.sentinel_g, strength)
        best_val = g_eff * math.exp(pos.max_out_logit - pos.lse_all)
        best_id = pos.max_out_id
        # Match PyTorch argmax tie-breaking: smallest token ID wins equal probabilities.
        for tok_id, logit, pm in zip(pos.prefix_ids, pos.prefix_logits, pos.ptr_mass, strict=True):
            cand = g_eff * math.exp(logit - pos.lse_all) + ptr_fac * pm
            if cand > best_val or (cand == best_val and tok_id < best_id):
                best_val = cand
                best_id = tok_id
        return best_id == pos.target_id
    eff_b = strength * pos.bonus_scale
    best_logit = pos.max_out_logit
    best_id = pos.max_out_id
    for tok_id, logit, pm in zip(pos.prefix_ids, pos.prefix_logits, pos.ptr_mass, strict=True):
        cand = logit + eff_b * pm
        if cand > best_logit or (cand == best_logit and tok_id < best_id):
            best_logit = cand
            best_id = tok_id
    return best_id == pos.target_id


def pointer_token_logprob(pos: PointerPosition, strength: float = 1.0) -> float:
    """Compute exact shifted log-probability of ``pos.target_id`` at ``strength``.

    Args:
        pos: Precomputed :class:`PointerPosition`.
        strength: Non-negative pointer strength multiplier.

    Returns:
        Exact log-probability in nats.
    """
    if strength == 0.0:
        return pos.target_logit - pos.lse_all
    if pos.head_mode == "mixture":
        g_eff, ptr_fac = rescale_sentinel(pos.sentinel_g, strength)
        p_base = math.exp(pos.target_logit - pos.lse_all)
        p_ptr = ptr_fac * pos.ptr_mass[pos.target_in_idx] if pos.target_in_idx >= 0 else 0.0
        return math.log(max(g_eff * p_base + p_ptr, 1e-30))
    eff_b = strength * pos.bonus_scale
    shifted = [s + eff_b * pm for s, pm in zip(pos.prefix_logits, pos.ptr_mass, strict=True)]
    hi = max(shifted)
    lse_in = hi + math.log(sum(math.exp(v - hi) for v in shifted))
    lse_new = logaddexp(lse_in, pos.lse_out)
    shift = eff_b * pos.ptr_mass[pos.target_in_idx] if pos.target_in_idx >= 0 else 0.0
    return (pos.target_logit + shift) - lse_new


def eval_pointer_greedy(
    items: Sequence[Sequence[PointerPosition]],
    strength: float = 1.0,
) -> str:
    """Evaluate a greedy benchmark at ``strength``.

    Args:
        items: One sequence of :class:`PointerPosition` per item.
        strength: Pointer strength multiplier.

    Returns:
        Outcome bitstring with ``"1"`` for each correct item.
    """
    return "".join(
        "1" if all(pointer_token_top(pos, strength) for pos in item) else "0" for item in items
    )


def eval_pointer_choice(
    items: Sequence[tuple[Sequence[Sequence[PointerPosition]], int]],
    strength: float = 1.0,
) -> str:
    """Evaluate a multiple-choice benchmark at ``strength`` by mean option log-prob.

    Args:
        items: Pairs of ``(option_positions, right_index)``.
        strength: Pointer strength multiplier.

    Returns:
        Outcome bitstring with ``"1"`` for each correct item.
    """
    bits: list[str] = []
    for options, right in items:
        scores = [
            sum(pointer_token_logprob(pos, strength) for pos in opt) / max(len(opt), 1)
            for opt in options
        ]
        best = max(range(len(scores)), key=lambda i: scores[i])
        bits.append("1" if best == right else "0")
    return "".join(bits)


def eval_pointer_kl(
    kl_positions: Sequence[PointerKlPosition],
    strength: float = 1.0,
) -> float:
    """Compute exact mean corpus KL divergence ``KL(p_base || p_shifted)`` in nats.

    Args:
        kl_positions: Precomputed :class:`PointerKlPosition` items.
        strength: Pointer strength multiplier.

    Returns:
        Mean KL divergence in nats.
    """
    if not kl_positions or strength == 0.0:
        return 0.0
    total = 0.0
    # Compute closed-form KL over distinct prefix tokens without full-vocab softmax vectors.
    for pos in kl_positions:
        if pos.head_mode == "mixture":
            g_eff, ptr_fac = rescale_sentinel(pos.sentinel_g, strength)
            p_out = max(1.0 - pos.p_base_prefix_sum, 0.0)
            kl_i = -p_out * math.log(max(g_eff, 1e-30))
            for p_v, pm in zip(pos.p_base_in, pos.ptr_mass, strict=True):
                if p_v > 0.0:
                    p_mix = max(g_eff * p_v + ptr_fac * pm, 1e-30)
                    kl_i += p_v * math.log(p_v / p_mix)
            total += max(kl_i, 0.0)
        else:
            eff_b = strength * pos.bonus_scale
            z_part = max(1.0 - pos.p_base_prefix_sum, 0.0)
            mean_shift = 0.0
            for p_v, pm in zip(pos.p_base_in, pos.ptr_mass, strict=True):
                shift = eff_b * pm
                z_part += p_v * math.exp(shift)
                mean_shift += p_v * shift
            total += max(math.log(max(z_part, 1e-30)) - mean_shift, 0.0)
    return total / float(len(kl_positions))


def calibrate_strength_for_kl(
    kl_positions: Sequence[PointerKlPosition],
    target_kl: float,
    max_strength: float = 64.0,
) -> float:
    """Find the pointer strength whose exact corpus KL matches ``target_kl``.

    Args:
        kl_positions: Precomputed :class:`PointerKlPosition` items.
        target_kl: Desired corpus KL divergence in nats.
        max_strength: Upper search bound on strength.

    Returns:
        Non-negative strength multiplier matching ``target_kl``.
    """
    if target_kl <= 0.0:
        return 0.0
    lo, hi = 0.0, 1.0
    while hi < max_strength and eval_pointer_kl(kl_positions, hi) < target_kl:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if eval_pointer_kl(kl_positions, mid) < target_kl:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pointer_diagnostics(positions: Sequence[PointerPosition]) -> dict[str, float]:
    """Compute gate separation and token-selection accuracy diagnostics.

    Args:
        positions: Flat sequence of :class:`PointerPosition` items (first token per item).

    Returns:
        Dictionary with copy mass, AUROCs, and top-1 pointer accuracy.
    """
    copy_labels = [1 if pos.target_in_idx >= 0 else 0 for pos in positions]
    missed_labels = [1 if (pos.target_in_idx >= 0 and not pos.base_top) else 0 for pos in positions]
    copy_mass = [1.0 - pos.sentinel_g for pos in positions]
    cp_masses = [m for m, y in zip(copy_mass, copy_labels, strict=True) if y == 1]
    nc_masses = [m for m, y in zip(copy_mass, copy_labels, strict=True) if y == 0]
    cp_hits, cp_total = 0, 0
    missed_hits, missed_total = 0, 0
    # Track top-1 pointer accuracy on all copyable items and on base-missed copies separately.
    for pos in positions:
        if pos.target_in_idx < 0:
            continue
        cp_total += 1
        top_idx = max(range(len(pos.ptr_mass)), key=lambda i: pos.ptr_mass[i])
        hit = top_idx == pos.target_in_idx and pos.ptr_mass[top_idx] > 0.0
        if hit:
            cp_hits += 1
        if not pos.base_top:
            missed_total += 1
            if hit:
                missed_hits += 1
    return {
        "mean_copy_mass_all": sum(copy_mass) / max(len(copy_mass), 1),
        "mean_copy_mass_copyable": sum(cp_masses) / max(len(cp_masses), 1),
        "mean_copy_mass_noncopy": sum(nc_masses) / max(len(nc_masses), 1),
        "copy_auroc": auroc(copy_labels, copy_mass),
        "missed_copy_auroc": auroc(missed_labels, copy_mass),
        "ptr_top1_acc_copyable": cp_hits / max(cp_total, 1),
        "ptr_top1_acc_missed": missed_hits / max(missed_total, 1),
    }
