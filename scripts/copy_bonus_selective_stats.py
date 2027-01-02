"""Pure position summaries and induction scoring for token-selective copy bonuses (#16413)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

SELECTIVE_SEED = 16413
SCALE_GRID: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 4.00)
LOCAL_WINDOW = 16
RANDOM_HEAD_DRAWS = 20
RANDOM_HEAD_K = 4

MECHANISMS: tuple[str, ...] = (
    "uniform",
    "leading_only",
    "recency_exp_8",
    "recency_exp_16",
    "recency_exp_32",
    "local_window_16",
    "induction_top4_raw",
    "induction_top8_raw",
    "induction_top4_norm",
    "induction_top4_top1",
    "all_attn_raw",
)


@dataclass(frozen=True)
class SelectivePosition:
    """Exact summary of one target position under per-token prefix bonuses."""

    target_id: int
    target_in_idx: int
    target_logit: float
    base_top: bool
    max_out_logit: float
    max_out_id: int
    lse_all: float
    lse_out: float
    p_in: float
    prefix_ids: tuple[int, ...]
    prefix_logits: tuple[float, ...]
    prefix_probs: tuple[float, ...]
    weights: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True)
class SelectiveKlPosition:
    """Prefix probabilities and per-token weights for exact corpus KL."""

    p_in: float
    prefix_probs: tuple[float, ...]
    weights: Mapping[str, tuple[float, ...]]


def prefix_token_geometry(prefix: Sequence[int]) -> tuple[list[int], list[int]]:
    """Collect unique prefix token IDs and their recency distances.

    Args:
        prefix: Sequence of prefix token IDs ending at position ``t - 1``.

    Returns:
        Tuple of ``(unique_ids, recency_distances)`` where distance is 0 for the
        final prefix token and ``unique_ids`` is sorted ascending.
    """
    last_pos: dict[int, int] = {}
    for pos, tok in enumerate(prefix):
        last_pos[int(tok)] = pos
    unique_ids = sorted(last_pos)
    last_idx = len(prefix) - 1
    distances = [last_idx - last_pos[tok] for tok in unique_ids]
    return unique_ids, distances


def aggregate_attention_to_tokens(
    prefix: Sequence[int],
    attn_row: Sequence[float],
    unique_ids: Sequence[int],
    skip_pos0: bool = True,
) -> tuple[float, ...]:
    """Sum attention weights over prefix positions sharing each unique token ID.

    Args:
        prefix: Sequence of prefix token IDs of length ``T``.
        attn_row: Attention weights from the query position over keys ``0..T-1``.
        unique_ids: Sorted unique token IDs in ``prefix``.
        skip_pos0: Exclude key position 0 to avoid attention-sink dumping.

    Returns:
        Tuple of summed attention weights aligned with ``unique_ids``.
    """
    by_tok: dict[int, float] = {tok: 0.0 for tok in unique_ids}
    start = 1 if (skip_pos0 and len(prefix) > 1) else 0
    for pos in range(start, len(prefix)):
        tok = int(prefix[pos])
        by_tok[tok] += float(attn_row[pos])
    return tuple(by_tok[tok] for tok in unique_ids)


def build_mechanism_weights(
    prefix_logits: Sequence[float],
    distances: Sequence[int],
    ind_top4: Sequence[float],
    ind_top8: Sequence[float],
    all_attn: Sequence[float],
) -> dict[str, tuple[float, ...]]:
    """Build per-token weight vectors for all token-selective copy mechanisms.

    Args:
        prefix_logits: Base logits for each unique prefix token.
        distances: Recency distance ``(t - 1) - last_pos(v)`` for each unique token.
        ind_top4: Summed attention weights from top-4 induction heads.
        ind_top8: Summed attention weights from top-8 induction heads.
        all_attn: Summed attention weights averaged over all heads.

    Returns:
        Mapping from mechanism name to tuple of weights in ``[0, 1]``.
    """
    n_tok = len(prefix_logits)
    lead_idx = max(range(n_tok), key=lambda i: (prefix_logits[i], -i))
    lead_w = tuple(1.0 if i == lead_idx else 0.0 for i in range(n_tok))
    # Normalise induction weights only when at least one prefix token receives mass.
    top4_max = max(ind_top4) if ind_top4 else 0.0
    if top4_max > 0.0:
        ind_norm = tuple(val / top4_max for val in ind_top4)
        top1_idx = max(range(n_tok), key=lambda i: (ind_top4[i], -i))
        ind_top1 = tuple(1.0 if i == top1_idx else 0.0 for i in range(n_tok))
    else:
        ind_norm = tuple(0.0 for _ in range(n_tok))
        ind_top1 = tuple(0.0 for _ in range(n_tok))
    return {
        "uniform": tuple(1.0 for _ in range(n_tok)),
        "leading_only": lead_w,
        "recency_exp_8": tuple(math.pow(2.0, -d / 8.0) for d in distances),
        "recency_exp_16": tuple(math.pow(2.0, -d / 16.0) for d in distances),
        "recency_exp_32": tuple(math.pow(2.0, -d / 32.0) for d in distances),
        "local_window_16": tuple(1.0 if d < LOCAL_WINDOW else 0.0 for d in distances),
        "induction_top4_raw": tuple(float(v) for v in ind_top4),
        "induction_top8_raw": tuple(float(v) for v in ind_top8),
        "induction_top4_norm": ind_norm,
        "induction_top4_top1": ind_top1,
        "all_attn_raw": tuple(float(v) for v in all_attn),
    }


def batch_selective_positions(  # long-function: vectorized batch vocab reductions
    scores_mat: torch.Tensor,
    prefixes: Sequence[Sequence[int]],
    targets: Sequence[int],
    ind4_rows: Sequence[Sequence[float]],
    ind8_rows: Sequence[Sequence[float]],
    all_rows: Sequence[Sequence[float]],
    extra_rows_list: Sequence[Mapping[str, Sequence[float]] | None] | None = None,
) -> list[SelectivePosition]:
    """Build :class:`SelectivePosition` objects using vectorized batch vocab reductions.

    Args:
        scores_mat: Float32 logit matrix of shape ``[N, V]``.
        prefixes: Prefix token ID sequences of length ``N``.
        targets: Target token IDs of length ``N``.
        ind4_rows: Top-4 induction attention rows of length ``N``.
        ind8_rows: Top-8 induction attention rows of length ``N``.
        all_rows: All-head attention rows of length ``N``.
        extra_rows_list: Optional list of extra control row mappings of length ``N``.

    Returns:
        List of ``N`` populated :class:`SelectivePosition` objects.
    """
    n_pos = scores_mat.shape[0]
    lse_all_vec = torch.logsumexp(scores_mat, dim=-1).tolist()
    base_top_ids = scores_mat.argmax(dim=-1).tolist()
    out_scores = scores_mat.clone()
    geoms = [prefix_token_geometry(p) for p in prefixes]
    # Mask prefix token IDs in one pass so max over non-prefix tokens runs vectorized.
    for row_idx, (unique_ids, _) in enumerate(geoms):
        out_scores[row_idx, unique_ids] = float("-inf")
    max_out_vals, max_out_ids = out_scores.max(dim=-1)
    max_out_vals_list = max_out_vals.tolist()
    max_out_ids_list = max_out_ids.tolist()
    results: list[SelectivePosition] = []
    for i in range(n_pos):
        unique_ids, distances = geoms[i]
        lse_all = float(lse_all_vec[i])
        p_logits = scores_mat[i, unique_ids].tolist()
        p_probs = [math.exp(val - lse_all) for val in p_logits]
        p_in = sum(p_probs)
        lse_out = lse_all + math.log(max(1.0 - p_in, 1e-30))
        target = int(targets[i])
        target_in_idx = unique_ids.index(target) if target in unique_ids else -1
        ind4 = aggregate_attention_to_tokens(prefixes[i], ind4_rows[i], unique_ids)
        ind8 = aggregate_attention_to_tokens(prefixes[i], ind8_rows[i], unique_ids)
        all_a = aggregate_attention_to_tokens(prefixes[i], all_rows[i], unique_ids)
        weights = build_mechanism_weights(p_logits, distances, ind4, ind8, all_a)
        extra = extra_rows_list[i] if extra_rows_list is not None else None
        if extra:
            for key, row in extra.items():
                weights[key] = aggregate_attention_to_tokens(prefixes[i], row, unique_ids)
        results.append(
            SelectivePosition(
                target_id=target,
                target_in_idx=target_in_idx,
                target_logit=float(scores_mat[i, target]),
                base_top=(int(base_top_ids[i]) == target),
                max_out_logit=float(max_out_vals_list[i]),
                max_out_id=int(max_out_ids_list[i]),
                lse_all=lse_all,
                lse_out=lse_out,
                p_in=p_in,
                prefix_ids=tuple(unique_ids),
                prefix_logits=tuple(float(v) for v in p_logits),
                prefix_probs=tuple(float(v) for v in p_probs),
                weights=weights,
            )
        )
    return results


def selective_kl_position(
    scores: torch.Tensor,
    prefix: Sequence[int],
    ind_top4_row: Sequence[float],
    ind_top8_row: Sequence[float],
    all_attn_row: Sequence[float],
    extra_rows: Mapping[str, Sequence[float]] | None = None,
) -> SelectiveKlPosition:
    """Build a :class:`SelectiveKlPosition` for exact per-token KL divergence.

    Args:
        scores: 1D float32 logit tensor over the vocabulary.
        prefix: Prefix token IDs at the position.
        ind_top4_row: Top-4 induction-head mean attention over prefix keys.
        ind_top8_row: Top-8 induction-head mean attention over prefix keys.
        all_attn_row: All-head mean attention over prefix keys.
        extra_rows: Optional mapping of extra control names to attention rows.

    Returns:
        Populated :class:`SelectiveKlPosition`.
    """
    unique_ids, distances = prefix_token_geometry(prefix)
    idx_tensor = torch.tensor(unique_ids, dtype=torch.long, device=scores.device)
    lse_all = float(torch.logsumexp(scores, dim=0))
    prefix_logits_t = scores[idx_tensor]
    prefix_probs_t = torch.exp(prefix_logits_t - lse_all)
    prefix_logits = tuple(float(v) for v in prefix_logits_t.tolist())
    prefix_probs = tuple(float(v) for v in prefix_probs_t.tolist())
    ind_top4 = aggregate_attention_to_tokens(prefix, ind_top4_row, unique_ids)
    ind_top8 = aggregate_attention_to_tokens(prefix, ind_top8_row, unique_ids)
    all_attn = aggregate_attention_to_tokens(prefix, all_attn_row, unique_ids)
    weights = build_mechanism_weights(prefix_logits, distances, ind_top4, ind_top8, all_attn)
    if extra_rows:
        for key, row in extra_rows.items():
            weights[key] = aggregate_attention_to_tokens(prefix, row, unique_ids)
    return SelectiveKlPosition(
        p_in=float(sum(prefix_probs)),
        prefix_probs=prefix_probs,
        weights=weights,
    )


def score_induction_heads_batch(
    ids: torch.Tensor,
    attns: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, int]:
    """Accumulate prefix-matching induction scores for one batch of windows.

    Checks each query ``q >= 2`` matching an earlier token ``k <= q - 2``.
    Sums attention from ``q`` to ``k + 1`` across every head (Olsson et al., 2022).

    Args:
        ids: Token ID tensor of shape ``[B, T]`` on CPU.
        attns: Per-layer attention tensors of shape ``[B, H, T, T]`` on CPU.

    Returns:
        Tuple of ``(score_sums [L, H], n_repeat_positions)``.
    """
    n_layers = len(attns)
    batch_size, n_heads, seq_len, _ = attns[0].shape
    sums = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    count = 0
    ids_list = ids.tolist()
    # Identify repeating tokens per sequence and sum attention to k + 1.
    for b_idx in range(batch_size):
        seq = ids_list[b_idx]
        seen: dict[int, list[int]] = {}
        for q_pos in range(seq_len):
            tok = seq[q_pos]
            prev = seen.get(tok)
            if prev:
                # Only positions k <= q - 2 have k + 1 < q inside the causal prefix.
                targets = [k + 1 for k in prev if k + 1 < q_pos]
                if targets:
                    count += 1
                    t_idx = torch.tensor(targets, dtype=torch.long)
                    for layer in range(n_layers):
                        sums[layer] += attns[layer][b_idx, :, q_pos, t_idx].sum(dim=-1).double()
                prev.append(q_pos)
            else:
                seen[tok] = [q_pos]
    return sums, count
