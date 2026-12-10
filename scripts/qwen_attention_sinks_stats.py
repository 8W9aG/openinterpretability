"""Bias decomposition of attention scores under full RoPE, for Qwen2.5 (#9648).

Pure tensor helpers for ``scripts/qwen_attention_sinks.py``. Qwen2.5 rotates every head
dimension, so Pythia's unrotated key-bias offset has no direct analogue. These helpers
split each score into four parts: query bias with key bias, query bias with key input,
query input with key bias, and query input with key input. Each part keeps its rotation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

# The four parts of a score. The first name is the query side, the second the key side.
TERMS = ("bias_bias", "bias_input", "input_bias", "input_input")


def expand_kv(k: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Repeat key heads so that query head ``h`` gets key head ``h // (n_heads / n_kv)``.

    This is the head order of ``transformers``' ``repeat_kv`` and of SDPA's ``enable_gqa``.

    Args:
        k: Key tensor ``[..., n_kv, T, d]``.
        n_heads: Number of query heads, a multiple of ``n_kv``.

    Returns:
        Key tensor ``[..., n_heads, T, d]``.
    """
    n_kv = k.shape[-3]
    if n_heads % n_kv:
        raise ValueError(f"{n_heads} query heads is not a multiple of {n_kv} key heads")
    return k.repeat_interleave(n_heads // n_kv, dim=-3)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE in the ``rotate_half`` layout of ``transformers``' Llama and Qwen2.

    Args:
        x: Tensor ``[..., T, d]``.
        cos: Cosines ``[T, d]``.
        sin: Sines ``[T, d]``.

    Returns:
        The rotated tensor, the same shape as ``x``.
    """
    half = x.shape[-1] // 2
    rotated_half = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated_half * sin


def score_terms(
    q_input: torch.Tensor,
    q_bias: torch.Tensor,
    k_input: torch.Tensor,
    k_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float,
) -> dict[str, torch.Tensor]:
    """Split the scaled scores ``R_i(W_q x_i + b_q) · R_j(W_k x_j + b_k)`` into 4 parts.

    RoPE is linear, so the four parts add up to the score exactly.

    Args:
        q_input: ``W_q x`` without its bias, ``[H, T, d]``.
        q_bias: Query bias, ``[H, d]``.
        k_input: ``W_k x`` without its bias, with key heads expanded, ``[H, T, d]``.
        k_bias: Key bias with key heads expanded, ``[H, d]``.
        cos: RoPE cosines ``[T, d]``.
        sin: RoPE sines ``[T, d]``.
        scale: Score scale factor.

    Returns:
        One ``[H, T, T]`` float64 tensor for each name in :data:`TERMS`.
    """
    t = q_input.shape[-2]
    qi = rotate(q_input.double(), cos.double(), sin.double())
    ki = rotate(k_input.double(), cos.double(), sin.double())
    qb = rotate(q_bias.double()[:, None, :].expand(-1, t, -1), cos.double(), sin.double())
    kb = rotate(k_bias.double()[:, None, :].expand(-1, t, -1), cos.double(), sin.double())
    sides = {"bias": qb, "input": qi}, {"bias": kb, "input": ki}
    out = {}
    for name in TERMS:
        q_side, k_side = name.split("_")
        out[name] = (sides[0][q_side] @ sides[1][k_side].transpose(-2, -1)) * scale
    return out


def bias_fields(
    terms: dict[str, torch.Tensor], head_rows: Sequence[dict], mask: torch.Tensor
) -> None:
    """Add each head's score parts at its peak and its key-bias offset to ``head_rows``.

    The key-bias offset is ``q · R_j b_k``, the sum of ``bias_bias`` and ``input_bias``.
    It is the full-RoPE form of Pythia's ``bias_offset_max``. Its spread along the peak
    row shows whether it is one constant for every key, as in Pythia, or not.

    Args:
        terms: Output of :func:`score_terms`.
        head_rows: One dict per head from ``head_scores_for_text``, changed in place.
        mask: Boolean causal mask ``[T, T]``.
    """
    offset = terms["bias_bias"] + terms["input_bias"]
    total = sum(terms.values())
    for h, row in enumerate(head_rows):
        qa, ka = row["q_pos"], row["k_pos"]
        off_row = offset[h, qa, : qa + 1]
        rem = (total[h] - offset[h]).abs().masked_fill(~mask, -1.0).max()
        row.update({f"{n}_at_peak": float(terms[n][h, qa, ka].item()) for n in TERMS})
        row["bias_offset_max"] = float(offset[h].abs().masked_fill(~mask, -1.0).max().item())
        row["remainder_max"] = float(rem.item())
        row["offset_row_spread"] = float((off_row.max() - off_row.min()).item())
        row["self_peak"] = qa == ka


def aggregate_bias_fields(per_text: Sequence[dict]) -> dict:
    """Summarize one head's score parts across texts.

    The parts come from the text with the largest peak ``|score|``.

    Args:
        per_text: One dict per text for one head, after :func:`bias_fields`.

    Returns:
        Rounded score parts at the peak, the self-key peak count and the median offset
        spread along the peak row.
    """
    peak = max(per_text, key=lambda d: d["max_abs"])
    spreads = sorted(d["offset_row_spread"] for d in per_text)
    return {
        **{f"{n}_at_peak": round(peak[f"{n}_at_peak"], 3) for n in TERMS},
        "offset_row_spread_at_peak": round(peak["offset_row_spread"], 3),
        "offset_row_spread_median": round(spreads[len(spreads) // 2], 3),
        "self_peak_count": sum(d["self_peak"] for d in per_text),
    }


def key_bias_spectrum(
    k_bias: torch.Tensor, inv_freq: torch.Tensor, n_kv: int, tokens: int, max_angle: float
) -> list[dict]:
    """Return how much of each key head's bias RoPE leaves almost unrotated.

    RoPE turns pair ``p`` (dimensions ``p`` and ``p + d/2``) by ``distance × inv_freq[p]``.
    A pair that turns by less than ``max_angle`` over ``tokens`` positions acts as an
    unrotated dimension, as Pythia's last 48 dimensions do.

    Args:
        k_bias: ``k_proj.bias``, ``[n_kv * d]``.
        inv_freq: RoPE inverse frequencies, ``[d / 2]``.
        n_kv: Number of key/value heads.
        tokens: The longest distance to consider, in tokens.
        max_angle: The largest turn, in radians, of a pair counted as unrotated.

    Returns:
        One dict per key head: the bias norm, the share of its squared norm in the slow
        pairs, and the slowest pair's share.
    """
    b = k_bias.detach().double().view(n_kv, 2, -1)
    energy = (b**2).sum(dim=1)
    slow = inv_freq.double() * tokens < max_angle
    return [
        {
            "kv_head": h,
            "k_bias_norm": round(float(b[h].norm().item()), 3),
            "slow_pairs": int(slow.sum().item()),
            "slow_share": round(float((energy[h, slow].sum() / energy[h].sum()).item()), 5),
            "slowest_pair_share": round(float((energy[h, -1] / energy[h].sum()).item()), 5),
        }
        for h in range(n_kv)
    ]


def weight_stats(
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    n_heads: int,
    n_kv: int,
) -> list[dict[str, float]]:
    """Return each query head's weight and bias norms, with its key head's norms.

    Args:
        q_weight: ``q_proj.weight``, ``[n_heads * d, hidden]``.
        q_bias: ``q_proj.bias``, ``[n_heads * d]``.
        k_weight: ``k_proj.weight``, ``[n_kv * d, hidden]``.
        k_bias: ``k_proj.bias``, ``[n_kv * d]``.
        n_heads: Number of query heads.
        n_kv: Number of key/value heads.

    Returns:
        One dict per query head. ``bias_dot`` is ``b_q · b_k``, the unscaled score part
        at relative distance 0, where RoPE leaves the vectors unchanged.
    """
    d = q_bias.shape[0] // n_heads
    wq = q_weight.detach().double().view(n_heads, d, -1)
    bq = q_bias.detach().double().view(n_heads, d)
    wk = expand_kv(k_weight.detach().double().view(n_kv, d, -1), n_heads)
    bk = expand_kv(k_bias.detach().double().view(n_kv, 1, d), n_heads)[:, 0]
    return [
        {
            "kv_head": h // (n_heads // n_kv),
            "q_weight_norm": round(float(wq[h].norm().item()), 3),
            "q_bias_norm": round(float(bq[h].norm().item()), 3),
            "k_weight_norm": round(float(wk[h].norm().item()), 3),
            "k_bias_norm": round(float(bk[h].norm().item()), 3),
            "bias_dot": round(float((bq[h] @ bk[h]).item()), 3),
        }
        for h in range(n_heads)
    ]
