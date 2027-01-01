"""Per-head attention score statistics and float32 move prediction helpers (#8707).

Pure tensor and statistical helpers for ``scripts/pythia_attention_sinks.py``. Computes
per-head QKV norms, peak score coordinates, attention-sink weights and unrotated key-bias
decompositions. Also computes rank correlations and ordinary least squares R^2.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import torch

from openinterpretability.harness.runtime.float32_floor import FLOAT32_STEP

# Peak |score| cutoff separating the giant-score heads in L3-L5 from ordinary heads.
LARGE_SCORE_THRESHOLD = 1000.0
# Softmax weight cutoff for counting a key as active in the attention weighted sum.
ACTIVE_WEIGHT_FLOOR = 0.01


def qkv_head_stats(
    weight: torch.Tensor, bias: torch.Tensor, n_heads: int, rotary_ndims: int
) -> list[dict[str, float]]:
    """Return per-head query weight norms and rotated or unrotated key bias norms.

    Args:
        weight: Fused QKV weight matrix of shape ``[3 * hidden, hidden]``.
        bias: Fused QKV bias vector of shape ``[3 * hidden]``.
        n_heads: Number of attention heads in the layer.
        rotary_ndims: Number of leading head dimensions rotated by RoPE.

    Returns:
        List of dicts with ``q_weight_norm``, ``k_bias_rot_norm`` and ``k_bias_unrot_norm``.
    """
    head_dim = bias.shape[0] // (3 * n_heads)
    w = weight.detach().double().view(n_heads, 3, head_dim, -1)
    b = bias.detach().double().view(n_heads, 3, head_dim)
    return [
        {
            "q_weight_norm": round(float(w[h, 0].norm().item()), 3),
            "k_bias_rot_norm": round(float(b[h, 1, :rotary_ndims].norm().item()), 3),
            "k_bias_unrot_norm": round(float(b[h, 1, rotary_ndims:].norm().item()), 3),
        }
        for h in range(n_heads)
    ]


def _one_head_stats(
    sc: torch.Tensor,
    masked_sc: torch.Tensor,
    w: torch.Tensor,
    mask: torch.Tensor,
    token_ids: Sequence[int],
    decode: Callable[[int], str],
    is_delim: torch.Tensor,
) -> dict:
    """Compute peak scores, row spread and sink weights for one head on one text.

    Args:
        sc: Raw float64 score matrix ``[T, T]``.
        masked_sc: Score matrix with non-causal entries set to ``-inf``.
        w: Causal softmax weights ``[T, T]``.
        mask: Boolean lower-triangular causal mask ``[T, T]``.
        token_ids: Token IDs of the text.
        decode: Callable mapping one token ID to its decoded string.
        is_delim: Boolean mask marking delimiter token positions.

    Returns:
        Dictionary of peak score values, receiving tokens and sink weights.
    """
    rows, cols = sc.shape
    qa, ka = divmod(int(sc.abs().masked_fill(~mask, -1.0).argmax().item()), cols)
    qp, kp = divmod(int(masked_sc.argmax().item()), cols)
    row_vals = sc[qa, : qa + 1]
    # Active keys carry non-negligible softmax weight and affect the attention weighted sum.
    act = sc.abs().masked_fill(~(mask & (w > ACTIVE_WEIGHT_FLOOR)), -1.0)
    qac, kac = divmod(int(act.argmax().item()), cols)
    pos0_w = float(w[1:, 0].mean().item()) if rows > 1 else 1.0
    delim_w = (
        float(w[1:, is_delim].sum(dim=-1).mean().item()) if rows > 1 and is_delim.any() else None
    )
    return {
        "max_abs": float(sc[qa, ka].abs().item()),
        "signed_at_max_abs": float(sc[qa, ka].item()),
        "q_pos": qa,
        "k_pos": ka,
        "k_tok": decode(token_ids[ka]),
        "weight_at_max_abs": float(w[qa, ka].item()),
        "max_pos": float(sc[qp, kp].item()),
        "pos_k_pos": kp,
        "pos_k_tok": decode(token_ids[kp]),
        "weight_at_max_pos": float(w[qp, kp].item()),
        "min_neg": float(sc.masked_fill(~mask, float("inf")).min().item()),
        "active_max_abs": float(sc[qac, kac].abs().item()),
        "active_signed": float(sc[qac, kac].item()),
        "active_weight": float(w[qac, kac].item()),
        "active_k_pos": kac,
        "active_k_tok": decode(token_ids[kac]),
        "peak_row_spread": float((row_vals.max() - row_vals.min()).item()),
        "pos0_mean_weight": pos0_w,
        "delim_mean_weight": delim_w,
    }


def head_scores_for_text(
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    token_ids: Sequence[int],
    decode: Callable[[int], str],
    delim_ids: set[int],
    k_bias_unrot: torch.Tensor | None = None,
    rotary_ndims: int = 0,
) -> list[dict]:
    """Return per-head peak scores, sink weights and bias offsets for one text.

    Args:
        q: Query tensor of shape ``[1, n_heads, tokens, head_dim]``.
        k: Key tensor of shape ``[1, n_heads, tokens, head_dim]``.
        scale: Attention score scale factor.
        token_ids: Token IDs of the text.
        decode: Callable mapping one token ID to its decoded string.
        delim_ids: Single-token IDs counted as delimiter tokens.
        k_bias_unrot: Optional unrotated key bias ``[n_heads, head_dim - rotary_ndims]``.
        rotary_ndims: Number of leading head dimensions rotated by RoPE.

    Returns:
        One dictionary per head with peak score coordinates, tokens and sink weights.
    """
    scores = (q.double() @ k.double().transpose(-2, -1)) * scale
    rows, cols = scores.shape[-2:]
    mask = torch.ones(rows, cols, dtype=torch.bool, device=scores.device).tril(cols - rows)
    masked = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(masked, dim=-1)
    is_delim = torch.tensor([t in delim_ids for t in token_ids], dtype=torch.bool)
    out = []
    for h in range(scores.shape[1]):
        row = _one_head_stats(
            scores[0, h], masked[0, h], weights[0, h], mask, token_ids, decode, is_delim
        )
        if k_bias_unrot is not None:
            # Subtract the query-only unrotated bias term to isolate the key-dependent score.
            kb_score = (q.double()[0, h, :, rotary_ndims:] @ k_bias_unrot[h].double()) * scale
            rem = (scores[0, h] - kb_score[:, None]).abs().masked_fill(~mask, -1.0).max()
            row["bias_offset_max"] = float(kb_score.abs().max().item())
            row["remainder_max"] = float(rem.item())
        out.append(row)
    return out


def _peak_fields(items: Sequence[dict]) -> dict:
    """Extract peak absolute, positive, negative and active score fields across texts.

    Args:
        items: Per-text dictionaries for one head.

    Returns:
        Dictionary of rounded peak score fields.
    """
    pa = max(items, key=lambda d: d["max_abs"])
    pp = max(items, key=lambda d: d["max_pos"])
    pac = max(items, key=lambda d: d["active_max_abs"])
    # Keep signed, positive and active peaks together so negative offsets stay visible.
    return {
        "max_abs": round(pa["max_abs"], 3),
        "signed_at_max_abs": round(pa["signed_at_max_abs"], 3),
        "q_pos": pa["q_pos"],
        "k_pos": pa["k_pos"],
        "k_tok": pa["k_tok"],
        "weight_at_max_abs": round(pa["weight_at_max_abs"], 4),
        "max_pos": round(pp["max_pos"], 3),
        "pos_k_pos": pp["pos_k_pos"],
        "pos_k_tok": pp["pos_k_tok"],
        "weight_at_max_pos": round(pp["weight_at_max_pos"], 4),
        "min_neg": round(min(d["min_neg"] for d in items), 3),
        "active_max_abs": round(pac["active_max_abs"], 3),
        "active_signed": round(pac["active_signed"], 3),
        "active_weight": round(pac["active_weight"], 4),
        "active_k_pos": pac["active_k_pos"],
        "active_k_tok": pac["active_k_tok"],
    }


def _sink_and_bias_fields(items: Sequence[dict]) -> dict:
    """Extract row spread, sink attention weights, top tokens and bias offsets across texts.

    Args:
        items: Per-text dictionaries for one head.

    Returns:
        Dictionary of rounded spread, sink and key-bias fields.
    """
    spreads = sorted(d["peak_row_spread"] for d in items)
    dvals = [d["delim_mean_weight"] for d in items if d["delim_mean_weight"] is not None]
    # Count receiving tokens across texts to test for fixed-token or delimiter sinks.
    abs_toks = [[t, c] for t, c in Counter(d["k_tok"] for d in items).most_common(4)]
    pos_toks = [[t, c] for t, c in Counter(d["pos_k_tok"] for d in items).most_common(4)]
    b_max = max((d.get("bias_offset_max", 0.0) for d in items), default=0.0)
    r_max = max((d.get("remainder_max", 0.0) for d in items), default=0.0)
    return {
        "peak_row_spread_median": round(spreads[len(spreads) // 2], 2),
        "peak_row_spread_max": round(spreads[-1], 2),
        "pos0_peak_count": sum(d["k_pos"] == 0 for d in items),
        "pos0_pos_peak_count": sum(d["pos_k_pos"] == 0 for d in items),
        "pos0_mean_weight": round(sum(d["pos0_mean_weight"] for d in items) / len(items), 4),
        "delim_mean_weight": round(sum(dvals) / len(dvals), 4) if dvals else None,
        "top_abs_tokens": abs_toks,
        "top_pos_tokens": pos_toks,
        "bias_offset_max": round(b_max, 3),
        "remainder_max": round(r_max, 3),
    }


def aggregate_head_rows(
    per_text_stats: Sequence[Sequence[dict]],
    layer: int,
    qkv_stats: Sequence[dict[str, float]],
    probe_stats: Sequence[dict],
) -> list[dict]:
    """Summarize per-text head statistics into one output row per head for a layer.

    Args:
        per_text_stats: Per-head dictionaries for each text in the layer.
        layer: Layer index.
        qkv_stats: Output of :func:`qkv_head_stats` for this layer.
        probe_stats: Output of :func:`head_scores_for_text` on ``PROBE_TEXT``.

    Returns:
        One ``kind="head"`` summary dictionary per head.
    """
    rows = []
    for h, qkv in enumerate(qkv_stats):
        items = [t[h] for t in per_text_stats]
        probe = probe_stats[h]
        rows.append(
            {
                "kind": "head",
                "layer": layer,
                "head": h,
                **_peak_fields(items),
                **_sink_and_bias_fields(items),
                **qkv,
                "probe_max_abs": round(probe["max_abs"], 3),
                "probe_signed": round(probe["signed_at_max_abs"], 3),
            }
        )
    return rows


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return Pearson correlation between ``xs`` and ``ys``, or 0.0 when constant.

    Args:
        xs: First sequence of values.
        ys: Second sequence of values of the same length.

    Returns:
        Pearson correlation coefficient in ``[-1, 1]``.
    """
    if len(xs) < 2:
        return 0.0
    x = torch.tensor(xs, dtype=torch.float64)
    y = torch.tensor(ys, dtype=torch.float64)
    x, y = x - x.mean(), y - y.mean()
    denom = float((x.norm() * y.norm()).item())
    return float(((x @ y) / denom).item()) if denom > 0.0 else 0.0


def _ranks(values: Sequence[float]) -> list[float]:
    """Return 0-based average ranks to break ties cleanly in Spearman correlation.

    Args:
        values: Numeric sequence to rank.

    Returns:
        List of average ranks.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return Spearman rank correlation between ``xs`` and ``ys``.

    Args:
        xs: First sequence of values.
        ys: Second sequence of values of the same length.

    Returns:
        Spearman rank correlation coefficient in ``[-1, 1]``.
    """
    return pearson_r(_ranks(xs), _ranks(ys))


def ols_r2(features: Sequence[Sequence[float]], target: Sequence[float]) -> dict[str, float]:
    """Return in-sample and leave-one-out R^2 for ordinary least squares with intercept.

    Args:
        features: Feature matrix of shape ``[n_samples, n_features]``.
        target: Target values of length ``n_samples``.

    Returns:
        Dictionary with ``r2`` and ``loo_r2``.
    """
    n = len(target)
    y = torch.tensor(target, dtype=torch.float64)
    ss_tot = float(((y - y.mean()) ** 2).sum().item()) if n >= 3 else 0.0
    if ss_tot == 0.0:
        return {"r2": 0.0, "loo_r2": 0.0}
    x = torch.cat(
        [torch.ones(n, 1, dtype=torch.float64), torch.tensor(features, dtype=torch.float64)],
        dim=1,
    )
    beta = torch.linalg.lstsq(x, y).solution
    r2 = 1.0 - float(((y - x @ beta) ** 2).sum().item()) / ss_tot
    # Leave-one-out R^2 guards against overfitting when fitting all 8 heads on 60 texts.
    idx = torch.arange(n)
    preds = torch.stack(
        [x[i] @ torch.linalg.lstsq(x[idx != i], y[idx != i]).solution for i in range(n)]
    )
    loo_r2 = 1.0 - float(((y - preds) ** 2).sum().item()) / ss_tot
    return {"r2": round(r2, 4), "loo_r2": round(loo_r2, 4)}


def summarize_prediction(
    per_text_head_max: torch.Tensor,
    per_text_moves: torch.Tensor,
    src_layer: int,
    dst_layer: int,
) -> dict:
    """Compare layer-max and per-head score maxima as predictors of next-MLP float32 move.

    Args:
        per_text_head_max: Tensor of shape ``[n_texts, n_layers, n_heads]``.
        per_text_moves: Tensor of shape ``[n_texts, n_layers]`` of MLP float32 moves.
        src_layer: Attention layer providing scores.
        dst_layer: Downstream MLP layer whose float32 move is predicted.

    Returns:
        One ``kind="prediction"`` dictionary with correlations, R^2 and ULP ratios.
    """
    y = per_text_moves[:, dst_layer].double().tolist()
    hmat = per_text_head_max[:, src_layer, :].double()
    lmax = hmat.max(dim=-1).values.tolist()
    seen = per_text_head_max[:, :dst_layer, :].reshape(len(y), -1).max(dim=-1).values.tolist()
    all_fit = ols_r2(hmat.tolist(), y)
    heads_out = [
        {
            "head": h,
            "r": round(pearson_r(col := hmat[:, h].tolist(), y), 4),
            "rho": round(spearman_rho(col, y), 4),
            **ols_r2([[v] for v in col], y),
            "max_abs": round(max(col), 3),
            "median_abs": round(float(hmat[:, h].median().item()), 3),
        }
        for h in range(hmat.shape[1])
    ]
    large = [r["head"] for r in heads_out if r["max_abs"] >= LARGE_SCORE_THRESHOLD]
    # Only fit a separate subset model when some heads fall below the giant-score cutoff.
    large_fit = ols_r2(hmat[:, large].tolist(), y) if 0 < len(large) < hmat.shape[1] else all_fit
    ratios = [m / (s * FLOAT32_STEP) for m, s in zip(y, lmax, strict=True) if s > 0]
    return {
        "kind": "prediction",
        "src_layer": src_layer,
        "dst_layer": dst_layer,
        "layer_max": {
            "r": round(pearson_r(lmax, y), 4),
            "rho": round(spearman_rho(lmax, y), 4),
            **ols_r2([[v] for v in lmax], y),
            "max_ratio_over_ulp": round(max(ratios, default=0.0), 3),
        },
        "seen_max": {"r": round(pearson_r(seen, y), 4), "rho": round(spearman_rho(seen, y), 4)},
        "all_heads_ols": all_fit,
        "large_heads_ols": {"heads": large, **large_fit},
        "per_head": heads_out,
    }
