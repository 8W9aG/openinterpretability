"""Helpers, prompt batteries, weight stats, and statistics for reasoning-core study (#15322)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from reasoning_core_prompts import FACTUAL_PROMPTS, REASONING_PROMPTS  # noqa: F401

SEED = 15322

ENCYCLOPEDIC_COARSE = frozenset({"concept", "topic", "token", "subword", "chunk", "register"})
REASONING_CORE_COARSE = frozenset(
    {"syntax", "format", "position", "reference", "prediction", "nonselective"}
)

STUDIED_MODELS = (
    "EleutherAI/pythia-70m",
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
)

CIRCUIT_MODELS = (
    "EleutherAI/pythia-70m",
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
)

ABLATION_MODELS = (
    "EleutherAI/pythia-70m",
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
)


def map_functional_family(coarse: str, fine: str = "", *, chunk_slot_as_core: bool = False) -> str:
    """Map a codebook v0.1 category to ``encyclopedic``, ``reasoning_core``, or ``other``.

    Args:
        coarse: Coarse codebook category (e.g., ``"concept"``, ``"syntax"``).
        fine: Fine codebook category (e.g., ``"chunk.slot"``).
        chunk_slot_as_core: When True, place ``chunk.slot`` in ``reasoning_core`` as a
            sensitivity check.

    Returns:
        One of ``"encyclopedic"``, ``"reasoning_core"``, or ``"other"``.
    """
    if chunk_slot_as_core and fine == "chunk.slot":
        return "reasoning_core"
    if coarse in ENCYCLOPEDIC_COARSE:
        return "encyclopedic"
    if coarse in REASONING_CORE_COARSE:
        return "reasoning_core"
    return "other"


def load_coded_verified_neurons(  # long-function: deduplicates coded verified records
    wiki_dir: Path, codebook_jsonl: Path
) -> dict[str, list[dict[str, Any]]]:
    """Load unique VERIFIED MLP neuron poles present in ``codes-v0.1.jsonl``.

    When multiple VERIFIED records exist for the same ``(model, layer, neuron, pole)``,
    the latest record by filename timestamp is kept.

    Args:
        wiki_dir: Path to ``wiki/`` directory.
        codebook_jsonl: Path to ``docs/codebook/codes-v0.1.jsonl``.

    Returns:
        Mapping ``model_name -> list of unit dicts``.
    """
    exp_dir = wiki_dir / "experiments"
    codes: dict[str, dict[str, Any]] = {}
    for line in codebook_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        codes[row["id"]] = row

    # Keep only the latest VERIFIED record per unique (model, layer, neuron, pole).
    latest: dict[tuple[str, int, int, str], tuple[str, dict[str, Any]]] = {}
    for rel, crow in codes.items():
        if "/N" not in rel:
            continue
        path = exp_dir / rel
        if not path.exists():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        verdict = rec.get("verdict")
        status = verdict.get("status") if isinstance(verdict, dict) else verdict
        if status != "VERIFIED":
            continue
        parts = rel.split("/")
        model_slug, layer_str, unit_str, fname = parts[0], parts[1], parts[2], parts[3]
        model = model_slug.replace("--", "/")
        layer = int(layer_str[1:])
        neuron_part, pole = unit_str[1:].split("-", 1)
        neuron = int(neuron_part)
        key = (model, layer, neuron, pole)
        if key not in latest or fname > latest[key][0]:
            latest[key] = (
                fname,
                {
                    "id": rel,
                    "model": model,
                    "layer": layer,
                    "neuron": neuron,
                    "pole": pole,
                    "coarse": crow["coarse"],
                    "fine": crow["fine"],
                    "family": map_functional_family(crow["coarse"], crow["fine"]),
                    "family_slot_core": map_functional_family(
                        crow["coarse"], crow["fine"], chunk_slot_as_core=True
                    ),
                },
            )

    by_model: dict[str, list[dict[str, Any]]] = {}
    for (_m, _l, _n, _p), (_fname, item) in sorted(latest.items()):
        by_model.setdefault(item["model"], []).append(item)
    return by_model


def compute_layer_weight_stats(  # long-function: computes four per-layer weight stats
    runner,
    *,
    chunk_size: int = 512,
    only_indices: dict[int, list[int]] | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute ``neuron-family-triage`` weight statistics for MLP layers.

    When ``only_indices`` is given, ``vocab_kurtosis`` and ``vocab_skew`` are computed
    only for those neuron indices (others are NaN), saving >99% of matmul work.

    Args:
        runner: Active ``NeuronHookRunner``.
        chunk_size: Neurons per vocabulary projection batch (avoids multi-GB peaks).
        only_indices: Optional ``{layer: [neuron_idx, ...]}`` to restrict vocab projections.

    Returns:
        Mapping ``layer -> {out_norm, vocab_kurtosis, vocab_skew, unembed_span_share}``.
    """
    with torch.no_grad():
        w_u = runner.model.get_output_embeddings().weight.detach().float().cpu()
        norm_mod = runner.final_norm()
        if hasattr(norm_mod, "weight") and norm_mod.weight is not None:
            gain = norm_mod.weight.detach().float().cpu()
        else:
            gain = torch.ones(w_u.shape[1])
        is_layernorm = hasattr(norm_mod, "bias") and norm_mod.bias is not None
        w_u_eff = (w_u - w_u.mean(0)) * gain if is_layernorm else w_u * gain
        # Right singular vectors of effective unembedding through Gram matrix on CPU
        gram = w_u_eff.T @ w_u_eff
        _, eigvecs = torch.linalg.eigh(gram)
        vh = eigvecs.flip(dims=[1]).T  # descending singular values, [d_model, d_model]
        rank = max(1, int(0.9 * vh.shape[0]))
        top_vh = vh[:rank]  # [rank, d_model]
        w_u_t = w_u_eff.T  # [d_model, vocab]

        out: dict[int, dict[str, np.ndarray]] = {}
        for layer in range(runner.n_layers):
            proj = runner.down_proj(layer).weight.detach().float().cpu()
            # Linear: [d_model, d_mlp] -> transpose to [d_mlp, d_model]; Conv1D: [d_mlp, d_model]
            w_out = proj.T if hasattr(runner.down_proj(layer), "in_features") else proj
            w_out_eff = w_out - w_out.mean(1, keepdim=True) if is_layernorm else w_out
            norms = w_out_eff.norm(dim=1).clamp_min(1e-12)
            in_span = (w_out_eff @ top_vh.T).norm(dim=1) / norms

            d_mlp = w_out_eff.shape[0]
            kurt = torch.full((d_mlp,), float("nan"), dtype=torch.float32)
            skew = torch.full((d_mlp,), float("nan"), dtype=torch.float32)
            if only_indices is None:
                idx_list = list(range(d_mlp))
            else:
                idx_list = sorted(set(only_indices.get(layer, ())))
            for start in range(0, len(idx_list), chunk_size):
                sub = idx_list[start : start + chunk_size]
                logits = w_out_eff[sub] @ w_u_t
                mean = logits.mean(1, keepdim=True)
                std = logits.std(1, keepdim=True).clamp_min(1e-12)
                z = (logits - mean) / std
                kurt[sub] = (z**4).mean(1)
                skew[sub] = (z**3).mean(1)
            out[layer] = {
                "out_norm": norms.numpy(),
                "vocab_kurtosis": kurt.numpy(),
                "vocab_skew": skew.numpy(),
                "unembed_span_share": in_span.numpy(),
            }
    return out


def match_by_norm(
    source_units: list[dict[str, Any]], target_units: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pair units 1-to-1 by nearest ``out_norm`` so count and output norm match.

    Args:
        source_units: Smaller (or equal) group of units, each with ``out_norm``.
        target_units: Larger (or equal) pool of units, each with ``out_norm``.

    Returns:
        ``(matched_source, matched_target)`` of equal length ``min(len(source), len(target))``.
    """
    if len(source_units) > len(target_units):
        b, a = match_by_norm(target_units, source_units)
        return a, b
    remaining = list(target_units)
    matched_src: list[dict[str, Any]] = []
    matched_tgt: list[dict[str, Any]] = []
    for unit in sorted(source_units, key=lambda u: u["out_norm"]):
        best_idx = min(
            range(len(remaining)),
            key=lambda i: abs(remaining[i]["out_norm"] - unit["out_norm"]),
        )
        matched_src.append(unit)
        matched_tgt.append(remaining.pop(best_idx))
    return matched_src, matched_tgt


def accumulation_curve(
    prompt_sets: list[set[tuple[int, int, str]]],
    *,
    permutations: int = 200,
    seed: int = SEED,
) -> list[float]:
    """Mean cumulative unique component count across random prompt orderings.

    Args:
        prompt_sets: One set of top-k components per prompt.
        permutations: Number of random orderings to average over.
        seed: Random seed.

    Returns:
        List of length ``len(prompt_sets)`` giving mean unique count after 1..N prompts.
    """
    n = len(prompt_sets)
    if n == 0:
        return []
    rng = random.Random(seed)
    totals = np.zeros(n, dtype=np.float64)
    indices = list(range(n))
    for _ in range(permutations):
        rng.shuffle(indices)
        seen: set[tuple[int, int, str]] = set()
        for step, idx in enumerate(indices):
            seen |= prompt_sets[idx]
            totals[step] += len(seen)
    return (totals / permutations).tolist()


def pairwise_jaccard(sets_a: list[set], sets_b: list[set] | None = None) -> list[float]:
    """Pairwise Jaccard overlaps within ``sets_a``, or between ``sets_a`` and ``sets_b``.

    Args:
        sets_a: First list of component sets.
        sets_b: Optional second list of component sets for cross-battery overlap.
    """
    out: list[float] = []
    if sets_b is None:
        for i in range(len(sets_a)):
            for j in range(i + 1, len(sets_a)):
                union = len(sets_a[i] | sets_a[j])
                out.append(len(sets_a[i] & sets_a[j]) / union if union else 0.0)
    else:
        for sa in sets_a:
            for sb in sets_b:
                union = len(sa | sb)
                out.append(len(sa & sb) / union if union else 0.0)
    return out


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC AUC with tie averaging.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_score: Continuous predicted scores.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def mann_whitney_u_pvalue(a: list[float], b: list[float]) -> float:
    """Two-sided Mann-Whitney U p-value using normal approximation with tie correction.

    Args:
        a: First sample of observations.
        b: Second sample of observations.
    """
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    na, nb = len(xa), len(xb)
    if na == 0 or nb == 0:
        return 1.0
    pooled = np.concatenate([xa, xb])
    # Compute average midranks and the standard tie-correction variance term.
    order = np.argsort(pooled)
    ranks = np.empty(len(pooled), dtype=np.float64)
    tie_term = 0.0
    i = 0
    n = len(pooled)
    while i < n:
        j = i
        while j + 1 < n and pooled[order[j + 1]] == pooled[order[i]]:
            j += 1
        t = j - i + 1
        tie_term += t * t * t - t
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u1 = float(ranks[:na].sum()) - na * (na + 1) / 2.0
    mean_u = na * nb / 2.0
    var_u = (na * nb / 12.0) * ((n + 1.0) - tie_term / max(1.0, n * (n - 1.0)))
    if var_u <= 0:
        return 1.0
    z = abs(u1 - mean_u) / math.sqrt(var_u)
    return float(math.erfc(z / math.sqrt(2.0)))


def fisher_exact_pvalue(a: int, b: int, c: int, d: int) -> float:
    """Two-sided exact Fisher test p-value for a 2x2 table ``[[a, b], [c, d]]``.

    Args:
        a: Top-left count.
        b: Top-right count.
        c: Bottom-left count.
        d: Bottom-right count.
    """
    row1, row2 = a + b, c + d
    col1, total = a + c, a + b + c + d
    if total == 0:
        return 1.0

    def _prob(x: int) -> float:
        """Hypergeometric probability of top-left cell count ``x``.

        Args:
            x: Candidate top-left cell count.
        """
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(total, col1)

    p_obs = _prob(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    p_sum = sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs + 1e-12)
    return min(1.0, p_sum)


def _fit_logistic(
    x_tr: np.ndarray, y_tr: np.ndarray, l2: float = 1.0, max_iter: int = 50
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic regression through IRLS on standardized features.

    Args:
        x_tr: Training feature matrix of shape ``[n, d]``.
        y_tr: Binary training labels of shape ``[n]``.
        l2: L2 regularization strength on non-intercept weights.
        max_iter: Maximum Newton-IRLS iterations.
    """
    mean = x_tr.mean(axis=0)
    std = np.where(x_tr.std(axis=0) > 1e-12, x_tr.std(axis=0), 1.0)
    xs = (x_tr - mean) / std
    xa = np.hstack([np.ones((len(xs), 1)), xs])
    w = np.zeros(xa.shape[1], dtype=np.float64)
    reg = np.eye(xa.shape[1], dtype=np.float64) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(xa @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = xa.T @ (p - y_tr) + reg @ w
        weights = np.clip(p * (1.0 - p), 1e-6, None)
        hess = (xa.T * weights) @ xa + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return w, mean, std


def _predict_logistic(
    x: np.ndarray, w: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Predict positive-class probabilities from a fitted logistic model.

    Args:
        x: Feature matrix of shape ``[n, d]``.
        w: Fitted weight vector including intercept.
        mean: Per-feature training mean.
        std: Per-feature training standard deviation.
    """
    xs = (x - mean) / std
    xa = np.hstack([np.ones((len(xs), 1)), xs])
    return 1.0 / (1.0 + np.exp(-np.clip(xa @ w, -30.0, 30.0)))


def _stratified_kfold_indices(
    y: np.ndarray, n_splits: int = 5, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return stratified ``(train_idx, test_idx)`` splits for binary labels.

    Args:
        y: Binary label array.
        n_splits: Number of cross-validation folds.
        seed: Random seed for shuffling within classes.
    """
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in (0, 1):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        for i, val in enumerate(idx):
            folds[i % n_splits].append(int(val))
    splits = []
    all_idx = set(range(len(y)))
    for f in folds:
        te = np.array(sorted(f), dtype=np.int64)
        tr = np.array(sorted(all_idx - set(f)), dtype=np.int64)
        splits.append((tr, te))
    return splits


def permutation_diff_pvalue(
    vals_a: list[float], vals_b: list[float], *, n_perm: int = 1000, seed: int = SEED
) -> float:
    """Two-sided permutation p-value for difference in means ``mean(vals_a) - mean(vals_b)``.

    Args:
        vals_a: First sample of values.
        vals_b: Second sample of values.
        n_perm: Number of random permutations.
        seed: Random seed.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    obs = abs(float(a.mean() - b.mean()))
    pooled = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(float(pooled[:na].mean() - pooled[na:].mean())) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)
