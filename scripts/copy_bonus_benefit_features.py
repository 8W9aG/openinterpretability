"""Activation capture and corpus/benchmark feature collection for #16284."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from openinterpretability.capability.definitions import Question
from openinterpretability.capability.run import batches, encode
from openinterpretability.interference import keep
from scripts.copy_bonus_benefit_stats import batch_dist_features, missed_copy_labels
from scripts.copy_bonus_gate_features import (
    CORPUS_BATCH_SIZE,
    POS_START,
    POS_STRIDE,
    WINDOW_LEN,
    _forward_with_activations,
    _head_prefix_push,
    _leading_prefix_token,
)
from scripts.copy_bonus_gate_stats import LogisticGate, batch_token_stats
from scripts.copy_bonus_stats import TokenStats


def _extract_benefit_features(
    h_vecs: torch.Tensor,
    head_push: torch.Tensor,
    dist_feats: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Assemble the four benefit-gate feature matrices from per-position tensors.

    Args:
        h_vecs: Post-final-norm residual states ``[N, D_m]``.
        head_push: Per-head direct logit pushes ``[N, L * H]``.
        dist_feats: Frozen-distribution features ``[N, 5]``.

    Returns:
        Mapping of feature set name to 2D float32 tensor.
    """
    return {
        "dist_features": dist_feats,
        "hidden_probe": h_vecs,
        "head_probe": head_push,
        "combined_probe": torch.cat([h_vecs, head_push, dist_feats], dim=1),
    }


def _score_benefit_gates(
    gates: Mapping[str, LogisticGate],
    feats: Mapping[str, torch.Tensor],
) -> dict[str, list[float]]:
    """Score one batch of positions under every objective-by-feature gate.

    Args:
        gates: Mapping of ``"objective:feature"`` key to fitted :class:`LogisticGate`.
        feats: Mapping of feature set name to 2D feature tensor.

    Returns:
        Mapping of gate key to list of predicted gate probabilities.
    """
    out: dict[str, list[float]] = {}
    for key, gate in gates.items():
        _, feat_name = key.split(":", 1)
        out[key] = gate.predict_proba(feats[feat_name]).tolist()
    return out


def _pack_benefit_outputs(
    kind: str,
    items: Sequence[Question],
    per_text_stats: list[list[TokenStats] | None],
    per_text_probs: Mapping[str, list[list[float] | None]],
) -> tuple[list, list[bool], dict[str, list]]:
    """Group flat per-text stats and gate probabilities into benchmark items.

    Args:
        kind: Benchmark type, ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.
        per_text_stats: Flat list of per-text :class:`TokenStats` sequences.
        per_text_probs: Mapping of gate key to flat per-text probability lists.

    Returns:
        Tuple of ``(item_stats, copyable_flags, probs_by_gate)``.
    """
    keys = list(per_text_probs)
    if kind == "greedy":
        greedy = [st for st in per_text_stats if st is not None]
        probs_out = {k: [p for p in per_text_probs[k] if p is not None] for k in keys}
        return greedy, [st[0].y_in for st in greedy], probs_out
    choice_items, idx = [], 0
    probs_choice: dict[str, list] = {k: [] for k in keys}
    for q in items:
        n_opt = len(q.options)
        choice_items.append(([per_text_stats[idx + k] for k in range(n_opt)], q.right))
        for key in keys:
            probs_choice[key].append([per_text_probs[key][idx + k] for k in range(n_opt)])
        idx += n_opt
    return choice_items, [], probs_choice


@torch.no_grad()
def collect_corpus_split_benefit(  # pragma: no cover - full model MPS run
    runner,
    windows: Sequence[Sequence[int]],
    bonus: float,
    w_o: torch.Tensor,
    w_u: torch.Tensor,
    w_u_mean: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, list[TokenStats]]:
    """Collect feature matrices, copy/missed labels and TokenStats on corpus windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        windows: Fixed-length token windows.
        bonus: Fitted scalar copy bonus ``b_0``.
        w_o: Stacked attention output projections ``[L, H, D_h, D_m]``.
        w_u: Unembedding matrix ``[V, D_m]``.
        w_u_mean: Global mean unembedding vector ``[D_m]``.
        n_heads: Number of attention heads per layer.
        head_dim: Dimension per attention head.

    Returns:
        Tuple of ``(feature_dict, y_copy, y_missed, stats_list)``.
    """
    positions = list(range(POS_START, WINDOW_LEN - 1, POS_STRIDE))
    all_h, all_push, all_dist = [], [], []
    copy_labels: list[int] = []
    stats_out: list[TokenStats] = []
    # Process fixed-length corpus windows in zero-padding batches to keep memory bounded.
    for start in range(0, len(windows), CORPUS_BATCH_SIZE):
        batch = windows[start : start + CORPUS_BATCH_SIZE]
        ids = torch.tensor(batch, device=runner.device)
        logits, h_final, head_acts = _forward_with_activations(
            runner, ids, WINDOW_LEN, n_heads, head_dim
        )
        ids_cpu = ids.cpu()
        batch_scores = logits[:, positions, :].reshape(-1, logits.shape[-1])
        prefixes = [ids_cpu[row, : pos + 1] for row in range(len(batch)) for pos in positions]
        targets = [int(ids_cpu[row, pos + 1]) for row in range(len(batch)) for pos in positions]
        b_stats, v_stars = batch_token_stats(batch_scores, prefixes, targets)
        b_dist = batch_dist_features(batch_scores, prefixes, bonus)
        stats_out.extend(b_stats)
        copy_labels.extend(1 if st.y_in else 0 for st in b_stats)
        batch_h = h_final[:, positions, :].reshape(-1, h_final.shape[-1])
        batch_a = head_acts[:, positions, :, :, :].reshape(-1, *head_acts.shape[2:])
        all_h.append(batch_h)
        all_push.append(_head_prefix_push(batch_a, w_o, w_u[v_stars] - w_u_mean))
        all_dist.append(b_dist)
    feats = _extract_benefit_features(
        torch.cat(all_h, dim=0), torch.cat(all_push, dim=0), torch.cat(all_dist, dim=0)
    )
    return (
        feats,
        torch.tensor(copy_labels, dtype=torch.float32),
        missed_copy_labels(stats_out),
        stats_out,
    )


@torch.no_grad()
def collect_benchmark_with_benefit_gates(  # long-function: single-pass batched scoring
    runner,
    tok,
    kind: str,
    items: Sequence[Question],
    gates: Mapping[str, LogisticGate],
    bonus: float,
    w_o: torch.Tensor,
    w_u: torch.Tensor,
    w_u_mean: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> tuple[list, list[bool], dict[str, list]]:  # pragma: no cover - full model MPS run
    """Run one forward pass per benchmark to collect TokenStats and all 12 gate scores.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        tok: Matching tokenizer.
        kind: Benchmark type, ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.
        gates: Mapping of gate key to fitted :class:`LogisticGate`.
        bonus: Fitted scalar copy bonus ``b_0``.
        w_o: Stacked attention output projections ``[L, H, D_h, D_m]``.
        w_u: Unembedding matrix ``[V, D_m]``.
        w_u_mean: Global mean unembedding vector ``[D_m]``.
        n_heads: Number of attention heads per layer.
        head_dim: Dimension per attention head.

    Returns:
        Tuple of ``(item_stats, copyable_flags, probs_by_gate)``.
    """
    texts = [encode(tok, q.context, opt) for q in items for opt in q.options]
    per_text_stats: list[list[TokenStats] | None] = [None] * len(texts)
    per_text_probs: dict[str, list[list[float] | None]] = {k: [None] * len(texts) for k in gates}
    # Score all 12 gates on the fly so large hidden activation tensors are never kept in RAM.
    for group in batches(texts):
        ids = torch.tensor([texts[i][0] for i in group], device=runner.device)
        keep_last = max(texts[i][1] for i in group) + 1
        logits, h_final, head_acts = _forward_with_activations(
            runner, ids, keep_last, n_heads, head_dim
        )
        ids_cpu = ids.cpu()
        b_scores, prefixes, targets, b_h, b_a, slices = [], [], [], [], [], []
        cursor = 0
        for row, text_idx in enumerate(group):
            count, seq_len = texts[text_idx][1], ids_cpu.shape[1]
            for off in range(count):
                pos_keep = keep_last - count - 1 + off
                b_scores.append(logits[row, pos_keep])
                prefixes.append(ids_cpu[row, : seq_len - count + off])
                targets.append(int(ids_cpu[row, seq_len - count + off]))
                b_h.append(h_final[row, pos_keep])
                b_a.append(head_acts[row, pos_keep])
            slices.append((text_idx, cursor, cursor + count))
            cursor += count
        scores_mat = torch.stack(b_scores, dim=0)
        b_stats, v_stars = batch_token_stats(scores_mat, prefixes, targets)
        b_dist = batch_dist_features(scores_mat, prefixes, bonus)
        feats = _extract_benefit_features(
            torch.stack(b_h, dim=0),
            _head_prefix_push(torch.stack(b_a, dim=0), w_o, w_u[v_stars] - w_u_mean),
            b_dist,
        )
        scored = _score_benefit_gates(gates, feats)
        for text_idx, lo, hi in slices:
            per_text_stats[text_idx] = b_stats[lo:hi]
            for gkey in gates:
                per_text_probs[gkey][text_idx] = scored[gkey][lo:hi]
    return _pack_benefit_outputs(kind, items, per_text_stats, per_text_probs)


@torch.no_grad()
def collect_kl_with_benefit_gates(  # pragma: no cover - full model MPS run
    runner,
    tok,
    gates: Mapping[str, LogisticGate],
    bonus: float,
    w_o: torch.Tensor,
    w_u: torch.Tensor,
    w_u_mean: torch.Tensor,
    n_heads: int,
    head_dim: int,
    corpus: Path = Path("corpus.jsonl"),
) -> tuple[list[float], dict[str, list[float]]]:
    """Compute base prefix mass and all 12 gate scores on the two 512-token KL windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        tok: Matching tokenizer.
        gates: Mapping of gate key to fitted :class:`LogisticGate`.
        bonus: Fitted scalar copy bonus ``b_0``.
        w_o: Stacked attention output projections ``[L, H, D_h, D_m]``.
        w_u: Unembedding matrix ``[V, D_m]``.
        w_u_mean: Global mean unembedding vector ``[D_m]``.
        n_heads: Number of attention heads per layer.
        head_dim: Dimension per attention head.
        corpus: Explain corpus JSONL path.

    Returns:
        Tuple of ``(p_in_values, gate_probs_by_key)``.
    """
    ids = keep.sample_windows(tok, 1024, corpus=corpus)[0]
    seq_len = ids.shape[1]
    logits, h_final, head_acts = _forward_with_activations(
        runner, ids.to(runner.device), seq_len, n_heads, head_dim
    )
    probs = logits.softmax(-1)
    p_in_vals: list[float] = []
    b_scores, prefixes, batch_h, batch_a, batch_u = [], [], [], [], []
    # Match #16208 KL evaluation: at position col, the prefix is ids[row, :col+1].
    for row in range(ids.shape[0]):
        seen_mask = torch.zeros(probs.shape[-1], dtype=torch.bool)
        for col in range(seq_len):
            seen_mask[ids[row, col]] = True
            p_in_vals.append(float(probs[row, col, seen_mask].sum()))
            pref = ids[row, : col + 1]
            v_star = _leading_prefix_token(logits[row, col], pref)
            b_scores.append(logits[row, col])
            prefixes.append(pref)
            batch_h.append(h_final[row, col])
            batch_a.append(head_acts[row, col])
            batch_u.append(w_u[v_star] - w_u_mean)
    b_dist = batch_dist_features(torch.stack(b_scores, dim=0), prefixes, bonus)
    feats = _extract_benefit_features(
        torch.stack(batch_h, dim=0),
        _head_prefix_push(torch.stack(batch_a, dim=0), w_o, torch.stack(batch_u, dim=0)),
        b_dist,
    )
    return p_in_vals, _score_benefit_gates(gates, feats)
