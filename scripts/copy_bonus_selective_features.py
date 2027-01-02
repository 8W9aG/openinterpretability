"""Attention capture and feature collection for token-selective copy bonuses (#16413)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import torch

from openinterpretability.capability.definitions import Question
from openinterpretability.capability.run import batches, encode
from openinterpretability.interference import keep
from scripts.copy_bonus_gate_features import (
    CORPUS_BATCH_SIZE,
    POS_START,
    POS_STRIDE,
    WINDOW_LEN,
)
from scripts.copy_bonus_gate_stats import LogisticGate, batch_token_stats
from scripts.copy_bonus_nonlinear_stats import batch_scope_features
from scripts.copy_bonus_selective_stats import (
    RANDOM_HEAD_DRAWS,
    RANDOM_HEAD_K,
    SELECTIVE_SEED,
    SelectiveKlPosition,
    SelectivePosition,
    batch_selective_positions,
    score_induction_heads_batch,
    selective_kl_position,
)
from scripts.copy_bonus_stats import TokenStats

HeadSpec = tuple[int, int]


def draw_random_head_sets(
    n_layers: int,
    n_heads: int,
    k: int = RANDOM_HEAD_K,
    draws: int = RANDOM_HEAD_DRAWS,
    seed: int = SELECTIVE_SEED,
) -> list[list[HeadSpec]]:
    """Sample deterministic random head sets for the attention-head null control.

    Args:
        n_layers: Number of transformer layers.
        n_heads: Number of attention heads per layer.
        k: Number of heads per random draw.
        draws: Number of independent draws.
        seed: Deterministic RNG seed.

    Returns:
        List of ``draws`` lists, each containing ``k`` ``(layer, head)`` tuples.
    """
    pool = [(layer, head) for layer in range(n_layers) for head in range(n_heads)]
    rng = random.Random(seed)
    return [rng.sample(pool, k) for _ in range(draws)]


def average_head_attention(
    attns: Sequence[torch.Tensor],
    batch_idx: int,
    query_pos: int,
    key_len: int,
    heads: Sequence[HeadSpec],
) -> list[float]:
    """Average one query row's attention weights over a set of ``(layer, head)`` pairs.

    Args:
        attns: Per-layer CPU attention tensors of shape ``[B, H, T, T]``.
        batch_idx: Sample index inside the batch.
        query_pos: Query token position.
        key_len: Number of prefix key positions ``0..key_len-1``.
        heads: Non-empty sequence of ``(layer, head)`` pairs.

    Returns:
        List of length ``key_len`` holding mean attention weights.
    """
    acc = torch.zeros(key_len, dtype=torch.float32)
    for layer, head in heads:
        acc += attns[layer][batch_idx, head, query_pos, :key_len]
    acc /= float(len(heads))
    return acc.tolist()


def average_all_head_attention(
    attns: Sequence[torch.Tensor],
    batch_idx: int,
    query_pos: int,
    key_len: int,
) -> list[float]:
    """Average one query row's attention weights over every layer and head.

    Args:
        attns: Per-layer CPU attention tensors of shape ``[B, H, T, T]``.
        batch_idx: Sample index inside the batch.
        query_pos: Query token position.
        key_len: Number of prefix key positions ``0..key_len-1``.

    Returns:
        List of length ``key_len`` holding global mean attention weights.
    """
    acc = torch.zeros(key_len, dtype=torch.float32)
    for layer_attn in attns:
        acc += layer_attn[batch_idx, :, query_pos, :key_len].mean(dim=0)
    acc /= float(len(attns))
    return acc.tolist()


def rank_induction_heads(
    score_matrix: torch.Tensor,
) -> list[dict[str, float | int]]:
    """Rank every ``(layer, head)`` by descending corpus-train induction score.

    Args:
        score_matrix: Float tensor of shape ``[L, H]`` with mean induction scores.

    Returns:
        Sorted list of dictionaries with ``layer``, ``head``, and ``score``.
    """
    n_layers, n_heads = score_matrix.shape
    rows = [
        {"layer": layer, "head": head, "score": float(score_matrix[layer, head])}
        for layer in range(n_layers)
        for head in range(n_heads)
    ]
    rows.sort(key=lambda r: (-r["score"], r["layer"], r["head"]))
    return rows


@torch.no_grad()
def _forward_with_attentions(  # pragma: no cover - full model MPS run
    runner,
    ids: torch.Tensor,
    keep_last: int | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run one forward pass and return CPU float32 logits and per-layer attentions.

    Args:
        runner: Loaded :class:`NeuronHookRunner` with ``attn_implementation="eager"``.
        ids: Token IDs of shape ``[B, T]`` on ``runner.device``.
        keep_last: Optional number of trailing query positions to keep.

    Returns:
        Tuple of ``(logits [B, keep, V], attns tuple of L tensors [B, H, keep, T])``.
    """
    kwargs: dict[str, object] = {"input_ids": ids, "use_cache": False, "output_attentions": True}
    if keep_last is not None:
        kwargs["logits_to_keep"] = keep_last
    out = runner.model(**kwargs)
    logits = out.logits.detach().float().cpu()
    if keep_last is not None:
        attns = tuple(a[:, :, -keep_last:, :].detach().float().cpu() for a in out.attentions)
    else:
        attns = tuple(a.detach().float().cpu() for a in out.attentions)
    return logits, attns


@torch.no_grad()
def discover_induction_heads(  # pragma: no cover - full model MPS run
    runner,
    train_windows: Sequence[Sequence[int]],
) -> tuple[list[dict[str, float | int]], int]:
    """Score every attention head on corpus-train repeating-prefix positions.

    Args:
        runner: Loaded :class:`NeuronHookRunner` with eager attention.
        train_windows: Fixed-length corpus-train token windows.

    Returns:
        Tuple of ``(ranked_head_rows, total_repeat_positions)``.
    """
    total_sums: torch.Tensor | None = None
    total_count = 0
    for start in range(0, len(train_windows), CORPUS_BATCH_SIZE):
        batch = train_windows[start : start + CORPUS_BATCH_SIZE]
        ids_cpu = torch.tensor(batch, dtype=torch.long)
        _, attns = _forward_with_attentions(runner, ids_cpu.to(runner.device))
        sums, count = score_induction_heads_batch(ids_cpu, attns)
        total_sums = sums if total_sums is None else (total_sums + sums)
        total_count += count
    if total_sums is None or total_count == 0:
        raise RuntimeError("No repeating tokens found in corpus windows.")
    mean_scores = total_sums / float(total_count)
    return rank_induction_heads(mean_scores), total_count


@torch.no_grad()
def collect_corpus_split_selective(  # long-function: batched corpus feature and attention capture
    runner,
    windows: Sequence[Sequence[int]],
    bonus: float,
    ind_top4: Sequence[HeadSpec],
    ind_top8: Sequence[HeadSpec],
    collect_selective: bool = True,
) -> tuple[torch.Tensor, list[TokenStats], list[SelectivePosition]]:  # pragma: no cover
    """Collect ``dist_scope`` features, base TokenStats, and SelectivePositions on corpus.

    Args:
        runner: Loaded :class:`NeuronHookRunner` with eager attention.
        windows: Fixed-length token windows.
        bonus: Fitted scalar copy bonus ``b_0``.
        ind_top4: Top-4 induction heads from corpus-train.
        ind_top8: Top-8 induction heads from corpus-train.
        collect_selective: Whether to compute per-position SelectivePositions and attentions.

    Returns:
        Tuple of ``(scope_features [N, 11], token_stats, selective_positions)``.
    """
    positions = list(range(POS_START, WINDOW_LEN - 1, POS_STRIDE))
    all_scope: list[torch.Tensor] = []
    stats_out: list[TokenStats] = []
    sel_out: list[SelectivePosition] = []
    # Skip eager attention on train splits that only need scope features.
    for start in range(0, len(windows), CORPUS_BATCH_SIZE):
        batch = windows[start : start + CORPUS_BATCH_SIZE]
        ids_cpu = torch.tensor(batch, dtype=torch.long)
        if collect_selective:
            logits, attns = _forward_with_attentions(runner, ids_cpu.to(runner.device))
        else:
            out = runner.model(input_ids=ids_cpu.to(runner.device), use_cache=False)
            logits = out.logits.detach().float().cpu()
            attns = ()
        b_scores, prefixes, pref_lists, targets = [], [], [], []
        r4_list, r8_list, rall_list = [], [], []
        for row_idx in range(ids_cpu.shape[0]):
            for pos in positions:
                pref_t = ids_cpu[row_idx, :pos]
                pref_list = pref_t.tolist()
                target = int(ids_cpu[row_idx, pos])
                b_scores.append(logits[row_idx, pos - 1])
                prefixes.append(pref_t)
                pref_lists.append(pref_list)
                targets.append(target)
                if collect_selective:
                    r4_list.append(average_head_attention(attns, row_idx, pos - 1, pos, ind_top4))
                    r8_list.append(average_head_attention(attns, row_idx, pos - 1, pos, ind_top8))
                    rall_list.append(average_all_head_attention(attns, row_idx, pos - 1, pos))
        score_mat = torch.stack(b_scores, dim=0)
        b_stats, _ = batch_token_stats(score_mat, prefixes, targets)
        stats_out.extend(b_stats)
        all_scope.append(batch_scope_features(score_mat, prefixes, bonus))
        if collect_selective:
            sel_out.extend(
                batch_selective_positions(
                    score_mat, pref_lists, targets, r4_list, r8_list, rall_list
                )
            )
    return torch.cat(all_scope, dim=0), stats_out, sel_out


def _pack_selective_outputs(
    kind: str,
    items: Sequence[Question],
    per_text_pos: Sequence[list[SelectivePosition]],
    per_text_probs: Sequence[list[float]],
) -> tuple[list, list[bool], list]:
    """Pack per-text selective positions and gate probabilities into benchmark items.

    Args:
        kind: Either ``"greedy"`` or ``"choice"``.
        items: Benchmark :class:`Question` items.
        per_text_pos: SelectivePosition lists indexed by encoded text.
        per_text_probs: Soft-gate probability lists indexed by encoded text.

    Returns:
        Tuple of ``(packed_items, copy_flags, packed_gate_probs)``.
    """
    if kind == "greedy":
        packed = list(per_text_pos)
        copy_flags = [all(p.target_in_idx >= 0 for p in seq) for seq in packed]
        return packed, copy_flags, list(per_text_probs)
    packed_choice = []
    choice_probs = []
    copy_flags = []
    cursor = 0
    for q in items:
        n_opt = len(q.options)
        opts = list(per_text_pos[cursor : cursor + n_opt])
        opt_p = list(per_text_probs[cursor : cursor + n_opt])
        cursor += n_opt
        packed_choice.append((opts, q.right))
        choice_probs.append(opt_p)
        copy_flags.append(all(p.target_in_idx >= 0 for p in opts[q.right]))
    return packed_choice, copy_flags, choice_probs


@torch.no_grad()
def collect_benchmark_selective(  # long-function: batched eager attention capture
    runner,
    tok,
    kind: str,
    items: Sequence[Question],
    scope_gate: LogisticGate,
    bonus: float,
    ind_top4: Sequence[HeadSpec],
    ind_top8: Sequence[HeadSpec],
    random_head_sets: Sequence[Sequence[HeadSpec]] | None = None,
) -> tuple[list, list[bool], list]:  # pragma: no cover - full model MPS run
    """Collect SelectivePositions and ``dist_scope`` soft-gate probs for one benchmark.

    Args:
        runner: Loaded :class:`NeuronHookRunner` with eager attention.
        tok: Matching tokenizer.
        kind: Either ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.
        scope_gate: Fitted linear ``dist_scope`` gate.
        bonus: Model's base bonus ``b_0``.
        ind_top4: Top-4 induction heads.
        ind_top8: Top-8 induction heads.
        random_head_sets: Optional list of random 4-head sets (greedy benchmarks).

    Returns:
        Tuple of ``(packed_items, copy_flags, packed_gate_probs)``.
    """
    texts = [encode(tok, q.context, opt) for q in items for opt in q.options]
    per_text_pos: list[list[SelectivePosition]] = [[] for _ in texts]
    per_text_probs: list[list[float]] = [[] for _ in texts]
    for group in batches(texts):
        ids_cpu = torch.tensor([texts[idx][0] for idx in group], dtype=torch.long)
        seq_len = ids_cpu.shape[1]
        # Keep only the trailing query positions needed by targets in this length group.
        keep_last = max(texts[idx][1] for idx in group) + 1
        offset = seq_len - keep_last
        logits, attns = _forward_with_attentions(
            runner, ids_cpu.to(runner.device), keep_last=keep_last
        )
        b_scores, prefixes, pref_lists, targets, slices = [], [], [], [], []
        r4_list, r8_list, rall_list, extra_list = [], [], [], []
        for row_idx, text_idx in enumerate(group):
            seq, n_target = texts[text_idx]
            start = len(seq) - n_target
            lo = len(b_scores)
            for pos in range(start, len(seq)):
                pref_list = seq[:pos]
                q_idx = (pos - 1) - offset
                b_scores.append(logits[row_idx, q_idx])
                prefixes.append(torch.tensor(pref_list, dtype=torch.long))
                pref_lists.append(pref_list)
                targets.append(seq[pos])
                r4_list.append(average_head_attention(attns, row_idx, q_idx, pos, ind_top4))
                r8_list.append(average_head_attention(attns, row_idx, q_idx, pos, ind_top8))
                rall_list.append(average_all_head_attention(attns, row_idx, q_idx, pos))
                if random_head_sets:
                    extra_list.append(
                        {
                            f"rand_head_{s_idx}": average_head_attention(
                                attns, row_idx, q_idx, pos, r_heads
                            )
                            for s_idx, r_heads in enumerate(random_head_sets)
                        }
                    )
                else:
                    extra_list.append(None)
            slices.append((text_idx, lo, len(b_scores)))
        if b_scores:
            score_mat = torch.stack(b_scores, dim=0)
            batch_pos = batch_selective_positions(
                score_mat, pref_lists, targets, r4_list, r8_list, rall_list, extra_list
            )
            feats = batch_scope_features(score_mat, prefixes, bonus)
            probs = scope_gate.predict_proba(feats).tolist()
            for text_idx, lo, hi in slices:
                per_text_pos[text_idx] = batch_pos[lo:hi]
                per_text_probs[text_idx] = probs[lo:hi]
    return _pack_selective_outputs(kind, items, per_text_pos, per_text_probs)


@torch.no_grad()
def collect_kl_selective(  # pragma: no cover - full model MPS run
    runner,
    tok,
    scope_gate: LogisticGate,
    bonus: float,
    ind_top4: Sequence[HeadSpec],
    ind_top8: Sequence[HeadSpec],
    random_head_sets: Sequence[Sequence[HeadSpec]],
    corpus: Path = Path("corpus.jsonl"),
) -> tuple[list[SelectiveKlPosition], list[float]]:
    """Collect SelectiveKlPositions and ``dist_scope`` probs on the two 512-token KL windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner` with eager attention.
        tok: Matching tokenizer.
        scope_gate: Fitted linear ``dist_scope`` gate.
        bonus: Model's base bonus ``b_0``.
        ind_top4: Top-4 induction heads.
        ind_top8: Top-8 induction heads.
        random_head_sets: Random 4-head sets for KL null.
        corpus: Explain corpus JSONL path.

    Returns:
        Tuple of ``(kl_positions, gate_probs)``.
    """
    ids_cpu = keep.sample_windows(tok, 1024, corpus=corpus)[0]
    kl_positions: list[SelectiveKlPosition] = []
    b_scores, prefixes = [], []
    # Process one 512-token window at a time to bound eager attention memory.
    for row_idx in range(ids_cpu.shape[0]):
        win = ids_cpu[row_idx : row_idx + 1]
        logits, attns = _forward_with_attentions(runner, win.to(runner.device))
        seq = win[0].tolist()
        for col in range(len(seq)):
            pref_list = seq[: col + 1]
            scores = logits[0, col]
            b_scores.append(scores)
            prefixes.append(torch.tensor(pref_list, dtype=torch.long))
            r4 = average_head_attention(attns, 0, col, col + 1, ind_top4)
            r8 = average_head_attention(attns, 0, col, col + 1, ind_top8)
            r_all = average_all_head_attention(attns, 0, col, col + 1)
            extra = {
                f"rand_head_{s_idx}": average_head_attention(attns, 0, col, col + 1, r_heads)
                for s_idx, r_heads in enumerate(random_head_sets)
            }
            kl_positions.append(selective_kl_position(scores, pref_list, r4, r8, r_all, extra))
    feats = batch_scope_features(torch.stack(b_scores, dim=0), prefixes, bonus)
    return kl_positions, scope_gate.predict_proba(feats).tolist()
