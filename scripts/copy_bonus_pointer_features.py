"""Frozen-state extraction and multi-head benchmark collection for pointer heads (#16465)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from openinterpretability.capability.definitions import Question
from openinterpretability.capability.run import batches, encode
from openinterpretability.interference import keep
from scripts.copy_bonus_gate_features import CORPUS_BATCH_SIZE
from scripts.copy_bonus_pointer_eval import (
    PointerKlPosition,
    PointerPosition,
    build_pointer_kl_position,
    build_pointer_position_from_base,
    extract_base_position_stats,
)
from scripts.copy_bonus_pointer_model import POINTER_MIN_POS, PointerHead, WindowBatchData


@torch.no_grad()
def _forward_final_norm(
    runner,
    ids: torch.Tensor,
    logits_keep: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:  # pragma: no cover - full model MPS run
    """Run one forward pass and capture full post-final-norm residual states and logits.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        ids: Input token IDs ``[B, T]`` on ``runner.device``.
        logits_keep: Optional trailing logits count to retain.

    Returns:
        Tuple ``(logits [B, keep, V], h_final [B, T, D])`` on CPU in float32.
    """
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        """Capture post-final-norm hidden states.

        Args:
            _mod: Hooked normalisation module.
            _inp: Forward input tuple.
            out: Output tensor or tuple.
        """
        tensor = out[0] if isinstance(out, tuple) else out
        captured.append(tensor.detach().float().cpu())

    handle = runner.final_norm().register_forward_hook(_hook)
    # Keep default SDPA enabled while reading post-final-norm states through a forward hook.
    kwargs: dict[str, object] = {"input_ids": ids, "use_cache": False}
    if logits_keep is not None:
        kwargs["logits_to_keep"] = logits_keep
    try:
        logits = runner.model(**kwargs).logits.detach().float().cpu()
    finally:
        handle.remove()
    return logits, captured[0]


@torch.no_grad()
def collect_corpus_windows_data(  # long-function: batched corpus extraction and base stats
    runner,
    windows: Sequence[Sequence[int]],
) -> WindowBatchData:  # pragma: no cover - full model MPS run
    """Extract frozen residual states and exact base stats for fixed-length corpus windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        windows: Sequence of fixed-length token ID windows.

    Returns:
        :class:`WindowBatchData` ready for exact mixture and logit-bonus training.
    """
    n_win = len(windows)
    seq_len = len(windows[0])
    t_len = seq_len - 1
    ids_all = torch.tensor(windows, dtype=torch.long)
    h_chunks: list[torch.Tensor] = []
    p_base_target = torch.empty((n_win, t_len), dtype=torch.float32)
    lse_out = torch.empty((n_win, t_len), dtype=torch.float32)
    target_logit = torch.empty((n_win, t_len), dtype=torch.float32)
    prefix_logits = torch.full((n_win, t_len, t_len), float("-inf"), dtype=torch.float32)
    first_occ = torch.zeros((n_win, t_len, t_len), dtype=torch.bool)
    nll_sum, nll_cnt = 0.0, 0
    # Store compact per-prefix base logits so exact training avoids holding full vocab logits.
    for start in range(0, n_win, CORPUS_BATCH_SIZE):
        end = min(start + CORPUS_BATCH_SIZE, n_win)
        ids_b = ids_all[start:end]
        logits, h_b = _forward_final_norm(runner, ids_b.to(runner.device))
        h_chunks.append(h_b)
        lse_all = torch.logsumexp(logits[:, :t_len, :], dim=-1)
        for local_i in range(end - start):
            row_i = start + local_i
            seen: dict[int, int] = {}
            for t in range(t_len):
                tok_t = int(ids_b[local_i, t])
                if tok_t not in seen:
                    seen[tok_t] = t
                row_logits = logits[local_i, t]
                y_id = int(ids_b[local_i, t + 1])
                y_log = float(row_logits[y_id])
                lse_t = float(lse_all[local_i, t])
                target_logit[row_i, t] = y_log
                p_base_target[row_i, t] = float(torch.exp(torch.tensor(y_log - lse_t)))
                if t >= POINTER_MIN_POS:
                    nll_sum += lse_t - y_log
                    nll_cnt += 1
                uniq_pos = list(seen.values())
                uniq_ids = [int(ids_b[local_i, p]) for p in uniq_pos]
                u_t = torch.tensor(uniq_ids, dtype=torch.long)
                in_vals = row_logits[u_t]
                for p, val in zip(uniq_pos, in_vals.tolist(), strict=True):
                    prefix_logits[row_i, t, p] = val
                    first_occ[row_i, t, p] = True
                lse_in = float(torch.logsumexp(in_vals, dim=0))
                diff = lse_in - lse_t
                if diff < -1e-6:
                    lse_out[row_i, t] = lse_t + float(torch.log1p(-torch.exp(torch.tensor(diff))))
                else:
                    saved = in_vals.clone()
                    row_logits[u_t] = float("-inf")
                    lse_out[row_i, t] = float(torch.logsumexp(row_logits, dim=0))
                    row_logits[u_t] = saved

    return WindowBatchData(
        h_seq=torch.cat(h_chunks, dim=0),
        ids=ids_all,
        p_base_target=p_base_target,
        lse_out=lse_out,
        target_logit=target_logit,
        prefix_logits=prefix_logits,
        first_occ=first_occ,
        base_nll=nll_sum / float(max(nll_cnt, 1)),
    )


def _deterministic_key_perm(
    n_keys: int,
    seed: int,
    item_idx: int,
) -> torch.Tensor:
    """Build a deterministic random permutation over ``n_keys`` prefix positions.

    Args:
        n_keys: Number of valid key positions.
        seed: Control seed.
        item_idx: Position index for independent draws.

    Returns:
        1D int64 permutation tensor.
    """
    gen = torch.Generator().manual_seed(seed * 100003 + item_idx * 97 + n_keys)
    return torch.randperm(n_keys, generator=gen)


@torch.no_grad()
def collect_benchmark_pointer_positions(  # long-function: single-pass multi-head benchmark scoring
    runner,
    tok,
    kind: str,
    items: Sequence[Question],
    heads: Mapping[str, tuple[PointerHead, int | None]],
) -> tuple[dict[str, list], list[bool]]:  # pragma: no cover - full model MPS run
    """Run one frozen forward pass per benchmark and pack positions for every head.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        tok: Matching tokenizer.
        kind: Either ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.
        heads: Mapping ``name -> (head, optional_shuffle_seed)``.

    Returns:
        Tuple ``(packed_by_head, copyable_flags)``.
    """
    texts = [encode(tok, q.context, opt) for q in items for opt in q.options]
    per_text: dict[str, list[list[PointerPosition] | None]] = {
        name: [None] * len(texts) for name in heads
    }
    pos_counter = 0
    for group in batches(texts):
        ids = torch.tensor([texts[i][0] for i in group], device=runner.device)
        keep_last = max(texts[i][1] for i in group) + 1
        logits, h_full = _forward_final_norm(runner, ids, logits_keep=keep_last)
        ids_cpu = ids.cpu()
        # Run batched window scoring once per non-shuffled head instead of per token.
        batch_outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, (head, shuf_seed) in heads.items():
            if shuf_seed is None:
                batch_outputs[name] = head.forward_window(h_full)
        for row, text_idx in enumerate(group):
            count, seq_len = texts[text_idx][1], ids_cpu.shape[1]
            row_lists: dict[str, list[PointerPosition]] = {name: [] for name in heads}
            for off in range(count):
                pos_keep = keep_last - count - 1 + off
                q_idx = seq_len - count - 1 + off
                prefix_ids = ids_cpu[row, : q_idx + 1].tolist()
                target_id = int(ids_cpu[row, q_idx + 1])
                base = extract_base_position_stats(logits[row, pos_keep], prefix_ids, target_id)
                h_pref = h_full[row, : q_idx + 1]
                for name, (head, shuf_seed) in heads.items():
                    if shuf_seed is None:
                        alpha_b, g_b = batch_outputs[name]
                        alpha_list = alpha_b[row, q_idx, : q_idx + 1].tolist()
                        g_val = float(g_b[row, q_idx])
                    else:
                        min_key = 0 if head.key_mode == "curr" else 1
                        n_keys = q_idx + 1 - min_key
                        perm = (
                            _deterministic_key_perm(n_keys, shuf_seed, pos_counter)
                            if n_keys > 1
                            else None
                        )
                        alpha_t, g_val = head.score_query(h_pref, q_idx, key_perm=perm)
                        alpha_list = alpha_t.tolist()
                    row_lists[name].append(
                        build_pointer_position_from_base(
                            base,
                            prefix_ids,
                            alpha_list,
                            g_val,
                            head.head_mode,
                            float(head.bonus_scale().detach()),
                        )
                    )
                pos_counter += 1
            for name in heads:
                per_text[name][text_idx] = row_lists[name]

    packed_out: dict[str, list] = {}
    if kind == "greedy":
        for name in heads:
            packed_out[name] = [seq for seq in per_text[name] if seq is not None]
        first_name = next(iter(heads))
        cp_flags = [seq[0].target_in_idx >= 0 for seq in packed_out[first_name]]
        return packed_out, cp_flags

    for name in heads:
        choice_items, idx = [], 0
        for q in items:
            n_opt = len(q.options)
            choice_items.append(([per_text[name][idx + k] for k in range(n_opt)], q.right))
            idx += n_opt
        packed_out[name] = choice_items
    return packed_out, [False] * len(items)


@torch.no_grad()
def collect_kl_pointer_positions(  # long-function: collects KL positions across all heads
    runner,
    tok,
    heads: Mapping[str, tuple[PointerHead, int | None]],
    corpus: Path = Path("corpus.jsonl"),
) -> dict[str, list[PointerKlPosition]]:  # pragma: no cover - full model MPS run
    """Collect exact corpus KL positions for every pointer head on two 512-token windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        tok: Matching tokenizer.
        heads: Mapping ``name -> (head, optional_shuffle_seed)``.
        corpus: Explain corpus JSONL path.

    Returns:
        Mapping ``name -> list[PointerKlPosition]``.
    """
    ids = keep.sample_windows(tok, 1024, corpus=corpus)[0]
    logits, h_full = _forward_final_norm(runner, ids.to(runner.device))
    probs = logits.softmax(-1)
    out: dict[str, list[PointerKlPosition]] = {name: [] for name in heads}
    # Batch non-shuffled heads once per window to avoid repeating projections per token.
    batch_outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, (head, shuf_seed) in heads.items():
        if shuf_seed is None:
            batch_outputs[name] = head.forward_window(h_full)
    pos_counter = 0
    for row in range(ids.shape[0]):
        seq_len = ids.shape[1]
        for col in range(seq_len):
            prefix_ids = ids[row, : col + 1].tolist()
            h_pref = h_full[row, : col + 1]
            p_vec = probs[row, col]
            for name, (head, shuf_seed) in heads.items():
                if shuf_seed is None:
                    alpha_b, g_b = batch_outputs[name]
                    alpha_list = alpha_b[row, col, : col + 1].tolist()
                    g_val = float(g_b[row, col])
                else:
                    min_key = 0 if head.key_mode == "curr" else 1
                    n_keys = col + 1 - min_key
                    perm = (
                        _deterministic_key_perm(n_keys, shuf_seed, pos_counter)
                        if n_keys > 1
                        else None
                    )
                    alpha_t, g_val = head.score_query(h_pref, col, key_perm=perm)
                    alpha_list = alpha_t.tolist()
                out[name].append(
                    build_pointer_kl_position(
                        p_vec,
                        prefix_ids,
                        alpha_list,
                        g_val,
                        head.head_mode,
                        float(head.bonus_scale().detach()),
                    )
                )
            pos_counter += 1
    return out
