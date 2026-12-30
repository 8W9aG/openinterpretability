"""Activation capture and corpus/benchmark feature collection for #16258."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import nn

from openinterpretability.capability.definitions import Question
from openinterpretability.capability.run import batches, encode
from openinterpretability.fix.leakage import normalise
from openinterpretability.interference import keep
from scripts.copy_bonus_gate_stats import (
    GATE_SEED,
    LogisticGate,
    batch_token_stats,
    logit_prob,
)
from scripts.copy_bonus_stats import TokenStats, logaddexp

GATE_NAMES = ("p_in", "hidden_probe", "head_probe", "combined_probe")
WINDOW_LEN = 64
MAX_WINDOWS_PER_DOC = 3
POS_START = 12
POS_STRIDE = 4
CORPUS_BATCH_SIZE = 32


def _attn_out_weights(runner) -> tuple[torch.Tensor, int, int]:
    """Stack each layer's attention output projection into ``[L, H, D_h, D_m]``.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.

    Returns:
        Tuple of ``(weights, n_heads, head_dim)`` on CPU in float32.
    """
    cfg = runner.model.config
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
    mats = []
    # Standardise Linear (out, in) and Conv1D (in, out) weights into [H, D_h, D_m].
    for layer in range(runner.n_layers):
        proj = runner.attn_out(layer)
        w = proj.weight.detach().float().cpu()
        if isinstance(proj, nn.Linear):
            w = w.T
        mats.append(w.reshape(n_heads, head_dim, -1))
    return torch.stack(mats, dim=0), n_heads, head_dim


def _head_prefix_push(
    head_acts: torch.Tensor,
    w_o: torch.Tensor,
    u_vecs: torch.Tensor,
) -> torch.Tensor:
    """Compute each attention head's direct logit push onto the leading prefix token.

    Args:
        head_acts: Tensor of shape ``[N, L, H, D_h]`` with per-head pre-projection outputs.
        w_o: Stacked output projection weights of shape ``[L, H, D_h, D_m]``.
        u_vecs: Centered unembedding vectors ``W_U[v*_in] - mean(W_U)`` of shape ``[N, D_m]``.

    Returns:
        Float32 tensor of shape ``[N, L * H]`` with direct logit pushes per head.
    """
    n_pos, n_layers, n_heads, head_dim = head_acts.shape
    u_proj = (u_vecs @ w_o.reshape(-1, u_vecs.shape[1]).T).reshape(
        n_pos, n_layers, n_heads, head_dim
    )
    return (head_acts * u_proj).sum(dim=-1).reshape(n_pos, -1)


def _leading_prefix_token(scores: torch.Tensor, prefix: torch.Tensor) -> int:
    """Find the highest-logit token ID currently present in ``prefix``.

    Args:
        scores: 1D float32 logit tensor over the vocabulary.
        prefix: 1D integer tensor of prefix token IDs.

    Returns:
        Token ID in ``prefix`` with maximum base logit.
    """
    uniq = torch.unique(prefix)
    return int(uniq[int(scores[uniq].argmax())])


def _extract_feature_dict(
    h_vecs: torch.Tensor,
    head_push: torch.Tensor,
    p_in_logits: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Assemble the four gate feature matrices from raw per-position tensors.

    Args:
        h_vecs: Post-final-norm residual states of shape ``[N, D_m]``.
        head_push: Per-head direct logit pushes of shape ``[N, L * H]``.
        p_in_logits: Log-odds of base prefix probability mass of shape ``[N, 1]``.

    Returns:
        Mapping of gate name to 2D float32 feature tensor.
    """
    return {
        "p_in": p_in_logits,
        "hidden_probe": h_vecs,
        "head_probe": head_push,
        "combined_probe": torch.cat([h_vecs, head_push, p_in_logits], dim=1),
    }


def _score_with_gates(
    gates: Mapping[str, LogisticGate],
    feats: Mapping[str, torch.Tensor],
) -> dict[str, list[float]]:
    """Score one batch of positions under every fitted gate.

    Args:
        gates: Mapping of gate name to fitted :class:`LogisticGate`.
        feats: Mapping of gate name to 2D feature tensor.

    Returns:
        Mapping of gate name to list of predicted copyability probabilities.
    """
    return {name: gates[name].predict_proba(feats[name]).tolist() for name in GATE_NAMES}


@torch.no_grad()
def _forward_with_activations(  # long-function: registers norm and per-layer head hooks
    runner,
    ids: torch.Tensor,
    keep_last: int,
    n_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one forward pass and capture logits, post-final-norm states and head inputs.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        ids: Input token IDs of shape ``[B, T]`` on ``runner.device``.
        keep_last: Number of trailing positions to retain.
        n_heads: Number of attention heads per layer.
        head_dim: Dimension per attention head.

    Returns:
        Tuple of CPU float32 tensors: ``logits [B, keep, V]``,
        ``h_final [B, keep, D_m]``, and ``head_acts [B, keep, L, H, D_h]``.
    """
    captured_h: list[torch.Tensor] = []
    captured_heads: dict[int, torch.Tensor] = {}

    def _norm_hook(_mod, _inp, out):
        """Capture trailing post-final-norm activations.

        Args:
            _mod: Hooked normalisation module.
            _inp: Forward input tuple.
            out: Forward output tensor or tuple.
        """
        tensor = out[0] if isinstance(out, tuple) else out
        captured_h.append(tensor[:, -keep_last:, :].detach().float().cpu())

    def _make_head_hook(layer_idx: int):
        """Build an attention-head pre-projection capture hook for one layer.

        Args:
            layer_idx: Zero-based transformer layer index.
        """

        def _hook(x: torch.Tensor):
            """Capture trailing pre-projection head activations.

            Args:
                x: Head activation tensor of shape ``[B, T, H * D_h]``.
            """
            captured_heads[layer_idx] = (
                x[:, -keep_last:, :]
                .detach()
                .float()
                .cpu()
                .reshape(x.shape[0], keep_last, n_heads, head_dim)
            )

        return _hook

    norm_handle = runner.final_norm().register_forward_hook(_norm_hook)
    head_hooks = {layer: _make_head_hook(layer) for layer in range(runner.n_layers)}
    # Keep SDPA enabled while capturing final-norm outputs and pre-projection head vectors.
    try:
        with runner.hooks(head_interventions=head_hooks):
            logits = (
                runner.model(input_ids=ids, use_cache=False, logits_to_keep=keep_last)
                .logits.float()
                .cpu()
            )
    finally:
        norm_handle.remove()
    heads_stacked = torch.stack([captured_heads[layer] for layer in range(runner.n_layers)], dim=2)
    return logits, captured_h[0], heads_stacked


def _slice_corpus_windows(
    tok,
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    seed: int = GATE_SEED,
) -> tuple[list[list[int]], list[list[int]], int]:
    """Build leakage-free 80/20 corpus-train and corpus-val token windows.

    Args:
        tok: Model tokenizer.
        corpus_texts: Raw corpus documents.
        all_contexts: All benchmark contexts for leakage filtering.
        seed: Deterministic split seed.

    Returns:
        Tuple of ``(train_windows, val_windows, dropped_docs)``.
    """
    keys = {k for k in map(normalise, all_contexts) if k}
    # Normalise each document once before substring checks against benchmark contexts.
    clean_docs = []
    for doc in corpus_texts:
        norm_doc = normalise(doc)
        if not any(k in norm_doc for k in keys):
            clean_docs.append(doc)
    dropped = len(corpus_texts) - len(clean_docs)
    order = list(clean_docs)
    random.Random(seed).shuffle(order)
    split = int(0.8 * len(order))

    def _to_windows(docs: Sequence[str]) -> list[list[int]]:
        """Slice up to ``MAX_WINDOWS_PER_DOC`` fixed-length windows per document.

        Args:
            docs: Document strings to tokenise and slice.
        """
        windows: list[list[int]] = []
        for doc in docs:
            ids = tok.encode(doc, add_special_tokens=False)
            for idx in range(MAX_WINDOWS_PER_DOC):
                chunk = ids[idx * WINDOW_LEN : (idx + 1) * WINDOW_LEN]
                if len(chunk) == WINDOW_LEN:
                    windows.append(chunk)
        return windows

    return _to_windows(order[:split]), _to_windows(order[split:]), dropped


@torch.no_grad()
def collect_corpus_split(
    runner,
    windows: Sequence[Sequence[int]],
    w_o: torch.Tensor,
    w_u: torch.Tensor,
    w_u_mean: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, list[TokenStats]]:
    """Collect gate features, binary copy labels and TokenStats on corpus windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        windows: Fixed-length token windows.
        w_o: Stacked attention output projections ``[L, H, D_h, D_m]``.
        w_u: Unembedding matrix ``[V, D_m]``.
        w_u_mean: Global mean unembedding vector ``[D_m]``.
        n_heads: Number of attention heads per layer.
        head_dim: Dimension per attention head.

    Returns:
        Tuple of ``(feature_dict, labels_tensor, stats_list)``.
    """
    positions = list(range(POS_START, WINDOW_LEN - 1, POS_STRIDE))
    all_h, all_push, all_pin = [], [], []
    labels: list[int] = []
    stats_out: list[TokenStats] = []
    # Process fixed-length corpus windows in batches with zero padding.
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
        stats_out.extend(b_stats)
        labels.extend(1 if st.y_in else 0 for st in b_stats)
        batch_h = h_final[:, positions, :].reshape(-1, h_final.shape[-1])
        batch_a = head_acts[:, positions, :, :, :].reshape(-1, *head_acts.shape[2:])
        batch_pin = [
            logit_prob(math.exp(st.lse_in - logaddexp(st.lse_in, st.lse_out))) for st in b_stats
        ]
        all_h.append(batch_h)
        all_push.append(_head_prefix_push(batch_a, w_o, w_u[v_stars] - w_u_mean))
        all_pin.append(torch.tensor(batch_pin, dtype=torch.float32).unsqueeze(1))
    feats = _extract_feature_dict(
        torch.cat(all_h, dim=0), torch.cat(all_push, dim=0), torch.cat(all_pin, dim=0)
    )
    return feats, torch.tensor(labels, dtype=torch.float32), stats_out


def _pack_benchmark_outputs(
    kind: str,
    items: Sequence[Question],
    per_text_stats: list[list[TokenStats] | None],
    per_text_probs: Mapping[str, list[list[float] | None]],
) -> tuple[list, list[bool], dict[str, list]]:
    """Group per-text stats and probabilities into greedy or multiple-choice items.

    Args:
        kind: Benchmark type, ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.
        per_text_stats: Flat list of per-text :class:`TokenStats` sequences.
        per_text_probs: Mapping of gate name to flat list of per-text probability sequences.

    Returns:
        Tuple of ``(item_stats, copyable_flags, probs_by_gate)``.
    """
    if kind == "greedy":
        greedy = [st for st in per_text_stats if st is not None]
        probs_out = {g: [p for p in per_text_probs[g] if p is not None] for g in GATE_NAMES}
        return greedy, [st[0].y_in for st in greedy], probs_out
    choice_items, idx = [], 0
    probs_choice: dict[str, list] = {g: [] for g in GATE_NAMES}
    for q in items:
        n_opt = len(q.options)
        choice_items.append(([per_text_stats[idx + k] for k in range(n_opt)], q.right))
        for g in GATE_NAMES:
            probs_choice[g].append([per_text_probs[g][idx + k] for k in range(n_opt)])
        idx += n_opt
    return choice_items, [], probs_choice


@torch.no_grad()
def collect_benchmark_with_gates(  # long-function: batched forward pass and on-the-fly scoring
    runner,
    tok,
    kind: str,
    items: Sequence[Question],
    gates: Mapping[str, LogisticGate],
    w_o: torch.Tensor,
    w_u: torch.Tensor,
    w_u_mean: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> tuple[list, list[bool], dict[str, list]]:
    """Run one forward pass per benchmark to collect TokenStats and all gate probabilities.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        tok: Matching tokenizer.
        kind: Benchmark type, ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.
        gates: Fitted context gates.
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
    per_text_probs: dict[str, list[list[float] | None]] = {
        g: [None] * len(texts) for g in GATE_NAMES
    }
    # Score every benchmark token on the fly so large hidden tensors are never retained in RAM.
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
        b_stats, v_stars = batch_token_stats(torch.stack(b_scores, dim=0), prefixes, targets)
        b_pin = [
            logit_prob(math.exp(st.lse_in - logaddexp(st.lse_in, st.lse_out))) for st in b_stats
        ]
        feats = _extract_feature_dict(
            torch.stack(b_h, dim=0),
            _head_prefix_push(torch.stack(b_a, dim=0), w_o, w_u[v_stars] - w_u_mean),
            torch.tensor(b_pin, dtype=torch.float32).unsqueeze(1),
        )
        scored = _score_with_gates(gates, feats)
        for text_idx, lo, hi in slices:
            per_text_stats[text_idx] = b_stats[lo:hi]
            for gname in GATE_NAMES:
                per_text_probs[gname][text_idx] = scored[gname][lo:hi]
    return _pack_benchmark_outputs(kind, items, per_text_stats, per_text_probs)


@torch.no_grad()
def collect_kl_with_gates(
    runner,
    tok,
    gates: Mapping[str, LogisticGate],
    w_o: torch.Tensor,
    w_u: torch.Tensor,
    w_u_mean: torch.Tensor,
    n_heads: int,
    head_dim: int,
    corpus: Path = Path("corpus.jsonl"),
) -> tuple[list[float], dict[str, list[float]]]:
    """Compute base prefix probability mass and gate probabilities on two 512-token windows.

    Args:
        runner: Loaded :class:`NeuronHookRunner`.
        tok: Matching tokenizer.
        gates: Fitted context gates.
        w_o: Stacked attention output projections ``[L, H, D_h, D_m]``.
        w_u: Unembedding matrix ``[V, D_m]``.
        w_u_mean: Global mean unembedding vector ``[D_m]``.
        n_heads: Number of attention heads per layer.
        head_dim: Dimension per attention head.
        corpus: Explain corpus JSONL path.

    Returns:
        Tuple of ``(p_in_values, gate_probs_by_name)``.
    """
    ids = keep.sample_windows(tok, 1024, corpus=corpus)[0]
    seq_len = ids.shape[1]
    logits, h_final, head_acts = _forward_with_activations(
        runner, ids.to(runner.device), seq_len, n_heads, head_dim
    )
    probs = logits.softmax(-1)
    p_in_vals: list[float] = []
    batch_h, batch_a, batch_u, batch_pin = [], [], [], []
    # Match scripts/copy_bonus_confirm.py: at position col, prefix is ids[row, :col+1].
    for row in range(ids.shape[0]):
        seen_mask = torch.zeros(probs.shape[-1], dtype=torch.bool)
        for col in range(seq_len):
            seen_mask[ids[row, col]] = True
            p_in = float(probs[row, col, seen_mask].sum())
            p_in_vals.append(p_in)
            v_star = _leading_prefix_token(logits[row, col], ids[row, : col + 1])
            batch_h.append(h_final[row, col])
            batch_a.append(head_acts[row, col])
            batch_u.append(w_u[v_star] - w_u_mean)
            batch_pin.append(logit_prob(p_in))
    feats = _extract_feature_dict(
        torch.stack(batch_h, dim=0),
        _head_prefix_push(torch.stack(batch_a, dim=0), w_o, torch.stack(batch_u, dim=0)),
        torch.tensor(batch_pin, dtype=torch.float32).unsqueeze(1),
    )
    return p_in_vals, _score_with_gates(gates, feats)
