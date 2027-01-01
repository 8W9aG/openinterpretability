"""Low-level batching, slicing, and memory helpers for :mod:`sister_passes`."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import suppress
from typing import TYPE_CHECKING

import torch

from openinterpretability.harness.hooks import NeuronHookRunner, _StopForward
from openinterpretability.harness.readouts.sisters import Tokens, Unit, shared_boundaries
from openinterpretability.harness.scanning.scan import plan_batches

if TYPE_CHECKING:
    from openinterpretability.harness.readouts.sister_passes import Job, ModelKey


def _keys(keys) -> list[ModelKey]:
    """Return unique model keys in their first-seen order.

    Args:
        keys: Iterable of ``(model_name, revision)`` keys.
    """
    return list(dict.fromkeys(keys))


def _boundaries(a: Tokens, b: Tokens) -> tuple[list[int], list[int]]:
    """Return the shared boundaries of one text, or empty lists if either side is empty.

    Args:
        a: Source model tokenization of the text.
        b: Comparison model tokenization of the text.
    """
    return shared_boundaries(a.ends, b.ends) if a.ids and b.ids else ([], [])


def _union(tokens: list[Tokens], per_job: list[list[list[int]]]) -> list[list[int]]:
    """Return, per document, the sorted positions that any job reads.

    Args:
        tokens: Document tokenizations setting the document count.
        per_job: Per-job lists of per-document token position lists.
    """
    return [sorted({p for job in per_job for p in job[d]}) for d in range(len(tokens))]


def _select(docs: list[int], wanted: list[list[int]], chosen: list[list[int]]) -> torch.Tensor:
    """Return row indices of ``chosen`` within a pass's ``wanted`` rows for ``docs``.

    Args:
        docs: Document indices present in the current pass, in order.
        wanted: Union of wanted token positions per document across all jobs.
        chosen: Positions needed by one job for each document in ``docs``.
    """
    out, offset = [], 0
    for d, picks in zip(docs, chosen, strict=True):
        where = {p: i for i, p in enumerate(wanted[d])}
        out += [offset + where[p] for p in picks]
        offset += len(wanted[d])
    return torch.tensor(out, dtype=torch.long)


def _take(rows: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Return ``rows[sel]``, without a copy when ``sel`` is every row in order.

    Args:
        rows: Captured activation rows of shape ``[n, width]``.
        sel: One-dimensional integer row indices to select from ``rows``.
    """
    if sel.shape[0] == rows.shape[0] and bool((sel == torch.arange(sel.shape[0])).all()):
        return rows
    return rows[sel.to(rows.device)]


def _split(series: torch.Tensor, docs: list[int], counts: list[int]):
    """Cut a pass's ``[n, P]`` rows into one CPU block per document, in ``docs`` order.

    Args:
        series: Concatenated pole strengths of shape ``[n, P]`` for the pass.
        docs: Document indices corresponding to the segments of ``series``.
        counts: Row count belonging to each document in ``docs``.
    """
    offset = 0
    for d, n in zip(docs, counts, strict=True):
        yield d, series[offset : offset + n].cpu()
        offset += n


def _cat(parts: list[torch.Tensor | None], width: int) -> torch.Tensor:
    """Concatenate non-empty tensors in ``parts``, or return an empty ``[0, width]`` tensor.

    Args:
        parts: Per-document strength tensors, some of which may be ``None`` or empty.
        width: Column width used when all entries in ``parts`` are empty.
    """
    parts = [p for p in parts if p is not None and p.shape[0]]
    return torch.cat(parts) if parts else torch.zeros(0, width)


def _strengths(rows: dict, columns: dict | None, units: list[Unit]) -> torch.Tensor:
    """Compute ``[n, len(units)]`` pole strengths from a pass's rows.

    With ``columns``, each layer's rows hold only the listed neurons, in that order.

    Args:
        rows: Mapping from layer index to captured activation rows ``[n, width]``.
        columns: Optional mapping from layer index to the neuron indices stored in ``rows``.
        units: List of ``(layer, neuron_idx, pole)`` units to extract.
    """
    cols = []
    for layer, idx, pole in units:
        at = columns[layer].index(idx) if columns else idx
        act = rows[layer][:, at]
        cols.append(act.clamp(min=0) if pole == "positive" else (-act).clamp(min=0))
    return torch.stack(cols, dim=1)


def _width(job: Job, stage: str) -> int:
    """Return the number of incoming series columns for ``job`` in ``stage``.

    Args:
        job: Sister-search job whose units or match units are being correlated.
        stage: Correlation stage name (``"forward"`` or ``"backward"``).
    """
    return len(job.units) if stage == "forward" else len(job.match_units)


def _pack(items: list, costs: list[int], budget: int) -> list[list]:
    """Pack ``items`` in order into groups whose summed ``costs`` fit in ``budget``.

    Args:
        items: Items to pack in order.
        costs: Cost per item, matching ``items``.
        budget: Maximum cost per group.

    Returns:
        Groups of items in order.
    """
    if not items:
        return []
    groups, size = [[items[0]]], costs[0]
    rest_items, rest_costs = items[1:], costs[1:]
    pairs = zip(rest_items, rest_costs, strict=True)  # pragma: no mutate, equivalent: same len
    for item, need in pairs:
        if size + need > budget:
            groups.append([])
            size = 0
        groups[-1].append(item)
        size += need
    return groups


def _job_groups(jobs: list[Job], columns: int, budget: int, stage: str) -> list[list[Job]]:
    """Cut ``jobs`` in order into groups whose running totals fit in ``budget`` bytes.

    Each source series costs ``columns`` float64 sums (:class:`Correlations`). A job over
    the budget on its own gets a group of its own.

    Args:
        jobs: Jobs scheduled against the same loaded model.
        columns: Total target pole columns across every layer of that model.
        budget: Byte ceiling for the float64 correlation sums held at once.
        stage: Correlation stage name (``"forward"`` or ``"backward"``).
    """
    return _pack(jobs, [_width(job, stage) * columns * 8 for job in jobs], budget)


def _passes(
    runner: NeuronHookRunner,
    tokens: list[Tokens],
    wanted: list[list[int]],
    columns: dict[int, list[int] | None],
    batch_tokens: int,
) -> Iterator[tuple[list[int], dict[int, torch.Tensor]]]:
    """Run every text with a wanted position, and yield ``(documents, {layer: rows})``.

    The rows are each document's ``wanted`` positions, in order. Where ``columns`` lists
    neurons for a layer, only those are kept. The pass stops after the deepest layer.

    Args:
        runner: Model runner executing forward passes.
        tokens: Tokenized corpus documents.
        wanted: Token positions to retain per document.
        columns: Mapping from layer index to neuron indices to keep, or ``None`` for all.
        batch_tokens: Maximum padded token count per forward pass.
    """
    docs = [d for d, t in enumerate(tokens) if t.ids and wanted[d]]
    lengths = [len(tokens[d].ids) for d in docs]
    start = 0
    for size in plan_batches(lengths, batch_tokens):
        group, start = docs[start : start + size], start + size
        yield (
            group,
            _gather(runner, [tokens[d].ids for d in group], [wanted[d] for d in group], columns),
        )


def _gather(runner, seqs, positions, columns) -> dict[int, torch.Tensor]:
    """Run ``seqs`` (right-padded), keeping only ``positions`` inside each layer's hook.

    Args:
        runner: Model runner executing the forward pass.
        seqs: Token ID sequences for the documents in this batch.
        positions: Per-document token indices to keep from each hooked layer.
        columns: Mapping from layer index to neuron indices to keep, or ``None`` for all.
    """
    width = max(map(len, seqs))
    pad = getattr(runner.tokenizer, "pad_token_id", None) or 0
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
    rows = [(row, p) for row, pos in enumerate(positions) for p in pos]
    index = torch.tensor(rows, dtype=torch.long).reshape(-1, 2).to(runner.device)
    keep = {
        layer: None if cols is None else torch.tensor(cols, device=runner.device)
        for layer, cols in columns.items()
    }
    out: dict[int, torch.Tensor] = {}
    last = max(columns)

    def recorder(layer: int):
        """Build a forward hook that captures wanted rows for ``layer``.

        Args:
            layer: Zero-based transformer layer index being hooked.
        """

        def record(act: torch.Tensor) -> None:
            """Store indexed rows for ``layer`` and abort once the deepest layer finishes.

            Args:
                act: Layer activation tensor of shape ``[batch, seq, width]``.
            """
            picked = act[index[:, 0], index[:, 1]]
            out[layer] = (picked if keep[layer] is None else picked[:, keep[layer]]).float()
            # Stop the forward pass after the deepest needed layer to skip unused layers.
            if layer == last:
                raise _StopForward

        return record

    hooks = runner.hooks({layer: recorder(layer) for layer in columns})
    with torch.no_grad(), suppress(_StopForward), hooks:
        runner.forward(runner.encode({"input_ids": ids, "attention_mask": mask}))
    return out


def _free() -> None:
    """Collect the model that a stage dropped, synchronize CUDA, and empty device caches."""
    gc.collect()
    if torch.backends.mps.is_available() and torch.mps.current_allocated_memory():
        torch.mps.empty_cache()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
