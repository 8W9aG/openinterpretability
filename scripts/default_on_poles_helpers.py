"""Corpus windowing and activation-reading helpers for ``scripts/default_on_poles.py``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import click
import torch

from openinterpretability.corpora.corpus import sample_tokens

WINDOW_TOKENS = 128
FIT_WINDOWS = 300
TEST_WINDOWS = 400
BATCH_WINDOWS = 32
SPLIT_SEED = 0


def gelu_dip() -> float:
    """Return the pre-activation at GELU's minimum: the root of Φ(x) + xφ(x) on (−1, −0.5).

    Returns:
        Pre-activation value at GELU's minimum.
    """
    low, high = -1.0, -0.5
    for _ in range(60):
        middle = (low + high) / 2
        if gelu_slope(torch.tensor(middle, dtype=torch.float64)) < 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def gelu_slope(h: torch.Tensor) -> torch.Tensor:
    """GELU's derivative: Φ(h) + hφ(h).

    Args:
        h: Pre-activation tensor.

    Returns:
        Elementwise GELU derivative matching ``h``.
    """
    phi = torch.exp(-h.square() / 2) / math.sqrt(2 * math.pi)
    return 0.5 * (1 + torch.erf(h / math.sqrt(2))) + h * phi


def write_row(out: Path, row: dict) -> None:
    """Append one JSON line to ``out``, at once, so a long run shows its progress.

    Args:
        out: Output JSONL file path.
        row: JSON-serializable result mapping to append.
    """
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")


def batched(ids: torch.Tensor, size: int = BATCH_WINDOWS):
    """Yield ``ids`` in batches of ``size`` windows.

    Args:
        ids: Windowed token IDs, ``[windows, seq]``.
        size: Number of windows per batch.

    Yields:
        Contiguous slices of ``ids`` with up to ``size`` rows.
    """
    yield from ids.split(size)


@dataclass
class Split:
    """Every window of the sample, and the fit and test windows drawn from it."""

    ids: torch.Tensor  # [windows, WINDOW_TOKENS]
    docs: torch.Tensor  # [windows]
    fit: torch.Tensor
    test: torch.Tensor
    test_docs: torch.Tensor
    sample: str


def cut_windows(tokenizer, texts) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each document's whole windows, which do not overlap, and their documents.

    Args:
        tokenizer: Tokenizer that encodes each document.
        texts: Document strings to slice into fixed windows.

    Returns:
        Pair of ``(windows, docs)`` integer tensors.
    """
    windows, docs = [], []
    for doc, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False)
        for start in range(0, len(ids) - WINDOW_TOKENS + 1, WINDOW_TOKENS):
            windows.append(ids[start : start + WINDOW_TOKENS])
            docs.append(doc)
    return torch.tensor(windows), torch.tensor(docs)


def split_windows(docs: torch.Tensor, fit: int, test: int, seed: int):
    """Return the indices of fit and test windows, with no document in both.

    Windows of one document share its topic, so a split by window would leak.

    Args:
        docs: Document index for each window.
        fit: Number of windows for the fit split.
        test: Number of windows for the test split.
        seed: Random seed for shuffling documents.

    Returns:
        Pair of ``(fit_indices, test_indices)`` tensors.

    Raises:
        click.ClickException: When fewer than ``test`` test windows remain.
    """
    order = torch.randperm(int(docs.max()) + 1, generator=torch.Generator().manual_seed(seed))
    fit_rows: list[int] = []
    test_rows: list[int] = []
    for doc in order.tolist():
        rows = torch.where(docs == doc)[0].tolist()
        (fit_rows if len(fit_rows) < fit else test_rows).extend(rows)
        if len(test_rows) >= test:
            break
    if len(test_rows) < test:
        raise click.ClickException(f"only {len(test_rows)} test windows, wanted {test}")
    return torch.tensor(fit_rows[:fit]), torch.tensor(test_rows[:test])


def load_split(tokenizer, corpus: Path, max_tokens: int, sample_seed: int) -> Split:
    """Read the corpus sample and cut its windows.

    Args:
        tokenizer: Tokenizer that encodes corpus documents.
        corpus: Path to the JSONL corpus file.
        max_tokens: Maximum tokens to sample from the corpus.
        sample_seed: Seed for corpus token sampling.

    Returns:
        Document-disjoint :class:`Split` of corpus windows.
    """
    # Imported here because cli_evidence expects openinterpretability.cli to load first.
    from openinterpretability.cli.auditing.cli_evidence import read_corpus

    texts, *_ = read_corpus(corpus)
    texts, sample = sample_tokens(tokenizer, texts, max_tokens, sample_seed)
    ids, docs = cut_windows(tokenizer, texts)
    fit, test = split_windows(docs, FIT_WINDOWS, TEST_WINDOWS, SPLIT_SEED)
    return Split(ids, docs, ids[fit], ids[test], docs[test], sample.sha256[:12])


@torch.no_grad()
def read_pre_activations(runner, ids: torch.Tensor, layers) -> dict[int, torch.Tensor]:
    """Return ``{layer: [tokens, width]}``: GPT-2's ``c_fc`` output, first tokens left out.

    Args:
        runner: Loaded model runner.
        ids: Windowed token IDs, ``[windows, seq]``.
        layers: Layer indices to record.

    Returns:
        Mapping from layer index to non-initial pre-activation tensors.
    """
    rows: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    handles = []
    for layer in layers:

        def record(_module, _args, out, layer=layer):
            """Store non-initial pre-activations for ``layer``.

            Args:
                _module: Hooked ``c_fc`` module (unused).
                _args: Positional inputs to ``c_fc`` (unused).
                out: Pre-activation output tensor from ``c_fc``.
                layer: Layer index that owns this hook.
            """
            # Drop token 0 because its massive activations act as a sink.
            rows[layer].append(out[:, 1:].reshape(-1, out.shape[-1]).float().cpu())

        handles.append(runner.mlp(layer).c_fc.register_forward_hook(record))
    try:
        for batch in batched(ids):
            runner.forward({"input_ids": batch.to(runner.device)})
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(parts) for layer, parts in rows.items()}


@torch.no_grad()
def read_mlp_inputs(runner, ids: torch.Tensor, layer: int) -> torch.Tensor:
    """Return ``[tokens, d_model]``: what ``layer``'s MLP reads, first tokens left out.

    Args:
        runner: Loaded model runner.
        ids: Windowed token IDs, ``[windows, seq]``.
        layer: Transformer layer index to hook.

    Returns:
        Concatenated non-initial MLP input activations on CPU.
    """
    rows = []

    def record(_module, args):
        """Append non-initial MLP input tokens from ``args``.

        Args:
            _module: Hooked MLP module (unused).
            args: Positional inputs to the MLP, with activations at index 0.
        """
        rows.append(args[0][:, 1:].reshape(-1, args[0].shape[-1]).cpu())

    handle = runner.mlp(layer).register_forward_pre_hook(record)
    try:
        for batch in batched(ids):
            runner.forward({"input_ids": batch.to(runner.device)})
    finally:
        handle.remove()
    return torch.cat(rows)
