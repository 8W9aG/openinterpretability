"""Corpus texts that are like a unit's top examples, but fire it weakly or not at all (#9208).

Most rejected hypotheses fail specificity. The reviewer writes a text that is like the top
examples but that the claim says is inactive, and the unit fires on it. The top examples show
only peaks, so the proposer has to guess where the unit stops. This module shows it real texts
on both sides of that boundary, with no LLM call.

It cuts the scan corpus into short windows and embeds them once, then takes the nearest windows
of each top example. The unit is measured on each window alone, as the review measures a probe.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from collections.abc import Iterable, Sequence
from pathlib import Path

import click
import numpy as np
import torch

from openinterpretability.core.analysis.examples import (
    WEAK_BAND_TOP,
    ActivatingExample,
    NearMiss,
    NearMisses,
)
from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.crossmodel.concept_map import EMBEDDER
from openinterpretability.harness.explanation_scores import (
    Window,
    cut_windows,
    embed,
    measure_windows,
)
from openinterpretability.scans.measure_simulate_windows import SIMULATE_WINDOW_TOKENS, crop_example

ENV = "OPENINTERPRETABILITY_EMBEDDING_CACHE"  # cache directory, or "off"
NEIGHBOURS = 20  # the nearest windows of each top example that are measured
LISTED = 5  # the most windows in each list


def window_vectors(windows: Sequence[str]) -> torch.Tensor:
    """Return the unit-length vector of each window, from the cache when it holds them.

    The key is the embedder and every window's text. So it changes with the corpus, with the
    sample of the corpus, and with the tokenizer that cut the windows.

    Args:
        windows: The window texts.

    Returns:
        One row for each window, in ``float32``.
    """
    root = cache_root(ENV, "embeddings")
    if root is None:
        return embed(EMBEDDER, windows)
    digest = hashlib.sha256("\0".join([EMBEDDER, *windows]).encode()).hexdigest()
    path = root / f"{digest}.npy"
    if path.exists():
        return torch.from_numpy(np.load(path))
    click.echo(f"Embedding {len(windows)} corpus windows (once for each corpus)…", err=True)
    vectors = embed(EMBEDDER, windows)
    _store(path, vectors.numpy())
    return vectors


def _store(path: Path, vectors: np.ndarray) -> None:
    """Write ``vectors`` to ``path`` in one step, so that no reader sees a partial file.

    Args:
        path: The cache file.
        vectors: The vectors, one row for each window.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{secrets.token_hex(4)}.npy")
    np.save(temporary, vectors)
    os.replace(temporary, path)


def source_documents(examples: Iterable[ActivatingExample], texts: Sequence[str]) -> set[int]:
    """Return the indices of the documents that hold a top example.

    Args:
        examples: The scan's top examples. Each is a whole document or a window of one.
        texts: The scanned documents.

    Returns:
        The index of every document that contains an example's text.

    Examples:
        >>> ex = ActivatingExample(text="b c", tokens=["b c"], activations=[1.0],
        ...                        max_activation=1.0, max_token_index=0)
        >>> source_documents([ex], ["a b c d", "x"])
        {0}
    """
    # A window can cut a character in two, which decodes to U+FFFD at its ends.
    parts = [ex.text.strip("�") for ex in examples]
    return {doc for doc, text in enumerate(texts) if any(part in text for part in parts)}


def nearest(similarity: torch.Tensor, k: int) -> list[tuple[int, int, float]]:
    """Return the ``k`` nearest windows of each example, the most similar first.

    A window near several examples is given once, with the example that it is nearest to.

    Args:
        similarity: The cosine of each example (row) with each window (column). A window to
            leave out has ``-inf``.
        k: The most windows to take for each example.

    Returns:
        ``(window, example, cosine)`` for each window.

    Examples:
        >>> nearest(torch.tensor([[0.5, 0.25, 0.0], [0.75, 0.0, -torch.inf]]), 2)
        [(0, 1, 0.75), (1, 0, 0.25)]
    """
    columns = similarity.topk(min(k, similarity.shape[1]), dim=1).indices.unique()
    values, rows = similarity[:, columns].max(dim=0)
    found = zip(columns.tolist(), rows.tolist(), values.tolist(), strict=True)
    return sorted((f for f in found if f[2] > -torch.inf), key=lambda f: -f[2])


def pick(found: Iterable[tuple[NearMiss, int, int]], n: int = LISTED) -> list[NearMiss]:
    """Return the first ``n`` near misses, each from a new document and near a new example.

    So one repeated context, such as a licence header, can't fill a list.

    Args:
        found: ``(near miss, document, example)``, the most similar first.
        n: The most near misses to return.

    Returns:
        The chosen near misses, in the same order.

    Examples:
        >>> a, b, c = (near_miss(Window(t, [t], [0.5]), 0.75) for t in "abc")
        >>> [m.example.text for m in pick([(a, 0, 0), (b, 0, 1), (c, 1, 1)])]
        ['a', 'c']
    """
    chosen: list[NearMiss] = []
    documents: set[int] = set()
    examples: set[int] = set()
    for miss, document, example in found:
        if document in documents or example in examples:
            continue
        documents.add(document)
        examples.add(example)
        chosen.append(miss)
    return chosen[:n]


def near_miss(window: Window, similarity: float) -> NearMiss:
    """Return a measured window as a near miss.

    Args:
        window: The window, measured alone.
        similarity: Its cosine with the nearest top example.

    Returns:
        The window as an example that peaks at its strongest measured token.

    Examples:
        >>> miss = near_miss(Window("a b", ["a", " b"], [0.0, 0.5]), 0.75)
        >>> miss.example.max_token_index, miss.example.max_activation, miss.similarity
        (1, 0.5, 0.75)
    """
    peak = window.peak
    example = ActivatingExample(
        text=window.text,
        tokens=window.tokens,
        activations=window.activations,
        max_activation=peak,
        max_token_index=window.activations.index(peak, window.start),
    )
    return NearMiss(example=example, similarity=round(similarity, 4))


def mine(runner, unit, examples: Sequence[ActivatingExample], texts: Sequence[str]) -> NearMisses:
    """Return the windows of ``texts`` that are near the top examples but not strongly active.

    Windows from a document that holds a top example are left out.

    Args:
        runner: The loaded model, with its tokenizer.
        unit: The unit (``harness.units.Unit``), measured on each window.
        examples: The scan's top examples, strongest first. The first sets the unit's max.
        texts: The scanned documents.

    Returns:
        The windows below the activation line, and those from the line to
        :data:`~openinterpretability.core.analysis.examples.WEAK_BAND_TOP` × max.
    """
    cut: dict[str, int] = {}  # each window's text, and the first document that has it
    for doc, text in enumerate(texts):
        for window in cut_windows(runner, [text], SIMULATE_WINDOW_TOKENS):
            cut.setdefault(window, doc)
    windows, documents = list(cut), list(cut.values())
    if not windows:
        return NearMisses()
    similarity = embed(EMBEDDER, [crop_example(ex) for ex in examples]) @ window_vectors(windows).T
    sources = source_documents(examples, texts)
    similarity[:, torch.tensor([doc in sources for doc in documents])] = -torch.inf
    found = nearest(similarity, NEIGHBOURS)
    measured = measure_windows(runner, [windows[w] for w, _, _ in found], unit)
    scale = examples[0].max_activation
    line, top = ReviewPolicy().activation_threshold * scale, WEAK_BAND_TOP * scale
    # A window with no measured token (one token, and a first-token floor) shows nothing.
    rows = [
        (near_miss(window, cosine), documents[w], example)
        for window, (w, example, cosine) in zip(measured, found, strict=True)
        if len(window.activations) > window.start
    ]
    return NearMisses(
        inactive=pick(row for row in rows if row[0].example.max_activation < line),
        weak=pick(row for row in rows if line <= row[0].example.max_activation < top),
    )


def scanned_texts(runner, request) -> list[str]:
    """Return the documents that ``request`` scans, without the scan's messages.

    Args:
        runner: The loaded model, whose tokenizer counts the sample's tokens.
        request: The ``ScanRequest``, with its corpus and its sample.

    Returns:
        The whole corpus, or the documents of its ``max_tokens`` sample.
    """
    from openinterpretability.corpora.corpus import sample_indices
    from openinterpretability.scans.evidence import read_corpus

    texts = read_corpus(request.corpus)[0]
    if not request.max_tokens:
        return texts
    picked, _ = sample_indices(runner.tokenizer, texts, request.max_tokens, request.sample_seed)
    return [texts[i] for i in picked]


def with_near_misses(runner, request, evidence):
    """Return ``evidence`` with its near misses, mined from the corpus that ``request`` scans.

    An inverse claim says where the unit is quiet, so its boundary is not near the top
    examples, and it gets none. Without the embedder (no network, and not downloaded), the
    audit goes on without them.

    Args:
        runner: The loaded model.
        request: The ``ScanRequest`` that gave the evidence.
        evidence: The ``ScanEvidence``, from a scan or from a reused one.

    Returns:
        A copy with ``near_misses``, or ``evidence`` itself when none were mined.
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.units import submission_unit

    if evidence.claim == "inverse":
        return evidence
    texts = scanned_texts(runner, request)
    try:
        with costs.stage("near_misses"):
            found = mine(runner, submission_unit(evidence), evidence.top_examples, texts)
    except OSError as exc:  # transformers raises it when it can't find or download a model
        click.echo(f"warning: no near misses, because {EMBEDDER} did not load: {exc}", err=True)
        return evidence
    return evidence.model_copy(update={"near_misses": found})
