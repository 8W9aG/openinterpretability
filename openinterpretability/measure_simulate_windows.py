"""Sample balanced held-in scan windows for Jev draft simulation (#9220).

This module crops top examples, resolves the unit's scan corpus and measures
candidate 32-token windows standalone. It returns a balanced sample of top,
weak-band and random inactive windows.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click

from openinterpretability.core.analysis.examples import WEAK_BAND_TOP
from openinterpretability.harness.scanning.weak_band import WEAK_BEFORE
from openinterpretability.harness.scoring.explanation_scores import cut_windows, measure_windows

DEFAULT_SIMULATE_WINDOWS = 100
SIMULATE_WINDOW_TOKENS = 32
DEFAULT_MAX_SCAN_WINDOWS = 2000
SIMULATE_BATCH_SIZE = 32
SCAN_CHUNK_SIZE = 64


def crop_example(example: Any, window_tokens: int = SIMULATE_WINDOW_TOKENS) -> str:
    """Return a short text window around ``example``'s peak token.

    Args:
        example: Activating example with ``tokens``, ``text`` and ``max_token_index``.
        window_tokens: Maximum number of tokens in the cropped window.

    Returns:
        Text slice centered near the peak token, matching scan window length.

    Examples:
        >>> from types import SimpleNamespace
        >>> ex = SimpleNamespace(tokens=["a", "b", "c", "d"], text="abcd", max_token_index=2)
        >>> crop_example(ex, window_tokens=2)
        'bc'
    """
    tokens = example.tokens
    if not tokens:
        return example.text
    peak = max(0, min(example.max_token_index, len(tokens) - 1))
    before = min(WEAK_BEFORE, max(0, window_tokens - 1))
    lo = max(0, peak - before)
    hi = min(len(tokens), lo + window_tokens)
    lo = max(0, hi - window_tokens)
    return "".join(tokens[lo:hi])


def resolve_scan_corpus(evidence: Any, corpus_path: Path | None = None) -> tuple[list[str], str]:
    """Return ``(texts, description)`` for ``evidence``'s scan corpus.

    Uses ``corpus_path`` first, then a cached weekly corpus matching
    ``evidence.provenance.corpus_week``, and falls back to the built-in corpus.

    Args:
        evidence: Scan evidence carrying ``identifier`` and optional ``provenance``.
        corpus_path: Optional explicit corpus file path.

    Returns:
        Tuple of corpus document strings and a short corpus description.

    Examples:
        >>> from types import SimpleNamespace
        >>> texts, name = resolve_scan_corpus(SimpleNamespace(provenance=None))
        >>> len(texts) > 0, name
        (True, 'builtin:sample_corpus')
    """
    from openinterpretability import weekly_corpus
    from openinterpretability.evidence import read_corpus

    if corpus_path is not None:
        texts, name, _, _ = read_corpus(corpus_path)
        return texts, name
    # Prefer the weekly scan corpus so random inactive windows match the unit's scan.
    prov = getattr(evidence, "provenance", None)
    week = getattr(prov, "corpus_week", None)
    if week:
        model = evidence.identifier.model_name
        candidates = (
            weekly_corpus.cache_path(model, week),
            weekly_corpus.weekly_path(model, week),
        )
        for path in candidates:
            if path is not None and path.exists():
                texts, name, _, _ = read_corpus(path)
                return texts, name
    texts, name, _, _ = read_corpus(None)
    return texts, name


def _seed_active_windows(
    runner: Any, unit: Any, evidence: Any, weak_top: float,
    threshold: float, window_tokens: int, seen: set[str],
) -> tuple[list[Any], list[Any]]:  # fmt: skip
    """Measure cropped top and weak-band examples standalone into active buckets.

    Args:
        runner: Loaded model hook runner.
        unit: Resolved unit handle.
        evidence: Scan evidence holding ``top_examples`` and ``weak_band_examples``.
        weak_top: Activation boundary separating top from weak-band windows.
        threshold: Active activation line.
        window_tokens: Token length of each cropped window.
        seen: Mutable set of window texts already observed.

    Returns:
        Tuple ``(top_bucket, weak_bucket)`` of measured windows.
    """
    seed_texts: list[str] = []
    for ex in (*evidence.top_examples, *getattr(evidence, "weak_band_examples", ())):
        snippet = crop_example(ex, window_tokens).strip()
        if snippet and snippet not in seen:
            seen.add(snippet)
            seed_texts.append(snippet)
    top_bucket: list[Any] = []
    weak_bucket: list[Any] = []
    if not seed_texts:
        return top_bucket, weak_bucket
    for window in measure_windows(runner, seed_texts, unit, batch_size=SIMULATE_BATCH_SIZE):
        if window.peak >= weak_top:
            top_bucket.append(window)
        elif window.peak >= threshold:
            weak_bucket.append(window)
    return top_bucket, weak_bucket


def _fill_corpus_buckets(
    runner: Any, unit: Any, corpus_texts: Sequence[str], weak_top: float,
    threshold: float, targets: tuple[int, int, int], top_bucket: list[Any],
    weak_bucket: list[Any], window_tokens: int, max_windows: int,
    seen: set[str], rng: random.Random,
) -> list[Any]:  # fmt: skip
    """Scan shuffled corpus windows into top, weak-band and random inactive buckets.

    Args:
        runner: Loaded model hook runner.
        unit: Resolved unit handle.
        corpus_texts: Corpus documents to cut into fixed-length windows.
        weak_top: Activation boundary separating top from weak-band windows.
        threshold: Active activation line.
        targets: Target counts ``(target_top, target_weak, target_active)``.
        top_bucket: Mutable list receiving top-activating windows.
        weak_bucket: Mutable list receiving weak-band windows.
        window_tokens: Token length of each window.
        max_windows: Maximum candidate corpus windows to measure.
        seen: Set of window texts already taken from evidence seeds.
        rng: Deterministic RNG used to shuffle candidates.

    Returns:
        List of measured inactive windows from the corpus stream.
    """
    target_top, target_weak, target_active = targets
    inactive_bucket: list[Any] = []
    candidates = list(
        dict.fromkeys(t for t in cut_windows(runner, corpus_texts, window_tokens) if t not in seen)
    )
    # Shuffle once upfront so early stopping keeps every bucket an unbiased sample.
    rng.shuffle(candidates)
    for start in range(0, min(len(candidates), max_windows), SCAN_CHUNK_SIZE):
        if (
            len(top_bucket) >= target_top
            and len(weak_bucket) >= target_weak
            and len(inactive_bucket) >= target_active
        ):
            break
        batch = candidates[start : start + SCAN_CHUNK_SIZE]
        for window in measure_windows(runner, batch, unit, batch_size=SIMULATE_BATCH_SIZE):
            if window.peak >= weak_top:
                top_bucket.append(window)
            elif window.peak >= threshold:
                weak_bucket.append(window)
            else:
                inactive_bucket.append(window)
    return inactive_bucket


def _balance_buckets(
    top_bucket: list[Any], weak_bucket: list[Any], inactive_bucket: list[Any],
    target_active: int, threshold: float, rng: random.Random,
) -> tuple[list[dict[str, Any]], int, int, int]:  # fmt: skip
    """Combine top, weak-band and random inactive buckets into one balanced list.

    Args:
        top_bucket: Measured top-activating windows.
        weak_bucket: Measured weak-band windows.
        inactive_bucket: Measured random inactive windows.
        target_active: Target number of active windows (half of total).
        threshold: Active activation line.
        rng: Deterministic RNG used to shuffle the final window order.

    Returns:
        Tuple ``(rows, n_top, n_weak, n_inactive)``.
    """
    target_top = target_active // 2
    target_weak = target_active - target_top
    chosen_top = list(top_bucket[:target_top])
    chosen_weak = list(weak_bucket[:target_weak])
    shortfall = target_active - len(chosen_top) - len(chosen_weak)
    extra_weak = weak_bucket[len(chosen_weak) : len(chosen_weak) + shortfall]
    chosen_weak.extend(extra_weak)
    shortfall -= len(extra_weak)
    chosen_top.extend(top_bucket[len(chosen_top) : len(chosen_top) + shortfall])

    n_active = len(chosen_top) + len(chosen_weak)
    chosen_inactive = inactive_bucket[: n_active if n_active else target_active]
    rows: list[dict[str, Any]] = []
    groups = (("top", chosen_top), ("weak_band", chosen_weak), ("inactive", chosen_inactive))
    for bucket, group in groups:
        for window in group:
            rows.append({
                "text": window.text, "tokens": list(window.tokens),
                "peak": round(window.peak, 5), "active": window.peak >= threshold,
                "bucket": bucket,
            })  # fmt: skip
    rng.shuffle(rows)
    return rows, len(chosen_top), len(chosen_weak), len(chosen_inactive)


def sample_scan_windows(
    runner: Any,
    evidence: Any,
    policy: Any,
    *,
    corpus_path: Path | None = None,
    texts: Sequence[str] | None = None,
    n_windows: int = DEFAULT_SIMULATE_WINDOWS,
    window_tokens: int = SIMULATE_WINDOW_TOKENS,
    max_windows: int = DEFAULT_MAX_SCAN_WINDOWS,
    seed: int = 0,
) -> dict[str, Any]:
    """Sample balanced held-in scan windows (top, weak band, random inactive) for one unit.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence naming the unit and holding its top examples.
        policy: Review policy giving the active threshold fraction.
        corpus_path: Optional corpus path overriding weekly/built-in lookup.
        texts: Optional preloaded corpus texts (skips reading from disk).
        n_windows: Target total window count (half active, half inactive).
        window_tokens: Token length of each measured window.
        max_windows: Maximum candidate corpus windows to measure.
        seed: Deterministic RNG seed for shuffling candidates and window order.

    Returns:
        Dictionary with ``windows``, bucket counts, ``corpus``, ``scale`` and ``threshold``.

    Raises:
        click.ClickException: When ``evidence`` has no positive max activation.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> sample_scan_windows(None, SimpleNamespace(top_examples=[]), ReviewPolicy())
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The evidence has no positive max activation.
    """
    from openinterpretability.harness.units import submission_unit

    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise click.ClickException("The evidence has no positive max activation.")
    unit = submission_unit(evidence)
    threshold, weak_top = policy.activation_threshold * scale, WEAK_BAND_TOP * scale
    target_active = max(1, n_windows // 2)
    targets = (target_active // 2, target_active - target_active // 2, target_active)
    rng, seen = random.Random(seed), set()
    corpus_texts, corpus_name = (
        resolve_scan_corpus(evidence, corpus_path) if texts is None else (list(texts), "provided")
    )
    top_bucket, weak_bucket = _seed_active_windows(
        runner, unit, evidence, weak_top, threshold, window_tokens, seen
    )
    inactive_bucket = _fill_corpus_buckets(
        runner, unit, corpus_texts, weak_top, threshold, targets,
        top_bucket, weak_bucket, window_tokens, max_windows, seen, rng,
    )  # fmt: skip
    rows, n_top, n_weak, n_inactive = _balance_buckets(
        top_bucket, weak_bucket, inactive_bucket, target_active, threshold, rng
    )
    return {
        "unit": str(evidence.identifier), "corpus": corpus_name, "scale": scale,
        "threshold": threshold, "n_top": n_top, "n_weak": n_weak,
        "n_inactive": n_inactive, "windows": rows,
    }  # fmt: skip
