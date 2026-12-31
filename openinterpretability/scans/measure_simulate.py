"""Score draft explanations with Jev on held-in scan windows (#9220).

This module draws a balanced sample of held-in scan windows for one unit.
The sample mixes top examples, weak-band windows and random inactive windows.
It asks Jev one detection question per window in one batched call.
The returned AUROC and balanced accuracy rank candidate drafts during proposal.
They never enter a review gate, a verdict or an archived record.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click

from openinterpretability.agents import jev
from openinterpretability.agents.judge import TaskWindow
from openinterpretability.harness.explanation_scores import auroc
from openinterpretability.scans.measure_simulate_windows import (
    DEFAULT_MAX_SCAN_WINDOWS,
    DEFAULT_SIMULATE_WINDOWS,
    SCAN_CHUNK_SIZE,
    SIMULATE_BATCH_SIZE,
    SIMULATE_WINDOW_TOKENS,
    _balance_buckets,
    _fill_corpus_buckets,
    _seed_active_windows,
    crop_example,
    resolve_scan_corpus,
    sample_scan_windows,
)

__all__ = [
    "DEFAULT_MAX_SCAN_WINDOWS",
    "DEFAULT_SIMULATE_WINDOWS",
    "SCAN_CHUNK_SIZE",
    "SIMULATE_BATCH_SIZE",
    "SIMULATE_WINDOW_TOKENS",
    "_balance_buckets",
    "_fill_corpus_buckets",
    "_seed_active_windows",
    "crop_example",
    "format_simulation_report",
    "resolve_scan_corpus",
    "sample_scan_windows",
    "simulate_explanation",
    "simulate_windows",
]


def _bucket_recall(
    probs: Sequence[float],
    windows: Sequence[dict[str, Any]],
    bucket: str,
    threshold: float,
) -> float | None:
    """Return recall at ``threshold`` for windows belonging to ``bucket``.

    Args:
        probs: Jev firing probabilities, one per window.
        windows: Sampled window dictionaries carrying a ``bucket`` key.
        bucket: Target bucket name (for example ``"top"`` or ``"weak_band"``).
        threshold: Probability cutoff for predicting active.

    Returns:
        Recall rounded to 4 decimals, or ``None`` when ``bucket`` is empty.
    """
    hits = [p >= threshold for p, w in zip(probs, windows, strict=True) if w["bucket"] == bucket]
    return round(sum(hits) / len(hits), 4) if hits else None


def _score_probs(
    probs: Sequence[float],
    windows: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, float | None]:
    """Return AUROC, balanced accuracy, TPR, specificity and bucket recalls.

    Args:
        probs: Jev firing probabilities, one per window.
        windows: Sampled window dictionaries with ``active`` and ``bucket`` keys.
        threshold: Probability cutoff for balanced accuracy and recalls.

    Returns:
        Dictionary of simulation metrics rounded to 4 decimals.
    """
    labels = [bool(w["active"]) for w in windows]
    pos = [p >= threshold for p, y in zip(probs, labels, strict=True) if y]
    neg = [p < threshold for p, y in zip(probs, labels, strict=True) if not y]
    tpr = round(sum(pos) / len(pos), 4) if pos else None
    spec = round(sum(neg) / len(neg), 4) if neg else None
    rates = [r for r in (tpr, spec) if r is not None]
    ba = round(sum(rates) / len(rates), 4) if rates else None
    roc = auroc(probs, labels)
    return {
        "auroc": None if roc is None else round(roc, 4),
        "balanced_accuracy": ba,
        "true_positive_rate": tpr,
        "specificity": spec,
        "top_recall": _bucket_recall(probs, windows, "top", threshold),
        "weak_band_recall": _bucket_recall(probs, windows, "weak_band", threshold),
    }


def simulate_windows(
    evidence: Any,
    explanation: str,
    sample: dict[str, Any],
    *,
    model: str = jev.MODEL,
    threshold: float = jev.SIMULATION_THRESHOLD,
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score ``explanation`` against pre-sampled held-in scan windows in one Jev call.

    Args:
        evidence: Scan evidence naming the unit.
        explanation: Candidate natural-language explanation to simulate.
        sample: Window sample from :func:`sample_scan_windows`.
        model: TypeSafe Jev model identifier.
        threshold: Probability cutoff for balanced accuracy (default ``SIMULATION_THRESHOLD``).
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        Dictionary containing AUROC, balanced accuracy, TPR, specificity, bucket recalls
        and sample metadata.

    Examples:
        >>> empty = {"unit": "m L0/N0+", "corpus": "d", "n_top": 0, "n_weak": 0,
        ...          "n_inactive": 0, "windows": []}
        >>> simulate_windows(None, "fires", empty)["auroc"] is None
        True
    """
    windows = sample["windows"]
    base: dict[str, Any] = {
        "unit": sample["unit"], "explanation": explanation, "model": model,
        "threshold": threshold, "corpus": sample["corpus"], "n_windows": len(windows),
        "n_active": sample["n_top"] + sample["n_weak"], "n_inactive": sample["n_inactive"],
        "n_top": sample["n_top"], "n_weak": sample["n_weak"],
    }  # fmt: skip
    if not windows:
        return base | dict.fromkeys(
            ("auroc", "balanced_accuracy", "true_positive_rate", "specificity",
             "top_recall", "weak_band_recall"),
            None,
        )  # fmt: skip
    task_windows = [TaskWindow(text=w["text"], tokens=w["tokens"]) for w in windows]
    payload = jev.build_payload(
        model, explanation, task_windows, "detection", evidence.identifier.noun
    )
    probs = jev.ask(model, payload, "proposer", transport)
    return base | _score_probs(probs, windows, threshold)


def simulate_explanation(
    runner: Any,
    evidence: Any,
    explanation: str,
    policy: Any,
    *,
    corpus_path: Path | None = None,
    texts: Sequence[str] | None = None,
    n_windows: int = DEFAULT_SIMULATE_WINDOWS,
    window_tokens: int = SIMULATE_WINDOW_TOKENS,
    max_windows: int = DEFAULT_MAX_SCAN_WINDOWS,
    seed: int = 0,
    model: str = jev.MODEL,
    threshold: float = jev.SIMULATION_THRESHOLD,
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Sample held-in scan windows and score ``explanation`` in one batched Jev call.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence naming the unit and holding its top examples.
        explanation: Candidate natural-language explanation to simulate.
        policy: Review policy giving the active threshold fraction.
        corpus_path: Optional corpus path overriding weekly/built-in lookup.
        texts: Optional preloaded corpus texts.
        n_windows: Target total window count (half active, half inactive).
        window_tokens: Token length of each measured window.
        max_windows: Maximum candidate corpus windows to measure.
        seed: Deterministic RNG seed for sampling and window shuffling.
        model: TypeSafe Jev model identifier.
        threshold: Probability cutoff for balanced accuracy.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        Simulation report dictionary with AUROC, balanced accuracy and bucket recalls.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> simulate_explanation(None, SimpleNamespace(top_examples=[]), "x", ReviewPolicy())
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The evidence has no positive max activation.
    """
    sample = sample_scan_windows(
        runner,
        evidence,
        policy,
        corpus_path=corpus_path,
        texts=texts,
        n_windows=n_windows,
        window_tokens=window_tokens,
        max_windows=max_windows,
        seed=seed,
    )
    return simulate_windows(
        evidence,
        explanation,
        sample,
        model=model,
        threshold=threshold,
        transport=transport,
    )


def _fmt(value: float | None) -> str:
    """Format an optional score to two decimals, or ``"n/a"`` when missing.

    Args:
        value: Score between 0 and 1, or ``None``.

    Returns:
        Two-decimal string or ``"n/a"``.
    """
    return "n/a" if value is None else f"{value:.2f}"


def format_simulation_report(report: dict[str, Any]) -> str:
    """Return ``report`` from :func:`simulate_explanation` as readable lines.

    Args:
        report: Simulation report dictionary.

    Returns:
        Human-readable summary lines for CLI output.

    Examples:
        >>> rep = {
        ...     "unit": "m L1/N2+", "corpus": "demo", "model": "typesafe/jev-latest",
        ...     "threshold": 0.45, "n_windows": 100, "n_active": 50, "n_inactive": 50,
        ...     "n_top": 25, "n_weak": 25, "auroc": 0.78, "balanced_accuracy": 0.70,
        ...     "true_positive_rate": 0.68, "specificity": 0.72,
        ...     "top_recall": 0.80, "weak_band_recall": 0.56,
        ... }
        >>> print(format_simulation_report(rep))
        m L1/N2+: Jev draft simulation (typesafe/jev-latest, threshold 0.45).
        Windows: 100 (25 top, 25 weak band, 50 inactive; corpus demo).
        AUROC 0.78  balanced accuracy 0.70  TPR 0.68  specificity 0.72
        Recall: top 0.80, weak band 0.56
    """
    lines = [
        f"{report['unit']}: Jev draft simulation ({report['model']}, "
        f"threshold {report['threshold']:g}).",
        f"Windows: {report['n_windows']} ({report['n_top']} top, {report['n_weak']} weak band, "
        f"{report['n_inactive']} inactive; corpus {report['corpus']}).",
        f"AUROC {_fmt(report['auroc'])}  "
        f"balanced accuracy {_fmt(report['balanced_accuracy'])}  "
        f"TPR {_fmt(report['true_positive_rate'])}  "
        f"specificity {_fmt(report['specificity'])}",
        f"Recall: top {_fmt(report['top_recall'])}, weak band {_fmt(report['weak_band_recall'])}",
    ]
    return "\n".join(lines)


def _run_simulate_mode(
    evidence_file: Path, explanation: str, policy: Any, as_json: bool,
    device: str, dtype: str, corpus: Path | None, windows: int, seed: int,
) -> None:  # fmt: skip
    """Validate ``explanation``, run Jev draft simulation, and print the report.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        explanation: Draft explanation text to simulate.
        policy: Review policy supplying the active threshold fraction.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.
        corpus: Optional scan corpus path.
        windows: Target held-in window count.
        seed: Deterministic RNG seed for sampling.

    Raises:
        click.UsageError: When ``explanation`` is blank.
        click.ClickException: When Jev fails or the evidence has no positive max activation.
    """
    from openinterpretability.cli.auditing.cli_measure import _echo_json, _load_evidence_runner
    from openinterpretability.core.exceptions import AgentError

    if not explanation.strip():
        raise click.UsageError("--simulate requires a non-empty explanation.")
    evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
    try:
        report = simulate_explanation(
            runner, evidence, explanation, policy,
            corpus_path=corpus, n_windows=windows, seed=seed,
        )  # fmt: skip
    except AgentError as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_json(report) if as_json else click.echo(format_simulation_report(report))
