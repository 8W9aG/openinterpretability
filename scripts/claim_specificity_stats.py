"""Scores and statistics for ``scripts/claim_specificity_calibration.py`` (#9209)."""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import combinations
from typing import Any

import numpy as np
from draft_simulator_stats import _predictor_suite, _quartiles, _ranks, _spearman

MIN_BAND = 20  # the fewest windows in the claimed band
RESAMPLES = 2000  # bootstrap resamples of the units
SPECIFICITY_GAP = 0.05  # the smallest difference that makes one explanation the better one
PRIMARY = "precision"
SCORES = (PRIMARY, "recall", "lift", "cosine_auroc")


def rank_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Return the AUROC from ranks, which is fast enough for thousands of windows.

    Args:
        scores: One score for each window.
        labels: Whether each window fires.

    Returns:
        The AUROC, with ties as half, or None when the windows have one class.
    """
    pos = int(labels.sum())
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    ranks = np.array(_ranks(scores.tolist()))
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def band_scores(cosine: np.ndarray, fires: np.ndarray) -> dict[str, float] | None:
    """Return the estimate for one explanation, from every window of the corpus.

    Args:
        cosine: The cosine of each window with the explanation.
        fires: Whether the unit fires on each window.

    Returns:
        The band's size, the base rate and each of :data:`SCORES`. None when no window
        fires, or when every window does.
    """
    area = rank_auroc(cosine, fires)
    if area is None:
        return None
    active = int(fires.sum())
    band = np.argsort(-cosine, kind="stable")[: max(MIN_BAND, active)]
    hits = int(fires[band].sum())
    base = active / len(fires)
    precision = hits / len(band)
    return {
        "band": len(band), "base_rate": base, "precision": precision,
        "recall": hits / active, "lift": precision - base, "cosine_auroc": area,
    }  # fmt: skip


def interval(
    rows: list[dict[str, Any]], statistic: Callable[[list[dict[str, Any]]], float | None]
) -> list[float]:
    """Return the 95% bootstrap interval of ``statistic``, with units resampled whole.

    Args:
        rows: The scored records, each with its ``unit_dir``.
        statistic: The number to compute on one resample. None drops the resample.

    Returns:
        The 2.5th and 97.5th percentiles.
    """
    units: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        units[row["unit_dir"]].append(row)
    groups, rng = list(units.values()), random.Random(9209)
    draws = (
        statistic([r for g in rng.choices(groups, k=len(groups)) for r in g])
        for _ in range(RESAMPLES)
    )
    low, high = np.percentile([d for d in draws if d is not None], [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def correlation(rows: list[dict[str, Any]], key: str) -> float:
    """Return the Spearman correlation of one score with the reviewer's specificity.

    Args:
        rows: The scored records.
        key: The score.
    """
    return _spearman([r[key] for r in rows], [r["specificity"] for r in rows])[0]


def unit_accuracies(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Return how often ``key`` ranks the more specific explanation of a unit higher.

    Only explanations with the same corpus are compared, so both see the same windows.

    Args:
        rows: The scored records.
        key: The score.

    Returns:
        One row for each unit with a pair to compare: its ``unit_dir``, its number of
        ``pairs`` and its ``accuracy``, with a tie as half.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["unit_dir"], row["corpus_week"]].append(row)
    wins: dict[str, list[float]] = defaultdict(list)
    for (unit, _), group in groups.items():
        for a, b in combinations(group, 2):
            gap = a["specificity"] - b["specificity"]
            if a["explanation"] == b["explanation"] or abs(gap) < SPECIFICITY_GAP:
                continue
            better, worse = (a, b) if gap > 0 else (b, a)
            wins[unit].append((better[key] > worse[key]) + 0.5 * (better[key] == worse[key]))
    return [
        {"unit_dir": unit, "pairs": len(won), "accuracy": statistics.mean(won)}
        for unit, won in wins.items()
    ]


def mean_accuracy(units: Sequence[dict[str, Any]]) -> float:
    """Return the mean accuracy of the rows of :func:`unit_accuracies`.

    Args:
        units: One row for each unit.
    """
    return statistics.mean(u["accuracy"] for u in units)


def evaluate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Return how well one score predicts the review, across records and within a unit.

    Args:
        rows: The scored records.
        key: The score.
    """
    units = unit_accuracies(rows, key)
    return _predictor_suite(rows, (key,))[0] | {
        "spearman_interval": interval(rows, lambda sample: correlation(sample, key)),
        "within_units": len(units),
        "within_pairs": sum(u["pairs"] for u in units),
        "within_accuracy": round(mean_accuracy(units), 4),
        "within_interval": interval(units, mean_accuracy),
    }


def by_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the primary score's correlation with specificity for each model.

    Args:
        rows: The scored records.
    """
    models: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        models[row["model"]].append(row)
    return [
        {
            "model": model, "records": len(group), "units": len({r["unit_dir"] for r in group}),
            "mean_precision": round(statistics.mean(r[PRIMARY] for r in group), 4),
            "spearman_specificity": round(correlation(group, PRIMARY), 4),
            "spearman_interval": interval(group, lambda sample: correlation(sample, PRIMARY)),
        }
        for model, group in sorted(models.items())
    ]  # fmt: skip


def base_rate_control(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return how much of the primary score is only the unit's base rate.

    This check is post hoc: it was added to explain the primary score's negative correlation.
    It is not part of the decision rule.

    Args:
        rows: The scored records.

    Returns:
        The base rate's own evaluation, its rank correlation with the primary score, and the
        primary score's partial rank correlation with specificity at a fixed base rate.
    """
    base, primary = [r["base_rate"] for r in rows], [r[PRIMARY] for r in rows]
    with_base, _ = _spearman(primary, base)
    with_specificity, base_specificity = correlation(rows, PRIMARY), correlation(rows, "base_rate")
    rest = (1 - with_base**2) * (1 - base_specificity**2)
    partial = (with_specificity - with_base * base_specificity) / rest**0.5
    return {
        "base_rate": evaluate(rows, "base_rate"),
        "spearman_precision_base_rate": round(with_base, 4),
        "partial_spearman_specificity": round(partial, 4),
    }


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the whole calibration, with the three checks of the decision rule.

    The rule was posted on #9209 before any number was computed.

    Args:
        rows: The scored records. Those that Jev also answered have ``jev_auroc``.
    """
    shared = [r for r in rows if "jev_auroc" in r]
    scores = {key: evaluate(rows, key) for key in SCORES}
    on_shared = {
        key: evaluate(shared, key) for key in (*SCORES, "cosine_auroc_jev_windows", "jev_auroc")
    }
    primary = scores[PRIMARY]
    checks = {
        "across_records": primary["spearman_interval"][0] > 0,
        "within_unit": primary["within_interval"][0] > 0.5,
        "at_least_jev": correlation(shared, PRIMARY) >= correlation(shared, "jev_auroc"),
    }
    return {
        "records": len(rows), "units": len({r["unit_dir"] for r in rows}),
        "verdicts": {
            s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})
        },
        "median_base_rate": round(statistics.median(r["base_rate"] for r in rows), 4),
        "median_band": statistics.median(r["band"] for r in rows),
        "median_precision": round(statistics.median(r[PRIMARY] for r in rows), 4),
        "checks": checks, "passes": all(checks.values()), "scores": scores,
        "shared_with_jev": {
            "records": len(shared), "units": len({r["unit_dir"] for r in shared}),
            "scores": on_shared,
        },
        "post_hoc": base_rate_control(rows),
        "quartiles_precision": _quartiles(rows, PRIMARY), "by_model": by_model(rows),
    }  # fmt: skip
