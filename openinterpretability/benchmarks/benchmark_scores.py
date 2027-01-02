"""Score the explanations of a benchmark split (docs/benchmark.md).

A judge applies each explanation to its unit's probes. The unit's score is the balanced
accuracy of the judge's labels against the measured ones. The split's score is the mean
over its units. :mod:`openinterpretability.benchmarks.benchmark` freezes the units and reads the
labels.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from openinterpretability.benchmarks.benchmark_helpers import _bootstrap, _class_rate, _mean
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.core.stats import balanced_accuracy

if TYPE_CHECKING:
    from openinterpretability.benchmarks.benchmark import Unit

CHANCE = 0.5  # the score of a unit that has no explanation
# A unit whose judge listed this share of its texts or more is flagged (issue #3303). An
# injection that makes the judge list every text would look like that.
LISTED_ALL_SHARE = 0.9


def shuffled(probes: Sequence[dict], slug: str) -> list[dict]:
    """``probes`` in an order fixed by ``slug``, so that no label shows in the order.

    Args:
        probes: Probe dictionaries for one unit.
        slug: Unit slug used to seed the deterministic shuffle.

    Returns:
        The probes, as a new list.

    Examples:
        The order that the probes come in does not matter:

        >>> probes = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
        >>> shuffled(probes, "m/L0/N1") == shuffled(probes[::-1], "m/L0/N1")
        True
    """
    out = sorted(probes, key=lambda p: p["text"])
    random.Random(slug).shuffle(out)
    return out


def unit_score(
    probes: Sequence[dict], predicted: Sequence[bool], cluster_threshold: float
) -> dict[str, float | int | None]:
    """Balanced accuracy of ``predicted`` against the probes' labels.

    Near-duplicate probes count once, as in the review (docs/PROTOCOL.md §4). The row also
    gives ``listed_share``, the share of texts that the judge listed (issue #3303).

    Args:
        probes: Measured probe rows for one unit, aligned with ``predicted``.
        predicted: Judge active/inactive predictions aligned with ``probes``.
        cluster_threshold: Similarity threshold for collapsing near-duplicate probes.

    Returns:
        The unit's row: the accuracies, the rates and the number of probes.

    Examples:
        >>> probes = [{"text": "in May", "active": True}, {"text": "a red car", "active": False}]
        >>> found = unit_score(probes, [True, True], cluster_threshold=0.9)
        >>> found["balanced_accuracy"], found["sensitivity"], found["specificity"]
        (0.5, 1.0, 0.0)
    """
    inactive = _class_rate(probes, predicted, False, cluster_threshold)
    active = _class_rate(probes, predicted, True, cluster_threshold)
    return {
        "balanced_accuracy": round(balanced_accuracy(inactive, active), 6),
        "listed_share": round(sum(predicted) / len(predicted), 6) if predicted else None,
        "specificity": None if inactive.rate is None else round(inactive.rate, 6),
        "sensitivity": None if active.rate is None else round(active.rate, 6),
        "active_probes": active.raw,
        "inactive_probes": inactive.raw,
    }


def summarize(
    rows: Sequence[dict], units: Sequence[Unit], seed: int = 0, split_units: int | None = None
) -> dict:
    """The split's score: mean balanced accuracy over every unit, chance where missing.

    A unit without an explanation scores :data:`CHANCE`, so leaving hard units out does not
    raise the mean. The interval is a bootstrap over units. ``split_units`` is the size of
    the whole split, when ``units`` are only part of it.

    ``listed_nearly_all`` names the units whose judge listed at least
    :data:`LISTED_ALL_SHARE` of the texts. An explanation that tells the judge to list
    every text would look like that. Rows from before ``listed_share`` existed are skipped.

    Args:
        rows: Per-unit score dictionaries returned by :func:`score`.
        units: Benchmark units evaluated in this summary.
        seed: Random seed for the bootstrap confidence interval.
        split_units: Total unit count of the full split, or ``None`` to use ``len(units)``.

    Returns:
        The summary.

    Examples:
        The unit with no explanation scores at chance:

        >>> from types import SimpleNamespace
        >>> units = [SimpleNamespace(unit="a", model="m"), SimpleNamespace(unit="b", model="m")]
        >>> found = summarize([{"unit": "a", "balanced_accuracy": 1.0}], units)
        >>> found["explained"], found["mean_balanced_accuracy"]
        (1, 0.75)
    """
    scored = {r["unit"]: r["balanced_accuracy"] for r in rows}
    values = [scored.get(u.unit, CHANCE) for u in units]
    summary = {
        "units": len(units),
        "explained": sum(u.unit in scored for u in units),
        "mean_balanced_accuracy": _mean(values),
        "ci95": _bootstrap(values, seed),
        "per_model": {},
        "split_units": len(units) if split_units is None else split_units,
        "listed_nearly_all": sorted(
            r["unit"] for r in rows if (r.get("listed_share") or 0) >= LISTED_ALL_SHARE
        ),
    }
    for model in sorted({u.model for u in units}):
        mine = [scored.get(u.unit, CHANCE) for u in units if u.model == model]
        summary["per_model"][model] = {"units": len(mine), "mean_balanced_accuracy": _mean(mine)}
    return summary


def score(
    probes_by_unit: dict[str, list[dict]],
    explanations: dict[str, str],
    judge: Callable[[str, str, list[str]], list[bool] | None],
    *,
    done: dict[str, dict] | None = None,
    cluster_threshold: float = ReviewPolicy().probe_cluster_threshold,
    on_row: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Score each explained unit; ``judge(unit, explanation, texts)`` says which texts fire.

    Units in ``done`` (from an earlier, interrupted run) are not judged again. A judge that
    has no answer yet returns ``None``. Then the unit is left out of the rows, and a later
    run scores it.

    Args:
        probes_by_unit: Mapping from unit slug to measured probe dictionaries.
        explanations: Mapping from unit slug to the explanation text to judge.
        judge: Callable taking ``(slug, explanation, texts)`` and returning predictions or ``None``.
        done: Previously scored rows keyed by unit slug to reuse without re-judging.
        cluster_threshold: Similarity threshold for collapsing near-duplicate probes.
        on_row: Optional callback invoked with each newly scored row.

    Returns:
        One row for each scored unit, in slug order.

    Examples:
        >>> rows = [{"text": "in May", "active": True}, {"text": "a car", "active": False}]
        >>> judge = lambda unit, explanation, texts: ["May" in text for text in texts]
        >>> [row["balanced_accuracy"] for row in score({"a": rows}, {"a": "Months."}, judge)]
        [1.0]
    """
    rows = []
    for slug in sorted(probes_by_unit):
        if slug not in explanations:
            continue
        if done and slug in done:
            rows.append(done[slug])
            continue
        probes = shuffled(probes_by_unit[slug], slug)
        predicted = judge(slug, explanations[slug], [p["text"] for p in probes])
        if predicted is None:
            continue
        row = {"unit": slug, **unit_score(probes, predicted, cluster_threshold)}
        rows.append(row)
        if on_row:
            on_row(row)
    return rows
