"""Cohen's kappa between two raters, with its standard error, maximum and interval (#7412).

Every script that reports a kappa imports it from here. The equations are those of Cohen
(1960), reviewed in ``docs/literature/cohen-kappa.md``.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence

NORMAL_N = 100  # Cohen's smallest N for the normal approximation
Z = 1.96  # the normal quantile of a 95% interval
BOOT, SEED = 10_000, 7412


def shares(table: Mapping[tuple[Hashable, Hashable], int]) -> tuple[float, float, float]:
    """The observed, chance and largest possible agreement of two raters.

    Args:
        table: The number of items for each pair of labels, the first rater's label first.

    Returns:
        ``(p_o, p_e, p_oM)``. ``p_oM`` is the largest agreement that the raters' label
        shares allow.

    Examples:
        >>> shares({("a", "a"): 2, ("a", "b"): 1, ("b", "b"): 1})
        (0.75, 0.5, 0.75)
    """
    n = sum(table.values())
    first, second = Counter(), Counter()
    for (a, b), count in table.items():
        first[a] += count
        second[b] += count
    observed = sum(count for (a, b), count in table.items() if a == b) / n
    chance = sum(first[k] * second[k] for k in first) / n**2
    return observed, chance, sum(min(first[k], second[k]) for k in first) / n


def standard_error(observed: float, chance: float, n: int) -> float:
    """Cohen's standard error of kappa (Equation 7).

    Args:
        observed: The observed agreement, ``p_o``.
        chance: The agreement expected by chance, ``p_e``, below 1.
        n: The number of items.

    Returns:
        The standard error.

    Examples:
        >>> standard_error(0.5, 0.5, 25)
        0.2
    """
    return math.sqrt(observed * (1 - observed) / n) / (1 - chance)


def bootstrap_interval(table: Mapping[tuple[Hashable, Hashable], int]) -> list[float] | None:
    """A seeded 95% percentile interval of kappa, with the items drawn again.

    A draw in which both raters give one label to every item has no kappa, so it is left out.

    Args:
        table: The number of items for each pair of labels.

    Returns:
        ``[low, high]``, or ``None`` when no draw has a kappa.

    Examples:
        >>> bootstrap_interval({("a", "a"): 5, ("b", "b"): 5})
        [1.0, 1.0]
        >>> bootstrap_interval({("a", "a"): 5}) is None
        True
    """
    # Sorted, so that the order of the table's pairs doesn't change the draws.
    pairs = sorted((p for p in table if table[p]), key=repr)
    weights, n = [table[p] for p in pairs], sum(table.values())
    rng, draws = random.Random(SEED), []
    for _ in range(BOOT):
        observed, chance, _ = shares(Counter(rng.choices(pairs, weights, k=n)))
        if chance < 1:
            draws.append((observed - chance) / (1 - chance))
    if not draws:
        return None
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]


def kappa_of_table(table: Mapping[tuple[Hashable, Hashable], int]) -> dict:
    """Cohen's kappa from the counts of each pair of labels.

    The interval is kappa ± 1.96 standard errors for :data:`NORMAL_N` items or more. Below
    that, the normal approximation is poor, so it is a bootstrap interval.

    Args:
        table: The number of items for each pair of labels, the first rater's label first.

    Returns:
        ``n``, ``kappa`` (Equation 1), ``se`` (Equation 7), ``kappa_max`` (Equation 6),
        ``ci95`` and its ``method``. When both raters give one label to every item,
        Equation 1 has no value. Kappa is then 1.0 by convention, with no error or interval.

    Raises:
        ValueError: If the table has no items.

    Examples:
        >>> cohen = {(1, 1): 88, (1, 2): 14, (1, 3): 18, (2, 1): 10, (2, 2): 40,
        ...          (2, 3): 10, (3, 1): 2, (3, 2): 6, (3, 3): 12}  # his Table 2
        >>> row = kappa_of_table(cohen)
        >>> row["kappa"], row["kappa_max"], row["method"]
        (0.4915, 0.8305, 'normal')
    """
    n = sum(table.values())
    if n == 0:
        raise ValueError("kappa needs at least one item")
    observed, chance, largest = shares(table)
    if chance == 1:
        return {"n": n, "kappa": 1.0, "se": None, "kappa_max": 1.0, "ci95": None,
                "method": None}  # fmt: skip
    kappa, error = (observed - chance) / (1 - chance), standard_error(observed, chance, n)
    if n >= NORMAL_N:
        method, interval = "normal", [max(-1.0, kappa - Z * error), min(1.0, kappa + Z * error)]
    else:
        method, interval = "bootstrap", bootstrap_interval(table)
    return {"n": n, "kappa": round(kappa, 4), "se": round(error, 4),
            "kappa_max": round((largest - chance) / (1 - chance), 4),
            "ci95": [round(x, 4) for x in interval], "method": method}  # fmt: skip


def cohen_kappa(first: Sequence[Hashable], second: Sequence[Hashable]) -> dict:
    """Cohen's kappa between two raters' labels of the same items.

    Args:
        first: The first rater's labels.
        second: The second rater's labels, in the same order.

    Returns:
        The result of :func:`kappa_of_table`.

    Examples:
        >>> cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"])["kappa"]
        1.0
        >>> cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])["kappa"]
        0.0
    """
    return kappa_of_table(Counter(zip(first, second, strict=True)))
