"""The rules of #3960 that ``replay_draws.py replay`` tests: a stop rule and Kelly's.

Both take a predicted chance for each pilot attempt. The stop rule drops a target before its
next attempt when the chance is below a floor. Kelly's rule draws the target with the largest
Kelly fraction, and it stops when no target has a positive one.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from types import SimpleNamespace

import click

KELLY = ("kelly", "kelly_q25", "kelly_fractional", "value_q25", "kelly_order")


def replay_stops(result: dict, run: Callable, predicted: dict, floors, seeds: int) -> None:
    """Replay the stop rule at each floor, and add each summary to ``result["rules"]``.

    Args:
        result: The replay's result, with ``goal`` set.
        run: ``run(seed, **rules)``, one replay of the pilot.
        predicted: The chance of each pilot attempt, by unit.
        floors: The floors.
        seeds: The seeds.
    """
    for floor in floors:
        counts, reach = [], []
        for seed in range(seeds):
            n, trace = run(seed, skip=stop_rule(predicted, floor))
            counts.append(n if n is not None else len(trace))
            reach.append(trace[-1] if trace else result["start"])
        summary = dict(floor=floor, median=statistics.median(counts),
                       reached=sum(r >= result["goal"] for r in reach), seeds=seeds,
                       coverage=statistics.median(reach))  # fmt: skip
        result["rules"][f"skip_below_{floor}"] = summary | {"counts": counts, "reach": reach}
        click.echo(f"skip below {floor}: {summary}")


def replay_kelly(result: dict, run: Callable, beliefs: dict, odds, rates, cost: float,
                 variants, seeds: int) -> None:  # fmt: skip
    """Replay each Kelly rule at each rate, and add each summary to ``result["rules"]``.

    Args:
        result: The replay's result, with ``goal`` set.
        run: ``run(seed, **rules)``, one replay of the pilot.
        beliefs: The ``[p, alpha, beta]`` of each pilot attempt, by unit.
        odds: ``VerifyOdds``, for an attempt with no prediction.
        rates: The dollars per unit of coverage.
        cost: The dollars per experiment.
        variants: The rules of :data:`KELLY`; all with none.
        seeds: The seeds.
    """
    for dollars in rates:
        for variant in variants or KELLY:
            counts, reach, traces = [], [], []
            for seed in range(seeds):
                score = kelly_score("kelly" if variant == "kelly_order" else variant,
                                    beliefs, odds, dollars, cost)  # fmt: skip
                n, trace = run(seed, rule="score", score=score, stop=variant != "kelly_order")
                counts.append(n if n is not None else len(trace))
                reach.append(trace[-1] if trace else result["start"])
                traces.append(trace)
            summary = dict(rate=dollars, variant=variant, median=statistics.median(counts),
                           dollars=statistics.median(counts) * cost,
                           reached=sum(r >= result["goal"] for r in reach), seeds=seeds,
                           coverage=statistics.median(reach))  # fmt: skip
            result["rules"][f"{variant}_{dollars:g}"] = summary | {
                "counts": counts, "reach": reach, "traces": traces}  # fmt: skip
            click.echo(f"{variant} at ${dollars:g}/coverage: {summary}")


def kelly_score(  # long-function: two closures, each documented
    variant: str, predicted: dict, odds, rate: float, cost: float
) -> Callable:
    """A unit's score by the Kelly criterion, for ``simulate(rule="score")`` (#3960).

    The bet stakes ``cost`` dollars on the unit's next attempt. If it verifies, it returns
    the unit's coverage gain times ``rate`` dollars. So the net odds are ``b = (v - c) / c``,
    and Kelly's fraction is ``f = p - (1 - p) / b``. A unit worth no more than its cost
    scores -1. The chance ``p`` is the calibrated prediction of a pilot attempt, as
    ``[p, alpha, beta]``. An attempt that the pilot didn't make gets ``odds``'s rate, with
    a concentration of 20, as the calibrated Betas have.

    - ``kelly`` uses the Beta's mean. ``kelly_order`` is the same, without the stop.
    - ``kelly_q25`` uses its 25th percentile.
    - ``kelly_fractional`` scales ``kelly`` by ``mean² / (mean² + variance)``.
    - ``value_q25`` is the expected value per dollar at the 25th percentile: ``(p v - c) / c``.

    Args:
        variant: One of :data:`KELLY`.
        predicted: ``{slug: [[p, alpha, beta] of each counted pilot attempt]}``.
        odds: ``VerifyOdds``, for an attempt with no prediction.
        rate: Dollars per unit of coverage.
        cost: Dollars per experiment.

    Returns:
        A function of a replay unit.

    Examples:
        >>> u = SimpleNamespace(slug="u", gain=0.05, observed=[["VERIFIED", 1.0, True]], attempts=0)
        >>> round(kelly_score("kelly", {"u": [[0.6, 12.0, 8.0]]}, None, 140.0, 1.57)(u), 3)
        0.484
        >>> round(kelly_score("kelly", {"u": [[0.6, 12.0, 8.0, 2.0]]}, None, 140.0, 1.57)(u), 3)
        0.275
    """
    from scipy.stats import beta as beta_dist
    # A pilot attempt has a calibrated chance; any other gets the strata's rate.

    def chance(unit: SimpleNamespace) -> tuple[float, ...]:
        """The unit's next attempt's ``(p, alpha, beta)``.

        Args:
            unit: The target.
        """
        index = sum(1 for o in unit.observed[: unit.attempts] if o[2])
        own = predicted.get(unit.slug, [])
        if (
            unit.attempts < len(unit.observed)
            and unit.observed[unit.attempts][2]
            and index < len(own)
        ):
            return tuple(own[index])  # a fourth entry, if any, is the expected attempts
        p = odds.chance(unit.slug, SimpleNamespace(history=unit.history))
        return p, 20 * p, 20 * (1 - p), 1.0

    def value(unit: SimpleNamespace) -> float:
        """The unit's score.

        Args:
            unit: The target.
        """
        mean, a, b, *rest = chance(unit)
        stake = cost * (rest[0] if rest else 1.0)  # a unit-level chance stakes every attempt
        v = (unit.gain or 0.0) * rate
        p = beta_dist.ppf(0.25, a, b) if variant in ("kelly_q25", "value_q25") else mean
        if variant == "value_q25":
            return (p * v - stake) / stake
        if v <= stake:
            return -1.0
        f = p - (1 - p) / ((v - stake) / stake)
        if variant == "kelly_fractional":
            var = a * b / ((a + b) ** 2 * (a + b + 1))
            f *= mean**2 / (mean**2 + var)
        return f

    return value


def stop_rule(predicted: dict, floor: float) -> Callable:
    """Whether to drop a unit before its next attempt: its predicted chance is below ``floor``.

    Only an attempt that the pilot made has a prediction, so a unit past the pilot's
    attempts is never dropped.

    Args:
        predicted: ``{slug: [chance of each counted pilot attempt, in order]}``.
        floor: The threshold.

    Returns:
        A function of a replay unit.

    Examples:
        >>> tried = [["NEEDS_REVISION", 0.5, True], ["VERIFIED", 1.0, True]]
        >>> unit = SimpleNamespace(slug="u", observed=tried, attempts=1)
    >>> stop_rule({"u": [0.4, 0.05]}, 0.1)(unit), stop_rule({"u": [0.4, 0.05]}, 0.01)(unit)
    (True, False)
    """

    def drop(unit: SimpleNamespace) -> bool:
        """Whether ``unit``'s next attempt is predicted below the floor.

        Args:
            unit: The target.
        """
        if unit.attempts >= len(unit.observed) or not unit.observed[unit.attempts][2]:
            return False
        index = sum(1 for o in unit.observed[: unit.attempts] if o[2])
        chances = predicted.get(unit.slug, [])
        return index < len(chances) and chances[index] < floor

    return drop
