"""Chances of a known quality for the pilot's attempts, to find the AUC that Kelly needs (#3960).

``replay_draws.py replay --calibrated`` ranks targets by Kelly's fraction, from a chance
for each pilot attempt. This script writes chances with a fixed AUC. So the replay can
find the break-even AUC, at which Kelly's order beats the plan's order.

Each counted pilot attempt gets a score ``s = d y + e``. Here ``y`` is 1 if it verified,
``e`` is standard normal, and ``d = sqrt(2) Φ⁻¹(AUC)``. Then ``P(s₁ > s₀) = AUC``. The
chance is the posterior ``P(y = 1 | s)`` at the pilot's base rate, so it is calibrated by
construction. ``--auc 1`` is the oracle: 1 for an attempt that verified, else 0. Each
chance carries a Beta with a concentration of 20, as the calibrated ones do.

    uv run python scripts/verdict_oracle.py --outcomes outcomes.json --auc 0.8 --seed 0 \\
        --out oracle-0.8-0.json
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from statistics import NormalDist

import click

CONCENTRATION = 20.0  # the calibrated Betas' median concentration


def attempts(rows: list[dict]) -> dict[str, list[int]]:
    """Each unit's counted pilot attempts, in order: 1 if it verified, else 0.

    A draw with no record doesn't count, as in ``replay_draws._units``.

    Args:
        rows: ``replay_draws.py outcomes``'s rows.

    Returns:
        ``{slug: [label, ...]}``.

    >>> attempts([{"slug": "u", "status": "VERIFIED"}, {"slug": "u", "status": None},
    ...           {"slug": "v", "status": "REJECTED"}])
    {'u': [1], 'v': [0]}
    """
    out: dict[str, list[int]] = {}
    for row in rows:
        if row["status"] is not None:
            out.setdefault(row["slug"], []).append(int(row["status"] == "VERIFIED"))
    return out


def chance(label: int, auc: float, base: float, rng: random.Random) -> float:
    """A calibrated chance for an attempt with ``label``, from a score of the given AUC.

    Args:
        label: 1 if the attempt verified.
        auc: The scores' AUC, above 0.5. 1 gives the oracle.
        base: The share of attempts that verified.
        rng: The seeded draw.

    Returns:
        The chance, kept in [0.001, 0.999] for the Beta.

    >>> chance(1, 1.0, 0.3, random.Random(0)), chance(0, 1.0, 0.3, random.Random(0))
    (0.999, 0.001)
    """
    if auc >= 1.0:
        return 0.999 if label else 0.001
    d = math.sqrt(2) * NormalDist().inv_cdf(auc)
    s = d * label + rng.gauss(0.0, 1.0)
    odds = (
        base / (1 - base) * math.exp(d * s - d * d / 2)
    )  # the likelihood ratio of N(d,1) to N(0,1)
    return min(max(odds / (1 + odds), 0.001), 0.999)


def eventual_chances(rows: list[dict]) -> dict[str, list[float]]:
    """Chances of a perfect eventual oracle: 0.999 until the unit passes, else 0.001.

    An attempt's chance is 0.999 when its unit verifies at that attempt or a later one,
    and 0.001 otherwise.

    Args:
        rows: ``replay_draws.py outcomes``'s rows.

    Returns:
        ``{slug: [p, ...]}``, one per counted attempt.

    Examples:
        >>> eventual_chances([{"slug": "u", "status": "NEEDS_REVISION"},
        ...                   {"slug": "u", "status": "VERIFIED"},
        ...                   {"slug": "v", "status": "REJECTED"}])["u"]
        [0.999, 0.999]
        >>> eventual_chances([{"slug": "v", "status": "REJECTED"}])["v"]
        [0.001]
    """
    labels = attempts(rows)
    result = {}
    for slug, ys in labels.items():
        first = next((i for i, y in enumerate(ys) if y), None)
        result[slug] = [
            0.999 if first is not None and i <= first else 0.001 for i in range(len(ys))
        ]
    return result


@click.command()
@click.option(
    "--outcomes", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--auc", type=click.FloatRange(0.5, 1.0), default=None)
@click.option(
    "--eventual",
    is_flag=True,
    help="Write the perfect eventual-unit oracle instead of an AUC's chances.",
)
@click.option("--seed", default=0, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(outcomes: Path, auc: float | None, eventual: bool, seed: int, out: Path) -> None:
    """Write ``{slug: [[p, alpha, beta], ...]}`` for the pilot's attempts at a fixed AUC.

    \f
    Args:
        outcomes: ``replay_draws.py outcomes``'s output.
        auc: The chances' AUC.
        eventual: Write the perfect eventual-unit oracle instead of an AUC's chances.
        seed: The noise's seed.
        out: The chances, for ``replay_draws.py replay --calibrated``.

    Raises:
        click.UsageError: Neither or both of ``--auc`` and ``--eventual`` are given.
    """
    if eventual:
        # The eventual oracle gives a pass chance until the unit's pass, else a fail chance.
        if auc is not None:
            raise click.UsageError("give --auc or --eventual")
        result = eventual_chances(json.loads(outcomes.read_text()))
        out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        click.echo(f"{sum(map(len, result.values()))} eventual chances -> {out}")
        return
    if auc is None:
        raise click.UsageError("give --auc or --eventual")
    # One score per attempt, calibrated at the base rate over every attempt.
    labels = attempts(json.loads(outcomes.read_text()))
    every = [y for ys in labels.values() for y in ys]
    base = sum(every) / len(every)
    rng = random.Random(seed)
    result = {}
    for slug, ys in labels.items():
        ps = [chance(y, auc, base, rng) for y in ys]
        # Carry the Beta concentration of the calibrated chances, as replay_rules reads it.
        result[slug] = [
            [round(p, 4), round(CONCENTRATION * p, 3), round(CONCENTRATION * (1 - p), 3)]
            for p in ps
        ]
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    click.echo(f"{len(every)} attempts ({sum(every)} verified) at AUC {auc} -> {out}")


if __name__ == "__main__":
    sys.exit(main())
