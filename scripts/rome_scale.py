"""Predict keeps in a new editor from distance and distance per edit (#15952)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rome_sequence_stats import SPARSE, read  # noqa: E402

PAPER = Path("papers/rome-sequence")


def exposure(row: dict, power: float) -> float:
    """Distance times a power of mean net distance per edit.

    Args:
        row: A nonzero checkpoint.
        power: Zero gives the paper's original distance.
    """
    d = row["distance"]
    return d * (d / row["edits"]) ** power


def fit(rows: list[dict], powers: list[float]) -> tuple[float, float]:
    """Fit minus log keep share through the origin, excluding zero keeps.

    Args:
        rows: Training checkpoints.
        powers: Candidate exponents.
    """
    points = [(r, math.log(r["poles_above"] / r["keeps_above"])) for r in rows if r["keeps_above"]]
    fits = []
    for power in powers:
        xy = [(exposure(r, power), y) for r, y in points]
        rate = sum(x * y for x, y in xy) / sum(x * x for x, _ in xy)
        fits.append((sum((y - rate * x) ** 2 for x, y in xy), rate, power))
    _, rate, power = min(fits)
    return rate, power


def score(groups: dict[str, list[dict]], held: str, powers: list[float]) -> tuple:
    """Fit on other editors and report mean absolute error in counts, including zeros.

    Args:
        groups: Checkpoints by editor.
        held: Editor left out of training.
        powers: Candidate exponents.
    """
    train = [r for name, rows in groups.items() if name != held for r in rows]
    rate, power = fit(train, powers)
    errors = [abs(r["poles_above"] * math.exp(-rate * exposure(r, power)) - r["keeps_above"])
              for r in groups[held]]  # fmt: skip
    return rate, power, mean(errors)


def main() -> None:
    """Print both fits for each editor and its matched control."""
    rows = [r for path in sorted(PAPER.glob("results*.jsonl")) for r in read(path)
            if r["table"] == "checkpoint" and r["edit_layer"] == 2
            and r["edits"] in SPARSE[1:]]  # fmt: skip
    for random in (False, True):
        groups = {name: [r for r in rows if r.get("editor", "rome") == name
                         and (r["condition"] == "random") == random]
                  for name in ("rome", "alphaedit", "memit")}  # fmt: skip
        for name, group in groups.items():
            for powers in ([0.0], [i / 100 for i in range(-100, 101)]):
                print(random, name, len(group), *score(groups, name, powers))


if __name__ == "__main__":
    main()
