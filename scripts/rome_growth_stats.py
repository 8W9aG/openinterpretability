"""What makes later ROME edits larger, from ``scripts/rome_growth.py``'s rows (#15703).

An edit's norm is ‖r‖ · g, the residual's norm times the key's gain. Growth is the change of the
mean log norm from the first :data:`EARLY` edits to the rest. So it is the sum of the growths of
the two parts. A ``growth`` row gives them for each order and arm, as ratios. An ``across`` row
gives the mean of each ratio over the orders, with its 95% t interval on the log scale.

    uv run python scripts/rome_growth_stats.py papers/rome-sequence/growth.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rome_growth import ARMS  # noqa: E402
from rome_sequence_rows import read_rows  # noqa: E402
from rome_sequence_stats import T95  # noqa: E402

EARLY = 5  # the first edits, as in the paper
PARTS = ("edit_norm", "resid_norm", "key_gain", "out_norm")


def ratio(rows: list[dict], part: str) -> float:
    """The geometric mean of ``part`` over the later edits, over that of the first edits.

    Args:
        rows: The rows of one order and arm, in order.
        part: One of :data:`PARTS`.

    Examples:
        >>> round(ratio([{"x": 2.0}] * 5 + [{"x": 8.0}] * 3, "x"), 6)
        4.0
    """
    logs = [math.log(r[part]) for r in rows]
    late, early = logs[EARLY:], logs[:EARLY]
    return math.exp(sum(late) / len(late) - sum(early) / len(early))


def growth(rows: list[dict]) -> list[dict]:
    """The growth of each part in each order and arm.

    Args:
        rows: The rows of ``scripts/rome_growth.py``.
    """
    out = []
    for order in sorted({r["order_seed"] for r in rows}):
        for arm in ARMS:
            mine = sorted((r for r in rows if r["order_seed"] == order and r["arm"] == arm),
                          key=lambda r: r["index"])  # fmt: skip
            late = [r["edit_norm"] for r in mine[EARLY:]]
            out.append({"table": "growth", "order_seed": order, "arm": arm,
                        **{f"{p}_ratio": round(ratio(mine, p), 4) for p in PARTS},
                        "early_mean": round(sum(r["edit_norm"] for r in mine[:EARLY]) / EARLY, 2),
                        "late_mean": round(sum(late) / len(late), 2),
                        "clamped": sum(r["clamped"] for r in mine),
                        "hits": sum(r["hit"] for r in mine), "edits": len(mine)})  # fmt: skip
    return out


def across(rows: list[dict]) -> list[dict]:
    """Each ratio's geometric mean over the orders, with its 95% t interval.

    Args:
        rows: From :func:`growth`.
    """
    out = []
    for arm in ARMS:
        row = {"table": "across", "arm": arm}
        for part in PARTS:
            logs = [math.log(r[f"{part}_ratio"]) for r in rows if r["arm"] == arm]
            mean, n = sum(logs) / len(logs), len(logs)
            row[part] = {"mean": round(math.exp(mean), 3)}
            if n > 1:
                sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / (n - 1))
                half = T95[n - 1] * sd / math.sqrt(n)
                row[part]["ci95"] = [round(math.exp(mean - half), 3),
                                     round(math.exp(mean + half), 3)]  # fmt: skip
        out.append(row)
    return out


@click.command()
@click.argument("results", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def main(results: Path) -> None:
    """Print the ``growth`` and ``across`` rows as JSON lines.

    Args:
        results: The rows of ``scripts/rome_growth.py``.
    """
    rows = growth(read_rows(results))
    for row in rows + across(rows):
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
