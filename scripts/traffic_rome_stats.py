"""Statistics of the ROME edits' scores against their flips (#6963).

Reads ``papers/traffic-map/results.rome.jsonl`` from ``scripts/traffic_rome.py`` and writes
the ``rome_stats`` rows that the paper reports. Over the 20 edits, it gives Spearman's ρ of
each score with the number of flipped poles, with a bootstrap 95% interval. Over every
(edit, pole) pair, it gives two AUROCs for a pole's flip. One is for the first-order move.
The other is for the pole's layer, which is the depth baseline.

    uv run python scripts/traffic_rome_stats.py papers/traffic-map/results.rome.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traffic_stats import _bootstrap, ranks, spearman  # noqa: E402

SEED = 6963


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """The chance that a flipped pole scores above an unflipped one, ties as one half.

    Args:
        scores: Each pole's score.
        labels: Whether each pole flipped.

    Examples:
        >>> auroc([3, 1, 2, 0], [True, False, True, False])
        1.0
        >>> auroc([1, 1], [True, False])
        0.5
        >>> auroc([1, 2], [False, False]) is None
        True
    """
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    r = ranks(scores)
    return (sum(r[i] for i, flag in enumerate(labels) if flag) - pos * (pos + 1) / 2) / (pos * neg)


def stats(rows: list[dict]) -> list[dict]:
    """The ``rome_stats`` rows of one results file.

    Args:
        rows: The rows of ``traffic_rome.py``.
    """
    rng = random.Random(SEED)
    edits = [r for r in rows if r["table"] == "rome_edit"]
    poles = [r for r in rows if r["table"] == "rome_pole"]
    out = []
    for condition in (None, "rome", "random"):
        part = [r for r in edits if condition in (None, r["condition"])]
        flips = [r["flips"] for r in part]
        row = {"table": "rome_stats", "condition": condition or "both", "edits": len(part),
               "flips": sum(flips)}  # fmt: skip
        for score in ("norm_score", "aligned_score"):
            x = [r[score] for r in part]
            row[score] = {"rho": spearman(x, flips), "ci95": _bootstrap(x, flips, rng)}
        sub = [r for r in poles if condition in (None, r["condition"])]
        labels = [r["flipped"] for r in sub]
        row["poles"] = len(sub)
        row["auroc_move"] = auroc([r["move"] for r in sub], labels)
        row["auroc_use_move"] = auroc([r["use"] * r["move"] for r in sub], labels)
        row["auroc_layer"] = auroc([r["layer"] for r in sub], labels)
        out.append(row)
    return out


@click.command()
@click.argument("results", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def main(results: Path) -> None:
    """Print the statistics of one results file, and append them to it.

    Args:
        results: The JSONL file of ``scripts/traffic_rome.py``.
    """
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    rows = [r for r in rows if r["table"] != "rome_stats"]
    new = stats(rows)
    results.write_text("".join(json.dumps(r) + "\n" for r in rows + new))
    for r in new:
        click.echo(json.dumps(r))


if __name__ == "__main__":
    main()
