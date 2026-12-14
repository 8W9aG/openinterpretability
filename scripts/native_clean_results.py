"""Write the results of ``papers/native-neurons-clean/`` from the registry statistics (#3670).

The input is ``docs/analyses/registry-stats.jsonl``, which ``scripts/registry_stats.py``
writes from the registry's parquet. This script copies the rows that the paper uses, and
adds two derived rows for each model:

* ``draw_adjusted``: the first-reading share VERIFIED of all random draws since draws were
  recorded. The draws that the scan stopped on (dead or default-on) count as not VERIFIED.
* ``standardised``: the first-reading share VERIFIED, with the proposers weighted as in the
  pooled registry. Only the proposers in :data:`PROPOSERS` count.

    uv run python scripts/native_clean_results.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import click

from openinterpretability.builder.learned_baseline import wilson

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "analyses" / "registry-stats.jsonl"
OUT = ROOT / "papers" / "native-neurons-clean" / "results.jsonl"
# The three proposers that proposed nearly every random unit. The others proposed 30
# units, all on Qwen2.5-0.5B, so they can't be weighted across the models.
PROPOSERS = ("claude-opus-5-5", "deepseek-flash", "muse-spark-1.3")
KEPT = ("all", "model", "model_pole", "proposer", "corpus", "layer", "layer_test", "depth_band",
        "depth_band_test", "scan_stops", "growth", "replications", "draws")  # fmt: skip


def draw_adjusted(rows: list[dict]) -> list[dict]:
    """For each model, the first-reading share VERIFIED over all its random draws.

    Args:
        rows: The ``scan_stops`` rows, one for each model and pole.

    Returns:
        One row for each model, with the draws, the VERIFIED count and a Wilson interval.

    Examples:
        >>> stops = [{"table": "scan_stops", "model": "m", "drawn": 10, "verified": 2},
        ...          {"table": "scan_stops", "model": "m", "drawn": 30, "verified": 2}]
        >>> draw_adjusted(stops)[0]["share"]
        0.1
        >>> draw_adjusted([])
        []
    """
    drawn, verified = defaultdict(int), defaultdict(int)
    for row in rows:
        drawn[row["model"]] += row["drawn"]
        verified[row["model"]] += row["verified"]
    return [
        {
            "table": "draw_adjusted",
            "model": model,
            "drawn": drawn[model],
            "verified": verified[model],
            "share": round(verified[model] / drawn[model], 4),
            "ci": [round(x, 3) for x in wilson(verified[model], drawn[model])],
        }
        for model in sorted(drawn)
        if drawn[model]
    ]


def standardised(rows: list[dict]) -> list[dict]:
    """For each model, the first-reading share VERIFIED with the pooled mix of proposers.

    Each proposer's weight is its share of the units of :data:`PROPOSERS`, pooled over the
    models. A model's share is the sum of its per-proposer shares times these weights.

    Args:
        rows: The ``proposer`` rows, one for each model and proposer.

    Returns:
        One row for each model that has units from every proposer in :data:`PROPOSERS`.

    Examples:
        >>> rows = [{"table": "proposer", "model": m, "proposer": p, "units": n,
        ...          "first_verified": k}
        ...         for m, p, n, k in (("a", "claude-opus-5-5", 10, 5),
        ...                            ("a", "deepseek-flash", 10, 2),
        ...                            ("a", "muse-spark-1.3", 20, 0),
        ...                            ("b", "deepseek-flash", 5, 1))]
        >>> [(r["model"], r["share"]) for r in standardised(rows)]
        [('a', 0.1778)]
    """
    mine = [r for r in rows if r["proposer"] in PROPOSERS]
    total = sum(r["units"] for r in mine)
    weight = defaultdict(float)
    for row in mine:
        weight[row["proposer"]] += row["units"] / total
    by_model = defaultdict(dict)
    for row in mine:
        by_model[row["model"]][row["proposer"]] = row
    return [
        {
            "table": "standardised",
            "model": model,
            "share": round(
                sum(weight[p] * cells[p]["first_verified"] / cells[p]["units"] for p in PROPOSERS),
                4,
            ),  # fmt: skip
            "weights": {p: round(weight[p], 4) for p in PROPOSERS},
        }
        for model, cells in sorted(by_model.items())
        if set(cells) == set(PROPOSERS)
    ]


def kappa(row: dict) -> dict:
    """Cohen's kappa for VERIFIED or not, between a hypothesis's first and later readings.

    Args:
        row: One ``replications`` row, with its ``transitions`` counts.

    Returns:
        A ``replication_kappa`` row for the same arm.

    Examples:
        >>> kappa({"arm": "all", "transitions": {"VERIFIED->VERIFIED": 5,
        ...        "REJECTED->REJECTED": 5}})["kappa"]
        1.0
        >>> kappa({"arm": "all", "transitions": {"VERIFIED->VERIFIED": 1,
        ...        "VERIFIED->REJECTED": 1, "REJECTED->VERIFIED": 1,
        ...        "REJECTED->REJECTED": 1}})["kappa"]
        0.0
    """
    cells = defaultdict(int)
    for pair, count in row["transitions"].items():
        first, later = pair.split("->")
        cells[first == "VERIFIED", later == "VERIFIED"] += count
    n = sum(cells.values())
    observed = (cells[True, True] + cells[False, False]) / n
    first_v = (cells[True, True] + cells[True, False]) / n
    later_v = (cells[True, True] + cells[False, True]) / n
    chance = first_v * later_v + (1 - first_v) * (1 - later_v)
    value = (observed - chance) / (1 - chance) if chance < 1 else 1.0
    return {"table": "replication_kappa", "arm": row["arm"], "kappa": round(value, 3)}


def results(rows: list[dict]) -> list[dict]:
    """The paper's rows: the kept registry rows, then the derived rows.

    Args:
        rows: Every row of the registry statistics.

    Returns:
        The rows to write.

    Examples:
        >>> [r["table"] for r in results([{"table": "all", "units": 1},
        ...                               {"table": "proposer_corpus"}])]
        ['all']
    """
    kept = [r for r in rows if r["table"] in KEPT]
    stops = [r for r in rows if r["table"] == "scan_stops"]
    proposers = [r for r in rows if r["table"] == "proposer"]
    kappas = [kappa(r) for r in rows if r["table"] == "replications" and r["pairs"]]
    return kept + draw_adjusted(stops) + standardised(proposers) + kappas


@click.command()
@click.option("--source", type=click.Path(dir_okay=False, path_type=Path), default=SOURCE)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), default=OUT)
def main(source: Path, out: Path) -> None:
    """Write the paper's ``results.jsonl`` from the registry statistics.

    Args:
        source: The registry statistics, one JSON row on each line.
        out: The results file to write.
    """
    rows = [json.loads(line) for line in source.read_text().splitlines() if line]
    found = results(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in found))
    click.echo(f"{len(found)} rows → {out}", err=True)


if __name__ == "__main__":
    main()
