"""Gather #8225's runs into papers/independent-verdict-ensembles/results.jsonl.

The inputs are the JSON files of ``verdict_calibration.py`` and ``sweep_predict.py
--weight-knowledge``. The output has one row per number of the paper. It records the
tercile Brier scores, the Spearman correlations, the seconds per fold, the sweep scores
and the weighting rows.

    uv run python scripts/verdict_uncertainty_results.py \\
        --calibration runs/calibration.json --weighting runs/sweep-weight.json \\
        --rows runs/verdicts.jsonl --out papers/independent-verdict-ensembles/results.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_results import dataset_rows  # noqa: E402


def rows_from(  # long-function: one row per number
    calibration: dict,
    weighting: dict | None = None,
) -> list[dict]:
    """The paper's result rows from ``verdict_calibration.py`` and ``sweep_predict.py``.

    Args:
        calibration: The JSON of ``verdict_calibration.py --out``.
        weighting: The JSON of ``sweep_predict.py --out --weight-knowledge``, or None.

    Returns:
        One row per number, each with a ``table`` field.
    """
    rows: list[dict] = []
    # Both estimates score the same squared error, and the cost rows keep every fold.
    for split, found in calibration.items():
        for estimate, field, spread_field in (
            ("virtual", "knowledge", "spread"),
            ("independent", "independent_knowledge", "independent_spread"),
        ):
            terciles = (
                found["brier_by_knowledge_tercile"]
                if estimate == "virtual"
                else found["brier_by_independent_knowledge_tercile"]
            )
            spearman = found["uncertainty_vs_error"]
            rows.append(
                {
                    "table": "uncertainty",
                    "split": split,
                    "estimate": estimate,
                    "terciles": terciles,
                    "spearman": spearman[field],
                    "spread_spearman": spearman[spread_field],
                    "width_spearman": spearman["width"],
                    "n": found["n"],
                    "verified": found["verified"],
                }
            )
        for fold, seconds in enumerate(found["fold_seconds"]):
            rows.append(
                {
                    "table": "cost",
                    "split": split,
                    "fold": fold,
                    "virtual_seconds": seconds["virtual_seconds"],
                    "independent_seconds": seconds["independent_seconds"],
                }
            )
    if weighting is not None:
        for kind, scores in weighting["scores"].items():
            rows.append(
                {
                    "table": "sweep_scores",
                    "kind": kind,
                    "poles": weighting["poles"],
                    "labelled": weighting["labelled"],
                    "stopped": weighting["stopped"],
                    **scores,
                }
            )
        knowledge = weighting["weighting"]["knowledge"]
        rows.append(
            {
                "table": "weighting_knowledge",
                "n": weighting["labelled"],
                "verified": weighting["scores"]["sweep"]["verified"],
                **knowledge,
            }
        )
        rows += [{"table": "weighting", **row} for row in weighting["weighting"]["scores"]]
    return rows


@click.command()
@click.option(
    "--calibration",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--weighting",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="sweep_predict.py's JSON from --weight-knowledge.",
)
@click.option(
    "--rows",
    "rows_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="verdict_dataset.py's rows, for the dataset size.",
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(
    calibration: Path,
    weighting: Path | None,
    rows_file: Path | None,
    out: Path,
) -> None:
    """Write the result rows of #8225 to OUT.

    \f
    Args:
        calibration: The calibration JSON.
        weighting: The sweep weighting JSON, or None.
        rows_file: The dataset rows, or None.
        out: The output JSONL file.
    """
    found = json.loads(calibration.read_text(encoding="utf-8"))
    weighted = json.loads(weighting.read_text(encoding="utf-8")) if weighting else None
    rows = rows_from(found, weighted)
    if rows_file is not None:
        rows += dataset_rows(rows_file)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=float) + "\n")
    click.echo(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    sys.exit(main())
