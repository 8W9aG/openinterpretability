"""ROME and MEMIT, each with both caps on δ, for papers/rome-sequence (#15703).

The two editors differ in two ways: the number of layers that an edit writes to, and the cap on
the fitted change δ. This script reads runs of all four combinations. It prints these rows, for
each last edited layer and checkpoint:

* ``cell``: one editor with one cap, as means over the orders of facts. It gives the
  explanations above the layer that keep, and the loss. It also gives the share of edited
  facts that hold, and the mean norm of the edits so far.
* ``pair``: two cells against each other. It counts the orders in which the first keeps
  significantly more, or fewer, by exact McNemar tests at 0.05.

A run of one layer with λ = 0 is ROME, whatever its file calls it::

    uv run python scripts/memit_caps.py papers/rome-sequence/*.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rome_sequence_stats import SPARSE, cross_paired, editor_of, read  # noqa: E402

ALPHA = 0.05
PAIRS = ((("memit", "hidden"), ("rome", "hidden")), (("memit", "output"), ("rome", "output")),
         (("rome", "hidden"), ("rome", "output")), (("memit", "hidden"), ("memit", "output")),
         (("memit", "hidden"), ("rome", "output")))  # fmt: skip


def cell_of(rows: list[dict]) -> tuple[str, str, int, int] | None:
    """The editor, cap, last edited layer and order seed of a run, or None for other files.

    Args:
        rows: The rows of one file.
    """
    points = [r for r in rows if r.get("table") == "checkpoint"]
    if not points or editor_of(points) not in ("rome", "memit"):
        return None
    first = points[0]
    single = len(first.get("layers", [0])) == 1
    return ("rome" if single else "memit", first.get("cap", "output"), first["edit_layer"],
            first.get("order_seed", 5362))  # fmt: skip


def cell(runs: dict[int, list[dict]], editor: str, cap: str, layer: int) -> list[dict]:
    """The ``cell`` rows of one editor with one cap.

    Args:
        runs: The runs, by order seed.
        editor: ``rome`` or ``memit``.
        cap: ``hidden`` or ``output``.
        layer: The last edited layer.
    """
    out = []
    for n in SPARSE:
        points = [next(r for r in rows if r["table"] == "checkpoint" and r["edits"] == n
                       and r["condition"] != "random") for rows in runs.values()]  # fmt: skip
        norms = [r["edit_norm"] for rows in runs.values() for r in rows
                 if r["table"] == "fact" and r["index"] < n]  # fmt: skip
        row = {"table": "cell", "editor": editor, "cap": cap, "last_layer": layer, "edits": n,
               "orders": len(points)}  # fmt: skip
        row |= {key: round(sum(p[key] for p in points) / len(points), 4)
                for key in ("keeps_above", "loss", "retention")}  # fmt: skip
        out.append(row | {"edit_norm": round(sum(norms) / len(norms), 4) if norms else None})
    return out


def pair(first: dict[int, list[dict]], second: dict[int, list[dict]]) -> list[dict]:
    """In how many orders the first cell keeps significantly more, or fewer, than the second.

    Args:
        first: One cell's runs, by order seed.
        second: The other cell's runs, over the same orders.
    """
    tally: dict[int, dict] = {n: {"more": 0, "fewer": 0, "orders": 0} for n in SPARSE if n}
    for order in sorted(set(first) & set(second)):
        for r in cross_paired(first[order], second[order]):
            if r["edits"] not in tally:
                continue
            row = tally[r["edits"]]
            row["orders"] += 1
            if r["p"] < ALPHA:
                row["more" if r["first_only"] > r["second_only"] else "fewer"] += 1
    return [{"edits": n, **row} for n, row in tally.items()]


@click.command()
@click.argument("results", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
def main(results: tuple[Path, ...]) -> None:
    """Print every row as JSON lines.

    Args:
        results: The results files. Files of other editors or tables are left out.
    """
    cells: dict[tuple, dict[int, list[dict]]] = {}
    for path in results:
        rows = read(path)
        if key := cell_of(rows):
            cells.setdefault(key[:3], {})[key[3]] = rows
    for (editor, cap, layer), runs in sorted(cells.items(), key=lambda kv: kv[0][::-1]):
        for row in cell(runs, editor, cap, layer):
            click.echo(json.dumps(row))
    for layer in sorted({key[2] for key in cells}):
        for a, b in PAIRS:
            if (*a, layer) in cells and (*b, layer) in cells:
                for row in pair(cells[(*a, layer)], cells[(*b, layer)]):
                    names = {"first": " ".join(a), "second": " ".join(b), "last_layer": layer}
                    click.echo(json.dumps({"table": "pair", **names, **row}))


if __name__ == "__main__":
    main()
