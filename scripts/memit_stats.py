"""MEMIT beside ROME and beside its random null, over the orders of facts (#15703).

It prints these rows, for each range of layers:

* ``mean``: at each checkpoint, the mean over orders of the explanations that keep above the
  last edited layer. It gives them for MEMIT, for its null and for ROME at that layer, with
  the mean loss, distance and retention of MEMIT and the mean loss of ROME.
* ``tests``: at each checkpoint, in how many orders MEMIT keeps significantly more, or fewer,
  than its null and than ROME, by exact McNemar tests at 0.05 over the same explanations.
* ``rate``: the fitted rate h of each sequence, with its R².
* ``drop``: the most explanations that a step between two checkpoints loses, as a share of
  all, and the step. A steady decline has no step that loses most of them.
* ``layers``: at each edited layer, the mean residual and edit norm over the first five edits
  and over the last twenty.
* ``within``: the explanations above the first edited layer and at or below the last.

    uv run python scripts/memit_stats.py papers/rome-sequence/results*.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rome_sequence_stats import (  # noqa: E402
    SPARSE,
    above,
    cross_paired,
    editor_of,
    paired,
    read,
    sequences,
)

ALPHA = 0.05
FIRST, LAST = 5, 20  # the edits of each end of a sequence


def _mean(values) -> float:
    """The mean of ``values``, to 4 places.

    Args:
        values: The values.
    """
    values = list(values)
    return round(sum(values) / len(values), 4)


def by_order(runs: list[list[dict]], editor: str, layer: int) -> dict[int, list[dict]]:
    """The runs of one editor whose last edited layer is ``layer``, by order seed.

    Args:
        runs: The rows of each results file.
        editor: The editor.
        layer: The last edited layer.
    """
    out = {}
    for rows in runs:
        points = [r for r in rows if r["table"] == "checkpoint"]
        if editor_of(points) == editor and points[0]["edit_layer"] == layer:
            out[points[0].get("order_seed", 5362)] = rows
    return out


def points(rows: list[dict], kind: str) -> dict[int, dict]:
    """One sequence's checkpoint rows at the shared checkpoints, by edit count.

    Args:
        rows: The rows of one run.
        kind: The condition.
    """
    return {r["edits"]: r for r in rows if r["table"] == "checkpoint" and r["condition"] == kind
            and r["edits"] in SPARSE}  # fmt: skip


def means(memit: dict, rome: dict, layer: int) -> list[dict]:
    """The ``mean`` rows of one range.

    Args:
        memit: MEMIT's runs, from :func:`by_order`.
        rome: ROME's runs at the last layer.
        layer: The last edited layer.
    """
    sides = {"memit": [points(r, "memit") for r in memit.values()],
             "random": [points(r, "random") for r in memit.values()],
             "rome": [points(r, "rome") for r in rome.values()]}  # fmt: skip
    out = []
    for n in SPARSE:
        row = {"table": "mean", "last_layer": layer, "edits": n}
        row |= {f"{k}_keeps": _mean(p[n]["keeps_above"] for p in v) for k, v in sides.items()}
        row |= {f"{k}_loss": _mean(p[n]["loss"] for p in v) for k, v in sides.items()}
        row |= {f"{k}_distance": _mean(p[n]["distance"] for p in v) for k, v in sides.items()}
        row |= {f"{k}_retention": _mean(p[n]["retention"] for p in sides[k])
                for k in ("memit", "rome")}  # fmt: skip
        out.append(row)
    return out


def tests(memit: dict, rome: dict, layer: int) -> list[dict]:
    """The ``tests`` rows of one range: the orders with a significant gap, each way.

    Args:
        memit: MEMIT's runs, from :func:`by_order`.
        rome: ROME's runs at the last layer, over the same orders.
        layer: The last edited layer.
    """
    tally: dict[int, dict] = {}
    for order, rows in memit.items():
        null = paired(above(rows, layer), [n for n in SPARSE if n], "memit")
        pairs = [("random", r["edits"], r["rome_only"], r["random_only"], r["p"]) for r in null]
        pairs += [
            ("rome", r["edits"], r["first_only"], r["second_only"], r["p"])
            for r in cross_paired(rows, rome[order])
            if r["edits"] in SPARSE and r["edits"]
        ]
        for other, n, more, fewer, p in pairs:
            row = tally.setdefault(n, {f"{side}_than_{o}": 0 for side in ("more", "fewer")
                                       for o in ("random", "rome")})  # fmt: skip
            if p < ALPHA:
                row[f"{'more' if more > fewer else 'fewer'}_than_{other}"] += 1
    return [{"table": "tests", "last_layer": layer, "edits": n, "orders": len(memit), **row}
            for n, row in sorted(tally.items())]  # fmt: skip


def drop(rows: list[dict], kind: str) -> dict:
    """The step between two checkpoints that loses the most explanations.

    Args:
        rows: The rows of one run.
        kind: The condition.
    """
    got = points(rows, kind)
    counts = sorted(got)
    n0 = got[0]["poles_above"]
    lost = {(a, b): got[a]["keeps_above"] - got[b]["keeps_above"]
            for a, b in zip(counts, counts[1:], strict=False)}  # fmt: skip
    (a, b), most = max(lost.items(), key=lambda item: item[1])
    return {"table": "drop", "condition": kind, "last_layer": got[0]["edit_layer"],
            "order_seed": got[0].get("order_seed", 5362), "from": a, "to": b,
            "share": round(most / n0, 4)}  # fmt: skip


def layer_growth(memit: dict, layer: int) -> list[dict]:
    """The ``layers`` rows: each edited layer's residual and edit norm, early and late.

    Args:
        memit: MEMIT's runs, from :func:`by_order`.
        layer: The last edited layer.
    """
    out = []
    edited = next(r["layers"] for rows in memit.values() for r in rows
                  if r["table"] == "checkpoint")  # fmt: skip
    facts = [sorted((r for r in rows if r["table"] == "fact"), key=lambda r: r["index"])
             for rows in memit.values()]  # fmt: skip
    for j, lay in enumerate(edited):
        row = {"table": "layers", "last_layer": layer, "layer": lay}
        for part in ("resid_norms", "layer_norms"):
            row[f"{part}_first"] = _mean(r[part][j] for f in facts for r in f[:FIRST])
            row[f"{part}_last"] = _mean(r[part][j] for f in facts for r in f[-LAST:])
        out.append(row)
    return out


def within(memit: dict, layer: int) -> list[dict]:
    """The mean keeps of the explanations inside the range of edited layers.

    Args:
        memit: MEMIT's runs, from :func:`by_order`.
        layer: The last edited layer.
    """
    out = []
    for n in SPARSE:
        counts, below = [], []
        for rows in memit.values():
            first = min(points(rows, "memit")[0]["layers"])
            mine = [r for r in rows if r["table"] == "pole" and r["condition"] == "memit"
                    and r["edits"] == n and r["base_passes"]]  # fmt: skip
            inside = [r["keeps"] for r in mine if first < r["layer"] <= layer]
            counts.append((sum(inside), len(inside)))
            lower = [r["keeps"] for r in mine if r["layer"] <= first]
            below.append((sum(lower), len(lower)))
        out.append({"table": "within", "last_layer": layer, "edits": n,
                    "keeps": _mean(k for k, _ in counts), "of": _mean(m for _, m in counts),
                    "below_keeps": _mean(k for k, _ in below),
                    "below_of": _mean(m for _, m in below)})  # fmt: skip
    return out


@click.command()
@click.argument("results", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
def main(results: tuple[Path, ...]) -> None:
    """Print every row as JSON lines.

    Args:
        results: The results files of ROME and MEMIT, one for each run.
    """
    runs, out = [read(path) for path in results], []
    for layer in (2, 3):
        memit, rome = by_order(runs, "memit", layer), by_order(runs, "rome", layer)
        if not memit:
            continue
        out += means(memit, rome, layer) + tests(memit, rome, layer)
        out += [{**r, "table": "rate"} for r in sequences(list(memit.values()))]
        out += [drop(rows, k) for rows in memit.values() for k in ("memit", "random")]
        out += [drop(rows, "rome") for rows in rome.values()]
        out += layer_growth(memit, layer) + within(memit, layer)
    for row in out:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
