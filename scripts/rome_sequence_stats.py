"""The tables of papers/rome-sequence/README.md, from scripts/rome_sequence.py's rows (#5362).

It prints these rows:

* ``curve``: for each sequence and checkpoint, the poles above the edit layer that keep,
  with a Wilson interval. The row also gives the weight distance, the loss and the retention.
* ``paired``: at each checkpoint, ROME against the random sequence over the same poles, as
  discordant counts with an exact McNemar test.
* ``rate``: between checkpoints, the poles lost per unit of weight distance. A gradual
  decline has a steady rate, and a collapse at a threshold has one interval far above the
  rest.
* ``hazard``: one rate h for each sequence, fitted so that keeps ≈ N·exp(−h·distance), with
  the R² of the fit on the log scale. A constant hazard means a decline with no threshold.
* ``layers``: the keep share of each layer above the edit at each checkpoint.
* ``returns``: the poles that flip and then pass again at a later checkpoint.

    uv run python scripts/rome_sequence_stats.py papers/rome-sequence/results.jsonl
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import wilson  # noqa: E402

KINDS = ("rome", "random")
# Two-sided 95% t quantiles by degrees of freedom, for the interval over orders.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}
# The checkpoints at which every sequence is compared: those of the runs of #6987.
SPARSE = (0, 1, 2, 3, 5, 8, 13, 20, 30, 50, 80, 100)


def mcnemar(b: int, c: int) -> float:
    """The exact two-sided McNemar p-value for ``b`` and ``c`` discordant pairs.

    Args:
        b: Pairs that keep under the first condition only.
        c: Pairs that keep under the second condition only.

    Examples:
        >>> mcnemar(0, 0)
        1.0
        >>> round(mcnemar(0, 6), 4)
        0.0312
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def above(rows: list[dict], layer: int) -> dict[tuple[str, int], dict[str, bool]]:
    """``{(kind, edits): {slug: keeps}}`` over the poles above ``layer`` that reproduce.

    Args:
        rows: The rows of ``scripts/rome_sequence.py``.
        layer: The edit layer.
    """
    out: dict[tuple[str, int], dict[str, bool]] = {}
    for r in rows:
        if r["table"] == "pole" and r["layer"] > layer and r["base_passes"]:
            out.setdefault((r["condition"], r["edits"]), {})[r["slug"]] = r["keeps"]
    return out


def curve(checkpoints: list[dict]) -> list[dict]:
    """Each checkpoint's keep count above the edit layer, with its Wilson interval.

    Args:
        checkpoints: The ``checkpoint`` rows.
    """
    return [{"table": "curve", "condition": c["condition"], "edits": c["edits"],
             "keeps_above": c["keeps_above"], "poles_above": c["poles_above"],
             "ci95": wilson(c["keeps_above"], c["poles_above"]),
             "keeps_below": c["keeps_below"], "distance": c["distance"], "loss": c["loss"],
             "retention": c["retention"], "latest": c["latest"]}
            for c in checkpoints]  # fmt: skip


def paired(keeps: dict, counts: list[int], editor: str = "rome") -> list[dict]:
    """The editor against random at each checkpoint, over the same poles.

    Args:
        keeps: From :func:`above`.
        counts: The checkpoints' edit counts.
        editor: The editor's condition.
    """
    out = []
    for n in counts:
        rome, rand = keeps[(editor, n)], keeps[("random", n)]
        b = sum(rome[s] and not rand[s] for s in rome)
        c = sum(rand[s] and not rome[s] for s in rome)
        out.append({"table": "paired", "edits": n, "rome_only": b, "random_only": c,
                    "p": round(mcnemar(b, c), 6)})  # fmt: skip
    return out


def rate(checkpoints: list[dict]) -> list[dict]:
    """Poles lost per unit of weight distance, between each pair of adjacent checkpoints.

    Args:
        checkpoints: The ``checkpoint`` rows of one sequence, in order of edits.
    """
    out = []
    for a, b in zip(checkpoints, checkpoints[1:], strict=False):
        step = b["distance"] - a["distance"]
        lost = a["keeps_above"] - b["keeps_above"]
        out.append({"table": "rate", "condition": a["condition"], "from": a["edits"],
                    "to": b["edits"], "distance_step": round(step, 4), "lost": lost,
                    "per_distance": round(lost / step, 3) if step > 0 else None})  # fmt: skip
    return out


def hazard(checkpoints: list[dict]) -> dict:
    """One rate h with keeps ≈ N·exp(−h·distance), by least squares on the log scale.

    The fit goes through the base point, where nothing has flipped. Checkpoints where no
    pole keeps are left out, because their log is not finite.

    Args:
        checkpoints: The ``checkpoint`` rows of one sequence, in order of edits.

    Returns:
        The rate, its R² and the number of checkpoints fitted.

    Examples:
        >>> rows = [{"condition": "x", "distance": d, "keeps_above": round(80 * math.exp(-0.5 * d)),
        ...          "poles_above": 80} for d in (0, 1, 2, 4)]
        >>> round(hazard(rows)["h"], 2)
        0.5
    """
    n0 = checkpoints[0]["poles_above"]
    pts = [(c["distance"], math.log(c["keeps_above"] / n0)) for c in checkpoints[1:]
           if c["keeps_above"] > 0]  # fmt: skip
    h = -sum(d * y for d, y in pts) / sum(d * d for d, _ in pts)
    mean = sum(y for _, y in pts) / len(pts)
    resid = sum((y + h * d) ** 2 for d, y in pts)
    total = sum((y - mean) ** 2 for _, y in pts)
    return {"table": "hazard", "condition": checkpoints[0]["condition"], "h": round(h, 4),
            "r2": round(1 - resid / total, 4) if total else None, "points": len(pts)}  # fmt: skip


def hazard_interval(keeps: dict, checkpoints: list[dict], draws: int = 2000,
                    seed: int = 5362) -> list[float]:  # fmt: skip
    """A bootstrap 95% interval of :func:`hazard`'s rate, resampling the poles.

    Args:
        keeps: From :func:`above`.
        checkpoints: The ``checkpoint`` rows of one sequence, in order of edits.
        draws: The bootstrap draws.
        seed: The seed of the draws.
    """
    kind = checkpoints[0]["condition"]
    slugs = sorted(keeps[(kind, checkpoints[0]["edits"])])
    rng, rates = random.Random(seed), []
    for _ in range(draws):
        pick = [rng.choice(slugs) for _ in slugs]
        rows = [{**c, "keeps_above": sum(keeps[(kind, c["edits"])][s] for s in pick),
                 "poles_above": len(pick)} for c in checkpoints]  # fmt: skip
        rates.append(hazard(rows)["h"])
    rates.sort()
    return [rates[int(0.025 * draws)], rates[int(0.975 * draws) - 1]]


def layers(rows: list[dict], layer: int) -> list[dict]:
    """The keep share of each layer above the edit, at each checkpoint of each sequence.

    Args:
        rows: The rows of ``scripts/rome_sequence.py``.
        layer: The edit layer.
    """
    tally: dict[tuple, list[bool]] = {}
    for r in rows:
        if r["table"] == "pole" and r["layer"] > layer and r["base_passes"]:
            tally.setdefault((r["condition"], r["edits"], r["layer"]), []).append(r["keeps"])
    return [{"table": "layers", "condition": k, "edits": n, "layer": lay,
             "keeps": sum(v), "poles": len(v)}
            for (k, n, lay), v in sorted(tally.items())]  # fmt: skip


def returns(keeps: dict, counts: list[int], kinds: tuple = KINDS) -> list[dict]:
    """For each sequence, the poles that flip at one checkpoint and pass at a later one.

    Args:
        keeps: From :func:`above`.
        counts: The checkpoints' edit counts, in order.
        kinds: The conditions.
    """
    out = []
    for kind in kinds:
        slugs = keeps[(kind, counts[0])]
        back = [s for s in slugs if any(
            not keeps[(kind, a)][s] and keeps[(kind, b)][s]
            for i, a in enumerate(counts) for b in counts[i + 1:])]  # fmt: skip
        out.append({"table": "returns", "condition": kind, "poles": len(back),
                    "of": len(slugs)})  # fmt: skip
    return out


def editor_of(checkpoints: list[dict]) -> str:
    """The editor of a run: the condition of its checkpoints that is not ``random``.

    Args:
        checkpoints: The ``checkpoint`` rows of one run.

    Examples:
        >>> editor_of([{"condition": "random"}, {"condition": "alphaedit"}])
        'alphaedit'
    """
    return next(c["condition"] for c in checkpoints if c["condition"] != "random")


def spread(values: list[float]) -> dict:
    """The mean of ``values`` with a 95% t interval, and their range.

    Args:
        values: One rate for each order of facts.

    Examples:
        >>> spread([0.2, 0.3, 0.4])["ci95"]
        [0.0516, 0.5484]
        >>> spread([0.25])["ci95"] is None
        True
    """
    n, mean = len(values), sum(values) / len(values)
    if n < 2:
        return {"n": n, "mean": round(mean, 4), "ci95": None, "range": [min(values), max(values)]}
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = T95[n - 1] * sd / math.sqrt(n)
    return {"n": n, "mean": round(mean, 4), "sd": round(sd, 4),
            "ci95": [round(mean - half, 4), round(mean + half, 4)],
            "range": [min(values), max(values)]}  # fmt: skip


def sequences(runs: list[list[dict]]) -> list[dict]:
    """The rate h of each sequence of each run, fitted at the :data:`SPARSE` checkpoints.

    All sequences are fitted at the same edit counts, so that a run with more checkpoints
    does not get a different fit from its extra points.

    Args:
        runs: The rows of each results file.

    Returns:
        One ``sequence`` row for each run and condition.
    """
    out = []
    for rows in runs:
        checkpoints = [r for r in rows if r["table"] == "checkpoint" and r["edits"] in SPARSE]
        editor, layer = editor_of(checkpoints), checkpoints[0]["edit_layer"]
        order = checkpoints[0].get("order_seed", 5362)
        for kind in (editor, "random"):
            mine = sorted((c for c in checkpoints if c["condition"] == kind),
                          key=lambda c: c["edits"])  # fmt: skip
            out.append({**hazard(mine), "table": "sequence", "editor": editor, "layer": layer,
                        "order_seed": order, "kind": "edits" if kind == editor else "random",
                        "keeps_at_100": mine[-1]["keeps_above"],
                        "poles_above": mine[0]["poles_above"],
                        "distance_at_100": mine[-1]["distance"],
                        "loss_at_100": mine[-1]["loss"]})  # fmt: skip
    return out


def across(rows: list[dict]) -> list[dict]:
    """The mean rate over orders, with its interval, for each editor, layer and kind.

    Args:
        rows: The ``sequence`` rows, from :func:`sequences`.
    """
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault((r["editor"], r["layer"], r["kind"]), []).append(r["h"])
    return [{"table": "across", "editor": e, "layer": lay, "kind": k, **spread(v)}
            for (e, lay, k), v in sorted(groups.items())]  # fmt: skip


def cross_paired(first: list[dict], second: list[dict]) -> list[dict]:
    """The edits of two runs at one layer against each other, at each shared checkpoint.

    The poles are those above the layer that reproduce in both runs.

    Args:
        first: The rows of one run, for example AlphaEdit's.
        second: The rows of another run at the same layer and order, for example ROME's.
    """
    sides = []
    for rows in (first, second):
        checkpoints = [r for r in rows if r["table"] == "checkpoint"]
        editor, layer = editor_of(checkpoints), checkpoints[0]["edit_layer"]
        sides.append((editor, {n: v for (k, n), v in above(rows, layer).items() if k == editor}))
    (a_name, a), (b_name, b) = sides
    out = []
    for n in sorted(set(a) & set(b)):
        slugs = set(a[n]) & set(b[n])
        only_a = sum(a[n][s] and not b[n][s] for s in slugs)
        only_b = sum(b[n][s] and not a[n][s] for s in slugs)
        out.append({"table": "cross", "first": a_name, "second": b_name, "edits": n,
                    "poles": len(slugs), "first_keeps": sum(a[n][s] for s in slugs),
                    "second_keeps": sum(b[n][s] for s in slugs), "first_only": only_a,
                    "second_only": only_b, "p": round(mcnemar(only_a, only_b), 6)})  # fmt: skip
    return out


def read(path: Path) -> list[dict]:
    """The rows of one results file.

    Args:
        path: A results file of ``scripts/rome_sequence.py``.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line]


@click.command()
@click.argument("results", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option(
    "--versus",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Another run at the same layer, to pair with the first run.",
)
def main(results: tuple[Path, ...], versus: Path | None) -> None:
    """Print every table's rows as JSON lines.

    With one results file, it prints the tables of that run. With several, it prints the
    rate of each sequence and the mean over orders with its interval.

    Args:
        results: The rows of ``scripts/rome_sequence.py``, one file for each run.
        versus: A run to pair with the first one, checkpoint by checkpoint, or None.
    """
    runs = [read(path) for path in results]
    if len(runs) > 1:
        rows = sequences(runs)
        out = rows + across(rows)
    else:
        rows = runs[0]
        checkpoints = [r for r in rows if r["table"] == "checkpoint"]
        layer, editor = checkpoints[0]["edit_layer"], editor_of(checkpoints)
        counts = sorted({c["edits"] for c in checkpoints})
        keeps = above(rows, layer)
        out = curve(checkpoints) + paired(keeps, counts, editor)
        for kind in (editor, "random"):
            mine = [c for c in checkpoints if c["condition"] == kind]
            out += [*rate(mine), {**hazard(mine), "ci95": hazard_interval(keeps, mine)}]
        out += layers(rows, layer) + returns(keeps, counts, (editor, "random"))
    if versus is not None:
        out += cross_paired(runs[0], read(versus))
    for row in out:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
