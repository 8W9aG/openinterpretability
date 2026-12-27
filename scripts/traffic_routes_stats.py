"""The tables on routes and equal relative size of papers/traffic-map/README.md (#6963).

It joins the map (``results.jsonl``), the route scores (``results.routes.jsonl``) and the
changes of ``scripts/traffic_routes.py test``. For each change it gives four measures:

* ``route_drift``: the mean over routes of |C after − C before|, on raw coverage.
* ``route_drift_median``: the median. A few routes with a small span dominate the mean.
* ``route_drops``: the routes that fall from at least 80% coverage to below it.
* ``flips`` and ``mean_drift``: the paper's measures on the 176 poles.

The predictors are the pole traffic, the route score and the paper's other ones. For
changes of a site's own norm, each score is multiplied by that norm (:func:`predictors`).
A site's draws are averaged, so the site stays the unit of the bootstrap. The correlations
use the even draw, as in ``scripts/traffic_stats.py``, whose functions give each ρ.

    uv run python scripts/traffic_routes_stats.py papers/traffic-map
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

import traffic_stats as ts  # noqa: E402

TARGET = 0.8  # the coverage target of an explanation of pythia-70m
SCORES = ("traffic", "route", "route_unweighted", "count", "count_scaled", "loss_fisher",
          "weight_norm")  # fmt: skip
LEADS = (("traffic", "loss_fisher", "flips"), ("traffic", "count_scaled", "flips"),
         ("traffic", "loss_fisher", "mean_drift"),
         ("route_unweighted", "loss_fisher", "route_drift"))  # fmt: skip
MEASURES = ("route_drift", "route_drift_median", "route_drops", "mean_drift", "flips")


def _read(path: Path) -> list[dict]:
    """The rows of a JSONL file.

    Args:
        path: The file.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def route_measures(before: list[float], after: list[float]) -> dict[str, float]:
    """The routes' three measures under one change.

    Args:
        before: Each route's raw coverage on the base model.
        after: The same on the changed model.

    Examples:
        >>> got = route_measures([1.0, 0.9, 0.5], [1.0, 0.7, 0.4])
        >>> {k: round(v, 3) for k, v in got.items()}
        {'route_drift': 0.1, 'route_drift_median': 0.1, 'route_drops': 1}
    """
    moves = [abs(a - b) for a, b in zip(after, before, strict=True)]
    drops = sum(b >= TARGET > a for a, b in zip(after, before, strict=True))
    return {"route_drift": statistics.mean(moves),
            "route_drift_median": statistics.median(moves), "route_drops": drops}  # fmt: skip


def predictors(site: dict, route: dict, relative: bool) -> dict[str, float]:
    """One site's predictors, for a change of norm 1 or of the site's own norm.

    A first-order move is proportional to the change's norm, so each norm-like score is
    multiplied by it. The Fisher is a square, so its norm is squared. The count is
    given as it is and scaled, so depth gets the same help as traffic. The norm alone is a
    predictor too: it shows what a score adds to the scaling.

    Args:
        site: The site's row of the map.
        route: The site's ``route_site`` row.
        relative: Whether the change has the site's own norm.

    Examples:
        >>> s = {"traffic": 2.0, "count": 5, "loss_fisher": 3.0, "weight_norm": 0.5}
        >>> predictors(s, {"route": 4.0, "route_unweighted": 8.0}, True)
        {'traffic': 1.0, 'route': 2.0, 'route_unweighted': 4.0, 'count': 5,
         'count_scaled': 2.5, 'loss_fisher': 0.75, 'weight_norm': 0.5}
    """
    size = site["weight_norm"] if relative else 1.0
    return {"traffic": site["traffic"] * size, "route": route["route"] * size,
            "route_unweighted": route["route_unweighted"] * size, "count": site["count"],
            "count_scaled": site["count"] * size, "loss_fisher": site["loss_fisher"] * size**2,
            "weight_norm": site["weight_norm"]}  # fmt: skip


def joined(map_rows: list[dict], score_rows: list[dict], tests: list[dict]) -> list[dict]:
    """One row for each tested site: its predictors, and its measures averaged over draws.

    Args:
        map_rows: The rows of ``results.jsonl``.
        score_rows: The rows of ``results.routes.jsonl``.
        tests: The ``route_test`` rows of one size.
    """
    sites = {(r["kind"], r["layer"], r["index"]): r for r in map_rows if r["table"] == "site"}
    routes = {(r["kind"], r["layer"], r["index"]): r
              for r in score_rows if r["table"] == "route_site"}  # fmt: skip
    paper = {(r["kind"], r["site_layer"], r["index"]): r for r in map_rows if r["table"] == "test"}
    before = [r["coverage"] for r in score_rows if r["table"] == "route"]
    draws = defaultdict(list)
    for t in tests:
        draws[t["kind"], t["layer"], t["index"]].append(t)
    out = []
    for key, rows in draws.items():
        relative = rows[0]["size"] == "relative"
        measured = [{**route_measures(before, r["coverage"]),
                     **{k: (r if "flips" in r else paper[key])[k] for k in ("flips", "mean_drift")}}
                    for r in rows]  # fmt: skip
        out.append({"kind": key[0], "layer": key[1], "index": key[2], "draw": rows[0]["draw"],
                    "draws": len(rows), **predictors(sites[key], routes[key], relative),
                    **{m: statistics.mean(r[m] for r in measured) for m in MEASURES},
                    "each": measured})  # fmt: skip
    return out


def repeatability(sites: list[dict], measure: str) -> float | None:
    """The mean Spearman's ρ between two draws at the same sites, over the pairs of draws.

    It is the most that a predictor of one draw could be expected to reach.

    Args:
        sites: From :func:`joined`.
        measure: One of :data:`MEASURES`.
    """
    draws = min(s["draws"] for s in sites)
    values = [[s["each"][d][measure] for s in sites] for d in range(draws)]
    found = [ts.spearman(values[a], values[b]) for a in range(draws) for b in range(a)]
    found = [r for r in found if r is not None]
    return round(statistics.mean(found), 4) if found else None


def kinds(sites: list[dict]) -> list[dict]:
    """The neurons of the even draw against the heads, for each measure, below the last layer.

    Args:
        sites: From :func:`joined`.
    """
    out = []
    for draw in ("decile", "head", "top"):
        part = [s for s in sites if s["draw"] == draw]
        if part:
            out.append({"table": "kind", "draw": draw, "sites": len(part),
                        **{f"{f.__name__}_{m}": round(f(s[m] for s in part), 6)
                           for m in MEASURES for f in (statistics.mean, statistics.median)},
                        **{f"max_{m}": round(max(s[m] for s in part), 6)
                           for m in MEASURES}})  # fmt: skip
    return out


def within_kind(sites: list[dict]) -> list[dict]:
    """Each ρ over the neurons alone, and over the heads alone, of the even draw.

    A head's weights have a larger norm than a neuron's. So a pooled ρ at equal relative
    size can only tell the two kinds apart. These rows give that no credit.

    Args:
        sites: From :func:`joined`.
    """
    out = []
    for draw in ("decile", "head"):
        part = [s for s in sites if s["draw"] == draw]
        for measure in MEASURES if part else ():
            for predictor in SCORES:
                rho = ts.spearman([s[predictor] for s in part], [s[measure] for s in part])
                out.append({"table": "within_kind", "draw": draw, "predictor": predictor,
                            "measure": measure, "sites": len(part),
                            "rho": None if rho is None else round(rho, 4)})  # fmt: skip
    return out


def within_layer_lead(sites: list[dict], a: str, b: str, measure: str) -> dict:
    """The within-layer ρ of ``a`` less that of ``b``, with a paired bootstrap 95% interval.

    Each replicate draws the sites again inside each kind and layer, and ranks them anew.

    Args:
        sites: From :func:`joined`.
        a: One of :data:`SCORES`.
        b: The score to compare it with.
        measure: One of :data:`MEASURES`.
    """
    groups = defaultdict(list)
    for s in sites:
        groups[s["kind"], s["layer"]].append(s)

    def lead(part: list[dict]) -> float | None:
        """The difference of the two ρ on some sites, or None when one is flat.

        Args:
            part: The sites.
        """
        rho = [ts.within_layer_rho(part, name, measure) for name in (a, b)]
        return None if None in rho else rho[0] - rho[1]

    rng = random.Random(ts.SEED)
    drawn = (lead([rng.choice(g) for g in groups.values() for _ in g])
             for _ in range(ts.BOOTSTRAPS))  # fmt: skip
    diffs = sorted(d for d in drawn if d is not None)
    whole = lead(sites)
    ends = [diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]] if diffs else []
    return {"table": "within_layer_lead", "predictor": a, "of": b, "measure": measure,
            "difference": None if whole is None else round(whole, 4),
            "ci95": [round(d, 4) for d in ends]}  # fmt: skip


def tables(sites: list[dict], size: str) -> list[dict]:
    """Every row of one size: each kind, each ρ, and the ρ within a kind and a layer.

    Args:
        sites: From :func:`joined`.
        size: ``absolute`` or ``relative``.
    """
    even = [s for s in sites if s["draw"] in ("decile", "head")]
    rows = kinds(sites) + within_kind(sites)
    for a, b, measure in LEADS:
        rows.append(within_layer_lead(even, a, b, measure))
    for measure in MEASURES:
        for predictor in SCORES:
            rows.append(ts.correlation(even, predictor, measure))
            rows.append(ts.within_layer(even, predictor, measure))
            # A measure or a predictor that never varies has no ρ, so no difference either.
            varies = all(len({s[k] for s in even}) > 1 for k in (measure, predictor, "traffic"))
            if predictor != "traffic" and varies:
                rows.append(ts.difference(even, predictor, measure))
        # ts.difference compares with "traffic", so the route score takes that name here.
        swapped = [{**s, "traffic": s["route_unweighted"]} for s in even]
        if len({s[measure] for s in even}) > 1:
            rows.append({**ts.difference(swapped, "loss_fisher", measure),
                         "of": "route_unweighted"})  # fmt: skip
        if size == "relative":
            rows.append({"table": "repeatability", "measure": measure,
                         "rho": repeatability(even, measure)})  # fmt: skip
    return [{**r, "size": size} for r in rows]


@click.command()
@click.argument("folder", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--size", type=click.Choice(("absolute", "relative")), multiple=True,
              default=("absolute", "relative"))  # fmt: skip
def main(folder: Path, size: tuple[str, ...]) -> None:
    """Print the tables of each size, as JSON lines.

    Args:
        folder: The paper's folder.
        size: The sizes to print. One size in each process runs them side by side.
    """
    map_rows, score_rows = _read(folder / "results.jsonl"), _read(folder / "results.routes.jsonl")
    for name in size:
        tests = _read(folder / f"results.{name}.jsonl")
        for row in tables(joined(map_rows, score_rows, tests), name):
            click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
