"""Write the results of papers/spd-input-projections/ from six SPD runs.

``--logs`` holds each run's ``train.log``: ``A.log`` to ``D.log``, ``C-constant.log`` for run
E and ``F.log`` for run F. Run E continues run C at a constant learning rate (#4104). Run F
starts from 4 copies of each neuron (#6048). The split rows come from
``scripts/spd_splits.py``. A log read back from Google Drive has Markdown escapes, and this
script removes them. It needs no model and no checkpoint.

    uv run python scripts/spd_input_results.py --logs exchange/spd-logs \\
        --out papers/spd-input-projections/results.jsonl
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

import click

ANALYSES = Path(__file__).parents[1] / "docs" / "analyses"
COMPARES = {"C": "spd-baseline-colab-both-random.json", "D": "spd-baseline-colab-both-neurons.json",
            "E": "spd-baseline-colab-both-random-constant-lr.json",
            "F": "spd-baseline-colab-both-split4.json"}  # fmt: skip
CURVES = "spd-baseline-up-neurons.json"
LAYERS = range(12)
LOGS = {"A": "A.log", "B": "B.log", "C": "C.log", "D": "D.log", "E": "C-constant.log",
        "F": "F.log"}  # fmt: skip
SPLITS = "spd-splits.json"  # run F's splits, from scripts/spd_splits.py
PAIR = ("C", "D")  # the runs whose active counts set each site's one count (#4104)
# The weight of each logged loss, from the notebook's settings and train_spd.py's defaults.
WEIGHTS = {"faith": 1e7, "imp": 6e-5, "stoch": 0.5, "layerwise": 0.5, "ci_masked": 1.0,
           "ci_output": 10.0}  # fmt: skip
SETTLED_FROM = 40_000  # the evaluations that give each run's mean objective
# Run E's first evaluation, at step 50,000, comes one step after its new optimizer started:
# its gates keep 14,418 subcomponents active, against about 5,100 from step 51,000 on.
SETTLED_FROM_RUN = {"E": 51_000}
ALIVE = re.compile(r"^L(\d+(?:\.up)?): (\d+) of \d+ subcomponents alive")


def read_log(path: Path) -> tuple[list[dict], dict[str, int]]:
    """Return a log's evaluation rows, and each site's count of alive subcomponents.

    Args:
        path: Path to the ``train.log`` file.
    """
    rows, alive = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.replace("\\", "")
        if clean.startswith("step "):
            rows.append(json.loads(clean[clean.index("{") : clean.rindex("}") + 1]))
        elif found := ALIVE.match(clean):
            alive[found[1]] = int(found[2])
    return rows, alive


def neurons_for_fit(curve: dict[str, float], fit: float) -> float:
    """Return the neurons per token that reach ``fit``, interpolated on a log scale of k.

    Args:
        curve: The fit at each count, keyed by the count as text.
        fit: Target explained-variance fit.
    """
    points = sorted((int(k), value) for k, value in curve.items())
    if fit <= points[0][1]:
        return float(points[0][0])
    for (k1, fit1), (k2, fit2) in zip(points, points[1:], strict=False):
        if fit1 < fit <= fit2:
            return k1 * (k2 / k1) ** ((fit - fit1) / (fit2 - fit1))
    return float(points[-1][0])


def fit_at(curve: dict[str, float], k: float) -> float:
    """Return a curve's fit at ``k``, interpolated on a log scale of k between its points.

    Args:
        curve: The fit at each count, keyed by the count as text.
        k: The count, between the curve's lowest and highest counts.

    Raises:
        ValueError: ``k`` is outside the curve's counts.
    """
    points = sorted((int(count), value) for count, value in curve.items())
    for (k1, fit1), (k2, fit2) in zip(points, points[1:], strict=False):
        if k1 <= k <= k2:
            return fit1 + (fit2 - fit1) * math.log(k / k1) / math.log(k2 / k1)
    raise ValueError(f"{k} is outside the curve's counts {points[0][0]}–{points[-1][0]}")


def count_rows(layers: dict[str, dict], curves: dict[str, dict]) -> list[dict]:
    """Return each run's fit at one count per site: the lower of runs C and D's counts (#4104).

    Each token keeps its k subcomponents of highest importance (``spd_curve``). So the run
    with more active subcomponents is cut down to the other run's count. The neuron baseline
    keeps each token's k best neurons at the same count.

    Args:
        layers: Each run's ``spd_compare.py`` result per site, with runs C and D among them.
        curves: The neuron baseline's curve of each input projection.

    Returns:
        One row per site, with each run's fit and the baseline's fit at the one count.
    """
    rows = []
    for site, pair in layers["C"].items():
        k = min(layers[run][site]["spd_l0"] for run in PAIR)
        baseline = curves[site] if site.endswith(".up") else pair["neuron_curve"]
        fits = {run: round(fit_at(runs[site]["spd_curve"], k), 3) for run, runs in layers.items()}
        rows.append({
            "kind": "count", "site": site, "layer": int(site.split(".")[0]),
            "matrix": "up" if site.endswith(".up") else "down", "k": k,
            "fit": fits, "neurons": round(fit_at(baseline, k), 3),
        })  # fmt: skip
    return rows


def site_row(run: str, site: str, row: dict, curve: dict, alive: dict) -> dict:
    """Return one site's results in one run.

    Args:
        run: Run label, such as ``"C"``.
        site: Site name, such as ``"4"`` or ``"4.up"``.
        row: One site's metrics from ``spd_compare.py``.
        curve: Baseline neuron fit at each count, keyed by count as text.
        alive: Count of alive subcomponents at each site.
    """
    fit, active = row["spd_explained_variance"], row["spd_l0"]
    same = curve.get(str(round(active)), row.get("neurons_at_spd_l0"))
    need = neurons_for_fit(curve, fit)
    return {
        "kind": "site", "run": run, "site": site, "layer": int(site.split(".")[0]),
        "matrix": "up" if site.endswith(".up") else "down",
        "explained_variance": fit, "active": active,
        "best_neuron_cosine": row["best_neuron_cosine_median"],
        "share_over_0_7": row["share_best_neuron_cosine_over_0.7"],
        "drift_cosine": row["drift_cosine_median"],
        "neurons_same_count": same, "neurons_for_fit": round(need, 1),
        "neurons_per_active": round(need / active, 3), "alive": alive[site],
    }  # fmt: skip


def summary_row(run: str, rows: list[dict]) -> dict:
    """Return one run's whole-model results, with its objective over the settled evaluations.

    Args:
        run: Run label, such as ``"A"``.
        rows: Evaluation log rows for the run.
    """
    start = SETTLED_FROM_RUN.get(run, SETTLED_FROM)
    settled = [row for row in rows if row["step"] >= start]
    objective = [sum(w * row[name] for name, w in WEIGHTS.items()) for row in settled]
    mean = {name: statistics.mean(row[name] for row in settled) for name in WEIGHTS}
    return {
        "kind": "summary", "run": run, "evaluations": len(settled),
        "active_total": round(sum(rows[-1]["l0"].values()), 1),
        "objective": round(statistics.mean(objective), 3),
        "objective_sd": round(statistics.stdev(objective), 3),
        "importance_term": round(WEIGHTS["imp"] * mean["imp"], 3),
        "output_term": round(WEIGHTS["ci_output"] * mean["ci_output"], 3),
        "kl": rows[-1]["kl_ci"], "unrecovered": rows[-1]["ce_unrecovered"],
        "kl_settled": round(statistics.mean(row["kl_ci"] for row in settled), 4),
        "unrecovered_settled": round(statistics.mean(r["ce_unrecovered"] for r in settled), 4),
    }  # fmt: skip


def split_rows(splits: dict) -> list[dict]:
    """Return run F's split rows: one per site, and one per site type and standing.

    Args:
        splits: ``scripts/spd_splits.py measure``'s result.
    """
    rows = [{"kind": "split_site", "site": site, "layer": int(site.split(".")[0]),
             "matrix": "up" if site.endswith(".up") else "down",
             **{k: v for k, v in row.items() if k != "coactivation"},
             **{f"jaccard_{k}": v for k, v in row["coactivation"].items()}}
            for site, row in splits["sites"].items()]  # fmt: skip
    rows += [{"kind": "split_standing", "matrix": matrix, "standing": standing, **cell}
             for matrix, cells in splits["standing"].items()
             for standing, cell in cells.items()]  # fmt: skip
    meta = {k: splits[k] for k in ("copies", "split_below", "bins", "tokens")}
    return [{"kind": "split_settings", **meta}, *rows]


def trace_row(run: str, row: dict) -> dict:
    """Return one evaluation of one run, with its per-site values when the log has them.

    Args:
        run: Run label, such as ``"A"``.
        row: One evaluation row from the training log.
    """
    trace = {"kind": "trace", "run": run, "step": row["step"], "kl": row["kl_ci"],
             "unrecovered": row["ce_unrecovered"]}  # fmt: skip
    if "explained_variance" in row:
        trace |= {"explained_variance": row["explained_variance"], "active": row["l0"]}
    return trace


@click.command()
@click.option("--logs", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(logs, out):
    """Write the paper's results to ``--out``.

    Args:
        logs: Folder that holds each run's training log.
        out: Output JSONL file path.
    """
    curves = json.loads((ANALYSES / CURVES).read_text())["curves"]
    results, compared = [], {}
    for run, name in LOGS.items():
        rows, alive = read_log(logs / name)
        results.append(summary_row(run, rows))
        results += [trace_row(run, row) for row in rows]
        if run in COMPARES:
            layers = json.loads((ANALYSES / COMPARES[run]).read_text())["layers"]
            compared[run] = layers
            for site, row in layers.items():
                curve = curves[site] if site.endswith(".up") else row["neuron_curve"]
                results.append(site_row(run, site, row, curve, alive))
    results += [{"kind": "up_curve", "site": s, "curve": c} for s, c in curves.items()]
    results += count_rows(compared, curves)
    results += [{"kind": "spd_curve", "run": run, "site": site, "curve": row["spd_curve"]}
                for run, layers in compared.items() for site, row in layers.items()]  # fmt: skip
    results += split_rows(json.loads((ANALYSES / SPLITS).read_text()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as lines:
        lines.writelines(json.dumps(row) + "\n" for row in results)
    click.echo(f"Wrote {out}: {len(results)} rows")


if __name__ == "__main__":
    main()
