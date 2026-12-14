"""The results of papers/explanation-guided-fixes/, from one fix plan and its reports (#7007).

The fix plan (``open-interpretability fix plan``, #13180) writes ``fits.jsonl``,
``plan.jsonl`` and ``summary.json`` in its folder. The interference report
(``open-interpretability interference --patch``, #5230) writes one JSONL file for each
draft. This script reads them and writes the paper's ``results.jsonl``. It writes these
rows:

- ``fit``: one row for each fit, with its measures.
- ``setting``: one row for each setting, with its mean measures over folds and replicates,
  their range, and its place on the frontier.
- ``plan``: the frontier, the knee, the floor and the chosen setting.
- ``report``: one row for each interference report. It gives the poles and routes that
  the fix flips, and those that the matched random change of the report flips.
- ``traffic``: one row for each report. It gives the traffic map's prediction for the
  draft (``papers/traffic-map/``, #5231), the size of the change, and the measured flips.
- ``correlation``: the Spearman correlation over the reports of each predictor with the
  poles flipped and counted. The predictors are the prediction, the size of the change and
  the token KL.

The prediction is the first-order sum over the changed sites:

    predicted = Σ_s traffic(s) · ‖ΔW_s‖

Here ΔW_s is the draft's change to the columns of site s: one neuron's write, or one
head's output.

    uv run python scripts/fix_paper_results.py --plan PLAN --reports REPORTS \\
        --out papers/explanation-guided-fixes/results.jsonl
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import click

from openinterpretability.interference.fisher import spearman

TRAFFIC = Path(__file__).parents[1] / "papers" / "traffic-map" / "results.jsonl"
DROP = ("draft", "prefix")  # local paths and long prompt text, which the paper does not use
TARGET = re.compile(r"blocks\.(\d+)\.(mlp\.W_out|attn\.W_O)$")
# A prompt of the copy family's template, "A <X> has <n> <unit> and a <Y> has <m>". A fix
# is meant to change these answers, so a broken route on one is the fix working.
COPY = re.compile(r"^An? \w+ has \w+ \w+ and an? \w+ has \w+$")


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a JSONL file.

    Args:
        path: The file.

    Returns:
        One dict for each non-empty line.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def setting_rows(summary: dict, plan: list[dict]) -> list[dict]:
    """One ``setting`` row for each point of the plan's summary.

    Args:
        summary: The plan's ``summary.json``.
        plan: The rows of the plan's ``plan.jsonl``, one for each fold and replicate.

    Returns:
        The rows, in the summary's order.

    Examples:
        >>> s = {"points": [{"name": "B", "generality": 0.5, "interference": 0.1,
        ...                  "control": False}], "frontier": ["B"], "knee": "B",
        ...      "chosen": None}
        >>> p = [{"setting": "B", "generality": 0.4, "interference": 0.1},
        ...      {"setting": "B", "generality": 0.6, "interference": 0.1}]
        >>> r = setting_rows(s, p)[0]
        >>> r["low"], r["high"], r["fits"], r["frontier"], r["knee"], r["chosen"]
        (0.4, 0.6, 2, True, True, False)
    """
    groups = defaultdict(list)
    for row in plan:
        groups[row["setting"]].append(row["generality"])
    return [{"table": "setting", "setting": p["name"], "generality": p["generality"],
             "interference": p["interference"], "control": p["control"],
             "low": min(groups[p["name"]]), "high": max(groups[p["name"]]),
             "fits": len(groups[p["name"]]), "frontier": p["name"] in summary["frontier"],
             "knee": p["name"] == summary["knee"], "chosen": p["name"] == summary["chosen"]}
            for p in summary["points"]]  # fmt: skip


def report_row(name: str, rows: list[dict]) -> dict:
    """The ``report`` row of one interference report.

    A flip *counts* when no noise floor flips the same pole or route (#5230). A broken route
    on a prompt of the copy family (:data:`COPY`) is the fix working. So the row also counts
    the broken routes on the other prompts.

    Args:
        name: The draft's name, such as ``C-r1-f0-s0-mu1``.
        rows: The report's rows.

    Returns:
        The row.

    Examples:
        >>> u = lambda c, r, k: {"table": "unit", "slug": "p", "pearson": 0.5,
        ...     "flips": {"changed": c, "floor:random": r}, "counts": k}
        >>> s = {"table": "summary", "verdict": "interference", "routes_broken": ["a"],
        ...      "routes": 2, "footprint": 9, "token_kl": {"changed": 0.1,
        ...      "floor:random": 0.2}, "poles_tested": 2}
        >>> rt = {"table": "route", "prompt": "A dog has four legs and a cat has two",
        ...       "flips": {"changed": True, "floor:random": True}, "counts": False}
        >>> ex = {"table": "route", "prompt": "The sun rises in the", "counts": True}
        >>> r = report_row("C", [s, u(True, False, True), u(False, True, False), rt, ex])
        >>> r["flipped"], r["flipped_random"], r["counted"], r["mean_drift"]
        (1, 1, 1, 0.5)
        >>> r["routes_broken"], r["answer_routes_random"], r["routes_broken_other"]
        (1, 1, ['The sun rises in the'])
    """
    summary = next(r for r in rows if r["table"] == "summary")
    units = [r for r in rows if r["table"] == "unit"]
    routes = [r for r in rows if r["table"] == "route"]
    answers = [r for r in routes if r.get("flips")]
    return {"table": "report", "draft": name, "verdict": summary["verdict"],
            "poles": summary["poles_tested"],
            "flipped": sum(u["flips"]["changed"] for u in units),
            "flipped_random": sum(u["flips"]["floor:random"] for u in units),
            "counted": sum(u["counts"] for u in units),
            "mean_drift": statistics.fmean(1 - u["pearson"] for u in units
                                           if u["pearson"] is not None),
            "routes": summary["routes"], "routes_broken": len(summary["routes_broken"]),
            "routes_broken_names": summary["routes_broken"],
            "routes_broken_other": [r["prompt"] for r in routes
                                    if r["counts"] and not COPY.match(r["prompt"])],
            "answer_routes": len(answers),
            "answer_routes_changed": sum(r["flips"]["changed"] for r in answers),
            "answer_routes_random": sum(r["flips"]["floor:random"] for r in answers),
            "footprint": summary["footprint"],
            "token_kl": summary["token_kl"]["changed"],
            "token_kl_random": summary["token_kl"]["floor:random"]}  # fmt: skip


def site_traffic(rows: list[dict]) -> dict[tuple[int, str], list[tuple[slice, float]]]:
    """Each changed parameter's sites, as column slices with their traffic.

    Args:
        rows: The traffic map's rows. Its ``site`` rows are read.

    Returns:
        ``(layer, target)`` to ``[(columns, traffic)]``, where ``target`` is ``mlp.W_out``
        or ``attn.W_O``.

    Examples:
        >>> s = {"table": "site", "kind": "head", "layer": 2, "start": 64, "stop": 128,
        ...      "traffic": 0.5}
        >>> site_traffic([s])[(2, "attn.W_O")]
        [(slice(64, 128, None), 0.5)]
    """
    out: dict[tuple[int, str], list[tuple[slice, float]]] = defaultdict(list)
    for r in rows:
        if r.get("table") == "site":
            target = "mlp.W_out" if r["kind"] == "mlp" else "attn.W_O"
            out[(r["layer"], target)].append((slice(r["start"], r["stop"]), r["traffic"]))
    return dict(out)


def predicted(deltas: list[tuple[str, object]], sites: dict) -> tuple[float, float]:
    """The traffic map's prediction for a set of weight changes, and their size.

    Args:
        deltas: ``(target, ΔW)`` pairs, with ΔW of shape ``[out, in]``.
        sites: The sites of :func:`site_traffic`.

    Raises:
        ValueError: A target is not an MLP write or a head output.

    Returns:
        ``(Σ_s traffic(s) · ‖ΔW_s‖, Σ_s ‖ΔW_s‖)`` over the sites.

    Examples:
        >>> import torch
        >>> d = torch.zeros(2, 4); d[:, 1] = torch.tensor([3.0, 4.0])
        >>> s = {(0, "mlp.W_out"): [(slice(i, i + 1), float(i)) for i in range(4)]}
        >>> predicted([("blocks.0.mlp.W_out", d)], s)
        (5.0, 5.0)
    """
    score = size = 0.0
    for target, delta in deltas:
        match = TARGET.match(target)
        if match is None:
            raise ValueError(f"no traffic for target {target!r}")
        for columns, traffic in sites[(int(match[1]), match[2])]:
            norm = float(delta[:, columns].norm())
            score += traffic * norm
            size += norm
    return score, size


def exact_p(xs: list[float], ys: list[float], rho: float) -> float:
    """The two-sided exact p of a Spearman correlation, over every order of ``ys``.

    Args:
        xs: The first values.
        ys: The second values, one for each value of ``xs``. Every order is tried, so keep
            the list short: 8 values give 40,320 orders.
        rho: The observed correlation.

    Returns:
        The share of orders whose correlation is at least as far from 0 as ``rho``.

    Examples:
        >>> exact_p([1, 2, 3], [1, 2, 3], 1.0)  # 2 of the 6 orders reach |rho| = 1
        0.333333
    """
    orders = list(itertools.permutations(ys))
    hits = sum(abs(spearman(xs, list(o)) or 0.0) >= abs(rho) - 1e-9 for o in orders)
    return round(hits / len(orders), 6)


def correlations(traffic: list[dict]) -> list[dict]:
    """The ``correlation`` rows: each predictor's Spearman correlation with each outcome.

    Args:
        traffic: The ``traffic`` rows, one for each report.

    Returns:
        One row for each predictor and outcome, with the exact p of :func:`exact_p`. The
        correlation and its p are ``None`` when one side is constant.

    Examples:
        >>> t = [{"predicted": p, "change_norm": 1.0, "token_kl": p, "flipped": f,
        ...       "counted": f} for p, f in ((1.0, 5), (2.0, 9), (3.0, 7))]
        >>> [(r["rho"], r["p"]) for r in correlations(t)][:3]  # predicted, then change_norm
        [(0.5, 1.0), (0.5, 1.0), (None, None)]
    """
    rows = []
    for p in ("predicted", "change_norm", "token_kl"):
        for o in ("flipped", "counted"):
            xs, ys = [r[p] for r in traffic], [r[o] for r in traffic]
            rho = spearman(xs, ys)
            rows.append({"table": "correlation", "predictor": p, "outcome": o,
                         "reports": len(traffic),
                         "rho": None if rho is None else round(rho, 6),
                         "p": None if rho is None else exact_p(xs, ys, rho)})  # fmt: skip
    return rows


def draft_deltas(draft: dict) -> list[tuple[str, object]]:  # pragma: no cover
    """Each op's change ΔW = B·A, read from the tensor store.

    Args:
        draft: The draft patch.
    """
    from openinterpretability.patches.tensors import load

    return [(op["targets"][0], load(op["params"]["B"]) @ load(op["params"]["A"]))
            for op in draft["ops"]]  # fmt: skip


@click.command()
@click.option("--plan", "plan_dir", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path))  # fmt: skip
@click.option("--reports", required=True,
              type=click.Path(exists=True, file_okay=False, path_type=Path))  # fmt: skip
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(plan_dir: Path, reports: Path, out: Path) -> None:  # pragma: no cover
    """Write the paper's results from the plan in PLAN and the reports in REPORTS.

    Args:
        plan_dir: The fix plan's folder.
        reports: The folder of the reports, one ``<draft>.jsonl`` for each draft.
        out: The results file.
    """
    summary = json.loads((plan_dir / "summary.json").read_text())
    rows = [{"table": "fit", **{k: v for k, v in r.items() if k not in DROP}}
            for r in read_jsonl(plan_dir / "fits.jsonl")]  # fmt: skip
    rows += setting_rows(summary, read_jsonl(plan_dir / "plan.jsonl"))
    rows.append({"table": "plan", "frontier": summary["frontier"], "knee": summary["knee"],
                 "floor": summary["floor"], "chosen": summary["chosen"]})  # fmt: skip
    sites = site_traffic(read_jsonl(TRAFFIC))
    for path in sorted(reports.glob("*.jsonl")):
        report = report_row(path.stem, read_jsonl(path))
        draft = json.loads((plan_dir / "drafts" / f"{path.stem}.json").read_text())
        score, size = predicted(draft_deltas(draft), sites)
        rows += [
            report,
            {
                "table": "traffic",
                "draft": path.stem,
                "predicted": score,
                "change_norm": size,
                "flipped": report["flipped"],
                "counted": report["counted"],
                "mean_drift": report["mean_drift"],
                "token_kl": report["token_kl"],
            },
        ]
    rows += correlations([r for r in rows if r["table"] == "traffic"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
