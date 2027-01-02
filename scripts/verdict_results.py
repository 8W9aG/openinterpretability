"""Gather #3960's runs into papers/verdict-prediction/results.jsonl, one row per number.

Each row has a ``table`` that names what it holds. The inputs are the JSON files of the
run scripts, in one folder. The paper's Reproduce appendix gives the commands and names.
The cost rows are counted here, from the registry's records and from the Claude Code
session logs in ``logs/explain/``.

    uv run python scripts/verdict_results.py --runs <folder> --wiki wiki \\
        --out papers/verdict-prediction/results.jsonl
"""

from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import click

UNTIL = "2026-11-28T14:52:00Z"  # the end of the pilot window that the replays score


def family(model: str) -> str:
    """The agent family of a model name: claude, deepseek, meta or other.

    Args:
        model: A record's ``submitting_agent_model``.

    Returns:
        The family.

    >>> family("external/claude-opus-5-5"), family("external/muse-spark-1.3"), family("x")
    ('claude', 'meta', 'other')
    """
    if "claude" in model:
        return "claude"
    if "deepseek" in model:
        return "deepseek"
    return "meta" if "muse" in model else "other"


def cost_rows(  # long-function: two sources of cost, one loop each
    wiki: Path, sessions: Path
) -> list[dict]:
    """The mean priced cost of an experiment record by the proposer's family, and of a session.

    Args:
        wiki: The registry.
        sessions: The folder of Claude Code session results (``logs/explain``).

    Returns:
        One row per family, and one for the sessions.
    """
    priced, total = defaultdict(list), defaultdict(int)
    # A record prices its own calls only; the harness session is in its logs.
    for path in glob.iglob(str(wiki / "experiments" / "**" / "*.json"), recursive=True):
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (record.get("verdict") or {}).get("status"):
            continue
        sub = record["submission"]
        fam = family(sub.get("submitting_agent_model") or "")
        total[fam] += 1
        calls = ((sub.get("provenance") or {}).get("costs") or {}).get("llm_calls") or []
        if calls and all(c.get("cost_usd") is not None for c in calls):
            priced[fam].append(sum(c["cost_usd"] for c in calls))
    rows = [
        {
            "table": "cost",
            "family": fam,
            "records": total[fam],
            "priced": len(v),
            "mean_usd": statistics.mean(v),
            "median_usd": statistics.median(v),
        }
        for fam, v in sorted(priced.items())
        if fam != "other"
    ]
    costs = []
    for path in glob.glob(str(sessions / "*.json")):
        try:
            cost = json.loads(Path(path).read_text(encoding="utf-8")).get("total_cost_usd")
        except (OSError, ValueError, AttributeError):
            continue
        if cost is not None:
            costs.append(cost)
    if costs:
        rows.append(
            {
                "table": "cost",
                "family": "claude_code_session",
                "records": len(costs),
                "priced": len(costs),
                "mean_usd": statistics.mean(costs),
                "median_usd": statistics.median(costs),
            }
        )
    return rows


def pilot_rows(outcomes: list[dict], world: dict) -> list[dict]:
    """How the pilot's attempts on its targets split, before the replays' window ends.

    Args:
        outcomes: ``replay_draws.py outcomes``'s rows.
        world: ``replay_draws.py world``'s output.

    Returns:
        One row: attempts, units, units verified, attempts on units that never verified,
        failed attempts before a VERIFIED, and the attempts each verified unit took.
    """
    targets = {t["slug"] for t in world["targets"]}
    # Count an attempt on the target's other pole against the target, as the run does.
    by: dict[str, list] = defaultdict(list)
    for row in outcomes:
        if row["time"] >= UNTIL:
            continue
        slug = row["slug"]
        other = slug.replace("-negative", "-positive") if slug.endswith("-negative") else None
        key = slug if slug in targets else (other if other in targets else None)
        if key:
            by[key].append(row["status"] if key == slug else "OTHER_POLE")
    verified = {k for k, v in by.items() if "VERIFIED" in v}
    later = {  # the targets that failed in the window and passed after it
        row["slug"]
        for row in outcomes
        if row["time"] >= UNTIL and row["status"] == "VERIFIED" and row["slug"] in by
    } - verified
    taken = defaultdict(int)
    for k in verified:
        taken[by[k].index("VERIFIED") + 1] += 1
    return [
        {
            "table": "pilot",
            "attempts": sum(map(len, by.values())),
            "units": len(by),
            "verified": len(verified),
            "never_verified_attempts": sum(len(v) for k, v in by.items() if k not in verified),
            "failures_before_verified": sum(by[k].index("VERIFIED") for k in verified),
            "passed_after_window": len(later),
            "attempts_to_verify": dict(sorted(taken.items())),
        }
    ]


def joint_rows(outcomes: list[dict], world: dict) -> list[dict]:
    """The joint run's size and verified targets (#8049).

    Args:
        outcomes: ``replay_draws.py outcomes --run``'s rows.
        world: ``replay_draws.py world --prompts``'s output.

    Returns:
        One row: prompts, targets, joint picks, experiments, verified targets and start.
    """
    verified = {row.get("target") or row["slug"] for row in outcomes if row["status"] == "VERIFIED"}
    return [
        {
            "table": "joint_run",
            "prompts": len(world["prompts"]),
            "targets": len(world["targets"]),
            "picks": sum(t["gain"] is not None for t in world["targets"]),
            "experiments": len(outcomes),
            "verified": len(verified),
            "start": world["coverage"],
        }
    ]


def replay_rows(name: str, result: dict) -> list[dict]:
    """One row per rule of a replay, with the median trace of the rules that kept one.

    Args:
        name: The replay's label, from its file name.
        result: ``replay_draws.py replay --out``'s JSON.

    Returns:
        The rows.
    """
    rows = []
    for rule, s in result["rules"].items():
        counts = s.get("counts") or []
        done = [c for c in counts if c is not None]
        row = {
            "table": "replay",
            "replay": name,
            "rule": rule,
            "goal": result["goal"],
            "experiments": statistics.median(done) if done else None,
            "reached": s.get("reached", len(done)),
            "seeds": s.get("seeds", len(counts)),
            "coverage": s.get("coverage", result["goal"]),
        }
        traces = s.get("traces")
        if traces and row["experiments"] is not None:  # the seed whose count is the median's
            lengths = [len(t) for t in traces]
            seed = min(range(len(traces)), key=lambda k: (abs(lengths[k] - row["experiments"]), k))
            row["trace"], row["trace_seed"] = traces[seed], seed
        rows.append(row)
    return rows


def hazard_rows(runs: Path) -> list[dict]:
    """The unit-level hazard model's checks (#7959), from the files that exist in ``runs``.

    Args:
        runs: The folder of run outputs.

    Returns:
        One row per check on settled units, and one for the run that pursued its units.
    """
    out = []
    for within in (3, 5):
        path = runs / f"hazard-check{within}.json"
        if path.exists():
            found = json.loads(path.read_text(encoding="utf-8"))
            for model, s in found["scores"].items():
                out.append({"table": "hazard_check", "within": within, "units": found["units"],
                            "passed": found["passed"], "model": model} | s)  # fmt: skip
    path = runs / "hazard-joint.json"
    if path.exists():
        found = json.loads(path.read_text(encoding="utf-8"))
        out.append({"table": "hazard_joint"} | {k: v for k, v in found.items() if k != "each"})
        out += [{"table": "hazard_joint_unit"} | u for u in found["each"]]
    return out


def dataset_rows(rows_file: Path) -> list[dict]:
    """The dataset's size, and the units whose end is known (#3960).

    A unit's end is known when it passed, or failed 3 attempts or more before any pass.

    Args:
        rows_file: ``verdict_dataset.py``'s rows.

    Returns:
        One row.
    """
    every = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in every if not r["after_verified"]]
    units: dict[str, list[int]] = defaultdict(list)
    for r in kept:
        units[r["unit"]].append(r["verified"])
    settled = [u for u, v in units.items() if any(v) or len(v) >= 3]
    return [
        {
            "table": "dataset",
            "attempts": len(every),
            "units": len({r["unit"] for r in every}),
            "passed": sum(r["verified"] for r in every),
            "kept_attempts": len(kept),
            "kept_passed": sum(r["verified"] for r in kept),
            "settled_units": len(settled),
            "settled_passed": sum(1 for u in settled if any(units[u])),
        }
    ]


def agent_rows(rows_file: Path, least: int = 100) -> list[dict]:
    """The pass rate of the attempts up to each unit's first pass, by the explaining model.

    Args:
        rows_file: ``verdict_dataset.py``'s rows.
        least: The fewest attempts a model needs for a row.

    Returns:
        One row per model with at least ``least`` attempts.
    """
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for line in rows_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["after_verified"]:
            continue
        tally[row["proposer"]][0] += 1
        tally[row["proposer"]][1] += row["verified"]
    return [
        {
            "table": "agent",
            "model": model,
            "family": family(model),
            "attempts": n,
            "passed": k,
            "rate": k / n,
        }
        for model, (n, k) in sorted(tally.items())
        if n >= least
    ]


@click.command()
@click.option(
    "--runs", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
@click.option(
    "--wiki", type=click.Path(exists=True, file_okay=False, path_type=Path), default=Path("wiki")
)
@click.option("--sessions", type=click.Path(path_type=Path), default=Path("logs/explain"))
@click.option(
    "--rows",
    "rows_file",
    type=click.Path(exists=True, path_type=Path),
    help="verdict_dataset.py's rows, for the pass rate of each agent model.",
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(  # long-function: one table of results per input
    runs: Path, wiki: Path, sessions: Path, rows_file: Path | None, out: Path
) -> None:
    """Write one row per number of the paper, from the run outputs in RUNS.

    \f
    Args:
        runs: The folder of run outputs.
        wiki: The registry, for the costs.
        sessions: The session logs, for the cost of a Claude Code session.
        rows_file: The dataset, for the pass rate of each agent model.
        out: The results file.
    """
    rows: list[dict] = []
    load = lambda name: json.loads((runs / name).read_text(encoding="utf-8"))  # noqa: E731
    for split, scores in load("predict.json")["scores"].items():
        for method, s in scores.items():
            rows.append({"table": "auc", "split": split, "method": method} | s)
    for split, s in load("calibration.json").items():
        for prob, v in s["scores"].items():
            rows.append({"table": "calibration", "split": split, "probability": prob} | v)
        rows.append(
            {
                "table": "uncertainty",
                "split": split,
                "brier_by_knowledge_tercile": s["brier_by_knowledge_tercile"],
                "spearman": s["uncertainty_vs_error"],
                "beta_bins_inside": sum(b["inside"] for b in s["beta_bins"]),
                "beta_bins": len(s["beta_bins"]),
            }
        )
    for split, s in load("tuned.json").items():
        for prob, v in s["scores"].items():
            rows.append(
                {"table": "calibration", "split": f"{split}_tuned", "probability": prob} | v
            )
        rows.append(
            {
                "random_strength": [f["params"]["random_strength"] for f in s["folds"]],
                "table": "tuning",
                "split": split,
                "features_kept": [len(f["features"]) for f in s["folds"]],
                "iterations": [f["params"]["iterations"] for f in s["folds"]],
            }
        )
        kept = [set(f["features"]) for f in s["folds"]]
        if split == "unit":
            rows.append({"table": "stable_features", "features": sorted(set.intersection(*kept))})
    for point in load("curve.json"):
        rows.append({"table": "learning"} | point)
    for path in sorted(runs.glob("replay*.json")) + [runs / "kelly.json"]:
        if path.exists():
            rows += replay_rows(path.stem, json.loads(path.read_text(encoding="utf-8")))
    rows += pilot_rows(load("outcomes.json"), load("world.json"))
    if (runs / "joint-outcomes.json").exists() and (runs / "joint-world.json").exists():
        rows += joint_rows(load("joint-outcomes.json"), load("joint-world.json"))
    rows += hazard_rows(runs)
    rows += cost_rows(wiki, sessions)
    if rows_file is not None:
        rows += agent_rows(rows_file) + dataset_rows(rows_file)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=float) + "\n")
    click.echo(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    sys.exit(main())
