"""Count what it cost to explain the copy family's 302 prompts (#5240, experiment 10).

The script reads only records in the repo. It needs no model:

- the explanation record of each of the 302 prompts of #7005, the first one written
  after the frozen commit (2026-12-12 20:24 UTC);
- every Pythia-70m experiment record, with the time in its file name and its verdict;
- the fixed record of #5220, for the fix's footprint and the failures it fixes.

It writes ``docs/analyses/explanation-cost.jsonl``. The first row is the metadata.

Usage:
    uv run python scripts/explanation_cost.py
"""

import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = "EleutherAI--pythia-70m"
PROMPTS = ROOT / "docs/analyses/explanation-cost-prompts.txt"
FIX = ROOT / "wiki/fixes" / MODEL_DIR / "1ca26bf312ef/20261219T050717Z.json"
OUT = ROOT / "docs/analyses/explanation-cost.jsonl"
START = "20261126T231957Z"  # the Plan comment of #7005, which started the campaign
FREEZE = "20261212T202400Z"  # the frozen commit 57e8273, where every prompt was at 0.8
TARGET = 0.8  # the coverage target of #7005, as the maintainer set it on 2026-12-09
STAMP = re.compile(r"^\d{8}T\d{6}Z$")
LABEL = re.compile(r"^L(\d+)/(H|N)(\d+)([+\u2212-]?)$")


def stamp(iso: str) -> str:
    """Return an ISO 8601 time in the records' file-name form, such as 20261212T202400Z.

    Args:
        iso: A time such as ``2026-12-16T06:15:15.490538Z``.
    """
    when = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(UTC)
    return when.strftime("%Y%m%dT%H%M%SZ")


def unit_dir(label: str) -> str:
    """Return the experiment folder of a unit label, such as ``L4/N1700-positive``.

    Args:
        label: A unit label of an explanation record: ``L2/H3``, ``L4/N1700+`` or
            ``L3/N1183−`` (a minus sign, or a hyphen).

    Raises:
        ValueError: The label is not a head or a neuron pole.
    """
    match = LABEL.match(label)
    if match is None:
        raise ValueError(f"not a unit label: {label!r}")
    layer, kind, index, sign = match.groups()
    if kind == "H":
        return f"L{layer}/H{index}"
    if not sign:
        raise ValueError(f"a neuron pole needs a sign: {label!r}")
    return f"L{layer}/N{index}-{'positive' if sign == '+' else 'negative'}"


def select_records(records: list[dict], prompts: list[str], after: str) -> dict[str, dict]:
    """Return each prompt's first explanation record written at or after ``after``.

    Args:
        records: Explanation records, each with ``prompt`` and ``written``.
        prompts: The prompts to select.
        after: The earliest time, in file-name form.

    Raises:
        KeyError: A prompt has no record at or after ``after``.
    """
    best: dict[str, dict] = {}
    wanted = set(prompts)
    for record in records:
        prompt = record["prompt"]
        if prompt not in wanted or stamp(record["written"]) < after:
            continue
        if prompt not in best or record["written"] < best[prompt]["written"]:
            best[prompt] = record
    missing = [p for p in prompts if p not in best]
    if missing:
        raise KeyError(f"no record after {after} for {len(missing)} prompts: {missing[:3]}")
    return {p: best[p] for p in prompts}


@dataclass(frozen=True)
class Attempt:
    """One experiment record: its unit folder, its time and its verdict."""

    unit: str
    time: str
    status: str


def first_verified(attempts: list[Attempt]) -> dict[str, str]:
    """Return the time of each unit's first VERIFIED record.

    Args:
        attempts: Experiment records.
    """
    first: dict[str, str] = {}
    for a in attempts:
        if a.status == "VERIFIED" and (a.unit not in first or a.time < first[a.unit]):
            first[a.unit] = a.time
    return first


def cost_summary(
    selected: dict[str, dict], attempts: list[Attempt], start: str, end: str, target: float
) -> dict:
    """Count the experiments that the prompts' explanations used, before and in the window.

    A prompt's units are its record's pruned minimal set, the units that its coverage
    keeps. A unit is *reused* when it had a VERIFIED record before ``start``. Records
    after ``end`` are not counted.

    Args:
        selected: Each prompt's explanation record.
        attempts: Every experiment record of the model.
        start: The start of the campaign window, in file-name form.
        end: The end of the window, in file-name form.
        target: The coverage target.

    Returns:
        A dict of counts and shares, as written to the analysis file.
    """
    per_prompt = {p: [unit_dir(u) for u in r["coverage_detail"]["minimal_units"]]
                  for p, r in selected.items()}  # fmt: skip
    sizes = [len(units) for units in per_prompt.values()]
    served = Counter(u for units in per_prompt.values() for u in set(units))
    union = set(served)
    kept = [a for a in attempts if a.time <= end]
    before = [a for a in kept if a.time < start]
    window = [a for a in kept if a.time >= start]
    verified_at = first_verified(kept)
    reused = {u for u in union if verified_at.get(u, end) < start}
    new = {u for u in union if u in verified_at and verified_at[u] >= start}
    on_union = [a for a in window if a.unit in union]
    coverage = [r["prompt_coverage"] for r in selected.values()]
    n = len(selected)
    return {
        "prompts": n,
        "at_target": sum(c >= target for c in coverage),
        "coverage_min": round(min(coverage), 4),
        "coverage_mean": round(statistics.mean(coverage), 4),
        "units_per_prompt_median": statistics.median(sizes),
        "units_per_prompt_min": min(sizes),
        "units_per_prompt_max": max(sizes),
        "unit_uses": sum(sizes),
        "distinct_units": len(union),
        "distinct_heads": sum("/H" in u for u in union),
        "prompts_per_unit_median": statistics.median(served.values()),
        "units_in_every_prompt": sum(v == n for v in served.values()),
        "units_in_one_prompt": sum(v == 1 for v in served.values()),
        "reused_units": len(reused),
        "new_units": len(new),
        "unverified_units": len(union - reused - new),
        "experiments_before": len(before),
        "experiments_window": len(window),
        "verified_window": sum(a.status == "VERIFIED" for a in window),
        "experiments_window_on_units": len(on_union),
        "experiments_before_on_units": sum(a.unit in union for a in before),
        "experiments_per_prompt": round(len(window) / n, 2),
        "experiments_per_new_unit": round(len(on_union) / len(new), 2) if new else None,
    }


def footprint_summary(fix: dict, union: set[str]) -> dict:
    """Count the fix's footprint units, the share studied, and the failures it fixes.

    Args:
        fix: The fixed record of #5220.
        union: The experiment folders of the units that the explanations use.

    Returns:
        A dict of counts, as written to the analysis file.
    """
    report = fix["chosen"]["interference"]
    held = fix["chosen"]["reproduction"]
    train = sum(e["after"] == e["target"] for e in fix["evidence"])
    stopped = [s.split("/", 1)[1] for s in fix["stopped_footprint"]]
    return {
        "setting": fix["chosen"]["setting"],
        "footprint": report["footprint"],
        "unstudied": report["unstudied"],
        "studied": report["footprint"] - report["unstudied"],
        "studied_share": round(1 - report["unstudied"] / report["footprint"], 4),
        "stopped": len(stopped),
        "stopped_in_explanations": sum(s in union for s in stopped),
        "fixed_train": train,
        "train": len(fix["evidence"]),
        "fixed_heldout": held["heldout_right"],
        "heldout": held["heldout"],
        "fixed_unseen": held["unseen_right"],
        "unseen": held["unseen"],
    }


def daily(attempts: list[Attempt], start: str, end: str) -> list[dict]:
    """Count the window's experiments by day, with the VERIFIED ones.

    Args:
        attempts: Every experiment record of the model.
        start: The start of the window, in file-name form.
        end: The end of the window, in file-name form.

    Returns:
        One row per day that has an experiment, in order of the day.
    """
    days: dict[str, list[int]] = {}
    for a in attempts:
        if start <= a.time <= end:
            day = days.setdefault(a.time[:8], [0, 0])
            day[0] += 1
            day[1] += a.status == "VERIFIED"
    return [{"day": d, "experiments": e, "verified": v} for d, (e, v) in sorted(days.items())]


def load_attempts(root: Path) -> list[Attempt]:
    """Read every experiment record of the model under ``root``.

    Args:
        root: The model's folder in ``wiki/experiments``.
    """
    attempts = []
    for path in sorted(root.glob("L*/*/*.json")):
        if not STAMP.match(path.stem):
            continue
        status = json.loads(path.read_text())["verdict"]["status"]
        attempts.append(Attempt(str(path.parent.relative_to(root)), path.stem, status))
    return attempts


def main() -> None:
    """Read the records, count the cost, and write the analysis file."""
    prompts = [p for p in PROMPTS.read_text().splitlines() if p.strip()]
    folder = ROOT / "wiki/explanations" / MODEL_DIR
    records = [json.loads(p.read_text()) for p in sorted(folder.glob("*/*.json"))]
    selected = select_records(records, prompts, FREEZE)
    attempts = load_attempts(ROOT / "wiki/experiments" / MODEL_DIR)
    print(f"{len(selected)} prompts, {len(attempts)} experiment records", flush=True)
    cost = cost_summary(selected, attempts, START, FREEZE, TARGET)
    union = {unit_dir(u) for r in selected.values() for u in r["coverage_detail"]["minimal_units"]}
    foot = footprint_summary(json.loads(FIX.read_text()), union)
    fixed = foot["fixed_train"] + foot["fixed_heldout"]
    cost["experiments_per_fixed"] = round(cost["experiments_window"] / fixed, 2)
    fixed_unseen = foot["fixed_train"] + foot["fixed_unseen"]  # the unseen pool holds the 700
    cost["experiments_per_fixed_unseen"] = round(cost["experiments_window"] / fixed_unseen, 2)
    rows = [
        {"table": "meta", "issue": 5240, "experiment": 10, "start": START, "end": FREEZE,
         "target": TARGET, "prompts_file": str(PROMPTS.relative_to(ROOT)),
         "fix": str(FIX.relative_to(ROOT))},
        {"table": "explanation_cost", **cost},
        {"table": "explanation_footprint", **foot},
        *({"table": "explanation_cost_day", **d} for d in daily(attempts, START, FREEZE)),
    ]  # fmt: skip
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows[1:3]:
        print(json.dumps(r))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
