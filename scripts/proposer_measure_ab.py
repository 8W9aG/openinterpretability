"""Read the #9159 A/B of the proposer's measure step and its broad-unit prompt.

The A/B ran each of 15 pythia-70m neuron poles twice, once per arm, in two worktrees:

- *old*, at the commit before #8960. The proposer can't measure text, and the prompt
  doesn't state the activation line.
- *new*, at main after #8945 and #8946. The proposer measures its own near misses with
  ``open-interpretability measure``. The prompt states the line, the active share and
  weak-band snippets. It calls a unit broad at an active share of 3% or more.

Each arm's records stayed in its worktree's ``wiki/``, so none is in the registry. This
script reads the first record of each unit in each arm, the stop records and the session
results. For the new arm, it also reads the proposers' ``measure`` calls in the transcripts.
It writes one JSON summary. It runs no model and makes no LLM call. Reported, not gated.

Usage:
    uv run python scripts/proposer_measure_ab.py --root ../oi-ab9159 \\
        --transcripts ~/.claude/projects/-Users-sackfield-dev-oi-ab9159-new \\
        --wiki wiki --out docs/analyses/proposer-measure-ab.json
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import click

from openinterpretability.agents.proposer_line import BROAD_SHARE

ARMS = ("old", "new")
MODEL_SLUG = "EleutherAI--pythia-70m"
WEAK_WORDS = re.compile(r"\bweak(ly)?\b", re.IGNORECASE)
MEASURED_LINE = re.compile(r"(\d+) of (\d+) measured texts active")
TEXT_ROW = re.compile(r"^(\d+\.\d+)\s+(active|inactive)\s+(.*)$", re.MULTILINE)


def unit_key(unit: dict) -> str:
    """The unit's key, as in the session result files' names.

    Args:
        unit: The unit's layer, neuron and pole.

    >>> unit_key({"layer": 2, "neuron": 404, "pole": "positive"})
    'L2-N404-positive'
    """
    return f"L{unit['layer']}-N{unit['neuron']}-{unit['pole']}"


def first_json(folder: Path) -> Path | None:
    """The earliest record (``*.json``) in ``folder``, or None if it has none.

    Args:
        folder: A unit's folder of records or stops.
    """
    found = sorted(folder.glob("*.json")) if folder.is_dir() else []
    return found[0] if found else None


def mcnemar_exact(b: int, c: int) -> float:
    """The two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs.

    Args:
        b: The pairs that only the new arm verified.
        c: The pairs that only the old arm verified.

    >>> mcnemar_exact(0, 0)
    1.0
    >>> round(mcnemar_exact(0, 6), 4)
    0.0312
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_mean_ci(diffs: list[float], seed: int = 0, draws: int = 10_000) -> list[float]:
    """The mean of ``diffs`` and its 95% percentile bootstrap interval.

    Args:
        diffs: The paired differences.
        seed: The seed of the resampling.
        draws: The number of resamples.

    >>> bootstrap_mean_ci([0.0, 0.0])
    [0.0, 0.0, 0.0]
    >>> bootstrap_mean_ci([])
    []
    """
    if not diffs:
        return []
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(draws))
    mean = sum(diffs) / len(diffs)
    return [
        round(mean, 4),
        round(means[int(0.025 * draws)], 4),
        round(means[int(0.975 * draws)], 4),
    ]


def record_row(path: Path) -> dict:
    """The verdict, the gate metrics and the failed hard negatives of one record.

    Each failed hard negative is given as its peak over the record's maximum activation.

    Args:
        path: The record.
    """
    data = json.loads(path.read_text())
    verdict, submission = data["verdict"], data["submission"]
    metrics = verdict.get("metrics") or {}
    # A failed hard negative's peak over the unit's maximum shows whether it is in the weak band.
    top = submission.get("max_activation") or 1.0
    failed = [
        round(t["activation"] / top, 4)
        for t in verdict.get("adversarial_test_results", [])
        if t.get("kind") == "hard_negative"
        and t.get("passed") is False
        and isinstance(t.get("activation"), (int, float))
    ]
    return {
        "status": verdict["status"],
        "specificity": metrics.get("specificity"),
        "sensitivity": metrics.get("sensitivity"),
        "active_share": metrics.get("active_share"),
        "failed_gates": sorted(g for g, ok in (metrics.get("gates") or {}).items() if not ok),
        "failed_hard_negatives": failed,
        "broad": (metrics.get("active_share") or 0) >= BROAD_SHARE,
        "weak_claim": bool(WEAK_WORDS.search(submission.get("natural_language_explanation", ""))),
        "proposer": submission.get("submitting_agent_model"),
        "reviewer": verdict.get("reviewer_agent_model"),
    }


def stop_row(folder: Path) -> dict | None:
    """The outcome and active share of the earliest stop record in ``folder``.

    Args:
        folder: The unit's folder of stop records.
    """
    path = first_json(folder)
    if path is None:
        return None
    data = json.loads(path.read_text())
    return {"outcome": data.get("outcome"), "active_share": data.get("active_share")}


def measure_calls(transcripts: Path | None, session: str | None) -> list[dict]:
    """Each ``open-interpretability measure`` result in one session and its subagents.

    Each item gives how many texts were measured and how many were active. These come from
    the command's own summary line. Each item also has one row per text: its peak over the
    max, and the rest of the line (the peak token and the text). A call whose output has no
    summary line (for example a failed call) gives ``None`` for both counts. A session with
    no transcript gives an empty list.

    Args:
        transcripts: The folder of the arm's Claude Code transcripts, or None.
        session: The session's ID, or None.
    """
    if transcripts is None or session is None:
        return []
    files = [
        transcripts / f"{session}.jsonl",
        *sorted((transcripts / session).glob("subagents/*.jsonl")),
    ]
    # A tool result names its call only by ID, so remember the IDs of the measure calls.
    calls, pending = [], set()
    for path in (f for f in files if f.exists()):
        for line in path.read_text().splitlines():
            content = json.loads(line).get("message", {}).get("content")
            for part in content if isinstance(content, list) else []:
                command = (part.get("input") or {}).get("command", "")
                if part.get("type") == "tool_use" and "open-interpretability measure" in command:
                    pending.add(part["id"])
                elif part.get("type") == "tool_result" and part.get("tool_use_id") in pending:
                    text = (
                        part["content"]
                        if isinstance(part["content"], str)
                        else json.dumps(part["content"])
                    )
                    found = MEASURED_LINE.search(text)
                    rows = [[float(m[1]), m[2] == "active", m[3]] for m in TEXT_ROW.finditer(text)]
                    counts = (int(found[1]), int(found[2])) if found else (None, None)
                    calls.append({"active": counts[0], "texts": counts[1], "rows": rows})
    return calls


def negative_draws(wiki: Path | None) -> dict:
    """The registry's random pythia-70m negative-pole draws: default-on stops, and experiments.

    A random draw that a scan stops on is in ``wiki/draws/``. A drawn unit with an
    experiment is counted once, from its first record.

    Args:
        wiki: The registry, or None.
    """
    if wiki is None:
        return {}
    stops = 0
    for path in (wiki / "draws" / MODEL_SLUG).rglob("*.json"):
        data = json.loads(path.read_text())
        stops += (
            data.get("outcome") == "default_on"
            and data.get("identifier", {}).get("pole") == "negative"
        )
    audited = 0
    for unit in (wiki / "experiments" / MODEL_SLUG).glob("L*/N*-negative"):
        record = first_json(unit)
        provenance = (
            json.loads(record.read_text())["submission"].get("provenance") or {} if record else {}
        )
        audited += provenance.get("selection") == "random"
    return {"default_on_stops": stops, "experiments": audited}


def paired_diffs(both: list[dict], metric: str) -> list[float]:
    """The paired differences, new − old, in one metric, over pairs that have it in both arms.

    Args:
        both: The pairs with a record in both arms.
        metric: The metric's name in a record row.

    >>> pair = {"old": {"m": 0.5}, "new": {"m": 0.75}}
    >>> paired_diffs([pair, {"old": {"m": None}, "new": {"m": 1}}], "m")
    [0.25]
    """
    return [
        p["new"][metric] - p["old"][metric]
        for p in both
        if p["new"][metric] is not None and p["old"][metric] is not None
    ]


def summarise(pairs: list[dict]) -> dict:
    """The per-arm counts and the paired tests over units that have a record in both arms.

    Args:
        pairs: The per-unit rows.
    """
    # A unit that stopped at the scan has no record in either arm, so it is not a pair.
    both = [p for p in pairs if p["old"] and p["new"]]
    verified = {a: sum(p[a]["status"] == "VERIFIED" for p in both) for a in ARMS}
    # McNemar reads only the discordant pairs: VERIFIED in one arm and not in the other.
    b = sum(p["new"]["status"] == "VERIFIED" and p["old"]["status"] != "VERIFIED" for p in both)
    c = sum(p["old"]["status"] == "VERIFIED" and p["new"]["status"] != "VERIFIED" for p in both)
    gates = {a: {} for a in ARMS}
    for p in both:
        for a in ARMS:
            for gate in p[a]["failed_gates"]:
                gates[a][gate] = gates[a].get(gate, 0) + 1

    weak = {a: [x for p in both for x in p[a]["failed_hard_negatives"]] for a in ARMS}
    return {
        "pairs": len(both),
        "verified": verified,
        "discordant_new_only": b,
        "discordant_old_only": c,
        "mcnemar_p": round(mcnemar_exact(b, c), 4),
        "specificity_passes": {
            a: sum((p[a]["specificity"] or 0) >= 0.8 for p in both) for a in ARMS
        },
        "specificity_diff_new_minus_old": bootstrap_mean_ci(paired_diffs(both, "specificity")),
        "sensitivity_diff_new_minus_old": bootstrap_mean_ci(paired_diffs(both, "sensitivity")),
        "failed_gates": gates,
        "failed_hard_negatives": {a: len(weak[a]) for a in ARMS},
        "failed_hard_negatives_below_0_4_max": {a: sum(x < 0.4 for x in weak[a]) for a in ARMS},
    }


def dump(summary: dict, pairs: list[dict]) -> str:
    """The JSON text: the summary indented, and each pair on one line.

    One pair to a line keeps the file under the line limit and its diffs small.

    Args:
        summary: The summary.
        pairs: The per-unit rows.

    >>> json.loads(dump({"a": 1}, [{"b": 2}, {"c": 3}]))
    {'summary': {'a': 1}, 'pairs': [{'b': 2}, {'c': 3}]}
    """
    rows = ",\n  ".join(json.dumps(p, ensure_ascii=False) for p in pairs)
    head = json.dumps(summary, indent=1).replace("\n", "\n ")
    return f'{{\n "summary": {head},\n "pairs": [\n  {rows}\n ]\n}}\n'


@click.command()
@click.option(
    "--root", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True
)
@click.option("--transcripts", type=click.Path(file_okay=False, path_type=Path), default=None)
@click.option("--wiki", type=click.Path(file_okay=False, path_type=Path), default=None)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(root: Path, transcripts: Path | None, wiki: Path | None, out: Path) -> None:
    """Write the A/B's per-unit rows and its summary to ``out``.

    Args:
        root: The folder that holds ``units.json`` and the ``old`` and ``new`` worktrees.
        transcripts: The new arm's Claude Code transcripts, for the ``measure`` calls.
        wiki: The registry, for the rate of default-on random negative poles.
        out: The JSON file to write.
    """
    units = json.loads((root / "units.json").read_text())["units"]
    pairs, costs = [], {a: 0.0 for a in ARMS}
    # Each unit gives one row: its first record in each arm, or the stop that ended its scan.
    for unit in units:
        key, row = unit_key(unit), {"unit": unit_key(unit)}
        rel = Path(f"L{unit['layer']}/N{unit['neuron']}-{unit['pole']}")
        for arm in ARMS:
            base = root / arm
            record = first_json(base / "wiki/experiments" / MODEL_SLUG / rel)
            row[arm] = record_row(record) if record else None
            row[f"{arm}_stop"] = (
                None if record else stop_row(base / "wiki/stops" / MODEL_SLUG / rel)
            )
            # The session result gives the cost, and its ID finds the transcript.
            result = base / "logs" / f"ab9159-{key}.json"
            session = json.loads(result.read_text()) if result.exists() else {}
            costs[arm] += float(session.get("total_cost_usd") or 0)
            if arm == "new":
                row["new_measure_calls"] = measure_calls(transcripts, session.get("session_id"))
        pairs.append(row)
    stops = [p["new_stop"] for p in pairs if p["new_stop"]]
    summary = summarise(pairs) | {
        "units": len(units),
        "default_on_stops": len([s for s in stops if s["outcome"] == "default_on"]),
        "cost_usd": {a: round(costs[a], 2) for a in ARMS},
        "registry_random_negative_poles": negative_draws(wiki),
    }
    out.write_text(dump(summary, pairs))
    click.echo(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
