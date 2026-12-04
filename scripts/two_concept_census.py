"""Count the experiment records that bear on two-concept hypotheses (issue #3216).

Issue #3216 asks if a hypothesis can validly name two concepts, with the context
selecting one of them (for example marine things and golf things). The maintainer
chose to measure first. This script reads every record in ``wiki/experiments/`` and
needs no model. It writes one JSON row per record to ``--out`` and prints a summary.

Each row has these fields:

- ``two_concept``: the claim text names two senses, jobs, domains or similar.
  :data:`TWO_CONCEPT` is the pattern. It is a lexical screen, so it has false hits.
  The analysis page estimates its precision from a sample that a person labelled.
- ``failure``: for a REJECTED or NEEDS_REVISION record, the shape of the failure.
  ``too_narrow`` means that the specificity gate failed and the sensitivity gate passed:
  the unit fired on hard negatives that the claim excludes. A second concept that the
  claim does not name fails in this shape. ``too_broad`` is the opposite.
  ``both`` and ``other`` are the remaining cases. :func:`failure_shape` gives the rule.
- ``strong_misfires``: the failed hard negatives whose activation is at least
  :data:`STRONG` times the record's ``max_activation``. A missed second concept fires
  strongly. A claim that is a little too narrow fires weakly.
- ``unit``, ``status``, ``timestamp``: so that a reader can follow a unit's records
  in time.

    uv run python scripts/two_concept_census.py --out docs/analyses/two-concept-census.jsonl
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import click

TWO_CONCEPT = re.compile(
    r"\b(?:two|both|dual|second|separate|distinct|unrelated)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:concepts?|senses?|jobs?|famil(?:y|ies)|triggers?|contexts?|roles?|meanings?|modes?"
    r"|regimes?|clusters?|groups?|classes|kinds|domains?|themes?|topics?|readings?)\b"
    r"|\bpolysemantic\b|\bbimodal\b|\bdepending on (?:the )?context\b",
    re.IGNORECASE,
)
"""The lexical screen for a claim that names two concepts."""

STRONG = 0.5
"""A failed hard negative is strong at this share of the record's max activation or above."""


def failure_shape(gates: dict) -> str:
    """Return the shape of a failed record's specificity and sensitivity gates.

    Args:
        gates: The record's ``verdict.metrics.gates``. A missing gate counts as passed.

    Returns:
        ``too_narrow`` when specificity failed and sensitivity passed, ``too_broad`` when
        sensitivity failed and specificity passed, and ``both`` when the two failed.
        ``other`` when the two passed, so another gate failed the record.
    """
    specific, sensitive = gates.get("specificity", True), gates.get("sensitivity", True)
    if not specific and sensitive:
        return "too_narrow"
    if specific and not sensitive:
        return "too_broad"
    if not specific and not sensitive:
        return "both"
    return "other"


def census_row(path: Path, record: dict) -> dict:
    """Return the census row of one experiment record.

    Args:
        path: The record's path, which gives its unit and timestamp.
        record: The parsed record.

    Returns:
        The row, with the fields that the module docstring gives.
    """
    submission, verdict = record["submission"], record["verdict"]
    status = verdict["status"]
    peak = submission.get("max_activation") or 0.0
    misfires = [
        t
        for t in verdict.get("adversarial_test_results", [])
        if t.get("kind") == "hard_negative" and not t.get("passed")
    ]
    strong = sum(1 for t in misfires if peak > 0 and t.get("activation", 0.0) >= STRONG * peak)
    return {
        "path": str(path),
        "unit": str(path.parent),
        "timestamp": path.stem,
        "status": status,
        "two_concept": bool(TWO_CONCEPT.search(submission["natural_language_explanation"])),
        "failure": None if status == "VERIFIED" else failure_shape(verdict["metrics"]["gates"]),
        "misfires": len(misfires),
        "strong_misfires": strong,
    }


def chains(rows: list[dict]) -> Counter:
    """Count how a unit's claim form changed from a failed record to a later VERIFIED one.

    For each unit with a VERIFIED record after at least one failed record, compare the
    first VERIFIED record with the failed record just before it. The keys are
    ``one->two``, ``two->one``, ``one->one`` and ``two->two``.

    Args:
        rows: Census rows, in any order.

    Returns:
        The count of each change of claim form.
    """
    by_unit: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_unit[row["unit"]].append(row)
    counts: Counter = Counter()
    for unit_rows in by_unit.values():
        unit_rows.sort(key=lambda r: r["timestamp"])
        for i, row in enumerate(unit_rows):
            if row["status"] == "VERIFIED" and i > 0:
                before = unit_rows[i - 1]
                if before["status"] != "VERIFIED":
                    form = {False: "one", True: "two"}
                    counts[f"{form[before['two_concept']]}->{form[row['two_concept']]}"] += 1
                break
    return counts


def summarise(rows: list[dict]) -> dict:
    """Return the census counts that the analysis page reports.

    Args:
        rows: The census rows of every record.

    Returns:
        The counts by status, by claim form, by failure shape, and of the repairs.
    """
    by_status = Counter(r["status"] for r in rows)
    two_by_status = Counter(r["status"] for r in rows if r["two_concept"])
    failed = [r for r in rows if r["status"] != "VERIFIED"]
    shapes = Counter(r["failure"] for r in failed)
    narrow = [r for r in failed if r["failure"] == "too_narrow"]
    return {
        "records": len(rows),
        "by_status": dict(by_status),
        "two_concept_by_status": dict(two_by_status),
        "failure_shapes": dict(shapes),
        "too_narrow_with_strong_misfires": sum(1 for r in narrow if r["strong_misfires"] >= 2),
        "chains": dict(chains(rows)),
    }


@click.command()
@click.option(
    "--wiki",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("wiki/experiments"),
    show_default=True,
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(wiki: Path, out: Path) -> None:
    """Write one census row per experiment record to OUT, and print the summary.

    Args:
        wiki: The directory of the experiment records.
        out: The JSONL file to write.
    """
    rows = [census_row(p, json.loads(p.read_text())) for p in sorted(wiki.rglob("*.json"))]
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    click.echo(json.dumps(summarise(rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
