"""Which reviewers' probes catch false hypotheses (issue #3200).

The null calibration (``docs/analyses/null-calibration.md``) has two nulls whose hypotheses
are known to be false. The shuffle null permutes each record's probe labels. The swap null
scores each hypothesis on a random other neuron of its layer. Each row there keeps the
probes of one record. One reviewer model wrote them. This script joins each row to its
record and takes the reviewer and proposer models from it. It then gives each null's
false-positive rate by reviewer model, and by proposer and reviewer pair. It runs no model and
calls no LLM (``docs/analyses/reviewer-false-positives.md``).

    uv run python scripts/reviewer_false_positives.py \
        --out docs/analyses/reviewer-false-positives.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verified_vs_detection import normalise  # noqa: E402

from openinterpretability.benchmarks.benchmark import PROBE_KINDS  # noqa: E402
from openinterpretability.builder.pages.learned_baseline import wilson  # noqa: E402

SHUFFLE = Path("docs/analyses/null-calibration-shuffle.jsonl")
SWAP = Path("docs/analyses/null-calibration-swap.jsonl")
MIN_ROWS = 20  # a reviewer or pair with fewer rows goes into OTHER
OTHER = "other"
ALL = "all"
# The gates that a reviewer's probes decide. The proposer's gates are left out
# (``null-calibration.md``, *Without the proposer's gates*).
PROBE_GATES = ("specificity", "sensitivity", "beats_confound_baseline")


def agents(record_path: Path) -> dict:
    """Return the record's reviewer and proposer, normalised, and its number of measured probes.

    Args:
        record_path: The path of one audit record.
    """
    record = json.loads(record_path.read_text())
    results = record["verdict"]["adversarial_test_results"]
    return {
        "reviewer": normalise(record["verdict"]["reviewer_agent_model"]),
        "proposer": normalise(record["submission"]["submitting_agent_model"]),
        "probes": sum(r["kind"] in PROBE_KINDS and r.get("measured", True) for r in results),
    }


def joined(path: Path) -> list[dict]:
    """Return the rows of one null, each with its record's agents.

    Args:
        path: The null's JSONL file. Each row names its record relative to the repository.
    """
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row | agents(Path(row["record"])) for row in rows]


def grouped(rows: list[dict], key) -> dict[str, list[dict]]:
    """Group rows by ``key(row)``. A group with fewer than MIN_ROWS rows goes into OTHER.

    Args:
        rows: The joined rows of one null.
        key: A function that gives the name of a row's group.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    out: dict[str, list[dict]] = defaultdict(list)
    for name, members in groups.items():
        out[name if len(members) >= MIN_ROWS else OTHER].extend(members)
    return dict(out)


def shuffle_summary(rows: list[dict]) -> dict:
    """Return the mean share of permutations VERIFIED, over all records and over VERIFIED sets.

    Args:
        rows: The joined rows of the shuffle null for one group.
    """
    verified = [r for r in rows if r["status"] == "VERIFIED"]
    return {
        "records": len(rows),
        "verified_records": len(verified),
        "share_verified": share(rows, "verified"),
        "share_probe_verified": share(rows, "probe_verified"),
        "share_verified_on_verified": share(verified, "verified"),
        "median_probes": median(r["probes"] for r in rows),
    }


def swap_summary(rows: list[dict]) -> dict:
    """Return the swap null's false positives, and the probe gates that reviewed swaps failed.

    Args:
        rows: The joined rows of the swap null for one group.
    """
    reviewed = [r for r in rows if "gates" in r]
    false_positives = sum(r["outcome"] == "VERIFIED" for r in rows)
    probe_passes = sum(bool(r.get("probe_verified")) for r in rows)
    failed = {g: sum(not r["gates"][g] for r in reviewed) for g in PROBE_GATES}
    return {
        "swaps": len(rows),
        "reviewed": len(reviewed),
        "false_positives": false_positives,
        "false_positives_ci": wilson(false_positives, len(rows)),
        "probe_passes": probe_passes,
        "probe_passes_ci": wilson(probe_passes, len(rows)),
        "failed": failed,
        "median_balanced_accuracy": median(r["balanced_accuracy"] for r in reviewed)
        if reviewed
        else None,
        "median_active_share": median(r["active_probes"] / r["measured_probes"] for r in reviewed)
        if reviewed
        else None,
    }


def summaries(shuffle: list[dict], swap: list[dict]) -> list[dict]:
    """Return one row per null and group: every reviewer, then every proposer and reviewer pair.

    Args:
        shuffle: The joined rows of the shuffle null.
        swap: The joined rows of the swap null.
    """
    out = []
    for null, rows, summary in (
        ("shuffle", shuffle, shuffle_summary),
        ("swap", swap, swap_summary),
    ):
        out.append({"null": null, "reviewer": ALL, "proposer": ALL} | summary(rows))
        for reviewer, members in sorted(grouped(rows, lambda r: r["reviewer"]).items()):
            out.append({"null": null, "reviewer": reviewer, "proposer": ALL} | summary(members))
        pairs = grouped(rows, lambda r: f"{r['proposer']}\t{r['reviewer']}")
        for pair, members in sorted(pairs.items()):
            proposer, reviewer = pair.split("\t") if pair != OTHER else (OTHER, OTHER)
            out.append(
                {"null": null, "reviewer": reviewer, "proposer": proposer} | summary(members)
            )
    return out


def share(members: list[dict], field: str) -> float | None:
    """Return the mean over records of ``field`` divided by the record's permutations.

    Args:
        members: Rows of the shuffle null. None is returned when there are none.
        field: ``verified`` or ``probe_verified``.
    """
    if not members:
        return None
    return sum(r[field] / r["permutations"] for r in members) / len(members)


def pct(x: float | None) -> str:
    """Return a share as a percentage with two decimals, or a dash for None.

    Args:
        x: The share, from 0 to 1.
    """
    return "—" if x is None else f"{100 * x:.2f}%"


def interval(k: int, n: int, ci) -> str:
    """Return ``k/n`` as a percentage with its 95% interval.

    Args:
        k: The count of passes.
        n: The count of rows.
        ci: The interval's lower and upper bounds, from 0 to 1.
    """
    return f"{k}/{n} ({100 * k / n:.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}])"


def shuffle_table(rows: list[dict]) -> str:
    """Return the shuffle null's summary rows as a Markdown table.

    Args:
        rows: Summary rows from ``summaries`` for the shuffle null.
    """
    lines = [
        "| Proposer | Reviewer | Records | Median probes | VERIFIED | Without proposer's gates "
        "| VERIFIED probe sets | VERIFIED, on those |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['proposer']} | {r['reviewer']} | {r['records']} | {r['median_probes']:g} "
            f"| {pct(r['share_verified'])} | {pct(r['share_probe_verified'])} "
            f"| {r['verified_records']} | {pct(r['share_verified_on_verified'])} |"
        )
    return "\n".join(lines)


def swap_table(rows: list[dict]) -> str:
    """Return the swap null's summary rows as a Markdown table.

    Args:
        rows: Summary rows from ``summaries`` for the swap null.
    """
    lines = [
        "| Proposer | Reviewer | Swaps | VERIFIED | Without proposer's gates "
        "| Failed sensitivity | Failed specificity | Failed confound baseline "
        "| Median balanced accuracy |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        f, n = r["failed"], r["reviewed"]
        bal = r["median_balanced_accuracy"]
        lines.append(
            f"| {r['proposer']} | {r['reviewer']} | {r['swaps']} "
            f"| {interval(r['false_positives'], r['swaps'], r['false_positives_ci'])} "
            f"| {interval(r['probe_passes'], r['swaps'], r['probe_passes_ci'])} "
            f"| {f['sensitivity']}/{n} | {f['specificity']}/{n} "
            f"| {f['beats_confound_baseline']}/{n} | {'—' if bal is None else f'{bal:.2f}'} |"
        )
    return "\n".join(lines)


@click.command()
@click.option("--shuffle", default=SHUFFLE, type=click.Path(path_type=Path), show_default=True)
@click.option("--swap", default=SWAP, type=click.Path(path_type=Path), show_default=True)
@click.option("--out", type=click.Path(path_type=Path), help="Write the summary rows as JSONL.")
def main(shuffle: Path, swap: Path, out: Path | None) -> None:
    """Print the false-positive rate of each null by reviewer, and by proposer and reviewer.

    Args:
        shuffle: The shuffle null's JSONL file.
        swap: The swap null's JSONL file.
        out: The file for the summary rows as JSONL. With None, no file is written.
    """
    rows = summaries(joined(shuffle), joined(swap))
    if out:
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for null, table in (("shuffle", shuffle_table), ("swap", swap_table)):
        click.echo(f"\n## {null}\n\n" + table([r for r in rows if r["null"] == null]))


if __name__ == "__main__":
    main()
