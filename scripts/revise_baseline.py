"""How often does a revise follow-up verify a unit whose first record is NEEDS_REVISION? (#6399).

A revise follow-up is a record whose ``supersedes`` names an earlier record of the same
neuron pole. The base is every follow-up whose earlier record is NEEDS_REVISION. The script
counts the VERIFIED follow-ups overall, by model and by layer half. It then compares the
agreement circuit's second attempts (six VERIFIED of seven) with that rate.

    uv run python scripts/revise_baseline.py --out papers/revise-baseline/results.jsonl
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import click

NEURON = "mlp_neuron_pole"
Z = 1.959964  # the normal quantile for a two-sided 95% interval
# The agreement circuit's second attempts: VERIFIED of the seven that ran 2026-11-22.
CIRCUIT = (6, 7)
CIRCUIT_MODEL = "Qwen/Qwen2.5-0.5B"


def wilson(k: int, n: int) -> tuple[float, float]:
    """The Wilson 95% interval of ``k`` successes in ``n`` trials.

    Args:
        k: The successes.
        n: The trials.

    Returns:
        ``(low, high)``, or ``(0.0, 1.0)`` with no trials.

    >>> tuple(round(x, 3) for x in wilson(6, 7))
    (0.487, 0.974)
    >>> wilson(0, 0)
    (0.0, 1.0)
    """
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def binomial_tail(k: int, n: int, p: float) -> float:
    """The chance of ``k`` or more successes in ``n`` trials at rate ``p``.

    Args:
        k: The successes seen.
        n: The trials.
        p: The success rate under the null.

    >>> round(binomial_tail(1, 2, 0.5), 2)
    0.75
    """
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def pairs(records) -> list[dict]:
    """One row per revise follow-up of a NEEDS_REVISION record.

    Args:
        records: Records with errata applied, each with a ``verdict`` and a ``submission``.

    Returns:
        Rows with the unit, model, layer, layer half, whether the earlier record is a first
        reading, and the follow-up's status. A follow-up whose earlier record is missing
        or not NEEDS_REVISION is left out.
    """
    from openinterpretability.core.errata import record_ref

    # A follow-up names its earlier record by the record's id, the file name without .json.
    by_ref = {}
    for r in records:
        by_ref[record_ref(r).rsplit("/", 1)[-1].removesuffix(".json")] = r
    rows = []
    for r in records:
        sub = r.submission
        first = by_ref.get(sub.supersedes) if sub.supersedes else None
        if first is None or first.verdict.status != "NEEDS_REVISION":
            continue
        if first.submission.identifier.slug != sub.identifier.slug:
            continue
        ident, layers = sub.identifier, sub.model_num_layers
        rows.append(
            {
                "slug": ident.slug,
                "model": ident.model_name,
                "layer": ident.layer,
                "half": ("late" if ident.layer >= layers / 2 else "early") if layers else None,
                "status": r.verdict.status,
                "first": first.submission.supersedes is None,
            }
        )
    return rows


def rate(rows: list[dict]) -> dict:
    """The VERIFIED rate of follow-ups, with its Wilson interval.

    Args:
        rows: Rows from :func:`pairs`.

    >>> rate([{"status": "VERIFIED"}, {"status": "REJECTED"}])["verified"]
    1
    """
    k = sum(r["status"] == "VERIFIED" for r in rows)
    low, high = wilson(k, len(rows))
    return {
        "n": len(rows),
        "verified": k,
        "rate": k / len(rows) if rows else None,
        "low": low,
        "high": high,
    }


def tables(rows: list[dict]) -> list[dict]:
    """The rate overall, by model, by layer half and by both.

    Args:
        rows: Rows from :func:`pairs`.
    """
    out = [{"table": "rate", "by": "all", **rate(rows)}]
    # Each cut of the base is one group of rows, with its own rate and interval.
    for key in ("model", "half"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        out += [
            {"table": "rate", "by": key, "group": g, **rate(v)}
            for g, v in sorted(groups.items(), key=str)
        ]
    out.append(
        {
            "table": "rate",
            "by": "first",
            "group": "first follow-ups",
            **rate([r for r in rows if r["first"]]),
        }
    )
    out.append(
        {
            "table": "rate",
            "by": "first",
            "group": "later follow-ups",
            **rate([r for r in rows if not r["first"]]),
        }
    )
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["half"])].append(r)
    out += [
        {"table": "rate", "by": "model_half", "group": f"{m} {h}", **rate(v)}
        for (m, h), v in sorted(groups.items(), key=str)
    ]
    return out


def circuit_rows(rows: list[dict]) -> list[dict]:
    """The circuit's second attempts against the baseline, for all models and for its model.

    Args:
        rows: Rows from :func:`pairs`.

    Returns:
        Two ``circuit`` rows, each with the baseline rate and the chance of the circuit's
        passes or more at that rate.
    """
    k, n = CIRCUIT
    low, high = wilson(k, n)
    out = []
    for model, group in (
        (None, rows),
        (CIRCUIT_MODEL, [r for r in rows if r["model"] == CIRCUIT_MODEL]),
    ):
        base = rate(group)["rate"]
        row = {
            "table": "circuit",
            "verified": k,
            "n": n,
            "low": low,
            "high": high,
            "baseline": base,
            "p_at_least": binomial_tail(k, n, base),
        }
        out.append({**row, "model": model} if model else row)
    return out


@click.command()
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(wiki_dir: Path, out: Path) -> None:
    """Write the follow-up rates and the circuit comparison as JSONL.

    Args:
        wiki_dir: The registry.
        out: The JSONL to write.
    """
    from openinterpretability.builder.wiki import load_archive
    from openinterpretability.core.errata import corrected, load_errata

    errata = load_errata(wiki_dir)
    records = []
    for raw in load_archive(wiki_dir):
        record, aside = corrected(raw, errata)
        if not aside and record.submission.identifier.kind == NEURON:
            records.append(record)
    rows = pairs(records)
    result = tables(rows)
    result += circuit_rows(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in result))
    for r in result:
        click.echo(json.dumps(r, sort_keys=True))


if __name__ == "__main__":
    main()
