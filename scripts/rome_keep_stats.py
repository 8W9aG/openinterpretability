"""The tables of papers/rome-keep/README.md, from the rows of scripts/rome_keep.py (#5167).

It prints one JSON line for each of these:

* ``check``: the readings of poles at or below the edit layer that changed. Since a ROME
  edit leaves every input weight as it is, any change there would be a bug.
* ``flips``: for ROME and for the random edits, the flips above the edit layer, by fact.
  Also the number of facts in which ROME flips fewer poles than its random edit.
* ``alignment``: the AUROC with which a pole's alignment with Λ predicts a flip. The null
  shuffles the outcomes within each layer and each edit, so that depth and the edit's size
  get no credit.
* ``margin``: the flips above the edit layer, by quarter of the poles' base margin.
* ``u_loading``: for each fact, the median percentile of |u_j| of the edit layer's
  VERIFIED neurons among all its neurons.

For the rows of ``rome_keep.py --sequential`` (#6949), it prints ``check``, ``flips`` and
``margin``, and a ``steps`` line with the new object's probability of each fact after the
last edit. For the rows of ``scripts/rome_keep_writes.py``, it prints ``writes``: for each
kind of edit, how often a pole's lookahead verdict changed, and how |u_j| ranks with the
change in the ablation's KL and in the write's top tokens.

    uv run python scripts/rome_keep_stats.py papers/rome-keep/results.jsonl
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figures_random_change_keep import margin  # noqa: E402

SHUFFLES = 10_000
SEED = 5167


def auroc(positives: list[float], negatives: list[float]) -> float | None:
    """The chance that a random positive scores above a random negative, ties half.

    Args:
        positives: The scores of the flips.
        negatives: The scores of the poles that keep.
    """
    p, n = len(positives), len(negatives)
    if not p or not n:
        return None
    scored = ranks([*positives, *negatives])
    return (sum(scored[:p]) - p * (p - 1) / 2) / (p * n)


def above(rows: list[dict], kind: str) -> list[dict]:
    """The pole rows of ``kind`` above the edit layer, of poles that reproduce on the base.

    Args:
        rows: The rows of ``scripts/rome_keep.py``.
        kind: ``rome`` or ``random``.
    """
    return [r for r in rows if r["table"] == "pole" and r["condition"] == kind
            and r["layer"] > r["edit_layer"] and r["base_passes"]]  # fmt: skip


def alignment_test(rows: list[dict], kind: str, shuffles: int = SHUFFLES) -> dict:
    """The AUROC of alignment for a flip, and its p-value under within-group shuffles.

    Args:
        rows: The rows of ``scripts/rome_keep.py``.
        kind: ``rome`` or ``random``.
        shuffles: The number of shuffles.
    """
    got = above(rows, kind)
    observed = auroc([r["alignment"] for r in got if not r["keeps"]],
                     [r["alignment"] for r in got if r["keeps"]])  # fmt: skip
    scored = ranks([r["alignment"] for r in got])
    groups: dict[tuple, list[tuple[bool, float]]] = {}
    for r, rank in zip(got, scored, strict=True):
        groups.setdefault((r["fact"], r["layer"]), []).append((r["keeps"], rank))
    flips_n = sum(not r["keeps"] for r in got)
    keeps_n = len(got) - flips_n
    rng, at_least = random.Random(SEED), 0
    if observed is not None:
        offset, denom = flips_n * (flips_n - 1) / 2, flips_n * keeps_n
        for _ in range(shuffles):
            rank_sum = 0.0
            # Each group keeps its number of flips, so depth and the edit's size carry over.
            for members in groups.values():
                outcomes = [keeps for keeps, _ in members]
                rng.shuffle(outcomes)
                for (_, rank), keeps in zip(members, outcomes, strict=True):
                    if not keeps:
                        rank_sum += rank
            at_least += (rank_sum - offset) / denom >= observed
    return {"table": "alignment", "condition": kind, "auroc": observed and round(observed, 4),
            "p": round((at_least + 1) / (shuffles + 1), 4), "shuffles": shuffles}  # fmt: skip


def flips(rows: list[dict]) -> dict:
    """The flips above the edit layer of each kind, by fact, and the facts where ROME flips fewer.

    Args:
        rows: The rows of ``scripts/rome_keep.py``.
    """
    out = {"table": "flips"}
    for kind in ("rome", "random"):
        got = above(rows, kind)
        by_fact: dict[int, int] = {}
        for r in got:
            by_fact[r["fact"]] = by_fact.get(r["fact"], 0) + (not r["keeps"])
        counts = [by_fact[f] for f in sorted(by_fact)]
        out[kind] = {"total": sum(counts), "by_fact": counts,
                     "distinct_poles": len({r["slug"] for r in got if not r["keeps"]}),
                     "median_pearson": round(statistics.median(
                         r["pearson"] for r in got if r["pearson"] is not None), 4)}  # fmt: skip
    pairs = zip(out["rome"]["by_fact"], out["random"]["by_fact"], strict=True)
    out["facts_rome_fewer"] = sum(a < b for a, b in pairs)
    return out


def check(rows: list[dict]) -> dict:
    """The readings at or below the edit layer that changed, which must be none.

    Args:
        rows: The rows of ``scripts/rome_keep.py``.
    """
    low = [r for r in rows if r["table"] == "pole" and r["layer"] <= r["edit_layer"]]
    moved = [r for r in low if (r["base_passes"] and not r["keeps"])
             or r["ratio"] not in (None, 1.0) or (r["pearson"] or 1.0) < 1 - 1e-6]  # fmt: skip
    return {"table": "check", "readings": len(low), "changed": len(moved)}


def margins(rows: list[dict]) -> dict:
    """The flips above the edit layer, by quarter of the poles' base margin, nearest a gate first.

    Args:
        rows: The rows of ``scripts/rome_keep.py``.
    """
    base = {r["slug"]: r["readings"] for r in rows if r["table"] == "base"}
    poles = sorted({r["slug"] for r in above(rows, "rome")}, key=lambda s: (margin(base[s]), s))
    cuts = [round(len(poles) * i / 4) for i in range(5)]
    quarter = {s: q for q in range(4) for s in poles[cuts[q] : cuts[q + 1]]}
    out = {"table": "margin", "quarter_sizes": [cuts[q + 1] - cuts[q] for q in range(4)]}
    for kind in ("rome", "random"):
        counts = [0, 0, 0, 0]
        for r in above(rows, kind):
            counts[quarter[r["slug"]]] += not r["keeps"]
        out[kind] = counts
    return out


def u_loadings(rows: list[dict]) -> dict:
    """The median percentile of the VERIFIED neurons' |u_j| for each edit, by kind.

    Args:
        rows: The rows of ``scripts/rome_keep.py``.
    """
    out = {"table": "u_loading"}
    for kind in ("rome", "random"):
        got = [r["u_loading"]["median_percentile"] for r in rows
               if r["table"] == "summary" and r["condition"] == kind]  # fmt: skip
        out[kind] = {"by_fact": got, "mean": round(statistics.mean(got), 4),
                     "above_half": sum(p > 0.5 for p in got)}  # fmt: skip
    return out


def ranks(values: list[float]) -> list[float]:
    """The rank of each value, from 0, with ties given their mean rank.

    Args:
        values: The values.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman's rank correlation of ``xs`` and ``ys``, or None when either is constant.

    Args:
        xs: The first values.
        ys: The second values, in the same order.
    """
    rx, ry = ranks(xs), ranks(ys)
    if len(xs) < 2 or len(set(rx)) < 2 or len(set(ry)) < 2:
        return None
    return round(statistics.correlation(rx, ry), 4)


def kl_change(row: dict) -> float:
    """How far the ablation's KL moved, as the absolute log of its ratio to the base KL.

    Args:
        row: A pole row of ``scripts/rome_keep_writes.py``.
    """
    ratio = row["kl_ratio"]
    return abs(math.log(ratio)) if ratio else 0.0


def writes(rows: list[dict]) -> dict:
    """For each kind of edit: the lookahead verdicts that changed, and |u_j| against the changes.

    Args:
        rows: The rows of ``scripts/rome_keep_writes.py``.
    """
    base = {r["slug"]: r for r in rows if r["table"] == "base"}
    out = {"table": "writes", "poles": len(base),
           "consistent_on_base": sum(r["lookahead_consistent"] for r in base.values()),
           "with_output_effect": sum(bool(r["output_effect"]) for r in base.values())}  # fmt: skip
    for kind in ("rome", "random"):
        got = [r for r in rows if r["table"] == "pole" and r["condition"] == kind]
        effect = [r for r in got if base[r["slug"]]["output_effect"]]
        flipped = [r["u_percentile"] for r in got if r["lookahead_flipped"]]
        kept = [r["u_percentile"] for r in got if not r["lookahead_flipped"]]
        out[kind] = {
            "readings": len(got), "lookahead_flipped": len(flipped),
            # A flip breaks a claim that held on the base model, or makes one hold that failed.
            "lookahead_broke": sum(r["lookahead_flipped"] and base[r["slug"]]["lookahead_consistent"]
                                   for r in got),
            "lookahead_auroc": auroc(flipped, kept),
            "kl_spearman": spearman([r["u_abs"] for r in got], [kl_change(r) for r in got]),
            "median_kl_change": round(statistics.median(kl_change(r) for r in got), 4),
            "write_overlap_spearman": spearman([r["u_abs"] for r in effect],
                                               [r["write_overlap"] for r in effect]),
            "median_write_overlap": round(statistics.median(r["write_overlap"] for r in effect), 4)
            if effect else None,
            "write_unchanged": sum(r["write_overlap"] == 1.0 for r in effect),
        }  # fmt: skip
    return out


def steps(rows: list[dict]) -> dict:
    """The new object's probability of each fact after the last of the sequential edits.

    Args:
        rows: The rows of ``rome_keep.py --sequential``.
    """
    last = max((r for r in rows if r["table"] == "step"), key=lambda r: r["edits"])
    return {"table": "steps", "edits": last["edits"], "object_probs": last["object_probs"],
            "above_half": sum(p > 0.5 for p in last["object_probs"])}  # fmt: skip


@click.command()
@click.argument("results", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def main(results: Path) -> None:
    """Print the check, the flips, the alignment tests, the margins and the loadings.

    Args:
        results: The rows of ``scripts/rome_keep.py``.
    """
    rows = [json.loads(line) for line in results.read_text().splitlines() if line]
    if any("u_abs" in r for r in rows):
        out = [writes(rows)]
    elif any(r["table"] == "step" for r in rows):
        out = [check(rows), flips(rows), margins(rows), steps(rows)]
    else:
        out = [check(rows), flips(rows), alignment_test(rows, "rome"),
               alignment_test(rows, "random"), margins(rows), u_loadings(rows)]  # fmt: skip
    for row in out:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
