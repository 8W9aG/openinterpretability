"""Derived tables and paired tests for papers/spectral-cut-keep/results.jsonl (#7491).

Reads the ``matrix``, ``base``, ``summary`` and ``pole`` rows written by
``scripts/spectral_cut_keep.py`` and appends:

* ``by_type``: kept rank and Frobenius norm share aggregated by matrix type.
* ``by_layer``: kept rank and Frobenius norm share aggregated by layer (and embedding).
* ``condition_stats``: keeps, Wilson CI, recovered instruct flips, newly broken poles,
  KL from base and instruct, top-1 agreement and median activation correlation.
* ``paired``: exact McNemar paired tests between conditions on the same reproducing poles.

With ``--overlap-from``, the script also writes ``overlap_stats`` and ``overlap_paired``.
Those two tables cover only poles shared with the earlier file.

    uv run python scripts/spectral_cut_keep_stats.py papers/spectral-cut-keep/results.jsonl \\
        --overlap-from papers/weight-average-keep/results.jsonl
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_change_stats import mcnemar, overlap_p  # noqa: E402

from openinterpretability.interference.keep import wilson  # noqa: E402

TABLES = ("by_type", "by_layer", "condition_stats", "paired", "overlap_stats", "overlap_paired")
ATTN_TYPES = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_TYPES = {"gate_proj", "up_proj", "down_proj"}


def _frobenius_share(rows: list[dict]) -> float:
    """Pooled Frobenius norm share ``sqrt(sum(kept^2) / sum(delta^2))`` over ``rows``.

    Args:
        rows: Matrix metadata rows with ``kept_norm`` and ``delta_norm``.

    Returns:
        Pooled Frobenius norm share rounded to six decimal places.
    """
    num = sum(r["kept_norm"] ** 2 for r in rows)
    den = sum(r["delta_norm"] ** 2 for r in rows)
    return round(math.sqrt(num / den), 6) if den > 0 else 0.0


def _group_sort_key(val: object) -> tuple[int, int, str]:
    """Sort None first, then integers numerically, then strings alphabetically.

    Args:
        val: Group key value (``None``, layer index or matrix type name).
    """
    if val is None:
        return (0, 0, "")
    if isinstance(val, int):
        return (1, val, "")
    return (2, 0, str(val))


def _layer_breakdown(items: list[dict]) -> dict[str, float | int]:
    """Compute separate attention and MLP rank/norm totals for one transformer layer.

    Args:
        items: In-scope matrix metadata rows belonging to one transformer layer.
    """
    attn = [r for r in items if r["matrix_type"] in ATTN_TYPES]
    mlp = [r for r in items if r["matrix_type"] in MLP_TYPES]
    return {
        "attn_kept_rank": sum(r["kept_rank"] for r in attn),
        "attn_full_rank": sum(r["full_rank"] for r in attn),
        "attn_norm_share": _frobenius_share(attn),
        "mlp_kept_rank": sum(r["kept_rank"] for r in mlp),
        "mlp_full_rank": sum(r["full_rank"] for r in mlp),
        "mlp_norm_share": _frobenius_share(mlp),
    }


def _aggregate_matrices(rows: list[dict], group_key: str, table_name: str) -> list[dict]:
    """Aggregate in-scope matrix rows by ``group_key``.

    Args:
        rows: All JSONL rows.
        group_key: Field name on ``matrix`` rows, such as ``matrix_type`` or ``layer``.
        table_name: Value for the output ``table`` field.

    Returns:
        List of aggregated summary rows ordered by ``group_key``.
    """
    # Restrict pooling to in-scope 2-D matrices because biases and norms are never cut.
    grouped: dict[object, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("table") == "matrix" and row.get("in_scope"):
            grouped[row[group_key]].append(row)

    out = []
    # Pool squared norms before taking the root so larger matrices weight the group share properly.
    for key in sorted(grouped, key=_group_sort_key):
        items = grouped[key]
        kept_total = sum(r["kept_rank"] for r in items)
        full_total = sum(r["full_rank"] for r in items)
        norm_share = _frobenius_share(items)
        entry = {
            "table": table_name,
            group_key: key,
            "matrices": len(items),
            "kept_rank": kept_total,
            "full_rank": full_total,
            "rank_share": round(kept_total / full_total, 6) if full_total > 0 else 0.0,
            "median_rank_share": round(statistics.median(r["rank_share"] for r in items), 6),
            "norm_share": norm_share,
            "median_norm_share": round(statistics.median(r["norm_share"] for r in items), 6),
            "energy_share": round(norm_share * norm_share, 6),
            "delta_norm": round(math.sqrt(sum(r["delta_norm"] ** 2 for r in items)), 6),
            "kept_norm": round(math.sqrt(sum(r["kept_norm"] ** 2 for r in items)), 6),
        }
        if group_key == "layer" and key is not None:
            entry.update(_layer_breakdown(items))
        out.append(entry)
    return out


def by_type(rows: list[dict]) -> list[dict]:
    """Aggregate DG-Hard rank and norm retention by matrix type.

    Args:
        rows: All JSONL rows.

    Returns:
        One ``by_type`` row per in-scope matrix type.
    """
    return _aggregate_matrices(rows, "matrix_type", "by_type")


def by_layer(rows: list[dict]) -> list[dict]:
    """Aggregate DG-Hard rank and norm retention by transformer layer (and embedding).

    Args:
        rows: All JSONL rows.

    Returns:
        One ``by_layer`` row per layer, plus ``layer: None`` for non-layer matrices.
    """
    return _aggregate_matrices(rows, "layer", "by_layer")


def _condition_keys(rows: list[dict]) -> list[tuple[str, int | None]]:
    """Ordered ``(condition, seed)`` keys from the ``summary`` rows.

    Args:
        rows: All JSONL rows.

    Returns:
        List of ``(condition, seed)`` pairs in run order.
    """
    return [(r["condition"], r["seed"]) for r in rows if r.get("table") == "summary"]


def _flipped(
    rows: list[dict], condition: str, seed: int | None, slugs: set[str] | None = None
) -> tuple[set[str], int]:
    """Reproducing poles that fail under ``(condition, seed)`` and total reproducing count.

    Args:
        rows: All JSONL rows.
        condition: Condition name.
        seed: Random seed, or ``None``.
        slugs: Optional subset of pole slugs to restrict to.

    Returns:
        ``(failed_slugs, reproducing_count)``.
    """
    repro = [
        r
        for r in rows
        if r.get("table") == "pole"
        and r.get("condition") == condition
        and r.get("seed") == seed
        and r.get("base_passes")
        and (slugs is None or r["slug"] in slugs)
    ]
    failed = {r["slug"] for r in repro if not r["keeps"]}
    return failed, len(repro)


def condition_stats(
    rows: list[dict], slugs: set[str] | None = None, table_name: str = "condition_stats"
) -> list[dict]:
    """Build condition-level keep, recovery and KL summary rows.

    Args:
        rows: All JSONL rows.
        slugs: Optional subset of pole slugs to restrict to.
        table_name: Output ``table`` name.

    Returns:
        One summary row per condition/seed.
    """
    # Compare every condition against instruct on the exact same reproducing pole set.
    summaries = {(r["condition"], r["seed"]): r for r in rows if r.get("table") == "summary"}
    instruct_flips, _ = _flipped(rows, "instruct", None, slugs)
    out = []
    # Compute recovery and hypergeometric overlap against instruct's failures for each condition.
    for key in _condition_keys(rows):
        s = summaries[key]
        flips, total = _flipped(rows, key[0], key[1], slugs)
        keeps = total - len(flips)
        both = len(flips & instruct_flips)
        recovered = len(instruct_flips - flips)
        newly_broken = len(flips - instruct_flips)
        out.append(
            {
                "table": table_name,
                "condition": key[0],
                "seed": key[1],
                "reproduced": total,
                "keeps": keeps,
                "flips": len(flips),
                "keep_share": round(keeps / total, 4) if total > 0 else 0.0,
                "keep_ci95": wilson(keeps, total),
                "shared_with_instruct": both,
                "recovered_from_instruct": recovered,
                "newly_broken": newly_broken,
                "overlap_p": round(overlap_p(both, total, len(flips), len(instruct_flips)), 6)
                if total > 0
                else 1.0,
                "change_norm": s["change_norm"],
                "kl_from_base": s.get("kl_from_base"),
                "kl_from_instruct": s.get("kl_from_instruct"),
                "top1_agree_base": s.get("top1_agree_base"),
                "top1_agree_instruct": s.get("top1_agree_instruct"),
                "median_pearson": s.get("median_pearson"),
                "flipped": sorted(flips),
            }
        )
    return out


def paired_tests(
    rows: list[dict], slugs: set[str] | None = None, table_name: str = "paired"
) -> list[dict]:
    """Exact McNemar paired tests between key experimental conditions.

    Args:
        rows: All JSONL rows.
        slugs: Optional subset of pole slugs to restrict to.
        table_name: Output ``table`` name.

    Returns:
        List of paired-test rows.
    """
    # Pair DG-Hard against every other condition, and every non-DG-Hard condition against instruct.
    keys = _condition_keys(rows)
    pairs: list[tuple[tuple[str, int | None], tuple[str, int | None]]] = []
    for other in keys:
        if other != ("dg_hard", None):
            pairs.append((("dg_hard", None), other))
    for other in keys:
        if other not in (("instruct", None), ("dg_hard", None)):
            pairs.append((other, ("instruct", None)))
    out = []
    # Skip pairs missing from partial runs so stats stay safe on incomplete JSONL inputs.
    for first, second in pairs:
        if first not in keys or second not in keys:
            continue
        a, _ = _flipped(rows, first[0], first[1], slugs)
        b, _ = _flipped(rows, second[0], second[1], slugs)
        out.append(
            {
                "table": table_name,
                "first": list(first),
                "second": list(second),
                "first_flips": len(a),
                "second_flips": len(b),
                "only_first": len(a - b),
                "only_second": len(b - a),
                "both": len(a & b),
                "p": round(mcnemar(len(a - b), len(b - a)), 6),
            }
        )
    return out


def overlap_slugs(path: Path) -> set[str]:
    """Read base-row slugs from an earlier results JSONL file.

    Args:
        path: Path to an earlier results JSONL file (for example,
            ``weight-average-keep/results.jsonl``).

    Returns:
        Set of pole slugs present as ``base`` rows in ``path``.
    """
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {r["slug"] for r in rows if r.get("table") == "base"}


@click.command()
@click.argument("results", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--overlap-from",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional earlier results JSONL file whose base slugs define an overlap subset.",
)
def main(
    results: Path, overlap_from: Path | None
) -> None:  # pragma: no cover - reads and writes the results file
    """Recompute derived tables and paired tests in ``results`` and print them.

    Args:
        results: Results JSONL written by ``scripts/spectral_cut_keep.py``.
        overlap_from: Optional earlier results file for paired overlap subset statistics.
    """
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line]
    rows = [r for r in rows if r.get("table") not in TABLES]
    added = by_type(rows) + by_layer(rows) + condition_stats(rows) + paired_tests(rows)
    if overlap_from is not None:
        slugs = overlap_slugs(overlap_from)
        added += condition_stats(rows, slugs=slugs, table_name="overlap_stats")
        added += paired_tests(rows, slugs=slugs, table_name="overlap_paired")
    results.write_text("".join(json.dumps(r) + "\n" for r in rows + added), encoding="utf-8")
    for row in added:
        click.echo(json.dumps({k: v for k, v in row.items() if k != "flipped"}))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
