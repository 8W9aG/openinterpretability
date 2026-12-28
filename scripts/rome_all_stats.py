"""Summary tables for the expanded all-VERIFIED-poles runs of papers/rome-sequence (#16004).

Reads the five order-5362 JSONL files under ``papers/rome-sequence/results-all/`` and
compares the full base-passing sample above layer 2 against the original 180-pole subset
evaluated on the same edits. Prints JSON lines with tables:

* ``population``: registry revision, total VERIFIED poles, base passes/failures, and
  overlap with the original 180-pole set.
* ``curve``: for each arm, scope (``all`` or ``orig180``), condition (editor or random),
  and checkpoint: keep count, denominator, keep share, 95% Wilson interval, distance,
  loss, retention, and exact McNemar p-value against the matched random control.
* ``hazard``: fitted rate ``h``, bootstrap 95% interval, and ``R^2`` for each arm, scope,
  and condition.
* ``compare``: paired exact McNemar tests between arms on the full expanded sample.

    uv run python scripts/rome_all_stats.py papers/rome-sequence/results-all/*.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import wilson  # noqa: E402
from rome_sequence_stats import (  # noqa: E402
    SPARSE,
    above,
    editor_of,
    hazard,
    hazard_interval,
    mcnemar,
    read,
)

ORIG_RESULTS = Path("papers/rome-sequence/results.jsonl")
ARM_LABELS = {
    "all-rome-L2-s5362.jsonl": "rome_moving",
    "all-memit-L0-2-s5362.jsonl": "memit_moving",
    "all-alphaedit-L2-s5362.jsonl": "alphaedit",
    "all-held-output-1-s5362.jsonl": "rome_held",
    "all-held-hidden-1-s5362.jsonl": "memit_held",
}
COMPARE_PAIRS = (
    ("alphaedit", "rome_moving"),
    ("memit_moving", "rome_moving"),
    ("rome_held", "rome_moving"),
    ("memit_held", "memit_moving"),
    ("memit_held", "rome_held"),
)


def arm_label(path: Path) -> str:
    """Short canonical name for one expanded-sample results file.

    Args:
        path: Path to a JSONL file under ``results-all/``.

    Returns:
        Label from :data:`ARM_LABELS`, or the file stem.
    """
    return ARM_LABELS.get(path.name, path.stem)


def original_slugs(path: Path = ORIG_RESULTS) -> set[str]:
    """The 180 pole slugs from the original ``papers/rome-sequence/results.jsonl``.

    Args:
        path: Path to the original results file.

    Returns:
        Set of pole slugs from its ``base`` rows.
    """
    return {r["slug"] for r in read(path) if r.get("table") == "base"}


def _base_passes(row: dict) -> bool:
    """Whether a ``base`` row passes its gates on the base model.

    Args:
        row: One ``base`` row.

    Returns:
        True if the pole passes on the base model.
    """
    return bool(row.get("readings", {}).get("passes", row.get("base_passes", False)))


def population_summary(rows: list[dict], orig: set[str], layer: int = 2) -> dict:
    """Count eligibility, base passes/failures, and overlap with ``orig``.

    Args:
        rows: Rows of one expanded-sample results file.
        orig: Slugs of the original 180 poles.
        layer: Last edited layer.

    Returns:
        One ``population`` summary dictionary.
    """
    base = [r for r in rows if r["table"] == "base"]
    chk0 = next(r for r in rows if r["table"] == "checkpoint")
    all_slugs = {r["slug"] for r in base}
    # Separate poles above the edit layer and track overlap with the original 180-pole set.
    above_base = [r for r in base if r["layer"] > layer]
    above_pass = [r for r in above_base if _base_passes(r)]
    orig_base = [r for r in base if r["slug"] in orig]
    orig_above = [r for r in above_base if r["slug"] in orig]
    orig_above_pass = [r for r in above_pass if r["slug"] in orig]
    by_layer: dict[int, dict[str, int]] = {}
    for r in base:
        slot = by_layer.setdefault(r["layer"], {"total": 0, "base_passes": 0, "base_fails": 0})
        slot["total"] += 1
        slot["base_passes" if _base_passes(r) else "base_fails"] += 1
    return {
        "table": "population",
        "registry_rev": chk0.get("registry_rev", "unknown"),
        "total_verified": len(base),
        "total_base_passes": sum(_base_passes(r) for r in base),
        "total_base_fails": sum(not _base_passes(r) for r in base),
        "above_layer": layer,
        "above_verified": len(above_base),
        "above_base_passes": len(above_pass),
        "above_base_fails": len(above_base) - len(above_pass),
        "orig_total": len(orig),
        "overlap_total": len(all_slugs & orig),
        "overlap_base_passes": sum(_base_passes(r) for r in orig_base),
        "overlap_above_verified": len(orig_above),
        "overlap_above_base_passes": len(orig_above_pass),
        "by_layer": {str(k): v for k, v in sorted(by_layer.items())},
    }


def _filter_keeps(keeps: dict, slugs: set[str] | None) -> dict:
    """Restrict a ``{(kind, edits): {slug: keeps}}`` map to ``slugs`` when given.

    Args:
        keeps: Output of :func:`rome_sequence_stats.above`.
        slugs: Subset of slugs to keep, or None for all.

    Returns:
        Filtered keeps mapping.
    """
    if slugs is None:
        return keeps
    return {k: {s: v for s, v in m.items() if s in slugs} for k, m in keeps.items()}


def _scoped_checkpoints(checkpoints: list[dict], keeps: dict, kind: str) -> list[dict]:
    """Rebuild checkpoint dicts with ``keeps_above`` and ``poles_above`` for ``keeps``.

    Args:
        checkpoints: Checkpoint rows for one run.
        keeps: Filtered keeps map for the active scope.
        kind: Condition name (editor or ``random``).

    Returns:
        Sorted checkpoint rows for ``kind``.
    """
    mine = sorted((c for c in checkpoints if c["condition"] == kind and c["edits"] in SPARSE),
                  key=lambda c: c["edits"])  # fmt: skip
    out = []
    for c in mine:
        m = keeps[(kind, c["edits"])]
        out.append({**c, "keeps_above": sum(m.values()), "poles_above": len(m)})
    return out


def _curve_pair(
    label: str, scope: str, editor: str, scoped: dict, c_ed: dict, c_rd: dict
) -> list[dict]:
    """Build the paired editor and random ``curve`` rows at one checkpoint.

    Args:
        label: Arm label.
        scope: ``all`` or ``orig180``.
        editor: Editor condition name.
        scoped: Filtered keeps map for ``scope``.
        c_ed: Editor checkpoint row.
        c_rd: Random checkpoint row.

    Returns:
        Two ``curve`` rows (editor and random).
    """
    n = c_ed["edits"]
    # Pair editor and random keep flags over the same base-passing poles for exact McNemar.
    me, mr = scoped[(editor, n)], scoped[("random", n)]
    b = sum(me[s] and not mr[s] for s in me)
    c = sum(mr[s] and not me[s] for s in me)
    p_val = round(mcnemar(b, c), 6)
    rows = []
    for kind, pt in (("edits", c_ed), ("random", c_rd)):
        k, total = pt["keeps_above"], pt["poles_above"]
        rows.append(
            {
                "table": "curve",
                "arm": label,
                "scope": scope,
                "kind": kind,
                "edits": n,
                "keeps": k,
                "poles": total,
                "share": round(k / total, 4) if total else None,
                "ci95": wilson(k, total),
                "distance": pt["distance"],
                "loss": pt["loss"],
                "retention": pt["retention"],
                "mcnemar_p": p_val if kind == "edits" else None,
                "edits_only": b if kind == "edits" else None,
                "random_only": c if kind == "edits" else None,
            }
        )
    return rows


def arm_tables(label: str, rows: list[dict], orig: set[str], draws: int = 2000) -> list[dict]:
    """Compute ``curve`` and ``hazard`` rows for ``all`` and ``orig180`` scopes of one arm.

    Args:
        label: Arm label.
        rows: Rows of one expanded-sample results file.
        orig: Slugs of the original 180 poles.
        draws: Bootstrap draws for hazard intervals.

    Returns:
        List of ``curve`` and ``hazard`` summary rows.
    """
    checkpoints = [r for r in rows if r["table"] == "checkpoint" and r["edits"] in SPARSE]
    editor, layer = editor_of(checkpoints), checkpoints[0]["edit_layer"]
    full_keeps = above(rows, layer)
    out = []
    # Evaluate both the full expanded set and the original 180-pole subset on the same edits.
    for scope, subset in (("all", None), ("orig180", orig)):
        scoped = _filter_keeps(full_keeps, subset)
        ed_pts = _scoped_checkpoints(checkpoints, scoped, editor)
        rd_pts = _scoped_checkpoints(checkpoints, scoped, "random")
        for c_ed, c_rd in zip(ed_pts, rd_pts, strict=True):
            out += _curve_pair(label, scope, editor, scoped, c_ed, c_rd)
        for kind, pts in (("edits", ed_pts), ("random", rd_pts)):
            h = hazard(pts)
            ci = hazard_interval(scoped, pts, draws=draws) if draws else None
            out.append(
                {
                    "table": "hazard",
                    "arm": label,
                    "scope": scope,
                    "kind": kind,
                    "h": h["h"],
                    "ci95": ci,
                    "r2": h["r2"],
                    "points": h["points"],
                }
            )
    return out


def compare_arms(by_arm: dict[str, list[dict]], pairs=COMPARE_PAIRS) -> list[dict]:
    """Paired exact McNemar comparisons between arms on the full expanded sample.

    Args:
        by_arm: Mapping from arm label to its JSONL rows.
        pairs: Pairs of ``(first_arm, second_arm)`` labels to compare.

    Returns:
        List of ``compare`` rows at each shared checkpoint.
    """
    keeps_map = {}
    # Extract each arm's editor-condition keeps above layer 2 before pairing checkpoints.
    for label, rows in by_arm.items():
        pts = [r for r in rows if r["table"] == "checkpoint"]
        editor, layer = editor_of(pts), pts[0]["edit_layer"]
        keeps_map[label] = {n: v for (k, n), v in above(rows, layer).items() if k == editor}
    out = []
    for first, second in pairs:
        if first not in keeps_map or second not in keeps_map:
            continue
        a, b = keeps_map[first], keeps_map[second]
        for n in sorted(set(a) & set(b)):
            if n == 0:
                continue
            slugs = set(a[n]) & set(b[n])
            only_a = sum(a[n][s] and not b[n][s] for s in slugs)
            only_b = sum(b[n][s] and not a[n][s] for s in slugs)
            out.append(
                {
                    "table": "compare",
                    "first": first,
                    "second": second,
                    "edits": n,
                    "poles": len(slugs),
                    "first_keeps": sum(a[n][s] for s in slugs),
                    "second_keeps": sum(b[n][s] for s in slugs),
                    "first_only": only_a,
                    "second_only": only_b,
                    "p": round(mcnemar(only_a, only_b), 6),
                }
            )
    return out


@click.command()
@click.argument("results", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--orig", default=ORIG_RESULTS, show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--draws", default=2000, show_default=True)
def main(results: tuple[Path, ...], orig: Path, draws: int) -> None:
    """Print population, curve, hazard, and cross-arm comparison rows as JSONL.

    Args:
        results: Expanded-sample JSONL files.
        orig: Original 180-pole results file for subset comparison.
        draws: Bootstrap draws for hazard intervals.
    """
    orig_set = original_slugs(orig)
    by_arm = {arm_label(path): read(path) for path in results}
    first_rows = next(iter(by_arm.values()))
    out = [population_summary(first_rows, orig_set)]
    for label, rows in by_arm.items():
        out += arm_tables(label, rows, orig_set, draws=draws)
    out += compare_arms(by_arm)
    for row in out:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
