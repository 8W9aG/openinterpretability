"""Which flipped explanations pass again later in an edit sequence (papers/rome-sequence, #15703).

For each sequence of ``scripts/rome_sequence.py``'s rows, every pole above the edit that
passes on the base model falls in one group:

* ``never``: it keeps at every checkpoint.
* ``returns``: it fails at a checkpoint and keeps at a later one.
* ``for good``: it fails at a checkpoint and at every later one.

A pole's base margin is how far its nearer score sits above its gate on the base model. The
script prints each group's size and median margin, and the AUROC of the margin between
groups. It also gives the AUROC of the margin at the first failure, and both AUROCs over
pairs that first fail at the same checkpoint. The null
``shuffled_returns`` moves each checkpoint's keeps at random over the poles, so that it has the same
keep counts and no memory of which pole failed.

    uv run python scripts/rome_returns.py papers/rome-sequence/results*.jsonl
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from figures_random_change_keep import margin  # noqa: E402
from rome_keep_stats import auroc, spearman  # noqa: E402
from rome_sequence_stats import SPARSE, above, editor_of, read  # noqa: E402

GROUPS = ("never", "returns", "for good")
SHUFFLES = 1000


def group(keeps: list[bool]) -> str:
    """The group of a pole from its keeps at the checkpoints, in order.

    Args:
        keeps: Whether the pole keeps at each checkpoint after the base.

    Examples:
        >>> [group(k) for k in ([True, True], [True, False, True], [True, False, False])]
        ['never', 'returns', 'for good']
    """
    if all(keeps):
        return "never"
    return "returns" if any(keeps[keeps.index(False) :]) else "for good"


def paths(rows: list[dict], kind: str) -> dict[str, list[bool]]:
    """Each pole's keeps at the shared checkpoints after the base, in order of edits.

    Args:
        rows: The rows of one run.
        kind: The condition, the editor or ``random``.
    """
    layer = next(r["edit_layer"] for r in rows if r["table"] == "checkpoint")
    table = above(rows, layer)
    counts = sorted(n for k, n in table if k == kind and n in SPARSE and n > 0)
    return {s: [table[(kind, n)][s] for n in counts] for s in table[(kind, counts[0])]}


def shuffled_returns(keeps: dict[str, list[bool]], draws: int = SHUFFLES, seed: int = 0) -> float:
    """The mean number of poles that return when each checkpoint's keeps fall at random.

    Args:
        keeps: From :func:`paths`.
        draws: The number of shuffles.
        seed: The seed of the shuffles.
    """
    rng, columns = random.Random(seed), [list(c) for c in zip(*keeps.values(), strict=True)]
    total = 0
    for _ in range(draws):
        for column in columns:
            rng.shuffle(column)
        total += sum(group(list(p)) == "returns" for p in zip(*columns, strict=True))
    return total / draws


def first_failures(rows: list[dict], kind: str) -> dict[str, tuple[int, float]]:
    """The first checkpoint at which each pole fails, and its margin there.

    The margin is negative by how far the pole fell past its nearer gate. It can be 0 or more
    when the pole fails on another of the review's checks.

    Args:
        rows: The rows of one run.
        kind: The condition.

    Returns:
        ``{slug: (edits, margin)}`` over the poles that fail at a shared checkpoint.
    """
    poles = sorted(
        (
            r
            for r in rows
            if r["table"] == "pole"
            and r["condition"] == kind
            and r["edits"] in SPARSE
            and not r["keeps"]
        ),
        key=lambda r: r["edits"],
    )
    out: dict[str, tuple[int, float]] = {}
    for r in poles:
        out.setdefault(r["slug"], (r["edits"], margin(r["changed"])))
    return out


def matched_auroc(back: list[tuple[int, float]], gone: list[tuple[int, float]]) -> float | None:
    """The AUROC over pairs that first fail at the same checkpoint.

    A pole that fails early has more checkpoints left in which to pass again. So a score that
    only tells early failures from late ones would seem to tell which poles return. Within
    one checkpoint, it can't.

    Args:
        back: ``(checkpoint, score)`` of each pole that returns.
        gone: The same for each pole that fails for good.

    Returns:
        The share of pairs in which the returning pole scores higher, ties half, or None
        when no checkpoint has a pole of each group.

    Examples:
        >>> matched_auroc([(1, 5.0), (2, 1.0)], [(1, 3.0), (2, 1.0), (3, 9.0)])
        0.75
    """
    pairs = [(a, b) for n, a in back for m, b in gone if n == m]
    if not pairs:
        return None
    return sum((a > b) + 0.5 * (a == b) for a, b in pairs) / len(pairs)


def _rounded(value: float | None) -> float | None:
    """``value`` to 4 places, or None.

    Args:
        value: The value.
    """
    return None if value is None else round(value, 4)


def returns(rows: list[dict], kind: str) -> dict:
    """The groups of one sequence, their base margins and what the margin separates.

    Args:
        rows: The rows of one run.
        kind: The condition.

    Returns:
        One ``returns`` row. ``auroc_flip`` is the chance that a pole that flips has a
        smaller base margin than one that never flips. ``auroc_return`` is the chance that a
        pole that returns has a larger one than a pole that fails for good. ``auroc_depth``
        is the same chance for the margin at the first failure. ``auroc_early`` is that of an
        earlier first failure. ``matched_depth`` and ``matched_return`` compare only poles
        that first fail at one checkpoint. ``first_rho`` is Spearman's
        ρ of the base margin with the edit count at the first failure.
    """
    base = {r["slug"]: margin(r["readings"]) for r in rows if r["table"] == "base"}
    first = next(r for r in rows if r["table"] == "checkpoint")
    keeps = paths(rows, kind)
    failed = first_failures(rows, kind)
    margins: dict[str, list[float]] = {g: [] for g in GROUPS}
    depths: dict[str, list[tuple[int, float]]] = {g: [] for g in GROUPS}
    starts: dict[str, list[tuple[int, float]]] = {g: [] for g in GROUPS}
    for slug, path in keeps.items():
        margins[group(path)].append(base[slug])
        if slug in failed:
            depths[group(path)].append(failed[slug])
            starts[group(path)].append((failed[slug][0], base[slug]))
    first_at = {g: [-float(n) for n, _ in depths[g]] for g in GROUPS}
    by_depth = {g: [d for _, d in depths[g]] for g in GROUPS}
    flipped = [s for s in keeps if s in failed]
    flips = margins["returns"] + margins["for good"]
    below = auroc(margins["never"], flips)
    editor = editor_of([r for r in rows if r["table"] == "checkpoint"])
    return {"table": "returns", "editor": editor,
            "layer": first["edit_layer"], "layers": first.get("layers"),
            "order_seed": first.get("order_seed", 5362),
            "kind": "random" if kind == "random" else "edits",
            "poles": len(keeps), "counts": {g: len(margins[g]) for g in GROUPS},
            "median_margin": {g: _rounded(statistics.median(v)) if (v := margins[g]) else None
                              for g in GROUPS},
            "auroc_flip": _rounded(below),
            "auroc_return": _rounded(auroc(margins["returns"], margins["for good"])),
            "auroc_depth": _rounded(auroc(by_depth["returns"], by_depth["for good"])),
            "auroc_early": _rounded(auroc(first_at["returns"], first_at["for good"])),
            "matched_depth": _rounded(matched_auroc(depths["returns"], depths["for good"])),
            "matched_return": _rounded(matched_auroc(starts["returns"], starts["for good"])),
            "first_rho": _rounded(spearman([base[s] for s in flipped],
                                           [failed[s][0] for s in flipped])),
            "shuffled_returns": round(shuffled_returns(keeps), 1)}  # fmt: skip


def pooled(runs: list[list[dict]]) -> list[dict]:
    """Over all runs: for each pole, the share of its flips that return, against its margin.

    Args:
        runs: The rows of each run.

    Returns:
        One row for each quarter of the poles by base margin, nearest a gate first. It gives
        the share of sequences in which such a pole flips, and the share of its flips that
        return. A quarter with no pole has no row.
    """
    seen: dict[str, tuple[float, list[str]]] = {}
    for rows in runs:
        editor = editor_of([r for r in rows if r["table"] == "checkpoint"])
        base = {r["slug"]: margin(r["readings"]) for r in rows if r["table"] == "base"}
        for slug, path in paths(rows, editor).items():
            seen.setdefault(slug, (base[slug], []))[1].append(group(path))
    ordered = sorted(seen, key=lambda s: (seen[s][0], s))
    out = []
    for q in range(4):
        part = ordered[q * len(ordered) // 4 : (q + 1) * len(ordered) // 4]
        if not part:  # fewer than four poles
            continue
        got = [g for s in part for g in seen[s][1]]
        flips = [g for g in got if g != "never"]
        out.append({"table": "quarter", "quarter": q + 1, "poles": len(part),
                    "margin": [round(seen[part[0]][0], 4), round(seen[part[-1]][0], 4)],
                    "sequences": len(got), "flip_share": round(len(flips) / len(got), 4),
                    "return_share": _rounded(flips.count("returns") / len(flips))
                    if flips else None})  # fmt: skip
    return out


SCORES = ("auroc_early", "auroc_depth", "matched_depth", "auroc_return", "matched_return",
          "first_rho")  # fmt: skip


def overall(rows: list[dict], kind: str) -> dict:
    """Each score's mean and range over the sequences, and how many are above 0.5.

    ``of`` counts the sequences that have the score. A matched score needs a pair of
    explanations, one of each fate, that first fail at the same checkpoint.

    Args:
        rows: The rows of :func:`returns` for one kind.
        kind: ``edits`` or ``random``.
    """
    out = {"table": "overall", "kind": kind, "sequences": len(rows)}
    for score in SCORES:
        got = [r[score] for r in rows if r[score] is not None]
        if got:
            out[score] = {"mean": round(sum(got) / len(got), 4), "range": [min(got), max(got)],
                          "of": len(got), "above_half": sum(v > 0.5 for v in got)}  # fmt: skip
    return out


@click.command()
@click.argument("results", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
def main(results: tuple[Path, ...]) -> None:
    """Print the ``returns`` rows of each run, then the pooled quarters, as JSON lines.

    Args:
        results: The results files, one for each run.
    """
    runs = [read(path) for path in results]
    rows_out = []
    for rows in runs:
        editor = editor_of([r for r in rows if r["table"] == "checkpoint"])
        rows_out += [returns(rows, kind) for kind in (editor, "random")]
    for row in rows_out:
        click.echo(json.dumps(row))
    for kind in ("edits", "random"):
        click.echo(json.dumps(overall([r for r in rows_out if r["kind"] == kind], kind)))
    for row in pooled(runs):
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
