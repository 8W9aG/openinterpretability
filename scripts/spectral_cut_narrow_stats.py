"""Derived tables and paired tests for papers/spectral-cut-narrow (#16312).

The script joins the results files of ``spectral_cut_narrow.py``, one for each training seed,
into one file. It then adds these tables:

* ``condition_stats``: the poles that keep under each edit, with a Wilson interval. Also the
  poles that the edit recovers from the fine-tune, and the poles that only the edit breaks.
* ``paired``: the exact McNemar test between two edits of one fine-tune, over the same poles.
* ``matched``: each spectral edit against the WiSE-FT steps of the same fine-tune. One match
  is at the same corpus KL. The other is at the same SST-2 accuracy or higher.
* ``seed_pair``: the poles on which the fine-tunes of two training seeds disagree.
* ``repeat``: the same for two runs of one seed, from the files of ``--repeat``.
* ``spectrum``: the directions and the norm that each estimator keeps, over all matrices.

    uv run python scripts/spectral_cut_narrow_stats.py papers/spectral-cut-narrow/seed*.jsonl \\
        --out papers/spectral-cut-narrow/results.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_change_stats import mcnemar  # noqa: E402

from openinterpretability.interference.keep import wilson  # noqa: E402

TUNED, HARD = "fine_tune", "dg_hard"
STEP = "wise_ft:"  # the prefix of a WiSE-FT step's name


def flips(rows: list[dict], seed: int) -> dict[str, set[str]]:
    """The poles that fail under each edit of one fine-tune, in run order.

    Only a pole that passes on the base model counts.

    Args:
        rows: The joined rows.
        seed: The training seed.
    """
    out: dict[str, set[str]] = {
        r["condition"]: set() for r in rows if r["table"] == "summary" and r["seed"] == seed
    }
    for r in rows:
        if r["table"] == "pole" and r["seed"] == seed and r["base_passes"] and not r["keeps"]:
            out[r["condition"]].add(r["slug"])
    return out


def seeds(rows: list[dict]) -> list[int]:
    """The training seeds that ``rows`` holds, in order.

    Args:
        rows: The joined rows.
    """
    return sorted({r["seed"] for r in rows if r["table"] == "run"})


def summaries(rows: list[dict], seed: int) -> dict[str, dict]:
    """The ``summary`` row of each edit of one fine-tune, by the edit's name.

    Args:
        rows: The joined rows.
        seed: The training seed.
    """
    return {r["condition"]: r for r in rows if r["table"] == "summary" and r["seed"] == seed}


def condition_stats(rows: list[dict]) -> list[dict]:
    """One ``condition_stats`` row for each edit of each fine-tune.

    Args:
        rows: The joined rows.

    Raises:
        ValueError: A summary's ``keeps`` differs from the count of its pole rows.
    """
    out = []
    for seed in seeds(rows):
        failed = flips(rows, seed)
        for name, row in summaries(rows, seed).items():
            total = row["reproduced_on_base"]
            keeps = total - len(failed[name])
            if keeps != row["keeps"]:
                raise ValueError(f"seed {seed}, {name}: {keeps} poles keep, not {row['keeps']}")
            out.append({
                "table": "condition_stats", "seed": seed, "condition": name, "keeps": keeps,
                "of": total, "keep_ci95": wilson(keeps, total),
                "recovered": len(failed[TUNED] - failed[name]),
                "newly_broken": len(failed[name] - failed[TUNED]),
                "sst2_share": round(row["sst2_correct"] / row["sst2_items"], 4),
                "arc_share": round(row["arc_correct"] / row["arc_items"], 4),
                "kl_from_base": row["kl_from_base"], "change_norm": row["change_norm"],
            })  # fmt: skip
    return out


def compare(failed: dict[str, set[str]], first: str, second: str) -> dict:
    """The exact McNemar test between two edits, as counts and a p-value.

    Args:
        failed: The poles that fail under each edit, from :func:`flips`.
        first: The first edit.
        second: The second edit.

    Returns:
        ``only_first_keeps``, ``only_second_keeps`` and ``p``.
    """
    only_first = len(failed[second] - failed[first])
    only_second = len(failed[first] - failed[second])
    return {"only_first_keeps": only_first, "only_second_keeps": only_second,
            "p": float(f"{mcnemar(only_first, only_second):.3g}")}  # fmt: skip


def paired(rows: list[dict]) -> list[dict]:
    """DG-Hard against every other edit, and every other edit against the fine-tune.

    Args:
        rows: The joined rows.
    """
    out = []
    for seed in seeds(rows):
        failed = flips(rows, seed)
        pairs = [(HARD, name) for name in failed if name != HARD]
        pairs += [(name, TUNED) for name in failed if name not in (HARD, TUNED)]
        out += [
            {"table": "paired", "seed": seed, "first": a, "second": b, **compare(failed, a, b)}
            for a, b in pairs
        ]
    return out


def steps(edits: dict[str, dict]) -> list[tuple[float, dict]]:
    """The measured WiSE-FT steps ``(alpha, summary)``, smallest first, with the fine-tune at 1.

    Args:
        edits: The summaries of one fine-tune, from :func:`summaries`.
    """
    out = [(float(n.removeprefix(STEP)), r) for n, r in edits.items() if n.startswith(STEP)]
    return sorted([*out, (1.0, edits[TUNED])], key=lambda step: step[0])


def at_kl(curve: list[tuple[float, dict]], kl: float, field: str) -> float | None:
    """The value of ``field`` on the WiSE-FT curve at the corpus KL ``kl``.

    The value is linear between the two measured steps around ``kl``.

    Args:
        curve: The steps, from :func:`steps`. Their KL rises with the step.
        kl: The corpus KL from the base model.
        field: The summary field to read, such as ``keeps``.

    Returns:
        The value, or None when ``kl`` is outside the measured steps.
    """
    for (_, low), (_, high) in zip(curve, curve[1:], strict=False):
        a, b = low["kl_from_base"], high["kl_from_base"]
        if a <= kl <= b:
            share = (kl - a) / (b - a) if b > a else 0.0
            return round(low[field] + share * (high[field] - low[field]), 2)
    return None


def matched(rows: list[dict]) -> list[dict]:
    """Each spectral edit against WiSE-FT at the same corpus KL and at the same accuracy.

    At the same KL, the row gives the interpolated WiSE-FT values. It also gives the test
    against the nearest measured step in KL. At the same accuracy, only
    steps that score at least as well on SST-2 count. The row gives the one that keeps the
    most poles.

    Args:
        rows: The joined rows.
    """
    out = []
    for seed in seeds(rows):
        edits, failed = summaries(rows, seed), flips(rows, seed)
        curve = steps(edits)
        for name, row in edits.items():
            if name == TUNED or name.startswith(STEP):
                continue
            kl = row["kl_from_base"]
            near = min(curve, key=lambda step: abs(step[1]["kl_from_base"] - kl))[1]
            good = [r for _, r in curve if r["sst2_correct"] >= row["sst2_correct"]]
            best = max(good, key=lambda r: r["keeps"]) if good else None
            out.append({
                "table": "matched", "seed": seed, "condition": name, "keeps": row["keeps"],
                "sst2_correct": row["sst2_correct"], "kl_from_base": kl,
                "wise_keeps_at_kl": at_kl(curve, kl, "keeps"),
                "wise_sst2_at_kl": at_kl(curve, kl, "sst2_correct"),
                "nearest_step": near["condition"], "nearest_kl": near["kl_from_base"],
                "nearest": compare(failed, name, near["condition"]),
                "accuracy_step": best and best["condition"],
                "accuracy": best and compare(failed, name, best["condition"]),
            })  # fmt: skip
    return out


def spectrum(rows: list[dict]) -> list[dict]:
    """The directions and the norm that each estimator keeps, summed over the matrices.

    Args:
        rows: The joined rows. Each ``matrix`` row has a ``seed``.
    """
    out = []
    for seed in seeds(rows):
        part = [r for r in rows if r["table"] == "matrix" and r["seed"] == seed]
        square = {k: sum(r[k] ** 2 for r in part) for k in ("norm", "norm_hard", "norm_shrinkage")}
        out.append({
            "table": "spectrum", "seed": seed, "matrices": len(part),
            "directions": sum(r["rank"] for r in part),
            "kept_hard": sum(r["kept_hard"] for r in part),
            "kept_shrinkage": sum(r["kept_shrinkage"] for r in part),
            "norm_share_hard": round((square["norm_hard"] / square["norm"]) ** 0.5, 4),
            "norm_share_shrinkage": round((square["norm_shrinkage"] / square["norm"]) ** 0.5, 4),
        })  # fmt: skip
    return out


def seed_pairs(rows: list[dict]) -> list[dict]:
    """The poles on which the fine-tunes of each two training seeds disagree.

    Args:
        rows: The joined rows.
    """
    failed = {seed: flips(rows, seed)[TUNED] for seed in seeds(rows)}
    return [
        {"table": "seed_pair", "seeds": [a, b], "differ": len(failed[a] ^ failed[b]),
         "both_fail": len(failed[a] & failed[b])}
        for a in failed for b in failed if a < b
    ]  # fmt: skip


def repeat_row(rows: list[dict], run: list[dict], name: str) -> dict:
    """One ``repeat`` row: another training run of a seed, beside the run in the study.

    Args:
        rows: The joined rows.
        run: The rows of the other run. They hold at least the ``fine_tune`` edit.
        name: The name of the other run.
    """
    seed = run[0]["seed"]
    main, other = flips(rows, seed)[TUNED], flips(run, seed)[TUNED]
    row = summaries(run, seed)[TUNED]
    return {
        "table": "repeat", "seed": seed, "run": name, "keeps": row["keeps"],
        "of": row["reproduced_on_base"], "differ": len(main ^ other),
        "only_main_keeps": len(other - main), "only_run_keeps": len(main - other),
        "p": float(f"{mcnemar(len(other - main), len(main - other)):.3g}"),
        "change_norm": row["change_norm"], "kl_from_base": row["kl_from_base"],
        "sst2_correct": row["sst2_correct"], "sst2_items": row["sst2_items"],
        "failed": sorted(other),
    }  # fmt: skip


def join(files: list[list[dict]]) -> list[dict]:
    """The rows of every results file in seed order, each with its training ``seed``.

    Args:
        files: The rows of each file. The first row of a file is its ``run`` row.

    Raises:
        ValueError: Two files have the same seed, or a file does not hold every edit.
    """
    files = sorted(files, key=lambda rows: rows[0]["seed"])
    found = [rows[0]["seed"] for rows in files]
    if len(set(found)) != len(found):
        raise ValueError(f"two files have the same seed: {found}")
    names = [{r["condition"] for r in rows if r["table"] == "summary"} for rows in files]
    if any(n != names[0] for n in names):
        raise ValueError("the files do not hold the same edits")
    return [{**row, "seed": rows[0]["seed"]} for rows in files for row in rows]


def read(path: Path) -> list[dict]:
    """The rows of one JSON Lines file.

    Args:
        path: The file.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@click.command()
@click.argument("files", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--repeat", multiple=True, type=click.Path(exists=True, path_type=Path),
              help="The results of another training run of a seed. Repeatable.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(files: tuple[Path, ...], repeat: tuple[Path, ...], out: Path) -> None:
    """Join the results files, add the derived tables, and print them.

    Args:
        files: The results file of each training seed.
        repeat: The results files of other runs, which hold the ``fine_tune`` edit.
        out: The joined results file.
    """
    rows = join([read(f) for f in files])
    added = condition_stats(rows) + paired(rows) + matched(rows) + spectrum(rows)
    added += seed_pairs(rows) + [repeat_row(rows, read(f), f.stem) for f in repeat]
    out.write_text("".join(json.dumps(row) + "\n" for row in rows + added), encoding="utf-8")
    for row in added:
        click.echo(json.dumps(row))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
