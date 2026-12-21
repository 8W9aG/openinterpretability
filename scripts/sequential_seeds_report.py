"""The comparisons between the cells of ``scripts/sequential_seeds.py`` (#6367).

The script joins the cells into one file, ``papers/sequential-tuning/seeds.jsonl``. It adds the
comparison rows, from the stored keeps only, so it needs no model. A pole counts when it keeps
on the unchanged base model now. Some records changed after the paper's first run
(``results.jsonl``), so their poles read differently now on that model. A comparison with the
first run leaves those poles out.

    uv run python scripts/sequential_seeds_report.py --cells /tmp/cells
    uv run python scripts/sequential_seeds_report.py   # the comparison rows again, no cells
"""

from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sequential_tuning import _p, binomial_p  # noqa: E402

PAPER = Path("papers/sequential-tuning")
STORED = ("poles", "run")  # the tables that the cells give; the others are made from them
FIRST = "paper"  # the seed's name for the paper's first run
# A run's key: (arm, model, seed, stage, task).
Key = tuple[str, str, int | str, int, str | None]


def overlap_p(a: int, b: int, both: int, n: int) -> float:
    """The chance of ``both`` or more shared items in random sets of ``a`` and ``b`` of ``n``.

    Args:
        a: The first set's size.
        b: The second set's size.
        both: The items in both sets.
        n: The items in all.

    Returns:
        The upper tail of the hypergeometric distribution.

    Examples:
        >>> overlap_p(1, 1, 1, 4)
        0.25
        >>> overlap_p(3, 2, 0, 9)
        1.0
    """
    ways = sum(math.comb(b, k) * math.comb(n - b, a - k) for k in range(both, min(a, b) + 1))
    return ways / math.comb(n, a)


def outcomes(rows: list[dict]) -> dict[Key, dict[str, bool]]:
    """Whether each pole keeps, for each run row.

    Args:
        rows: The cells' rows, with their ``poles`` row.

    Returns:
        ``{(arm, model, seed, stage, task): {slug: keeps}}``.
    """
    slugs = next(r["slugs"] for r in rows if r["table"] == "poles")
    return {(r["arm"], r["model"], r["seed"], r["stage"], r["task"]):
            {s: k == "1" for s, k in zip(slugs, r["keeps"], strict=True)}
            for r in rows if r["table"] == "run"}  # fmt: skip


def first_run(results: list[dict]) -> dict[Key, dict[str, bool]]:
    """The keeps of the paper's first run, with the seed :data:`FIRST`.

    Args:
        results: The rows of the paper's ``results.jsonl``.

    Returns:
        The same form as :func:`outcomes`. The stages are those of the ``forward`` arm.
    """
    tasks = {(r["arm"], r["stage"]): r["task"] for r in results if r["table"] == "stage"}
    out: dict[Key, dict[str, bool]] = {}
    for r in results:
        if r["table"] == "pole":
            arm = "forward" if r["stage"] else "start"
            key = (arm, r["arm"], FIRST, r["stage"], tasks[(r["arm"], r["stage"])])
            out.setdefault(key, {})[r["slug"]] = r["keeps"]
    return out


def unchanged(rows: list[dict], results: list[dict]) -> set[str]:
    """The slugs whose two gates read the same on the unchanged base model as in the first run.

    Args:
        rows: The cells' rows.
        results: The rows of the paper's ``results.jsonl``.
    """
    slugs = next(r["slugs"] for r in rows if r["table"] == "poles")
    now = next(r for r in rows if (r["table"], r.get("arm"), r.get("model"))
               == ("run", "start", "base"))  # fmt: skip
    then = {r["slug"]: (round(r["specificity"], 3), round(r["sensitivity"], 3)) for r in results
            if r["table"] == "pole" and (r["arm"], r["stage"]) == ("base", 0)}  # fmt: skip
    gates = zip(slugs, now["specificity"], now["sensitivity"], strict=True)
    return {s for s, spec, sens in gates if then[s] == (spec, sens)}


def paired(kind: str, a: Key, b: Key, kept: dict, among: set[str]) -> dict:
    """The paired comparison of two runs over the poles ``among``.

    Args:
        kind: What the comparison is for.
        a: The first run's key.
        b: The second run's key.
        kept: Each run's keeps, from :func:`outcomes`.
        among: The slugs to compare.

    Returns:
        A ``pair`` row: the poles that keep in one run only with an exact McNemar p, and the
        poles that fail in both against the number expected of independent failures.
    """
    one, two, n = kept[a], kept[b], len(among)
    a_fail = {s for s in among if not one[s]}
    b_fail = {s for s in among if not two[s]}
    both = len(a_fail & b_fail)
    a_only, b_only = len(b_fail) - both, len(a_fail) - both  # keeps in a only, in b only
    return {"table": "pair", "kind": kind, "a": list(a), "b": list(b), "poles": n,
            "a_keeps": n - len(a_fail), "b_keeps": n - len(b_fail),
            "a_only": a_only, "b_only": b_only, "differ": a_only + b_only,
            "p": _p(binomial_p(a_only, a_only + b_only)), "both_fail": both,
            "expected_both": round(len(a_fail) * len(b_fail) / n, 2),
            "p_overlap": _p(overlap_p(len(a_fail), len(b_fail), both, n))}  # fmt: skip


def seed_pairs(kept: dict, every: set[str], same: set[str]) -> list[dict]:
    """Each pair of runs that differ in their seed only.

    Args:
        kept: Each run's keeps, with those of :func:`first_run`.
        every: The poles that count.
        same: Those of them that read the same as in the paper's first run.

    Returns:
        ``pair`` rows. The kind is ``seed``, or ``again`` for the first run and its repeat with
        the same seed. The first run used another attention kernel (#8777), so it has no other
        pair.
    """
    out = []
    for a, b in combinations(kept, 2):
        if (a[0], a[1], *a[3:]) != (b[0], b[1], *b[3:]) or a[0] == "start":
            continue
        if FIRST not in (a[2], b[2]):
            out.append(paired("seed", a, b, kept, every))
        elif 0 in (a[2], b[2]):
            out.append(paired("again", a, b, kept, same))
    return out


def returns(kept: dict, every: set[str]) -> list[dict]:
    """How often a failure passes at the next stage, and in another seed at the same stage.

    Args:
        kept: Each run's keeps, from the cells only.
        every: The poles that count.

    Returns:
        One ``return`` row for each forward stage that has a later stage. ``next`` counts the
        failures that keep at the next stage. ``other`` counts the pairs of a failure and
        another seed in which the pole keeps at the same stage, of ``other_of`` pairs. A
        ``next`` share no higher than the ``other`` share needs no recovery to explain it.
    """
    out = []
    for key, now in kept.items():
        arm, model, seed, stage, task = key
        after = next((k for k in kept if k[:4] == (arm, model, seed, stage + 1)
                      and not str(k[4]).startswith("again")), None)  # fmt: skip
        if arm != "forward" or after is None:
            continue
        others = [k for k in kept if (k[0], k[1], *k[3:]) == (arm, model, stage, task)
                  and k[2] != seed]  # fmt: skip
        failed = {s for s in every if not now[s]}
        out.append({"table": "return", "model": model, "seed": seed, "stage": stage, "task": task,
                    "failed": len(failed), "next": sum(kept[after][s] for s in failed),
                    "other": sum(kept[k][s] for k in others for s in failed),
                    "other_of": len(failed) * len(others)})  # fmt: skip
    return out


def controls(kept: dict, every: set[str]) -> list[dict]:
    """The comparisons of one stage, one order or one recovery with its control.

    Args:
        kept: Each run's keeps, from the cells only.
        every: The poles that count.

    Returns:
        ``pair`` rows, each within one seed and, but for ``model``, one model.

        - ``text`` and ``bare`` compare a stage with SST-2's first stage.
        - ``tune`` compares a first stage on the base model with the instruct model before any
          stage.
        - ``order`` compares the last stages of the two orders.
        - ``recovery`` compares the two recoveries, over the poles that failed at the first
          stage and at the last one. ``recovery_all`` does so over every pole.
        - ``after`` compares the last stage with each recovery from it.
        - ``model`` compares a run on the base model with the same run on the instruct model.
    """
    tuned: Key = ("start", "instruct", 0, 0, None)
    out = []
    for key in kept:
        arm, model, seed, stage, task = key
        sst2: Key = ("forward", model, seed, 1, "sst2")
        if arm in ("text", "bare") and sst2 in kept:
            out.append(paired(arm, sst2, key, kept, every))
        if stage == 1 and model == "base" and tuned in kept:
            out.append(paired("tune", key, tuned, kept, every))
        # Both orders end on the same three tasks, so only their last stages compare.
        other: Key = ("reverse", model, seed, 3, "sst2")
        if (arm, stage) == ("forward", 3) and other in kept:
            out.append(paired("order", key, other, kept, every))
        twin: Key = (arm, "instruct", seed, stage, task)
        if model == "base" and twin in kept:
            out.append(paired("model", key, twin, kept, every))
        last: Key = (arm, model, seed, 3, "gsm8k")
        if stage == 4:
            out.append(paired("after", last, key, kept, every))
        # One recovery row stands for both half stages, so the SST-2 one finds its control.
        if task == "again":
            text: Key = (*key[:4], "again_text")
            lost = {s for s in every if not kept[sst2][s] and not kept[last][s]}
            out.append(paired("recovery", key, text, kept, lost))
            out.append(paired("recovery_all", key, text, kept, every))
    return out


def spread(kept: dict, every: set[str]) -> list[dict]:
    """The keeps of each stage over its seeds, and the poles that fail in all or some of them.

    Args:
        kept: Each run's keeps, from the cells only.
        every: The poles that count.

    Returns:
        One ``spread`` row for each arm, model and stage.
    """
    stages: dict[tuple, list[dict[str, bool]]] = {}
    for (arm, model, _, stage, task), keeps in kept.items():
        stages.setdefault((arm, model, stage, task), []).append(keeps)
    out = []
    for (arm, model, stage, task), runs in stages.items():
        fails = [sum(not run[s] for run in runs) for s in every]
        out.append({"table": "spread", "arm": arm, "model": model, "stage": stage, "task": task,
                    "seeds": len(runs), "poles": len(every),
                    "keeps": [sum(run[s] for s in every) for run in runs],
                    "fail_all": sum(f == len(runs) for f in fails),
                    "fail_any": sum(f > 0 for f in fails)})  # fmt: skip
    return out


def report(rows: list[dict], results: list[dict]) -> list[dict]:
    """The cells' rows, with the comparison rows made again from them.

    Args:
        rows: The cells' rows, with any older comparison rows.
        results: The rows of the paper's ``results.jsonl``.

    Returns:
        A ``summary`` row, the comparison rows, then the cells' rows.
    """
    stored = [r for r in rows if r["table"] in STORED]
    cells = outcomes(stored)
    start = cells[("start", "base", 0, 0, None)]
    every = {s for s, keeps in start.items() if keeps}
    same = every & unchanged(stored, results)
    both = {**cells, **first_run(results)}
    head = {"table": "summary", "poles": len(start), "reproduced": len(every),
            "unchanged": len(same)}  # fmt: skip
    return [head, *spread(cells, every), *seed_pairs(both, every, same),
            *returns(cells, every), *controls(cells, every), *stored]  # fmt: skip


def read_rows(path: Path) -> list[dict]:
    """The rows of a JSON Lines file.

    Args:
        path: The file.
    """
    return [json.loads(line) for line in path.read_text().splitlines()]


@click.command()
@click.option("--cells", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="The folder of the cells. Without it, --out's own cells are read.")  # fmt: skip
@click.option("--results", default=PAPER / "results.jsonl", show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--out", default=PAPER / "seeds.jsonl", show_default=True,
              type=click.Path(dir_okay=False, path_type=Path))  # fmt: skip
def main(cells: Path | None, results: Path, out: Path) -> None:
    """Write the cells' rows and the comparisons between them.

    Args:
        cells: The folder of the cells' files.
        results: The results of the paper's first run.
        out: The JSON Lines file to write.
    """
    if cells is None:
        rows = read_rows(out)
    else:
        rows = [r for path in (cells / "poles.json", *sorted(cells.glob("*.jsonl")))
                for r in read_rows(path)]  # fmt: skip
    done = report(rows, read_rows(results))
    out.write_text("".join(json.dumps(r) + "\n" for r in done))
    click.echo(json.dumps(done[0]))


if __name__ == "__main__":
    main()
