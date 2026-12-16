"""Does the copy fix learn "the unit for this subject"? New pairs, and the fix on them (#13748).

The fixed copy-family patch (``2b3d2b4ce124``, #13742) was fitted on the facts of
``scripts/copy_family.py``. Phase 5 (a) of #5220 asks if it repairs the same relation on
facts that it never saw. This script makes those facts' prompts with the family's own
generator, and measures the patch on them.

``build`` takes the facts of ``scripts/subject_unit_pairs.py``, whose subjects are not in the
copy family. It puts each ordered pair of facts that holds a new fact into the 14 wordings of
``scripts/copy_family_wordings.py``. It keeps the prompts whose top token, in float32, is the
first fact's unit (a copy). It also writes each fact's second clause alone. Each row has a
**group**, from the pair's facts (``subject_unit_pairs.group``):

- ``new_first``: the first fact is new, and the second is a family fact.
- ``new_subject``: the second fact is new, and its unit is one of the family's units.
- ``new_unit``: the second fact's unit is not one of the family's units.
- ``single``: the second clause alone, such as "A tricycle has three", for every fact.

``transfer`` replays the patch and measures the share of right answers in each group. It does
this for the base model, the patch and :data:`NULL_SEEDS` matched random changes
(:func:`null_ops`).
A wrong copy, or a single clause that the base model gets wrong, is a **failure**. A right
copy, or a single clause that the base model gets right, is a **keep**.

    uv run python scripts/subject_unit.py build --out docs/analyses/subject-unit-pairs.jsonl
    uv run python scripts/subject_unit.py transfer --pairs docs/analyses/subject-unit-pairs.jsonl \\
        --out docs/analyses/subject-unit-transfer.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterable
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

import copy_family as cf  # noqa: E402
from subject_unit_pairs import GROUPS, NEW_FACTS, candidates, kind  # noqa: E402

PATCH = "2b3d2b4ce12440b5b7461f523eec02356657ea1f0d6a0d8424122b8a8de07769"  # main, #13742
NULL_SEEDS = 5
WIDEN_SEED, WIDEN_SHARE = 13748, 0.5  # the draw of the widened refit's new subjects
FAILURES = ("wrong_copy", "single_wrong")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval of ``k`` successes in ``n``.

    Args:
        k: Successes.
        n: Trials.
        z: The normal quantile.

    Examples:
        >>> wilson(0, 0)
        (0.0, 1.0)
        >>> [round(x, 3) for x in wilson(5, 10)]
        [0.237, 0.763]
    """
    if n == 0:
        return 0.0, 1.0
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def tally(rows: Iterable[dict], answers: Iterable[str], arm: str,
          units: frozenset[str] = frozenset()) -> list[dict]:  # fmt: skip
    """The share of right answers of one arm, by group and by failure or keep.

    Args:
        rows: The kept rows, with ``group`` and ``kind``.
        answers: The arm's top token on each row, in the same order.
        arm: The arm's name.
        units: The copy family's units, such as `` legs``.

    Returns:
        One summary row per group and side, with ``n``, ``right``, ``share`` and the interval.
        ``family_unit`` counts the wrong answers that are a family unit and not the copied
        one: a fix that writes a unit it was fitted on, in place of the right one.

    Examples:
        >>> rows = [{"group": "single", "kind": "single_wrong", "right": " a"},
        ...         {"group": "single", "kind": "single_wrong", "right": " a"},
        ...         {"group": "single", "kind": "single_right", "right": " a"}]
        >>> out = tally(rows, [" a", " b", " a"], "x", frozenset({" b"}))
        >>> [(t["side"], t["n"], t["right"], t["family_unit"]) for t in out]
        [('failure', 2, 1, 1), ('keep', 1, 1, 0)]
    """
    counts: dict[tuple[str, str], list[int]] = {}
    for row, answer in zip(rows, answers, strict=True):
        side = "failure" if row["kind"] in FAILURES else "keep"
        c = counts.setdefault((row["group"], side), [0, 0, 0])
        c[0] += 1
        c[1] += answer == row["right"]
        c[2] += answer in units and answer not in (row["right"], row.get("copied"))
    out = []
    for (g, side), (n, k, fam) in sorted(counts.items(), key=lambda kv: (GROUPS.index(kv[0][0]),
                                                                     kv[0][1])):  # fmt: skip
        lo, hi = wilson(k, n)
        out.append({"table": "tally", "arm": arm, "group": g, "side": side, "n": n, "right": k,
                    "share": round(k / n, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                    "family_unit": fam})  # fmt: skip
    return out


def null_ops(ops: list, seed: int) -> list:
    """The patch's ops with each low-rank factor pair replaced by random ones (the null).

    Each replacement has the same shapes, so the same rank and the same rows and columns, and
    the same Frobenius norm of ``B @ A``. So it is a change of the same size, at the same
    sites, in a random direction.

    Args:
        ops: The replayed ``(ref, op)`` pairs of the patch. Each op must be ``lowrank_add``.
        seed: The seed of the random factors.

    Returns:
        The null's ``(ref, op)`` pairs, with inline tensors.

    Raises:
        ValueError: An op is not ``lowrank_add``.
    """
    import torch

    from openinterpretability.patches import tensors

    gen = torch.Generator().manual_seed(seed)
    out = []
    for ref, op in ops:
        if op.type != "lowrank_add":
            raise ValueError(f"the null needs lowrank_add ops, not {op.type}")
        a, b = tensors.load(op.params["A"]), tensors.load(op.params["B"])
        ra, rb = torch.randn(a.shape, generator=gen), torch.randn(b.shape, generator=gen)
        s = math.sqrt(float((b @ a).norm()) / float((rb @ ra).norm()))
        ra, rb = ra * s, rb * s
        params = {**op.params, "A": ra.tolist(), "B": rb.tolist()}
        out.append((ref, op.model_copy(update={"params": params})))
    return out


def train_subjects(rows: list[dict], seed: int = WIDEN_SEED,
                   share: float = WIDEN_SHARE) -> set[str]:  # fmt: skip
    """The new subjects with a family unit that the widened refit trains on.

    Only ``new_subject`` facts can be fitted: a ``new_unit`` fact stays unseen, so that the
    refit is tested on units it never wrote.

    Args:
        rows: The kept rows of the pairs file.
        seed: The seed of the draw.
        share: The share of the subjects that is drawn.

    Returns:
        The drawn subjects.

    Examples:
        >>> rows = [{"group": "new_subject", "second": s} for s in "abcd"]
        >>> rows += [{"group": "new_unit", "second": "e"}]
        >>> sorted(train_subjects(rows, seed=1))
        ['b', 'c']
    """
    import random

    subjects = sorted({r["second"] for r in rows if r["group"] == "new_subject"})
    return set(random.Random(seed).sample(subjects, round(len(subjects) * share)))


def widened(family: list[dict], wordings: list[dict], rows: list[dict],
            subjects: set[str]) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """The family and wordings files of the widened refit.

    The family gains the original wording's wrong copies whose second subject is drawn, as
    ``train``. The wordings gain those pairs' wrong copies in every wording. The family's
    own rows are unchanged, so the refit fits all that the patch fitted, and more.

    Args:
        family: The copy family's rows, its metadata first.
        wordings: The copy family's wordings rows, its metadata first.
        rows: The kept rows of the pairs file.
        subjects: The drawn subjects (:func:`train_subjects`).

    Returns:
        The two files' rows.

    Examples:
        >>> rows = [{"group": "new_subject", "second": "stool", "kind": "wrong_copy",
        ...          "wording": w, "prompt": w, "first": "ant", "copied": " legs",
        ...          "right": " legs"} for w in ("original", "but")]
        >>> f, w = widened([{"table": "metadata"}], [{"table": "metadata"}], rows, {"stool"})
        >>> [r.get("split") for r in f], [r.get("wording") for r in w]
        ([None, 'train'], [None, 'original', 'but'])
    """
    fit = [r for r in rows if r["kind"] == "wrong_copy" and r["second"] in subjects]
    keys = ("prompt", "first", "second", "copied", "right", "kind")
    family_rows = [{"table": "prompt", **{k: r[k] for k in keys}, "split": "train",
                    "issue": 13748} for r in fit if r["wording"] == "original"]  # fmt: skip
    wording_rows = [{"table": "wording", "wording": r["wording"], **{k: r[k] for k in keys}}
                    for r in fit]  # fmt: skip
    return family + family_rows, wordings + wording_rows


def paper_rows(tallies: list[dict]) -> list[dict]:
    """The paper's ``transfer`` rows: each arm's tally, with the nulls pooled into one row.

    The null's row has the nulls' mean share, and their least and greatest share as its
    range, in place of an interval.

    Args:
        tallies: The tally rows of ``transfer``.

    Returns:
        One row per arm, group and side.

    Examples:
        >>> t = [{"arm": a, "group": "single", "side": "failure", "n": 4, "right": k,
        ...       "share": k / 4, "lo": 0.0, "hi": 1.0}
        ...      for a, k in [("patch", 3), ("null-0", 0), ("null-1", 1)]]
        >>> [(r["arm"], r["share"], r["lo"], r["hi"]) for r in paper_rows(t)]
        [('patch', 0.75, 0.0, 1.0), ('null', 0.125, 0.0, 0.25)]
    """
    out, nulls = [], {}
    for t in tallies:
        if t["arm"].startswith("null-"):
            nulls.setdefault((t["group"], t["side"]), []).append(t)
        elif t["arm"] != "base":
            out.append({**t, "table": "transfer"})
    for (g, side), ts in nulls.items():
        shares = [t["share"] for t in ts]
        out.append({"table": "transfer", "arm": "null", "group": g, "side": side,
                    "n": ts[0]["n"], "seeds": len(ts),
                    "share": round(sum(shares) / len(shares), 4),
                    "lo": min(shares), "hi": max(shares)})  # fmt: skip
    return out


def read_rows(path: Path, table: str) -> list[dict]:
    """The rows of one table of a JSONL file.

    Args:
        path: The file.
        table: The value of the rows' ``table`` key.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r.get("table") == table]


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` as JSONL to ``path``.

    Args:
        path: The file.
        rows: The rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@click.group()
def cli() -> None:
    """Make new subject–unit prompts, and measure the copy fix on them (#13748)."""


@cli.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
def build(out: Path, device: str) -> None:  # pragma: no cover
    """Run the base model on every candidate, and keep the copies and every single clause.

    Args:
        out: The pairs file.
        device: The model's device.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.family import top_tokens

    runner = _load_runner(cf.MODEL, device, "float32")
    cands = candidates(runner.tokenizer)
    tops = top_tokens(runner.model, runner.tokenizer, [c["prompt"] for c in cands])
    rows = []
    for c, t in zip(cands, tops, strict=True):
        k = kind(c, runner.tokenizer.decode([t]))
        if k is not None:
            rows.append({"table": "prompt", **c, "kind": k})
    counts: dict[str, int] = {}
    for r in rows:
        counts[f"{r['group']}/{r['kind']}"] = counts.get(f"{r['group']}/{r['kind']}", 0) + 1
    meta = {"table": "metadata", "issue": 13748, "model": cf.MODEL, "dtype": "float32",
            "new_facts": NEW_FACTS, "candidates": len(cands),
            "counts": dict(sorted(counts.items()))}  # fmt: skip
    write_rows(out, [meta, *rows])
    click.echo(f"{json.dumps(meta['counts'])} → {out}")


@cli.command()
@click.option("--pairs", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)  # fmt: skip
@click.option("--family", default=Path("docs/analyses/copy-family.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option(
    "--wordings",
    default=Path("docs/analyses/copy-family-wordings.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
def widen(pairs: Path, family: Path, wordings: Path, out: Path) -> None:  # pragma: no cover
    """Write the widened refit's family and wordings files to the folder OUT.

    Args:
        pairs: The pairs file of ``build``.
        family: The copy family.
        wordings: The copy family's wordings.
        out: The folder of the two new files.
    """
    rows = read_rows(pairs, "prompt")
    subjects = train_subjects(rows)
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]  # noqa: E731
    f, w = widened(read(family), read(wordings), rows, subjects)
    write_rows(out / "family.jsonl", f)
    write_rows(out / "wordings.jsonl", w)
    click.echo(f"{len(f) - len(read(family))} train prompts, subjects {sorted(subjects)} → {out}")


@cli.command()
@click.option("--pairs", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--patch", "patch_id", default=PATCH, show_default=True)
@click.option("--draft", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Measure this draft patch too, as the arm 'refit'.")  # fmt: skip
@click.option("--wiki-dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--device", default="cpu", show_default=True)
def transfer(pairs: Path, out: Path, patch_id: str, draft: Path | None, wiki_dir: Path,
             device: str) -> None:  # pragma: no cover  # fmt: skip
    """Measure the base model, the patch and its matched nulls on every kept prompt.

    Args:
        pairs: The pairs file of ``build``.
        out: The tallies file.
        patch_id: The fixed patch.
        draft: A draft patch to measure too, such as the widened refit. Then the rows of
            the subjects that it fitted are left out for every arm.
        wiki_dir: The registry that holds the patch.
        device: The model's device.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.fix.family import top_tokens
    from openinterpretability.fix.measures import draft_ops
    from openinterpretability.patches.apply import applied
    from openinterpretability.patches.history import replay
    from openinterpretability.patches.store import PatchStore

    runner = _load_runner(cf.MODEL, device, "float32")
    rows = read_rows(pairs, "prompt")
    fitted = train_subjects(rows) if draft is not None else set()
    rows = [r for r in rows if r["second"] not in fitted]  # every arm, on the refit's unseen
    prompts = [r["prompt"] for r in rows]
    ops = replay(patch_id, PatchStore(wiki_dir, f"{cf.MODEL}@main").get)
    arms = [("base", []), ("patch", ops)]
    arms += [(f"null-{s}", null_ops(ops, s)) for s in range(NULL_SEEDS)]
    if draft is not None:
        arms.append(("refit", draft_ops(draft)))
    tallies = []
    for name, arm_ops in arms:
        with applied(runner.model, arm_ops):
            answers = [runner.tokenizer.decode([t])
                       for t in top_tokens(runner.model, runner.tokenizer, prompts)]  # fmt: skip
        tallies += tally(rows, answers, name, frozenset(f" {f[2]}" for f in cf.facts()))
        click.echo(f"{name}: " + ", ".join(f"{t['group']}/{t['side']} {t['share']:.3f}"
                                          for t in tallies if t["arm"] == name))  # fmt: skip
    meta = {"table": "metadata", "issue": 13748, "patch": patch_id, "pairs": str(pairs),
            "null_seeds": NULL_SEEDS, "draft": str(draft) if draft else None,
            "dropped_subjects": sorted(fitted)}  # fmt: skip
    write_rows(out, [meta, *tallies])


@cli.command()
@click.option("--tallies", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True)  # fmt: skip
@click.option(
    "--results",
    default=Path("papers/explanation-guided-fixes/results.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def results(tallies: Path, results: Path) -> None:  # pragma: no cover
    """Replace the paper's ``transfer`` rows with those of the tallies file.

    Args:
        tallies: The tallies file of ``transfer``.
        results: The paper's results file.
    """
    kept = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in kept if r.get("table") != "transfer"]
    write_rows(results, kept + paper_rows(read_rows(tallies, "tally")))
    click.echo(f"transfer rows → {results}")


if __name__ == "__main__":
    cli()
