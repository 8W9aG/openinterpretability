"""Which units carry an answer before and after a fix (#5240, #13533).

A fix record holds a seeded sample of its train prompts. ``open-interpretability fix
explain`` gives each one the top units of its answer on the patched model. Each prompt also
links the explanation record of the base model's answer. For each attention head, this
script counts the prompts that have it among their top units on each side. It marks the
heads that the patch edits. It writes the ``fixed_answer`` rows of the paper's results.

The two sides explain different answers: the wrong copy on the base model, and the right
unit on the patched model.

    uv run python scripts/fixed_answers.py RECORD
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import click
from subject_unit import write_rows

TOP = 5  # the units per prompt that the fix record keeps (``fix.measures.PATCHED_UNITS``)
TABLE = "fixed_answer"
PAPER = Path("papers/explanation-guided-fixes/results.jsonl")


def edited_heads(ops: list[tuple[int, list[float]]], d_head: int) -> set[str]:
    """The heads whose output a low-rank change of ``W_O`` edits, as ``L<layer>/H<head>``.

    Args:
        ops: The layer of each change, with its input factor ``A`` as a flat list.
        d_head: The width of one head.

    Returns:
        The heads whose part of ``A`` is not zero.

    Examples:
        >>> sorted(edited_heads([(2, [0.0, 0.0, 1.0, 0.0]), (0, [3.0, 0.0, 0.0, 0.0])], 2))
        ['L0/H0', 'L2/H1']
    """
    return {f"L{layer}/H{i // d_head}" for layer, a in ops for i, v in enumerate(a) if v}


def rows(sample: list[dict], edited: set[str]) -> list[dict]:
    """The paper's rows: one for each head that is a top unit, and a summary.

    Args:
        sample: One dict per prompt, with its top units ``before`` and ``after`` the fix, and
            the coverages ``coverage`` and ``patched_coverage``.
        edited: The heads that the patch edits.

    Returns:
        The head rows, most prompts after the fix first, and then the summary row.

    Examples:
        >>> one = {"before": ["L1/H0", "L3/H4"], "after": ["L2/H4", "L1/H0"],
        ...        "coverage": 0.9, "patched_coverage": 0.85}
        >>> out = rows([one], {"L2/H4"})
        >>> [(r["unit"], r["before"], r["after"], r["edited"]) for r in out[:-1]]
        [('L1/H0', 1, 1, False), ('L2/H4', 0, 1, True), ('L3/H4', 1, 0, False)]
        >>> out[-1]["edited_share_before"], out[-1]["edited_share_after"], out[-1]["shared"]
        (0.0, 0.5, 1)
    """
    count = {side: Counter(u for s in sample for u in s[side]) for side in ("before", "after")}
    heads = sorted({u for c in count.values() for u in c if "/H" in u},
                   key=lambda u: (-count["after"][u], u))  # fmt: skip
    out = [{"table": TABLE, "unit": u, "before": count["before"][u], "after": count["after"][u],
            "edited": u in edited} for u in heads]  # fmt: skip
    share = {side: round(sum(n for u, n in c.items() if u in edited) / c.total(), 4)
             for side, c in count.items()}  # fmt: skip
    patched = [s["patched_coverage"] for s in sample]
    out.append({
        "table": TABLE, "unit": "summary", "prompts": len(sample), "edited_heads": len(edited),
        "edited_share_before": share["before"], "edited_share_after": share["after"],
        "shared": statistics.mean(len(set(s["before"]) & set(s["after"])) for s in sample),
        "coverage_before": round(statistics.mean(s["coverage"] for s in sample), 4),
        "coverage_after": round(statistics.mean(patched), 4),
        "coverage_after_min": round(min(patched), 4),
    })  # fmt: skip
    return out


def read_sample(record: dict, wiki_dir: Path) -> list[dict]:
    """The fix record's sampled prompts, each with its top units on both models.

    Args:
        record: The fix record, read from JSON.
        wiki_dir: The registry that holds the base model's explanation records.

    Returns:
        One dict per sampled prompt, as :func:`rows` reads it.

    Raises:
        ValueError: A linked explanation does not explain the base model's answer.
    """
    root = wiki_dir / "explanations" / record["problem"]["model_name"].replace("/", "--")
    out = []
    for e in record["evidence"]:
        if e.get("patched_coverage") is None:
            continue
        found = json.loads((root / f"{e['explanation']}.json").read_text(encoding="utf-8"))
        if (found["prompt"], found["answer"]) != (e["prompt"], e["before"]):
            raise ValueError(f"{e['explanation']} does not explain {e['prompt']!r}")
        units = sorted(found["units"], key=lambda u: -abs(u["attribution"]))
        kept = {k: e[k] for k in ("coverage", "patched_coverage")}
        before = [u["unit"] for u in units[:TOP]]
        out.append({"before": before, "after": e["patched_units"], **kept})
    return out


@click.command()
@click.argument("record", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--wiki-dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--results", default=PAPER, type=click.Path(path_type=Path))
@click.option("--d-head", default=64, show_default=True, help="The width of one head.")
def main(record: Path, wiki_dir: Path, results: Path, d_head: int) -> None:  # pragma: no cover
    """Replace the paper's ``fixed_answer`` rows with those of the fix RECORD.

    Args:
        record: The fix record's file.
        wiki_dir: The registry.
        results: The paper's results file.
        d_head: The width of one head.
    """
    from openinterpretability.patches.history import replay
    from openinterpretability.patches.session import resolve
    from openinterpretability.patches.tensors import load

    fix = json.loads(record.read_text(encoding="utf-8"))
    target = resolve(fix["chosen"]["patch_id"], wiki_dir, fix["problem"]["model_name"])
    ops = [(int(op.targets[0].split(".")[1]), load(op.params["A"]).flatten().tolist())
           for _, op in replay(target.patch.id, target.lookup)
           if op.targets[0].endswith("attn.W_O")]  # fmt: skip
    new = rows(read_sample(fix, wiki_dir), edited_heads(ops, d_head))
    kept = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
    write_rows(results, [r for r in kept if r.get("table") != TABLE] + new)
    click.echo(f"{len(new)} {TABLE} rows → {results}")


if __name__ == "__main__":
    main()
