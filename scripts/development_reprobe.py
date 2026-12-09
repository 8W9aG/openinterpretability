"""The failures after step 16,000 on a second probe set (neuron-development, #5556).

Figure 3 of the paper shows 13 of Pythia-70m's explanations. Each holds at step 16,000 and
fails at a later checkpoint on its record's probes. A new draw of the same reviewer model
wrote a second probe set for each. ``scripts/neuron_development.py --probe-set`` measures it.
This script compares the two sets at each checkpoint from step 16,000 on. It prints the
paper's table and the counts::

    uv run python scripts/development_reprobe.py

The table is Table 4 of the paper.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from figures_development_savings import FROM, _label, savings, shortfall  # noqa: E402

PAPER = Path("papers/neuron-development")
NEAR = 2  # a failure this many probes short or fewer is near the gate (the paper).


def shortfalls(rows: list[dict]) -> dict[str, dict[int, int]]:
    """Each pole's shortfall at each step from :data:`FROM` on. It is 0 when the pole holds.

    Args:
        rows: Result rows of ``scripts/neuron_development.py``.

    Returns:
        ``{slug: {step: shortfall}}``.
    """
    out: dict[str, dict[int, int]] = {}
    for r in rows:
        if r["table"] == "pole" and r["step"] >= FROM:
            out.setdefault(r["slug"], {})[r["step"]] = shortfall(r["specificity"], r["sensitivity"])
    return out


def compare(first: list[dict], second: list[dict]) -> dict:
    """The 13 poles' failures on the first set, and what the second set gives at each.

    Args:
        first: The paper's result rows (the records' probes).
        second: The result rows on the second probe sets.

    Returns:
        ``poles``: one dict per pole of :func:`savings`, with ``first`` and ``second``,
        each ``{step: shortfall}``. ``failures``: each ``(slug, step, first, second)``
        where the first set fails after :data:`FROM`. ``counts``: see :func:`_counts`.
    """
    a, b = shortfalls(first), shortfalls(second)
    poles = [{"slug": p["slug"], "first": a[p["slug"]], "second": b[p["slug"]]}
             for p in savings(first) if p["slug"] in b]  # fmt: skip
    failures = [(p["slug"], st, s, p["second"][st]) for p in poles
                for st, s in p["first"].items() if s and st > FROM]  # fmt: skip
    return {"poles": poles, "failures": failures, "counts": _counts(poles)}


def _count(group: list[dict]) -> dict[str, int]:
    """The counts of :func:`_counts` for one group of poles, at the intermediate checkpoints.

    Args:
        group: Some of the ``poles`` of :func:`compare`.

    Returns:
        The counts with no prefix that :func:`_counts` describes.
    """
    cells = [(p["first"][st], p["second"][st]) for p in group for st in sorted(p["first"])[1:-1]]
    fails = [c for c in cells if c[0]]
    near = [c for c in fails if c[0] <= NEAR]
    passes = [c for c in cells if not c[0]]
    return {"poles": len(group), "failures": len(fails),
            "repeat": sum(s > 0 for _, s in fails), "near": len(near),
            "near_repeat": sum(s > 0 for _, s in near), "passes": len(passes),
            "flip": sum(s > 0 for _, s in passes)}  # fmt: skip


def _cell(shortfall: int) -> str:
    """One shortfall as a table cell: "holds" for 0, else the number.

    Args:
        shortfall: The test prompts by which the pole fell short of the nearer gate.

    Returns:
        The cell's text.
    """
    return "holds" if not shortfall else str(shortfall)


def _counts(poles: list[dict]) -> dict[str, int]:
    """How far the first set's results at the intermediate checkpoints repeat on the second.

    The first and the last checkpoint are left out: the first set holds at both by
    selection. Each count is given for all the poles (no prefix) and for the poles whose
    second set holds at the last checkpoint (prefix ``final_``). For those poles, a failure
    on the second set cannot come from an explanation that the second set rejects outright.

    Args:
        poles: The ``poles`` of :func:`compare`.

    Returns:
        ``poles``, ``failures`` on the first set, the failures that ``repeat`` on the second,
        the ``near`` failures (at most :data:`NEAR` short) and the near ones that repeat
        (``near_repeat``), the first set's ``passes`` and the passes that ``flip`` to a
        failure on the second set. Also ``second_fails_at_first``, the poles whose second
        set fails at the first checkpoint, and ``second_fails_at_final``, at the last.
    """
    held = [p for p in poles if not p["second"][max(p["second"])]]
    out = _count(poles) | {f"final_{k}": v for k, v in _count(held).items()}
    out["second_fails_at_first"] = sum(p["second"][min(p["second"])] > 0 for p in poles)
    out["second_fails_at_final"] = len(poles) - len(held)
    return out


def table(result: dict) -> str:
    """The paper's table: each pole's shortfall on the two sets, at each checkpoint.

    Args:
        result: The output of :func:`compare`.

    Returns:
        A Markdown table. Each cell is "first / second", and "holds" stands for 0.
    """
    steps = sorted(result["poles"][0]["first"])
    head = "| Pole | " + " | ".join(f"{st:,}" for st in steps) + " |"
    lines = [head, "| --- |" + " --- |" * len(steps)]
    for p in result["poles"]:
        cells = [f"{_cell(p['first'][st])} / {_cell(p['second'][st])}" for st in steps]
        lines.append(f"| {_label(p['slug'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _rows(path: Path) -> list[dict]:
    """The JSON rows of one results file.

    Args:
        path: A ``.jsonl`` file.

    Returns:
        One dict per line.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    """Print the table and the counts."""
    result = compare(_rows(PAPER / "results.jsonl"), _rows(PAPER / "results.reprobe.jsonl"))
    print(table(result))
    print(json.dumps(result["counts"], indent=1))


if __name__ == "__main__":
    main()
