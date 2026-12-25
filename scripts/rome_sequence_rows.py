"""The rows of scripts/rome_sequence.py: read, written again and resumed (#6987).

A run writes its results file again after each checkpoint, through a temporary file. A
stopped run reads the file back and skips the checkpoints that it holds.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def written(editor: str, u: torch.Tensor, key: torch.Tensor) -> float:
    """The share of the residual r = v* − Wk* − b that an edit writes at its key k*.

    A ROME edit writes all of r by construction, since Λ = r / (uᵀk*). An AlphaEdit
    update is r uᵀ, so it writes the share uᵀk*.

    Args:
        editor: ``rome`` or ``alphaedit``.
        u: The edit's input direction.
        key: The edit's key k*.

    Returns:
        The share, rounded to 6 places.

    Examples:
        >>> written("rome", torch.tensor([2.0, 0.0]), torch.tensor([3.0, 1.0]))
        1.0
        >>> written("alphaedit", torch.tensor([0.25, 0.0]), torch.tensor([3.0, 1.0]))
        0.75
    """
    return 1.0 if editor == "rome" else round(float(u @ key), 6)


def read_rows(path: Path) -> list[dict]:
    """The rows already in ``path``, or none when it does not exist.

    Args:
        path: A results file of this script.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def done_checkpoints(rows: list[dict]) -> set[tuple[str, int]]:
    """The ``(condition, edits)`` of each checkpoint row, which a resumed run skips.

    Args:
        rows: The rows already written.

    Examples:
        >>> done_checkpoints([{"table": "checkpoint", "condition": "rome", "edits": 3},
        ...                   {"table": "pole", "condition": "rome", "edits": 4}])
        {('rome', 3)}
    """
    return {(r["condition"], r["edits"]) for r in rows if r["table"] == "checkpoint"}


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` to ``path`` through a temporary file, so a stop never leaves half a file.

    Args:
        path: The results file.
        rows: Every row of the run so far.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def fact_rows(facts: list, edits: list, editor: str) -> list[dict]:
    """A ``fact`` row for each edit: its city, its new country, its norm and its write.

    Args:
        facts: The facts of the sequence.
        edits: Their edits, as ``rome_sequence.fit_edits`` returns them.
        editor: ``rome`` or ``alphaedit``.
    """
    return [{"table": "fact", "index": i, "subject": f[0], "object": f[2].strip(),
             "edit_norm": round(float(lam.norm() * u.norm()), 6),
             "written": written(editor, u, key)}
            for i, (f, (lam, u, key)) in enumerate(zip(facts, edits, strict=True))]  # fmt: skip
