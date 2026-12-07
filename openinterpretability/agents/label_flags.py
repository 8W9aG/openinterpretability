"""Jev's flags on the reviewer's probe labels, for the token check (issue #9222).

Jev reads the hypothesis and each probe's text, and gives the probability that the
hypothesis predicts the unit fires. It reads no activation, so the reviewer stays
isolated. A probe is flagged when that reading disagrees with the reviewer's label. The
token check shows flagged probes in full, and most others in a short form. The reviewer
decides every label. The flags never enter a gate, a verdict or a record.

The flags of a round are kept in ``<name>.flags.json`` next to the probes. The next round,
or the review, then counts the probes that the reviewer changed. It also counts how many
of them were flagged.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from openinterpretability.agents import jev
from openinterpretability.core.exceptions import AgentError

FLAGS_SUFFIX = ".flags.json"


def flags_path(probes_file: Path) -> Path:
    """Return the flags file of ``probes_file``.

    Args:
        probes_file: The reviewer's probes, ``<name>.probes.json``.

    Returns:
        ``<name>.flags.json`` in the same folder.

    >>> flags_path(Path("ex/review.probes.json")).as_posix()
    'ex/review.flags.json'
    """
    stem = probes_file.name.removesuffix(".json").removesuffix(".probes")
    return probes_file.with_name(stem + FLAGS_SUFFIX)


def disagree(probes: Sequence[Any], probs: Sequence[float], threshold: float) -> list[bool]:
    """Return, for each probe, True when Jev's reading disagrees with its label.

    Args:
        probes: The probes, each with ``expected_active``.
        probs: Jev's probability for each probe, in the same order.
        threshold: The probability at and above which Jev reads "active".

    Returns:
        One flag for each probe.

    >>> from types import SimpleNamespace as NS
    >>> disagree([NS(expected_active=True), NS(expected_active=False)], [0.2, 0.2], 0.5)
    [True, False]
    """
    return [(probs[i] >= threshold) != probe.expected_active for i, probe in enumerate(probes)]


def changed(snapshot: Sequence[dict[str, Any]], probes: Sequence[Any]) -> list[bool]:
    """Return, for each probe in ``snapshot``, True when the reviewer changed it since.

    A probe changed when no probe now has its text, or the probe with its text has
    another label.

    Args:
        snapshot: The probes as the flags file stored them, each with ``text`` and
            ``expected_active``.
        probes: The probes now.

    Returns:
        One value for each probe of ``snapshot``.

    >>> from types import SimpleNamespace as NS
    >>> changed([{"text": "a", "expected_active": True}], [NS(text="a", expected_active=False)])
    [True]
    """
    now = {p.text: p.expected_active for p in probes}
    return [now.get(p["text"]) != p["expected_active"] for p in snapshot]


def close_round(probes_file: Path, probes: Sequence[Any]) -> dict[str, int] | None:
    """Count the changes to the probes since the flags were written, and record them.

    The flags file keeps a ``pending`` snapshot of the flagged round. This counts the
    snapshot's probes that changed, appends the counts to ``rounds`` and clears
    ``pending``, so that each round is counted once.

    Args:
        probes_file: The reviewer's probes.
        probes: The probes now.

    Returns:
        ``{"probes", "flagged", "changed", "flagged_changed"}``, or None when there is no
        pending round.

    >>> import tempfile
    >>> from types import SimpleNamespace as NS
    >>> pending = [{"text": "a", "expected_active": True, "flagged": True}]
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     probes_file = Path(folder) / "review.probes.json"
    ...     _ = flags_path(probes_file).write_text(json.dumps({"pending": pending}))
    ...     counts = close_round(probes_file, [NS(text="a", expected_active=False)])
    ...     again = close_round(probes_file, [])
    >>> counts, again
    ({'probes': 1, 'flagged': 1, 'changed': 1, 'flagged_changed': 1}, None)
    """
    path = flags_path(probes_file)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    pending = record.get("pending")
    if not pending:
        return None
    moved = changed(pending, probes)
    flagged = [p["flagged"] for p in pending]
    counts = {
        "probes": len(pending),
        "flagged": sum(flagged),
        "changed": sum(moved),
        "flagged_changed": sum(moved[i] for i, f in enumerate(flagged) if f),
    }
    record["rounds"] = [*record.get("rounds", []), counts]
    record["pending"] = None
    path.write_text(json.dumps(record, indent=1) + "\n")
    return counts


def record_skip(probes_file: Path, reason: str) -> None:
    """Record that the token check of the pending round was skipped, and why (#9225).

    No reviewer reads a skipped round, so no probe changes. The pending snapshot becomes a
    round with ``skipped`` and no change counts, and ``pending`` is cleared.

    Args:
        probes_file: The reviewer's probes.
        reason: Why the check was skipped.

    >>> import tempfile
    >>> pending = [{"text": "a", "expected_active": True, "flagged": False}]
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     probes_file = Path(folder) / "review.probes.json"
    ...     _ = flags_path(probes_file).write_text(json.dumps({"rounds": [], "pending": pending}))
    ...     record_skip(probes_file, "nothing flagged")
    ...     record = json.loads(flags_path(probes_file).read_text())
    >>> record["rounds"], record["pending"]
    ([{'probes': 1, 'flagged': 0, 'skipped': 'nothing flagged'}], None)
    """
    path = flags_path(probes_file)
    record = json.loads(path.read_text())
    pending = record.get("pending") or []
    skipped = {"probes": len(pending), "flagged": sum(p["flagged"] for p in pending),
               "skipped": reason}  # fmt: skip
    record["rounds"].append(skipped)  # flag_probes wrote the list before any skip
    record["pending"] = None
    path.write_text(json.dumps(record, indent=1) + "\n")


def flag_probes(
    probes_file: Path,
    explanation: str,
    probes: Sequence[Any],
    noun: str,
    transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> list[bool] | None:
    """Close the previous round, ask Jev about ``probes``, and store the new round's flags.

    Args:
        probes_file: The reviewer's probes.
        explanation: The hypothesis under review.
        probes: The probes in ``probes_file``.
        noun: Unit noun shown to Jev.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        One flag for each probe, or None when no TypeSafe key is found or the call fails.
        Then the token check shows every probe in full.

    >>> import tempfile
    >>> from types import SimpleNamespace as NS
    >>> def down(payload, key):
    ...     raise AgentError("down")
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     probe = NS(text="a", expected_active=True)
    ...     flag_probes(Path(folder) / "review.probes.json", "x", [probe], "neuron", down)
    """
    close_round(probes_file, probes)  # first: the snapshot that it compares is replaced below
    try:
        probs = jev.predict_labels(
            explanation, [p.text for p in probes], noun=noun, transport=transport
        )
    except AgentError:
        return None  # no key or no answer: the check shows every probe in full
    flags = disagree(probes, probs, jev.LABEL_THRESHOLD)
    path = flags_path(probes_file)
    record = json.loads(path.read_text()) if path.exists() else {}
    record.update(
        model=jev.MODEL,
        threshold=jev.LABEL_THRESHOLD,
        pending=[
            {
                "text": p.text,
                "expected_active": p.expected_active,
                "p": round(probs[i], 4),
                "flagged": flags[i],
            }
            for i, p in enumerate(probes)
        ],
    )
    record.setdefault("rounds", [])
    path.write_text(json.dumps(record, indent=1) + "\n")
    return flags
