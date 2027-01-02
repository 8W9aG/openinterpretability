"""What the proposer sees of the earlier attempts on its unit (issues #3246, #4485, #8912).

``open-interpretability audit --supersedes <record>`` revises an earlier hypothesis about the same
unit. Without this, the proposer wrote its new hypothesis from the scan alone and could
repeat the old mistake. The brief gives the old hypothesis, its verdict, the gates it
failed and the probes it got wrong. The proposer may see the measurements: only the
reviewer must not.

With ``wiki_dir``, the brief also covers every other attempt on the unit, newest first.
The newest :data:`FULL_ATTEMPTS` attempts are given in full, and each older one is one
summary line. Before #8912, the brief followed ``supersedes`` back for 4 attempts only. On
EleutherAI--pythia-70m/L3/N594-positive, 23 attempts then went round two ideas: an idea came
back after it left that window. :func:`unit_history` gives the same history to an audit
of a studied unit that supersedes no record.
"""

from __future__ import annotations

from pathlib import Path

from openinterpretability.core.fence import fence

MAX_WRONG = 12  # wrong probes listed, so a long probe set doesn't flood the prompt
PROBES = ("hard_negative", "positive_holdout")
FULL_ATTEMPTS = 3  # the newest attempts given in full; each older one is a summary line
SUMMARY_CHARS = 200  # the start of an older attempt's explanation in its summary line
PROBE_CHARS = 200  # the start of a wrong probe's text: some probes are whole documents
HISTORY_BUDGET_CHARS = 18_000  # about 4.5k tokens; over it, the oldest summary lines go first

_REVISES = (
    "This hypothesis revises an earlier one about this unit. Fix what failed, and "
    "keep what the earlier review confirmed.\n"
)
_STUDIED = (
    "This unit was studied before. Its earlier attempts follow, newest first. Address what "
    "failed in them, and don't repeat an idea that was rejected.\n"
)


def previous_attempt(record, wiki_dir: Path | None = None) -> str:
    """Return the brief on ``record`` for the proposer of the hypothesis that supersedes it.

    With ``wiki_dir``, the other attempts on the unit follow, newest first.

    Args:
        record: Earlier audit record that the new hypothesis supersedes.
        wiki_dir: Wiki folder holding the unit's records, or ``None`` to skip history.

    Returns:
        The formatted brief on the earlier attempt and optional unit history.

    Examples:
        >>> from types import SimpleNamespace
        >>> sub = SimpleNamespace(natural_language_explanation="Fires on digits.")
        >>> ver = SimpleNamespace(status="REJECTED", metrics=None, adversarial_test_results=[])
        >>> rec = SimpleNamespace(submission=sub, verdict=ver)
        >>> "Its verdict: REJECTED." in previous_attempt(rec)
        True
    """
    from openinterpretability.builder.archive.wiki import experiment_id

    head = _REVISES + _attempt(record)
    if wiki_dir is None:
        return head
    slug = record.submission.identifier.slug
    return _brief(head, unit_records(slug, wiki_dir, experiment_id(record)))


def unit_history(slug: str, wiki_dir: Path) -> str:
    """Return the brief on every attempt on a unit, for an audit that supersedes no record.

    Args:
        slug: The unit's slug, the folder of its records under ``experiments/``.
        wiki_dir: The wiki that holds the records.

    Returns:
        The brief, or ``""`` when the unit has no record.

    Examples:
        >>> unit_history("m/L0/N1-positive", getfixture("tmp_path"))
        ''
    """
    records = unit_records(slug, wiki_dir)
    if not records:
        return ""
    return _brief(_STUDIED + "Attempt 1 (the newest):\n" + _attempt(records[0]), records[1:])


def _brief(head: str, others: list) -> str:
    """Return ``head``, then ``others``: some in full, the rest as summary lines.

    The attempts in full and ``head`` together are :data:`FULL_ATTEMPTS`. The summary lines
    are cut, oldest first, to keep the brief within :data:`HISTORY_BUDGET_CHARS`. The
    attempts in full are never cut.

    Args:
        head: The brief's start, with the newest attempt in full.
        others: The other attempts on the unit, newest first.

    Returns:
        The brief.
    """
    full = FULL_ATTEMPTS - 1
    brief = head
    for i, earlier in enumerate(others[:full], 2):
        brief += f"\nAttempt {i} before this one:\n" + _attempt(earlier)
    older = [_summary(r) for r in others[full:]]
    while older and len(brief) + sum(len(line) + 1 for line in older) > HISTORY_BUDGET_CHARS:
        older.pop()
    if older:
        brief += (
            f"\nOlder attempts, newest first ({len(older)} of {len(others) - full}; "
            "time, verdict, failed gates and the start of the hypothesis):\n"
            + fence("\n".join(older))
            + "\n"
        )
    return brief


def unit_records(slug: str, wiki_dir: Path, skip: str | None = None) -> list:
    """Return the unit's records, newest first.

    Args:
        slug: The unit's slug.
        wiki_dir: The wiki that holds the records.
        skip: The experiment ID of a record to leave out, or ``None``.

    Returns:
        The records. A record's file name is its experiment ID, its verdict's time.

    Examples:
        >>> unit_records("m/L0/N1-positive", getfixture("tmp_path"))
        []
    """
    from openinterpretability.core.paths import experiments_dir
    from openinterpretability.core.schemas import AuditRecord

    folder = experiments_dir(Path(wiki_dir)) / slug
    paths = sorted(folder.glob("*.json"), reverse=True)  # the name is the time: newest first
    return [AuditRecord.model_validate_json(p.read_bytes()) for p in paths if p.stem != skip]


def _failed(record) -> list[str]:
    """Return the gates that the verdict failed.

    Args:
        record: An audit record.

    Returns:
        The names of the failed gates, or ``[]`` when the verdict has no metrics.
    """
    gates = record.verdict.metrics.gates if record.verdict.metrics else {}
    return [gate for gate, ok in gates.items() if not ok]


def _cut(text: str, chars: int) -> str:
    """Return ``text`` on one line, cut to its first ``chars`` characters.

    Args:
        text: The text.
        chars: The most characters to keep. A cut text ends with "…".

    Returns:
        The text on one line.
    """
    text = " ".join(text.split())
    return text[:chars] + "…" if len(text) > chars else text


def _summary(record) -> str:
    """Return one line on an older attempt.

    Args:
        record: The attempt's audit record.

    Returns:
        Its experiment ID, verdict, failed gates and the start of its explanation.
    """
    from openinterpretability.builder.archive.wiki import experiment_id

    text = _cut(record.submission.natural_language_explanation, SUMMARY_CHARS)
    failed = ", ".join(_failed(record)) or "none"
    return f"- {experiment_id(record)} {record.verdict.status}; failed gates: {failed}; {text}"


def _attempt(record) -> str:
    """The brief on one earlier attempt: its hypothesis, verdict, failed gates and wrong probes.

    Args:
        record: Audit record for the earlier attempt.
    """
    verdict = record.verdict
    wrong = [
        r
        for r in verdict.adversarial_test_results
        if r.kind in PROBES and r.measured and not r.passed
    ]
    lines = [
        f"Earlier hypothesis:\n{fence(record.submission.natural_language_explanation)}",
        f"Its verdict: {verdict.status}. Failed gates: {', '.join(_failed(record)) or 'none'}.",
    ]
    if wrong:
        lines.append(f"Probes it got wrong ({min(len(wrong), MAX_WRONG)} of {len(wrong)}):")
        lines += [_probe_line(r) for r in wrong[:MAX_WRONG]]
    return "\n".join(lines) + "\n"


def _probe_line(result) -> str:
    """One wrong probe: what the hypothesis predicted, and what was measured.

    Args:
        result: Adversarial test result for one probe.
    """
    predicted = "active" if result.expected_active else "inactive"
    measured = "n/a" if result.activation is None else f"{result.activation:.2f}"
    kind = result.kind.replace("_", " ")
    prompt = _cut(result.prompt, PROBE_CHARS)
    return f"- {kind}, predicted {predicted}, activation {measured}: {prompt!r}"
