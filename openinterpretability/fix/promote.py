"""Promote a fix record from ``draft`` to ``fixed`` (#5220 §9.1, #13532).

The maintainer decides whether a fix meets §9.1. ``fix promote`` writes the new version
that records the decision:

- status ``fixed``;
- the chosen patch, sealed again with the verdict ``fixed`` (:func:`fixed_patch`);
- the summary row of the interference report that the decision used, as the chosen fix's
  interference;
- links to the decisions;
- the footprint units that count as stopped, so they have no keep test.

The command checks only what the record itself shows, and refuses a record that fails
any check (:func:`refusals`). The interference judgement is the maintainer's, so the
command does not repeat it.
"""

from __future__ import annotations

import json
from pathlib import Path

from openinterpretability.core.records.fix_records import FixRecord
from openinterpretability.patches.schema import Patch
from openinterpretability.patches.store import PatchStore


def refusals(record: FixRecord, decisions: list[str]) -> list[str]:
    """Why ``record`` can't be promoted to ``fixed``, or an empty list when it can.

    Args:
        record: The fix record.
        decisions: The links to the maintainer's decisions.

    Returns:
        One reason for each failed check: no sealed patch, no decision, a train prompt
        with no explanation record (§9.6), or a train prompt whose patched answer is not
        the right unit.

    Examples:
        >>> from openinterpretability.core.records.fix_records import ChosenFix, PromptEvidence
        >>> ok = PromptEvidence(prompt="p", target=" a", after=" a", explanation=None)
        >>> r = FixRecord.model_construct(chosen=None, evidence=[ok])
        >>> refusals(r, [])  # doctest: +NORMALIZE_WHITESPACE
        ['the record has no sealed patch', 'no --decision link was given',
         '1 train prompt(s) have no explanation record (§9.6), such as: p']
    """
    found = []
    if record.chosen is None or record.chosen.patch_id is None:
        found.append("the record has no sealed patch")
    if not decisions:
        found.append("no --decision link was given")
    unexplained = [e.prompt for e in record.evidence if e.explanation is None]
    if unexplained:
        found.append(f"{len(unexplained)} train prompt(s) have no explanation record (§9.6), "
                     f"such as: {unexplained[0]}")  # fmt: skip
    wrong = [e.prompt for e in record.evidence
             if e.target is not None and e.after is not None and e.after != e.target]  # fmt: skip
    if wrong:
        found.append(f"{len(wrong)} train prompt(s) give a wrong answer with the patch, "
                     f"such as: {wrong[0]}")  # fmt: skip
    return found


def report_summary(report: Path) -> dict:
    """The summary row of an interference report: its first JSONL row.

    Args:
        report: The report that ``interference --out`` wrote.

    Raises:
        ValueError: The first row is not the summary.

    Returns:
        The summary row.

    Examples:
        >>> path = getfixture("tmp_path") / "r.jsonl"
        >>> _ = path.write_text('{"table": "summary", "verdict": "none"}\\n{"table": "unit"}\\n')
        >>> report_summary(path)["verdict"]
        'none'
    """
    # Python reads UTF-8 by default on every platform here (PEP 538, 540).
    with report.open(encoding="utf-8") as lines:  # pragma: no mutate, equivalent: see above
        first = json.loads(lines.readline() or "{}")
    if first.get("table") != "summary":
        raise ValueError(f"{report} does not start with a summary row")
    return first


def promote(path: Path, report: Path, decisions: list[str], stopped: list[str],
            wiki_dir: Path) -> Path:  # fmt: skip
    """Write the ``fixed`` version of the fix record at ``path``.

    Args:
        path: The fix record's file.
        report: The interference report that the decision used.
        decisions: The links to the maintainer's decisions.
        stopped: The footprint units that count as stopped.
        wiki_dir: Root wiki directory to write to.

    Raises:
        ValueError: The record fails a check of :func:`refusals`, or the report has no
            summary row, or the store has no chosen patch (a ``PatchError``).

    Returns:
        The new version's path.
    """
    from openinterpretability import __version__
    from openinterpretability.fix.record import now, write_version

    # Python reads UTF-8 by default on every platform here (PEP 538, 540).
    text = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: see above
    record = FixRecord.model_validate_json(text)
    if found := refusals(record, decisions):
        raise ValueError(f"{path} can't be fixed: " + "; ".join(found))
    summary = report_summary(report)
    store = PatchStore(wiki_dir, f"{record.problem.model_name}@any")
    patch = fixed_patch(store.get(record.chosen.patch_id), decisions)
    chosen = record.chosen.model_copy(update={"interference": summary, "patch_id": patch.id})
    update = {"status": "fixed", "chosen": chosen.model_dump(), "decisions": decisions,
              "stopped_footprint": stopped, "package_version": __version__,
              "written": now()}  # fmt: skip
    # model_validate, not model_copy: it checks the decision links and the stopped slugs.
    new = record.model_validate(record.model_dump() | update)
    store.write(patch)
    return write_version(wiki_dir, new)


def fixed_patch(patch: Patch, decisions: list[str]) -> Patch:
    """``patch`` sealed again with the verdict ``fixed`` and the decision links.

    A fixed fix record needs a patch whose verdict is ``fixed`` (#5220 §9.1). The verdict
    is in the evidence, and the id is the hash of the content, so the fixed patch has a
    new id. Its ops and parents are the same, as with ``patch seal --verdict fixed``.

    Args:
        patch: The chosen fix's sealed patch.
        decisions: The links to the maintainer's decisions.

    Returns:
        The sealed fixed patch.

    Examples:
        >>> p = Patch(base="m@r").sealed()
        >>> f = fixed_patch(p, ["https://x"])
        >>> f.verdict, f.evidence["decisions"], f.id != p.id, f.id == f.content_id()
        ('fixed', ['https://x'], True, True)
    """
    evidence = dict(patch.evidence) | {"verdict": "fixed", "decisions": decisions}
    return patch.model_copy(update={"evidence": evidence}).sealed()  # the hash skips id


__all__ = ["fixed_patch", "promote", "refusals", "report_summary"]
