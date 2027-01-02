"""Check 5 of ``open-interpretability check``: the errata file (``core/errata.py``).

The file parses, has unique ids, and names records that exist. A key in the allowed
signers (from ``base_ref`` if given) signed it. The signature is checked at the time it
landed on ``main``, as a record's is. With ``base_ref`` the file is append-only. If the
branch changes the file, each erratum must cover a record. Its edits must apply to each
record it covers, and its fix commit must exist.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.checking.signing import (
    SignatureError,
    allowed_signers_text,
    landing_times,
    signature_path,
    verify_record,
)
from openinterpretability.core.errata import (
    Erratum,
    apply_errata,
    errata_path,
    parse_errata,
    record_ref,
)
from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.schemas import AuditRecord

if TYPE_CHECKING:
    from openinterpretability.checking.checks import CheckReport


def check_errata(
    wiki_dir: Path,
    report: CheckReport,
    base_ref: str | None,
    changes: list[tuple[str, Path]],
    allowed_signers: Path,
) -> None:
    """Add a problem to ``report`` for each way the errata file is not valid.

    Args:
        wiki_dir: Registry folder containing the errata file and experiment records.
        report: Report object that collects validation errors.
        base_ref: Optional git base ref for append-only and signer checks on a branch.
        changes: Changed ``(git_status, path)`` pairs relative to ``base_ref``.
        allowed_signers: Path to the allowed-signers file that defines trusted keys.

    Examples:
        >>> from openinterpretability.checking.checks import CheckReport
        >>> tmp = getfixture("tmp_path")
        >>> report = CheckReport()
        >>> check_errata(tmp, report, None, [], tmp / "allowed_signers")
        >>> report.ok
        True
    """
    path = errata_path(wiki_dir)
    if any(p == path and status == "D" for status, p in changes):
        report.add(path, "the errata file is append-only and must not be deleted")
    if not path.exists():
        if signature_path(path).exists():
            report.add(signature_path(path), "signature of an errata file that does not exist")
        return
    text = path.read_bytes().decode()
    try:
        errata = parse_errata(text)
    except ValueError as exc:
        report.add(path, f"invalid erratum: {exc}")
        return
    _check_entries(errata, experiments_dir(wiki_dir), report, path)
    changed = changed_file(path, base_ref, changes)
    # Only a branch edit checks append-only history and fix commits against the base ref.
    if base_ref and changed:
        shown = subprocess.run(
            ["git", "show", f"{base_ref}:{path.as_posix()}"], capture_output=True, text=True
        )
        if shown.returncode == 0 and not text.startswith(shown.stdout):
            report.add(path, "the errata file is append-only: add lines at the end, change none")
        _check_new_errata(errata, experiments_dir(wiki_dir), report, path)
    check_signature(path, report, allowed_signers_text(allowed_signers, base_ref), changed)


def changed_file(path: Path, base_ref: str | None, changes: list[tuple[str, Path]]) -> bool:
    """Whether the branch, or an uncommitted edit, changed ``path`` or its signature.

    Args:
        path: File path to check alongside its detached signature file.
        base_ref: Optional git base ref. When ``None``, also checks ``git status``.
        changes: Changed ``(git_status, path)`` pairs for the current branch.

    Returns:
        True when ``path`` or its detached signature changed, else False.

    Examples:
        >>> p = Path("wiki/errata.jsonl")
        >>> changed_file(p, "origin/main", [("M", p)])
        True
        >>> changed_file(p, "origin/main", [])
        False
    """
    files = {path, signature_path(path)}
    if any(status != "D" and p in files for status, p in changes):
        return True
    if base_ref:
        return False
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", *map(str, files)], capture_output=True, text=True
    )
    return status.returncode == 0 and bool(status.stdout.strip())


def _check_entries(errata: list[Erratum], root: Path, report: CheckReport, path: Path) -> None:
    """Ids are unique, and every listed record exists.

    Args:
        errata: Parsed errata entries to validate.
        root: Experiments directory that resolves each erratum's record paths.
        report: Report object that collects validation errors.
        path: Errata file path attached to each reported error.
    """
    ids = [e.id for e in errata]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        report.add(path, f"erratum id {dup!r} is used more than once")
    for erratum in errata:
        for ref in erratum.records:
            if not (root / ref).is_file():
                report.add(path, f"erratum {erratum.id}: no record {ref} in {root}")


def _check_new_errata(errata: list[Erratum], root: Path, report: CheckReport, path: Path) -> None:
    """Each erratum covers a record, its edits apply to each, and its fix commit exists.

    Args:
        errata: Parsed errata entries to test against stored records and git history.
        root: Experiments directory containing record JSON files.
        report: Report object that collects validation errors.
        path: Errata file path attached to each reported error.
    """
    records = [r for r in map(_load, sorted(root.rglob("*.json"))) if r is not None]
    for erratum in errata:
        covered = [r for r in records if erratum.covers(r)]
        if not covered:
            report.add(path, f"erratum {erratum.id} covers no record")
        for record in covered:
            try:
                apply_errata(record, [erratum])
            except ValueError as exc:
                report.add(path, f"erratum {erratum.id} on {record_ref(record)}: {exc}")
                break  # one example is enough
        found = subprocess.run(
            ["git", "cat-file", "-e", f"{erratum.fixed_in}^{{commit}}"], capture_output=True
        )
        if found.returncode != 0:
            report.add(path, f"erratum {erratum.id}: no commit {erratum.fixed_in} in this clone")


def _load(path: Path) -> AuditRecord | None:
    """The record at ``path``, or ``None`` if it is invalid (check 1 reports that).

    Args:
        path: Experiment record JSON path to parse.
    """
    try:
        return AuditRecord.model_validate_json(path.read_bytes())
    except ValueError:
        return None


def check_signature(
    path: Path, report: CheckReport, signers: str, changed: bool, what: str = "errata file"
) -> None:
    """A trusted key signed ``path``: at the time it landed, or now if it changed since.

    Args:
        path: Signed file path whose detached signature is verified.
        report: Report object that collects signature errors.
        signers: Allowed-signers file text defining trusted keys and validity windows.
        changed: Whether ``path`` or its signature changed since landing on ``main``.
        what: Short human-readable label for ``path`` used in error messages.

    Examples:
        >>> from openinterpretability.checking.checks import CheckReport
        >>> report = CheckReport()
        >>> check_signature(getfixture("tmp_path") / "errata.jsonl", report, "", True)
        >>> len(report.problems)
        1
    """
    if not signature_path(path).exists():
        report.add(
            path, f"the {what} is unsigned; a maintainer runs `open-interpretability sign {path}`"
        )
        return
    at = None if changed else landing_times().get(path.resolve())
    try:
        verify_record(path, signers, at)
    except SignatureError as exc:
        report.add(signature_path(path), f"the {what}'s signature is not trusted: {exc}")
