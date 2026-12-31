"""Part of check 5 of ``open-interpretability check``: the takedown file.

The file's format is in :mod:`labinacan.site.takedowns`.

The file parses and has unique ids. A key in the allowed signers (from ``base_ref`` if
given) signed it, so a branch can't add a takedown of its own. With ``base_ref`` the file
is append-only, and must not be deleted.

:func:`page_redaction_ok` is the one exception to write-once experiment pages. A page may
change outside its Discussion section when the change only removes what the takedowns
cover.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from labinacan.site.takedowns import all_hashes, load_takedowns, parse_takedowns, redact
from labinacan.site.takedowns import takedowns_path as path_of

from openinterpretability.checking.errata_checks import changed_file, check_signature
from openinterpretability.checking.signing import allowed_signers_text, signature_path

if TYPE_CHECKING:
    from openinterpretability.checking.checks import CheckReport

WHAT = "takedown file"


def check_takedowns(
    wiki_dir: Path,
    report: CheckReport,
    base_ref: str | None,
    changes: list[tuple[str, Path]],
    allowed_signers: Path,
) -> None:
    """Add a problem to ``report`` for each way the takedown file is not valid.

    Args:
        wiki_dir: Directory holding the wiki and its takedown file.
        report: Check report that records validation problems.
        base_ref: Git ref to compare against, or ``None``.
        changes: List of ``(status, path)`` file changes on the branch.
        allowed_signers: Path to the allowed SSH signers file.

    Examples:
        >>> from openinterpretability.checking.checks import CheckReport
        >>> tmp = getfixture("tmp_path")
        >>> report = CheckReport()
        >>> check_takedowns(tmp, report, None, [], tmp / "allowed_signers")
        >>> report.ok
        True
    """
    path = path_of(wiki_dir)
    if any(p == path and status == "D" for status, p in changes):
        report.add(path, f"the {WHAT} is append-only and must not be deleted")
    if not path.exists():
        if signature_path(path).exists():
            report.add(signature_path(path), f"signature of a {WHAT} that does not exist")
        return
    text = path.read_bytes().decode()
    try:
        takedowns = parse_takedowns(text)
    except ValueError as exc:
        report.add(path, f"invalid takedown: {exc}")
        return
    ids = [t.id for t in takedowns]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        report.add(path, f"takedown id {dup!r} is used more than once")
    changed = changed_file(path, base_ref, changes)
    # Check append-only history against base_ref only when this branch edited the file.
    if base_ref and changed:
        shown = subprocess.run(
            ["git", "show", f"{base_ref}:{path.as_posix()}"], capture_output=True, text=True
        )
        if shown.returncode == 0 and not text.startswith(shown.stdout):
            report.add(path, f"the {WHAT} is append-only: add lines at the end, change none")
    signers = allowed_signers_text(allowed_signers, base_ref)
    check_signature(path, report, signers, changed, WHAT)


def page_redaction_ok(before: str, after: str, wiki_dir: Path) -> bool:
    """Whether ``after`` is ``before`` with exactly the text that the takedowns cover removed.

    Both are a page's text before its Discussion section. The check that the takedown
    file is signed is :func:`check_takedowns`, which runs in the same
    ``open-interpretability check``.

    Args:
        before: Page text before the change, up to Discussion.
        after: Page text after the change, up to Discussion.
        wiki_dir: Directory holding the wiki and its takedown file.

    Returns:
        True when ``after`` differs from ``before`` solely by takedown redactions, else False.

    Examples:
        >>> page_redaction_ok("same text", "same text", getfixture("tmp_path"))
        False
    """
    from labinacan.site.pii import REMOVED_TEXT

    hashes = all_hashes(load_takedowns(wiki_dir))
    return before != after and redact(before, hashes, REMOVED_TEXT) == after
