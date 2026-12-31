"""Undo the edits to the GitHub Wiki that change more than a Discussion section (#3253).

The export (``builder/archive/github_wiki.py``) owns every page on the wiki. People may change only
the text of a page's ``## Discussion`` section. The guard enforces this rule on a checkout
of the wiki repository:

- The trusted state is the newest commit by the export's identity, ``EXPORT_EMAIL``.
- A page that changed after that commit keeps its trusted text up to its Discussion
  heading. It takes the Discussion text from the edit. A page with no Discussion section
  gets its trusted text back.
- A page that someone deleted comes back.
- A page that someone created is removed, because the export owns every page name.

The guard runs after an edit, so for a short time the wiki can show an edit that it then
undoes. Anything that must be trusted comes from the records in the repository, never
from the wiki pages.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from openinterpretability.builder.archive.github_wiki import DISCUSSION

# The identity that the GitHub Wiki workflow commits as (.github/workflows/github-wiki.yml).
EXPORT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


class NoExportCommit(RuntimeError):
    """The wiki has no commit by the export, so the guard has no trusted state."""


def guarded_text(exported: str | None, edited: str | None) -> str | None:
    """The text that a page may have after an edit.

    Args:
        exported: The page's text in the export commit, or ``None`` when it had no page.
        edited: The page's text after the edit, or ``None`` when the edit deleted it.

    Returns:
        The exported text with the Discussion text of the edit, or ``None`` when the page
        must not be there.

    Examples:
        >>> guarded_text("# T\\n\\n## Discussion\\n\\nold\\n", "# X\\n\\n## Discussion\\n\\nnew\\n")
        '# T\\n\\n## Discussion\\n\\nnew\\n'
        >>> guarded_text("# T\\n", "# X\\n")
        '# T\\n'
        >>> guarded_text(None, "# New\\n") is None
        True
    """
    if exported is None or edited is None:
        return exported
    head, found, _ = exported.partition(f"\n{DISCUSSION}\n")
    # A browser sends a form's text with CRLF line ends, so the edit can have them.
    _, edited_found, notes = edited.replace("\r\n", "\n").partition(f"\n{DISCUSSION}\n")
    if not found or not edited_found:
        return exported
    return f"{head}\n{DISCUSSION}\n{notes}"


def _git(wiki: Path, *args: str) -> str:
    """Run ``git`` in the wiki checkout and return its output.

    Args:
        wiki: The checkout of the wiki repository.
        *args: The arguments to ``git``.

    Returns:
        The standard output.
    """
    return subprocess.run(
        ["git", "-C", str(wiki), *args], capture_output=True, text=True, check=True
    ).stdout


def export_commit(wiki: Path) -> str:
    """The newest commit by the export in the wiki checkout.

    Args:
        wiki: The checkout of the wiki repository.

    Returns:
        The commit's hash.

    Raises:
        NoExportCommit: When the export has made no commit.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = _git(Path(d), "init", "-q")
        ...     _ = _git(Path(d), "-c", "user.name=a", "-c", "user.email=a@example.com",
        ...              "commit", "-q", "--allow-empty", "-m", "by hand")
        ...     export_commit(Path(d))
        Traceback (most recent call last):
        ...
        openinterpretability.builder.archive.github_wiki_guard.NoExportCommit: no commit by ...
    """
    found = _git(
        wiki, "log", "-1", "--format=%H", "--fixed-strings", f"--author=<{EXPORT_EMAIL}>"
    ).strip()
    if not found:
        raise NoExportCommit(f"no commit by {EXPORT_EMAIL} in {wiki}")
    return found


def _exported_text(wiki: Path, commit: str, path: str) -> str | None:
    """The file's text in a commit.

    Args:
        wiki: The checkout of the wiki repository.
        commit: The commit to read.
        path: The file's path in the checkout.

    Returns:
        The text, or ``None`` when the commit has no such file.
    """
    listed = _git(wiki, "ls-tree", "--name-only", commit, "--", path).strip()
    return _git(wiki, "show", f"{commit}:{path}") if listed else None


def guard_wiki(wiki: Path) -> list[str]:
    """Undo, in the working tree, each change after the trusted commit that the rule forbids.

    The guard reads the working tree, so it also checks changes that are not committed.
    It writes the files and does not commit them.

    Args:
        wiki: The checkout of the wiki repository.

    ``export_commit`` raises ``NoExportCommit`` when the export has made no commit.

    Returns:
        The paths that the guard changed or removed, sorted.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     wiki = Path(d)
        ...     _ = _git(wiki, "init", "-q")
        ...     _ = (wiki / "Home.md").write_text("# Home\\n")
        ...     _ = _git(wiki, "add", "-A")
        ...     _ = _git(wiki, "-c", "user.name=bot", "-c", f"user.email={EXPORT_EMAIL}",
        ...              "commit", "-q", "-m", "export")
        ...     _ = (wiki / "Home.md").write_text("# Vandal\\n")
        ...     undone = guard_wiki(wiki)
        ...     text = (wiki / "Home.md").read_text()
        >>> undone, text
        (['Home.md'], '# Home\\n')
    """
    wiki = Path(wiki)
    commit = export_commit(wiki)
    changed = _git(wiki, "diff", "--name-only", "--no-renames", "-z", commit).split("\0")
    created = _git(wiki, "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    undone = []
    for path in sorted({p for p in changed + created if p}):
        target = wiki / path
        edited = target.read_bytes().decode() if target.exists() else None
        allowed = guarded_text(_exported_text(wiki, commit, path), edited)
        if allowed == edited:
            continue
        if allowed is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(allowed.encode())
        undone.append(path)
    return undone
