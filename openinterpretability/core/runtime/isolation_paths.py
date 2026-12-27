"""The paths that a reviewer must not read, and the files that it can write.

:mod:`openinterpretability.core.isolation` applies these rules to tool calls, and exports every
name here.
"""

from __future__ import annotations

import os
from pathlib import Path

from openinterpretability.core.paths import (
    DEFAULT_EXCHANGE_DIR,
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_WIKI_DIR,
    PROBE_HARDNESS_DIR,
    PROBES_SUFFIX,
    PROMPT_SUFFIX,
    REVIEWER_DRIFT_DIR,
    experiments_dir,
)
from openinterpretability.core.records.answer_records import ANSWERS_WIKI

BLOCKED_DIRS = (
    experiments_dir(DEFAULT_WIKI_DIR),
    DEFAULT_WIKI_DIR / ANSWERS_WIKI,  # answer records hold earlier claims' measures (#4778)
    DEFAULT_SUBMISSIONS_DIR,
    DEFAULT_EXCHANGE_DIR,
    Path("dist"),  # the built site (DIST_DIR in the Makefile)
    Path("build"),  # sample records and wikis that `make` builds
    Path("logs"),  # logs of driver sessions
    REVIEWER_DRIFT_DIR,  # the drift panel's expected verdicts and earlier runs (#3199)
    PROBE_HARDNESS_DIR,  # the probe hardness sample, which names the records (#3208)
)
"""Directories, relative to the project root, that hold probe activations."""

REVIEWER_EXCHANGE_FILES = (PROMPT_SUFFIX, PROBES_SUFFIX)
"""Suffixes of exchange files a reviewer may use (excluding non-reviewer prompts)."""

EXCHANGE_DIR_ENV = "OPENINTERPRETABILITY_EXCHANGE_DIR"
"""Environment variable that overrides :data:`DEFAULT_EXCHANGE_DIR`."""

NON_REVIEWER_PROMPT_NAMES = frozenset(
    {"ev.prompt.md", "proposeragent.prompt.md", "narrator.prompt.md", "judgeagent.prompt.md"}
)
"""Folded exchange prompt names that belong to non-reviewer agents."""

NON_REVIEWER_PROMPT_PREFIXES = ("proposer-", "score.")
"""Folded filename prefixes of non-reviewer prompts in the exchange directory."""

NON_REVIEWER_PROMPT_SUFFIXES = (".detection.prompt.md", ".fuzzing.prompt.md")
"""Folded filename suffixes of judge prompts in the exchange directory."""


def _resolve(path: str | Path, cwd: str | Path) -> Path:
    """Return ``path`` as an absolute path with symbolic links resolved.

    Args:
        path: File or directory path to resolve.
        cwd: Working directory used when ``path`` is relative.
    """
    return Path(os.path.realpath(Path(cwd) / Path(path).expanduser()))


def _fold(path: Path) -> Path:
    """Return ``path`` case-folded so comparisons ignore letter case on macOS.

    Args:
        path: Resolved path to case-fold before comparison.
    """
    return Path(str(path).casefold())


def _inside(path: Path, parent: Path) -> bool:
    """Return True when ``path`` equals ``parent`` or sits beneath it, ignoring case.

    Args:
        path: Candidate path to test.
        parent: Enclosing directory path.
    """
    path, parent = _fold(path), _fold(parent)
    return path == parent or parent in path.parents


def _exchange_dirs(root: Path) -> tuple[Path, ...]:
    """Return the default exchange dir under ``root`` plus ``$OPENINTERPRETABILITY_EXCHANGE_DIR``.

    Args:
        root: Resolved repository root.
    """
    default = _resolve(DEFAULT_EXCHANGE_DIR, root)
    env = os.environ.get(EXCHANGE_DIR_ENV)
    if not env:
        return (default,)
    extra = _resolve(env, root)
    return (default,) if _fold(extra) == _fold(default) else (default, extra)


def _non_reviewer_prompt(folded_name: str) -> bool:
    """Return True if ``folded_name`` belongs to a proposer, narrator, or judge prompt.

    Args:
        folded_name: Case-folded filename to test.
    """
    return (
        folded_name in NON_REVIEWER_PROMPT_NAMES
        or folded_name.startswith(NON_REVIEWER_PROMPT_PREFIXES)
        or folded_name.endswith(NON_REVIEWER_PROMPT_SUFFIXES)
    )


def _reviewer_file(path: Path) -> bool:
    """Return True if the name of ``path`` ends as a reviewer's exchange file does.

    Args:
        path: Candidate exchange file path to check by filename.
    """
    name = path.name.casefold()
    if not name.endswith(tuple(s.casefold() for s in REVIEWER_EXCHANGE_FILES)):
        return False
    return not _non_reviewer_prompt(name)


def allowed_write(path: Path, root: Path) -> bool:
    """Return True only when resolved ``path`` is a probe-set file inside an exchange directory.

    Args:
        path: Resolved file path targeted by a reviewer write or edit tool.
        root: Resolved repository root that :data:`BLOCKED_DIRS` sit under.

    Returns:
        True when ``path`` ends with :data:`PROBES_SUFFIX`, sits inside an exchange
        directory, and is not blocked.

    Examples:
        >>> root = _resolve(getfixture("tmp_path"), ".")
        >>> allowed_write(root / DEFAULT_EXCHANGE_DIR / f"r{PROBES_SUFFIX}", root)
        True
        >>> allowed_write(root / "notes.md", root)
        False
    """
    if not path.name.casefold().endswith(PROBES_SUFFIX.casefold()) or blocked_file(path, root):
        return False
    return any(_inside(path, ex) and _fold(path) != _fold(ex) for ex in _exchange_dirs(root))


def blocked_file(path: Path, root: Path) -> bool:
    """Return True if the reviewer must not read the file ``path``.

    ``path`` and ``root`` (the project root) must be resolved.

    Args:
        path: Resolved file path targeted by the reviewer tool call.
        root: Resolved repository root that :data:`BLOCKED_DIRS` sit under.

    Returns:
        Whether the file is blocked.

    Examples:
        >>> root = _resolve(getfixture("tmp_path"), ".")
        >>> blocked_file(root / DEFAULT_SUBMISSIONS_DIR / "a.json", root)
        True
        >>> blocked_file(root / DEFAULT_EXCHANGE_DIR / f"review{PROMPT_SUFFIX}", root)
        False
    """
    for rel in BLOCKED_DIRS:
        if rel == DEFAULT_EXCHANGE_DIR:
            continue
        if _inside(path, _resolve(rel, root)):
            return True
    for ex in _exchange_dirs(root):
        if _inside(path, ex):
            return _fold(path) == _fold(ex) or not _reviewer_file(path)
    return False


def blocked_search(path: Path, root: Path) -> bool:
    """Return True if a search from ``path`` can read a blocked file.

    A search is blocked if it starts in a blocked directory, or in a directory that
    contains one. A search of one allowed file is not blocked. That file can be gone,
    for example when an old transcript is checked, so its name decides.

    Args:
        path: Resolved file or directory where the search starts.
        root: Resolved repository root that :data:`BLOCKED_DIRS` sit under.

    Returns:
        Whether the search is blocked.

    Examples:
        >>> root = _resolve(getfixture("tmp_path"), ".")
        >>> blocked_search(root, root), blocked_search(root / "docs", root)
        (True, False)
    """
    if path.is_file() or (_reviewer_file(path) and not path.is_dir()):
        return blocked_file(path, root)
    blocked_dirs = [
        *(_resolve(rel, root) for rel in BLOCKED_DIRS if rel != DEFAULT_EXCHANGE_DIR),
        *_exchange_dirs(root),
    ]
    return any(_inside(path, blocked) or _inside(blocked, path) for blocked in blocked_dirs)
