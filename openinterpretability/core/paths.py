"""Where the registry keeps its files: the wiki directory and its subdirectories.

Every command and function that takes a ``wiki_dir`` defaults to :data:`DEFAULT_WIKI_DIR`
and finds records through these helpers, so the layout is written down once.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_WIKI_DIR = Path("wiki")
DEFAULT_PYPROJECT = Path("pyproject.toml")
# The repository's pyproject.toml, as an install holds it (the wheel's force-include), and
# as a clone holds it beside the package.
PACKAGED_PYPROJECT = Path(__file__).parents[1] / "data" / "pyproject.toml"
CLONE_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
DEFAULT_SUBMISSIONS_DIR = Path("submissions")
PRIORITIES_DIR = Path("priorities")  # the priority list, beside the wiki (#8491)
DEFAULT_EXCHANGE_DIR = Path("exchange")
"""Where the CLI writes agent prompts and answers. ``$OPENINTERPRETABILITY_EXCHANGE_DIR`` changes
it."""
REVIEWER_DRIFT_DIR = Path("data/reviewer-drift")
"""The reviewer drift panel and its runs (``scripts/reviewer_drift.py``, issue #3199). The
panel says which units are known-good, and the runs hold earlier verdicts, so the reviewer
must not read it."""
PROBE_HARDNESS_DIR = Path("data/probe-hardness")
"""The probe hardness sample and its results (``scripts/probe_hardness.py``, issue #3208).
The sample names each record, whose verdict holds the original probes and their
activations, so the reviewer must not read it."""

PROMPT_SUFFIX = ".prompt.md"
"""The end of an agent's prompt file name, e.g. ``review.prompt.md``."""
PROBES_SUFFIX = ".probes.json"
"""The end of a reviewer's answer file name: ``review.prompt.md`` is answered in
``review.probes.json``."""


def cache_file_usable(path: Path) -> bool:
    """Return whether ``path`` is a cache file that a reader can use.

    A zero-byte file is a miss, so the reader computes it again. A full disk or a killed
    run can leave such a file (#5548).

    >>> cache_file_usable(Path("/nonexistent/file.json"))
    False

    Args:
        path: The cache file to check.

    Returns:
        True when ``path`` is a file with at least one byte.
    """
    return path.is_file() and path.stat().st_size > 0


def experiments_dir(wiki_dir: Path | str) -> Path:
    """Experiment records and pages, one directory per unit: ``experiments/<slug>/``.

    Args:
        wiki_dir: Root wiki directory that holds the registry layout.

    Returns:
        Path to the ``experiments`` directory under ``wiki_dir``.

    Examples:
        >>> experiments_dir("wiki").as_posix()
        'wiki/experiments'
    """
    return Path(wiki_dir) / "experiments"


def draws_dir(wiki_dir: Path | str) -> Path:
    """Random draws the scan stopped on, one directory per unit: ``draws/<slug>/``.

    Args:
        wiki_dir: Root wiki directory that holds the registry layout.

    Returns:
        Path to the ``draws`` directory under ``wiki_dir``.

    Examples:
        >>> draws_dir("wiki").as_posix()
        'wiki/draws'
    """
    return Path(wiki_dir) / "draws"


def ledger_dir(wiki_dir: Path | str) -> Path:
    """Each draw that ``open-interpretability next --steps`` made, by day: ``ledger/<day>/``.

    Args:
        wiki_dir: Root wiki directory that holds the registry layout.

    Returns:
        Path to the ``ledger`` directory under ``wiki_dir``.

    Examples:
        >>> ledger_dir("wiki").as_posix()
        'wiki/ledger'
    """
    return Path(wiki_dir) / "ledger"


def stops_dir(wiki_dir: Path | str) -> Path:
    """Chosen units the scan stopped on, one directory per unit: ``stops/<slug>/``.

    Args:
        wiki_dir: Root wiki directory that holds the registry layout.

    Returns:
        Path to the ``stops`` directory under ``wiki_dir``.

    Examples:
        >>> stops_dir("wiki").as_posix()
        'wiki/stops'
    """
    return Path(wiki_dir) / "stops"
