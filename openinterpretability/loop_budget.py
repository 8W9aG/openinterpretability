"""Spending caps for ``open-interpretability loop`` (#3512).

Each iteration of the loop writes its own costs ledger, ``logs/loop/<stamp>.costs.jsonl``
(:func:`costs_ledger`). Between iterations the loop adds up the dollars that the ledgers
report, with the sum that ``open-interpretability costs --usd`` prints
(:func:`~openinterpretability.cli_costs.reported_usd`). It stops when a cap is reached:

- ``--budget``: the dollars in this loop's own ledgers.
- ``--daily-budget``: the dollars in every loop's logs from today, UTC (:func:`todays_logs`).
  These are the files that ``scripts/experiment-loop.sh``'s ``todays_logs`` reads, so one
  daily cap counts the shell loops and these loops together.

The check runs between iterations, never during one. So the experiment that crosses a cap
still finishes and posts. Calls with no price are not counted, and the loop warns about them.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.core.costs import LEDGER_ENV

LEDGER_SUFFIX = ".costs.jsonl"


def ledger_path(log: Path) -> Path:
    """The costs ledger beside an iteration's log.

    Args:
        log: The iteration's log, ``<stamp>.log``.

    Returns:
        ``<stamp>.costs.jsonl`` in the same folder.

    Examples:
        >>> ledger_path(Path("logs/loop/20261214T101500Z.log")).as_posix()
        'logs/loop/20261214T101500Z.costs.jsonl'
    """
    return log.with_suffix(LEDGER_SUFFIX)


@contextmanager
def costs_ledger(path: Path) -> Iterator[None]:
    """Send every command's costs to ``path`` while the block runs, then restore the old value.

    The loop's commands run in this process and append when they close (``cli.py``). The
    model worker gets this environment with each request, and ``ask`` sessions inherit it.

    Args:
        path: The ledger for this iteration.

    Yields:
        Nothing. ``$OPENINTERPRETABILITY_COSTS_LOG`` is ``path`` until the block ends.

    Examples:
        >>> before = os.environ.get(LEDGER_ENV)
        >>> with costs_ledger(Path("logs/loop/x.costs.jsonl")):
        ...     os.environ[LEDGER_ENV]
        'logs/loop/x.costs.jsonl'
        >>> os.environ.get(LEDGER_ENV) == before
        True
    """
    old = os.environ.get(LEDGER_ENV)
    os.environ[LEDGER_ENV] = str(path)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(LEDGER_ENV, None)
        else:
            os.environ[LEDGER_ENV] = old


def todays_logs(log_dir: Path, day: str) -> tuple[list[Path], list[Path]]:
    """Every loop's ledgers and session results from ``day``, in ``log_dir``.

    The patterns are the ones of ``todays_logs`` in ``scripts/experiment-loop.sh``. Change
    both together.

    Args:
        log_dir: The loops' log folder, ``logs/loop/``.
        day: The UTC day, as ``YYYYMMDD``.

    Returns:
        The ledgers, and the ``claude -p`` session results of the shell loops.

    Examples:
        >>> d = Path(getfixture("tmp_path"))
        >>> for name in ("20261214T0100Z.costs.jsonl", "20261214T0200Z-1.json",
        ...              "20261214T0200Z.log", "20261213T2300Z.costs.jsonl"):
        ...     _ = (d / name).write_text("")
        >>> [[p.name for p in found] for found in todays_logs(d, "20261214")]
        [['20261214T0100Z.costs.jsonl'], ['20261214T0200Z-1.json']]
    """
    ledgers = sorted(log_dir.glob(f"{day}T*{LEDGER_SUFFIX}"))
    sessions = sorted(log_dir.glob(f"{day}T*-[0-9]*.json"))
    return ledgers, sessions


def spent(ledgers: Sequence[Path], sessions: Sequence[Path] = ()) -> tuple[float, int]:
    """The dollars that the ledgers and sessions report, and the count of unpriced ones.

    Args:
        ledgers: Costs ledgers. A missing one counts as empty.
        sessions: ``claude -p --output-format json`` results. An unreadable one is skipped.

    Returns:
        The dollars, and the count of calls and sessions with no price.

    Examples:
        >>> ledger = Path(getfixture("tmp_path")) / "a.costs.jsonl"
        >>> _ = ledger.write_text('{"llm_calls": [{"cost_usd": 1.5}, {"cost_usd": null}]}')
        >>> spent([ledger])
        (1.5, 1)
    """
    from openinterpretability.cli_costs import read_ledger, read_session, reported_usd

    found = [s for s in (read_session(p) for p in sessions) if s is not None]
    return reported_usd(read_ledger(ledgers), found)


def utc_day() -> str:
    """Today in UTC, in the form of the log stamps.

    Returns:
        The day as ``YYYYMMDD``.

    Examples:
        >>> day = utc_day()
        >>> len(day), day.isdigit()
        (8, True)
    """
    return datetime.now(UTC).strftime("%Y%m%d")


@dataclass(frozen=True)
class Budget:
    """The loop's spending caps, in US dollars. None means no cap."""

    total: float | None = None  # --budget: this loop's own ledgers
    daily: float | None = None  # --daily-budget: every loop's logs from today (UTC)

    def reason(self, own: list[Path], log_dir: Path, day: str | None = None) -> str | None:
        """Why the loop must stop before its next iteration, or None to go on.

        The total cap is checked only after the loop has run an iteration, as in
        ``scripts/experiment-loop.sh``. A warning goes to stderr when unpriced calls are
        left out of a sum.

        Args:
            own: This loop's ledgers, one per iteration so far.
            log_dir: The loops' log folder, for the daily cap.
            day: The UTC day as ``YYYYMMDD``. Default: today.

        Returns:
            The reason, such as "this loop spent $5.0000, at or over --budget $5", or None.

        Examples:
            >>> d = Path(getfixture("tmp_path"))
            >>> own = d / "20261214T0100Z.costs.jsonl"
            >>> _ = own.write_text('{"llm_calls": [{"cost_usd": 5.0}]}')
            >>> Budget(total=5).reason([own], d, "20261214")
            'this loop spent $5.0000, at or over --budget $5'
            >>> Budget(total=6).reason([own], d, "20261214") is None
            True
            >>> Budget(daily=4).reason([], d, "20261214")
            'loops spent $5.0000 today (UTC), at or over --daily-budget $4'
        """
        if self.total is not None and own:
            dollars, unpriced = spent(own)
            _warn(unpriced)
            if dollars >= self.total:
                return f"this loop spent ${dollars:.4f}, at or over --budget ${self.total:g}"
        if self.daily is not None:
            dollars, unpriced = spent(*todays_logs(log_dir, day or utc_day()))
            _warn(unpriced)
            if dollars >= self.daily:
                return (f"loops spent ${dollars:.4f} today (UTC), at or over "
                        f"--daily-budget ${self.daily:g}")  # fmt: skip
        return None


def _warn(unpriced: int) -> None:
    """Say on stderr that ``unpriced`` calls or sessions are not in the sum, if any.

    Args:
        unpriced: The count of calls or sessions with no price.
    """
    if unpriced:
        print(f"warning: the budget skips {unpriced} unpriced calls or sessions",
              file=sys.stderr, flush=True)  # fmt: skip
