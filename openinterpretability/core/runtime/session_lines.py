"""The lines that a loop echoes from a headless session: whole, and with a time (#8850).

The experiment and issue loops print each step of a session (#8420). This module holds the
two rules that the Claude Code, Antigravity and Codex streams share. A text or a tool-call
argument is echoed whole, every line of it. Each echoed line starts with the UTC time at
which the loop read its event. ``scripts/experiment-loop.sh`` stamps its own lines in the
same format, and it gives no second stamp to a line that has one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import TextIO

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # ISO 8601, UTC, to the second; experiment-loop.sh: +%FT%TZ


def utc_now() -> datetime:
    """The time now, in UTC.

    Returns:
        An aware datetime.

    Examples:
        >>> utc_now().utcoffset().total_seconds()
        0.0
    """
    return datetime.now(UTC)


def stamp(line: str, now: Callable[[], datetime] = utc_now) -> str:
    """``line`` with the UTC time first, as ``2026-12-03T14:05:12Z <line>``.

    Args:
        line: One line, with no newline.
        now: The clock; injected in tests.

    Returns:
        The stamped line.

    Examples:
        >>> stamp("session started", lambda: datetime(2026, 12, 3, 14, 5, 12, 900))
        '2026-12-03T14:05:12Z session started'
    """
    return f"{now().strftime(TIME_FORMAT)} {line}"


def block(head: str, text: str, indent: str = "") -> list[str]:
    """``text`` as whole lines: the first after ``head``, each later one after ``indent``.

    Nothing is cut. A subagent's block keeps its indent on every line, so that a reader
    can still tell a subagent's lines from the driver's.

    Args:
        head: What starts the first line, for example ``"    | "`` or ``"Bash: "``.
        text: The text; its blank first and last lines are dropped.
        indent: What starts each later line, for example ``"    | "``.

    Returns:
        One line or more. An empty ``text`` gives ``[head]``.

    Examples:
        >>> block("    | ", "Hi\\nthere\\n", "    | ")
        ['    | Hi', '    | there']
        >>> block("Bash: ", "")
        ['Bash: ']
    """
    lines = text.strip("\n").splitlines() or [""]
    return [head + lines[0], *(indent + line for line in lines[1:])]


def copy_stamped(
    source: Iterable[str], dest: TextIO, now: Callable[[], datetime] = utc_now
) -> None:
    """Copy each line of ``source`` to ``dest`` with the UTC time first (#8850).

    Args:
        source: The lines, for example a session's stderr.
        dest: Where they go; flushed after each line.
        now: The clock; injected in tests.

    Examples:
        >>> import io
        >>> out = io.StringIO()
        >>> copy_stamped(["a\\n", "b"], out, lambda: datetime(2026, 12, 3, 14, 5, 12))
        >>> out.getvalue()
        '2026-12-03T14:05:12Z a\\n2026-12-03T14:05:12Z b\\n'
    """
    for line in source:
        dest.write(stamp(line.rstrip("\n"), now) + "\n")
        dest.flush()
