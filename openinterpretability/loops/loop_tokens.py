"""Tokens per loop session, per landed experiment and per merged issue (#8393).

Each session of ``scripts/experiment-loop.sh`` writes its ``claude --output-format json``
result to ``logs/loop/<stamp>-<i>.json``. The result's ``modelUsage`` gives the tokens of
every model that the session used, its subagents included. The reply ends with a
``RESULT:`` line, which says what the session landed. This module adds them up, so that
loops can be compared by tokens per outcome, not by tokens per day.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.sessions.claude_sessions import result_line

FIELDS = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens", "outputTokens")


@dataclass(frozen=True)
class SessionTokens:
    """One session's requests, its tokens by kind, and what it landed."""

    name: str
    requests: int
    input: int
    cache_read: int
    cache_write: int
    output: int
    outcome: str  # "experiment", "issue" or "none"

    @property
    def total(self) -> int:
        """Every token the session read or wrote.

        Examples:
            >>> SessionTokens("a", 1, 1, 20, 300, 4000, "none").total
            4321
        """
        return self.input + self.cache_read + self.cache_write + self.output

    def line(self) -> str:
        """One line for the loop's log.

        Returns:
            The session's name, outcome, requests and tokens, in thousands.

        Examples:
            >>> SessionTokens("a.json", 3, 1000, 50000, 2000, 500, "issue").line()
            'a.json: issue, 3 requests, 53.5k tokens (cache read 50.0k, write 2.0k, output 0.5k)'
        """
        return (f"{self.name}: {self.outcome}, {self.requests} requests, {_k(self.total)} tokens "
                f"(cache read {_k(self.cache_read)}, write {_k(self.cache_write)}, "
                f"output {_k(self.output)})")  # fmt: skip


def _k(n: int) -> str:
    """A token count in thousands.

    Args:
        n: The tokens.

    Returns:
        The count, for example ``"53.5k"``.
    """
    return f"{n / 1000:.1f}k"


def outcome(result: str | None) -> str:
    """What a session's ``RESULT:`` line says it landed.

    Args:
        result: The line without its prefix, or None when the reply had none.

    Returns:
        ``"issue"`` for a merged issue (``#<n> <PR url> merged``), ``"experiment"`` for an
        experiment with a PR (auto-merge lands it), else ``"none"``.

    Examples:
        >>> outcome("#8393 https://x/pull/1 merged"), outcome("#8393 https://x/pull/1 open")
        ('issue', 'none')
        >>> outcome("a/L1/N2-positive VERIFIED https://x/pull/3 open"), outcome("none paused")
        ('experiment', 'none')
        >>> outcome(None)
        'none'
    """
    if not result:
        return "none"
    words = result.split()
    if words[0] == "none":
        return "none"
    if words[0].startswith("#"):
        return "issue" if words[-1] == "merged" else "none"
    return "experiment" if any("/pull/" in w for w in words) else "none"


def read_session(path: Path) -> SessionTokens | None:
    """One session's tokens, from its JSON result; None when the file can't be read.

    Args:
        path: The ``claude --output-format json`` result.

    Returns:
        The tokens summed over every model in ``modelUsage``.

    Examples:
        >>> path = Path(getfixture("tmp_path")) / "x-1.json"
        >>> _ = path.write_text(json.dumps({"result": "RESULT: none x", "num_turns": 2,
        ...     "modelUsage": {"a": {"outputTokens": 3}, "b": {"outputTokens": 4}}}))
        >>> s = read_session(path)
        >>> s.requests, s.output, s.outcome, read_session(path.with_name("no.json"))
        (2, 7, 'none', None)
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    usage = data.get("modelUsage") or {}
    sums = [sum(int(m.get(f, 0)) for m in usage.values()) for f in FIELDS]
    kind = outcome(result_line(str(data.get("result", ""))))  # pragma: no mutate, no RESULT
    return SessionTokens(path.name, int(data.get("num_turns", 0)), *sums, kind)


def session_files(paths: list[Path]) -> list[Path]:
    """The session results in ``paths``: files as given, and each folder's ``*-<i>.json``.

    Args:
        paths: Files and folders, such as ``logs/loop``.

    Returns:
        The files, folders' files sorted by name.

    Examples:
        >>> folder = Path(getfixture("tmp_path"))
        >>> for name in ("b-2.json", "a-1.json", "a-1.costs.jsonl", "notes.json"):
        ...     _ = (folder / name).write_text("{}")
        >>> [p.name for p in session_files([folder])]
        ['a-1.json', 'b-2.json']
    """
    out: list[Path] = []
    for path in paths:
        out += sorted(path.glob("*-[0-9]*.json")) if path.is_dir() else [path]
    return out


def summary(sessions: list[SessionTokens]) -> list[str]:
    """The totals: all sessions, each landed experiment, each merged issue, and the rest.

    Args:
        sessions: The sessions to sum.

    Returns:
        Lines to print. A session that landed nothing gets its own line, since its result
        doesn't say which loop it ran in.

    Examples:
        >>> s = [SessionTokens("a", 2, 0, 900, 100, 0, "issue"),
        ...      SessionTokens("b", 1, 0, 1000, 0, 0, "none")]
        >>> summary(s)  # doctest: +NORMALIZE_WHITESPACE
        ['2 sessions, 3 requests, 2.0k tokens', 'per merged issue (1): 1.0k tokens',
         'landed nothing (1): 1.0k tokens']
    """
    total = sum(s.total for s in sessions)
    lines = [f"{len(sessions)} sessions, {sum(s.requests for s in sessions)} requests, "
             f"{_k(total)} tokens"]  # fmt: skip
    labels = (("experiment", "per landed experiment"), ("issue", "per merged issue"),
              ("none", "landed nothing"))  # fmt: skip
    for kind, label in labels:
        mine = [s.total for s in sessions if s.outcome == kind]
        if mine:
            # A total for sessions that landed nothing, else a mean per outcome.
            each = sum(mine) if kind == "none" else sum(mine) // len(mine)  # pragma: no mutate
            lines.append(f"{label} ({len(mine)}): {_k(each)} tokens")
    return lines
