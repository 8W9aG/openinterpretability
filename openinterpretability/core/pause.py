"""A pause of new experiments on this machine, for a measurement that needs a quiet machine.

``open-interpretability pause`` writes a file, ``$OPENINTERPRETABILITY_PAUSE_FILE`` (default
``~/.cache/openinterpretability/pause``). While it is there, ``open-interpretability next`` draws no
experiment, and ``scripts/experiment-loop.sh`` starts no session. Experiments that
already run go on to the end. ``open-interpretability resume`` removes the file.

A pause ends by itself at its ``until`` time, so a pause that nobody removes can't stop
the loops for ever. A file that can't be read counts as a pause that started when the
file was last written, for :data:`DEFAULT_MINUTES`.
"""

from __future__ import annotations

import getpass
import json
import os
import secrets
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

ENV = "OPENINTERPRETABILITY_PAUSE_FILE"
DEFAULT_MINUTES = 120
DEFAULT_REASON = "a measurement needs a quiet machine"
EXIT_PAUSED = 75  # EX_TEMPFAIL from sysexits.h: try again later


@dataclass(frozen=True)
class Pause:
    """Why new experiments wait, who asked for it, and until when."""

    reason: str
    by: str
    since: str  # ISO 8601, UTC
    until: str

    def describe(self) -> str:
        """One line that says why new experiments wait, and until when.

        Returns:
            Human-readable status line with the local expiry time, reason and owner.

        Examples:
            >>> p = Pause("bench", "ann", "2026-12-01T10:00:00+00:00", "2026-12-01T12:00:00+00:00")
            >>> "bench (by ann)" in p.describe()
            True
        """
        until = datetime.fromisoformat(self.until).astimezone().strftime("%H:%M")
        return (
            f"New experiments are paused until {until}: {self.reason} (by {self.by}). "
            "Run `open-interpretability resume` to continue sooner."
        )


def pause_file() -> Path:
    """``$OPENINTERPRETABILITY_PAUSE_FILE``, else ``$XDG_CACHE_HOME/openinterpretability/pause``.

    Returns:
        Path to the pause marker file.
    """
    if value := os.environ.get(ENV):
        return Path(value)
    from openinterpretability.core.legacy_names import cache_base

    return cache_base() / "pause"


def read(now: datetime | None = None) -> Pause | None:
    """The pause in force, or None. It removes a pause whose time has ended.

    Args:
        now: Reference UTC timestamp for expiry checks. Uses the current UTC time when
            ``None``.

    Returns:
        The active :class:`Pause`, or ``None`` when no active pause is set.
    """
    path = pause_file()
    now = now or datetime.now(UTC)
    try:
        data = json.loads(path.read_text())
        pause = Pause(**{k: str(data[k]) for k in ("reason", "by", "since", "until")})
        ends = datetime.fromisoformat(pause.until)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        since = datetime.fromtimestamp(path.stat().st_mtime, UTC)
        ends = since + timedelta(minutes=DEFAULT_MINUTES)
        pause = Pause("the pause file can't be read", "?", since.isoformat(), ends.isoformat())
    if ends <= now:
        with suppress(OSError):
            path.unlink()
        return None
    return pause


def origin() -> str:
    """Who sets a pause: the user, the process, the working directory and the agent, if any.

    The process is gone a second later. The directory and the agent's ID tell an agent's
    pause from the maintainer's (#6839). The agent's ID is
    ``$OPENINTERPRETABILITY_AGENT``, the variable that ``scripts/claims.py`` reads.

    Returns:
        One line, such as ``ann, process 42, in /home/ann/repo, agent agent-1a2b``.
    """
    from labinacan.config import env

    who = f"{getpass.getuser()}, process {os.getpid()}, in {os.getcwd()}"
    agent = os.environ.get(env("AGENT"), "").strip()
    return f"{who}, agent {agent}" if agent else who


def start(reason: str, minutes: float = DEFAULT_MINUTES, now: datetime | None = None) -> Pause:
    """Pause new experiments for ``minutes``, and return the pause.

    Args:
        reason: Why new experiments wait, shown to callers that check the pause.
        minutes: Duration of the pause in minutes before it expires automatically.
        now: Reference UTC timestamp for the pause start. Uses the current UTC time when
            ``None``.

    Returns:
        The newly written :class:`Pause` record.
    """
    now = now or datetime.now(UTC)
    who = origin()
    until = now + timedelta(minutes=minutes)
    pause = Pause(reason, who, now.isoformat(), until.isoformat())
    path = pause_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    unique = secrets.token_hex(4)  # pragma: no mutate, equivalent: any unique name will do
    text = json.dumps(asdict(pause), indent=1)  # pragma: no mutate, equivalent: read() parses it
    tmp = path.with_name(f".{path.name}.{unique}")
    tmp.write_text(text)
    os.replace(tmp, path)
    return pause


def stop() -> bool:
    """End the pause. Return True if there was one.

    Returns:
        True when an existing pause file was removed, else False.
    """
    try:
        pause_file().unlink()
    except FileNotFoundError:
        return False
    return True
