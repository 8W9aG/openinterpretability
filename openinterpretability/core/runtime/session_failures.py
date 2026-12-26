"""Sessions that a model refused or that failed to authenticate (#15753).

A refusal (``stop_reason == "refusal"`` or policy text) and a persistent 401 or 403 are not
transient. A retry on the same harness repeats them. So a loop must stop the session, log
the reason, and use the next harness in :data:`HARNESS_ORDER`.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HARNESS_ORDER = ("agy", "codex", "claude")  # the one place of the preference order (#15752)
REFUSAL, AUTH = "refusal", "auth"
ASK_EXIT = 3  # `ask` exits with this on a refusal or an authentication error
FAILURES_LOG = "failures.jsonl"  # in the loop's log folder
REFUSAL_TEXT = re.compile(
    r"(violates? (our|the) (usage|acceptable use) polic|usage policy|can(?:no|')t (?:help|assist) "
    r"with (?:that|this) request|safety (?:system|filter)s?|content policy)",
    re.IGNORECASE,
)
AUTH_TEXT = re.compile(
    r"(invalid api key|invalid x-api-key|authentication[_ ]error|failed to authenticate|"
    r"please run /login|oauth token (?:has )?expired|\b40[13]\b.*(?:unauthori[sz]ed|forbidden))",
    re.IGNORECASE,
)
AUTH_STATUSES = (401, 403)


def _event(result: Path) -> dict[str, Any]:
    """The session's JSON result, or an empty dict when it is missing or not an object.

    Args:
        result: The session's JSON result file.

    Returns:
        The result as a dict.
    """
    try:
        data = json.loads(result.read_bytes())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def classify(result: Path, log: Path | None = None) -> tuple[str, str] | None:
    """Tell whether a finished session ended on a refusal or an authentication error.

    Args:
        result: The session's JSON result.
        log: The session's stderr log, read when the result says nothing.

    Returns:
        ``(kind, detail)`` with kind ``refusal`` or ``auth``, or None.

    Examples:
        >>> folder = Path(getfixture("tmp_path"))
        >>> path = folder / "r.json"
        >>> _ = path.write_text('{"stop_reason": "refusal", "result": "No."}')
        >>> classify(path)
        ('refusal', 'stop_reason is refusal')
        >>> _ = path.write_text('{"is_error": true, "api_error_status": 401, "result": "x"}')
        >>> classify(path)
        ('auth', 'HTTP 401')
        >>> _ = path.write_text('{"is_error": false, "result": "fine, RESULT: none x"}')
        >>> classify(path) is None
        True
    """
    data = _event(result)
    if data.get("stop_reason") == "refusal":
        return REFUSAL, "stop_reason is refusal"
    failed = bool(data.get("is_error"))
    if failed and data.get("api_error_status") in AUTH_STATUSES:
        return AUTH, f"HTTP {data['api_error_status']}"
    text = str(data.get("result", ""))  # pragma: no mutate, equivalent: no phrase matches "None"
    if failed and AUTH_TEXT.search(text):
        return AUTH, _first_line(text)
    if failed and REFUSAL_TEXT.search(text):
        return REFUSAL, _first_line(text)
    if not data and log is not None:  # a session that wrote no result: read its stderr
        try:
            err = log.read_text(errors="replace")
        except OSError:
            return None
        if AUTH_TEXT.search(err):
            return AUTH, "stderr names an authentication error"
    return None


def _first_line(text: str) -> str:
    """The first line of ``text``, at most 200 characters.

    Args:
        text: The text.

    Returns:
        Its first line, cut to 200 characters.

    Examples:
        >>> _first_line("a\\nb"), len(_first_line("x" * 500))
        ('a', 200)
    """
    return (text.strip().splitlines() or [""])[0][:200]


def next_harness(current: str, installed: tuple[str, ...] | list[str]) -> str | None:
    """The harness after ``current`` in :data:`HARNESS_ORDER` that is installed.

    Args:
        current: The harness that failed.
        installed: The harnesses that can run here.

    Returns:
        The next harness, or None when none is left after ``current``.

    Examples:
        >>> next_harness("agy", ["agy", "claude"]), next_harness("claude", ["agy", "claude"])
        ('claude', None)
        >>> next_harness("other", ["agy"]) is None
        True
    """
    if current not in HARNESS_ORDER:
        return None
    after = HARNESS_ORDER[HARNESS_ORDER.index(current) + 1 :]
    return next((name for name in after if name in installed), None)


def record(log_dir: Path, kind: str, detail: str, harness: str, driver: str = "") -> Path:
    """Append one structured line about a failed session to ``failures.jsonl``.

    Args:
        log_dir: The loop's log folder (``logs/loop``).
        kind: ``refusal`` or ``auth``.
        detail: What the session said.
        harness: The harness that ran it.
        driver: Its model, or "".

    Returns:
        The file.

    Examples:
        >>> folder = Path(getfixture("tmp_path"))
        >>> path = record(folder, "auth", "HTTP 401", "agy")
        >>> json.loads(path.read_text())["kind"]
        'auth'
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / FAILURES_LOG
    row = {"time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": kind,
           "detail": detail, "harness": harness, "driver": driver}  # fmt: skip
    with open(path, "a") as out:
        out.write(json.dumps(row) + "\n")
    return path
