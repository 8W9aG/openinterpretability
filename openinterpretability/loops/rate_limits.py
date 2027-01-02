"""When a loop's failure is a provider's rate or usage limit, and how long the loop waits.

Split from :mod:`openinterpretability.loops.experiment_loop`, which re-exports both names.
"""

from __future__ import annotations

import re

BACKOFF_MINUTES = (1, 5, 15)  # waits after a provider's rate or usage limit; then stop
_LIMIT_WORDS = ("rate limit", "ratelimit", "usage limit", "overloaded", "quota")
_HTTP_429 = re.compile(r"\b429\b")  # standalone status code, not digits inside a hash (#15153)
NETWORK_BACKOFF_MINUTES = (1, 5, 15, 30, 60)  # waits while GitHub can't be reached; then stop
GITHUB_UNAVAILABLE = "github is unavailable"
"""The words of an error that a failed GitHub API call raises, such as an HTTP 504 (#12446)."""
_NETWORK_WORDS = (
    GITHUB_UNAVAILABLE,
    "could not read from remote repository",
    "and the repository exists",  # the last line of git's message, which a LoopError keeps
    "could not resolve host",
    "connection reset",
    "connection timed out",
    "connection refused",
    "ssh: connect to host",
)


def is_rate_limit(exc: BaseException) -> bool:
    """True if ``exc``, or an exception it was raised from, is a provider's rate or usage limit.

    Args:
        exc: The failure of one experiment.

    Returns:
        Whether a word of a rate or usage limit is in its name or text, or its causes'.

    Examples:
        >>> is_rate_limit(RuntimeError("HTTP 429")), is_rate_limit(ValueError("bad JSON"))
        (True, False)
    """
    seen: BaseException | None = exc
    while seen is not None:
        text = f"{type(seen).__name__} {seen}".lower()
        if any(word in text for word in _LIMIT_WORDS) or _HTTP_429.search(text):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def is_network_error(exc: BaseException) -> bool:
    """True if ``exc``, or an exception it was raised from, says that a host can't be reached.

    A short outage of GitHub's SSH made every ``git fetch`` of a loop fail, and the failures
    stopped the loop (#11895). Such a failure is a wait, not a failed experiment.

    Args:
        exc: The failure of one experiment.

    Returns:
        Whether a word of a network failure is in its text, or its causes'.

    Examples:
        >>> is_network_error(RuntimeError("fatal: Could not read from remote repository."))
        True
        >>> is_network_error(ValueError("bad JSON"))
        False
    """
    seen: BaseException | None = exc
    while seen is not None:
        if any(word in str(seen).lower() for word in _NETWORK_WORDS):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


_STALE_SCHEMA_ERRORS = frozenset({"extra_forbidden", "literal_error", "union_tag_invalid"})


def needs_newer_code(exc: BaseException) -> bool:
    """True if ``exc``, or an exception it was raised from, says main's records need newer code.

    A PR that adds a field, literal value, or union variant makes older code refuse new
    records. Pydantic then reports ``extra_forbidden``, ``literal_error``, or
    ``union_tag_invalid`` for ``AuditRecord``, and every draw fails (#12374, #15144).

    Args:
        exc: The failure of one draw.

    Returns:
        Whether an ``AuditRecord`` schema-evolution validation error is in the chain.

    Examples:
        >>> from pydantic import BaseModel, ConfigDict
        >>> class AuditRecord(BaseModel):
        ...     model_config = ConfigDict(extra="forbid")
        >>> try:
        ...     AuditRecord(new_field=1)
        ... except ValueError as error:
        ...     needs_newer_code(error), needs_newer_code(ValueError("bad"))
        (True, False)
    """
    from pydantic import ValidationError

    seen: BaseException | None = exc
    while seen is not None:
        if (
            isinstance(seen, ValidationError)
            and seen.title == "AuditRecord"
            and any(error["type"] in _STALE_SCHEMA_ERRORS for error in seen.errors())
        ):
            return True
        seen = seen.__cause__ or seen.__context__
    return False
