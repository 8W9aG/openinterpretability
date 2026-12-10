"""When a loop's failure is a provider's rate or usage limit, and how long the loop waits.

Split from :mod:`openinterpretability.experiment_loop`, which re-exports both names.
"""

from __future__ import annotations

BACKOFF_MINUTES = (1, 5, 15)  # waits after a provider's rate or usage limit; then stop
_LIMIT_WORDS = ("rate limit", "ratelimit", "usage limit", "429", "overloaded", "quota")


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
        if any(word in text for word in _LIMIT_WORDS):
            return True
        seen = seen.__cause__ or seen.__context__
    return False
