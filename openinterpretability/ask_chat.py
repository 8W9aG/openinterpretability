"""The OpenAI chat format, for a provider with no Messages endpoint such as Groq (#10093).

:mod:`openinterpretability.ask_direct` works in the Messages format. These functions translate
a request and its response, so that every other module sees one format.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openinterpretability.providers import Provider

LONGEST_WAIT = 300.0  # seconds that a `retry-after` header can ask for


def request(provider: Provider, body: dict) -> dict:
    """Translate a Messages request into a chat request.

    Args:
        provider: The provider profile, for its reasoning effort.
        body: The Messages request. Its ``output_config.effort``, when set, replaces the
            profile's reasoning effort (#12843).

    Returns:
        The chat request.

    Examples:
        >>> from openinterpretability.providers import Provider
        >>> body = {"model": "m", "max_tokens": 9, "system": "S", "messages": []}
        >>> request(Provider("g", "m", "K"), body)
        {'model': 'm', 'messages': [{'role': 'system', 'content': 'S'}], 'max_completion_tokens': 9}
    """
    messages = [{"role": "system", "content": body["system"]}, *body["messages"]]
    chat = {"model": body["model"], "messages": messages,
            "max_completion_tokens": body["max_tokens"]}  # fmt: skip
    effort = body.get("output_config", {}).get("effort") or provider.reasoning_effort
    return chat | ({"reasoning_effort": effort} if effort else {})


def response(reply: dict) -> dict:
    """Translate a chat response into a Messages response.

    Args:
        reply: The chat response.

    Returns:
        The Messages response, with cached input counted apart from the rest.

    Raises:
        ValueError: The response holds no choice.

    Examples:
        >>> response({"choices": [{"message": {"content": "hi"}}]})["content"]
        [{'type': 'text', 'text': 'hi'}]
    """
    if not reply.get("choices"):
        raise ValueError("the response holds no choice")
    used = reply.get("usage") or {}
    cached = (used.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    usage = {"input_tokens": (used.get("prompt_tokens") or 0) - cached,
             "cache_read_input_tokens": cached,
             "output_tokens": used.get("completion_tokens") or 0}  # fmt: skip
    text = reply["choices"][0]["message"].get("content") or ""
    return {"content": [{"type": "text", "text": text}], "usage": usage}


def wait(headers: Mapping[str, str] | None, pause: float) -> float:
    """The seconds to wait before the next try: what ``retry-after`` asks for, or ``pause``.

    Args:
        headers: The headers of the refused request.
        pause: The wait when the provider asks for none.

    Returns:
        The seconds, at most :data:`LONGEST_WAIT`.

    Examples:
        >>> wait({"retry-after": "2.5"}, 15.0), wait({}, 15.0), wait({"retry-after": "9999"}, 1.0)
        (2.5, 15.0, 300.0)
        >>> wait({"retry-after": "Wed, 09 Dec 2026 01:00:00 GMT"}, 15.0)
        15.0
    """
    try:
        return min(max(float((headers or {}).get("retry-after", pause)), 0.0), LONGEST_WAIT)
    except ValueError:  # a date, which only some servers send
        return pause
