"""Answer a reviewer prompt with one API call, with no Claude Code session (#9948).

A reviewer reads one self-contained prompt and writes one JSON object, so it needs no tools.
:func:`answer` sends the prompt to the provider's Messages endpoint and checks the answer
against the schema. Then it writes the answer and its usage file where a session would. An
invalid answer is asked for once more, with the error.

The call sends only the prompt file. For a token check it also sends the reviewer's own
probes, which the check asks it to rewrite. So the reviewer can read no other file.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable

    from openinterpretability.providers import Provider

MAX_TOKENS = 64_000  # an answer and its reasoning: up to 33,600 tokens on a real prompt (#10080)
TIMEOUT = 900  # seconds for one call, which took 1.5 to 3.5 minutes on a real prompt
ANSWERS = 2  # the first answer, and one more when it is invalid
TRIES = 4  # calls for one answer, when the provider is busy
BUSY = frozenset({408, 409, 429, 500, 502, 503, 504, 529})  # worth another try
PAUSE = 15.0  # seconds before the second try; each later pause is twice as long
HEADERS = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
KEY_HEADER, BEARER_HEADER = "x-api-key", "authorization"  # providers read one or the other
ONLY_JSON = "Reply with the JSON object only. Use no code fence and no other text."
RESPONSE = re.compile(r"\n# Response\n\nWrite a JSON object[^`]*`([^`]+)`\.\s*\Z")


class DirectError(RuntimeError):
    """The provider gave no valid answer, so the caller can use a session instead."""


def supported(provider: Provider) -> bool:
    """Whether ``provider`` has a Messages endpoint of its own to call.

    Args:
        provider: The provider profile.

    Returns:
        False for Claude Code's own login, for a profile behind a local proxy, and for an
        address that is not HTTPS, because the call carries the API key.

    Examples:
        >>> from openinterpretability.providers import Provider
        >>> supported(Provider("a", "m", "K", base_url="https://x"))
        True
        >>> supported(Provider("a", "m", "K"))
        False
    """
    return provider.base_url.startswith("https://") and not provider.proxy_config


def split_prompt(text: str) -> tuple[str, str, Path]:
    """Split a prompt file into its system part, its task and its answer's path.

    Args:
        text: The file that ``agents.base.LLMAgent.render_prompt`` wrote.

    Returns:
        ``(system, task, answer path)``.

    Raises:
        DirectError: The text has no system part or names no answer file.

    Examples:
        >>> text = ("# System\\n\\nBe strict.\\n\\n# Response schema\\n\\nS\\n\\n"
        ...         "# Prompt\\n\\nP\\n\\n# Response\\n\\n"
        ...         "Write a JSON object matching the schema above to `a.json`.\\n")
        >>> split_prompt(text)
        ('Be strict.', '# Response schema\\n\\nS\\n\\n# Prompt\\n\\nP', PosixPath('a.json'))
    """
    found = RESPONSE.search(text)
    system, schema, rest = text.removeprefix("# System\n\n").partition("\n# Response schema\n")
    if found is None or not schema:
        raise DirectError("the prompt has no system part or names no answer file")
    task = rest[: rest.rindex("\n# Response\n")]
    return system.strip(), f"# Response schema\n{task}".strip(), Path(found[1])


def answer(
    provider: Provider,
    prompt: Path,
    send: Callable[[Provider, dict], dict] | None = None,
) -> Path:
    """Have ``provider`` answer the reviewer prompt ``prompt``, and write the answer.

    Args:
        provider: The provider profile.
        prompt: The prompt file.
        send: Sends one request body and returns the response; :func:`post` by default.

    Returns:
        The answer file's path. Its usage file is next to it.

    Raises:
        DirectError: The provider failed, or no answer was valid.
    """
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.core.costs import ExternalUsage, usage_path

    send = send or post
    system, task, path = split_prompt(prompt.read_text())
    earlier = ExternalUsage()  # no request yet
    if path.is_file():  # a token check: the reviewer rewrites its own probes
        task += f"\n\n# Your current answer\n\n{path.read_text()}"
        if usage_path(path).is_file():
            earlier = ExternalUsage.model_validate_json(usage_path(path).read_text())
    messages = [{"role": "user", "content": f"{task}\n\n{ONLY_JSON}"}]
    model = provider.model.partition("[")[0]  # `[1m]` is Claude Code's own suffix
    requests = list(earlier.per_request)
    problem = ""  # pragma: no mutate, equivalent: each invalid answer sets it
    for _ in range(ANSWERS):
        body = {"model": model, "max_tokens": MAX_TOKENS, "system": system, "messages": messages}
        reply = send(provider, body)
        requests.append(_tokens(reply))
        text = "".join(b["text"] for b in reply.get("content") or [] if b["type"] == "text")
        try:
            probes = ProbeSet.model_validate_json(json_object(text))
        except ValidationError as exc:
            problem = str(exc)
            messages = [
                *messages,
                {"role": "assistant", "content": text or "(no text)"},
                {"role": "user", "content": f"That answer is invalid:\n{problem}\n\n{ONLY_JSON}"},
            ]
            continue
        path.write_text(probes.model_dump_json(indent=2) + "\n")
        # Keep the blocked reads of an earlier session: `review --probes` must still refuse them.
        blocked = earlier.forbidden_reads
        source = f"direct:{provider.name}"
        usage = ExternalUsage.of(requests, model=model, source=source, forbidden_reads=blocked)
        usage_path(path).write_text(usage.model_dump_json(indent=2) + "\n")
        return path
    raise DirectError(f"{provider.name} gave {ANSWERS} invalid answers: {problem}")


def _tokens(reply: dict):
    """The tokens of one call, from its response.

    Args:
        reply: The response of the Messages API.

    Returns:
        A :class:`~openinterpretability.core.costs.RequestUsage`.
    """
    from openinterpretability.core.costs import RequestUsage

    used = reply.get("usage") or {}
    return RequestUsage(
        input_tokens=used.get("input_tokens") or 0,
        cache_read_tokens=used.get("cache_read_input_tokens") or 0,
        cache_write_5m_tokens=used.get("cache_creation_input_tokens") or 0,
        output_tokens=used.get("output_tokens") or 0,
    )


def json_object(text: str) -> str:
    """The text from the first brace to the last one, or ``text`` when there is none.

    Args:
        text: The model's reply.

    Returns:
        The JSON object, without a code fence or words around it.

    Examples:
        >>> json_object('Here it is: {"a": 1}"'), json_object("none")
        ('{"a": 1}', 'none')
    """
    found = re.search(r"\{.*\}", text, re.DOTALL)
    return found[0] if found else text


def post(
    provider: Provider,
    body: dict,
    open_url: Callable | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Send ``body`` to the provider's Messages endpoint, and try again when it is busy.

    Args:
        provider: The provider profile.
        body: The request.
        open_url: Opens a request; ``urllib.request.urlopen`` by default.
        sleep: Waits between tries.

    Returns:
        The response.

    Raises:
        DirectError: There is no HTTPS endpoint or no key, or the request was refused, or
            every try failed.
    """
    from openinterpretability import providers

    open_url = open_url or urllib.request.urlopen  # noqa: S310 - HTTPS only, see below
    if not supported(provider):
        raise DirectError(f"{provider.name} has no HTTPS endpoint of its own")
    secret = providers.key(provider)
    if not secret:
        raise DirectError(f"no API key for {provider.name}")
    headers = HEADERS | {KEY_HEADER: secret, BEARER_HEADER: f"Bearer {secret}"}
    url = f"{provider.base_url.removesuffix('/')}/v1/messages"
    problem = ""  # pragma: no mutate, equivalent: each failed try sets it
    for attempt in range(TRIES):
        if attempt:
            sleep(PAUSE * 2 ** (attempt - 1))
        data = json.dumps(body).encode()
        request = urllib.request.Request(url, data, headers)  # noqa: S310 - HTTPS, checked above
        try:
            with open_url(request, timeout=TIMEOUT) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as exc:
            problem = f"HTTP {exc.code}"
            if exc.code not in BUSY:
                break
        except (OSError, ValueError) as exc:  # no connection, a timeout, or a cut-off reply
            problem = str(exc) or type(exc).__name__
    raise DirectError(f"{provider.name}: {problem}")


def direct_review(args: list[str]) -> str | None:
    """Answer an ``ask`` command for the reviewer with one API call (#9948).

    Args:
        args: The ``ask`` command's arguments.

    Returns:
        The model to record, or None when a session has to answer: another agent, a provider
        with no endpoint of its own, or a call that failed.

    Examples:
        >>> direct_review("uv run open-interpretability ask --provider muse --agent x p".split())
    """
    from openinterpretability import experiment_loop as el
    from openinterpretability import providers
    from openinterpretability.cli_loop import _asked_model

    if args[args.index("--agent") + 1] != "neuron-reviewer":
        return None
    name = args[args.index("--provider") + 1]
    provider = providers.load(name)
    if not supported(provider):
        return None
    try:
        path = answer(provider, Path(args[-1]))
    except DirectError as exc:
        el.say(f"the direct call failed, so a session answers: {exc}")
        return None
    el.say(f"{name} answered {path} with a direct call")
    return _asked_model(name)
