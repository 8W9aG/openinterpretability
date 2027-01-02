"""Answer a reviewer prompt with one API call, with no Claude Code session (#9948).

A reviewer reads one self-contained prompt and writes one JSON object, so it needs no tools.
:func:`answer` sends the prompt to the provider's Messages endpoint and checks the answer
against the schema. Then it writes the answer and its usage file where a session would. An
invalid answer is asked for once more, with the error.

The call sends only the prompt file. For a token check it also sends the reviewer's own
probes, which the check asks it to rewrite. So the reviewer can read no other file.
"""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.sessions import ask_chat

if TYPE_CHECKING:
    from collections.abc import Callable

    from openinterpretability.sessions.providers import Provider

MAX_TOKENS = 64_000  # an answer and its reasoning: up to 33,600 tokens on a real prompt (#10080)
TIMEOUT = 900  # seconds for one call, which took 1.5 to 3.5 minutes on a real prompt
ANSWERS = 2  # the first answer, and one more when it is invalid
TRIES = 4  # calls for one answer, when the provider is busy
BUSY = frozenset({408, 409, 429, 500, 502, 503, 504, 529})  # worth another try
PAUSE = 15.0  # seconds before the second try; each later pause is twice as long
HEADERS = {
    "content-type": "application/json",
    "anthropic-version": "2023-06-01",
    "user-agent": "open-interpretability",
}
MESSAGES_PATH, CHAT_PATH = "messages", "chat/completions"
KEY_HEADER, BEARER_HEADER = "x-api-key", "authorization"  # providers read one or the other
ONLY_JSON = "Reply with the JSON object only. Use no code fence and no other text."
# The last section of a prompt, also of a revision (`ask_mock_review.TASK`). It names the answer.
RESPONSE = re.compile(r"\n# Response\n\nWrite [^`]*`([^`]+)`\.\s*\Z")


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
        >>> from openinterpretability.sessions.providers import Provider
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


def valid(provider: Provider, system: str, messages: list[dict], check: Callable[[str], object],
          send: Callable[[Provider, dict], dict] | None = None, effort: str = ""):  # fmt: skip
    """Ask ``provider`` until ``check`` accepts its answer, at most :data:`ANSWERS` times.

    Args:
        provider: The provider profile.
        system: The system prompt.
        messages: The conversation so far, which ends with the user's message. The answer and
            any correction are added to it.
        check: Reads the answer's JSON text, and raises ``ValueError`` when it is invalid.
        send: Sends one request body and returns the response; :func:`post` by default.
        effort: The reasoning effort to ask for (``output_config.effort``), or "" for the
            provider's default.

    Returns:
        ``(what check returned, the tokens of each call)``.

    Raises:
        DirectError: The provider failed, or no answer was valid.
    """
    send = send or post
    model = provider.model.partition("[")[0]  # `[1m]` is Claude Code's own suffix
    limit = provider.max_tokens or MAX_TOKENS
    requests = []
    problem = ""  # pragma: no mutate, equivalent: each invalid answer sets it
    for _ in range(ANSWERS):
        body = {"model": model, "max_tokens": limit, "system": system,
                "messages": [*messages]}  # fmt: skip
        if effort:
            body["output_config"] = {"effort": effort}
        reply = send(provider, body)
        requests.append(_tokens(reply))
        text = "".join(b["text"] for b in reply.get("content") or [] if b["type"] == "text")
        messages.append({"role": "assistant", "content": text or "(no text)"})
        try:
            return check(json_object(text)), requests
        except ValueError as exc:  # pydantic's ValidationError is one too
            problem = str(exc)
        again = f"That answer is invalid:\n{problem}\n\n{ONLY_JSON}"
        messages.append({"role": "user", "content": again})
    raise DirectError(f"{provider.name} gave {ANSWERS} invalid answers: {problem}")


def answer(
    provider: Provider,
    prompt: Path,
    send: Callable[[Provider, dict], dict] | None = None,
) -> Path:
    """Have ``provider`` answer the reviewer prompt ``prompt``, and write the answer.

    A :class:`DirectError` comes from :func:`valid` when no answer is valid.

    Args:
        provider: The provider profile.
        prompt: The prompt file.
        send: Sends one request body and returns the response; :func:`post` by default.

    Returns:
        The answer file's path. Its usage file is next to it.
    """
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.core.costs import ExternalUsage, usage_path

    system, task, path = split_prompt(prompt.read_text())
    earlier = ExternalUsage()  # no request yet
    # A token check, where the reviewer rewrites its own probes, needs less reasoning (#12843).
    effort = provider.check_effort if path.is_file() else ""
    if path.is_file():
        task += f"\n\n# Your current answer\n\n{path.read_text()}"
        if usage_path(path).is_file():
            earlier = ExternalUsage.model_validate_json(usage_path(path).read_text())
    messages = [{"role": "user", "content": f"{task}\n\n{ONLY_JSON}"}]
    probes, requests = valid(provider, system, messages, ProbeSet.model_validate_json, send, effort)
    path.write_text(probes.model_dump_json(indent=2) + "\n")
    # Keep the blocked reads of an earlier session: `review --probes` must still refuse them.
    write_usage(provider, path, [*earlier.per_request, *requests], earlier.forbidden_reads)
    return path


def write_usage(provider: Provider, answer: Path, requests: list, blocked: list[str]) -> None:
    """Write the usage file of ``answer``, which ``provider`` gave in plain calls.

    Args:
        provider: The provider profile.
        answer: The answer file.
        requests: The tokens of each call.
        blocked: The blocked paths that an earlier session of this answer read.
    """
    from openinterpretability.core.costs import ExternalUsage, usage_path

    usage = ExternalUsage.of(requests, model=provider.model.partition("[")[0],
                             source=f"direct:{provider.name}", forbidden_reads=blocked)  # fmt: skip
    usage_path(answer).write_text(usage.model_dump_json(indent=2) + "\n")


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
    """Send ``body`` to the provider's endpoint, and try again when it is busy.

    Args:
        provider: The provider profile.
        body: The request, in the Messages format. It is translated for an ``openai`` provider.
        open_url: Opens a request; ``urllib.request.urlopen`` by default.
        sleep: Waits between tries.

    Returns:
        The response, in the Messages format.

    Raises:
        DirectError: There is no HTTPS endpoint or no key, or the request was refused, or
            every try failed.
    """
    from openinterpretability.sessions import providers

    open_url = open_url or urllib.request.urlopen  # noqa: S310 - HTTPS only, see below
    if not supported(provider):
        raise DirectError(f"{provider.name} has no HTTPS endpoint of its own")
    secret = providers.key(provider)
    if not secret:
        raise DirectError(f"no API key for {provider.name}")
    chat = provider.api == "openai"
    headers = HEADERS | {KEY_HEADER: secret, BEARER_HEADER: f"Bearer {secret}"}
    url = f"{provider.base_url.removesuffix('/')}/v1/{CHAT_PATH if chat else MESSAGES_PATH}"
    data = json.dumps(ask_chat.request(provider, body) if chat else body).encode()
    problem = ""  # pragma: no mutate, equivalent: each failed try sets it
    pause = PAUSE
    for attempt in range(TRIES):
        if attempt:
            sleep(pause)
            pause = PAUSE * 2**attempt  # pragma: no mutate, equivalent: 2*n while TRIES <= 4
        request = urllib.request.Request(url, data, headers)  # noqa: S310 - HTTPS, checked above
        try:
            with open_url(request, timeout=TIMEOUT) as reply:
                found = json.load(reply)
            return ask_chat.response(found) if chat else found
        except urllib.error.HTTPError as exc:
            problem = f"HTTP {exc.code}"
            if exc.code not in BUSY:
                break
            pause = ask_chat.wait(exc.headers, pause)
        # No connection, a timeout, or a bad or cut-off reply (IncompleteRead, #10317).
        except (OSError, ValueError, http.client.HTTPException) as exc:
            problem = str(exc) or type(exc).__name__
    raise DirectError(f"{provider.name}: {problem}")


def fall_back(provider: Provider, problem: DirectError) -> None:
    """Let a session answer after a failed call, when ``provider`` has sessions (#10093).

    Args:
        provider: The provider profile.
        problem: Why the call failed.

    Raises:
        el.LoopError: The provider answers plain calls only.
    """
    from openinterpretability.loops import experiment_loop as el

    if provider.api != "anthropic":
        raise el.LoopError(f"the call failed: {problem}") from problem
    el.say(f"the direct call failed, so a session answers: {problem}")


def direct_review(args: list[str]) -> str | None:
    """Answer an ``ask`` command for the reviewer with one API call (#9948).

    Args:
        args: The ``ask`` command's arguments.

    Returns:
        The model to record, or None when a session has to answer: another agent, a provider
        with no endpoint of its own, or a call that failed.

    Examples:
        >>> direct_review("uv run open-interpretability ask --provider zai --agent x p".split())
    """
    from openinterpretability.cli.runs.cli_loop import _asked_model
    from openinterpretability.loops import experiment_loop as el
    from openinterpretability.sessions import providers

    if args[args.index("--agent") + 1] != "neuron-reviewer":
        return None
    name = args[args.index("--provider") + 1]
    provider = providers.load(name)
    if not supported(provider):
        return None
    try:
        path = answer(provider, Path(args[-1]))
    except DirectError as exc:
        return fall_back(provider, exc)
    el.say(f"{name} answered {path} with a direct call")
    return _asked_model(name)
