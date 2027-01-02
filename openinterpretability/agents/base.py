"""Abstract LLM agent with structured outputs.

Two backends: a LiteLLM model string (routed through instructor), or ``external/<name>``,
where any LLM, agent or person answers a prompt file written to disk.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from pydantic import BaseModel, ValidationError

from openinterpretability.core import costs
from openinterpretability.core.agent_names import EXTERNAL_PREFIX, spelling_problem
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
from openinterpretability.sessions.default_agents import default_model

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.environ.get("OPENINTERPRETABILITY_AGENT_MODEL") or default_model()
MODEL_ALIASES_ENV = "OPENINTERPRETABILITY_MODEL_ALIASES"
REASONING_EFFORT_ENV = "OPENINTERPRETABILITY_REASONING_EFFORT"
# DeepSeek's direct API defaults to unbounded thinking (100–370 s and 17k–43k completion tokens
# on proposer prompts, #8208). Setting reasoning_effort="none" cuts latency to ~7 s. Override it
# through reasoning_effort= or $OPENINTERPRETABILITY_REASONING_EFFORT ("default" disables it).
DEFAULT_REASONING_EFFORT: dict[str, str] = {"deepseek": "none"}
# LiteLLM providers that cache a prompt prefix only where a ``cache_control`` mark ends it.
# Others (OpenAI, DeepSeek, Gemini) cache a repeated prefix without a mark.
CACHE_CONTROL_PROVIDERS = frozenset({"anthropic", "bedrock"})


def recorded_model(model: str | None) -> str | None:
    """The name to record for ``model``, after ``$OPENINTERPRETABILITY_MODEL_ALIASES``.

    This is for external answerers behind a proxy. An example is Claude Code routed
    through a LiteLLM proxy to Grok, whose subagents report the Claude model they think
    they are. The variable holds ``reported=actual`` pairs separated by commas
    (``claude-haiku-5-5=grok-4-fast,claude-opus-5-5=grok-4``). Or it holds one bare name
    that replaces every external model.

    Only ``external/<name>`` is rewritten. A LiteLLM string is what gets called, so it
    already names the model. Raises ``ValueError`` for an external name spelled other
    than the site would show it (:func:`openinterpretability.core.agent_names.spelling_problem`).
    So one model keeps one name.

    Args:
        model: Model identifier string to normalize, or None.

    Returns:
        The normalized model name to record, or None when ``model`` is None.

    Raises:
        ValueError: When ``$OPENINTERPRETABILITY_MODEL_ALIASES`` has a malformed entry or
            the external model name fails canonical spelling checks.

    Examples:
        >>> recorded_model("anthropic/claude-opus-5-5")
        'anthropic/claude-opus-5-5'
        >>> recorded_model(None) is None
        True
    """
    spec = os.environ.get(MODEL_ALIASES_ENV, "").strip()
    if not model or not model.startswith(EXTERNAL_PREFIX):
        return model
    if not spec:
        return _checked(model)
    name = model.removeprefix(EXTERNAL_PREFIX)
    aliases, default = {}, None
    for entry in filter(None, (e.strip() for e in spec.split(","))):
        reported, sep, actual = entry.partition("=")
        if not sep:
            default = entry.removeprefix(EXTERNAL_PREFIX)
        elif reported.strip() and actual.strip():
            aliases[reported.strip().removeprefix(EXTERNAL_PREFIX)] = actual.strip()
        else:
            raise ValueError(f"${MODEL_ALIASES_ENV}: malformed entry {entry!r}")
    actual = aliases.get(name, default or name)
    return _checked(EXTERNAL_PREFIX + actual.removeprefix(EXTERNAL_PREFIX))


def _checked(model: str) -> str:
    """Return ``model`` after verifying that its external name has canonical spelling.

    Args:
        model: External model identifier to check with :func:`spelling_problem`.
    """
    if problem := spelling_problem(model):
        raise ValueError(f"{model!r}: {problem}")
    return model


class LLMAgent:
    """Base class for agents that return validated Pydantic objects.

    ``model`` is either a LiteLLM model string (``"anthropic/..."``, ``"openai/..."``,
    ``"ollama/..."``) or ``"external/<name>"``. An external model is answered through
    files in ``exchange_dir``. The agent writes ``<Agent>.prompt.md``, with the response's
    JSON schema. Then it waits for ``<Agent>.response.json``. The full model string is what
    gets recorded, so name the model that actually answered, for example ``external/gpt-5``.
    Pass ``client`` to inject a pre-built instructor client (useful in tests).

    Args:
        model: LiteLLM model string or ``external/<name>`` identifier.
        temperature: Sampling temperature passed to LiteLLM, or None for provider default.
        reasoning_effort: Reasoning effort setting for LiteLLM, or None to use defaults.
        max_retries: Maximum instructor validation retries on a structured completion.
        client: Pre-built instructor client to reuse instead of creating one on first use.
        exchange_dir: Directory for external prompt and response files, or None for default.
        timeout: Seconds to wait for an external response file, or None for default.
        poll_interval: Seconds between polls for an external response file.
    """

    system_prompt: ClassVar[str] = ""
    role: ClassVar[str] = "agent"  # the stage its calls are timed as

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        max_retries: int = 2,
        client: Any | None = None,
        exchange_dir: Path | None = None,
        timeout: float | None = None,
        poll_interval: float = 2.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self._client = client
        self.exchange_dir = exchange_dir or Path(
            os.environ.get("OPENINTERPRETABILITY_EXCHANGE_DIR", DEFAULT_EXCHANGE_DIR)
        )
        self.timeout = timeout or float(
            os.environ.get("OPENINTERPRETABILITY_EXCHANGE_TIMEOUT", 3600)
        )
        self.poll_interval = poll_interval

    @property
    def client(self) -> Any:
        """The instructor client over LiteLLM, made on first use.

        Examples:
            >>> LLMAgent(client="stub").client
            'stub'
        """
        if self._client is None:
            import instructor
            import litellm

            self._client = instructor.from_litellm(litellm.completion)
        return self._client

    @classmethod
    def render_prompt(
        cls, response_model: type[BaseModel], prompt: str, response_path: Path | str
    ) -> str:
        """The full prompt for an external answerer: system prompt, JSON schema and task.

        The parts that are the same for every unit come first, so a provider can cache
        them as a prefix. The task and the response path come last.

        Args:
            response_model: Pydantic schema class that the response JSON must match.
            prompt: Task text for the specific unit or item.
            response_path: Path where the external answerer must write its JSON reply.

        Returns:
            Markdown prompt text containing the system prompt, JSON schema, task and
            output file instruction.

        Examples:
            >>> class Reply(BaseModel):
            ...     ok: bool
            >>> "# Response schema" in LLMAgent.render_prompt(Reply, "Check", "out.json")
            True
        """
        schema = json.dumps(response_model.model_json_schema(), indent=2)
        return (
            f"# System\n\n{cls.system_prompt}\n\n"
            f"# Response schema\n\n```json\n{schema}\n```\n\n# Prompt\n\n{prompt}\n\n"
            f"# Response\n\nWrite a JSON object matching the schema above to "
            f"`{response_path}`.\n"
        )

    def system_message(self) -> dict[str, Any]:
        """The system message, marked as the end of a cacheable prefix where needed.

        The response schema goes to the provider as a tool, which comes before the system
        message, so the cached prefix holds both.

        Returns:
            Chat message dictionary with ``role`` and ``content`` (a cache-control list for
            providers in :data:`CACHE_CONTROL_PROVIDERS`, or a plain string).

        Examples:
            >>> LLMAgent(model="openai/gpt-5").system_message()
            {'role': 'system', 'content': ''}
            >>> msg = LLMAgent(model="anthropic/claude-opus-5-5").system_message()
            >>> msg["content"][0]["cache_control"]
            {'type': 'ephemeral'}
        """
        if self.model.split("/", 1)[0] not in CACHE_CONTROL_PROVIDERS:
            return {"role": "system", "content": self.system_prompt}
        block = {"type": "text", "text": self.system_prompt, "cache_control": {"type": "ephemeral"}}
        return {"role": "system", "content": [block]}

    def structured(self, response_model: type[T], prompt: str) -> T:
        """Ask the model for a ``response_model`` and record the call's cost under this role.

        Args:
            response_model: Pydantic schema class for the validated response object.
            prompt: User task text to send to the model.

        Returns:
            Validated instance of ``response_model`` returned by the model or external file.
        """
        with costs.stage(self.role):
            if self.model.startswith(EXTERNAL_PREFIX):
                result = self._external(response_model, prompt)
                chars = len(self.system_prompt) + len(prompt)
                call = costs.LLMCall(
                    agent=self.role, model=self.model, external=True, prompt_chars=chars
                )
                costs.add_call(call)
                return result
            return self._completion(response_model, prompt)

    def _completion_kwargs(self) -> dict[str, Any]:
        """Extra kwargs for LiteLLM: temperature, reasoning effort and ``.env`` API key."""
        from openinterpretability.sessions.providers import dotenv_key_for_model

        kwargs: dict[str, Any] = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        provider = self.model.split("/", 1)[0]
        effort = (
            self.reasoning_effort
            if self.reasoning_effort is not None
            else os.environ.get(REASONING_EFFORT_ENV, "").strip()
            or DEFAULT_REASONING_EFFORT.get(provider)
        )
        if effort and effort != "default":
            kwargs["reasoning_effort"] = effort
        if api_key := dotenv_key_for_model(self.model):
            kwargs["api_key"] = api_key
        return kwargs

    def _completion(self, response_model: type[T], prompt: str) -> T:
        """Call LiteLLM through instructor, record call usage, and wrap errors in AgentError.

        Args:
            response_model: Pydantic schema class for the validated response object.
            prompt: User task text for the chat completion request.
        """
        kwargs = self._completion_kwargs()
        responses: list[Any] = []  # one raw response per attempt, for usage and cost
        client, hook = self.client, responses.append
        if hasattr(client, "on"):  # instructor's hooks; a stub client may lack them
            client.on("completion:response", hook)
        try:
            return client.chat.completions.create(
                model=self.model,
                response_model=response_model,
                max_retries=self.max_retries,
                messages=[self.system_message(), {"role": "user", "content": prompt}],
                **kwargs,
            )
        except Exception as exc:  # instructor/litellm raise many provider-specific types
            raise AgentError(
                f"{type(self).__name__} ({self.model}) failed to produce "
                f"{response_model.__name__}: {exc}"
            ) from exc
        finally:
            if hasattr(client, "off"):
                client.off("completion:response", hook)
            chars = len(self.system_prompt) + len(prompt)
            costs.add_call(
                costs.LLMCall(
                    agent=self.role,
                    model=self.model,
                    prompt_chars=chars,
                    **costs.usage_of(responses),
                )
            )

    def _external(self, response_model: type[T], prompt: str) -> T:
        """Write the prompt to disk and wait for a valid JSON response from anyone.

        Args:
            response_model: Pydantic schema class that validates the response JSON.
            prompt: User task text embedded into the prompt file.
        """
        name = type(self).__name__
        self.exchange_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = self.exchange_dir / f"{name}.prompt.md"
        response_path = self.exchange_dir / f"{name}.response.json"
        error_path = self.exchange_dir / f"{name}.error.txt"
        for stale in (response_path, error_path):
            stale.unlink(missing_ok=True)
        _write_whole(prompt_path, self.render_prompt(response_model, prompt, response_path))
        print(f"Waiting for {response_path} (prompt: {prompt_path})…", file=sys.stderr)
        deadline = time.monotonic() + self.timeout
        # The last unparseable response, rejected only once it stops changing. A response is
        # never empty here, so None and "" are the same start.
        seen = None  # pragma: no mutate, equivalent: a response is never ""
        while time.monotonic() < deadline:  # pragma: no mutate, equivalent: clock ties
            text = response_path.read_text() if response_path.exists() else ""
            if text.strip():
                try:
                    result = response_model.model_validate_json(text)
                except ValidationError as exc:
                    if text != seen:  # possibly caught mid-write: look again next poll
                        seen = text
                        time.sleep(self.poll_interval)
                        continue
                    seen = None  # pragma: no mutate, equivalent: a response is never ""
                    # Remove the bad answer before the error appears. An answerer that sees
                    # the error and writes again at once would else lose its answer (#4376).
                    response_path.unlink()
                    _write_whole(error_path, str(exc))
                    print(f"Invalid response, see {error_path}", file=sys.stderr)
                else:
                    error_path.unlink(missing_ok=True)
                    return result
            time.sleep(self.poll_interval)
        raise AgentError(f"{name} ({self.model}) got no response at {response_path}.")


def _write_whole(path: Path, text: str) -> None:
    """Write ``text`` so a reader polling for ``path`` never sees it half-written.

    Args:
        path: Destination file path to replace atomically.
        text: Full text content to write before renaming into place.
    """
    partial = path.with_name(f".{path.name}.partial")
    partial.write_text(text)
    partial.replace(path)
