"""``LLMAgent``: its default client and the temperature it passes on."""

import sys
from types import SimpleNamespace

from openinterpretability.agents.base import LLMAgent
from openinterpretability.agents.reviewer import ProbeSet


class Dummy(LLMAgent):
    pass


def test_the_client_is_made_from_litellm_once_on_first_use(monkeypatch):
    made = []
    completion = object()

    def from_litellm(fn):
        made.append(fn)
        return SimpleNamespace(name="instructor client")

    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(from_litellm=from_litellm))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    agent = Dummy("anthropic/m")
    client = agent.client
    assert client.name == "instructor client" and made == [completion]
    assert agent.client is client and len(made) == 1


def test_a_set_temperature_goes_to_the_completion(mocker):
    client = mocker.Mock(spec=["chat"])
    client.chat.completions.create.return_value = "answer"
    assert Dummy("openai/m", temperature=0.3, client=client).structured(ProbeSet, "hi") == "answer"
    assert client.chat.completions.create.call_args.kwargs["temperature"] == 0.3


def test_reasoning_effort_and_dotenv_key_in_completion_kwargs(monkeypatch, mocker, tmp_path):
    monkeypatch.chdir(tmp_path)
    from openinterpretability.sessions import providers

    monkeypatch.setattr(providers, "dotenv_paths", lambda: [tmp_path / ".env"])  # its own .env
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENINTERPRETABILITY_REASONING_EFFORT", raising=False)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY='demo-ds-key'\n")

    client = mocker.Mock(spec=["chat"])
    client.chat.completions.create.return_value = "answer"

    # DeepSeek defaults to reasoning_effort="none" and loads .env api_key.
    Dummy("deepseek/deepseek-flash", client=client).structured(ProbeSet, "hi")
    kw = client.chat.completions.create.call_args.kwargs
    assert kw["reasoning_effort"] == "none" and kw["api_key"] == "demo-ds-key"

    # Explicit reasoning_effort overrides the default.
    agent = Dummy("deepseek/deepseek-flash", reasoning_effort="low", client=client)
    agent.structured(ProbeSet, "hi")
    assert client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "low"

    # Env var "default" disables the reasoning cap; another value overrides it.
    monkeypatch.setenv("OPENINTERPRETABILITY_REASONING_EFFORT", "default")
    Dummy("deepseek/deepseek-flash", client=client).structured(ProbeSet, "hi")
    assert "reasoning_effort" not in client.chat.completions.create.call_args.kwargs

    monkeypatch.setenv("OPENINTERPRETABILITY_REASONING_EFFORT", "medium")
    Dummy("openai/m", client=client).structured(ProbeSet, "hi")
    kw2 = client.chat.completions.create.call_args.kwargs
    assert kw2["reasoning_effort"] == "medium" and "api_key" not in kw2


def test_completion_registers_and_unhooks_response_listener(mocker):
    events = []
    client = mocker.Mock()
    client.on.side_effect = lambda name, fn: events.append(("on", name, fn))
    client.off.side_effect = lambda name, fn: events.append(("off", name, fn))
    client.chat.completions.create.return_value = "answer"
    assert Dummy("openai/m", client=client).structured(ProbeSet, "hi") == "answer"
    assert len(events) == 2
    assert events[0][0] == "on" and events[0][1] == "completion:response"
    assert events[1][0] == "off" and events[1][1] == "completion:response"
    assert events[0][2] is events[1][2]


def test_system_message_marks_cache_control_for_multi_slash_bedrock_model():
    msg = Dummy("bedrock/us/anthropic.claude").system_message()
    assert msg == {
        "role": "system",
        "content": [
            {"type": "text", "text": "", "cache_control": {"type": "ephemeral"}},
        ],
    }
