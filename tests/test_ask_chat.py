"""The OpenAI chat format of a plain call (#10093)."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from openinterpretability import ask_chat, providers
from openinterpretability import ask_direct as ad
from openinterpretability import experiment_loop as el

GROQ = providers.Provider("g", "o/m", "K", base_url="https://api.test/openai", api="openai",
                          max_tokens=7, reasoning_effort="high")  # fmt: skip
BODY = {"model": "o/m", "max_tokens": 7, "system": "S",
        "messages": [{"role": "user", "content": "Q"}]}  # fmt: skip


def test_a_request_gets_the_system_message_first_and_the_profiles_effort():
    assert ask_chat.request(GROQ, BODY) == {
        "model": "o/m",
        "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}],
        "max_completion_tokens": 7,
        "reasoning_effort": "high",
    }


def test_a_requests_own_effort_replaces_the_profiles():
    body = BODY | {"output_config": {"effort": "medium"}}
    assert ask_chat.request(GROQ, body)["reasoning_effort"] == "medium"
    assert "output_config" not in ask_chat.request(GROQ, body)


def test_a_response_keeps_cached_input_apart():
    usage = {"prompt_tokens": 10, "completion_tokens": 4,
             "prompt_tokens_details": {"cached_tokens": 3}}  # fmt: skip
    found = ask_chat.response({"choices": [{"message": {"content": "A"}}], "usage": usage})
    assert found == {
        "content": [{"type": "text", "text": "A"}],
        "usage": {"input_tokens": 7, "cache_read_input_tokens": 3, "output_tokens": 4},
    }


@pytest.mark.parametrize(
    "usage", [None, {}, {"prompt_tokens": None, "prompt_tokens_details": None}]
)
def test_a_response_with_no_text_or_usage_makes_nothing_up(usage):
    found = ask_chat.response({"choices": [{"message": {"content": None}}], "usage": usage})
    assert found["content"] == [{"type": "text", "text": ""}]
    assert found["usage"] == {"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}


def test_a_response_with_no_choice_is_an_error():
    with pytest.raises(ValueError, match="^the response holds no choice$"):
        ask_chat.response({"choices": []})


def test_the_wait_is_never_negative_and_needs_no_headers():
    assert ask_chat.wait({"retry-after": "-3"}, 15.0) == 0.0
    assert ask_chat.wait(None, 15.0) == 15.0


def test_a_call_uses_the_chat_endpoint_and_waits_as_the_header_asks(monkeypatch):
    monkeypatch.setattr(providers, "key", lambda provider: "secret")
    good = {"choices": [{"message": {"content": "A"}}]}
    busy = urllib.error.HTTPError("u", 429, "m", {"retry-after": "2"}, None)
    also = urllib.error.HTTPError("u", 503, "m", {}, None)
    replies, seen, slept = [busy, also, json.dumps(good).encode()], [], []

    def open_url(request, timeout):
        seen.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply)

    assert ad.post(GROQ, BODY, open_url, slept.append)["content"][0]["text"] == "A"
    assert seen[0].full_url == "https://api.test/openai/v1/chat/completions"
    assert json.loads(seen[0].data) == ask_chat.request(GROQ, BODY)
    assert slept == [2.0, 30.0]


def test_a_plain_provider_never_drives_claude_code_and_never_falls_back(monkeypatch):
    with pytest.raises(ValueError, match="^g answers plain API calls only, not Claude Code$"):
        providers.claude_env(GROQ, {})
    with pytest.raises(el.LoopError, match="^the call failed: g: HTTP 400$"):
        ad.fall_back(GROQ, ad.DirectError("g: HTTP 400"))
    said = []
    monkeypatch.setattr(el, "say", said.append)
    assert ad.fall_back(providers.load("muse"), ad.DirectError("x")) is None
    assert said == ["the direct call failed, so a session answers: x"]


def test_the_groq_profile_answers_plain_calls():
    groq = providers.load("groq")
    assert (groq.api, groq.max_tokens, groq.reasoning_effort) == ("openai", 32000, "high")
    assert ad.supported(groq)
    assert {p.api for n, p in providers.profiles().items() if n != "groq"} == {"anthropic"}


def test_the_sonnet_profile_answers_plain_calls_at_anthropics_endpoint():
    from openinterpretability import ask_direct as ad

    sonnet = providers.load("sonnet")
    assert (sonnet.base_url, sonnet.model, sonnet.api) == (
        "https://api.anthropic.com", "claude-sonnet-5-5", "anthropic",
    )  # fmt: skip
    assert sonnet.key_env == "ANTHROPIC_API_KEY" and ad.supported(sonnet)
