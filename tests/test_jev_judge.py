"""Unit tests for the TypeSafe AI Jev judge backend (#8212, Part of #8062)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pytest

from openinterpretability.agents import jev
from openinterpretability.agents.judge import (
    DetectionAnswer,
    ExplanationJudge,
    FuzzingAnswer,
    TaskWindow,
)
from openinterpretability.core import costs
from openinterpretability.core.costs import RequestUsage
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.runtime import pricing


def _win(text: str, highlighted: list[int] | None = None) -> TaskWindow:
    return TaskWindow(text=text, tokens=[text], highlighted=highlighted or [])


def test_is_jev_model_and_api_key_lookup(tmp_path, monkeypatch):
    """is_jev_model matches typesafe/ prefix; api_key reads env then .env and raises when absent."""
    assert jev.is_jev_model("typesafe/jev-latest") is True
    assert jev.is_jev_model("typesafe/jev-1.14.0") is True
    assert jev.is_jev_model("anthropic/claude-haiku-5-5") is False
    assert jev.is_jev_model("external/jev-latest") is False

    # Env takes priority over .env and strips whitespace.
    dot = tmp_path / ".env"
    dot.write_text('OTHER=1\nTYPESAFE_API_KEY=  "Xfrom-fileX"  \n')
    assert jev.api_key({"TYPESAFE_API_KEY": " from-env "}, dot) == "from-env"
    assert jev.api_key({"TYPESAFE_API_KEY": "   "}, dot) == "Xfrom-fileX"

    # Single-quoted and unquoted .env values work; blank value falls through to error.
    dot.write_text("TYPESAFE_API_KEY='single-key'\n")
    assert jev.api_key({}, dot) == "single-key"
    dot.write_text("TYPESAFE_API_KEY=\n")
    with pytest.raises(AgentError, match="TYPESAFE_API_KEY is not set"):
        jev.api_key({}, dot)

    # Missing .env and missing env var raises AgentError.
    missing = tmp_path / "missing.env"
    with pytest.raises(AgentError, match="TYPESAFE_API_KEY is not set"):
        jev.api_key({}, missing)

    # Default env and dotenv use os.environ and providers.dotenv_paths (#8421).
    from openinterpretability.sessions import providers

    monkeypatch.setattr(providers, "dotenv_paths", lambda: [Path(".env")])
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.chdir(empty_dir)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(AgentError, match=r"or in \.env\.$"):
        jev.api_key()
    monkeypatch.chdir(tmp_path)
    dot.write_text("TYPESAFE_API_KEY=cwd-key\n")
    assert jev.api_key() == "cwd-key"


def test_post_systemone_request_headers_url_and_errors(monkeypatch):
    """post_systemone sends Bearer JSON POST to /v1/systemone and wraps transport errors."""
    captured = []

    class FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

    req_headers = []
    orig_request = urllib.request.Request  # noqa: S310 (test spy)

    def spy_request(url, data=None, headers=None, method=None):
        req_headers.append(dict(headers or {}))
        return orig_request(url, data=data, headers=headers or {}, method=method)

    def fake_urlopen(req, timeout=None):
        captured.append((req.full_url, req.method, dict(req.header_items()), req.data, timeout))
        return FakeResp(b'{"model": "jev-1.14.0", "answers": {}}')

    monkeypatch.setattr(urllib.request, "Request", spy_request)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    out = jev._post_systemone({"model": "jev-latest"}, "sec-key")
    assert out == {"model": "jev-1.14.0", "answers": {}}
    url, method, _, data, timeout = captured[0]
    assert url == "https://api.typesafe.ai/v1/systemone"
    assert method == "POST"
    assert req_headers[0] == {
        "Authorization": "Bearer sec-key",
        "Content-Type": "application/json",
        "User-Agent": "open-interpretability",
    }
    assert json.loads(data.decode()) == {"model": "jev-latest"}
    assert timeout == jev.TIMEOUT_SECONDS

    # Non-HTTP scheme is rejected before opening the URL.
    with pytest.raises(AgentError, match="must use http or https"):
        jev._post_systemone({"x": 1}, "k", base_url="file:///tmp")

    # Custom base URL strips only trailing slash; TYPESAFE_BASE_URL env also works.
    jev._post_systemone({"x": 1}, "k", base_url="https://custom.example/X/")
    assert captured[-1][0] == "https://custom.example/X/v1/systemone"
    jev._post_systemone({"x": 1}, "k", base_url="http://localhost:8080/X")
    assert captured[-1][0] == "http://localhost:8080/X/v1/systemone"
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://env.example/")
    jev._post_systemone({"x": 1}, "k")
    assert captured[-1][0] == "https://env.example/v1/systemone"

    # URLError, TimeoutError, and invalid JSON become AgentError.
    def fail_url(*_a, **_kw):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(urllib.request, "urlopen", fail_url)
    with pytest.raises(AgentError, match="TypeSafe Jev request failed:"):
        jev._post_systemone({}, "k")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: FakeResp(b"not-json"),
    )
    with pytest.raises(AgentError, match="TypeSafe Jev request failed:"):
        jev._post_systemone({}, "k")


def _judge(model, explanation, windows, *, kind, threshold=None, **kwargs):
    """The numbers of the windows that Jev answers yes, at the cut for ``kind``."""
    probs = jev.window_probabilities(model, explanation, windows, kind=kind, **kwargs)
    return jev.cut(probs, kind, threshold)


def test_build_payload_and_window_probabilities_detection_fuzzing_and_costs(monkeypatch):
    """The cut applies calibrated cutoffs; asking handles empty input, and logs costs."""
    assert _judge("typesafe/jev-latest", "exp", [], kind="detection") == []

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    sent = []

    def fake_transport(payload, key):
        sent.append((payload, key))
        return {
            "model": "jev-1.14.0",
            "answers": {
                "t1": {"type": "noul", "noul": 0.35},
                "t2": {"type": "noul", "noul": 0.34},
            },
            "usage": {"input_tokens": 1_234_567, "output_tokens": 40},
        }

    costs.reset()
    ws_det = [_win("line1\nline2"), _win("plain")]
    active = _judge(
        "typesafe/jev-latest",
        "fires on newlines",
        ws_det,
        kind="detection",
        noun="head",
        transport=fake_transport,
    )
    # Boundary 0.35 >= DETECTION_THRESHOLD (0.35) passes; 0.34 fails.
    assert active == [1]
    payload, key = sent[0]
    assert key == "test-key"
    assert payload["model"] == "jev-latest"
    from openinterpretability.core.fence import FENCE_RULE, fence

    det_texts = fence("1. line1⏎line2\n2. plain")
    assert payload["state"] == (
        f"{FENCE_RULE}\n\n"
        f"Explanation of the head:\n{fence('fires on newlines')}\n\n"
        "Texts are excerpts; line breaks appear as ⏎.\n\n"
        f"Numbered texts:\n{det_texts}"
    )
    assert set(payload["questions"]) == {"t1", "t2"}
    assert payload["questions"]["t1"] == {
        "type": "noul",
        "instructions": (
            "Apply the explanation literally, as written. Do not reward a related topic "
            "if the explanation's condition is not met. Does the head fire on at least "
            "one token in text 1?"
        ),
    }

    measured = costs.measured()
    assert [s.stage for s in measured.stages] == ["judge"]
    assert len(measured.llm_calls) == 1
    call = measured.llm_calls[0]
    assert call.agent == "judge" and call.model == "typesafe/jev-latest"
    assert call.prompt_chars == len(payload["state"])
    assert call.prompt_tokens == 1_234_567 and call.completion_tokens == 40
    assert call.cost_usd == 0.05185181

    # Fuzzing uses FUZZING_THRESHOLD (0.20), <<marked>> tokens, and handles missing usage.
    def fake_fuz(payload, key):
        sent.append((payload, key))
        return {
            "answers": {
                "t1": {"type": "noul", "noul": 0.20},
                "t2": {"type": "noul", "noul": 0.19},
            }
        }

    costs.reset()
    ws_fuz = [_win("tok", [0]), _win("other", [0])]
    correct = _judge(
        "typesafe/jev-1.14.0",
        "fires on tok",
        ws_fuz,
        kind="fuzzing",
        noun="feature",
        transport=fake_fuz,
    )
    assert correct == [1]
    fuz_payload = sent[-1][0]
    assert fuz_payload["model"] == "jev-1.14.0"
    fuz_texts = fence("1. <<tok>>\n2. <<other>>")
    assert fuz_payload["state"] == (
        f"{FENCE_RULE}\n\n"
        f"Explanation of the feature:\n{fence('fires on tok')}\n\n"
        "Tokens marked <<like this>> are candidate firing sites. Line breaks appear as ⏎.\n\n"
        f"Numbered texts:\n{fuz_texts}"
    )
    assert fuz_payload["questions"]["t1"] == {
        "type": "noul",
        "instructions": (
            "Apply the explanation literally, as written. In text 1, are the <<marked>> "
            "tokens where the explanation says the feature fires?"
        ),
    }
    assert costs.measured().llm_calls[0].cost_usd is None

    # Explicit threshold override and default noun="neuron" work.
    assert (
        _judge(
            "typesafe/jev-latest",
            "exp",
            ws_det,
            kind="detection",
            threshold=0.5,
            transport=fake_transport,
        )
        == []
    )
    assert "Explanation of the neuron:" in sent[-1][0]["state"]

    # Default transport delegates to _post_systemone.
    ps_calls = []
    monkeypatch.setattr(
        jev,
        "_post_systemone",
        lambda p, k: ps_calls.append((p, k)) or {"answers": {"t1": {"noul": 0.9}}},
    )
    assert _judge("typesafe/jev-latest", "exp", [_win("a")], kind="detection") == [1]
    assert len(ps_calls) == 1 and ps_calls[0][1] == "test-key"


def test_explanation_judge_dispatches_typesafe_and_pricing_prices_jev(monkeypatch):
    """ExplanationJudge delegates typesafe/ models to Jev; pricing prices jev models."""
    calls = []

    def fake_probs(model, explanation, windows, *, kind, noun="neuron"):
        calls.append((model, explanation, windows, kind, noun))
        return [0.3, 0.1]

    monkeypatch.setattr(jev, "window_probabilities", fake_probs)
    judge = ExplanationJudge("typesafe/jev-latest")
    ws = [_win("a"), _win("b")]
    # 0.3 is under the detection cut (0.35) and over the fuzzing cut (0.20) (#14262).
    assert judge.detect("exp", ws, "head") == DetectionAnswer(active=[], probabilities=[0.3, 0.1])
    assert judge.fuzz("exp", ws, "head") == FuzzingAnswer(correct=[1], probabilities=[0.3, 0.1])
    assert calls == [
        ("typesafe/jev-latest", "exp", ws, "detection", "head"),
        ("typesafe/jev-latest", "exp", ws, "fuzzing", "head"),
    ]

    # Pricing table recognizes jev family at $0.042/M input, $0 output.
    req = RequestUsage(
        at=datetime(2026, 12, 1, tzinfo=UTC), input_tokens=1_000_000, output_tokens=500
    )
    assert pricing.cost_usd("typesafe/jev-1.14.0", [req]) == pytest.approx(0.042)


def test_auto_picks_jev_only_when_a_key_is_found(monkeypatch, tmp_path):
    from openinterpretability.sessions import providers

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(providers, "dotenv_paths", lambda: [tmp_path / ".env"])
    assert jev.resolve_judge("auto") is None  # no key: the steps keep their own judges
    (tmp_path / ".env").write_text("TYPESAFE_API_KEY=k\n")
    assert jev.resolve_judge("auto") == jev.MODEL == "typesafe/jev-latest"
    assert jev.resolve_judge("") is None and jev.resolve_judge(None) is None
    assert jev.resolve_judge("none") is None


def test_steering_payload_and_judge_steering_threshold_and_costs(monkeypatch):
    """judge_steering applies STEERING_THRESHOLD, handles empty input, and logs judge costs."""
    assert jev.judge_steering("typesafe/jev-latest", "Writes cats.", []) == []

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    sent = []

    def fake_transport(payload, key):
        sent.append((payload, key))
        return {
            "model": "jev-1.14.0",
            "answers": {
                "t1": {"type": "noul", "noul": 0.50},
                "t2": {"type": "noul", "noul": 0.49},
            },
            "usage": {"input_tokens": 100_000, "output_tokens": 20},
        }

    costs.reset()
    pairs = [("The", " cat\nsat"), ("The", " dog")]
    shown = jev.judge_steering(
        "typesafe/jev-latest",
        "Pushes the text toward cats.",
        pairs,
        transport=fake_transport,
    )
    # Boundary 0.50 >= STEERING_THRESHOLD (0.5) passes; 0.49 fails.
    assert shown == [1]
    payload, key = sent[0]
    assert key == "test-key"
    assert payload["model"] == "jev-latest"
    from openinterpretability.core.fence import FENCE_RULE, fence

    rendered = fence("1. The → cat⏎sat\n2. The → dog")
    assert payload["state"] == (
        f"{FENCE_RULE}\n\n"
        f"Claimed effect on what the model writes:\n{fence('Pushes the text toward cats.')}\n\n"
        "Each text is a short prompt, then an arrow (→), then the model's continuation. "
        "Line breaks appear as ⏎.\n\n"
        f"Numbered texts:\n{rendered}"
    )
    assert set(payload["questions"]) == {"t1", "t2"}
    assert payload["questions"]["t1"] == {
        "type": "noul",
        "instructions": (
            "Apply the claimed effect literally, as written. Judge only the continuation. "
            "Do not reward a related topic if the claimed effect is not there. "
            "Does the continuation in text 1 show the claimed effect?"
        ),
    }
    assert payload["questions"]["t2"]["instructions"].endswith("in text 2 show the claimed effect?")
    measured = costs.measured()
    assert [s.stage for s in measured.stages] == ["judge"]
    assert len(measured.llm_calls) == 1
    assert measured.llm_calls[0].agent == "judge"
    assert measured.llm_calls[0].model == "typesafe/jev-latest"

    # Explicit threshold override filters out 0.50.
    assert (
        jev.judge_steering(
            "typesafe/jev-latest",
            "Pushes the text toward cats.",
            pairs,
            threshold=0.6,
            transport=fake_transport,
        )
        == []
    )

    # Default transport delegates to _post_systemone.
    ps_calls = []
    monkeypatch.setattr(
        jev,
        "_post_systemone",
        lambda p, k: ps_calls.append((p, k)) or {"answers": {"t1": {"noul": 0.8}}},
    )
    assert jev.judge_steering("typesafe/jev-latest", "Writes cats.", [("The", " cat")]) == [1]
    assert len(ps_calls) == 1 and ps_calls[0][1] == "test-key"


def test_steering_judge_dispatches_typesafe_models_to_jev(monkeypatch):
    """SteeringJudge delegates typesafe/ models to Jev instead of LiteLLM (#13395)."""
    from openinterpretability.agents.steering_judge import EffectAnswer, SteeringJudge

    calls = []

    def fake_js(model, effect, texts):
        calls.append((model, effect, texts))
        return [2]

    monkeypatch.setattr(jev, "judge_steering", fake_js)
    pairs = [("The", " dog"), ("The", " cat")]
    got = SteeringJudge("typesafe/jev-latest").judge("Writes cats.", pairs)
    assert got == EffectAnswer(shown=[2])
    assert calls == [("typesafe/jev-latest", "Writes cats.", pairs)]
