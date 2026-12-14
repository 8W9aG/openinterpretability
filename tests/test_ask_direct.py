"""One API call answers a reviewer prompt, with no session (#9948)."""

from __future__ import annotations

import dataclasses
import http.client
import io
import json
import urllib.error

import pytest

from openinterpretability import ask_direct as ad
from openinterpretability import experiment_loop as el
from openinterpretability import experiment_run as er
from openinterpretability import providers
from openinterpretability.agents.reviewer import ProbeSet, ReviewerAgent
from openinterpretability.core.costs import ExternalUsage, RequestUsage, usage_path
from openinterpretability.lean_proposer import direct_answer

MUSE = providers.Provider("muse", "muse-1[1m]", "K", base_url="https://api.test/")
USED = {"input_tokens": 10, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 2,
        "output_tokens": 5}  # fmt: skip


def _probes(tag: str = "a", n: int = 10) -> str:
    items = [{"text": f"{tag} probe {i}", "expected_active": i % 3 == 0, "rationale": "r"}
             for i in range(n)]  # fmt: skip
    return json.dumps({"probes": items})


def _reply(text: str, usage=USED) -> dict:
    blocks = [{"type": "thinking", "thinking": "{hm}"}, {"type": "text", "text": text}]
    return {"content": blocks, "usage": usage}


@pytest.fixture
def prompt(tmp_path):
    path = tmp_path / "review.prompt.md"
    answer = tmp_path / "review.probes.json"
    path.write_text(ReviewerAgent.render_prompt(ProbeSet, "Break this.", answer))
    return path, answer


class Sender:
    def __init__(self, *texts):
        self.replies = [t if isinstance(t, dict) else _reply(t) for t in texts]
        self.bodies: list[dict] = []

    def __call__(self, provider, body):
        assert provider is MUSE
        self.bodies.append(body)
        return self.replies.pop(0)


def test_a_valid_answer_and_its_usage_are_written(prompt):
    path, answer = prompt
    pretty = json.dumps(json.loads(_probes()), indent=2)  # an object on many lines
    send = Sender(f"```json\n{pretty}\n```")
    assert ad.answer(MUSE, path, send) == answer
    probes = ProbeSet.model_validate_json(_probes())
    assert answer.read_text() == probes.model_dump_json(indent=2) + "\n"
    (body,) = send.bodies
    assert (body["model"], body["max_tokens"]) == ("muse-1", ad.MAX_TOKENS)
    assert body["system"] == ReviewerAgent.system_prompt.strip()
    ((message),) = body["messages"]
    assert message["role"] == "user"
    assert message["content"].startswith("# Response schema\n")
    assert message["content"].endswith(f"Break this.\n\n{ad.ONLY_JSON}")
    assert str(answer) not in message["content"]
    usage = ExternalUsage.model_validate_json(usage_path(answer).read_text())
    assert usage_path(answer).read_text() == usage.model_dump_json(indent=2) + "\n"
    assert usage.requests == 1
    assert (usage.input_tokens, usage.cache_read_tokens) == (10, 3)
    assert (usage.cache_write_5m_tokens, usage.output_tokens) == (2, 5)
    assert (usage.model, usage.source, usage.forbidden_reads) == ("muse-1", "direct:muse", [])


def test_a_stray_character_after_the_object_is_dropped(prompt):
    path, answer = prompt
    ad.answer(MUSE, path, Sender(_probes() + '"'))  # what lost an experiment on 2026-12-08
    assert len(ProbeSet.model_validate_json(answer.read_text()).probes) == 10


def test_an_invalid_answer_is_asked_for_again_with_the_error(prompt):
    path, answer = prompt
    send = Sender(_probes(n=40), _probes("b"))
    ad.answer(MUSE, path, send)
    first, old, again = send.bodies[1]["messages"]
    assert first == send.bodies[0]["messages"][0]
    assert old == {"role": "assistant", "content": _probes(n=40)}
    assert again["role"] == "user"
    assert again["content"].startswith("That answer is invalid:\n1 validation error for ProbeSet")
    assert again["content"].endswith(f"\n\n{ad.ONLY_JSON}")
    assert "b probe 0" in answer.read_text()
    assert ExternalUsage.model_validate_json(usage_path(answer).read_text()).requests == 2


def test_two_invalid_answers_fail_and_write_nothing(prompt):
    path, answer = prompt
    send = Sender({}, "no object")  # a reply with no content, then one with no JSON
    with pytest.raises(ad.DirectError, match="muse gave 2 invalid answers: 1 validation error"):
        ad.answer(MUSE, path, send)
    assert send.bodies[1]["messages"][1]["content"] == "(no text)"
    assert not answer.exists() and not usage_path(answer).exists()


def test_a_token_check_sends_the_reviewers_answer_and_keeps_its_usage(prompt):
    path, answer = prompt
    answer.write_text(_probes("old"))
    before = ExternalUsage.of([RequestUsage(input_tokens=7)], model="m", forbidden_reads=["w"])
    usage_path(answer).write_text(before.model_dump_json())
    send = Sender(_probes("new"))
    ad.answer(MUSE, path, send)
    text = send.bodies[0]["messages"][0]["content"]
    assert f"\n\n# Your current answer\n\n{_probes('old')}\n\n{ad.ONLY_JSON}" in text
    after = ExternalUsage.model_validate_json(usage_path(answer).read_text())
    assert (after.requests, after.input_tokens, after.forbidden_reads) == (2, 17, ["w"])


def test_an_answer_with_no_usage_file_and_a_reply_with_no_usage(prompt):
    path, answer = prompt
    answer.write_text(_probes("old"))
    ad.answer(MUSE, path, Sender(_reply(_probes("new"), usage=None)))
    after = ExternalUsage.model_validate_json(usage_path(answer).read_text())
    assert after.requests == 1
    assert after.per_request == [RequestUsage()]  # no token is made up


def test_a_response_heading_in_the_task_does_not_cut_it_short(tmp_path):
    task = "A\n# Response schema\nB\n# Response\nC"
    text = ReviewerAgent.render_prompt(ProbeSet, task, tmp_path / "a.json")
    system, found, _ = ad.split_prompt(text)
    assert system == ReviewerAgent.system_prompt.strip() and found.endswith(task)


def test_a_plain_model_name_and_an_answer_in_two_blocks(prompt):
    path, answer = prompt
    half = len(_probes()) // 2
    blocks = [{"type": "text", "text": t} for t in (_probes()[:half], _probes()[half:])]
    bodies = []
    plain = providers.Provider("p", "plain-1", "K", base_url="https://api.test")
    ad.answer(plain, path, lambda _, body: bodies.append(body) or {"content": blocks})
    assert bodies[0]["model"] == "plain-1"
    assert json.loads(usage_path(answer).read_text())["model"] == "plain-1"
    assert len(ProbeSet.model_validate_json(answer.read_text()).probes) == 10


@pytest.mark.parametrize(
    "text",
    [
        "# System\n\nS\n\n# Response schema\n\nno answer file",
        "# Response\n\nWrite a JSON object to `a.json`.\n",
        "# System\n\nS\n\n# Response\n\nWrite a JSON object to `a.json`.\n",
    ],
)
def test_a_prompt_that_is_not_self_contained_is_refused(text):
    with pytest.raises(ad.DirectError, match="^the prompt has no system part or names no answer"):
        ad.split_prompt(text)


def test_a_profile_behind_a_proxy_is_not_called():
    proxied = providers.Provider("g", "m", "K", base_url="http://localhost", proxy_config="c.yaml")
    assert not ad.supported(proxied) and ad.supported(MUSE)
    tls = providers.Provider("g", "m", "K", base_url="https://x", proxy_config="c.yaml")
    assert not ad.supported(tls)


def test_the_key_is_never_sent_without_https(monkeypatch):
    monkeypatch.setattr(providers, "key", lambda provider: pytest.fail("read the key"))
    plain = providers.Provider("g", "m", "K", base_url="http://api.test")
    with pytest.raises(ad.DirectError, match="^g has no HTTPS endpoint of its own$"):
        ad.post(plain, {}, lambda *a, **k: pytest.fail("sent"))


class Web:
    def __init__(self, *replies):
        self.replies, self.requests, self.slept = list(replies), [], []

    def open(self, request, timeout):
        assert timeout == ad.TIMEOUT
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, io.BytesIO) else io.BytesIO(reply)

    def post(self):
        return ad.post(MUSE, {"a": 1}, self.open, self.slept.append)


def _http(code):
    return urllib.error.HTTPError("u", code, "m", {}, None)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(providers, "key", _key)


def _key(provider):
    assert provider is MUSE
    return "secret"


def test_a_request_goes_to_the_providers_endpoint_with_its_key(key):
    web = Web(b'{"ok": 1}')
    assert web.post() == {"ok": 1}
    (request,) = web.requests
    assert request.full_url == "https://api.test/v1/messages"
    assert json.loads(request.data) == {"a": 1}
    assert dict(request.header_items()) == {
        "Content-type": "application/json", "Anthropic-version": "2023-06-01",
        "X-api-key": "secret", "Authorization": "Bearer secret",
    }  # fmt: skip
    assert web.slept == []


def test_a_busy_provider_is_tried_again_with_longer_pauses(key):
    web = Web(_http(429), TimeoutError(), b"cut off", b'{"ok": 1}')
    assert web.post() == {"ok": 1}
    assert web.slept == [15.0, 30.0, 60.0]


def test_the_last_failure_is_reported(key):
    with pytest.raises(ad.DirectError, match="^muse: HTTP 529$"):
        Web(*[_http(529)] * ad.TRIES).post()
    with pytest.raises(ad.DirectError, match="^muse: TimeoutError$"):
        Web(*[TimeoutError()] * ad.TRIES).post()


class CutOff(io.BytesIO):
    def read(self, *args):
        raise http.client.IncompleteRead(b"x" * 13718)


def test_a_reply_that_is_cut_off_is_tried_again(key):
    web = Web(CutOff(), b'{"ok": 1}')
    assert web.post() == {"ok": 1}
    assert len(web.requests) == 2 and web.slept == [15.0]


def test_a_reply_cut_off_on_every_try_is_reported(key):
    with pytest.raises(ad.DirectError, match=r"^muse: IncompleteRead\(13718 bytes read\)$"):
        Web(*[CutOff() for _ in range(ad.TRIES)]).post()


def test_a_refused_request_is_not_tried_again(key):
    web = Web(_http(401))
    with pytest.raises(ad.DirectError, match="^muse: HTTP 401$"):
        web.post()
    assert len(web.requests) == 1


def test_a_missing_key_is_reported(monkeypatch):
    monkeypatch.setattr(providers, "key", lambda provider: None)
    with pytest.raises(ad.DirectError, match="^no API key for muse$"):
        Web().post()


ASK = "uv run open-interpretability ask --provider muse --agent neuron-reviewer x/r.prompt.md"


@pytest.fixture
def said(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(el, "say", lines.append)
    return lines


def test_the_runner_answers_a_reviewer_directly_and_a_proposer_in_a_session(monkeypatch, said):
    seen = []
    monkeypatch.setattr(ad, "answer", lambda provider, path: seen.append((provider, path)) or "A")
    ran = []
    run = er.Runner(sh=lambda args: ran.append(args) or "model: external/p",
                    direct=ad.direct_review)  # fmt: skip
    assert run._session(ASK.split()) == "external/muse-spark-1.3"
    assert [(p.name, str(path)) for p, path in seen] == [("muse", "x/r.prompt.md")]
    assert ran == [] and said == ["muse answered A with a direct call"]
    asked = ASK.replace("neuron-reviewer", "neuron-proposer").split()
    assert run._session(asked) == "external/p" and ran == [asked]


def test_a_failed_call_falls_back_to_a_session(monkeypatch, said):
    def fail(provider, path):
        raise ad.DirectError("muse: HTTP 529")

    monkeypatch.setattr(ad, "answer", fail)
    run = er.Runner(sh=lambda args: "model: external/s", direct=ad.direct_review)
    assert run._session(ASK.split()) == "external/s"
    assert said == ["the direct call failed, so a session answers: muse: HTTP 529"]


def test_a_provider_with_no_endpoint_uses_a_session(monkeypatch):
    monkeypatch.setattr(ad, "answer", lambda *a: pytest.fail("called"))
    assert ad.direct_review(ASK.replace("muse", "anthropic").split()) is None


def test_a_loop_with_no_asks_has_no_runner():
    assert er.runner(el.Options("a/p", "b/r")) is None


def test_a_resumed_run_makes_plain_calls(monkeypatch, tmp_path):
    er.save_run(tmp_path, [], {"<m>": "external/m"})
    runs = []
    monkeypatch.setattr(el, "run_steps", lambda steps, run: runs.append(run))
    er.resume_run(tmp_path)
    (run,) = runs
    assert run.direct is direct_answer and run.resume


def test_only_a_token_check_asks_for_the_providers_check_effort(prompt):
    path, answer = prompt
    medium = dataclasses.replace(MUSE, check_effort="medium")
    bodies = []

    def send(provider, body):
        bodies.append(body)
        return _reply(_probes("new"))

    ad.answer(medium, path, send)  # the review: no answer file yet
    ad.answer(medium, path, send)  # the token check rewrites the answer (#12843)
    ad.answer(MUSE, path, send)  # a profile with no check effort
    assert [b.get("output_config") for b in bodies] == [None, {"effort": "medium"}, None]
    assert all("Break this." in b["messages"][0]["content"] for b in bodies)  # the task stays


def test_muse_checks_probes_at_medium_effort():
    assert providers.load("muse").check_effort == "medium"  # low stopped fixing labels


def test_a_call_with_no_effort_leaves_the_providers_default():
    bodies = []
    ad.valid(MUSE, "s", [{"role": "user", "content": "u"}], json.loads,
             lambda _, body: bodies.append(body) or _reply("{}"))  # fmt: skip
    assert "output_config" not in bodies[0]
