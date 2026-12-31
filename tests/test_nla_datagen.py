"""The NLA training data script (scripts/nla_datagen.py, #8917)."""

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("nla_datagen", _SCRIPTS / "nla_datagen.py")
nla = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(nla)

_REPLY = "<analysis>\n- first feature\n- **End:** a comma\n</analysis>"


def _positions(n):
    return [{"doc_id": "d", "n_tokens": 51 + i, "text": f"prefix {i}"} for i in range(n)]


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fake_litellm(monkeypatch, replies, *, cost=0.01):
    """Put a LiteLLM stand-in in sys.modules; each call takes the next reply."""
    calls = []

    async def acompletion(**kwargs):
        calls.append(kwargs)
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        message = types.SimpleNamespace(content=reply)
        usage = types.SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=usage)

    def completion_cost(completion_response):
        if cost is None:
            raise ValueError("no price")
        return cost

    fake = types.SimpleNamespace(acompletion=acompletion, completion_cost=completion_cost)
    monkeypatch.setitem(sys.modules, "litellm", fake)
    return calls


def test_positions_skip_special_tokens_and_the_first_fifty():
    ids = list(range(300))
    picked = nla.sample_positions(ids, {60, 61}, "doc")
    assert len(picked) == nla.POSITIONS_PER_DOC
    assert all(p >= nla.MIN_POSITION and p not in {60, 61} for p in picked)
    assert nla.sample_positions(ids, set(), "other") != picked


def test_splits_are_disjoint_and_both_used():
    splits = {nla.split_of(f"c:en:{i}") for i in range(20)}
    assert splits == set(nla.SPLITS)


def test_clean_strips_markers_and_refuses_short_or_open_replies():
    assert nla.clean(_REPLY) == "first feature\n\nEnd: a comma"
    assert nla.clean("<analysis>\n(a) one\n</analysis>") is None
    assert nla.clean("no tags at all") is None
    assert nla.clean("<analysis>\none\n\n  \ntwo\n</analysis>") == "one\n\ntwo"


def test_todo_never_passes_the_cap(monkeypatch):
    monkeypatch.setattr(nla, "CALL_CAP", 3)
    rows = _positions(5)
    assert len(nla.todo(rows, [], 10)) == 3
    assert [r["n_tokens"] for r in nla.todo(rows, rows[:2], 10)] == [53]
    assert nla.todo(rows, rows[:4], 10) == []


def test_read_jsonl_of_a_missing_file_is_empty(tmp_path):
    assert nla.read_jsonl(tmp_path / "none.jsonl") == []
    (tmp_path / "a.jsonl").write_text('{"x": 1}\n\n')
    assert nla.read_jsonl(tmp_path / "a.jsonl") == [{"x": 1}]


def test_progress_gives_the_eta(monkeypatch):
    monkeypatch.setattr(nla.time, "monotonic", lambda: 120.0)
    assert nla.progress(1, 3, 0.0, 0.5) == "1/3 calls, $0.50, 2.0 min, ETA 4.0 min"
    assert nla.progress(0, 3, 120.0, 0.0).endswith("ETA 0.0 min")


def test_default_model_comes_from_non_claude_default():
    from openinterpretability.sessions.default_agents import default_model

    assert default_model() == nla.MODEL
    assert not nla.MODEL.startswith("anthropic/")


def test_completion_kwargs_sets_reasoning_effort_for_deepseek_and_respects_override(monkeypatch):
    monkeypatch.delenv(nla.REASONING_EFFORT_ENV, raising=False)
    ds = nla.completion_kwargs("deepseek/deepseek-flash")
    assert ds["reasoning_effort"] == "none"
    assert ds["max_tokens"] == nla.MAX_TOKENS
    assert ds["temperature"] == nla.TEMPERATURE
    assert nla.completion_kwargs("anthropic/claude-haiku-5-5")["reasoning_effort"] == "none"
    assert "reasoning_effort" not in nla.completion_kwargs("gemini/gemini-3.8-flash")
    monkeypatch.setenv(nla.REASONING_EFFORT_ENV, "low")
    assert nla.completion_kwargs("gemini/gemini-3.8-flash")["reasoning_effort"] == "low"
    monkeypatch.setenv(nla.REASONING_EFFORT_ENV, "default")
    assert "reasoning_effort" not in nla.completion_kwargs("deepseek/deepseek-flash")
    assert "reasoning_effort" not in nla.completion_kwargs("anthropic/claude-haiku-5-5")


def test_ensure_api_key_resolves_profile_and_fallback_providers(monkeypatch):
    import openinterpretability.sessions.providers as providers

    assert nla.ensure_api_key("bare-model") is None

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    assert nla.ensure_api_key("deepseek/deepseek-flash") == "DEEPSEEK_API_KEY"

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(providers, "key", lambda profile: "sk-profile")
    assert nla.ensure_api_key("deepseek/deepseek-flash") == "DEEPSEEK_API_KEY"
    assert os.environ.pop("DEEPSEEK_API_KEY") == "sk-profile"

    monkeypatch.setattr(providers, "key", lambda profile: None)
    assert nla.ensure_api_key("deepseek/deepseek-flash") is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    assert nla.ensure_api_key("openai/gpt-4o-mini") == "OPENAI_API_KEY"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(providers, "dotenv_value", lambda name: "sk-openai-dotenv")
    assert nla.ensure_api_key("openai/gpt-4o-mini") == "OPENAI_API_KEY"
    assert os.environ.pop("OPENAI_API_KEY") == "sk-openai-dotenv"

    monkeypatch.setattr(providers, "dotenv_value", lambda name: None)
    assert nla.ensure_api_key("openai/gpt-4o-mini") is None


def test_explain_appends_kept_dropped_and_skips_failed_calls(tmp_path, monkeypatch):
    _write(tmp_path / "av.positions.jsonl", _positions(4))
    calls = _fake_litellm(monkeypatch, [_REPLY, "<analysis>\nopen", RuntimeError("down"), _REPLY])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv(nla.REASONING_EFFORT_ENV, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    done = CliRunner().invoke(nla.cli, ["explain", "--split", "av", "--max-calls", "4",
                                        "--concurrency", "1", "--out", str(tmp_path)])  # fmt: skip
    assert done.exit_code == 0, done.output
    assert "4/4 calls, $0.03" in done.output and "kept 2, failed 1" in done.output
    rows = nla.read_jsonl(tmp_path / "av.explained.jsonl")
    assert len(rows) == 3 and sum(r["explanation"] is None for r in rows) == 1
    assert {c["model"] for c in calls} == {nla.MODEL}
    assert {c["max_tokens"] for c in calls} == {nla.MAX_TOKENS}
    assert {c["reasoning_effort"] for c in calls} == {"none"}
    prompts = [c["messages"][0]["content"] for c in calls]
    assert all(any(f"<begin_text>prefix {i}<end_text>" in p for p in prompts) for i in range(4))
    # The rerun asks only about the failed call.
    calls = _fake_litellm(monkeypatch, [_REPLY], cost=None)
    done = CliRunner().invoke(
        nla.cli, ["explain", "--split", "av", "--max-calls", "4", "--out", str(tmp_path)]
    )
    assert done.exit_code == 0 and len(calls) == 1
    assert nla.read_jsonl(tmp_path / "av.explained.jsonl")[-1]["cost"] is None


def test_explain_with_nothing_left_makes_no_call(tmp_path, monkeypatch):
    rows = _positions(2)
    _write(tmp_path / "ar.positions.jsonl", rows)
    _write(tmp_path / "ar.explained.jsonl", rows)
    calls = _fake_litellm(monkeypatch, [])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    done = CliRunner().invoke(
        nla.cli, ["explain", "--split", "ar", "--max-calls", "5", "--out", str(tmp_path)]
    )
    assert done.exit_code == 0 and "ar: 0 calls" in done.output and calls == []


def test_explain_reads_the_selected_provider_key_from_dotenv(tmp_path, monkeypatch):
    import openinterpretability.sessions.providers as providers

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(providers, "key", lambda profile: "sk-gemini-dotenv")
    _write(tmp_path / "av.positions.jsonl", [])
    done = CliRunner().invoke(
        nla.cli,
        ["explain", "--split", "av", "--max-calls", "1", "--model", "gemini/gemini-3.8-flash",
         "--out", str(tmp_path)],
    )  # fmt: skip
    assert done.exit_code == 0
    assert os.environ.pop("GEMINI_API_KEY") == "sk-gemini-dotenv"


def test_explain_fails_fast_when_selected_provider_key_is_missing(tmp_path, monkeypatch):
    import openinterpretability.sessions.providers as providers

    _write(tmp_path / "av.positions.jsonl", _positions(1))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(providers, "key", lambda profile: None)
    calls = _fake_litellm(monkeypatch, [_REPLY])
    done = CliRunner().invoke(
        nla.cli, ["explain", "--split", "av", "--max-calls", "1", "--out", str(tmp_path)]
    )
    assert done.exit_code != 0
    assert "no API key for deepseek: set $DEEPSEEK_API_KEY" in done.output
    assert calls == []


def test_explain_allows_keyless_or_unprofiled_model(tmp_path, monkeypatch):
    import openinterpretability.sessions.providers as providers

    _write(tmp_path / "av.positions.jsonl", _positions(1))
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(providers, "dotenv_value", lambda name: None)
    monkeypatch.setattr(providers, "key", lambda profile: None)
    for model in ("ollama/llama3", "bare-model", "anthropic/claude-haiku-5-5"):
        (tmp_path / "av.explained.jsonl").unlink(missing_ok=True)
        calls = _fake_litellm(monkeypatch, [_REPLY])
        done = CliRunner().invoke(
            nla.cli,
            ["explain", "--split", "av", "--max-calls", "1", "--model", model,
             "--out", str(tmp_path)],
        )  # fmt: skip
        assert done.exit_code == 0, done.output
        assert len(calls) == 1 and calls[0]["model"] == model


class _Tokenizer:
    all_special_ids = [0]

    def __call__(self, text, truncation, max_length):
        return {"input_ids": list(range(1, min(len(text), max_length) + 1))}

    def decode(self, ids, skip_special_tokens):
        return f"<{len(ids)} tokens>"


def test_sample_writes_both_sets_from_disjoint_documents(tmp_path, monkeypatch):
    docs = [(f"c:en:{i}", "x" * (40 if i == 0 else 80)) for i in range(6)]
    monkeypatch.setattr(nla, "_documents", lambda start, count: iter(docs[start : start + count]))
    auto = types.SimpleNamespace(from_pretrained=lambda name: _Tokenizer())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=auto))
    done = CliRunner().invoke(nla.cli, ["sample", "--docs", "6", "--out", str(tmp_path)])
    assert done.exit_code == 0, done.output
    assert "6/6 documents" in done.output
    av = nla.read_jsonl(tmp_path / "av.positions.jsonl")
    ar = nla.read_jsonl(tmp_path / "ar.positions.jsonl")
    assert len(av) + len(ar) == 5 * nla.POSITIONS_PER_DOC  # the 40-token document has no position
    assert not {r["doc_id"] for r in av} & {r["doc_id"] for r in ar}
    assert all(r["text"] == f"<{r['n_tokens']} tokens>" for r in av + ar)


def test_documents_reads_shards_until_the_slice_ends(monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    shards = []

    def download(repo, filename, repo_type):
        shards.append(filename)
        return filename

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download)
    )
    monkeypatch.setattr(
        pq, "read_table", lambda path, columns: pa.table({nla.TEXT_COLUMN: ["a", "b", "c"]})
    )
    got = list(nla._documents(2, 3))
    assert got == [
        (f"{nla.CORPUS}:en:2", "c"),
        (f"{nla.CORPUS}:en:3", "a"),
        (f"{nla.CORPUS}:en:4", "b"),
    ]
    assert shards == [nla.CORPUS_SHARD.format(1), nla.CORPUS_SHARD.format(2)]
    assert list(nla._documents(0, 0)) == []
