"""`open-interpretability ask`: an agent answers under another provider (#8425)."""

import json
import sys

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli_ask import ask_prompt

VALID_PROBES = json.dumps(
    {
        "probes": [
            {"text": f"probe {i}", "rationale": "r", "expected_active": bool(i % 2)}
            for i in range(10)
        ]
    }
)
VALID_DRAFT = json.dumps(
    {
        "explanation": "fires on x",
        "activating_tokens": ["x"],
        "mechanism": "retrospective",
        "counterfactuals": [
            {
                "base_prompt": f"a {i}",
                "counterfactual_prompt": f"b {i}",
                "expected_delta": 0.5,
                "rationale": "r",
            }
            for i in range(3)
        ],
    }
)

FAKE = """#!{python}
import json, os, pathlib, sys
open(os.environ["SEEN"], "w").write(json.dumps({{
    "args": sys.argv[1:], "prompt": sys.stdin.read(), "base": os.environ.get("ANTHROPIC_BASE_URL"),
    "ledger": os.environ.get("OPENINTERPRETABILITY_COSTS_LOG")}}))
if os.environ.get("WRITE_ANSWER"):
    pathlib.Path(os.environ["WRITE_ANSWER"]).write_text(os.environ["ANSWER_TEXT"])
print('{{"result": "RESULT: ' + os.environ.get("RESULT_PATH", "ex/review.probes.json") + '"}}')
sys.exit(0)
"""


def test_ask_runs_the_agent_in_a_session_under_the_provider(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("WRITE_ANSWER", "ex/review.probes.json")
    monkeypatch.setenv("ANSWER_TEXT", VALID_PROBES)
    monkeypatch.setenv("MUSE_API_KEY", "k")
    monkeypatch.delenv("OPENINTERPRETABILITY_COSTS_LOG", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ex").mkdir(exist_ok=True)
    (tmp_path / "ex" / "review.prompt.md").write_text("review this")
    args = ["ask", "--provider", "muse", "--agent", "neuron-reviewer", "ex/review.prompt.md"]
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    # The canonical name, which `--agent-model` takes (core/agent_names.py, #9215).
    model = out.stdout.splitlines()[0]
    assert out.stderr.splitlines()[
        0
    ] == (  # "review this" is not a whole prompt, so no call is made (#9977)
        "The direct call failed, so a session answers: the prompt has no system part or names "
        "no answer file"
    )
    assert model == "model: external/muse-spark-1.3"
    assert "No usage recorded" in out.output  # the fake wrote no answer or transcript
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["base"] == "https://api.meta.ai"  # the provider's own API
    assert seen["prompt"] == ask_prompt(
        "neuron-reviewer", tmp_path.joinpath("ex/review.prompt.md").relative_to(tmp_path)
    )
    assert seen["args"][seen["args"].index("--model") + 1] == "muse-spark-1.3-contributor"
    assert seen["args"][seen["args"].index("--max-turns") + 1] == "40"
    assert seen["ledger"] == "ex/review.costs.jsonl"
    assert (tmp_path / "ex" / "review.session.json").exists()
    assert (tmp_path / "ex" / "review.session.log").exists()


def _ask(tmp_path, monkeypatch, provider, agent, answer):
    """Run ``ask`` with ``answer`` as the direct call, and say if a session started."""
    from openinterpretability import ask_direct
    from openinterpretability.claude_sessions import Session

    started = []
    monkeypatch.setattr(ask_direct, "answer", answer)
    monkeypatch.setattr(Session, "run", lambda *a, **k: started.append(1) or 3)
    path = tmp_path / "review.prompt.md"
    path.write_text("p")
    args = ["ask", "--provider", provider, "--agent", agent, str(path)]
    return CliRunner().invoke(cli, args), started, path


def test_a_reviewer_is_answered_with_a_direct_call_and_no_session(tmp_path, monkeypatch):
    seen = []

    def answer(profile, prompt):
        seen.append((profile.name, prompt))
        return "a.json"

    out, started, path = _ask(tmp_path, monkeypatch, "muse", "neuron-reviewer", answer)
    assert (out.exit_code, started, seen) == (0, [], [("muse", path)])
    assert out.output == (
        "muse answered a.json with a direct call\nmodel: external/muse-spark-1.3\n"
    )


def test_a_proposer_and_a_provider_with_no_endpoint_use_a_session(tmp_path, monkeypatch):
    def never(profile, prompt):
        raise AssertionError("called")

    for provider, agent in (("muse", "neuron-proposer"), ("anthropic", "neuron-reviewer")):
        out, started, _ = _ask(tmp_path, monkeypatch, provider, agent, never)
        assert (out.exit_code, started) == (3, [1])
        assert "direct call" not in out.output


def test_ask_refuses_an_unknown_provider(tmp_path):
    prompt = tmp_path / "p.md"
    prompt.write_text("x")
    out = CliRunner().invoke(cli, ["ask", "--provider", "nope", "--agent", "a", str(prompt)])
    assert out.exit_code == 2 and "unknown provider" in out.output


ANSWERS = """#!{python}
import os, pathlib
pathlib.Path("ex/review.probes.json").write_text(os.environ["ANSWER_TEXT"])
print('{{"session_id": "s-1", "result": "done\\\\nRESULT: ex/review.probes.json"}}')
"""


def _asked(tmp_path, monkeypatch, transcript: bool, answer_text: str = VALID_PROBES):
    claude = tmp_path / "claude"
    claude.write_text(ANSWERS.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("ANSWER_TEXT", answer_text)
    monkeypatch.setenv("MUSE_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ex").mkdir(exist_ok=True)
    (tmp_path / "ex" / "review.prompt.md").write_text("review this")
    if transcript:
        folder = tmp_path / "config" / "projects" / "p" / "s-1" / "subagents"
        folder.mkdir(parents=True)
        line = {
            "type": "assistant",
            "timestamp": "2026-12-04T00:00:00Z",
            "message": {
                "id": "m1",
                "model": "muse-spark-1.3",
                "usage": {"input_tokens": 7, "output_tokens": 3},
            },
        }
        (folder / "agent-a1.jsonl").write_text(json.dumps(line) + "\n")
    args = ["ask", "--provider", "muse", "--agent", "neuron-reviewer", "ex/review.prompt.md"]
    return CliRunner().invoke(cli, args)


def test_ask_records_the_subagents_usage_next_to_its_answer(tmp_path, monkeypatch):
    out = _asked(tmp_path, monkeypatch, transcript=True)
    assert out.exit_code == 0, out.output
    usage = json.loads((tmp_path / "ex" / "review.probes.usage.json").read_text())
    assert usage["input_tokens"] == 7 and usage["output_tokens"] == 3
    assert usage["forbidden_reads"] == []  # a reviewer's answer: its isolation is checked
    assert "Wrote ex/review.probes.usage.json" in out.output


def test_ask_without_a_transcript_records_no_usage_and_goes_on(tmp_path, monkeypatch):
    out = _asked(tmp_path, monkeypatch, transcript=False)
    assert out.exit_code == 0, out.output
    assert "No usage recorded" in out.output
    assert not (tmp_path / "ex" / "review.probes.usage.json").exists()


def test_a_failed_session_records_no_usage(tmp_path, monkeypatch):
    monkeypatch.setattr("openinterpretability.claude_sessions.Session.run", lambda *a: 3)
    seen = []
    monkeypatch.setattr("openinterpretability.cli_ask.record_usage", seen.append)
    monkeypatch.setenv("MUSE_API_KEY", "k")
    prompt = tmp_path / "p.prompt.md"
    prompt.write_text("x")
    out = CliRunner().invoke(cli, ["ask", "--provider", "muse", "--agent", "a", str(prompt)])
    assert out.exit_code == 3 and seen == []
    assert "model: external/muse-spark-1.3" in out.output


def test_a_result_that_is_not_json_records_no_usage(tmp_path, capsys):
    from openinterpretability.cli_ask import record_usage

    result = tmp_path / "r.session.json"
    result.write_text("not JSON")
    record_usage(result)
    assert "No usage recorded" in capsys.readouterr().err


def _transcript(path, tokens, reads=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    message = {"id": "m", "model": "muse-spark-1.3", "usage": {"input_tokens": tokens}}
    lines = [{"type": "assistant", "timestamp": "2026-12-04T00:00:00Z", "message": message}]
    if reads:
        use = {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": reads}}
        lines.append({"message": {"content": [use]}})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_ask_records_the_newest_subagent_transcript(tmp_path, monkeypatch):
    import os

    from openinterpretability.cli_ask import record_usage

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    folder = tmp_path / "config" / "projects" / "p" / "s-2" / "subagents"
    os.utime(_transcript(folder / "agent-b.jsonl", 5), (1, 1))  # the older one
    os.utime(_transcript(folder / "agent-a.jsonl", 9), (2, 2))
    answer = tmp_path / "ev.hypothesis.json"
    answer.write_text("{}")
    result = tmp_path / "r.session.json"
    result.write_text(json.dumps({"session_id": "s-2", "result": f"RESULT: {answer}"}))
    record_usage(result)
    usage = json.loads((tmp_path / "ev.hypothesis.usage.json").read_text())
    assert usage["input_tokens"] == 9


def test_a_reviewers_blocked_read_is_recorded(tmp_path, monkeypatch, capsys):
    from openinterpretability.cli_costs import write_usage

    monkeypatch.chdir(tmp_path)
    transcript = _transcript(tmp_path / "agent-r.jsonl", 1, reads="submissions/s.json")
    answer = tmp_path / "review.probes.json"
    answer.write_text("{}")
    write_usage(transcript, answer)
    usage = json.loads((tmp_path / "review.probes.usage.json").read_text())
    assert usage["forbidden_reads"] == ["submissions/s.json"]
    assert "review --probes` will refuse" in capsys.readouterr().err


def test_ask_selects_narrow_tool_profiles_by_agent(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("WRITE_ANSWER", "ex/review.probes.json")
    monkeypatch.setenv("ANSWER_TEXT", VALID_PROBES)
    monkeypatch.setenv("MUSE_API_KEY", "k")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ex").mkdir(exist_ok=True)
    (tmp_path / "ex" / "p.prompt.md").write_text("prompt")

    monkeypatch.setenv("WRITE_ANSWER", "ex/p.probes.json")
    monkeypatch.setenv("ANSWER_TEXT", VALID_PROBES)
    out = CliRunner().invoke(
        cli, ["ask", "--provider", "muse", "--agent", "neuron-reviewer", "ex/p.prompt.md"]
    )
    assert out.exit_code == 0, out.output
    args = json.loads((tmp_path / "seen.json").read_text())["args"]
    disallowed = args[args.index("--disallowedTools") + 1 : args.index("--allowedTools")]
    assert "Bash" in disallowed and "Edit" in disallowed

    monkeypatch.setenv("WRITE_ANSWER", "ex/p.hypothesis.json")
    monkeypatch.setenv("ANSWER_TEXT", VALID_DRAFT)
    monkeypatch.setenv("RESULT_PATH", "ex/p.hypothesis.json")
    out2 = CliRunner().invoke(
        cli, ["ask", "--provider", "muse", "--agent", "neuron-proposer", "ex/p.prompt.md"]
    )
    assert out2.exit_code == 0, out2.output
    args2 = json.loads((tmp_path / "seen.json").read_text())["args"]
    disallowed2 = args2[args2.index("--disallowedTools") + 1 : args2.index("--allowedTools")]
    allowed2 = args2[args2.index("--allowedTools") + 1 :]
    assert "Bash(git:*)" in disallowed2 and "Edit" in disallowed2
    assert "Bash(uv run open-interpretability:*)" in allowed2


def test_record_usage_confines_answer_and_validates_session_id(tmp_path, monkeypatch, capsys):
    from openinterpretability.cli_ask import record_usage

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    folder = tmp_path / "config" / "projects" / "p" / "s-3" / "subagents"
    _transcript(folder / "agent-a.jsonl", 5)

    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    ex = tmp_path / "ex"
    ex.mkdir()
    result = ex / "r.session.json"
    result.write_text(json.dumps({"session_id": "s-3", "result": f"RESULT: {outside}"}))
    record_usage(result)
    assert not (tmp_path / "outside.usage.json").exists()
    assert "No usage recorded" in capsys.readouterr().err

    inside = ex / "ev.hypothesis.json"
    inside.write_text("{}")
    _transcript(tmp_path / "config" / "projects" / "p" / "None" / "subagents" / "agent-n.jsonl", 5)
    for bad_id in ["*", "../s-3", 123, "s/3", None]:
        result.write_text(json.dumps({"session_id": bad_id, "result": f"RESULT: {inside}"}))
        record_usage(result)
        assert not (ex / "ev.hypothesis.usage.json").exists()

    # A non-reviewer session with a valid RESULT does not rewrite sibling probes usage files.
    sibling_probes = ex / "review.probes.json"
    sibling_probes.write_text("{}")
    result.write_text(json.dumps({"session_id": "s-3", "result": f"RESULT: {inside}"}))
    record_usage(result, agent="neuron-proposer")
    assert (ex / "ev.hypothesis.usage.json").exists()
    assert not (ex / "review.probes.usage.json").exists()


def test_record_usage_audits_reviewer_probes_across_all_subagents_and_rounds(
    tmp_path, monkeypatch, capsys
):
    import os

    from openinterpretability.cli_ask import record_usage

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    ex = tmp_path / "ex"
    ex.mkdir()
    probes = ex / "review.probes.json"
    probes.write_text("{}")
    (ex / "dir.probes.json").mkdir()
    other = ex / "review.prompt.md"
    other.write_text("prompt")

    folder = tmp_path / "config" / "projects" / "p" / "s-4" / "subagents"
    t0 = _transcript(folder / "agent-0.jsonl", 3)
    t1 = _transcript(folder / "agent-1.jsonl", 5, reads="submissions/s.json")
    t2 = _transcript(folder / "agent-2.jsonl", 9)
    os.utime(t0, (1, 1))
    os.utime(t1, (2, 2))
    os.utime(t2, (3, 3))

    # Even when RESULT points to review.prompt.md, neuron-reviewer still audits review.probes.json
    # across every subagent transcript in the session.
    result = ex / "review.session.json"
    result.write_text(json.dumps({"session_id": "s-4", "result": f"RESULT: {other}"}))
    record_usage(result, agent="neuron-reviewer")
    usage = json.loads((ex / "review.probes.usage.json").read_text())
    assert usage["input_tokens"] == 9
    assert usage["forbidden_reads"] == ["submissions/s.json"]

    # When RESULT names review.probes.json directly, it is written once (not duplicated).
    capsys.readouterr()
    result.write_text(json.dumps({"session_id": "s-4", "result": f"RESULT: {probes}"}))
    record_usage(result, agent="neuron-reviewer")
    assert capsys.readouterr().out.count("Wrote ") == 1

    # Round 2 with a clean subagent preserves round 1's forbidden_reads instead of overwriting.
    folder2 = tmp_path / "config" / "projects" / "p" / "s-5" / "subagents"
    _transcript(folder2 / "agent-3.jsonl", 4)
    result.write_text(json.dumps({"session_id": "s-5", "result": "no result line"}))
    record_usage(result, agent="neuron-reviewer")
    usage2 = json.loads((ex / "review.probes.usage.json").read_text())
    assert usage2["input_tokens"] == 4
    assert usage2["forbidden_reads"] == ["submissions/s.json"]


def test_write_usage_handles_duplicate_reads_and_corrupt_prior_usage(tmp_path, monkeypatch, capsys):
    from openinterpretability.cli_costs import write_usage

    monkeypatch.chdir(tmp_path)
    probes = tmp_path / "review.probes.json"
    probes.write_text("{}")
    prior = tmp_path / "review.probes.usage.json"
    prior.write_text("not json")

    def _tried_transcript(path, target):
        path.parent.mkdir(parents=True, exist_ok=True)
        use = {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": target}}
        res = {"type": "tool_result", "tool_use_id": "t1", "is_error": True}
        lines = [
            {
                "type": "assistant",
                "timestamp": "2026-12-04T00:00:00Z",
                "message": {"id": "m", "model": "muse-spark-1.3", "usage": {"input_tokens": 1}},
            },
            {"message": {"content": [use]}},
            {"message": {"content": [res]}},
        ]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return path

    t1 = _transcript(tmp_path / "a1.jsonl", 1, reads="submissions/s.json")
    t2 = _transcript(tmp_path / "a2.jsonl", 2, reads="submissions/s.json")
    t3 = _tried_transcript(tmp_path / "a3.jsonl", "wiki/experiments/x.json")
    t4 = _tried_transcript(tmp_path / "a4.jsonl", "wiki/experiments/x.json")
    t5 = _tried_transcript(tmp_path / "a5.jsonl", "wiki/experiments/y.json")
    write_usage(t2, probes, extra_transcripts=(t1, t3, t4, t5))
    out_err = capsys.readouterr()
    assert (
        "The reviewer tried to read blocked paths: "
        "wiki/experiments/x.json, wiki/experiments/y.json\n"
    ) in out_err.err
    assert (
        "warning: the reviewer read blocked paths, so `review --probes` will refuse "
        f"{probes}: submissions/s.json. Run a new reviewer.\n"
    ) in out_err.err
    raw = prior.read_text()
    assert raw.startswith('{\n  "at":')
    usage = json.loads(raw)
    assert usage["forbidden_reads"] == ["submissions/s.json"]

    # Multiple reads, cache token totals, and non-list/non-string prior forbidden_reads.
    prior.write_text(json.dumps({"forbidden_reads": ["wiki/experiments/a.json", 42]}))
    t_cache = tmp_path / "ac.jsonl"
    msg = {
        "id": "m",
        "model": "muse-spark-1.3",
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 70,
            "cache_creation": {
                "ephemeral_1h_input_tokens": 40,
            },
            "output_tokens": 5,
        },
    }
    t_cache.write_text(
        json.dumps({"type": "assistant", "timestamp": "2026-12-04T00:00:00Z", "message": msg})
        + "\n"
    )
    capsys.readouterr()
    write_usage(t_cache, probes, extra_transcripts=(t2,))
    captured = capsys.readouterr()
    assert "100 input (20 cache reads) + 5 output tokens." in captured.out
    assert (
        f"{probes}: wiki/experiments/a.json, submissions/s.json. Run a new reviewer.\n"
    ) in captured.err
    assert json.loads(prior.read_text())["forbidden_reads"] == [
        "wiki/experiments/a.json",
        "submissions/s.json",
    ]
    prior.write_text(json.dumps({"forbidden_reads": "not-a-list"}))
    write_usage(t2, probes)
    assert json.loads(prior.read_text())["forbidden_reads"] == ["submissions/s.json"]


def test_ask_repairs_trailing_text_after_json_and_succeeds(tmp_path, monkeypatch):
    from openinterpretability.agents.reviewer import ProbeSet

    out = _asked(
        tmp_path, monkeypatch, transcript=True, answer_text=VALID_PROBES + "\n</content>\n"
    )
    assert out.exit_code == 0, out.output
    assert "Repaired ex/review.probes.json: stripped extra text around the JSON" in out.output
    repaired = (tmp_path / "ex" / "review.probes.json").read_text()
    assert "</content>" not in repaired
    assert repaired.startswith('{\n  "probes":') and repaired.endswith("\n")
    assert len(ProbeSet.model_validate_json(repaired).probes) == 10


def test_ask_refuses_invalid_or_missing_answer_loudly(tmp_path, monkeypatch):
    # Invalid JSON with trailing text fails schema validation and exits non-zero.
    out = _asked(tmp_path, monkeypatch, transcript=True, answer_text='{"probes": []}\n</content>\n')
    assert out.exit_code == 1
    assert "Invalid neuron-reviewer answer in ex/review.probes.json" in out.output
    assert "at least 10 items" in out.output
    # Usage is still recorded before failing so tokens and forbidden reads are not lost.
    assert (tmp_path / "ex" / "review.probes.usage.json").exists()

    # Non-JSON and truncated JSON fail loudly too.
    for bad in ("not json at all", '{"probes": ['):
        out_bad = _asked(tmp_path, monkeypatch, transcript=False, answer_text=bad)
        assert out_bad.exit_code == 1
        assert "Invalid neuron-reviewer answer in ex/review.probes.json" in out_bad.output
        assert "Invalid JSON" in out_bad.output


def test_validate_answer_schemas_and_missing_file(tmp_path, capsys):
    from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer
    from openinterpretability.agents.narrator import Narrative
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.cli_ask import _answer_schema, _extract_json, validate_answer
    from openinterpretability.core.answer_records import AnswerClaim, AnswerProbes

    assert _extract_json("123") is None
    assert _extract_json(' {"a": 1}') == '{"a": 1}'
    assert _extract_json('x {"a": 1} y') == '{"a": 1}'

    assert _answer_schema("neuron-reviewer", None) is ProbeSet
    assert _answer_schema("neuron-proposer", None) is HypothesisDraft
    assert _answer_schema("answer-proposer", None) is AnswerClaim
    assert _answer_schema("answer-reviewer", None) is AnswerProbes
    assert _answer_schema("explanation-narrator", None) is Narrative
    assert _answer_schema("explanation-judge", tmp_path / "s.detection.json") is DetectionAnswer
    assert _answer_schema("explanation-judge", tmp_path / "s.fuzzing.json") is FuzzingAnswer
    assert _answer_schema("explanation-judge", tmp_path / "s.other.json") is None
    assert _answer_schema("explanation-judge", None) is None
    assert _answer_schema("unknown-agent", None) is None

    assert validate_answer(None, "unknown-agent") is None
    assert validate_answer(None, "neuron-reviewer") == (
        "Invalid neuron-reviewer answer: answer file was not written"
    )
    missing = tmp_path / "missing.probes.json"
    assert validate_answer(missing, "neuron-reviewer") == (
        f"Invalid neuron-reviewer answer: {missing} was not written"
    )
    # Leading code fence and trailing text are both stripped.
    fenced = tmp_path / "fenced.probes.json"
    fenced.write_text(f"```json\n{VALID_PROBES}\n```\n</content>\n")
    assert validate_answer(fenced, "neuron-reviewer") is None
    assert "Repaired" in capsys.readouterr().err
    assert len(ProbeSet.model_validate_json(fenced.read_text()).probes) == 10
    # Valid JSON needs no repair and prints nothing.
    assert validate_answer(fenced, "neuron-reviewer") is None
    assert capsys.readouterr().err == ""
    # Judge schema uses the answer filename suffix.
    bad_det = tmp_path / "score.detection.json"
    bad_det.write_text("{}")
    err = validate_answer(bad_det, "explanation-judge") or ""
    assert "Invalid explanation-judge answer" in err


def test_two_sessions_in_one_folder_write_only_their_own_usage_files(tmp_path, monkeypatch):
    import os

    from openinterpretability.cli_ask import _answer_from_prompt, _session_answer, record_usage

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    ex = tmp_path / "ex"
    ex.mkdir()

    # Two units share one folder, including a check prompt for unit-a.
    prompt_a = ex / "unit-a.check.prompt.md"
    prompt_a.write_text(
        "# Prompt\n\nCheck.\n\n# Response\n\nWrite JSON to `ex/unit-a.probes.json`.\n"
    )
    prompt_b = ex / "unit-b.prompt.md"
    prompt_b.write_text(
        "# Prompt\n\nReview.\n\n# Response\n\nWrite JSON to `ex/unit-b.probes.json`.\n"
    )
    probes_a = ex / "unit-a.probes.json"
    probes_b = ex / "unit-b.probes.json"
    probes_a.write_text(VALID_PROBES)
    probes_b.write_text(VALID_PROBES)
    os.utime(probes_a, (1, 1))
    os.utime(probes_b, (9, 9))  # unit-b is newer than unit-a

    _transcript(tmp_path / "config" / "projects" / "p" / "s-a" / "subagents" / "agent-1.jsonl", 11)
    _transcript(tmp_path / "config" / "projects" / "p" / "s-b" / "subagents" / "agent-1.jsonl", 22)

    # Even when unit-a omits RESULT:, it writes ONLY unit-a.probes.usage.json.
    result_a = ex / "unit-a.check.session.json"
    result_a.write_text(json.dumps({"session_id": "s-a", "result": "done"}))
    record_usage(result_a, agent="neuron-reviewer", prompt=prompt_a)
    assert json.loads((ex / "unit-a.probes.usage.json").read_text())["input_tokens"] == 11
    assert not (ex / "unit-b.probes.usage.json").exists()

    # Without prompt, unit-a.check.session.json still maps to unit-a.probes.json only.
    assert _session_answer(result_a, agent="neuron-reviewer") == probes_a
    # Session b writes ONLY unit-b.probes.usage.json and leaves unit-a untouched.
    result_b = ex / "unit-b.session.json"
    result_b.write_text(json.dumps({"session_id": "s-b", "result": f"RESULT: {probes_a}"}))
    record_usage(result_b, agent="neuron-reviewer", prompt=prompt_b)
    assert json.loads((ex / "unit-b.probes.usage.json").read_text())["input_tokens"] == 22
    assert json.loads((ex / "unit-a.probes.usage.json").read_text())["input_tokens"] == 11

    # _answer_from_prompt rejects paths outside root and unreadable prompts.
    bad_prompt = ex / "escape.prompt.md"
    bad_prompt.write_text(
        f"# Prompt\n\nX\n\n# Response\n\nWrite to `{tmp_path / 'outside.json'}`.\n"
    )
    assert _answer_from_prompt(bad_prompt, ex.resolve()) is None
    assert _answer_from_prompt(ex / "nonexistent.prompt.md", ex.resolve()) is None

    # Fallback when agent is None and RESULT: is absent uses only result's own probes file.
    result_a_plain = ex / "unit-a.session.json"
    result_a_plain.write_text(json.dumps({"session_id": "s-a", "result": "no result"}))
    assert _session_answer(result_a_plain) == probes_a
    assert _session_answer(ex / "missing.session.json") is None

    # record_usage uses prompt's # Response path even when its stem differs from result's stem.
    named = ex / "named.probes.json"
    named.write_text(VALID_PROBES)
    custom_prompt = ex / "custom.prompt.md"
    custom_prompt.write_text(
        "# Prompt\n\nX\n\n# Response\n\nWrite JSON to `ex/named.probes.json`.\n"
    )
    custom_result = ex / "custom.session.json"
    custom_result.write_text(json.dumps({"session_id": "s-a", "result": "done"}))
    record_usage(custom_result, agent="neuron-reviewer", prompt=custom_prompt)
    assert json.loads((ex / "named.probes.usage.json").read_text())["input_tokens"] == 11
