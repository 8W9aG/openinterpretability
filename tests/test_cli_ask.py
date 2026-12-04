"""`open-interpretability ask`: an agent answers under another provider (#8425)."""

import json
import sys

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli_ask import ask_prompt

FAKE = """#!{python}
import json, os, sys
open(os.environ["SEEN"], "w").write(json.dumps({{
    "args": sys.argv[1:], "prompt": sys.stdin.read(), "base": os.environ.get("ANTHROPIC_BASE_URL"),
    "ledger": os.environ.get("OPENINTERPRETABILITY_COSTS_LOG")}}))
print('{{"result": "RESULT: ex/review.probes.json"}}')
sys.exit(0)
"""


def test_ask_runs_the_agent_in_a_session_under_the_provider(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("MUSE_API_KEY", "k")
    monkeypatch.delenv("OPENINTERPRETABILITY_COSTS_LOG", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ex").mkdir()
    (tmp_path / "ex" / "review.prompt.md").write_text("review this")
    args = ["ask", "--provider", "muse", "--agent", "neuron-reviewer", "ex/review.prompt.md"]
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    # The canonical name, which `--agent-model` takes (core/agent_names.py, #9215).
    assert out.output.splitlines()[0] == "model: external/muse-spark-1.3"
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


def test_ask_refuses_an_unknown_provider(tmp_path):
    prompt = tmp_path / "p.md"
    prompt.write_text("x")
    out = CliRunner().invoke(cli, ["ask", "--provider", "nope", "--agent", "a", str(prompt)])
    assert out.exit_code == 2 and "unknown provider" in out.output


ANSWERS = """#!{python}
import os, pathlib
pathlib.Path("ex/review.probes.json").write_text("{{}}")
print('{{"session_id": "s-1", "result": "done\\\\nRESULT: ex/review.probes.json"}}')
"""


def _asked(tmp_path, monkeypatch, transcript: bool):
    claude = tmp_path / "claude"
    claude.write_text(ANSWERS.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("MUSE_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ex").mkdir()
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
