"""Headless Claude Code sessions and the Claude Code defaults of `explain` (#5831)."""

import json
import os
import sys
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.claude_sessions import (
    ALLOWED_TOOLS,
    DENIED_TOOLS,
    SESSION_RULES,
    TOKEN_ENV,
    Session,
)
from openinterpretability.cli import cli
from openinterpretability.explain_backend import narrator
from openinterpretability.model_worker import WORKER_ENV, default_socket

ROOT = Path(__file__).resolve().parents[1]
FAKE = """#!{python}
import json, os, sys
open(os.environ["CLAUDE_LOG"], "w").write(json.dumps({{
    "args": sys.argv[1:], "prompt": sys.stdin.read(),
    "ledger": os.environ.get("OPENINTERPRETABILITY_COSTS_LOG"),
    "worker": os.environ.get("OPENINTERPRETABILITY_WORKER")}}))
print('{{"result": "RESULT: none tested"}}')
print("to stderr", file=sys.stderr)
sys.exit(4)
"""


def test_the_command_runs_one_session_on_stdin_and_exits_with_claudes_code(tmp_path,
                                                                          monkeypatch):  # fmt: skip
    claude = tmp_path / "claude"
    claude.write_text(FAKE.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("CLAUDE_LOG", str(tmp_path / "seen.json"))
    monkeypatch.delenv(WORKER_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--driver", "", "--max-turns", "9", "--result", "out.json",
            "--log", "err.log", "--ledger", "costs.jsonl", "--no-watch"]  # fmt: skip
    result = CliRunner().invoke(cli, args, input="Run one experiment.\n")  # (rstrip)
    assert result.exit_code == 4
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["prompt"] == f"Run one experiment.\n\n{SESSION_RULES}\n"  # (#9216)
    assert seen["ledger"] == "costs.jsonl"
    assert seen["worker"] == str(default_socket(tmp_path))  # the worktree's own (#9216)
    assert seen["args"][:6] == ["-p", "--output-format", "json", "--permission-mode",
                                "acceptEdits", "--max-turns"]  # fmt: skip
    assert "--model" not in seen["args"]  # '' leaves claude's own model
    assert seen["args"][-len(ALLOWED_TOOLS) :] == list(ALLOWED_TOOLS)
    assert json.loads((tmp_path / "out.json").read_text())["result"] == "RESULT: none tested"
    assert (tmp_path / "err.log").read_text() == "to stderr\n"


def test_a_provider_wraps_claude_in_its_environment():
    command = Session("m", 3, "deepseek").command({"CLAUDE_BIN": "/c"})
    assert command[:9] == ["uv", "run", "--quiet", "open-interpretability", "provider", "exec",
                           "deepseek", "--", "/c"]  # fmt: skip


def test_the_loop_script_launches_its_sessions_through_the_command():
    script = (ROOT / "scripts" / "experiment-loop.sh").read_text()
    assert "open-interpretability claude-session" in script
    assert "ALLOWED_TOOLS" not in script and "claude_args" not in script  # one launcher


def test_inside_claude_code_the_narrator_is_a_subagent(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.setenv("OPENINTERPRETABILITY_EXCHANGE_DIR", str(tmp_path / "ex"))
    said = []
    assert narrator(None, said.append) == "external/claude-code"
    assert said == [f"The narrator is external/claude-code: answer {tmp_path / 'ex'}"
                    "/Narrator.prompt.md with the explanation-narrator agent."]  # fmt: skip
    monkeypatch.delenv("CLAUDECODE")
    assert narrator(None, said.append) is None and len(said) == 1


def test_a_session_loads_only_the_project_settings_and_is_denied_outward_actions():
    command = Session("m", 3).command({"CLAUDE_BIN": "/c"})
    assert command[command.index("--setting-sources") + 1] == "project"
    denied = command[command.index("--disallowedTools") + 1 :][: len(DENIED_TOOLS)]
    assert denied == list(DENIED_TOOLS)
    assert "Bash(gh workflow:*)" in denied and "Bash(uv run python:*)" in denied
    assert "Bash(uv run:*)" not in ALLOWED_TOOLS  # only the package's own command


def test_a_session_token_replaces_the_users_login(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE.replace('"ledger"', '"token": os.environ.get("GH_TOKEN"), "ledger"')
                      .format(python=sys.executable))  # fmt: skip
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("CLAUDE_LOG", str(tmp_path / "seen.json"))
    monkeypatch.setenv(TOKEN_ENV, "scoped")
    paths = [tmp_path / name for name in ("out.json", "err.log", "costs.jsonl")]
    assert Session("", 3).run("go", tmp_path, *paths) == 4
    assert json.loads((tmp_path / "seen.json").read_text())["token"] == "scoped"


STREAM = """#!{python}
import json, sys
sys.stdin.read()
for event in [
    {{"type": "system", "subtype": "init"}},
    {{"type": "assistant", "message": {{"content": [
        {{"type": "text", "text": "Planning the draw."}},
        {{"type": "tool_use", "name": "Bash",
          "input": {{"command": "uv run open-interpretability next"}}}}]}}}},
    {{"type": "user", "message": {{"content": []}}}},
    {{"type": "assistant", "parent_tool_use_id": "t1", "message": {{"content": [
        {{"type": "tool_use", "name": "Read", "input": {{"file_path": "ev.prompt.md"}}}}]}}}},
    {{"type": "result", "result": "work\\nRESULT: none tested", "num_turns": 3,
     "modelUsage": {{"m": {{"outputTokens": 5}}}}}},
]:
    print(json.dumps(event), flush=True)
print("to stderr", file=sys.stderr)
sys.exit(0)
"""


def test_a_watched_session_prints_each_step_and_keeps_the_result(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(STREAM.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--result", "out.json", "--log", "err.log",
            "--ledger", "costs.jsonl"]  # fmt: skip
    result = CliRunner().invoke(cli, args, input="Run one experiment.\n")  # (rstrip)
    assert result.exit_code == 0
    assert result.output.splitlines() == [
        "session started",
        "| Planning the draw.",
        "Bash: uv run open-interpretability next",
        "    Read: ev.prompt.md",
        "turn: RESULT: none tested",
        "done: RESULT: none tested",
    ]
    final = json.loads((tmp_path / "out.json").read_text())
    assert final["num_turns"] == 3 and final["modelUsage"]["m"]["outputTokens"] == 5
    assert len((tmp_path / "out.events.jsonl").read_text().splitlines()) == 5
    assert "out.events.jsonl" in os.listdir(tmp_path)  # this exact name, on any filesystem
    assert (tmp_path / "err.log").read_text() == "to stderr\n"


def test_event_lines_cut_long_lines_and_skip_odd_blocks():
    from openinterpretability.claude_sessions import WIDTH, event_lines

    long = {"type": "tool_use", "name": "Bash", "input": {"command": "x" * 500}}
    (line,) = event_lines({"type": "assistant", "message": {"content": [long, "odd"]}})
    assert len(line) == WIDTH and line.endswith("…")
    odd = {"type": "tool_use", "name": "Mystery", "input": {"n": 1, "why": "a\nb"}}
    assert event_lines({"type": "assistant", "message": {"content": [odd]}}) == ["Mystery: a b"]
    none = {"type": "tool_use", "name": "X", "input": "not a dict"}
    assert event_lines({"type": "assistant", "message": {"content": [none]}}) == ["X: "]
    empty = {"type": "text", "text": "  "}
    assert event_lines({"type": "assistant", "message": {"content": [empty]}}) == []
    assert event_lines({"type": "assistant"}) == []
    assert event_lines({"type": "result", "subtype": "error_max_turns"}) == [
        "turn: error_max_turns"
    ]


def test_a_streamed_command_asks_for_every_event():
    from openinterpretability.claude_sessions import Session

    args = Session("m", 3, stream=True).command({"CLAUDE_BIN": "/c"})
    assert args[1:5] == ["-p", "--output-format", "stream-json", "--verbose"]


def test_follow_keeps_each_event_on_its_own_line(tmp_path):
    from openinterpretability.claude_sessions import event_lines, follow

    said = []
    lines = ['{"type": "system", "subtype": "init"}', "[1]\n", '{"type": "result"}']
    follow(lines, tmp_path / "s.json", said.append)
    events = (tmp_path / "s.events.jsonl").read_text()
    assert events == '{"type": "system", "subtype": "init"}\n[1]\n{"type": "result"}\n'
    assert said == ["session started", "turn: ", "done: "]
    assert event_lines({"type": "system", "subtype": "other"}) == []
    assert event_lines({"subtype": "init"}) == []


def test_only_the_last_result_is_the_end_of_the_session(tmp_path):
    from openinterpretability.claude_sessions import follow

    said = []
    waits = ['{"type": "result", "result": "waiting on the judges", "num_turns": 53}',
             '{"type": "result", "result": "still waiting", "num_turns": null}',
             '{"type": "result", "result": "work\\nRESULT: none x", "num_turns": 3}']  # fmt: skip
    follow(waits, tmp_path / "s.json", said.append)
    assert said == ["turn: waiting on the judges", "turn: still waiting",
                    "turn: RESULT: none x", "done: RESULT: none x"]  # fmt: skip
    final = json.loads((tmp_path / "s.json").read_text())
    assert final["num_turns"] == 56 and final["result"] == "work\nRESULT: none x"
    follow(["not json"], tmp_path / "e.json", said.append)
    assert (tmp_path / "e.json").read_text() == "" and said[-1] == "done: RESULT: none x"


def test_a_session_has_no_turn_limit_unless_one_is_given():
    assert "--max-turns" not in Session("m").command({})
    args = Session("m", 7).command({})
    assert args[args.index("--max-turns") + 1] == "7"
    assert "--max-turns" in Session("m", 1).command({})  # a limit of 1 turn is still a limit


def test_an_agy_session_streams_and_finds_agy_from_the_environment():
    args = Session("m", harness="agy").command({"AGY_BIN": "/opt/agy"})
    assert args[:3] == ["/opt/agy", "-p", ""]  # the prompt defaults to ""
    assert args[args.index("--output-format") + 1] == "stream-json"


def test_an_issue_session_gets_its_prompt_without_the_experiment_rules(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("CLAUDE_LOG", str(tmp_path / "seen.json"))
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--tools", "issue", "--result", "out.json", "--log", "err.log",
            "--ledger", "costs.jsonl", "--no-watch"]  # fmt: skip
    CliRunner().invoke(cli, args, input="Work one issue.")
    assert json.loads((tmp_path / "seen.json").read_text())["prompt"] == "Work one issue."
