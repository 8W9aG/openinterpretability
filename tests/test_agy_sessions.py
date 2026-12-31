"""Antigravity (agy) sessions for the loops (#8430)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.sessions import agy_sessions as agy
from openinterpretability.sessions import claude_sessions as sessions
from openinterpretability.sessions.claude_sessions import SESSION_RULES, Session
from tests.conftest import unstamped

ROOT = Path(__file__).resolve().parents[1]
# The checkout itself, also from mutation testing's copy (mutants/), which has no .agents.
CHECKOUT = Path(
    subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True,
                   text=True, check=True).stdout.strip()
)  # fmt: skip

# A fake agy: the events of agy 1.5.22's headless stream-json, as a real run printed them.
# With "-IS", it runs without site, the venv's .pth files and the PYTHON* variables.
# The path of seen.json is in its text, not in the environment. So fewer things on one
# machine can make it exit 1 (#13260).
FAKE = """#!{python} -IS
import json, os, sys
with open({seen!r}, "w") as seen:
    seen.write(json.dumps({{"args": sys.argv[1:],
        "product": os.environ.get("OPENINTERPRETABILITY_AGENT_PRODUCT")}}))
events = [
    {{"event": "init", "conversation_id": "c", "init": {{"cwd": os.getcwd()}}}},
    {{"event": "step_update", "step_update": {{"step_index": 0, "state": "DONE",
      "step_type": "user_input"}}}},
    {{"event": "step_update", "step_update": {{"step_index": 1, "state": "ACTIVE",
      "tool_info": {{"name": "run_command", "parameters": {{"CommandLine": "make check"}}}}}}}},
    {{"event": "step_update", "step_update": {{"step_index": 2, "state": "ACTIVE",
      "subagent_info": {{"subagents": [
          {{"type_name": "neuron-proposer", "role": "proposer"}}]}}}}}},
    {{"event": "step_update", "step_update": {{"step_index": 3, "state": "ACTIVE",
      "text_delta": "All "}}}},
    {{"event": "step_update", "step_update": {{"step_index": 3, "state": "DONE",
      "text_delta": "done.\\nRESULT: none tested"}}}},
    {{"event": "result", "result": {{"status": "SUCCESS",
      "response": "All done.\\nRESULT: none tested",
      "num_turns": 6, "usage": {{"input_tokens": 100, "output_tokens": 20,
      "cache_read_tokens": 900, "thinking_tokens": 5, "total_tokens": 1025}}}}}},
]
for event in events:
    print(json.dumps(event), flush=True)
"""


def fake_agy(folder: Path) -> Path:
    """Write the fake agy in ``folder``. It records its arguments in ``seen.json`` there."""
    fake = folder / "agy"
    fake.write_text(FAKE.format(python=sys.executable, seen=str(folder / "seen.json")))
    fake.chmod(0o755)
    return fake


def session_message(out, folder: Path) -> str:
    """The CLI's output, its exception and the session's ``err.log``, for a failed assertion.

    The fake agy's stderr goes to err.log. Without it, a failure showed only "exit 1" (#13260).
    """
    log = folder / "err.log"
    stderr = log.read_text() if log.exists() else "(no err.log)"
    return f"output: {out.output!r}\nexception: {out.exception!r}\nerr.log:\n{stderr}"


def test_an_agy_session_streams_its_steps_and_keeps_a_claude_shaped_result(tmp_path, monkeypatch):
    monkeypatch.setenv("AGY_BIN", str(fake_agy(tmp_path)))
    monkeypatch.setenv("OPENINTERPRETABILITY_AGENT_PRODUCT", "claude-code-loop")
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--harness", "agy", "--driver", "", "--result", "out.json",
            "--log", "err.log", "--ledger", "costs.jsonl"]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="Run one experiment.")
    assert out.exit_code == 0, session_message(out, tmp_path)
    assert unstamped(out.output.splitlines()) == [
        "session started",
        "run_command: make check",
        "subagent: neuron-proposer (proposer)",
        "| All done.",
        "| RESULT: none tested",  # every line of the message (#8850)
        "turn: All done.",
        "  RESULT: none tested",
        "done: All done.",
        "  RESULT: none tested",
    ]
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["args"][:2] == ["-p", f"Run one experiment.\n\n{SESSION_RULES}\n"]
    assert "--dangerously-skip-permissions" in seen["args"] and "--model" not in seen["args"]
    assert seen["product"] == "antigravity-loop"  # always, so its reviews are marked
    final = json.loads((tmp_path / "out.json").read_text())
    assert final["result"].endswith("RESULT: none tested") and final["num_turns"] == 6
    assert final["modelUsage"] == {"agy": {"inputTokens": 100, "outputTokens": 20,
                                           "cacheReadInputTokens": 900,
                                           "cacheCreationInputTokens": 0}}  # fmt: skip
    assert final["harness"] == "agy" and final["is_error"] is False


def test_an_agy_session_that_exits_before_reading_its_prompt_keeps_its_result(
    tmp_path, monkeypatch
):
    # The fake never reads stdin. A prompt larger than the pipe buffer (64 kB) breaks the pipe
    # every time. On macOS, a fast child broke it by chance. Click then exited 1 silently (#14188).
    monkeypatch.setenv("AGY_BIN", str(fake_agy(tmp_path)))
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--harness", "agy", "--result", "out.json", "--log", "err.log",
            "--ledger", "c.jsonl"]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="x" * 100_000)
    assert out.exit_code == 0, session_message(out, tmp_path)
    assert unstamped(out.output.splitlines())[-1] == "  RESULT: none tested"
    assert json.loads((tmp_path / "out.json").read_text())["num_turns"] == 6


def test_a_session_whose_cli_exits_before_the_prompt_is_flushed_keeps_its_exit_code(
    tmp_path, monkeypatch
):
    # The race on macOS, made certain: the child exits before the parent writes a short prompt.
    # The prompt waits in the pipe's buffer, and close() flushes it into a broken pipe (#14188).
    real = subprocess.Popen

    def exited(*args, **kwargs):
        proc = real(*args, **kwargs)
        proc.wait()
        return proc

    monkeypatch.setattr(sessions.subprocess, "Popen", exited)
    monkeypatch.setenv("AGY_BIN", str(fake_agy(tmp_path)))
    code = Session(harness="agy").run("x", tmp_path, tmp_path / "out.json",
                                      tmp_path / "err.log", tmp_path / "c.jsonl")  # fmt: skip
    assert code == 0 and json.loads((tmp_path / "out.json").read_text())["num_turns"] == 6


def test_a_streamed_session_runs_in_its_worktree_with_the_session_environment(
    tmp_path, monkeypatch
):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGY_BIN", str(tmp_path / "missing"))  # only the session's env has agy
    fake = fake_agy(tmp_path)
    plain = sessions.session_env
    monkeypatch.setattr(sessions, "session_env",
                        lambda *args: {**plain(*args), "AGY_BIN": str(fake)})  # fmt: skip
    seen: list[str] = []
    code = Session(harness="agy").run("x", work, tmp_path / "out.json", tmp_path / "err.log",
                                      tmp_path / "c.jsonl", seen.append)  # fmt: skip
    assert code == 0, (tmp_path / "err.log").read_text()
    assert seen == []  # not streamed, so it echoes nothing
    init = json.loads((tmp_path / "out.events.jsonl").read_text().splitlines()[0])
    assert init["init"]["cwd"] == str(work)


def test_a_quiet_agy_session_still_translates_its_result(tmp_path, monkeypatch):
    monkeypatch.setenv("AGY_BIN", str(fake_agy(tmp_path)))
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--harness", "agy", "--driver", "gemini-pro", "--no-watch",
            "--result", "out.json", "--log", "err.log", "--ledger", "c.jsonl"]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="x")
    assert out.exit_code == 0 and out.output == "", session_message(out, tmp_path)
    assert "gemini-pro" in json.loads((tmp_path / "out.json").read_text())["modelUsage"]
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["args"][-2:] == ["--model", "gemini-pro"]


def test_a_failed_agy_exits_with_its_code_and_the_message_shows_its_stderr(tmp_path, monkeypatch):
    fake = tmp_path / "agy"
    fake.write_text(f"#!{sys.executable} -IS\nimport sys\nsys.exit('agy broke')\n")
    fake.chmod(0o755)
    monkeypatch.setenv("AGY_BIN", str(fake))
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--harness", "agy", "--no-watch", "--result", "out.json",
            "--log", "err.log", "--ledger", "c.jsonl"]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="x")
    assert out.exit_code == 1
    assert unstamped(session_message(out, tmp_path).split("err.log:\n")[1].splitlines()) == [
        "agy broke"
    ]
    assert "(no err.log)" in session_message(out, tmp_path / "elsewhere")


def test_agy_refuses_a_claude_code_provider(tmp_path):
    args = [
        "claude-session",
        "--harness",
        "agy",
        "--provider",
        "zai",
        "--result",
        str(tmp_path / "r"),
        "--log",
        str(tmp_path / "l"),
        "--ledger",
        str(tmp_path / "c"),
    ]
    out = CliRunner().invoke(cli, args, input="x")
    assert out.exit_code == 2 and "agy has its own models" in out.output


def test_a_failed_agy_result_shows_its_error():
    failed = {"status": "ERROR", "response": "", "error": "Individual quota reached.",
              "num_turns": 1, "usage": {}}  # fmt: skip
    assert agy.lines({"event": "result", "result": failed}, {}) == [
        "turn: Individual quota reached."
    ]
    out = agy.claude_result(failed, "m")
    assert out["is_error"] is True and out["subtype"] == "ERROR" and out["result"] == ""
    assert agy.outcome({"status": "CANCELED"}) == "CANCELED"
    assert agy.lines({"event": "other"}, {}) == []
    assert agy.lines({"event": "step_update"}, {}) == []
    assert agy.is_agy({"event": "init"}) and not agy.is_agy({"type": "result", "event": "x"})


def test_the_generated_agents_match_their_claude_code_sources():
    out = subprocess.run([sys.executable, str(CHECKOUT / "scripts" / "antigravity_agents.py"),
                          "--check"], capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stdout
    reviewer = (CHECKOUT / ".agents" / "agents" / "neuron-reviewer.md").read_text()
    assert "no hook" not in reviewer
    assert "tools: [read_file, write_file]" in reviewer
    assert "run_command" not in reviewer.split("---")[1]  # a reviewer can't run the model
    proposer = (CHECKOUT / ".agents" / "agents" / "neuron-proposer.md").read_text()
    assert "model: pro" in proposer and "commandExecutionPolicy: auto" in proposer
    assert "tools: [read_file, write_file, run_command]" in proposer
    assert "no hook" not in proposer


def test_antigravity_hooks_config_enforces_reviewer_isolation():
    from openinterpretability.core.isolation import REVIEWER_AGENTS

    hooks = json.loads((CHECKOUT / ".agents" / "hooks.json").read_text())
    groups = hooks["reviewer-isolation"]["PreToolUse"]
    assert len(groups) == 1 and groups[0]["matcher"] == "*"
    handler = groups[0]["hooks"][0]
    assert handler["type"] == "command"
    assert "openinterpretability.core.isolation --antigravity" in handler["command"]
    assert '"decision":"deny"' in handler["command"]
    # Keep REVIEWER_AGENTS aligned with the Claude Code agents that carry an isolation hook.
    hooked = {
        path.stem
        for path in (CHECKOUT / ".claude" / "agents").glob("*.md")
        if "\nhooks:\n" in path.read_text()
    }
    assert hooked == REVIEWER_AGENTS


def test_the_check_reports_a_stale_or_extra_agent(tmp_path, monkeypatch):
    sys.path.insert(0, str(CHECKOUT / "scripts"))
    try:
        import antigravity_agents as ag
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(ag, "TARGET", tmp_path)
    assert ag.main(["--check"]) == 1  # missing
    assert ag.main([]) == 0 and ag.main(["--check"]) == 0
    (tmp_path / "old.md").write_text("x")
    assert ag.main(["--check"]) == 1  # an agent with no source


def test_skills_reach_antigravity_through_one_link():
    link = CHECKOUT / ".agents" / "skills"
    assert link.is_symlink() and os.readlink(link) == "../.claude/skills"
    assert (link / "land-experiment" / "SKILL.md").exists()


def test_the_loop_picks_agy_and_marks_its_records(tmp_path):
    script = (ROOT / "scripts" / "experiment-loop.sh").read_text()
    head = "uv() { echo p/m; }\n" + script[: script.index("# Hold a worktree while this loop runs")]
    fake = tmp_path / "agy"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    env = {**os.environ, "AGY_BIN": str(fake), "CLAUDE_BIN": "/bin/true"}
    show = 'echo "$HARNESS|$DRIVER|$OPENINTERPRETABILITY_AGENT_PRODUCT"\n'

    def run(*args):
        return subprocess.run(["/bin/bash", "-c", head + show, "loop", *args], cwd=ROOT,
                              capture_output=True, text=True, env=env)  # fmt: skip

    out = run("--harness", "agy", "--skill", "next-issue")
    assert out.stdout.strip().endswith("agy||antigravity-loop"), out.stderr
    assert run("--harness", "agy", "--provider", "zai").returncode == 2
    assert "unknown --harness" in run("--harness", "x").stderr
    missing = subprocess.run(["/bin/bash", "-c", head + show, "loop", "--harness", "agy"],
                             cwd=ROOT, capture_output=True, text=True,
                             env={**env, "AGY_BIN": str(tmp_path / "none")})  # fmt: skip
    assert missing.returncode == 1 and "agy not found" in missing.stderr


def test_the_command_line_is_exactly_the_headless_one():
    assert agy.command("Go.", "m", True, {}) == [
        "agy", "-p", "Go.", "--output-format", "stream-json", "--mode", "accept-edits",
        "--dangerously-skip-permissions", "--model", "m",
    ]  # fmt: skip
    assert agy.command("Go.", "", False, {})[3:5] == ["--output-format", "json"]


def test_interleaved_steps_keep_their_own_text():
    texts = {}

    def step(**fields):
        return agy.lines({"event": "step_update", "step_update": fields}, texts)

    assert step(step_index=1, state="ACTIVE", text_delta="one ") == []
    assert step(state="ACTIVE", text_delta="loose ") == []  # no index: kept apart
    assert step(step_index=2, state="ACTIVE", text_delta="two") == []
    assert step(step_index=1, state="DONE", text_delta="done") == ["| one done"]
    assert step(step_index=2, state="DONE") == ["| two"]
    assert step(state="DONE", text_delta="end") == ["| loose end"]
    assert step(step_index=3, subagent_info={"subagents": [{"type_name": "j"}]}) == [
        "subagent: j ()"
    ]


def test_a_tool_call_with_no_text_argument_prints_its_name_alone():
    call = {"tool_info": {"name": "wait", "parameters": {"Seconds": 5}}}
    assert agy.lines({"event": "step_update", "step_update": call}, {}) == ["wait: "]


def test_a_multi_line_tool_argument_keeps_an_indent_on_each_later_line():
    call = {"tool_info": {"name": "run_command", "parameters": {"CommandLine": "a\nb"}}}
    assert agy.lines({"event": "step_update", "step_update": call}, {}) == [
        "run_command: a", "  b"]  # fmt: skip


def test_a_done_step_prints_its_tool_call_and_then_its_text():
    step = {"state": "DONE", "text_delta": "ran it",
            "tool_info": {"name": "run_command", "parameters": {"CommandLine": "ls"}}}  # fmt: skip
    assert agy.lines({"event": "step_update", "step_update": step}, {}) == [
        "run_command: ls", "| ran it"]  # fmt: skip


def test_missing_fields_read_as_zero_or_empty():
    out = agy.claude_result({}, "")
    assert out["type"] == "result" and out["result"] == "" and out["num_turns"] == 0
    assert out["modelUsage"]["agy"] == {"inputTokens": 0, "outputTokens": 0,
                                        "cacheReadInputTokens": 0,
                                        "cacheCreationInputTokens": 0}  # fmt: skip
    assert agy.outcome({}) == ""


def test_a_bad_line_does_not_stop_the_stream(tmp_path):
    from openinterpretability.sessions.claude_sessions import follow

    said = []
    result = '{"event": "result", "result": {"status": "SUCCESS", "response": "ok"}}'
    follow(["not json", result], tmp_path / "s.json", said.append, "m")
    assert unstamped(said) == ["turn: ok", "done: ok"]
    assert json.loads((tmp_path / "s.json").read_text())["modelUsage"] == {
        "m": {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0,
              "cacheCreationInputTokens": 0}
    }  # fmt: skip
    follow([result], tmp_path / "d.json", said.append)  # no driver: Antigravity's default
    assert list(json.loads((tmp_path / "d.json").read_text())["modelUsage"]) == ["agy"]
