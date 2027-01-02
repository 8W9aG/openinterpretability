"""Codex CLI sessions for the loops (#9621)."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.core.isolation import REVIEWER_AGENTS
from openinterpretability.sessions import codex_sessions as codex
from openinterpretability.sessions.claude_sessions import SESSION_RULES, follow
from tests.conftest import unstamped

ROOT = Path(__file__).resolve().parents[1]
# The checkout itself, also from mutation testing's copy (mutants/), which has no .codex.
CHECKOUT = Path(
    subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True,
                   text=True, check=True).stdout.strip()
)  # fmt: skip

# A fake codex: `codex exec --json` events in the shapes of Codex CLI 0.178.0's
# exec_events.rs. It records its arguments, its stdin and the product in seen.json.
FAKE = """#!{python} -IS
import json, os, sys
with open({seen!r}, "w") as seen:
    seen.write(json.dumps({{"args": sys.argv[1:], "stdin": sys.stdin.read(),
        "product": os.environ.get("OPENINTERPRETABILITY_AGENT_PRODUCT")}}))
events = [
    {{"type": "thread.started", "thread_id": "t1"}},
    {{"type": "turn.started"}},
    {{"type": "item.started", "item": {{"id": "i0", "type": "command_execution",
      "command": "make check", "aggregated_output": "", "exit_code": None,
      "status": "in_progress"}}}},
    {{"type": "item.completed", "item": {{"id": "i0", "type": "command_execution",
      "command": "make check", "aggregated_output": "ok", "exit_code": 0,
      "status": "completed"}}}},
    {{"type": "item.started", "item": {{"id": "i1", "type": "collab_tool_call",
      "tool": "spawn_agent", "sender_thread_id": "t1", "receiver_thread_ids": [],
      "prompt": "neuron-proposer: ev.prompt.md", "agents_states": {{}},
      "status": "in_progress"}}}},
    {{"type": "item.completed", "item": {{"id": "i2", "type": "file_change",
      "changes": [{{"path": "a.json", "kind": "add"}}], "status": "completed"}}}},
    {{"type": "item.completed", "item": {{"id": "i3", "type": "agent_message",
      "text": "All done.\\nRESULT: none tested"}}}},
    {{"type": "turn.completed", "usage": {{"input_tokens": 1000, "cached_input_tokens": 900,
      "cache_write_input_tokens": 0, "output_tokens": 20, "reasoning_output_tokens": 5}}}},
]
for event in events:
    print(json.dumps(event), flush=True)
"""


def fake_codex(folder: Path) -> Path:
    """Write the fake codex in ``folder``. It records what it got in ``seen.json`` there."""
    fake = folder / "codex"
    fake.write_text(FAKE.format(python=sys.executable, seen=str(folder / "seen.json")))
    fake.chmod(0o755)
    return fake


def session_message(out, folder: Path) -> str:
    """The CLI's output, its exception and the session's ``err.log``, for a failed assertion."""
    log = folder / "err.log"
    stderr = log.read_text() if log.exists() else "(no err.log)"
    return f"output: {out.output!r}\nexception: {out.exception!r}\nerr.log:\n{stderr}"


def test_a_codex_session_streams_its_steps_and_keeps_a_claude_shaped_result(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_BIN", str(fake_codex(tmp_path)))
    monkeypatch.setenv("OPENINTERPRETABILITY_AGENT_PRODUCT", "claude-code-loop")
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--harness", "codex", "--driver", "", "--result", "out.json",
            "--log", "err.log", "--ledger", "costs.jsonl"]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="Run one experiment.")
    assert out.exit_code == 0, session_message(out, tmp_path)
    assert unstamped(out.output.splitlines()) == [
        "session started",
        "shell: make check",
        "subagent: neuron-proposer: ev.prompt.md",
        "edit: a.json",
        "| All done.",
        "| RESULT: none tested",  # every line of the message (#8850)
        "turn: All done.",
        "  RESULT: none tested",
        "done: All done.",
        "  RESULT: none tested",
    ]
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["args"] == ["exec", "--json", "--dangerously-bypass-approvals-and-sandbox", "-"]
    assert seen["stdin"] == f"Run one experiment.\n\n{SESSION_RULES}\n"
    assert seen["product"] == "codex-loop"  # always, so its records are marked
    final = json.loads((tmp_path / "out.json").read_text())
    assert final["result"].endswith("RESULT: none tested") and final["num_turns"] == 1
    assert final["modelUsage"] == {"codex": {"inputTokens": 100, "outputTokens": 20,
                                             "cacheReadInputTokens": 900,
                                             "cacheCreationInputTokens": 0}}  # fmt: skip
    assert final["harness"] == "codex" and final["is_error"] is False
    assert len((tmp_path / "out.events.jsonl").read_text().splitlines()) == 8


def test_a_quiet_codex_session_still_translates_its_result(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_BIN", str(fake_codex(tmp_path)))
    monkeypatch.chdir(tmp_path)
    args = ["claude-session", "--harness", "codex", "--driver", "gpt-x", "--no-watch",
            "--result", "out.json", "--log", "err.log", "--ledger", "c.jsonl"]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="x")
    assert out.exit_code == 0 and out.output == "", session_message(out, tmp_path)
    assert "gpt-x" in json.loads((tmp_path / "out.json").read_text())["modelUsage"]
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["args"][-3:] == ["--model", "gpt-x", "-"]


def test_codex_refuses_a_claude_code_provider(tmp_path):
    args = ["claude-session", "--harness", "codex", "--provider", "zai",
            "--result", str(tmp_path / "r"), "--log", str(tmp_path / "l"),
            "--ledger", str(tmp_path / "c")]  # fmt: skip
    out = CliRunner().invoke(cli, args, input="x")
    assert out.exit_code == 2 and "codex has its own models" in out.output


def test_a_failed_turn_and_a_stream_error_make_an_error_result(tmp_path):
    said = []
    events = [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "item.completed", "item": {"type": "error", "message": "retrying"}},
        {"type": "turn.failed", "error": {"message": "Quota exceeded."}},
    ]
    follow([json.dumps(e) for e in events], tmp_path / "s.json", said.append, "gpt-x")
    assert unstamped(said) == ["session started", "error: retrying", "turn: Quota exceeded.",
                    "done: error"]  # fmt: skip
    final = json.loads((tmp_path / "s.json").read_text())
    assert final["is_error"] is True and final["num_turns"] == 1 and final["result"] == ""
    assert final["codex"]["error"] == "Quota exceeded."
    stream = codex.Stream()
    assert stream.lines({"type": "error", "message": ""}) == ["turn: error"]
    assert stream.turns == 0 and stream.error == "error"
    assert stream.lines({"type": "turn.failed"}) == ["turn: turn.failed"] and stream.turns == 1


def test_turns_add_up_and_unknown_items_print_nothing():
    stream = codex.Stream()
    usage = {"input_tokens": 5, "output_tokens": 1, "x": "n"}
    for _ in range(2):
        stream.lines({"type": "turn.completed", "usage": usage})
    assert stream.turns == 2 and stream.usage == {"input_tokens": 10, "output_tokens": 2}
    assert stream.lines({"type": "turn.started"}) == []
    assert stream.lines({"type": "item.updated", "item": {"type": "todo_list"}}) == []
    assert stream.lines({"type": "item.completed", "item": {"type": "reasoning",
                                                            "text": "hm"}}) == []  # fmt: skip
    assert codex.item_lines({"type": "agent_message", "text": "  "}, False) == []
    assert codex.item_lines({"type": "collab_tool_call", "tool": "wait"}, True) == []
    assert codex.item_lines({"type": "mcp_tool_call", "server": "s", "tool": "t"}, True) == ["s.t"]
    assert codex.item_lines({"type": "web_search", "query": "q"}, True) == ["web_search: q"]
    two = {"type": "web_search", "query": "q\nr"}
    assert codex.item_lines(two, True) == ["web_search: q", "  r"]
    assert codex.item_lines({"type": "file_change", "changes": ["bad"]}, False) == ["edit: "]
    usage = codex.Stream(usage={"cached_input_tokens": 3}).claude_result("")
    assert usage["modelUsage"]["codex"]["inputTokens"] == 0  # never below zero


def test_claude_code_events_still_read_as_before(tmp_path):
    said = []
    follow(['{"type": "result", "result": "RESULT: none x", "num_turns": 2}'],
           tmp_path / "s.json", said.append)  # fmt: skip
    final = json.loads((tmp_path / "s.json").read_text())
    assert "harness" not in final and final["num_turns"] == 2


def test_the_generated_agents_match_their_claude_code_sources():
    out = subprocess.run([sys.executable, str(CHECKOUT / "scripts" / "codex_agents.py"),
                          "--check"], capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stdout + out.stderr
    folder = CHECKOUT / ".codex" / "agents"
    names = {path.stem for path in folder.glob("*.toml")}
    sources = {path.stem for path in (CHECKOUT / ".claude" / "agents").glob("*.md")}
    assert names == sources - REVIEWER_AGENTS and "neuron-proposer" in names
    for path in folder.glob("*.toml"):
        agent = tomllib.loads(path.read_text())
        assert set(agent) == {"name", "description", "developer_instructions"}
        assert agent["name"] == path.stem


def test_the_check_reports_a_stale_or_extra_agent(tmp_path, monkeypatch):
    sys.path.insert(0, str(CHECKOUT / "scripts"))
    try:
        import codex_agents as ca
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(ca, "TARGET", tmp_path)
    assert ca.main(["--check"]) == 1  # missing
    (tmp_path / "old.toml").write_text("x")
    assert ca.main([]) == 0 and ca.main(["--check"]) == 0  # the write drops the extra file
    (tmp_path / "old.toml").write_text("x")
    assert ca.main(["--check"]) == 1  # an agent with no source
    assert ca.basic("a\tb") == '"a\\u0009b"'


def trust(home: Path, folder: Path, level: str = "trusted") -> None:
    """Write a Codex config in ``home`` that gives ``folder`` the trust ``level``."""
    path = json.dumps(str(folder.resolve()))
    (home / "config.toml").write_text(f'[projects.{path}]\ntrust_level = "{level}"\n')


def test_trust_comes_from_the_checkout_or_its_main_checkout(tmp_path, monkeypatch):
    main, linked, home = tmp_path / "main", tmp_path / "linked", tmp_path / "home"
    home.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false"]  # fmt: skip
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], cwd=main, check=True)
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(linked)], cwd=main, check=True)
    env = {"CODEX_HOME": str(home)}
    assert codex.trusted(main, env) is False  # no config file
    (home / "config.toml").write_text('model = "m"\n')
    assert codex.trusted(main, env) is False  # a config with no projects
    trust(home, main, "untrusted")
    assert codex.trusted(main, env) is False
    trust(home, main)
    assert codex.trusted(main, env) is True and codex.trusted(linked, env) is True
    trust(home, linked)  # trust of one worktree does not reach the main checkout
    assert codex.trusted(linked, env) is True and codex.trusted(main, env) is False
    monkeypatch.setenv("CODEX_HOME", str(home))
    assert codex.trusted(linked) is True  # the process's environment by default
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    (tmp_path / "user" / ".codex").mkdir(parents=True)
    trust(tmp_path / "user" / ".codex", main)
    seen_paths, seen_cmds = [], []
    read_text, run_cmd = Path.read_text, subprocess.run
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: (seen_paths.append(self), read_text(self, *a, **k))[1],
    )
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, *a, **k: (seen_cmds.append(cmd), run_cmd(cmd, *a, **k))[1]
    )
    assert codex.trusted(main, {}) is True  # ~/.codex by default
    assert seen_paths[-1].parts[-2:] == (".codex", "config.toml")
    assert seen_cmds[-1][0] == "git"
    with pytest.raises(subprocess.CalledProcessError):
        codex.trusted(tmp_path, env)  # not a git checkout
    assert codex.item_lines(
        {"type": "collab_tool_call", "tool": "spawn_agent", "prompt": None}, True
    ) == ["subagent: started"]
    assert codex.item_lines(
        {"type": "file_change", "changes": [{"path": "a.py"}, {"path": "b.py"}]}, False
    ) == ["edit: a.py, b.py"]


def test_the_loop_picks_codex_and_marks_its_records(tmp_path):
    script = (ROOT / "scripts" / "experiment-loop.sh").read_text()
    head = script[: script.index("# Hold a worktree while this loop runs")]
    fake = tmp_path / "codex"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    trust(tmp_path, CHECKOUT)
    env = {**os.environ, "CODEX_BIN": str(fake), "CLAUDE_BIN": "/bin/true",
           "CODEX_HOME": str(tmp_path)}  # fmt: skip
    show = 'echo "$HARNESS|$DRIVER|$OPENINTERPRETABILITY_AGENT_PRODUCT"\n'

    def run(*args, environ=env):
        return subprocess.run(["/bin/bash", "-c", head + show, "loop", *args], cwd=CHECKOUT,
                              capture_output=True, text=True, env=environ)  # fmt: skip

    out = run("--harness", "codex", "--skill", "next-issue")
    assert out.stdout.strip().endswith("codex||codex-loop"), out.stderr
    api = run("--harness", "codex", "--proposer", "external/gpt-x", "--reviewer", "deepseek/d")
    assert api.stdout.strip().endswith("codex||codex-loop"), api.stderr
    assert "warning: Codex" not in api.stderr
    inside = run("--harness", "codex", "--proposer", "external/gpt-x")
    assert inside.returncode == 2 and "can't isolate a reviewer" in inside.stderr
    assert run("--harness", "codex", "--provider", "zai").returncode == 2
    openai = run("--harness", "codex", "--reviewer", "openai/gpt-y")
    assert openai.returncode == 0 and "warning: Codex proposes" in openai.stderr
    assert "unknown --harness: x (claude, agy, codex or dsh)" in run("--harness", "x").stderr
    distrusted = run("--harness", "codex", "--skill", "next-issue",
                     environ={**env, "CODEX_HOME": str(tmp_path / "none")})  # fmt: skip
    assert distrusted.returncode == 1 and "codex exec --trust" in distrusted.stderr
    missing = run("--harness", "codex", environ={**env, "CODEX_BIN": str(tmp_path / "none")})
    assert missing.returncode == 1 and "codex not found" in missing.stderr


def test_skills_reach_codex_through_the_shared_link():
    link = CHECKOUT / ".agents" / "skills"
    assert link.is_symlink() and (link / "next-issue" / "SKILL.md").exists()


def test_the_binary_comes_from_the_given_environment_only(monkeypatch):
    monkeypatch.setenv("CODEX_BIN", "/elsewhere/codex")
    assert codex.codex_bin({}) == "codex" and codex.codex_bin() == "/elsewhere/codex"
    assert codex.codex_bin({"CODEX_BIN": "  "}) == "codex"


def test_missing_fields_read_as_zero_or_empty():
    stream = codex.Stream()
    stream.lines({"type": "item.completed", "item": {"type": "agent_message"}})
    assert stream.text == ""
    stream.lines({"type": "turn.completed", "usage": {"input_tokens": 4}})
    stream.lines({"type": "turn.failed", "error": {"message": "x"}})
    assert stream.turns == 2  # a failed turn adds to the turns before it
    out = stream.claude_result("m")
    assert out["modelUsage"] == {"m": {"inputTokens": 4, "outputTokens": 0,
                                       "cacheReadInputTokens": 0,
                                       "cacheCreationInputTokens": 0}}  # fmt: skip
    assert out["codex"] == {"usage": {"input_tokens": 4}, "error": "x"}
    written = codex.Stream(usage={"cache_write_input_tokens": 7}).claude_result("")
    assert written["modelUsage"]["codex"]["cacheCreationInputTokens"] == 7
    assert codex.item_lines({"type": "file_change", "changes": [{}]}, False) == ["edit: "]
