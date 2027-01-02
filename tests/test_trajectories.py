"""Trajectories of Claude Code transcripts, their friction and the CLI (#3258)."""

import json

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.sessions.claude_sessions import call_argument, event_lines
from openinterpretability.sessions.trajectories import (
    Step,
    Trajectory,
    command_key,
    file_kind,
    mine,
    redact,
    report,
    trajectory,
    transcript_files,
)

CWD = "/home/u/repo"


def _use(call, tool, arguments, request, at, usage=None):
    message = {"id": request, "content": [{"type": "tool_use", "id": call, "name": tool,
                                           "input": arguments}]}  # fmt: skip
    if usage is not None:
        message["usage"] = usage
    return {"type": "assistant", "cwd": CWD, "timestamp": at, "message": message}


def _result(call, content, at, error=False):
    block = {"type": "tool_result", "tool_use_id": call, "content": content}
    if error:
        block["is_error"] = True
    return {"type": "user", "timestamp": at, "message": {"content": [block]}}


def _write(path, entries, extra=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(e) for e in entries] + list(extra)
    path.write_text("\n".join(lines) + "\n")
    return path


def _session(path):
    """A driver that fails a command, retries it, and reads a file in one request."""
    usage = {"input_tokens": 10, "cache_read_input_tokens": 100,
             "cache_creation_input_tokens": 20, "output_tokens": 70}  # fmt: skip
    two = {"id": "r3", "usage": {"input_tokens": 40}, "content": [
        {"type": "tool_use", "id": "c3", "name": "Read", "input": {"file_path": f"{CWD}/a.md"}},
        {"type": "tool_use", "id": "c4", "name": "Read", "input": {"file_path": f"{CWD}/a.md"}},
        "not a block",
        {"type": "text", "text": "reading"},
    ]}  # fmt: skip
    entries = [
        _use(
            "c1", "Bash", {"command": f"cd {CWD} && make test"}, "r1", "2026-12-01T10:00:00Z", usage
        ),  # fmt: skip
        _result("c1", "boom", "2026-12-01T10:00:05Z", error=True),
        _use("c2", "Bash", {"command": f"cd {CWD} && make test"}, "r2", "2026-12-01T10:00:10Z"),
        _result("c2", [{"type": "text", "text": "ok"}, "skipped"], "2026-12-01T10:01:10Z"),
        {"type": "assistant", "timestamp": "2026-12-01T10:02:00Z", "message": two},
        _result("c3", "12345", "2026-12-01T10:02:01Z"),
        _result("c4", {"odd": "content"}, "later"),
        {"type": "user", "message": "plain text"},
        {"type": "user", "message": {"content": "plain text"}},
    ]
    return _write(path, entries, ["{cut off", "[1, 2]"])


def test_redact_makes_paths_relative_and_masks_secrets():
    assert redact(f"cat {CWD}/a {CWD} /home/u/x", CWD + "/", "/home/u/") == "cat a . ~/x"
    assert redact("sk-abcdefgh12 lin_api_abcdefgh hf_short") == "sk-*** lin_api_*** hf_short"
    masked = "LINEAR_API_KEY=*** OPENAI_TOKEN=*** A=b"
    assert redact("LINEAR_API_KEY=x1 OPENAI_TOKEN=y A=b") == masked
    assert redact("same XXXX text") == "same XXXX text"
    assert redact("/home/X/a", home="/home/X") == "~/a"
    assert redact("cat /r/X/a", "/r/X") == "cat a"


def test_redact_hides_the_home_in_a_claude_project_folder_name():
    path = "/home/u/.claude/projects/-home-u-repo/a.md"
    assert redact(path, home="/home/u/") == "~/.claude/projects/~-repo/a.md"
    assert redact("x /", home="/") == "x /"


@pytest.mark.parametrize(
    ("command", "key"),
    [
        ("A=1 B=2 make test", "make test"),
        ("git -C x status", "git"),
        ("cd x; cd y || git status", "git status"),
        ("uv run open-interpretability audit ev more", "uv run open-interpretability audit"),
        ("grep 'x' f", "grep"),
        ('echo "hi"', "echo"),
        ("echo $X", "echo"),
        ("cat <f", "cat"),
        ("ls >out", "ls"),
        ("gh pr view | jq .x", "gh pr view"),
        ("make lint\nmake test\nmake x", "make lint"),
        ("", ""),
        ("  ", ""),
    ],
)
def test_command_key(command, key):
    assert command_key(command) == key


def test_a_trajectory_has_its_calls_failures_retries_and_costs(tmp_path):
    found = trajectory(_session(tmp_path / "s1.jsonl"), "/home/u")
    assert (found.name, found.subagent, found.requests) == ("s1", False, 2)
    assert found.tokens == 200 + 40
    assert found.seconds == 121.0
    first, second, read, again = found.steps
    assert first == Step("Bash", "cd . && make test", True, False, 5.0, 4, 200.0)
    assert second == Step("Bash", "cd . && make test", False, True, 60.0, 2, 0.0)
    assert (read.tool, read.argument, read.chars, read.tokens) == ("Read", "a.md", 5, 20.0)
    assert (again.seconds, again.chars, again.retry) == (None, 0, False)
    assert first.key == "make test" and read.key == "Read"
    assert found.line() == (
        "s1 (driver): 4 calls, 1 failed, 1 retries, 2 requests, 240 tokens, 2.0 min"
    )


def test_a_subagent_call_with_no_result_or_times(tmp_path):
    use = {"type": "tool_use", "id": "c1", "name": "Grep", "input": {"pattern": "XXXX"}}
    entry = {"type": "assistant", "uuid": "u1", "message": {"content": [use]}}
    path = _write(tmp_path / "sess" / "subagents" / "agent-a.jsonl", [entry])
    found = trajectory(path)
    assert found.subagent and found.seconds == 0.0 and found.requests == 0
    assert found.steps == [Step("Grep", "XXXX", False, False, None, 0, 0.0)]
    assert found.line().startswith("agent-a (subagent): 1 calls")


def test_transcript_files_walks_folders_once(tmp_path):
    one = _write(tmp_path / "s.jsonl", [])
    two = _write(tmp_path / "s" / "subagents" / "agent-b.jsonl", [])
    (tmp_path / "notes.txt").write_text("")
    assert transcript_files([tmp_path, one]) == [two, one]


def _step(tool, argument, failed=False, retry=False, seconds=1.0, chars=10, tokens=5.0):
    return Step(tool, argument, failed, retry, seconds, chars, tokens)


def test_mine_finds_failing_commands_shared_reads_and_costly_tools():
    one = Trajectory("a", False, [
        _step("Bash", "make test", failed=True), _step("Bash", "make test", True, True),
        _step("Bash", "git push", failed=True, seconds=100.0), _step("Read", "zz.md", chars=7),
        _step("Read", "zz.md", chars=3), _step("Read", "y.md", chars=50),
    ], requests=3, tokens=30)  # fmt: skip
    two = Trajectory("b", True, [_step("Read", "zz.md", chars=4), _step("Read", "z.md")],
                     tokens=10)  # fmt: skip
    mined = mine([one, two], top=2)
    assert {k: mined[k] for k in ("transcripts", "calls", "failed", "retries", "tokens")} == {
        "transcripts": 2, "calls": 8, "failed": 3, "retries": 1, "tokens": 40}  # fmt: skip
    assert mined["commands"] == [
        {"key": "make test", "calls": 2, "failed": 2, "retries": 1},
        {"key": "git push", "calls": 1, "failed": 1, "retries": 0},
    ]
    assert mined["files"] == [
        {"path": "zz.md", "transcripts": 2, "reads": 3, "chars": 14},
        {"path": "y.md", "transcripts": 1, "reads": 1, "chars": 50},
    ]
    assert mined["tools"] == [
        {"tool": "Read", "calls": 5, "tokens": 25, "seconds": 5.0},
        {"tool": "Bash", "calls": 3, "tokens": 15, "seconds": 102.0},
    ]
    lines = report(mined)
    assert lines[0] == "2 transcripts: 8 calls, 3 failed, 1 retries, 40 tokens"
    assert lines[2] == "Calls that fail most (failed/calls, retries):"
    assert lines.count("") == 3
    assert "Files that most transcripts read (transcripts, reads, characters):" in lines
    assert "  2/2 1  make test" in lines
    assert "  2 3 14  zz.md" in lines
    assert "  5 25 5.0  Read" in lines
    odd = Trajectory("c", False, [_step("Bash", "'quoted' x", failed=True)])
    assert report(mine([odd]))[3] == "  1/1 0  (no command word)"


def test_the_cli_prints_lines_and_tables_or_json(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/home/u")
    _session(tmp_path / "s1.jsonl")
    runner = CliRunner()
    out = runner.invoke(cli, ["trajectories", str(tmp_path)])
    assert out.exit_code == 0, out.output
    assert out.output.startswith("s1 (driver): 4 calls")
    assert "Calls that fail most" in out.output
    quiet = runner.invoke(cli, ["trajectories", "-q", str(tmp_path)])
    assert quiet.output.startswith("1 transcripts: 4 calls")
    raw = runner.invoke(cli, ["trajectories", "--json", "--top", "1", str(tmp_path)])
    data = json.loads(raw.output)
    assert data["files"] == [{"path": "a.md", "transcripts": 1, "reads": 2, "chars": 5}]
    assert len(data["tools"]) == 1 and CWD not in raw.output
    assert runner.invoke(cli, ["trajectories"]).exit_code != 0


def test_a_session_line_and_a_call_with_no_text():
    assert Trajectory("s", False, seconds=600).line().endswith(", 10.0 min")
    assert call_argument({"n": 1}) == ""
    assert event_lines({"type": "assistant", "message": {"content": [{"type": "text"}]}}) == []


def test_mine_adds_up_one_kind_of_file_across_units():
    one = Trajectory("a", False, [_step("Read", "exchange/u1/ev.json", chars=7),
                                  _step("Read", "exchange/u2/ev.json", chars=3)])  # fmt: skip
    two = Trajectory("b", True, [_step("Read", "exchange/u3/ev.json", chars=4)])
    assert mine([one, two])["files"] == [
        {"path": "exchange/*/ev.json", "transcripts": 2, "reads": 3, "chars": 14}
    ]


def test_file_kind_hides_only_a_unit_folder_under_exchange():
    assert file_kind("exchange/gpt2-L3-N1-positive/review.probes.json") == (
        "exchange/*/review.probes.json"
    )
    assert file_kind("~/dev/loop/exchange/u/ev.json") == "~/dev/loop/exchange/*/ev.json"
    assert file_kind("myexchange/u/a.md") == "myexchange/u/a.md"
    assert file_kind("exchange/ev.json") == "exchange/ev.json"
