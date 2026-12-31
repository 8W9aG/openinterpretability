"""Join trajectories to their draws and records, and find their strays (#3258, part 2)."""

import json
from datetime import UTC, datetime

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.sessions.trajectories import Step, Trajectory, trajectory
from openinterpretability.sessions.trajectory_joins import (
    draw_of,
    join,
    join_report,
    mine_joins,
    record,
    strays,
)

CWD = "/home/u/repo"
UNIT = "m/L1/N2-positive"
NEXT_OUT = f"""Next experiment: explore on {UNIT}
Why: a reason
  $ open-interpretability audit --why
Steps:
1. Claim it
   $ git add wiki/ledger/x.json
   $ git commit -m "Claim"
2. Run it
   $ open-interpretability audit --model m
   $ gh pr ready
"""


def _line(kind, at, content, **extra):
    return json.dumps({"type": kind, "cwd": CWD, "timestamp": at, "message": content} | extra)


def _call(call, tool, arguments, at):
    use = {"type": "tool_use", "id": call, "name": tool, "input": arguments}
    return _line("assistant", at, {"id": f"r{call}", "content": [use]})


def _done(call, content, at):
    block = {"type": "tool_result", "tool_use_id": call, "content": content}
    return _line("user", at, {"content": [block]})


def _write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _driver(path):
    """A land-experiment driver: it draws, reads, then skips the PR step."""
    return _write(path, [
        _call("c0", "Bash", {"command": "git fetch"}, "2026-12-01T10:00:00Z"),
        _done("c0", [{"type": "image"}, {"type": "text", "text": "fetched"}], "2026-12-01T10:00Z"),
        _call("c1", "Bash", {"command": "uv run open-interpretability next --steps"},
              "2026-12-01T10:00:00Z"),
        _done("c1", NEXT_OUT, "2026-12-01T10:00:05Z"),
        _call("c2", "Bash", {"command": "uv run open-interpretability next"},
              "2026-12-01T10:00:06Z"),
        _done("c2", "Next experiment: revise on other/L0/N0-negative", "2026-12-01T10:00:07Z"),
        _call("c3", "Skill", {"skill": "land-experiment"}, "2026-12-01T10:01:00Z"),
        _call("c4", "Read", {"file_path": f"{CWD}/.claude/skills/land-experiment/SKILL.md"},
              "2026-12-01T10:02:00Z"),
        _call("c5", "Read", {"file_path": "/home/u/elsewhere/ev.json", "limit": 50},
              "2026-12-01T10:03:00Z"),
        _call("c6", "Bash", {"command": "git add wiki/ledger/x.json y && git commit -m 'Claim'"},
              "2026-12-01T10:04:00Z"),
        _call("c7", "Bash", {"command": "cd x; uv run open-interpretability audit --model m"},
              "2026-12-01T10:30:00Z"),
    ])  # fmt: skip


def _subagent(path, at="2026-12-01T10:10:00"):
    """A subagent that reads the evidence in full and one skill twice; its times have no zone."""
    skill = {"file_path": f"{CWD}/.claude/skills/review/SKILL.md"}
    return _write(path, [
        _line("user", at, "Answer the prompt"),
        _call("s1", "Read", {"file_path": f"{CWD}/runs/u/ev.json"}, at),
        _call("s2", "Read", skill, at),
        _call("s3", "Read", skill, at),
        _call("s4", "Read", {"file_path": f"{CWD}/runs/u/ev.json", "offset": 9}, at),
    ])  # fmt: skip


def _wiki(tmp_path):
    folder = tmp_path / "wiki" / "experiments" / UNIT
    folder.mkdir(parents=True)
    for name in ("20261201T090000Z", "20261201T101500Z", "20261201T102000Z",
                 "20261201T110000Z", "notes"):  # fmt: skip
        (folder / f"{name}.json").write_text("{}")
    return tmp_path / "wiki"


def test_draw_of_reads_next_and_fixed_prompts():
    kind, unit, commands = draw_of(NEXT_OUT)
    assert (kind, unit) == ("explore", UNIT)
    assert commands == ["git add wiki/ledger/x.json", 'git commit -m "Claim"',
                        "open-interpretability audit --model m", "gh pr ready"]  # fmt: skip
    twice = "Next experiment: explore on u\nSteps:\n $ make a\nSteps:\n $ make b"
    assert draw_of(twice)[2] == ["make a", "make b"]
    prompt = "- The draw is fixed: a revise draw on q/L2/N3-negative.\n\n1. Do\n   $ make check"
    assert draw_of(prompt) == ("revise", "q/L2/N3-negative", ["make check"])
    assert draw_of("Next experiment: revise on q/L2/N3-negative") == (
        "revise", "q/L2/N3-negative", [])  # fmt: skip
    assert draw_of("no draw here\n  $ make check") == ("", "", [])


def test_a_driver_joins_to_its_draw_record_and_strays(tmp_path):
    driver = trajectory(_driver(tmp_path / "p" / "sess.jsonl"), "/home/u")
    assert driver.session == "sess" and driver.draw_text == NEXT_OUT
    assert driver.start == datetime(2026, 12, 1, 10, tzinfo=UTC)
    assert [s.bounded for s in driver.steps] == [False] * 5 + [True, False, False]
    assert driver.steps[0].chars == len("fetched")
    assert driver.steps[5].argument == "~/elsewhere/ev.json"
    sub = trajectory(_subagent(tmp_path / "p" / "sess" / "subagents" / "agent-a.jsonl"))
    assert sub.session == "sess" and sub.draw_text == ""
    assert sub.start == datetime(2026, 12, 1, 10, 10, tzinfo=UTC)
    lone = trajectory(_subagent(tmp_path / "p" / "gone" / "subagents" / "agent-b.jsonl"))
    join([sub, driver, lone], _wiki(tmp_path))
    assert (driver.draw, driver.unit) == ("explore", UNIT)
    assert driver.record == f"{UNIT}/20261201T102000Z.json"
    assert driver.strays == ["skill re-read: land-experiment", "skipped step: gh pr ready"]
    assert (sub.draw, sub.unit, sub.record) == ("explore", UNIT, driver.record)
    assert sub.strays == ["full read: ev.json", "skill re-read: review"]
    assert (lone.draw, lone.unit, lone.record) == ("", "", "")
    assert driver.line().endswith(
        f"explore on {UNIT}, record {UNIT}/20261201T102000Z.json, 2 strays"
    )


def test_a_fixed_prompt_names_the_draw_and_only_the_first_counts(tmp_path):
    first = "The draw is fixed: an explore draw on a/L0/N1-positive. Run:\n   $ make check"
    later = "The draw is fixed: a revise draw on b/L0/N1-positive."
    path = _write(tmp_path / "s.jsonl", [
        _line("user", "2026-12-01T10:00:00Z", "no draw yet"),
        _line("user", "2026-12-01T10:00:01Z", {"content": [{"type": "text", "text": first}]}),
        _line("user", "2026-12-01T10:00:02Z", {"content": later}),
        _done("c9", "The draw is fixed: a rescan draw on c/L0/N1-positive.", "2026-12-01T10:01Z"),
    ])  # fmt: skip
    found = trajectory(path)
    assert found.draw_text == first
    join([found], tmp_path)
    assert (found.draw, found.unit, found.record) == ("explore", "a/L0/N1-positive", "")
    assert found.strays == ["skipped step: make check"]


def test_record_needs_a_stamp_in_the_session(tmp_path):
    wiki = _wiki(tmp_path)
    at = datetime(2026, 12, 1, 10, 16, tzinfo=UTC)
    assert record(wiki, UNIT, at, at.replace(minute=17)) == ""
    assert record(wiki, UNIT, at.replace(minute=15), at) == f"{UNIT}/20261201T101500Z.json"
    assert record(wiki, UNIT, at, None) == ""
    assert record(wiki, "none/L0", at, at) == ""


def test_strays_need_the_skill_loaded_or_a_second_read():
    def step(tool, argument):
        return Step(tool, argument, False, False, None, 0, 0.0)

    calls = [step("Read", "skills/x/SKILL.md"), step("Read", "a/ev.json.md"),
             step("Read", "README.md"), step("Bash", "gh pr readyx"),
             step("Edit", "skills/x/SKILL.md")]  # fmt: skip
    once = Trajectory("s", False, calls)
    assert strays(once, ["gh pr ready", "", "uv run make check", "make check"]) == [
        "skipped step: gh pr ready", "skipped step: make check"]  # fmt: skip


def test_mine_joins_sorts_draws_by_tokens_and_strays_by_spread():
    a = Trajectory("a", False, [Step("Bash", "x", True, True, None, 0, 0.0)], draw="revise",
                   tokens=5, strays=["one", "two", "two"])  # fmt: skip
    b = Trajectory("b", True, tokens=5, strays=["two", "three"])
    c = Trajectory("c", True, draw="explore", tokens=1, strays=["one"])
    mined = mine_joins([a, b, c], top=2)
    assert [d["draw"] for d in mined["draws"]] == ["", "revise", "explore"]
    assert mined["draws"][1] == {"draw": "revise", "transcripts": 1, "calls": 1, "failed": 1,
                                 "retries": 1, "tokens": 5}  # fmt: skip
    assert mined["strays"] == [{"stray": "two", "transcripts": 2, "count": 3},
                               {"stray": "one", "transcripts": 2, "count": 2}]  # fmt: skip
    lines = join_report(mined)
    assert lines[:3] == ["", "By draw kind (transcripts, calls, failed, retries, tokens):",
                         "  1 0 0 0 5  (no draw)"]  # fmt: skip
    assert lines[-3:] == ["Strays from the skill (transcripts, count):", "  2 3  two",
                          "  2 2  one"]  # fmt: skip


def test_the_cli_joins_to_the_wiki(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/home/u")
    _driver(tmp_path / "p" / "sess.jsonl")
    _subagent(tmp_path / "p" / "sess" / "subagents" / "agent-a.jsonl")
    wiki = _wiki(tmp_path)
    runner = CliRunner()
    out = runner.invoke(cli, ["trajectories", "--wiki", str(wiki), str(tmp_path / "p")])
    assert out.exit_code == 0, out.output
    assert f"explore on {UNIT}, record {UNIT}/20261201T102000Z.json" in out.output
    assert "  1 1  skipped step: gh pr ready" in out.output
    raw = runner.invoke(cli, ["trajectories", "--json", "--wiki", str(wiki), str(tmp_path)])
    data = json.loads(raw.output)
    assert [d["draw"] for d in data["draws"]] == ["explore"]
    assert data["draws"][0]["transcripts"] == 2 and CWD not in raw.output
    bare = runner.invoke(cli, ["trajectories", str(tmp_path / "p")])
    assert "By draw kind" in bare.output and "record" not in bare.output
