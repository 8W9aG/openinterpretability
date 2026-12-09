"""The claim on a release, its issue, and when it lapses (scripts/release_claim.py, #9898)."""

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import claims  # noqa: E402
import next_issue_helpers  # noqa: E402
import release_claim  # noqa: E402

START = int(datetime(2026, 12, 7, 12, tzinfo=UTC).timestamp()) * 10**9
HOUR = 3600 * 10**9
TAG, KEY = "v0.5.0", "release-after-v0.5.0"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two agents' clones of one bare remote, GitHub's issues in memory, and a clock."""
    remote = tmp_path / "remote.git"
    claims.git(["init", "--quiet", "--bare", str(remote)])
    for name in ("a", "b"):
        clone = str(tmp_path / name)
        claims.git(["clone", "--quiet", str(remote), clone])
        for key, value in (("user.name", name), ("user.email", f"{name}@example.com")):
            claims.git(["config", key, value], clone)
    state = {"now": START, "issues": [], "comments": [], "created": []}
    monkeypatch.setattr(claims.time, "time_ns", lambda: state["now"])
    monkeypatch.setattr(release_claim, "find_issue", lambda tag: next(iter(state["issues"]), None))
    monkeypatch.setattr(release_claim, "issue_comments", lambda repo, n: state["comments"])

    def open_issue(tag):
        state["created"].append(tag)
        state["issues"].append("70")
        return "70"

    def run(name):
        monkeypatch.chdir(tmp_path / name)
        monkeypatch.setenv(claims.AGENT_ENV, f"agent-{name}")
        return release_claim.claim_release(TAG)

    monkeypatch.setattr(release_claim, "open_issue", open_issue)
    return run, state


def _update(agent, at):
    return {"author": {"login": release_claim.MAINTAINER}, "createdAt": at, "url": "https://x/1",
            "body": f"**Progress** (agent {agent}): the sweep is done"}  # fmt: skip


def test_the_winner_opens_the_issue_and_the_loser_does_not(world, capsys):
    run, state = world
    assert run("a") == 0
    assert "Comment on #70 at least once per hour" in capsys.readouterr().out
    state["now"] = START + 24 * HOUR - 1
    assert run("b") == claims.CLAIMED
    out = capsys.readouterr().out
    assert " by agent-a at " in out and "Work an issue" in out
    assert state["created"] == [TAG]


def test_a_lapsed_claim_moves_once_and_keeps_the_issue(world, capsys):
    run, state = world
    assert run("a") == 0
    state["now"] = START + 24 * HOUR
    assert run("b") == 0
    out = capsys.readouterr().out
    assert "The earlier claim lapsed" in out and "none was posted" in out
    assert run("a") == claims.CLAIMED  # b's claim has its own 24 hours
    assert state["created"] == [TAG]


def test_an_update_on_the_release_issue_renews_the_claim(world, capsys):
    run, state = world
    assert run("a") == 0
    state["comments"] = [_update("agent-a", "2026-12-07T15:00:00Z")]
    state["now"] = START + 27 * HOUR - 1
    assert run("b") == claims.CLAIMED
    state["now"] = START + 27 * HOUR
    assert run("b") == 0
    assert "https://x/1" in capsys.readouterr().out


def test_a_claim_whose_session_stopped_before_the_issue_lapses_too(world):
    run, state = world
    assert run("a") == 0
    state["issues"].clear()
    state["now"] = START + 24 * HOUR
    assert run("b") == 0 and state["created"] == [TAG, TAG]


def test_a_claim_that_was_dropped_can_be_taken(world, tmp_path, monkeypatch):
    run, _ = world
    monkeypatch.chdir(tmp_path / "a")
    assert release_claim.take_over_release(KEY, []) == (True, f"claim/{KEY}")
    assert run("b") == claims.CLAIMED


def _gh(monkeypatch, stdout):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout, "")

    monkeypatch.setattr(release_claim.subprocess, "run", run)
    return calls


def test_find_issue_matches_the_exact_title_from_the_maintainers_login(monkeypatch):
    titles = {9: "Release after v0.5.0", 8: "Release after v0.5.0 is stuck",
              7: "Release after v0.5.01", 12: "Release after v0.5.0"}  # fmt: skip
    listed = json.dumps([{"number": n, "title": t} for n, t in titles.items()])
    calls = _gh(monkeypatch, listed)
    assert release_claim.find_issue(TAG) == "9"
    assert calls[0][calls[0].index("--author") + 1] == release_claim.MAINTAINER
    assert release_claim.find_issue("v0.4.0") is None


def test_open_issue_returns_the_new_number(monkeypatch):
    calls = _gh(monkeypatch, "https://github.com/o/r/issues/71\n")
    assert release_claim.open_issue(TAG) == "71"
    args = calls[0]
    assert args[args.index("--title") + 1] == release_claim.release_title(TAG)
    body = args[args.index("--body") + 1]
    assert f"claim/{KEY}" in body and "after 24 hours" in body
    assert [args[i + 1] for i, a in enumerate(args) if a == "--label"] == [*release_claim.LABELS]


def test_a_release_issue_is_never_offered_as_an_issue():
    issues = [{"number": 1, "title": release_claim.release_title(TAG), "labels": []},
              {"number": 2, "title": "The release is stuck", "labels": []}]  # fmt: skip
    assert [i["number"] for i in next_issue_helpers.unstarted(issues, {})] == [2]
    assert [i["number"] for i in next_issue_helpers.unprioritised(issues, {})] == [2]
