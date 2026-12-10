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
    state = {"now": START, "issues": [], "comments": [], "created": [], "started": []}
    monkeypatch.setattr(claims.time, "time_ns", lambda: state["now"])
    monkeypatch.setattr(release_claim, "mark_started", state["started"].append)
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
    assert state["started"] == ["70"]  # the loser sets no state (#9927)


def test_a_lapsed_claim_moves_once_and_keeps_the_issue(world, capsys):
    run, state = world
    assert run("a") == 0
    state["now"] = START + 24 * HOUR
    assert run("b") == 0
    out = capsys.readouterr().out
    assert "The earlier claim lapsed" in out and "none was posted" in out
    assert run("a") == claims.CLAIMED  # b's claim has its own 24 hours
    assert state["created"] == [TAG]
    assert state["started"] == ["70", "70"]  # the restart sets the same issue In Progress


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


def test_find_issue_finds_a_renamed_issue_by_the_claim_in_its_body(monkeypatch):
    """A release that resumes after --name-release reuses its issue (#9927)."""
    body = release_claim.BODY.format(tag=TAG, branch=release_claim.claim_branch(TAG), hours=24)
    other = body.replace(TAG, "v0.5.01")
    listed = json.dumps([{"number": 6, "title": "Release 0.5.2", "body": other},
                         {"number": 9, "title": "Release 0.5.1", "body": body}])  # fmt: skip
    calls = _gh(monkeypatch, listed)
    assert release_claim.find_issue(TAG) == "9"
    assert "body" in calls[0][calls[0].index("--json") + 1].split(",")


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
              {"number": 3, "title": release_claim.version_title("0.5.1"), "labels": []},
              {"number": 2, "title": "The release is stuck", "labels": []}]  # fmt: skip
    assert [i["number"] for i in next_issue_helpers.unstarted(issues, {})] == [2]
    assert [i["number"] for i in next_issue_helpers.unprioritised(issues, {})] == [2]


class _Linear:
    """Linear in memory: the issues it has a ticket for, their state types, and each change."""

    def __init__(self, monkeypatch, types):
        self.types, self.set, self.slept = list(types), [], []
        module = release_claim._issue_state()
        monkeypatch.setenv("LINEAR_API_KEY", "key")
        monkeypatch.setattr(module, "set_state", self.set_state)
        monkeypatch.setattr(module, "linear", self.linear)
        monkeypatch.setattr(release_claim, "find_issue", lambda tag: "70")

    def type(self):
        return self.types.pop(0) if len(self.types) > 1 else self.types[0]

    def set_state(self, number, state):
        if self.type() is None:
            return f"#{number}: not in Linear yet"
        self.set.append((number, state))
        return f"#{number} OPE-1: {state}"

    def linear(self, query, variables):
        kind = self.type()
        nodes = [] if kind is None else [{"issue": {"state": {"type": kind}}}]
        return {"attachmentsForURL": {"nodes": nodes}}


def test_the_claim_sets_in_progress_once_linear_has_the_ticket(monkeypatch, capsys):
    linear = _Linear(monkeypatch, [None, None, "unstarted"])
    release_claim.mark_started("70", sleep=linear.slept.append)
    assert linear.set == [("70", "In Progress")]
    assert linear.slept == [release_claim.WAIT] * 2
    assert "OPE-1: In Progress" in capsys.readouterr().out


def test_the_claim_says_what_to_run_when_linear_never_has_the_ticket(monkeypatch, capsys):
    linear = _Linear(monkeypatch, [None])
    release_claim.mark_started("70", sleep=linear.slept.append)
    assert linear.set == [] and len(linear.slept) == release_claim.TRIES - 1
    assert 'issue_state.py 70 "In Progress"' in capsys.readouterr().out


def test_the_claim_without_a_linear_key_sets_no_state(monkeypatch, capsys):
    linear = _Linear(monkeypatch, ["unstarted"])
    monkeypatch.delenv("LINEAR_API_KEY")
    release_claim.mark_started("70", sleep=linear.slept.append)
    assert linear.set == [] and "no LINEAR_API_KEY" in capsys.readouterr().out


def test_name_release_gives_the_title_milestone_and_label(monkeypatch, capsys):
    calls = _gh(monkeypatch, "")
    monkeypatch.setattr(release_claim, "find_issue", lambda tag: "70")
    assert release_claim.name_release(TAG, "v0.5.1") == 0
    args = calls[0]
    assert args[:4] == ["gh", "issue", "edit", "70"]
    assert args[args.index("--title") + 1] == "Release 0.5.1"
    assert args[args.index("--milestone") + 1] == "v0.5.1"
    assert args[args.index("--add-label") + 1] == "release: 0.5.1"
    assert "#70: Release 0.5.1, in milestone v0.5.1" in capsys.readouterr().out


def test_name_release_fails_when_gh_fails(monkeypatch, capsys):
    monkeypatch.setattr(release_claim, "find_issue", lambda tag: "70")
    failed = lambda args, **kw: subprocess.CompletedProcess(args, 1, "", "")  # noqa: E731
    monkeypatch.setattr(release_claim.subprocess, "run", failed)
    assert release_claim.name_release(TAG, "0.5.1") == 1
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("command", [release_claim.name_release, release_claim.finish_release])
def test_with_no_release_issue_nothing_changes(monkeypatch, capsys, command):
    calls = _gh(monkeypatch, "")
    monkeypatch.setattr(release_claim, "find_issue", lambda tag: None)
    assert command(TAG, "0.5.1") == 1
    assert calls == [] and "No open release issue after v0.5.0" in capsys.readouterr().out


def test_finish_release_closes_then_sets_released_after_linear_applies_the_close(monkeypatch):
    calls = _gh(monkeypatch, "")
    monkeypatch.setenv(claims.AGENT_ENV, "agent-a")
    linear = _Linear(monkeypatch, ["started", None, "completed"])
    assert release_claim.finish_release(TAG, "v0.5.1", sleep=linear.slept.append) == 0
    args = calls[0]
    assert args[:4] == ["gh", "issue", "close", "70"]
    assert args[args.index("--comment") + 1] == "**Shipped** (agent agent-a): v0.5.1 is published."
    assert linear.slept == [release_claim.WAIT] * 2
    assert linear.set == [("70", "Released")]


def test_finish_release_sets_released_even_if_linear_never_shows_the_close(monkeypatch):
    _gh(monkeypatch, "")
    monkeypatch.setenv(claims.AGENT_ENV, "agent-a")
    linear = _Linear(monkeypatch, ["started"])
    assert release_claim.finish_release(TAG, "0.5.1", sleep=linear.slept.append) == 0
    assert len(linear.slept) == release_claim.TRIES - 1
    assert linear.set == [("70", "Released")]


def test_finish_release_without_a_linear_key_only_closes(monkeypatch, capsys):
    calls = _gh(monkeypatch, "")
    monkeypatch.setenv(claims.AGENT_ENV, "agent-a")
    linear = _Linear(monkeypatch, ["started"])
    monkeypatch.delenv("LINEAR_API_KEY")
    assert release_claim.finish_release(TAG, "0.5.1", sleep=linear.slept.append) == 0
    assert [c[2] for c in calls] == ["close"] and linear.set == []
    assert "the maintainer sets it Released" in capsys.readouterr().out
