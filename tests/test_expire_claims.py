"""Tests for scripts/expire_claims.py: which abandoned claims close and which land (#3243)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "expire_claims", ROOT / "scripts" / "expire_claims.py"
)
assert spec and spec.loader
expire = importlib.util.module_from_spec(spec)
sys.modules["expire_claims"] = expire
spec.loader.exec_module(expire)

NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)
OLD = "2026-11-24T17:50:54Z"  # a week before NOW
NEW = "2026-12-01T09:00:00Z"  # three hours before NOW
LEDGER_FILE = {"path": "wiki/ledger/20261124/20261124T175047Z-443539217.json"}


def pr(**changes) -> dict:
    """An abandoned claim with only its ledger entry, changed by ``changes``."""
    found = {
        "number": 6661,
        "title": "Claim Qwen--Qwen2.5-0.5B-L13-N2128-positive",
        "body": "Claimed by the loop.",
        "headRefName": "experiment/Qwen--Qwen2.5-0.5B-L13-N2128-positive",
        "baseRefName": "main",
        "isDraft": True,
        "isCrossRepository": False,
        "updatedAt": OLD,
        "commits": [
            {"messageHeadline": "Claim Qwen--Qwen2.5-0.5B-L13-N2128-positive", "committedDate": OLD}
        ],  # fmt: skip
        "files": [LEDGER_FILE],
        "reviews": [],
        "comments": [],
    }
    return found | changes


def test_a_claim_with_its_ledger_entry_lands():
    assert expire.action(pr(), NOW) == "land"


def test_an_empty_claim_closes():
    assert expire.action(pr(files=[]), NOW) == "close"


@pytest.mark.parametrize(
    "changes",
    [
        {"files": [LEDGER_FILE, {"path": "wiki/experiments/x.json"}]},  # work, not a claim
        {
            "commits": [
                {"messageHeadline": "Claim k", "committedDate": OLD},
                {"messageHeadline": "Explore k (NEEDS_REVISION, 0.7)", "committedDate": OLD},
            ]
        },  # fmt: skip
        {"comments": [{"body": "still on it"}]},
        {"reviews": [{"state": "COMMENTED"}]},
        {"isDraft": False},
        {"headRefName": "docs/3243-something"},
        {"updatedAt": NEW},
        {"commits": [{"messageHeadline": "Claim k", "committedDate": NEW}]},
        {"commits": []},
    ],
)
def test_other_prs_are_left_alone(changes):
    assert expire.action(pr(**changes), NOW) is None


def test_the_age_limit_is_a_parameter():
    assert expire.action(pr(), NOW, hours=24 * 30) is None


def test_the_newest_commit_sets_the_age():
    commits = [{"messageHeadline": "Claim k", "committedDate": OLD},
               {"messageHeadline": "Claim k", "committedDate": NEW}]  # fmt: skip
    assert expire.action(pr(commits=commits), NOW) is None


def test_the_comment_names_the_action_and_the_way_back():
    text = expire.REASON.format(hours=6, action=expire.LAND.format(url="https://x/pull/9"))
    assert "for 6 hours" in text and "https://x/pull/9 replaces it" in text
    assert "open-interpretability next" in text


def test_the_scripts_own_comment_does_not_protect_a_claim():
    own = {"body": expire.REASON.format(hours=6, action=expire.LAND)}
    assert expire.action(pr(comments=[own]), NOW) == "land"
    assert expire.action(pr(comments=[own, {"body": "still on it"}]), NOW) is None


@pytest.mark.parametrize(
    ("what", "fork", "steps", "done"),
    [
        ("land", True, [("pr", "ready", "6661")], expire.LAND_FORK),
        ("close", False, [("pr", "close", "6661", "--delete-branch")], expire.CLOSE),
        ("close", True, [("pr", "close", "6661")], expire.CLOSE),
    ],
)
def test_the_comment_comes_after_the_step(monkeypatch, what, fork, steps, done):
    calls = []
    monkeypatch.setattr(expire, "gh", lambda *args: calls.append(args))
    expire.act(pr(isCrossRepository=fork), what, 6)
    text = expire.REASON.format(hours=6, action=done)
    assert calls == [*steps, ("pr", "comment", "6661", "--body", text)]


def test_a_ledger_claim_lands_through_a_ready_pr_from_its_branch(monkeypatch):
    calls = []

    def gh(*args):
        calls.append(args)
        return "https://x/pull/9\n" if args[1] == "create" else ""

    monkeypatch.setattr(expire, "gh", gh)
    expire.act(pr(), "land", 6)
    body = "Claimed by the loop.\n\nReplaces #6661, an expired claim (scripts/expire_claims.py)."
    head = "experiment/Qwen--Qwen2.5-0.5B-L13-N2128-positive"
    title = "Claim Qwen--Qwen2.5-0.5B-L13-N2128-positive"
    text = expire.REASON.format(hours=6, action=expire.LAND.format(url="https://x/pull/9"))
    assert calls == [
        ("pr", "close", "6661"),
        ("pr", "create", "--head", head, "--base", "main", "--title", title, "--body", body),
        ("pr", "comment", "6661", "--body", text),
    ]


def test_a_draft_with_no_body_still_names_the_claim_it_replaces(monkeypatch):
    calls = []
    monkeypatch.setattr(expire, "gh", lambda *args: calls.append(args) or "u")
    expire.reopen_ready(pr(body=None, number=5))
    assert calls[1][-1] == "\n\nReplaces #5, an expired claim (scripts/expire_claims.py)."


def test_a_failed_landing_reopens_the_draft_and_the_rest_go_on(monkeypatch, capsys):
    calls = []

    def gh(*args):
        calls.append(args[:3])
        if args[1] == "create" and "1" in args[-1].split("#")[1][:1]:
            raise subprocess.CalledProcessError(1, ["gh", *args], stderr="no permission\n")
        return "u"

    monkeypatch.setattr(expire, "gh", gh)
    assert expire.expire_all([(pr(number=1), "land"), (pr(number=2), "land")], 6) == 1
    assert calls == [
        ("pr", "close", "1"), ("pr", "create", "--head"), ("pr", "reopen", "1"),
        ("pr", "close", "2"), ("pr", "create", "--head"), ("pr", "comment", "2"),
    ]  # fmt: skip
    assert capsys.readouterr().out == "failed #1: no permission\n"


def test_no_failure_counts_zero(monkeypatch):
    monkeypatch.setattr(expire, "gh", lambda *args: "")
    assert expire.expire_all([(pr(), "land")], 6) == 0


@pytest.mark.parametrize(("hours_ago", "expected"), [(5, False), (7, True)])
def test_a_claim_is_abandoned_after_six_hours(hours_ago, expected):
    when = (NOW - timedelta(hours=hours_ago)).isoformat().replace("+00:00", "Z")
    assert expire.HOURS == 6 and expire.stale(when, NOW) is expected
