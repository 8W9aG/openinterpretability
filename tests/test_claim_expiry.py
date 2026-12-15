"""When a claim on an issue lapses, and who can take it over (scripts/claim_expiry.py, #9630)."""

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import claim_expiry  # noqa: E402
import claims  # noqa: E402

ME = "maintainer"
START = int(datetime(2026, 12, 7, 12, tzinfo=UTC).timestamp()) * 10**9
HOUR, SECOND = 3600 * 10**9, 10**9
CLAIM = f"Claim issue-7 by agent-a at 2026-12-07T12:00:00Z ({START})"


def _comment(body, at="2026-12-07T15:00:00Z", login=ME):
    return {"author": {"login": login}, "body": body, "createdAt": at}


def test_a_claim_with_no_update_holds_until_24_hours_after_the_claim():
    assert not claim_expiry.lapsed(CLAIM, [], ME, START + 24 * HOUR - SECOND)
    assert not claim_expiry.lapsed(CLAIM, [], ME, START + 24 * HOUR - 1)
    assert claim_expiry.lapsed(CLAIM, [], ME, START + 24 * HOUR)


@pytest.mark.parametrize(
    "body",
    ["**Progress** (agent agent-a): more", "**Plan** (agent agent-a)", "**Progress** (agent-a) x"],
)
def test_an_update_by_the_holder_restarts_the_24_hours(body):
    thread = [_comment(body), _comment(body, at="2026-12-07T13:00:00Z")]  # the latest one counts
    assert not claim_expiry.lapsed(CLAIM, thread, ME, START + 27 * HOUR - SECOND)
    assert claim_expiry.lapsed(CLAIM, thread, ME, START + 27 * HOUR)


@pytest.mark.parametrize(
    "comment",
    [
        _comment("**Progress** (agent agent-a)", login="stranger"),
        _comment("**Progress** (agent agent-b)"),
        _comment("**Progress** (agent agent-ab)"),
        _comment("**Progress** with no ID"),
        _comment("Please go on, agent-a"),
        _comment("**Progress** (agent agent-a)") | {"author": None},
        _comment("**Plan** (agent agent-a)", at="2026-12-07T11:00:00Z"),  # before the claim
    ],
)
def test_no_other_comment_renews_a_claim(comment):
    assert claim_expiry.lapsed(CLAIM, [comment], ME, START + 24 * HOUR)


def test_a_wait_holds_the_claim_until_24_hours_after_its_day():  # #13327
    wait = [_comment("**Waiting until 2026-12-10** (agent agent-a): the date")]
    day_end = int(datetime(2026, 12, 11, tzinfo=UTC).timestamp()) * 10**9
    assert not claim_expiry.lapsed(CLAIM, wait, ME, day_end - SECOND)
    assert claim_expiry.lapsed(CLAIM, wait, ME, day_end)
    # Another agent's wait, or a wait with no ID, does not hold this agent's claim.
    for body in ["**Waiting until 2026-12-10** (agent agent-b)", "**Waiting until 2026-12-10**"]:
        assert claim_expiry.lapsed(CLAIM, [_comment(body)], ME, START + 24 * HOUR)


def test_waiting_day_reads_only_a_real_day():
    assert claim_expiry.waiting_day("  **Waiting until 2026-12-16** (agent a)") == (
        "2026-12-16T00:00:00Z"
    )
    for body in ["**Waiting until 2026-02-30**", "**Waiting until 16 Dec**", "Waiting until "
                 "2026-12-16", "**Progress** (agent a) **Waiting until 2026-12-16**"]:  # fmt: skip
        assert claim_expiry.waiting_day(body) is None


def test_a_claim_of_unknown_age_or_holder_never_lapses():
    assert not claim_expiry.lapsed("Claim issue-7 by agent-a at 2026-12-07T12:00:00Z", [], ME)
    assert not claim_expiry.lapsed(f"something else ({START})", [], ME, START + 99 * HOUR)


def test_issue_comments_reads_the_thread(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, json.dumps({"comments": [{"body": "a"}]}), "")

    monkeypatch.setattr(claim_expiry.subprocess, "run", run)
    assert claim_expiry.issue_comments("o/r", 7) == [{"body": "a"}]
    assert calls == [["gh", "issue", "view", "7", "--repo", "o/r", "--json", "comments"]]


@pytest.fixture
def agents(tmp_path, monkeypatch):
    """Three agents' clones of one bare remote, and a clock that the test sets."""
    remote = tmp_path / "remote.git"
    claims.git(["init", "--quiet", "--bare", str(remote)])
    clones = []
    for name in ("a", "b", "c"):
        clone = str(tmp_path / name)
        claims.git(["clone", "--quiet", str(remote), clone])
        for key, value in (("user.name", name), ("user.email", f"{name}@example.com")):
            claims.git(["config", key, value], clone)
        clones.append(clone)
    monkeypatch.delenv(claims.AGENT_ENV, raising=False)
    clock = {"now": START}
    monkeypatch.setattr(claims.time, "time_ns", lambda: clock["now"])
    return clones, clock


def test_take_over_waits_for_the_lapse_and_then_moves_the_claim(agents):
    (a, b, _), clock = agents
    assert claims.claim("issue-7", cwd=a)[0]
    clock["now"] = START + 24 * HOUR - SECOND
    won, holder = claim_expiry.take_over("7", "issue-7", [], ME, cwd=b)
    assert not won and f" by {claims.agent_id(a)} at " in holder
    assert claims.own_claims(cwd=a) == [7]
    clock["now"] = START + 24 * HOUR
    assert claim_expiry.take_over("7", "issue-7", [], ME, cwd=b) == (True, "claim/issue-7")
    assert claims.own_claims(cwd=a) == [] and claims.own_claims(cwd=b) == [7]
    # The new claim has its own 24 hours, so the first agent can't take it back.
    assert not claim_expiry.take_over("7", "issue-7", [], ME, cwd=a)[0]


def test_only_one_agent_replaces_a_lapsed_claim(agents):
    (a, b, c), clock = agents
    assert claims.claim("issue-7", cwd=a)[0]
    lapsed_commit = claims.issue_claims(cwd=b)[7]["issue-7"][0]
    clock["now"] = START + 25 * HOUR
    # Both agents read the same lapsed commit before either one pushes.
    assert claims.claim("issue-7", cwd=b, replace=lapsed_commit)[0]
    won, holder = claims.claim("issue-7", cwd=c, replace=lapsed_commit)
    assert not won and f" by {claims.agent_id(b)} at " in holder


def test_a_newer_reply_claim_holds_the_issue_until_it_lapses(agents):
    (a, b, c), clock = agents
    assert claims.claim("issue-7", cwd=a)[0]
    clock["now"] = START + 20 * HOUR
    reply = claims.reply_key("7", "20261208T080000Z")
    assert claims.claim(reply, cwd=b)[0]
    clock["now"] = START + 30 * HOUR  # a's claim is too old, but b's is not
    assert not claim_expiry.take_over("7", "issue-7", [], ME, cwd=c)[0]
    clock["now"] = START + 44 * HOUR
    assert claim_expiry.take_over("7", reply, [], ME, cwd=c) == (True, f"claim/{reply}")


def test_take_over_claims_an_issue_whose_claim_was_dropped(agents):
    (a, b, _), _ = agents
    assert claim_expiry.take_over("7", "issue-7", [], ME, cwd=a) == (True, "claim/issue-7")
    # An empty lease needs the branch not to exist.
    assert not claims.claim("issue-7", cwd=b, replace="")[0]


def _pr(state="MERGED", body="Part of #7.", login=ME, **extra):
    return {"author": {"login": login}, "body": body, "isCrossRepository": False,
            "state": state, "mergedAt": "2026-12-08T10:00:00Z",
            "updatedAt": "2026-12-08T11:00:00Z"} | extra  # fmt: skip


@pytest.mark.parametrize(
    ("pull", "times"),
    [
        (_pr(), ["2026-12-08T10:00:00Z"]),  # a merged PR counts when it merged
        (_pr("OPEN"), ["2026-12-08T11:00:00Z"]),  # an open PR counts when it changed
        (_pr("CLOSED"), []),  # closed with no merge
        (_pr(body="Closes #7"), ["2026-12-08T10:00:00Z"]),
        (_pr(body="fixes #7 and more"), ["2026-12-08T10:00:00Z"]),
        (_pr(body="Resolves #7"), ["2026-12-08T10:00:00Z"]),
        (_pr(body="Part of #70."), []),
        (_pr(body="See #7."), []),
        (_pr(body=None), []),
        (_pr(login="stranger"), []),
        (_pr() | {"author": None}, []),
        (_pr(isCrossRepository=True), []),
        (_pr(mergedAt=None), []),
    ],
)
def test_pr_times_keeps_the_maintainers_prs_that_name_the_issue(pull, times):  # #12477
    assert claim_expiry.pr_times([pull], 7, ME) == times


def test_pr_activity_reads_the_newest_prs_that_name_the_issue(monkeypatch):  # #12477
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, json.dumps([_pr(), _pr(login="x")]), "")

    monkeypatch.setattr(claim_expiry.subprocess, "run", run)
    assert claim_expiry.pr_activity("o/r", 7, ME) == ["2026-12-08T10:00:00Z"]
    assert calls == [["gh", "pr", "list", "--repo", "o/r", "--state", "all", "--search",
                      "7 in:body sort:updated-desc", "--limit", "30", "--json",
                      "author,body,isCrossRepository,state,mergedAt,updatedAt"]]  # fmt: skip


def test_a_recent_pr_renews_the_claim_like_an_update():  # #12477
    merged = ["2026-12-08T10:00:00Z"]  # 22 hours after the claim
    assert claim_expiry.lapsed(CLAIM, [], ME, START + 30 * HOUR)
    assert not claim_expiry.lapsed(CLAIM, [], ME, START + 46 * HOUR - SECOND, activity=merged)
    assert claim_expiry.lapsed(CLAIM, [], ME, START + 46 * HOUR, activity=merged)


def test_take_over_waits_while_prs_for_the_issue_land(agents):  # #12477
    (a, b, _), clock = agents
    assert claims.claim("issue-7", cwd=a)[0]
    clock["now"] = START + 30 * HOUR
    recent = ["2026-12-08T17:00:00Z"]  # 29 hours after the claim
    assert not claim_expiry.take_over("7", "issue-7", [], ME, cwd=b, activity=recent)[0]
    assert claim_expiry.take_over("7", "issue-7", [], ME, cwd=b) == (True, "claim/issue-7")
