"""Choosing the next issue (scripts/next_issue.py)."""

import importlib.util
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("next_issue", SCRIPTS / "next_issue.py")
next_issue = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(next_issue)
ME = {"login": next_issue.issue_state.MAINTAINER}
issue_pull = sys.modules["issue_pull"]  # where --pull lives (#6774)
OPEN_BLOCKERS = next_issue.open_blockers  # the real one, before the fixture replaces it


@pytest.fixture(autouse=True)
def no_comments(monkeypatch):
    """No test reads GitHub: no comments, no blockers, no claims of this agent and no PRs."""
    monkeypatch.setattr(next_issue, "comments_of", lambda number: [])
    monkeypatch.setattr(next_issue, "open_blockers", lambda number: [])
    monkeypatch.setattr(next_issue, "own_claims", lambda: [])
    monkeypatch.setattr(next_issue, "issue_claims", dict)
    monkeypatch.setattr(next_issue, "open_pr_mentions", lambda repo, maintainer: "")


def _issue(number, area, prio=None, created="2026-11-01", extra=()):
    names = [f"area: {area}", *extra] + ([f"priority: {prio}"] if prio else [])
    return {
        "number": number,
        "title": f"t{number}",
        "createdAt": created,
        "labels": [{"name": n} for n in names],
    }


def test_linear_priority_wins_and_the_label_fills_a_gap():
    issue = _issue(1, "site", "low")
    assert next_issue.priority(issue, {"priority": 2}) == 2
    assert next_issue.priority(issue, {"priority": 0}) == 4
    assert next_issue.priority(_issue(2, "site"), {}) == next_issue.NO_PRIORITY


def test_rank_orders_by_priority_then_spreads_across_areas():
    issues = [
        _issue(1, "lit", "high", "2026-11-01"),
        _issue(2, "lit", "high", "2026-11-02"),
        _issue(3, "site", "high", "2026-11-03"),
        _issue(4, "pipe", "urgent", "2026-11-04"),
    ]
    ranked = next_issue.rank(issues, {}, Counter({"site": 1}))
    assert [i["number"] for i in ranked] == [4, 1, 3, 2]


def test_started_and_proposed_issues_are_skipped():
    issues = [_issue(1, "a"), _issue(2, "a"), _issue(3, "a", extra=("proposed",))]
    states = {"1": {"state": "In Progress"}, "2": {"state": "Todo"}}
    assert [i["number"] for i in next_issue.unstarted(issues, states)] == [2]


def test_pick_skips_ineligible_issues(monkeypatch):
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (n != "1", ""))
    best, others = next_issue.pick([_issue(1, "a"), _issue(2, "a"), _issue(3, "a")])
    assert best["number"] == 2 and [i["number"] for i in others] == [3]


def test_choose_pulls_from_the_backlog_when_the_release_has_nothing(monkeypatch):
    backlog = [_issue(7, "models", "urgent"), _issue(8, "site", "medium")]
    monkeypatch.setattr(next_issue, "next_milestone", lambda: "v9.9.9")
    monkeypatch.setattr(next_issue, "linear_states", dict)
    monkeypatch.setattr(next_issue, "open_issues", lambda m: [] if m else backlog)
    monkeypatch.setattr(next_issue, "gh_json", lambda *a: [])
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (True, ""))
    result = next_issue.choose()
    assert result["pulled"] and result["pick"]["number"] == 8  # area: models is held back


def test_unprioritised_finds_issues_with_neither_source():
    issues = [_issue(1, "a", "low"), _issue(2, "a"), _issue(3, "a")]
    states = {"3": {"priority": 2}}
    assert [i["number"] for i in next_issue.unprioritised(issues, states)] == [2]


def test_unprioritised_lines_mark_ineligible_issues_low_and_unread(monkeypatch):
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (n == "1", "why"))
    lines = next_issue.unprioritised_lines([_issue(1, "a"), _issue(2, "b")])
    assert lines == [
        "#1 t1 (area: a, no priority)",
        "#2 t2 (area: b, no priority) INELIGIBLE: do not read it, give it low: "
        "python3 scripts/next_issue.py --prioritise 2 low",
    ]


def test_set_priority_sets_the_label_and_linear(monkeypatch):
    calls, queries = [], []
    monkeypatch.setattr(next_issue.subprocess, "run", lambda args, **k: calls.append(args))

    def linear(query, variables):
        queries.append(variables)
        return {"attachmentsForURL": {"nodes": [{"issue": {"id": "L1"}}]}}

    monkeypatch.setattr(next_issue.issue_state, "linear", linear)
    assert next_issue.set_priority("7", "high") == "#7: priority: high"
    assert calls[0][-1] == "priority: high" and queries[-1] == {"id": "L1", "p": 2}


def _comments(*bodies):
    return [{"author": ME, "body": b, "createdAt": "2026-11-24T19:40:25Z"} for b in bodies]


def test_a_reply_after_an_agent_comment_is_an_answer():
    asked = _comments("<!-- linear-linkback -->", "**Plan**\n\n…", "**Deviation**\n\nA, B or C?")
    assert next_issue.waiting_answer(asked) is None  # still waiting for the maintainer
    assert next_issue.waiting_answer([*asked, {"author": ME, "body": "2"}]) == "2"
    acted = [
        *asked,
        {"author": ME, "body": "2"},
        {"author": ME, "body": "**Deviation**\n\nThe maintainer chose 2."},
    ]
    assert next_issue.waiting_answer(acted) is None  # an agent has acted on it


def test_a_comment_with_no_agent_comment_before_it_is_not_an_answer():
    assert next_issue.waiting_answer(_comments("Working on this.")) is None
    assert next_issue.waiting_answer(_comments("a note from the maintainer")) is None
    assert next_issue.waiting_answer([]) is None
    merged = _comments("**Shipped** in #1.", "Merged in #1 as abc.")
    assert next_issue.waiting_answer(merged) is None


def test_an_issue_whose_newest_comment_is_a_question_waits():
    question = {"author": ME, "body": "**Question**\n\nWhich way?"}
    assert next_issue.asked([{"author": ME, "body": "**Plan**"}, question])
    assert not next_issue.asked([question, {"author": ME, "body": "2"}])  # answered
    assert not next_issue.asked([])


def test_pick_skips_an_issue_that_waits_on_an_answer(monkeypatch):
    waiting = {"1": [{"author": ME, "body": "**Question** which?"}]}
    monkeypatch.setattr(next_issue, "comments_of", lambda n: waiting.get(n, []))
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (True, ""))
    best, others = next_issue.pick([_issue(1, "a"), _issue(2, "a")])
    assert best["number"] == 2 and others == []


def test_an_issue_waits_until_the_day_of_its_newest_comment():  # #13327
    wait = _comments("**Plan** (agent a)", "**Waiting until 2026-12-16** (agent a): the date")
    day = lambda d, h=0: datetime(2026, 12, d, h, tzinfo=UTC)  # noqa: E731
    assert next_issue.waiting(wait, day(15, 23)) and next_issue.waiting(wait, day(14))
    assert not next_issue.waiting(wait, day(16)) and not next_issue.waiting(wait, day(17))
    assert not next_issue.waiting([*wait, *_comments("Do it now.")], day(14))  # a reply ends it
    assert not next_issue.waiting(_comments("**Waiting until 2026-13-01**"), day(14))
    assert not next_issue.waiting([{"author": {"login": "x"}, "body": wait[1]["body"]}], day(14))
    assert not next_issue.waiting([], day(14))


@pytest.mark.parametrize(("body", "skipped"), [
    ("**Waiting until 2999-01-01** (agent a)", True),
    ("**Waiting until 2000-01-01** (agent a)", False),
    ("**Question** which?", True),
    ("**Progress** (agent a)", False),
])  # fmt: skip
def test_pick_skips_an_issue_that_waits_on_an_answer_or_a_later_day(monkeypatch, body, skipped):
    monkeypatch.setattr(next_issue, "comments_of", lambda n: _comments(body) if n == "1" else [])
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (True, ""))
    best, others = next_issue.pick([_issue(1, "a"), _issue(2, "a")])
    assert best["number"] == (2 if skipped else 1)


def test_an_own_issue_that_waits_for_a_day_gives_the_next_pick(monkeypatch):  # #13327
    wait = _comments("**Waiting until 2999-01-01** (agent a)")
    _own_setup(monkeypatch, {"6": {"state": "In Progress"}}, comments={"6": wait})
    result = next_issue.choose()
    assert not result["resume"] and result["pick"]["number"] == 9
    _own_setup(monkeypatch, {"6": {"state": "In Progress"}}, comments={"6": _comments(
        "**Waiting until 2000-01-01** (agent a)")})  # fmt: skip
    result = next_issue.choose()
    assert result["resume"] == "own" and result["pick"]["number"] == 6


def test_a_release_of_waiting_issues_falls_through_to_the_backlog(monkeypatch):
    release, backlog = [_issue(5, "pipe", "high")], [_issue(8, "site", "medium")]
    monkeypatch.setattr(next_issue, "next_milestone", lambda: "v9.9.9")
    monkeypatch.setattr(next_issue, "linear_states", dict)
    monkeypatch.setattr(next_issue, "open_issues", lambda m: release if m else backlog)
    monkeypatch.setattr(next_issue, "gh_json", lambda *a: [])
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (True, ""))
    monkeypatch.setattr(
        next_issue,
        "comments_of",
        lambda n: [{"author": ME, "body": "**Question**"}] if n == "5" else [],
    )
    result = next_issue.choose()
    assert result["pulled"] and result["pick"]["number"] == 8


def test_only_the_maintainers_login_can_answer_or_hold_an_issue():
    """Anyone can comment on a public issue: an outsider's text is never the maintainer's."""
    outsider = {"login": "someone-else"}
    question = {"author": ME, "body": "**Question**\n\nWhich way?"}
    assert next_issue.waiting_answer([question, {"author": outsider, "body": "2"}]) is None
    assert next_issue.waiting_answer([question, {"author": ME, "body": "2"}]) == "2"
    assert not next_issue.asked([{"author": outsider, "body": "**Question** hold it"}])
    # An outsider's '**' comment after the maintainer's reply doesn't hide the reply.
    hidden = [question, {"author": ME, "body": "1"}, {"author": outsider, "body": "**Plan**"}]
    assert next_issue.waiting_answer(hidden) == "1"


def test_a_progress_comment_changes_no_wait_and_no_answer():  # #14946
    progress = "**Progress** (agent a): a note"
    asked = _comments("**Plan** (agent a)", "**Question** (agent a): 1 or 2?", progress)
    assert next_issue.asked(asked) and next_issue.waiting_answer(asked) is None
    day = datetime(2026, 12, 14, tzinfo=UTC)
    assert next_issue.waiting(_comments("**Waiting until 2026-12-16** (agent a)", progress), day)
    replied = [*asked[:2], {"author": ME, "body": "2", "createdAt": "2026-11-25T08:00:00Z"}]
    replied.append({"author": ME, "body": progress, "createdAt": "2026-11-26T08:00:00Z"})
    assert next_issue.waiting_answer(replied) == "2" and not next_issue.asked(replied)
    assert next_issue.reply_time(replied) == "20261125T080000Z"  # the reply, not the note
    acted = [*asked, *_comments("**Deviation** (agent a): going on without an answer")]
    assert not next_issue.asked(acted)  # any other agent comment still ends the wait


def test_an_own_issue_with_a_question_then_progress_gives_the_next_pick(monkeypatch):  # #14946
    held = _comments("**Question** (agent a): 1 or 2?", "**Progress** (agent a): a note")
    _own_setup(monkeypatch, {"6": {"state": "In Progress"}}, comments={"6": held})
    result = next_issue.choose()
    assert not result["resume"] and result["pick"]["number"] == 9


def test_pick_skips_an_issue_with_an_open_blocker(monkeypatch):
    """An open "blocked by" issue holds a candidate back, and says which issue (#3842)."""
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (True, ""))
    monkeypatch.setattr(next_issue, "open_blockers", lambda n: [9] if n == "1" else [])
    blocked: dict = {}
    best, others = next_issue.pick([_issue(1, "site"), _issue(2, "site")], blocked)
    assert best["number"] == 2 and others == [] and blocked == {"1": [9]}


def test_open_blockers_keeps_only_open_ones(monkeypatch):
    nodes = [{"number": 9, "state": "OPEN"}, {"number": 8, "state": "CLOSED"}]
    data = {"data": {"repository": {"issue": {"blockedBy": {"nodes": nodes}}}}}
    monkeypatch.setattr(next_issue, "gh_json", lambda *a: data)
    assert OPEN_BLOCKERS("1") == [9]


def test_muse_issues_are_never_picked_ranked_or_answered(monkeypatch):
    issues = [_issue(1, "a"), _issue(2, "a", extra=("muse",))]
    assert [i["number"] for i in next_issue.unstarted(issues, {})] == [1]
    assert [i["number"] for i in next_issue.unprioritised(issues, {})] == [1]
    replied = _comments("**Question**\n\nWhich?", "1")
    views = {
        n: i | {"state": "OPEN", "comments": replied}
        for n, i in (("1", issues[0]), ("2", issues[1]))
    }
    monkeypatch.setattr(next_issue, "gh_json", lambda *args: dict(views[args[2]]))
    states = {"1": {"state": "In Progress"}, "2": {"state": "In Progress"}}
    assert [i["number"] for i in next_issue.answered(states)] == [1]


def test_a_release_issue_is_never_resumed_as_answered(monkeypatch):
    """Only --claim-release gives a release to an agent, even when it is In Progress (#9927)."""
    replied = _comments("**Question**\n\nWhich?", "1")
    views = {"1": _issue(1, "a") | {"title": "Release 0.7.2"}, "2": _issue(2, "a")}
    monkeypatch.setattr(next_issue, "gh_json", lambda *args: views[args[2]] | {
        "state": "OPEN", "comments": replied})  # fmt: skip
    states = {"1": {"state": "In Progress"}, "2": {"state": "In Progress"}}
    assert [i["number"] for i in next_issue.answered(states)] == [2]


def test_an_answered_pick_claims_its_reply_and_a_new_pick_claims_the_issue():
    """A resume claims the reply's own branch, so a later reply can be resumed again (#6725)."""
    replied = [*_comments("**Question**\n\nWhich?"), {"author": ME, "body": "1",
               "createdAt": "2026-11-25T08:01:02Z"}]  # fmt: skip
    assert next_issue.reply_time(replied) == "20261125T080102Z"
    resume = {"number": 4, "reply_at": "20261125T080102Z"}
    assert next_issue.claim_command(resume) == (
        "python3 scripts/issue_state.py --claim 4 --reply 20261125T080102Z"
    )
    assert next_issue.claim_command({"number": 5}) == "python3 scripts/issue_state.py --claim 5"


def test_answered_issues_carry_the_time_of_the_reply(monkeypatch):
    replied = [*_comments("**Question**\n\nWhich?"), {"author": ME, "body": "1",
               "createdAt": "2026-11-25T08:01:02Z"}]  # fmt: skip
    view = _issue(1, "a") | {"state": "OPEN", "comments": replied}
    monkeypatch.setattr(next_issue, "gh_json", lambda *args: dict(view))
    (issue,) = next_issue.answered({"1": {"state": "In Progress"}})
    assert issue["answer"] == "1" and issue["reply_at"] == "20261125T080102Z"


def _own_setup(monkeypatch, states, comments=None, mentions="", prs=None):
    """A release with one new candidate, 9, and this agent's claims on 5 and 6 (#7221)."""
    monkeypatch.setattr(next_issue, "next_milestone", lambda: "v9.9.9")
    monkeypatch.setattr(next_issue, "linear_states", lambda: states)
    monkeypatch.setattr(next_issue, "open_issues", lambda m: [_issue(9, "site", "urgent")])
    monkeypatch.setattr(next_issue, "own_claims", lambda: [5, 6])
    monkeypatch.setattr(next_issue, "open_pr_mentions", lambda repo, maintainer: mentions)
    monkeypatch.setattr(next_issue, "comments_of", lambda n: (comments or {}).get(n, []))
    monkeypatch.setattr(next_issue, "prs_of", lambda n: (prs or {}).get(n, []))
    monkeypatch.setattr(next_issue.issue_state, "eligibility", lambda n: (True, ""))
    monkeypatch.setattr(next_issue, "answered", lambda states: [])

    monkeypatch.setattr(next_issue, "gh_json", lambda *a: [])
    monkeypatch.setattr(next_issue, "view_issue",
                        lambda repo, n: _issue(int(n), "pipe") | {"state": "OPEN"})  # fmt: skip


def test_an_agents_own_in_progress_issue_with_no_open_pr_comes_before_new_work(monkeypatch):
    _own_setup(monkeypatch, {"5": {"state": "In Review"}, "6": {"state": "In Progress"},
                             "7": {"state": "In Progress"}})  # fmt: skip
    result = next_issue.choose()
    assert result["resume"] == "own" and result["pick"]["number"] == 6
    assert [i["number"] for i in result["runners_up"]] == [9]  # 7 is another agent's
    assert next_issue.claim_command(result["pick"]) == "already yours: no claim needed"


def test_an_own_issue_with_an_open_pr_or_a_question_is_not_resumed(monkeypatch):
    states = {"5": {"state": "In Progress"}, "6": {"state": "In Progress"}}
    question = [{"author": ME, "body": "**Question** (agent a) which?"}]
    _own_setup(monkeypatch, states, comments={"6": question}, mentions="Part of #5.")
    result = next_issue.choose()
    assert not result["resume"] and result["pick"]["number"] == 9


def test_a_blocked_own_issue_is_skipped_for_the_next_pick(monkeypatch):
    # The maintainer asked to keep 6 paused until 8 is done (#8222).
    _own_setup(monkeypatch, {"6": {"state": "In Progress"}})
    monkeypatch.setattr(next_issue, "open_blockers", lambda n: [8] if n == "6" else [])
    result = next_issue.choose()
    assert not result["resume"] and result["pick"]["number"] == 9
    assert result["blocked"] == {"6": [8]}


def test_an_answered_issue_still_comes_before_an_own_one(monkeypatch):
    _own_setup(monkeypatch, {"6": {"state": "In Progress"}})
    monkeypatch.setattr(next_issue, "answered", lambda states: [_issue(3, "lit") | {
        "answer": "yes", "reply_at": "20261128T000000Z"}])  # fmt: skip
    result = next_issue.choose()
    assert result["resume"] is True and result["pick"]["number"] == 3
    assert [i["number"] for i in result["runners_up"]] == [9]  # the release's best stays


def test_main_prints_an_own_resume_with_no_claim_command(monkeypatch, capsys):
    pick = _issue(6, "pipe", "high") | {"own": True}
    monkeypatch.setattr(next_issue, "choose", lambda: {
        "milestone": "v9.9.9", "pulled": False, "resume": "own", "pick": pick,
        "runners_up": [], "blocked": {}})  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["next_issue.py"])
    next_issue.main()
    out = capsys.readouterr().out
    assert out.startswith("Next (resume your own): #6 ")
    assert "already yours: no claim needed" in out and "--claim" not in out


def _pulled(pick=8, runners=(9, 10)):
    return {"milestone": "v9.9.9", "pulled": True, "resume": False,
            "pick": _issue(pick, "site", "medium"), "blocked": {},
            "runners_up": [_issue(n, "lit", "low") for n in runners]}  # fmt: skip


@pytest.mark.parametrize(
    "args, number",
    [(["--pull"], 8), (["--pull", "9"], 9), (["--pull", "#10"], 10), (["--json", "--pull"], 8)],
)
def test_pull_takes_the_named_candidate_or_the_pick(args, number):
    assert issue_pull.pull_choice(_pulled(), args) == number


def test_pull_refuses_an_issue_that_is_not_a_candidate_or_claimed():
    with pytest.raises(SystemExit, match="#11 is not the pick, a runner-up or an issue that you"):
        issue_pull.pull_choice(_pulled(), ["--pull", "11"], [12])


def test_pull_takes_a_claimed_issue_that_the_new_pick_left_out():
    # The agent claimed #5141, so the next run picks another issue (#6774).
    assert issue_pull.pull_choice(_pulled(), ["--pull", "5141"], [5141]) == 5141


def test_bare_pull_with_no_backlog_pick_names_no_issue():
    result = _pulled() | {"pulled": False}
    assert issue_pull.pull_choice(result, ["--pull"], [5141]) is None
    assert issue_pull.pull_choice(result | {"pick": None}, ["--pull"]) is None


def _viewed(number, milestone=None, state="OPEN"):
    return {"number": number, "state": state,
            "milestone": {"title": milestone} if milestone else None}  # fmt: skip


def _run_pull(monkeypatch, argv, result=None, own=(), issues=None):
    """Run main with --pull. Returns the issues that pull_into got."""
    pulled, issues = [], issues or {}
    monkeypatch.setattr(next_issue, "choose", lambda: result or _pulled())
    monkeypatch.setattr(issue_pull, "own_claims", lambda: list(own))
    monkeypatch.setattr(issue_pull, "view_issue",
                        lambda repo, n: issues.get(int(n), _viewed(int(n))))  # fmt: skip
    monkeypatch.setattr(issue_pull, "pull_into", lambda m, issue: pulled.append(issue["number"]))
    monkeypatch.setattr(sys, "argv", ["next_issue.py", *argv])
    next_issue.main()
    return pulled


@pytest.mark.parametrize("argv, added", [(["--pull", "9"], [9]), ([], [])])
def test_main_pulls_the_issue_the_skill_chose(monkeypatch, capsys, argv, added):
    # The skill skipped the pick, #8, and took the runner-up #9 (#3612).
    assert _run_pull(monkeypatch, argv) == added
    out = capsys.readouterr().out
    assert ("Added #9 to v9.9.9." in out) == bool(added)
    assert ("Run again with --pull" in out) != bool(added)


def test_main_pulls_a_claimed_issue_after_a_re_pick(monkeypatch, capsys):
    # The evidence of 2026-12-17: the claimed runner-up came back as "resume your own".
    own = _issue(5602, "pipe") | {"own": True}
    result = {"milestone": "v9.9.9", "pulled": False, "resume": "own", "pick": own,
              "runners_up": [], "blocked": {}}  # fmt: skip
    assert _run_pull(monkeypatch, ["--pull", "5602"], result, own=[5602]) == [5602]
    assert "Added #5602 to v9.9.9." in capsys.readouterr().out


def test_main_pulls_with_no_pick_left(monkeypatch, capsys):
    # The claim took the last eligible issue: the pull still works.
    result = {"milestone": "v9.9.9", "pulled": False, "resume": False, "pick": None,
              "runners_up": [], "blocked": {}}  # fmt: skip
    assert _run_pull(monkeypatch, ["--pull"], result, own=[3, 4],
                     issues={3: _viewed(3, "v9.9.8")}) == [4]  # fmt: skip
    assert capsys.readouterr().out == "Added #4 to v9.9.9.\n"


@pytest.mark.parametrize("issues", [{}, {3: _viewed(3, state="CLOSED")}])
def test_bare_pull_needs_one_claimed_issue_with_no_milestone(monkeypatch, issues):
    result = _pulled() | {"pulled": False}
    with pytest.raises(SystemExit, match=r"needs the issue's number: .*: #3, #4\."):
        _run_pull(monkeypatch, ["--pull"], result, own=[3, 4], issues={})
    with pytest.raises(SystemExit, match=r"no milestone: none\."):
        _run_pull(monkeypatch, ["--pull"], result, own=[3],
                  issues={3: _viewed(3, "v9.9.8")} | issues)  # fmt: skip


def test_main_leaves_an_issue_that_is_in_a_milestone_already(monkeypatch, capsys):
    assert _run_pull(monkeypatch, ["--pull", "9"], issues={9: _viewed(9, "v9.9.9")}) == []
    assert "#9 is in v9.9.9 already." in capsys.readouterr().out


def test_main_refuses_to_pull_a_closed_issue(monkeypatch):
    with pytest.raises(SystemExit, match="#9 is closed: nothing to pull."):
        _run_pull(monkeypatch, ["--pull", "9"], issues={9: _viewed(9, state="CLOSED")})


def test_main_refuses_to_pull_with_no_milestone(monkeypatch):
    with pytest.raises(SystemExit, match="No open milestone to pull into."):
        _run_pull(monkeypatch, ["--pull", "9"], _pulled() | {"milestone": None})


def test_main_with_no_pick_and_no_pull_says_so(monkeypatch):
    result = {"milestone": "v9.9.9", "pulled": False, "resume": False, "pick": None,
              "runners_up": [], "blocked": {}}  # fmt: skip
    monkeypatch.setattr(next_issue, "choose", lambda: result)
    monkeypatch.setattr(sys, "argv", ["next_issue.py"])
    with pytest.raises(SystemExit, match="No eligible issue"):
        next_issue.main()


def _claim_message(number, agent, hours_ago):
    ns = time.time_ns() - int(hours_ago * 3600 * 10**9)
    return f"Claim issue-{number} by {agent} at 2026-12-08T00:00:00Z ({ns})"


def test_a_lapsed_claim_is_offered_after_own_issues_and_before_new_work(monkeypatch):  # #9630
    states = {str(n): {"state": "In Progress"} for n in (5, 6, 7, 8)} | {
        "4": {"state": "In Review"}
    }
    ages = {4: 30, 5: 30, 6: 1, 7: 30, 8: 23}
    _own_setup(monkeypatch, states)
    monkeypatch.setattr(next_issue, "issue_claims", lambda: {
        n: {f"issue-{n}": ("sha", _claim_message(n, "agent-x", h))}
        for n, h in ages.items()})  # fmt: skip
    assert next_issue.lapsed_claims(states) == [5, 7]  # 4 is in review, 6 and 8 still hold
    result = next_issue.choose()
    assert result["resume"] == "own" and result["pick"]["number"] == 6  # 5 is own, but lapsed
    assert [i["number"] for i in result["runners_up"]] == [9]
    states["6"]["state"] = "In Review"
    result = next_issue.choose()
    assert result["resume"] == "lapsed" and result["pick"]["number"] == 5
    assert [i["number"] for i in result["runners_up"]] == [7, 9]
    assert next_issue.claim_command(result["pick"]).endswith("--claim 5")


def test_a_lapsed_claim_with_an_open_pr_or_a_question_is_not_offered(monkeypatch):  # #9630
    states = {"5": {"state": "In Progress"}, "7": {"state": "In Progress"}}
    question = [{"author": ME, "body": "**Question** (agent agent-x)",
                 "createdAt": "2026-01-01T00:00:00Z"}]  # fmt: skip
    _own_setup(monkeypatch, states, comments={"7": question}, mentions="Part of #5.")
    monkeypatch.setattr(next_issue, "issue_claims", lambda: {
        n: {f"issue-{n}": ("sha", _claim_message(n, "agent-x", 30))} for n in (5, 7)})  # fmt: skip
    assert next_issue.lapsed_claims(states) == [5, 7]
    result = next_issue.choose()
    assert not result["resume"] and result["pick"]["number"] == 9


def test_a_recent_pr_for_the_issue_keeps_its_claim_from_lapsing(monkeypatch):  # #12477
    states = {"5": {"state": "In Progress"}, "7": {"state": "In Progress"}}
    asked = []
    now = time.time()
    iso = lambda hours_ago: datetime.fromtimestamp(now - hours_ago * 3600, UTC).isoformat()  # noqa: E731
    _own_setup(monkeypatch, states, prs={"5": [iso(2)], "7": [iso(30)]})
    prs_of = next_issue.prs_of
    monkeypatch.setattr(next_issue, "prs_of", lambda n: asked.append(n) or prs_of(n))
    ages = {5: 30, 7: 30, 8: 1}
    monkeypatch.setattr(next_issue, "issue_claims", lambda: {
        n: {f"issue-{n}": ("sha", _claim_message(n, "agent-x", h))}
        for n, h in ages.items()})  # fmt: skip
    states["8"] = {"state": "In Progress"}
    assert next_issue.lapsed_claims(states) == [7]  # 5 had a PR 2 hours ago, 7 only 30
    assert sorted(asked) == ["5", "7"]  # 8 still holds by its claim, so GitHub is not asked


def test_prs_of_asks_for_the_maintainers_prs_in_the_repository(monkeypatch):  # #12477
    calls = []
    monkeypatch.setattr(next_issue, "pr_activity", lambda *a: calls.append(a) or ["T"])
    assert next_issue.prs_of("7") == ["T"]
    assert calls == [(next_issue.issue_state.REPO, "7", next_issue.issue_state.MAINTAINER)]


def test_main_prints_a_lapsed_claim_with_its_claim_command(monkeypatch, capsys):  # #9630
    monkeypatch.setattr(next_issue, "choose", lambda: {
        "milestone": "v9.9.9", "pulled": False, "resume": "lapsed",
        "pick": _issue(6, "pipe", "high"), "runners_up": [], "blocked": {}})  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["next_issue.py"])
    next_issue.main()
    out = capsys.readouterr().out
    assert out.startswith("Next (its claim lapsed: take it over): #6 ")
    assert "no progress update for 24 hours" in out
    assert "Claim it: python3 scripts/issue_state.py --claim 6\n" in out


@pytest.mark.parametrize("milestone", ["v0.7.3", "0.7.3"])
def test_pull_into_creates_the_release_label_before_editing_the_issue(monkeypatch, milestone):
    """pull_into ensures the release label exists before gh issue edit (#13331)."""
    calls = []
    monkeypatch.setattr(next_issue.subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    issue_pull.pull_into(milestone, {"number": 13327})
    repo = next_issue.issue_state.REPO
    assert calls == [
        (
            ["gh", "label", "create", "release: 0.7.3", "--repo", repo, "--color",
             issue_pull.RELEASE_LABEL_COLOR, "--description", "Planned for release 0.7.3",
             "--force"],
            {"check": True, "capture_output": True},
        ),
        (
            ["gh", "issue", "edit", "13327", "--repo", repo, "--milestone", milestone,
             "--add-label", "release: 0.7.3"],
            {"check": True, "capture_output": True},
        ),
    ]  # fmt: skip


def test_pull_into_stops_if_label_creation_fails(monkeypatch):
    """If creating the release label fails, gh issue edit is not run (#13331)."""
    calls = []

    def fail_on_create(args, **kw):
        calls.append(args)
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(next_issue.subprocess, "run", fail_on_create)
    with pytest.raises(subprocess.CalledProcessError):
        issue_pull.pull_into("v0.7.3", {"number": 13327})
    assert len(calls) == 1 and calls[0][:3] == ["gh", "label", "create"]
