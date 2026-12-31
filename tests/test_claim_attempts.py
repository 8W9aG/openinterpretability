"""A draw's claim never collides, and a session that ran nothing uses no attempt (#6066)."""

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import loop_sessions as ls
from openinterpretability.loops.draw_steps import claim_branch
from openinterpretability.planning.explanation_targets import TargetedDraws

START = datetime(2026, 11, 24, 1, 0, tzinfo=UTC)


def test_two_follow_ups_of_a_kind_on_a_unit_get_two_branches():
    first = claim_branch("revise", "m-L1-N2-positive", START)
    second = claim_branch("revise", "m-L1-N2-positive", START.replace(minute=7))
    assert first != second and first.startswith("experiment/m-L1-N2-positive-revise-")
    assert claim_branch("revise", "k").startswith("experiment/k-revise-")  # the clock's time


def test_a_claim_with_no_ledger_commits_empty_on_a_timed_placeholder_branch():
    from openinterpretability.loops.draw_steps_helpers import _claim

    c = SimpleNamespace(kind="explore", locked=False)
    step = _claim(c, "<KEY>", 7, known=False)
    assert step.commands[0].startswith("git switch -c experiment/<KEY>-")  # #5206
    assert step.commands[1:3] == [
        'git commit --allow-empty -m "Claim <KEY>"',
        "git push -u origin HEAD",
    ]


def test_two_explore_draws_on_a_unit_get_two_branches_and_placeholder_is_timed():
    from openinterpretability.loops.draw_steps import claim_branch_pattern
    from openinterpretability.planning.planner_claims import ForkClaim, _fork_claim

    first = claim_branch("explore", "m-L1-N2-positive", START)
    second = claim_branch("explore", "m-L1-N2-positive", START.replace(minute=7))
    assert first == "experiment/m-L1-N2-positive-1124010000"
    assert second == "experiment/m-L1-N2-positive-1124010700"
    assert claim_branch("explore", "<KEY>", START) == "experiment/<KEY>-1124010000"  # #5206
    assert claim_branch("explore", "k").startswith("experiment/k-")
    pat = claim_branch_pattern("explore", "m-L1-N2-positive")
    assert pat.fullmatch("experiment/m-L1-N2-positive")
    assert pat.fullmatch(first)
    assert not pat.fullmatch("experiment/m-L1-N2-positive-112401")
    assert not pat.fullmatch("experiment/m-L1-N2-positive-11240100001")
    assert not pat.fullmatch("experiment/m-L1-N2-positive-extra")
    assert not pat.fullmatch("experiment/m-L1-N20-positive")
    assert _fork_claim(first) == ForkClaim("m-L1-N2-positive")


NO_BRANCH = lambda *args: None  # noqa: E731  (no PR, or the session left no branch)


def _options():
    kept = []
    return SimpleNamespace(pending=SimpleNamespace(keep=lambda: kept.append(True))), kept


def test_a_session_with_no_line_that_landed_a_pr_counts():
    options, kept = _options()
    asked = []

    def found(slug, kind, since):
        asked.append((slug, kind, since))
        return "https://x/pull/9", True

    result = ls._result(None, Path("log"), options, "m/L1/N2-positive", START, found, kind="revise")
    assert (result.url, result.merged, result.verdict) == ("https://x/pull/9", True, "unknown")
    assert result.slug == "m/L1/N2-positive" and asked == [("m/L1/N2-positive", "revise", START)]
    assert kept == [True]


def test_a_session_that_ran_nothing_names_its_unit():
    options, _ = _options()
    with pytest.raises(ls.NothingRan) as raised:
        ls._result("none claimed", Path("log"), options, "m/L1/N2-positive", START,
                   lambda slug, kind, since: None, NO_BRANCH, kind="revise")  # fmt: skip
    assert raised.value.nothing_ran == "m/L1/N2-positive"
    assert "ran no experiment" in str(raised.value)


def _pr(branch, url, created="2026-11-24T02:00:00Z", state="OPEN", fork=False):
    return {"headRefName": branch, "createdAt": created, "url": url, "state": state,
            "isCrossRepository": fork}  # fmt: skip


def test_landed_pr_reads_github_and_skips_older_or_other_prs(monkeypatch):
    rows = json.dumps([
        _pr("experiment/m-L1-N2-positive-revise-1123000000", "old", "2026-11-23T00:00:00Z",
            "MERGED"),
        _pr("experiment/m-L1-N2-positive-revise-1124020000", "new"),
    ])  # fmt: skip
    monkeypatch.setattr(ls.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=rows))  # fmt: skip
    assert ls.landed_pr("m/L1/N2-positive", "revise", START) == ("new", False)
    monkeypatch.setattr(ls.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout=""))  # fmt: skip
    assert ls.landed_pr("m/L1/N2-positive", "revise", START) is None


def test_landed_pr_skips_a_forks_pr_on_the_same_branch():
    branch = "experiment/m-L1-N2-positive-revise-1124020000"
    rows = [_pr(branch, "fork", fork=True), _pr(branch, "ours")]
    assert ls.landed_pr("m/L1/N2-positive", "revise", START, rows) == ("ours", False)
    assert ls.landed_pr("m/L1/N2-positive", "revise", START, rows[:1]) is None


def test_landed_pr_skips_another_unit_whose_key_starts_the_same_way():
    rows = [_pr("experiment/m-L1-N20-positive", "other unit"),
            _pr("experiment/m-L1-N2-positive-extra", "longer name")]  # fmt: skip
    assert ls.landed_pr("m/L1/N2-positive", "explore", START, rows) is None
    rows.append(_pr("experiment/m-L1-N2-positive", "ours"))
    assert ls.landed_pr("m/L1/N2-positive", "explore", START, rows) == ("ours", False)


def test_landed_pr_matches_the_draws_kind_and_a_full_time():
    rows = [_pr("experiment/m-L1-N2-positive-rescan-1124020000", "other kind"),
            _pr("experiment/m-L1-N2-positive-revise-112402", "short time"),
            _pr("experiment/m-L1-N2-positive", "explore claim")]  # fmt: skip
    assert ls.landed_pr("m/L1/N2-positive", "revise", START, rows) is None
    rows.append(_pr("experiment/m-L1-N2-positive-revise-1124020000", "ours"))
    assert ls.landed_pr("m/L1/N2-positive", "revise", START, rows) == ("ours", False)


def test_the_loop_gives_back_the_attempt_of_a_session_that_ran_nothing(tmp_path, monkeypatch):
    draws = TargetedDraws([], reviewer="r")
    draws.attempts, draws.started = {"m/L1/N2-positive": 2}, 3
    loop = el.Loop(options=SimpleNamespace(), log_dir=tmp_path, plan_next=draws,
                   claims=lambda: [], sleep=lambda s: None)  # fmt: skip
    assert loop._failed(ls.NothingRan("ran nothing", "m/L1/N2-positive"), tmp_path / "l") is None
    assert draws.attempts["m/L1/N2-positive"] == 1 and draws.started == 2 and loop.failures == 1
    loop._failed(el.LoopError("a real failure"), tmp_path / "l")  # keeps its attempt
    assert draws.attempts["m/L1/N2-positive"] == 1
    draws.unstart("never-drawn")  # no attempt to give back
    assert draws.started == 2
    draws.unstart("m/L1/N2-positive")  # its last attempt goes too
    assert draws.attempts["m/L1/N2-positive"] == 0 and draws.started == 1


def test_the_summary_says_which_targets_the_run_never_reached():
    a = SimpleNamespace(slug="a", label="L1/N1+")
    b = SimpleNamespace(slug="b", label="L1/N2+")
    c = SimpleNamespace(slug="c", label="L1/N3+")
    draws = TargetedDraws([a, b, c], reviewer="r")
    draws.attempts, draws.claimed = {"a": 1}, {"b"}
    assert draws.summary() == ("L1/N1+ waiting on an open PR; L1/N2+ waiting on an open PR; "
                               "L1/N3+ not reached")  # fmt: skip


def test_a_known_units_claim_has_no_note():
    from openinterpretability.loops.draw_steps import _claim
    from openinterpretability.planning.planner import Candidate

    c = Candidate(kind="revise", model="m", weight=1.0, rationale="r", commands=[], slug="m/L1/N2")
    assert _claim(c, "m-L1-N2", 7, known=True).note == ""
    assert "isn't known" in _claim(c, "m-L1-N2", 7, known=False).note


def test_rate_limits_back_off_one_wait_at_a_time_then_stop(tmp_path, capsys):
    waits = []
    loop = el.Loop(options=SimpleNamespace(), log_dir=tmp_path, plan_next=None,
                   claims=lambda: [], sleep=waits.append)  # fmt: skip
    limit = el.LoopError("proposer failed")
    limit.__cause__ = RuntimeError("RateLimitError: 429")
    assert [loop._failed(limit, tmp_path / "l") for _ in el.BACKOFF_MINUTES] == [None] * 3
    assert waits == [m * 60 for m in el.BACKOFF_MINUTES] and loop.backoffs == 3
    assert "Rate limited; waiting 1 min" in capsys.readouterr().out
    assert loop._failed(limit, tmp_path / "l") == 1  # the waits are used up


def test_the_loops_failure_lines_reach_the_console_at_once(tmp_path, monkeypatch):
    # The loop runs for hours, so each line is flushed, not left in a buffer.
    flushes = []
    out = SimpleNamespace(write=lambda text: None, flush=lambda: flushes.append(True))
    monkeypatch.setattr("sys.stdout", out)
    loop = el.Loop(options=SimpleNamespace(), log_dir=tmp_path, plan_next=None,
                   claims=lambda: [], sleep=lambda s: None)  # fmt: skip
    limit = el.LoopError("proposer failed")
    limit.__cause__ = RuntimeError("RateLimitError: 429")
    loop._failed(limit, tmp_path / "l")
    loop._failed(el.LoopError("a real failure"), tmp_path / "l")
    assert len(flushes) == 2


def test_a_result_line_gives_the_pr_and_whether_it_merged():
    options, kept = _options()
    line = "m/L1/N2-positive VERIFIED https://x/pull/3 merged extra"
    result = ls._result(line, Path("log"), options, "", None, kind="revise")
    assert (result.slug, result.verdict, result.url, result.merged) == (
        "m/L1/N2-positive", "VERIFIED", "https://x/pull/3", True)  # fmt: skip
    opened = ls._result(
        line.replace("merged", "open"), Path("log"), options, "", None, kind="revise"
    )
    assert opened.merged is False


def test_a_long_none_line_still_means_the_session_ran_nothing():
    options, _ = _options()
    with pytest.raises(ls.NothingRan):
        ls._result("none claim taken by #6064", Path("log"), options, "m/L1/N2-positive", START,
                   lambda slug, kind, since: None, NO_BRANCH, kind="revise")  # fmt: skip


def test_a_session_with_no_unit_or_start_looks_for_no_pr():
    options, _ = _options()
    asked = []
    find = lambda slug, kind, since: asked.append(slug) or ("u", True)  # noqa: E731
    strand = lambda slug, kind, since: asked.append(since) or ("b", True)  # noqa: E731
    with pytest.raises(ls.NothingRan):
        ls._result(None, Path("log"), options, "", START, find, strand, kind="revise")
    with pytest.raises(ls.NothingRan):
        ls._result(
            None, Path("log"), options, "m/L1/N2-positive", None, find, strand, kind="revise"
        )
    assert asked == []


def test_landed_pr_asks_github_for_every_recent_pr(monkeypatch):
    calls = []
    rows = json.dumps([_pr("experiment/m-L1-N2-positive-revise-1124020000", "u",
                           state="MERGED")])  # fmt: skip

    def run(args, **kw):
        calls.append((args, kw))
        return SimpleNamespace(returncode=calls[-1] and len(calls) - 1, stdout=rows)

    monkeypatch.setattr(ls.subprocess, "run", run)
    assert ls.landed_pr("m/L1/N2-positive", "revise", START) == ("u", True)
    args, kw = calls[0]
    assert args == ["gh", "pr", "list", "--state", "all", "--limit", "100",
                    "--json", "headRefName,createdAt,url,state,isCrossRepository"]  # fmt: skip
    assert kw == {"capture_output": True, "text": True, "check": False}
    assert ls.landed_pr("m/L1/N2-positive", "revise", START) is None  # gh failed: ignored


def test_a_session_runs_the_draws_steps_on_its_unit(tmp_path, monkeypatch):
    plan = SimpleNamespace(choice=SimpleNamespace(kind="revise", model="m"))
    seen = {}
    monkeypatch.setattr(el, "reset", lambda: None)
    monkeypatch.setattr(el, "draw", lambda options, plan_next, claims: plan)
    monkeypatch.setattr(el, "draw_slug", lambda choice: choice and "m/L1/N2-positive")
    monkeypatch.setattr(el, "steps", lambda *a, **kw: seen.setdefault("steps", (a, kw)) and [])
    monkeypatch.setattr("openinterpretability.loops.draw_steps.render", lambda steps: "STEPS")
    monkeypatch.setattr(ls, "result_line", lambda text: None)
    monkeypatch.setattr(ls, "session_text", lambda result: "")
    monkeypatch.setattr(ls, "_result", lambda *a, kind: seen.setdefault("result", (*a, kind)))
    session = SimpleNamespace(run=lambda prompt, cwd, *a: seen.update(prompt=prompt, cwd=cwd))
    applied = SimpleNamespace(applied=lambda: __import__("contextlib").nullcontext())
    sessions = SimpleNamespace(
        session=session, log_dir=tmp_path / "logs" / "loop"
    )  # made with its parents
    options = SimpleNamespace(pending=applied, corpus=None, sessions=sessions)
    clock = datetime(2026, 11, 24, 3, 4, 5, 678901, tzinfo=UTC)

    class Clock:
        @staticmethod
        def now(tz=None):
            return clock if tz is UTC else clock.replace(hour=22)  # not UTC: another hour

    monkeypatch.setattr(ls, "datetime", Clock)
    ls.session_iteration(options, None, None)
    assert seen["steps"] == (
        (plan, "corpus.jsonl", None, None),
        {"weekly_corpus": True},
    )  # shared weekly corpus by default
    assert seen["result"][1] == tmp_path / "logs/loop/20261124T030405678901Z.log"  # in UTC
    assert seen["cwd"] == Path.cwd()
    assert "a revise draw on m/L1/N2-positive" in seen["prompt"] and "STEPS" in seen["prompt"]
    assert seen["result"][3] == "m/L1/N2-positive" and seen["result"][4] == clock  # in UTC
    assert seen["result"][-1] == "revise"  # the draw's kind names the branch to look for


def test_the_log_says_how_long_the_draw_took(tmp_path, monkeypatch):
    # #7391: the time between sessions, which the reset and the draw take, is in the log.
    plan = SimpleNamespace(choice=SimpleNamespace(kind="revise", model="m"))
    said = []
    monkeypatch.setattr(el, "reset", lambda: None)
    monkeypatch.setattr(el, "draw", lambda options, plan_next, claims: plan)
    monkeypatch.setattr(el, "draw_slug", lambda choice: "m/L1/N2-positive")
    monkeypatch.setattr(el, "steps", lambda *a, **kw: [])
    monkeypatch.setattr(el, "say", said.append)
    monkeypatch.setattr("openinterpretability.loops.draw_steps.render", lambda steps: "STEPS")
    monkeypatch.setattr(ls, "result_line", lambda text: None)
    monkeypatch.setattr(ls, "session_text", lambda result: "")
    monkeypatch.setattr(ls, "_result", lambda *a, kind: None)
    session = SimpleNamespace(run=lambda *a: 0)
    applied = SimpleNamespace(applied=lambda: __import__("contextlib").nullcontext())
    sessions = SimpleNamespace(session=session, log_dir=tmp_path / "logs")
    options = SimpleNamespace(pending=applied, corpus=None, sessions=sessions)
    times = iter(datetime(2026, 11, 28, 18, 0, s, tzinfo=UTC) for s in (0, 42, 43, 44))

    class Clock:
        @staticmethod
        def now(tz=None):
            return next(times)

    monkeypatch.setattr(ls, "datetime", Clock)
    ls.session_iteration(options, None, None)
    assert said == ["drew revise m/L1/N2-positive on m in 42 s", "a Claude Code session runs it"]


def test_the_session_rules_ask_for_one_plain_command_per_call():
    # #6145: a prefix rule matches only a command that starts with it. Session.run adds the
    # rules to every experiment prompt, so the session prompt doesn't repeat them (#9216).
    from openinterpretability.sessions.claude_sessions import SESSION_RULES

    assert "one command per Bash call" in SESSION_RULES
    shapes = ("cd", "&&", ";", "env", "tee", "export", "NAME=value")
    assert all(f"`{shape}`" in SESSION_RULES for shape in shapes)
    assert "pipes" in SESSION_RULES and "(#6145)" in SESSION_RULES
    prompt = ls.session_prompt("m/L1/N2-positive", "revise", "1. Claim")
    assert "one command per Bash call" not in prompt and "skill" not in prompt


BRANCH = "experiment/m-L1-N2-positive-revise-1124010203"


def _git(stamps, added):
    """A fake ``git``: two remote branches, each with its last commit's time and added files."""
    calls, fetched = [], []

    def git(*args):
        calls.append(args)
        if args[0] == "ls-remote":
            return "".join(f"abc\trefs/heads/{b}\n" for b in stamps)
        if args[0] == "fetch":
            fetched.append(args[-1])
            return ""
        if args[0] == "log":
            return stamps[fetched[-1]] + "\n"
        return added[fetched[-1]]

    return git, calls


def test_a_branch_pushed_since_the_start_is_found_with_its_record():
    old = "experiment/m-L1-N2-positive-revise-1123000000"
    git, calls = _git(
        {old: "2026-11-23T00:00:00+00:00", BRANCH: "2026-11-24T01:03:00+00:00"},
        {old: "", BRANCH: "wiki/experiments/m/L1/N2-positive/r.json\nr.json.sig"},
    )
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) == (BRANCH, True)
    assert calls[0] == ("ls-remote", "--heads", "origin",
                        "refs/heads/experiment/m-L1-N2-positive*")  # fmt: skip
    assert ("fetch", "--quiet", "origin", old) in calls
    assert ("log", "-1", "--format=%cI", "FETCH_HEAD") in calls
    assert calls[-1] == ("diff", "--name-only", "--diff-filter=A", "origin/main...FETCH_HEAD")


def test_a_branch_with_only_its_claim_has_no_record():
    for added in ("wiki/ledger/m.jsonl", "wiki/experiments/m/L1/N2-positive/r.json.sig",
                  "docs/wiki/experiments/r.json"):  # fmt: skip
        git, _ = _git({BRANCH: "2026-11-24T01:02:00+00:00"}, {BRANCH: added})
        assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) == (BRANCH, False)


def test_an_older_or_unreadable_branch_is_not_the_sessions():
    git, _ = _git({BRANCH: "2026-11-24T00:59:59+00:00"}, {BRANCH: ""})
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) is None
    git, _ = _git({BRANCH: "2026-11-24T01:00:00+00:00"}, {BRANCH: ""})  # pushed at the start
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) == (BRANCH, False)
    git, _ = _git({BRANCH: ""}, {BRANCH: ""})
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) is None
    git, _ = _git({}, {})
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) is None


def test_stranded_branch_skips_another_unit_whose_key_starts_the_same_way():
    other_unit = "experiment/m-L1-N20-positive"
    other_timed = "experiment/m-L1-N20-positive-1124010203"
    longer = "experiment/m-L1-N2-positive-extra"
    ours = "experiment/m-L1-N2-positive-1124010203"
    now = "2026-11-24T01:03:00+00:00"
    git, calls = _git(
        {other_unit: now, other_timed: now, longer: now},
        {other_unit: "wiki/experiments/a.json", other_timed: "", longer: ""},
    )
    assert ls.stranded_branch("m/L1/N2-positive", "explore", START, git) is None
    assert all(call[0] != "fetch" for call in calls)
    git, calls = _git(
        {other_unit: now, longer: now, ours: now},
        {other_unit: "", longer: "", ours: "wiki/experiments/m/L1/N2-positive/r.json"},
    )
    assert ls.stranded_branch("m/L1/N2-positive", "explore", START, git) == (ours, True)
    assert [call for call in calls if call[0] == "fetch"] == [("fetch", "--quiet", "origin", ours)]
    other_revise = "experiment/m-L1-N20-positive-revise-1124010203"
    git, calls = _git({other_revise: now}, {other_revise: ""})
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) is None
    assert all(call[0] != "fetch" for call in calls)
    other_head = "experiment/m-L1-H20-1124010203"
    our_head = "experiment/m-L1-H2-1124010203"
    git, calls = _git({other_head: now, our_head: now}, {other_head: "", our_head: ""})
    assert ls.stranded_branch("m/L1/H2", "explore", START, git) == (our_head, False)
    assert [call for call in calls if call[0] == "fetch"] == [
        ("fetch", "--quiet", "origin", our_head)
    ]


def test_stranded_branch_matches_the_draws_kind_and_a_full_time():
    other_kind = "experiment/m-L1-N2-positive-rescan-1124020000"
    short_time = "experiment/m-L1-N2-positive-revise-112402"
    explore = "experiment/m-L1-N2-positive"
    now = "2026-11-24T01:03:00+00:00"
    git, calls = _git(
        {other_kind: now, short_time: now, explore: now},
        {other_kind: "", short_time: "", explore: ""},
    )
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) is None
    assert all(call[0] != "fetch" for call in calls)
    git, calls = _git(
        {other_kind: now, short_time: now, explore: now, BRANCH: now},
        {other_kind: "", short_time: "", explore: "", BRANCH: ""},
    )
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) == (BRANCH, False)
    assert [call for call in calls if call[0] == "fetch"] == [
        ("fetch", "--quiet", "origin", BRANCH)
    ]


def test_a_stranded_record_is_a_loop_error_that_names_the_branch():
    options, _ = _options()
    strand = lambda slug, kind, since: (BRANCH, True)  # noqa: E731
    with pytest.raises(el.LoopError) as raised:
        ls._result(
            None,
            Path("s.log"),
            options,
            "m/L1/N2-positive",
            START,
            NO_BRANCH,
            strand,
            kind="revise",
        )
    assert not isinstance(raised.value, ls.NothingRan)  # the experiment ran: the attempt counts
    expected = (f"the session pushed a record on {BRANCH} but opened no PR: "
                f"open it with `gh pr create --head {BRANCH}`; see s.log")  # fmt: skip
    assert str(raised.value) == expected


def test_a_stranded_claim_gives_back_the_attempt_and_names_the_branch():
    options, _ = _options()
    seen = []
    strand = lambda slug, kind, since: seen.append((slug, kind, since)) or (BRANCH, False)  # noqa: E731
    with pytest.raises(ls.NothingRan) as raised:
        ls._result("none paused", Path("s.log"), options, "m/L1/N2-positive", START, NO_BRANCH,
                   strand, kind="revise")  # fmt: skip
    assert seen == [("m/L1/N2-positive", "revise", START)]
    assert raised.value.nothing_ran == "m/L1/N2-positive"
    assert str(raised.value) == (
        f"the session ran no experiment (none paused); it left {BRANCH} with "
        f"only its claim: `git push origin --delete {BRANCH}`; see s.log"
    )
    with pytest.raises(ls.NothingRan) as raised:
        ls._result(
            None,
            Path("s.log"),
            options,
            "m/L1/N2-positive",
            START,
            NO_BRANCH,
            NO_BRANCH,
            kind="revise",
        )
    assert str(raised.value) == "the session ran no experiment (no RESULT line); see s.log"


def test_git_gives_its_output_or_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ls._git("--version").startswith("git version")
    assert ls._git("log", "-1") == ""  # not a repository: git fails


def test_git_runs_git_and_drops_a_failed_commands_output(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=len(calls) - 1, stdout="out")

    monkeypatch.setattr(ls.subprocess, "run", run)
    assert ls._git("ls-remote", "origin") == "out"  # exit 0
    assert ls._git("log") == ""  # exit 1: its output is dropped
    assert calls[0] == (["git", "ls-remote", "origin"], {"capture_output": True, "text": True})


UNIT = "m--x/L1/N2-positive"


def _record(tmp_path, name, status, idx=2, stamp="2026-11-28T10:00:00Z"):
    """Write a slim experiment record, and return its path relative to ``tmp_path``."""
    import json

    path = Path("wiki/experiments/m--x/L1") / f"N{idx}-positive" / name
    ident = {"model_name": "m/x", "layer": 1, "kind": "mlp_neuron_pole",
             "neuron_idx": idx, "pole": "positive"}  # fmt: skip
    data = {"submission": {"identifier": ident}, "verdict": {"status": status, "timestamp": stamp}}
    (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / path).write_text(json.dumps(data))
    return str(path)


def _kept(*paths):
    return SimpleNamespace(pending=SimpleNamespace(keep=lambda: list(paths)))


def test_the_records_verdict_wins_over_the_sessions_line(tmp_path, monkeypatch, capsys):
    # #7384: a session wrote "unknown", or a slash slug, for a PR whose record was VERIFIED.
    monkeypatch.chdir(tmp_path)
    options = _kept(_record(tmp_path, "a.json", "VERIFIED"), "wiki/ledger/l.json")
    line = "m--x/L1/N2-positive unknown https://x/pull/3 merged"
    result = ls._result(line, Path("log"), options, UNIT, None, kind="revise")
    assert (result.slug, result.verdict, result.url, result.merged) == (
        UNIT, "VERIFIED", "https://x/pull/3", True)  # fmt: skip
    assert (
        "the session said unknown, and its record says VERIFIED (#7384)" in capsys.readouterr().out
    )


def test_a_line_that_agrees_with_the_record_says_nothing_more(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    options = _kept(_record(tmp_path, "a.json", "REJECTED"))
    result = ls._result(f"{UNIT} REJECTED u open", Path("log"), options, UNIT, None, kind="revise")
    assert (result.verdict, result.merged) == ("REJECTED", False)
    assert capsys.readouterr().out == ""


def test_the_newest_record_on_the_unit_gives_the_verdict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    older = _record(tmp_path, "a.json", "NEEDS_REVISION", stamp="2026-11-28T10:00:00Z")
    newer = _record(tmp_path, "b.json", "VERIFIED", stamp="2026-11-28T11:00:00Z")
    other = _record(tmp_path, "c.json", "REJECTED", idx=9, stamp="2026-11-28T12:00:00Z")
    ledger = "wiki/ledger/l.json"
    assert ls.recorded_verdict([newer, older, other], UNIT) == "VERIFIED"
    assert ls.recorded_verdict([ledger, other, older, newer], UNIT) == "VERIFIED"
    assert ls.recorded_verdict([other], UNIT) is None


def test_records_of_the_same_time_are_told_apart_by_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = _record(tmp_path, "a.json", "NEEDS_REVISION")
    second = _record(tmp_path, "b.json", "VERIFIED")
    assert ls.recorded_verdict([second, first], UNIT) == "VERIFIED"
    assert ls.recorded_verdict([first, second], UNIT) == "VERIFIED"


def test_a_circuit_record_gives_the_verdict_and_is_a_stranded_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # #4488
    path = "wiki/circuits/toy--m/C4/20261224T000000Z.json"
    Path(path).parent.mkdir(parents=True)
    verdict = {"timestamp": "2026-12-24T00:00:00Z", "status": "REJECTED"}
    Path(path).write_text(json.dumps({"verdict": verdict}))
    assert ls.recorded_verdict([path], "toy--m/circuits/C4") == "REJECTED"
    assert ls.recorded_verdict([path], "toy--m/circuits/C5") is None
    git, _ = _git({BRANCH: "2026-11-24T01:02:00+00:00"}, {BRANCH: path})
    assert ls.stranded_branch("m/L1/N2-positive", "revise", START, git) == (BRANCH, True)


def test_no_line_but_a_landed_pr_takes_the_records_verdict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = _kept(_record(tmp_path, "a.json", "NEEDS_REVISION"))
    found = lambda slug, kind, since: ("https://x/pull/9", False)  # noqa: E731
    result = ls._result(None, Path("log"), options, UNIT, START, found, kind="revise")
    assert (result.slug, result.verdict, result.url, result.merged) == (
        UNIT, "NEEDS_REVISION", "https://x/pull/9", False)  # fmt: skip


def test_with_no_record_the_line_still_gives_the_verdict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = ls._result(f"{UNIT} VERIFIED u open", Path("log"), _kept("wiki/ledger/l.json"),
                        UNIT, None, kind="revise")  # fmt: skip
    assert (result.slug, result.verdict) == (UNIT, "VERIFIED")
