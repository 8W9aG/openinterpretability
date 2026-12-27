"""Which issues an agent may work on (scripts/issue_state.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "issue_state", Path(__file__).parents[1] / "scripts" / "issue_state.py"
)
issue_state = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(issue_state)
claims = sys.modules["claims"]  # issue_state imports it from scripts/
issue_github = sys.modules["issue_github"]  # issue_state imports it from scripts/


def _stub(
    monkeypatch,
    author,
    title="Something",
    thumbs=(),
    labels=(),
    edits=(),
    state="open",
    closers=(),
):
    def gh_api(path):
        if path.endswith("/reactions?per_page=100"):
            when = "2026-11-10T00:00:00Z"
            return [{"content": "+1", "user": {"login": u}, "created_at": when} for u in thumbs]
        return {
            "user": {"login": author},
            "title": title,
            "state": state,
            "reactions": {"+1": len(thumbs)},
            "labels": [{"name": n} for n in labels],
        }

    monkeypatch.setattr(issue_state, "gh_api", gh_api)
    monkeypatch.setattr(issue_state, "edits", lambda number: sorted(edits))
    monkeypatch.setattr(issue_state, "closing_prs", lambda repo, number: list(closers))


@pytest.mark.parametrize("author", ["8W9aG", "dependabot[bot]", "github-advanced-security[bot]"])
def test_trusted_authors_are_eligible(monkeypatch, author):
    _stub(monkeypatch, author)
    assert issue_state.eligibility("1")[0]


@pytest.mark.parametrize("title", sorted(issue_state.automatic_titles()))
def test_workflow_issue_needs_a_workflows_title(monkeypatch, title):
    _stub(monkeypatch, "github-actions[bot]", title=title)
    assert issue_state.eligibility("1")[0]
    _stub(monkeypatch, "github-actions[bot]", title="Something else")
    assert not issue_state.eligibility("1")[0]


def test_outside_issue_needs_the_maintainers_thumbs_up(monkeypatch):
    _stub(monkeypatch, "someone")
    assert not issue_state.eligibility("1")[0]
    _stub(monkeypatch, "someone", thumbs=["another-person"])
    assert not issue_state.eligibility("1")[0]
    _stub(monkeypatch, "someone", thumbs=["another-person", "8W9aG"])
    assert issue_state.eligibility("1") == (True, "opened by someone, thumbs up from 8W9aG")


def test_an_edit_by_someone_else_after_the_thumbs_up_needs_a_new_approval(monkeypatch):
    before, after = "2026-11-09T00:00:00Z", "2026-11-11T00:00:00Z"
    _stub(monkeypatch, "someone", thumbs=["8W9aG"], edits=[(before, "someone")])
    assert issue_state.eligibility("1")[0]
    _stub(monkeypatch, "someone", thumbs=["8W9aG"], edits=[(after, "8W9aG")])
    assert issue_state.eligibility("1")[0]
    _stub(monkeypatch, "someone", thumbs=["8W9aG"], edits=[(before, "8W9aG"), (after, "someone")])
    ok, why = issue_state.eligibility("1")
    assert not ok and "edited by someone after" in why


def test_titles_are_read_from_the_configured_workflows_only():
    # Each listed workflow exists and names its titles in TITLE: lines. Others are not read.
    # A project may list none.
    assert all(w.exists() for w in issue_state.AUTOMATIC_WORKFLOWS)

    def titles(path: Path) -> set[str]:
        lines = (line.strip() for line in path.read_text().splitlines())
        return {line.removeprefix("TITLE:").strip() for line in lines if line.startswith("TITLE:")}

    listed = set().union(*(titles(w) for w in issue_state.AUTOMATIC_WORKFLOWS))
    assert issue_state.automatic_titles() == listed
    others = set(issue_state.WORKFLOWS.glob("*.yml")) - set(issue_state.AUTOMATIC_WORKFLOWS)
    assert not issue_state.automatic_titles() & set().union(*(titles(w) for w in others))


def test_in_progress_is_refused_for_an_ineligible_issue(monkeypatch):
    _stub(monkeypatch, "someone")
    monkeypatch.setattr("sys.argv", ["issue_state.py", "7", "In Progress"])
    with pytest.raises(SystemExit, match="Refused"):
        issue_state.main()


def test_proposed_issues_wait_for_triage(monkeypatch):
    _stub(monkeypatch, "8W9aG", labels=["proposed", "area: pipeline"])
    allowed, reason = issue_state.eligibility("1")
    assert not allowed and "triaged" in reason


def test_release_moves_only_closed_issues(monkeypatch, capsys):
    monkeypatch.setattr(
        issue_state, "milestone_issues", lambda tag: [("1", "CLOSED"), ("2", "OPEN")]
    )
    moved = []
    monkeypatch.setattr(issue_state, "set_state", lambda n, s: moved.append((n, s)) or f"#{n}: {s}")
    assert issue_state.release("v1")
    assert moved == [("1", "Released")]
    assert "#2: still open" in capsys.readouterr().out
    assert issue_state.release("v1", dry_run=True) and len(moved) == 1


def test_release_reports_a_failure(monkeypatch):
    monkeypatch.setattr(issue_state, "milestone_issues", lambda tag: [("1", "CLOSED")])

    def fail(n, s):
        raise RuntimeError("no such state")

    monkeypatch.setattr(issue_state, "set_state", fail)
    assert not issue_state.release("v1")


def test_only_the_maintainers_issues_or_approved_ones_may_carry_the_muse_label(monkeypatch):
    _stub(monkeypatch, "8W9aG")
    assert issue_state.muse_eligibility("1") == (True, "opened by 8W9aG")
    for bot in ("dependabot[bot]", "github-actions[bot]"):  # eligible for work, not for Muse
        _stub(monkeypatch, bot, title="Nightly reproduction failed")
        assert not issue_state.muse_eligibility("1")[0]
    _stub(monkeypatch, "someone", thumbs=["8W9aG"])
    assert issue_state.muse_eligibility("1")[0]
    after = "2026-11-11T00:00:00Z"
    _stub(monkeypatch, "someone", thumbs=["8W9aG"], edits=[(after, "someone")])
    assert not issue_state.muse_eligibility("1")[0]


def test_the_muse_check_exits_1_for_an_issue_that_may_not_have_the_label(monkeypatch, capsys):
    _stub(monkeypatch, "someone")
    monkeypatch.setattr(issue_state.sys, "argv", ["issue_state.py", "--muse-check", "#7"])
    with pytest.raises(SystemExit) as stop:
        issue_state.main()
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "#7: NOT eligible (opened by someone, with no thumbs up from 8W9aG)" in out


def test_the_muse_label_workflow_runs_the_check_on_labelled_issues():
    text = (Path(__file__).parents[1] / ".github/workflows/muse-label.yml").read_text()
    assert '--muse-check "$NUMBER"' in text and "--remove-label muse" in text
    assert "contains(github.event.issue.labels.*.name, 'muse')" in text


@pytest.fixture
def agents(tmp_path, monkeypatch):
    """Two agents' clones of one bare remote, which holds the claims (#6725)."""
    remote = tmp_path / "remote.git"
    claims.git(["init", "--quiet", "--bare", str(remote)])
    clones = []
    for name in ("a", "b"):
        clone = tmp_path / name
        claims.git(["clone", "--quiet", str(remote), str(clone)])
        for key, value in (("user.name", name), ("user.email", f"{name}@example.com")):
            claims.git(["config", key, value], str(clone))
        clones.append(str(clone))
    monkeypatch.delenv(claims.AGENT_ENV, raising=False)
    return clones


def test_only_one_of_two_agents_wins_a_claim(agents):
    a, b = agents
    won, branch = claims.claim("issue-7", cwd=a)
    assert won and branch == "claim/issue-7"
    won, holder = claims.claim("issue-7", cwd=b)
    assert not won and holder.startswith(f"Claim issue-7 by {claims.agent_id(a)} at ")
    # The winner can't claim it twice either: the claim is the branch, not the agent.
    assert not claims.claim("issue-7", cwd=a)[0]
    assert claims.claim_holder("issue-8", cwd=b) is None


def test_each_reply_is_its_own_claim_and_unclaim_drops_them_all(agents):
    a, b = agents
    assert claims.claim(claims.reply_key("7", None), cwd=a)[0]
    reply = claims.reply_key("7", "20261125T080102Z")
    assert reply == "issue-7-reply-20261125T080102Z"
    assert claims.claim(reply, cwd=b)[0]
    assert not claims.claim(reply, cwd=a)[0]
    assert claims.claim("issue-70", cwd=a)[0]  # another issue, kept by unclaim
    assert sorted(claims.unclaim("7", cwd=a)) == [
        "claim/issue-7",
        "claim/issue-7-reply-20261125T080102Z",
    ]
    assert claims.unclaim("7", cwd=a) == []
    assert claims.claim_holder("issue-70", cwd=a) is not None


def test_a_push_that_fails_for_another_reason_raises(agents, tmp_path):
    with pytest.raises(RuntimeError, match="could not push claim/issue-7"):
        claims.claim("issue-7", remote=str(tmp_path / "missing.git"), cwd=agents[0])


def test_agent_ids_name_the_checkout_unless_set(agents, monkeypatch):
    a, b = agents
    assert claims.agent_id(a) != claims.agent_id(b)
    assert claims.agent_id(a) == claims.agent_id(a)
    assert claims.agent_id(a).startswith("agent-") and len(claims.agent_id(a)) == 14
    monkeypatch.setenv(claims.AGENT_ENV, "agent-laptop")
    assert claims.agent_id(a) == "agent-laptop"


def test_a_reply_time_must_be_letters_and_digits():
    with pytest.raises(ValueError, match="letters and digits"):
        claims.reply_key("7", "../main")


def _claims(monkeypatch, won=True, eligible=True):
    keys, states = [], []
    monkeypatch.setenv("LINEAR_API_KEY", "key")

    def claim(key):
        keys.append(key)
        return (True, f"claim/{key}") if won else (False, "Claim by agent-other")

    monkeypatch.setattr(issue_state, "claim", claim)
    monkeypatch.setattr(issue_state, "issue_comments", lambda repo, n: [])
    monkeypatch.setattr(issue_state, "take_over", lambda *a, **k: (False, "Claim by agent-other"))
    monkeypatch.setattr(issue_state, "pr_activity", lambda repo, n, login: [])
    monkeypatch.setattr(issue_state, "eligibility", lambda n: (eligible, "why"))
    monkeypatch.setattr(issue_state, "closing_prs", lambda repo, n: [])
    monkeypatch.setattr(issue_state, "gh_api", lambda path: {"state": "open"})
    monkeypatch.setattr(issue_state, "agent_id", lambda cwd=None: "agent-me")
    monkeypatch.setattr(issue_state, "set_state", lambda n, s: states.append((n, s)) or s)
    return keys, states


@pytest.mark.parametrize(
    ("argv", "key"),
    [(["--claim", "7"], "issue-7"), (["--claim", "#7", "--reply", "20261125T080102Z"],
      "issue-7-reply-20261125T080102Z")],
)  # fmt: skip
def test_a_won_claim_sets_in_progress(monkeypatch, argv, key):
    keys, states = _claims(monkeypatch)
    monkeypatch.setattr("sys.argv", ["issue_state.py", *argv])
    with pytest.raises(SystemExit) as exit_:
        issue_state.main()
    assert exit_.value.code == 0 and keys == [key] and states == [("7", "In Progress")]


def test_a_lost_claim_exits_3_and_sets_no_state(monkeypatch, capsys):
    keys, states = _claims(monkeypatch, won=False)
    assert issue_state.claim_issue("7") == claims.CLAIMED == 3
    assert (
        states == []
        and "claimed by another agent (Claim by agent-other)" in capsys.readouterr().out
    )


def test_an_ineligible_issue_is_never_claimed(monkeypatch):
    keys, states = _claims(monkeypatch, eligible=False)
    assert issue_state.claim_issue("7") == 1 and keys == [] and states == []


def test_claim_release_exits_with_the_claims_code(monkeypatch):
    tags = []
    monkeypatch.setattr(issue_state, "claim_release", lambda tag: tags.append(tag) or 3)
    monkeypatch.setattr("sys.argv", ["issue_state.py", "--claim-release", "v0.5.0"])
    with pytest.raises(SystemExit) as exit_:
        issue_state.main()
    assert exit_.value.code == 3 and tags == ["v0.5.0"]


@pytest.mark.parametrize(("flag", "name"), [("--name-release", "name_release"),
                                            ("--finish-release", "finish_release")])  # fmt: skip
def test_the_release_issue_flags_pass_the_tag_and_version(monkeypatch, flag, name):
    calls = []
    monkeypatch.setattr(issue_state, name, lambda tag, version: calls.append((tag, version)) or 1)
    monkeypatch.setattr("sys.argv", ["issue_state.py", flag, "v0.5.0", "0.5.1"])
    with pytest.raises(SystemExit) as exit_:
        issue_state.main()
    assert exit_.value.code == 1 and calls == [("v0.5.0", "0.5.1")]


def test_whoami_and_unclaim_print(monkeypatch, capsys):
    monkeypatch.setattr(issue_state, "agent_id", lambda cwd=None: "agent-me")
    monkeypatch.setattr(issue_state, "unclaim", lambda n: [])
    for argv in (["--whoami"], ["--unclaim", "7"]):
        monkeypatch.setattr("sys.argv", ["issue_state.py", *argv])
        issue_state.main()
    assert capsys.readouterr().out == "agent-me\n#7: no claim branch\n"


def test_a_claim_with_no_linear_key_holds_and_sets_no_state(monkeypatch, capsys):
    keys, states = _claims(monkeypatch)
    monkeypatch.delenv("LINEAR_API_KEY")
    assert issue_state.claim_issue("7") == 0 and keys == ["issue-7"] and states == []
    assert "no LINEAR_API_KEY" in capsys.readouterr().out


def test_own_claims_are_the_issues_this_agent_claimed(agents):  # #7221
    a, b = agents
    assert claims.own_claims(cwd=a) == []
    for key in ("issue-12", "issue-3", claims.reply_key("4", "20261128T000000Z")):
        assert claims.claim(key, cwd=a)[0]
    assert claims.claim("issue-5", cwd=b)[0]
    assert claims.own_claims(cwd=a) == [3, 12]  # not the reply claim, nor b's claim
    assert claims.own_claims(cwd=b) == [5]


def test_a_newer_reply_claim_by_another_agent_takes_the_issue(agents):  # #8783
    a, b = agents
    for key in ("issue-7", "issue-8"):
        assert claims.claim(key, cwd=a)[0]
    assert claims.claim(claims.reply_key("7", "20261203T114116Z"), cwd=b)[0]
    assert claims.claim(claims.reply_key("8", "20261203T114116Z"), cwd=a)[0]
    assert claims.own_claims(cwd=a) == [8]  # b resumed 7; a's own resume keeps 8
    assert claims.own_claims(cwd=b) == []  # a reply claim alone is not a claim on the issue
    assert claims.claim(claims.reply_key("9", "20261203T000000Z"), cwd=b)[0]
    assert claims.claim("issue-9", cwd=a)[0]
    assert claims.own_claims(cwd=a) == [8, 9]  # a's claim is newer than b's old resume


def test_the_agent_id_is_stored_and_survives_a_new_host_name(agents, monkeypatch):  # #7221
    a, _ = agents
    first = claims.agent_id(a)
    stored = Path(claims.git(["rev-parse", "--absolute-git-dir"], a).stdout.strip())
    assert (stored / claims.ID_FILE).read_text(encoding="utf-8").strip() == first
    monkeypatch.setattr(claims.socket, "gethostname", lambda: "another-host")
    assert claims.agent_id(a) == first
    monkeypatch.setenv(claims.AGENT_ENV, "agent-named")
    assert claims.agent_id(a) == "agent-named"


@pytest.mark.parametrize("posted", [True, False])
def test_claiming_a_lapsed_issue_takes_it_over_and_links_the_last_update(
    monkeypatch, capsys, posted
):  # #9630
    _, states = _claims(monkeypatch, won=False)
    thread = [{"author": {"login": issue_state.MAINTAINER}, "url": f"https://x/{n}",
               "body": "**Progress** (agent agent-old): half done"} for n in (1, 2)]  # fmt: skip
    thread = thread if posted else []
    taken = []
    monkeypatch.setattr(issue_state, "issue_comments", lambda repo, n: thread)
    monkeypatch.setattr(issue_state, "pr_activity", lambda repo, n, login: [f"T{n}"])
    monkeypatch.setattr(
        issue_state, "take_over", lambda *a, **k: taken.append((a, k)) or (True, "claim/issue-7")
    )
    assert issue_state.claim_issue("7") == 0 and states == [("7", "In Progress")]
    # The pull requests that name the issue count as progress too (#12477).
    assert taken == [(("7", "issue-7", thread, issue_state.MAINTAINER), {"activity": ["T7"]})]
    out = capsys.readouterr().out
    assert ("last progress update: https://x/2\n" in out) is posted
    assert ("last progress update: none was posted\n" in out) is not posted
    assert "once per hour, starting with **Progress** (agent agent-me)" in out
    assert "lapses after 24 hours" in out


def test_closed_issues_are_refused_with_their_closing_prs(monkeypatch, capsys):  # #13265
    _stub(monkeypatch, "8W9aG", state="closed", closers=[13251])
    assert issue_state.eligibility("13200") == (False, "closed by #13251")
    monkeypatch.setattr("sys.argv", ["issue_state.py", "--check", "13200"])
    with pytest.raises(SystemExit) as exit_:
        issue_state.main()
    assert exit_.value.code == 1
    assert "#13200: NOT eligible (closed by #13251)" in capsys.readouterr().out

    _stub(monkeypatch, "8W9aG", state="closed", closers=[])
    assert issue_state.eligibility("13200") == (False, "closed")


@pytest.mark.parametrize(
    ("state", "closers", "reason"),
    [
        ("closed", [13251], "closed by #13251"),
        ("closed", [], "closed"),
        ("open", [7447, 7450], "open, but merged #7447, #7450 closes it"),
    ],
)
def test_claim_refuses_a_done_issue_with_exit_3_and_no_state(
    monkeypatch, capsys, state, closers, reason
):  # #13265, #7458
    keys, states = [], []
    monkeypatch.setenv("LINEAR_API_KEY", "key")
    _stub(monkeypatch, "8W9aG", state=state, closers=closers)
    monkeypatch.setattr(
        issue_state, "claim", lambda key: keys.append(key) or (True, f"claim/{key}")
    )
    monkeypatch.setattr(issue_state, "set_state", lambda n, s: states.append((n, s)) or s)
    monkeypatch.setattr("sys.argv", ["issue_state.py", "--claim", "13200"])
    with pytest.raises(SystemExit) as exit_:
        issue_state.main()
    assert exit_.value.code == claims.CLAIMED == 3 and keys == [] and states == []
    assert f"#13200: done already ({reason}" in capsys.readouterr().out


def test_an_open_issue_with_no_merged_closer_is_claimed(monkeypatch):  # #7458
    keys, states = [], []
    monkeypatch.setenv("LINEAR_API_KEY", "key")
    _stub(monkeypatch, "8W9aG", state="open", closers=[])
    assert issue_github.closed_by("open", []) is None
    monkeypatch.setattr(issue_state, "claim", lambda key: keys.append(key) or (True, "c"))
    monkeypatch.setattr(issue_state, "agent_id", lambda cwd=None: "agent-me")
    monkeypatch.setattr(issue_state, "set_state", lambda n, s: states.append((n, s)) or s)
    assert issue_state.claim_issue("7") == 0
    assert keys == ["issue-7"] and states == [("7", "In Progress")]


def test_closing_prs_and_issue_edits_parse_graphql(monkeypatch):  # #13265
    import json
    from types import SimpleNamespace

    payloads = [
        {
            "data": {
                "repository": {
                    "issue": {
                        "closedByPullRequestsReferences": {
                            "nodes": [
                                {"number": 13251, "merged": True},
                                {"number": 13263, "merged": False},
                            ]
                        },
                        "timelineItems": {
                            "nodes": [
                                {"closer": None},
                                {"closer": {"__typename": "Commit"}},
                                {"closer": {"__typename": "PullRequest", "number": 13250}},
                            ]
                        },
                    }
                }
            }
        },
        {
            "data": {
                "repository": {
                    "issue": {
                        "userContentEdits": {
                            "nodes": [
                                {"editedAt": "2026-11-11T00:00:00Z", "editor": {"login": "a"}}
                            ]
                        },
                        "timelineItems": {
                            "nodes": [{"createdAt": "2026-11-10T00:00:00Z", "actor": None}]
                        },
                    }
                }
            }
        },
    ]
    responses = iter(payloads)
    monkeypatch.setattr(
        issue_github.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(stdout=json.dumps(next(responses))),
    )
    assert issue_github.closing_prs("owner/repo", "13200") == [13250, 13251]
    assert issue_state.edits("13200") == [
        ("2026-11-10T00:00:00Z", ""),
        ("2026-11-11T00:00:00Z", "a"),
    ]
