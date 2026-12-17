"""Pick the next issue to work: from the next release, or pulled into it when it has none.

The next release is the oldest open milestone. Its open issues are candidates when
nobody has started them (Linear state Todo or Backlog) and an agent may work on them
(``issue_state.py --check``). When there are none, every open issue without a milestone
is a candidate instead. The exception is `area: models`: no new model until every
configured model reaches its coverage target. Candidates rank by priority, then by the workstream
that the release has served least, then oldest first.

An issue labelled ``muse`` is for Muse (``docs/muse.md``), not for this loop. It is never a
candidate, never answered, and never listed as unprioritised.

An issue waits while its newest comment is a ``**Question**``, or a ``**Waiting until
YYYY-MM-DD**`` with a later day (#13327). A candidate, or this agent's started issue (#8222),
also waits while an open issue blocks it.
The relation is GitHub's "blocked by", which ``linear_sync.py`` syncs with Linear (#3842).

An answered issue comes before all of them, and this agent's own stalled issues come next
(#7221). Those are the issues that this agent's claims name (``claims.own_claims``), that are
In Progress, and that no open pull request names. An issue with more than one PR stays In
Progress after its first PR merges, and its claim keeps every other agent away. The claim
branch exists already, so a resume needs no claim.

Then come the issues whose claim has lapsed: its agent posted no progress update for 24 hours
(``claim_expiry.py``, #9630). They must also be In Progress with no open pull request. Any
agent can claim one and continue from the last update. This agent's own lapsed claims are
among them, and need a new claim, so that two agents never resume one issue.

An answered issue is a started issue (In Progress or In Review). An agent asked the
maintainer something and stopped there, and the maintainer has replied since. Agents and the
maintainer comment from one account. So an agent's comment is one that starts with an
agent's marker (:data:`AGENT_MARKS`), and any other comment is the maintainer's. An issue is
answered when its newest comment is the maintainer's and an agent's comment comes before it.

    python3 scripts/next_issue.py            # print the pick and the runners-up
    python3 scripts/next_issue.py --pull     # also add a pulled issue to the milestone
    python3 scripts/next_issue.py --pull 3612  # pull that candidate instead of the pick
    python3 scripts/next_issue.py --json     # machine-readable
    python3 scripts/next_issue.py --unprioritised         # open issues with no priority;
                                                          # ineligible ones get low, unread
    python3 scripts/next_issue.py --prioritise 3525 high  # set the label and Linear's

Needs `gh` and LINEAR_API_KEY. The `work-an-issue` skill takes over from the pick.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import issue_state  # noqa: E402
from claim_expiry import LAPSE_HOURS, issue_comments, lapsed, pr_activity  # noqa: E402
from claims import issue_claims, newest_claim, own_claims  # noqa: E402
from issue_blockers import unblocked  # noqa: E402
from issue_resume import open_pr_mentions, own_stalled, stalled, view_issue  # noqa: E402
from next_issue_helpers import (  # noqa: E402, F401
    AGENT_MARKS,
    NO_PRIORITY,
    PRIORITIES,
    QUESTION,
    STARTED,
    area,
    asked,
    claim_command,
    describe,
    for_muse,
    holds,
    is_agent,
    labels,
    own,
    priority,
    pull_choice,
    rank,
    reply_time,
    unprioritised,
    unstarted,
    waiting,
    waiting_answer,
)
from release_claim import is_release_issue  # noqa: E402

HELD_AREAS = ("area: models",)  # not pulled into a release (see the docstring)
RUNNERS_UP = 4
RELEASE_LABEL_COLOR = "BFD4F2"  # matches the repository's release: <version> labels


def gh_json(*args: str):
    """Run ``gh`` with ``args`` and parse its JSON output.

    Args:
        *args: Command-line arguments to pass after ``gh``.
    """
    out = subprocess.run(["gh", *args], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def next_milestone() -> str | None:
    """The title of the oldest open milestone, which is the next release."""
    milestones = gh_json("api", f"repos/{issue_state.REPO}/milestones?state=open")
    return min((m["title"] for m in milestones), default=None)


def open_issues_all() -> list[dict]:
    """Every open issue, in a milestone or not."""
    fields = "number,title,labels,createdAt,milestone"
    return gh_json(
        "issue",
        "list",
        "--repo",
        issue_state.REPO,
        "--state",
        "open",
        "--limit",
        "1000",
        "--json",
        fields,
    )


def open_issues(milestone: str | None) -> list[dict]:
    """Open issues in ``milestone``, or with no milestone when it is None.

    Args:
        milestone: Title of the milestone to filter by, or None for unmilestoned issues.
    """
    fields = "number,title,labels,createdAt,milestone"
    args = [
        "issue",
        "list",
        "--repo",
        issue_state.REPO,
        "--state",
        "open",
        "--limit",
        "1000",
        "--json",
        fields,
    ]
    issues = gh_json(*args, *(["--milestone", milestone] if milestone else []))
    return issues if milestone else [i for i in issues if not i.get("milestone")]


def linear_states() -> dict[str, dict]:
    """``{GitHub issue number: {"state": name, "priority": 1-4 or 0}}`` for open Linear issues."""
    query = (
        "query($k: String!, $a: String) { issues(first: 250, after: $a, filter: "
        '{team: {key: {eq: $k}}, state: {type: {nin: ["completed", "canceled"]}}}) '
        "{ pageInfo { hasNextPage endCursor } nodes { priority state { name } "
        "attachments { nodes { url } } } } }"
    )
    out, after = {}, None
    while True:
        page = issue_state.linear(query, {"k": issue_state.TEAM_KEY, "a": after})["issues"]
        for node in page["nodes"]:
            for attachment in node["attachments"]["nodes"]:
                if f"github.com/{issue_state.REPO}/issues/" in attachment["url"]:
                    number = attachment["url"].rsplit("/", 1)[1]
                    out[number] = {"state": node["state"]["name"], "priority": node["priority"]}
        if not page["pageInfo"]["hasNextPage"]:
            return out
        after = page["pageInfo"]["endCursor"]


def comments_of(number: str) -> list[dict]:
    """The issue's comments, oldest first.

    Args:
        number: GitHub issue number as a string.
    """
    return issue_comments(issue_state.REPO, number)


def prs_of(number: str) -> list[str]:
    """The times at which the maintainer's pull requests for the issue made progress.

    Args:
        number: GitHub issue number as a string.
    """
    return pr_activity(issue_state.REPO, number, issue_state.MAINTAINER)


def lapsed_claims(states: dict) -> list[int]:
    """The In Progress issues whose claim has lapsed, oldest number first (#9630).

    A claim lapses when neither an update from its agent nor a pull request that names the
    issue came in the last ``LAPSE_HOURS`` (``claim_expiry``, #12477).

    Args:
        states: Linear state and priority metadata keyed by issue number string.

    Returns:
        The issue numbers.
    """
    out = []
    for number, held in issue_claims().items():
        if states.get(str(number), {}).get("state") != "In Progress":
            continue
        message, comments = newest_claim(held), comments_of(str(number))
        # A recent pull request for the issue also renews the claim (#12477). Ask GitHub for
        # them only when the comments alone say that the claim lapsed.
        if lapsed(message, comments, issue_state.MAINTAINER) and lapsed(
            message, comments, issue_state.MAINTAINER, activity=prs_of(str(number))
        ):
            out.append(number)
    return sorted(out)


def answered(states: dict) -> list[dict]:
    """Started open issues with a reply that no agent has acted on, each with ``answer``.

    A release issue is left out: only ``--claim-release`` gives a release to an agent (#9927).

    Args:
        states: Linear state and priority metadata keyed by issue number string.
    """
    out = []
    for number, linear in sorted(states.items()):
        if linear.get("state") not in STARTED:
            continue
        issue = gh_json("issue", "view", number, "--repo", issue_state.REPO, "--json",
                        "number,title,labels,createdAt,milestone,state,comments")  # fmt: skip
        comments = issue.pop("comments")
        reply = waiting_answer(comments) if issue["state"] == "OPEN" else None
        if reply is not None and not for_muse(issue) and not is_release_issue(issue):
            out.append(issue | {"answer": reply, "reply_at": reply_time(comments)})
    return out


BLOCKERS = """query($n: Int!, $owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
  issue(number: $n) { blockedBy(first: 50) { nodes { number state } } } } }"""


def open_blockers(number: str) -> list[int]:
    """The open issues that block issue ``number`` (GitHub's "blocked by").

    Args:
        number: GitHub issue number as a string.
    """
    owner, name = issue_state.REPO.split("/")
    data = gh_json("api", "graphql", "-f", f"query={BLOCKERS}", "-F", f"n={number}",
                   "-f", f"owner={owner}", "-f", f"name={name}")  # fmt: skip
    nodes = data["data"]["repository"]["issue"]["blockedBy"]["nodes"]
    return [n["number"] for n in nodes if n["state"] == "OPEN"]


def pick(ranked: list[dict], blocked: dict | None = None) -> tuple[dict | None, list[dict]]:
    """The first eligible issue in ``ranked``, and up to RUNNERS_UP eligible ones after it.

    An issue that waits on the maintainer's answer or on a day (:func:`holds`) is skipped.
    So is one that an open issue blocks. ``blocked`` gets its number and its open blockers.

    Args:
        ranked: Candidate issue mappings ordered from best to worst.
        blocked: Mapping to populate with open blocker numbers for skipped issues.
    """
    chosen: list[dict] = []
    for issue in ranked:
        number = str(issue["number"])
        if not issue_state.eligibility(number)[0] or holds(comments_of(number)):
            continue
        if by := open_blockers(number):
            if blocked is not None:
                blocked[number] = by
            continue
        chosen.append(issue)
        if len(chosen) > RUNNERS_UP:
            break
    return (chosen[0], chosen[1:]) if chosen else (None, [])


def release_candidates(issues: list[dict], states: dict, served: Counter, blocked: dict):
    """The release's eligible candidates, best first, as the runners-up of a resume.

    Args:
        issues: The release's open issues.
        states: Linear's state of each issue, by number.
        served: How many of the release's issues each area has.
        blocked: Gets each skipped issue's open blockers.

    Returns:
        The candidates, at most ``RUNNERS_UP + 1``.
    """
    top, rest = pick(rank(unstarted(issues, states), states, served), blocked)
    return ([top] if top else []) + rest


def resumable(states: dict, served: Counter, blocked: dict) -> tuple[str, list[dict]]:
    """This agent's own stalled issues (#7221), or else those whose claim has lapsed (#9630).

    Args:
        states: Linear's state of each issue, by number.
        served: How many of the release's issues each area has.
        blocked: Gets each skipped issue's open blockers.

    Returns:
        ``"own"`` or ``"lapsed"``, and the issues, best first. The list can be empty.
    """
    waits = lambda n: holds(comments_of(str(n)))  # noqa: E731
    view = lambda n: view_issue(issue_state.REPO, n)  # noqa: E731
    mentions = open_pr_mentions(issue_state.REPO, issue_state.MAINTAINER)
    free = lapsed_claims(states)
    held = [n for n in own_claims() if n not in free]
    found = own_stalled(states, held, mentions, view, waits)
    mine = unblocked([i for i in found if not for_muse(i)], blocked, open_blockers)
    if mine:
        return "own", mine
    left = [i for i in stalled(states, free, mentions, view, waits) if not for_muse(i)]
    best, rest = pick(rank(left, states, served), blocked)
    return "lapsed", ([best] if best else []) + rest


def choose() -> dict:
    """Decide the next issue. Returns the milestone, whether it was pulled, the pick and others."""
    milestone = next_milestone()
    states = linear_states()
    in_release = open_issues(milestone) if milestone else []
    released = gh_json(
        "issue",
        "list",
        "--repo",
        issue_state.REPO,
        "--state",
        "all",
        "--limit",
        "1000",
        "--json",
        "labels",
        *(["--milestone", milestone] if milestone else []),
    )
    served, blocked = Counter(area(i) for i in released), {}
    replied, rest = pick(rank(answered(states), states, served), blocked)
    if replied is not None:
        others = (rest + release_candidates(in_release, states, served, blocked))[:RUNNERS_UP]
        return {"milestone": milestone, "pulled": False, "resume": True, "pick": replied,
                "runners_up": others, "blocked": blocked}  # fmt: skip
    kind, found = resumable(states, served, blocked)
    if found:
        others = (found[1:] + release_candidates(in_release, states, served, blocked))[:RUNNERS_UP]
        return {"milestone": milestone, "pulled": False, "resume": kind, "pick": found[0],
                "runners_up": others, "blocked": blocked}  # fmt: skip
    best, others = pick(rank(unstarted(in_release, states), states, served), blocked)
    pulled = False
    if best is None:
        backlog = [i for i in open_issues(None) if area(i) not in HELD_AREAS]
        best, others = pick(rank(unstarted(backlog, states), states, served), blocked)
        pulled = best is not None
    return {"milestone": milestone, "pulled": pulled, "resume": False, "pick": best,
            "runners_up": others, "blocked": blocked}  # fmt: skip


def set_priority(number: str, level: str) -> str:
    """Give issue ``number`` the `priority: <level>` label and the same priority in Linear.

    Args:
        number: GitHub issue number as a string.
        level: Priority name from :data:`PRIORITIES`.
    """
    subprocess.run(
        [
            "gh",
            "issue",
            "edit",
            number,
            "--repo",
            issue_state.REPO,
            "--add-label",
            f"priority: {level}",
        ],
        check=True,
        capture_output=True,
    )
    url = f"https://github.com/{issue_state.REPO}/issues/{number}"
    query = "query($u: String!) { attachmentsForURL(url: $u) { nodes { issue { id } } } }"
    nodes = issue_state.linear(query, {"u": url})["attachmentsForURL"]["nodes"]
    if not nodes:
        return f"#{number}: priority: {level} (not in Linear yet; the hourly sync copies it)"
    mutation = (
        "mutation($id: String!, $p: Int!) { issueUpdate(id: $id, input: {priority: $p}) "
        "{ success } }"
    )
    issue_state.linear(mutation, {"id": nodes[0]["issue"]["id"], "p": PRIORITIES[level]})
    return f"#{number}: priority: {level}"


def pull_into(milestone: str, issue: dict) -> None:
    """Add ``issue`` to ``milestone`` and give it the release label.

    Creates the ``release: <version>`` label when it is missing (#13331).

    Args:
        milestone: Title of the target release milestone.
        issue: GitHub issue mapping to assign to the milestone.
    """
    version = milestone.lstrip("v")
    label = f"release: {version}"
    subprocess.run(["gh", "label", "create", label, "--repo", issue_state.REPO,
                    "--color", RELEASE_LABEL_COLOR, "--description",
                    f"Planned for release {version}", "--force"],
                   check=True, capture_output=True)  # fmt: skip
    subprocess.run(["gh", "issue", "edit", str(issue["number"]), "--repo", issue_state.REPO,
                    "--milestone", milestone, "--add-label", label],
                   check=True, capture_output=True)  # fmt: skip


def print_pick(result: dict) -> None:
    """Print the pick, where it comes from, and how to resume it when it is started.

    Args:
        result: :func:`choose`'s result, with a pick.
    """
    where = f"pulled into {result['milestone']}" if result["pulled"] else result["milestone"]
    if result["resume"]:
        where = {"own": "resume your own", "lapsed": "its claim lapsed: take it over"}.get(
            result["resume"], "answered: resume it"
        )
    print(f"Next ({where}): {describe(result['pick'])}")
    if result["resume"] == "own":
        print("  It is In Progress with your claim and no open PR. Post a Deviation or a")
        print("  Plan for its next part, then go on with work-an-issue.")
    elif result["resume"] == "lapsed":
        print(f"  Its agent posted no progress update for {LAPSE_HOURS} hours. Claim it, then")
        print("  continue from the last update, whose link the claim prints.")
    elif result["resume"]:
        print(f"  The maintainer's reply: {result['pick']['answer'][:300]}")


def unprioritised_lines(issues: list[dict]) -> list[str]:
    """One line for each issue with no priority, for ``--unprioritised``.

    Anyone can open an issue, and the issue session has broad rights. So the agent must not
    read the body of an issue that it may not work (#10191). The line of
    an ineligible issue (``issue_state.eligibility``) says so, and gives the command that sets
    its priority to ``low``. The line of an eligible issue is :func:`describe` only.

    Args:
        issues: The issues with no priority, from :func:`unprioritised`.

    Returns:
        The lines, in the order of ``issues``.
    """
    lines = []
    for issue in issues:
        if issue_state.eligibility(str(issue["number"]))[0]:
            lines.append(describe(issue))
        else:
            lines.append(
                f"{describe(issue)} INELIGIBLE: do not read it, give it low: "
                f"python3 scripts/next_issue.py --prioritise {issue['number']} low"
            )
    return lines


def main() -> None:
    """Print the next issue. With --pull, add a pulled issue to the milestone."""
    args = sys.argv[1:]
    if args[:1] == ["--prioritise"] and len(args) == 3 and args[2] in PRIORITIES:
        print(set_priority(args[1].lstrip("#"), args[2]))
        return
    if args[:1] == ["--unprioritised"]:
        for line in unprioritised_lines(unprioritised(open_issues_all(), linear_states())):
            print(line)
        return
    result = choose()
    if "--json" in sys.argv:
        print(json.dumps(result, indent=1))
        return
    if result["pick"] is None:
        sys.exit("No eligible issue, in the release or out of it.")
    print_pick(result)
    print(f"  Claim it: {claim_command(result['pick'])}")
    print("  Exit 3 means another agent has it: claim the next runner-up.")
    for issue in result["runners_up"]:
        print(f"  then: {describe(issue)}")
        print(f"    {claim_command(issue)}")
    for number, by in result.get("blocked", {}).items():
        print(f"  skipped #{number}: blocked by {', '.join(f'#{b}' for b in by)}")
    if result["pulled"] and "--pull" in args and result["milestone"]:
        chosen = pull_choice(result, args)
        pull_into(result["milestone"], chosen)
        print(f"Added #{chosen['number']} to {result['milestone']}.")
    elif result["pulled"]:
        print("Run again with --pull to add it to the release.")


if __name__ == "__main__":
    main()
