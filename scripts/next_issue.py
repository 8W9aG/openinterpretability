"""Pick the next issue to work: from the next release, or pulled into it when it has none.

The next release is the oldest open milestone. Its open issues are candidates when
nobody has started them (Linear state Todo or Backlog) and an agent may work on them
(``issue_state.py --check``). When there are none, every open issue without a milestone
is a candidate instead. The exception is `area: models`: no new model until every
configured model reaches its coverage target. Candidates rank by priority, then by the workstream
that the release has served least, then oldest first.

An issue labelled ``muse`` is for Muse (``docs/muse.md``), not for this loop. It is never a
candidate, never answered, and never listed as unprioritised.

An issue with a claim branch is never a candidate, whoever holds it (``claims.unclaimed``).
Linear can mark an issue Done while it is open on GitHub, after a ``Part of`` PR (#8617).

A candidate, or this agent's started issue (#8222), waits while an open issue blocks it.
The relation is GitHub's "blocked by", which ``linear_sync.py`` syncs with Linear (#3842).

An answered issue comes before all of them, and this agent's own stalled issues come next
(#7221). Those are the issues that this agent's claims name (``claims.own_claims``), that are
In Progress, and that no open pull request names. An issue with more than one PR stays In
Progress after its first PR merges, and its claim keeps every other agent away. The claim
branch exists already, so a resume needs no claim.

An answered issue is a started issue (In Progress or In Review). An agent asked the
maintainer something and stopped there, and the maintainer has replied since. Agents and the
maintainer comment from one account. So an agent's comment is one that starts with an
agent's marker (:data:`AGENT_MARKS`), and any other comment is the maintainer's. An issue is
answered when its newest comment is the maintainer's and an agent's comment comes before it.

    python3 scripts/next_issue.py            # print the pick and the runners-up
    python3 scripts/next_issue.py --pull     # also add a pulled issue to the milestone
    python3 scripts/next_issue.py --pull 3612  # pull that candidate instead of the pick
    python3 scripts/next_issue.py --json     # machine-readable
    python3 scripts/next_issue.py --unprioritised         # open issues with no priority
    python3 scripts/next_issue.py --prioritise 3525 high  # set the label and Linear's

Needs `gh` and LINEAR_API_KEY. The `work-an-issue` skill takes over from the pick.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import issue_state  # noqa: E402
from claims import own_claims, unclaimed  # noqa: E402
from issue_blockers import unblocked  # noqa: E402
from issue_resume import open_pr_mentions, own_stalled, view_issue  # noqa: E402

PRIORITIES = {"urgent": 1, "high": 2, "medium": 3, "low": 4}  # Linear's numbering
NO_PRIORITY = 5
STARTED = ("In Progress", "In Review")
HELD_AREAS = ("area: models",)  # not pulled into a release (see the docstring)
RUNNERS_UP = 4
# How every agent comment starts. Most start with a bold marker, such as **Plan** or
# **Question**. The others are the merge line of the next-issue skill, the fallback line of
# issue_state.py, and the line that the Linear sync posts.
QUESTION = "**Question**"  # how an agent's question to the maintainer starts
AGENT_MARKS = ("**", "Merged in #", "Working on this.", "<!-- linear-linkback")


def gh_json(*args: str):
    """Run ``gh`` with ``args`` and parse its JSON output."""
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
    """Open issues in ``milestone``, or with no milestone when it is None."""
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


def labels(issue: dict) -> list[str]:
    """The issue's label names."""
    return [label["name"] for label in issue.get("labels") or []]


def priority(issue: dict, linear: dict) -> int:
    """Linear's priority (1 urgent … 4 low), or the `priority:` label when Linear has none."""
    if linear.get("priority"):
        return linear["priority"]
    named = [
        PRIORITIES[n.split(": ", 1)[1]]
        for n in labels(issue)
        if n.startswith("priority: ") and n.split(": ", 1)[1] in PRIORITIES
    ]
    return min(named, default=NO_PRIORITY)


def area(issue: dict) -> str:
    """The issue's first `area:` label, or "none"."""
    return next((n for n in labels(issue) if n.startswith("area: ")), "none")


def rank(candidates: list[dict], states: dict, served: Counter) -> list[dict]:
    """Candidates by priority, then by how little their area has been served, then age.

    The order is greedy. Each issue placed counts against its area for the ones after it.
    So a run of picks spreads across workstreams, and no one area is drained first.
    """
    served, left, ordered = Counter(served), list(candidates), []

    def key(issue: dict):
        linear = states.get(str(issue["number"]), {})
        return (priority(issue, linear), served[area(issue)], issue["createdAt"])

    while left:
        best = min(left, key=key)
        ordered.append(best)
        left.remove(best)
        served[area(best)] += 1
    return ordered


def is_agent(body: str) -> bool:
    """Whether a comment is an agent's: it starts with one of :data:`AGENT_MARKS`."""
    return body.lstrip().startswith(AGENT_MARKS)


def own(comments: list[dict]) -> list[dict]:
    """The comments the maintainer's login wrote, agents' and the maintainer's own.

    Anyone can comment on a public issue, so no one else's comment can answer a question
    or hold an issue back. Agents post as the maintainer's login, so both kinds stay.
    """
    return [c for c in comments if (c.get("author") or {}).get("login") == issue_state.MAINTAINER]


def waiting_answer(comments: list[dict]) -> str | None:
    """The maintainer's reply that an agent hasn't acted on yet, else ``None``.

    Only the maintainer's login's comments count (:func:`own`). The reply is the newest of
    them, when it isn't an agent's and an agent's comment is before it.
    """
    comments = own(comments)
    if not comments or is_agent(comments[-1]["body"]):
        return None
    if not any(is_agent(c["body"]) for c in comments[:-1]):
        return None
    return comments[-1]["body"]


def asked(comments: list[dict]) -> bool:
    """Whether the newest of the maintainer's login's comments is a ``**Question**``."""
    comments = own(comments)
    return bool(comments) and comments[-1]["body"].lstrip().startswith(QUESTION)


def comments_of(number: str) -> list[dict]:
    """The issue's comments, oldest first."""
    view = gh_json("issue", "view", number, "--repo", issue_state.REPO, "--json", "comments")
    return view["comments"]


def answered(states: dict) -> list[dict]:
    """Started open issues with a reply that no agent has acted on, each with ``answer``."""
    out = []
    for number, linear in sorted(states.items()):
        if linear.get("state") not in STARTED:
            continue
        issue = gh_json("issue", "view", number, "--repo", issue_state.REPO, "--json",
                        "number,title,labels,createdAt,milestone,state,comments")  # fmt: skip
        comments = issue.pop("comments")
        reply = waiting_answer(comments) if issue["state"] == "OPEN" else None
        if reply is not None and not for_muse(issue):
            out.append(issue | {"answer": reply, "reply_at": reply_time(comments)})
    return out


def reply_time(comments: list[dict]) -> str:
    """The time of the newest of the maintainer's login's comments.

    The resume of an answered issue claims a branch named with this time (#6725). So each
    reply is resumed by one agent, and a later reply can be resumed again.

    Args:
        comments: The issue's comments, oldest first, with an answer as the newest.

    Returns:
        The time, for example ``20261124T194025Z``.
    """
    return re.sub(r"[-:]", "", own(comments)[-1]["createdAt"])


def claim_command(issue: dict) -> str:
    """The command that claims ``issue`` (#6725).

    Args:
        issue: A pick or a runner-up. An answered one has ``reply_at``, and one of this
            agent's own has ``own``.

    Returns:
        The ``issue_state.py --claim`` command, with ``--reply`` for an answered issue. An
        issue of this agent's own needs no claim, so it gets a note in place of a command.
    """
    if issue.get("own"):
        return "already yours: no claim needed"
    reply = f" --reply {issue['reply_at']}" if issue.get("reply_at") else ""
    return f"python3 scripts/issue_state.py --claim {issue['number']}{reply}"


def for_muse(issue: dict) -> bool:
    """Whether the issue is Muse's (label ``muse``), which this loop never takes or ranks.

    Args:
        issue: The issue, with its ``labels``.

    Returns:
        True when the issue has the label ``muse``.

    Examples:
        >>> for_muse({"labels": [{"name": "muse"}]}), for_muse({"labels": []})
        (True, False)
    """
    return issue_state.MUSE in labels(issue)


def unstarted(issues: list[dict], states: dict) -> list[dict]:
    """Issues whose Linear state isn't In Progress or In Review, not held back, not Muse's."""
    return [
        i
        for i in issues
        if states.get(str(i["number"]), {}).get("state") not in STARTED
        and issue_state.PROPOSED not in labels(i)
        and not for_muse(i)
    ]


BLOCKERS = """query($n: Int!, $owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
  issue(number: $n) { blockedBy(first: 50) { nodes { number state } } } } }"""


def open_blockers(number: str) -> list[int]:
    """The open issues that block issue ``number`` (GitHub's "blocked by")."""
    owner, name = issue_state.REPO.split("/")
    data = gh_json("api", "graphql", "-f", f"query={BLOCKERS}", "-F", f"n={number}",
                   "-f", f"owner={owner}", "-f", f"name={name}")  # fmt: skip
    nodes = data["data"]["repository"]["issue"]["blockedBy"]["nodes"]
    return [n["number"] for n in nodes if n["state"] == "OPEN"]


def pick(ranked: list[dict], blocked: dict | None = None) -> tuple[dict | None, list[dict]]:
    """The first eligible issue in ``ranked``, and up to RUNNERS_UP eligible ones after it.

    An issue that waits on the maintainer's answer (:func:`asked`) is skipped. So is one that
    an open issue blocks. ``blocked`` gets its number and its open blockers.
    """
    chosen: list[dict] = []
    for issue in ranked:
        number = str(issue["number"])
        if not issue_state.eligibility(number)[0] or asked(comments_of(number)):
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


def choose() -> dict:
    """Decide the next issue. Returns the milestone, whether it was pulled, the pick and others."""
    milestone = next_milestone()
    states = linear_states()
    in_release = unclaimed(open_issues(milestone)) if milestone else []
    released = gh_json("issue", "list", "--repo", issue_state.REPO, "--state", "all", "--limit",
                       "1000", "--json", "labels",
                       *(["--milestone", milestone] if milestone else []))  # fmt: skip
    served, blocked = Counter(area(i) for i in released), {}
    replied, rest = pick(rank(answered(states), states, served), blocked)
    if replied is not None:
        others = (rest + release_candidates(in_release, states, served, blocked))[:RUNNERS_UP]
        return {"milestone": milestone, "pulled": False, "resume": True, "pick": replied,
                "runners_up": others, "blocked": blocked}  # fmt: skip
    waits = lambda n: asked(comments_of(str(n)))  # noqa: E731
    mentions = open_pr_mentions(issue_state.REPO, issue_state.MAINTAINER)
    found = own_stalled(states, own_claims(), mentions, lambda n: view_issue(issue_state.REPO, n),
                        waits)  # fmt: skip
    mine = unblocked([i for i in found if not for_muse(i)], blocked, open_blockers)
    if mine:
        others = (mine[1:] + release_candidates(in_release, states, served, blocked))[:RUNNERS_UP]
        return {"milestone": milestone, "pulled": False, "resume": "own", "pick": mine[0],
                "runners_up": others, "blocked": blocked}  # fmt: skip
    best, others = pick(rank(unstarted(in_release, states), states, served), blocked)
    pulled = False
    if best is None:
        backlog = [i for i in unclaimed(open_issues(None)) if area(i) not in HELD_AREAS]
        best, others = pick(rank(unstarted(backlog, states), states, served), blocked)
        pulled = best is not None
    return {"milestone": milestone, "pulled": pulled, "resume": False, "pick": best,
            "runners_up": others, "blocked": blocked}  # fmt: skip


def unprioritised(issues: list[dict], states: dict) -> list[dict]:
    """Open issues that neither Linear nor a `priority:` label gives a priority.

    Muse's issues (:func:`for_muse`) are left out.
    """
    return [
        i
        for i in issues
        if priority(i, states.get(str(i["number"]), {})) == NO_PRIORITY and not for_muse(i)
    ]


def set_priority(number: str, level: str) -> str:
    """Give issue ``number`` the `priority: <level>` label and the same priority in Linear."""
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


def describe(issue: dict) -> str:
    """One line: number, title, area and priority label."""
    prio = next((n for n in labels(issue) if n.startswith("priority: ")), "no priority")
    return f"#{issue['number']} {issue['title']} ({area(issue)}, {prio})"


def pull_into(milestone: str, issue: dict) -> None:
    """Add ``issue`` to ``milestone`` and give it the release label."""
    version = milestone.lstrip("v")
    subprocess.run(["gh", "issue", "edit", str(issue["number"]), "--repo", issue_state.REPO,
                    "--milestone", milestone, "--add-label", f"release: {version}"],
                   check=True, capture_output=True)  # fmt: skip


def pull_choice(result: dict, args: list[str]) -> dict:
    """The issue that ``--pull`` adds: the candidate named after it, else the pick (#3612).

    Args:
        result: :func:`choose`'s result, with the pick and the runners-up.
        args: The command's arguments, with ``--pull`` among them.

    Returns:
        The issue to pull.
    """
    at = args.index("--pull")
    named = args[at + 1].lstrip("#") if at + 1 < len(args) else ""
    if not named.isdigit():
        return result["pick"]
    found = [i for i in (result["pick"], *result["runners_up"]) if i["number"] == int(named)]
    if not found:
        sys.exit(f"#{named} is not the pick or a runner-up printed above: pull one of those.")
    return found[0]


def main() -> None:
    """Print the next issue. With --pull, add a pulled issue to the milestone."""
    args = sys.argv[1:]
    if args[:1] == ["--prioritise"] and len(args) == 3 and args[2] in PRIORITIES:
        print(set_priority(args[1].lstrip("#"), args[2]))
        return
    if args[:1] == ["--unprioritised"]:
        for issue in unprioritised(open_issues_all(), linear_states()):
            print(describe(issue))
        return
    result = choose()
    if "--json" in sys.argv:
        print(json.dumps(result, indent=1))
        return
    if result["pick"] is None:
        sys.exit("No eligible issue, in the release or out of it.")
    where = f"pulled into {result['milestone']}" if result["pulled"] else result["milestone"]
    if result["resume"]:
        where = "resume your own" if result["resume"] == "own" else "answered: resume it"
    print(f"Next ({where}): {describe(result['pick'])}")
    if result["resume"] == "own":
        print("  It is In Progress with your claim and no open PR. Post a Deviation or a")
        print("  Plan for its next part, then go on with work-an-issue.")
    elif result["resume"]:
        print(f"  The maintainer's reply: {result['pick']['answer'][:300]}")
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
