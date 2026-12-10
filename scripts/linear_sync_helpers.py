"""Planning data structures, rules, and GraphQL queries for ``linear_sync.py``."""

from __future__ import annotations

from dataclasses import dataclass, field

PRIORITY_LABEL = "priority: "
# Linear's priority numbers. 0 means no priority.
PRIORITIES = {1: "Urgent", 2: "High", 3: "Medium", 4: "Low"}
Blockers = dict[str, set[str]]  # blocked issue's URL -> its blockers' URLs

LINEAR_ISSUES = """query($after: String) { issues(first: 100, after: $after) {
  pageInfo { hasNextPage endCursor }
  nodes { id priority project { name } attachments { nodes { url sourceType } } } } }"""

RELEASED_ISSUES = """query($k: String!, $s: String!, $after: String) { issues(first: 100,
  after: $after, filter: {team: {key: {eq: $k}}, state: {name: {eq: $s}}}) {
  pageInfo { hasNextPage endCursor }
  nodes { id identifier attachments { nodes { url sourceType } } } } }"""

ROADMAP = """query($owner: String!, $number: Int!, $after: String) { user(login: $owner) {
  projectV2(number: $number) { id fields(first: 50) { nodes {
    ... on ProjectV2SingleSelectField { id name options { id name } } } }
  items(first: 100, after: $after) { pageInfo { hasNextPage endCursor } nodes { id
    content { ... on Issue { url } }
    fieldValues(first: 20) { nodes { ... on ProjectV2ItemFieldSingleSelectValue {
      name field { ... on ProjectV2SingleSelectField { name } } } } } } } } } }"""

UPDATE_ISSUE = """mutation($id: String!, $i: IssueUpdateInput!) {
  issueUpdate(id: $id, input: $i) { success } }"""

SET_FIELD = """mutation($p: ID!, $i: ID!, $f: ID!, $o: String!) { updateProjectV2ItemFieldValue(
  input: {projectId: $p, itemId: $i, fieldId: $f, value: {singleSelectOptionId: $o}}) {
  clientMutationId } }"""

ADD_ITEM = """mutation($p: ID!, $c: ID!) {
  addProjectV2ItemById(input: {projectId: $p, contentId: $c}) { item { id } } }"""

LINEAR_RELATIONS = """query($after: String) { issues(first: 100, after: $after) {
  pageInfo { hasNextPage endCursor }
  nodes { id attachments { nodes { url sourceType } }
    relations { nodes { type relatedIssue { id } } } } } }"""

GITHUB_DEPENDENCIES = """query($after: String, $owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) { issues(first: 100, after: $after) {
  pageInfo { hasNextPage endCursor }
  nodes { id url blockedBy(first: 50) { nodes { url } } } } } }"""

RELATE = """mutation($a: String!, $b: String!) { issueRelationCreate(
  input: {issueId: $a, relatedIssueId: $b, type: blocks}) { success } }"""

ADD_BLOCKED_BY = """mutation($i: ID!, $b: ID!) {
  addBlockedBy(input: {issueId: $i, blockingIssueId: $b}) { clientMutationId } }"""

REMOVE_BLOCKED_BY = """mutation($i: ID!, $b: ID!) {
  removeBlockedBy(input: {issueId: $i, blockingIssueId: $b}) { clientMutationId } }"""


@dataclass
class Linked:
    """One issue as Linear and GitHub each see it."""

    url: str
    linear_id: str
    linear_priority: int
    linear_project: str | None
    gh_labels: list[str]
    roadmap_item: str | None = None
    roadmap_priority: str | None = None
    roadmap_workstream: str | None = None


@dataclass
class Actions:
    """The changes that make one issue the same in both places."""

    linear_priority: int | None = None
    linear_project: str | None = None
    add_labels: list[str] = field(default_factory=list)
    remove_labels: list[str] = field(default_factory=list)
    add_to_roadmap: bool = False
    roadmap_priority: str | None = None
    roadmap_workstream: str | None = None

    def empty(self) -> bool:
        """Return True when the issue needs no change.

        Returns:
            True if no field differs from the default empty ``Actions``.
        """
        return self == Actions()


def label_priority(labels: list[str]) -> int:
    """Return the Linear priority that the issue's `priority:` label names, or 0.

    Args:
        labels: GitHub label names on one issue.

    Returns:
        Linear priority integer (1 to 4), or 0 when absent or unknown.
    """
    by_name = {v.lower(): k for k, v in PRIORITIES.items()}
    for lab in labels:
        if lab.startswith(PRIORITY_LABEL):
            return by_name.get(lab[len(PRIORITY_LABEL) :].strip().lower(), 0)
    return 0


def plan(issue: Linked, workstreams: set[str]) -> Actions:
    """Decide the changes for one issue. Linear wins when both sides have a value.

    Args:
        issue: Linked issue state from Linear, GitHub and the Roadmap.
        workstreams: Valid Workstream option names on the Roadmap project.

    Returns:
        Planned sync changes for ``issue``.
    """
    act = Actions()
    priority = issue.linear_priority or label_priority(issue.gh_labels)
    if priority and not issue.linear_priority:
        act.linear_priority = priority
    project = issue.linear_project or issue.roadmap_workstream
    if project and not issue.linear_project:
        act.linear_project = project
    if priority:
        want = PRIORITY_LABEL + PRIORITIES[priority].lower()
        stale = [lab for lab in issue.gh_labels if lab.startswith(PRIORITY_LABEL) and lab != want]
        act.remove_labels = stale
        if want not in issue.gh_labels:
            act.add_labels = [want]
    act.add_to_roadmap = issue.roadmap_item is None
    if priority and issue.roadmap_priority != PRIORITIES[priority]:
        act.roadmap_priority = PRIORITIES[priority]
    if project in workstreams and issue.roadmap_workstream != project:
        act.roadmap_workstream = project
    return act


def released_early(milestone: str | None, published: set[str]) -> bool:
    """Return True when an issue in Released has no milestone that is a published release.

    Args:
        milestone: GitHub milestone title on the issue, or None.
        published: Tag names of published GitHub releases.

    Returns:
        True when ``milestone`` is not in ``published``.
    """
    return milestone not in published


def plan_relations(linear_side: Blockers, github_side: Blockers) -> list[tuple[str, str, str]]:
    """The changes, each (action, blocked URL, blocker URL), that make both sides the same.

    Linear wins for an issue it names blockers for. For any other issue, GitHub's blockers
    are copied to Linear.

    Args:
        linear_side: Blocker issue URLs keyed by blocked issue URL from Linear.
        github_side: Blocker issue URLs keyed by blocked issue URL from GitHub.

    Returns:
        Sorted list of ``(action, blocked_url, blocker_url)`` tuples.
    """
    changes = []
    for blocked in sorted(linear_side.keys() | github_side.keys()):
        want, have = linear_side.get(blocked, set()), github_side.get(blocked, set())
        if want:
            changes += [("github_add", blocked, b) for b in sorted(want - have)]
            changes += [("github_remove", blocked, b) for b in sorted(have - want)]
        else:
            changes += [("linear_add", blocked, b) for b in sorted(have)]
    return changes
