"""One experiment of ``explain --run`` in a headless Claude Code session (#5831).

With no LiteLLM model and ``claude`` on ``PATH`` (:func:`.explain_backend.backend`), each
draw of the run is done by one ``claude -p`` session. The loop still draws, by coverage
gain, and still measures the coverage in-process between sessions. The session gets the
draw's steps, with the proposer and reviewer as Claude Code subagents, and the session's
rules (:data:`.claude_sessions.SESSION_RULES`). It ends its reply with a ``RESULT:`` line,
which becomes the iteration's :class:`~openinterpretability.loops.experiment_loop.Result`. As
for any landing, it never waits for CI (#5826).

The claim and the scan run in this process before the session starts (#9218). They need
no LLM. A scan that stops on its unit (default-on or dead) is posted here, and no session
starts. So a unit that can't be audited costs no tokens, and the loop never runs it again.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.loops import experiment_loop as el
from openinterpretability.sessions.claude_sessions import Session, result_line, session_text

# Where a draw's record goes. A circuit draw writes to the second (#4488).
RECORD_FOLDERS = (f"{DEFAULT_WIKI_DIR}/experiments/", f"{DEFAULT_WIKI_DIR}/circuits/")
SUBAGENTS = "external/claude-code"  # the proposer and reviewer: the session's subagents


@dataclass(frozen=True)
class SessionRun:
    """The session that runs each draw, and the folder for its logs, results and ledgers."""

    session: Session
    log_dir: Path


def session_prompt(slug: str, kind: str, steps_text: str, done: int = 0) -> str:
    """What one session does: this draw's steps, landed without waiting for CI.

    Args:
        slug: The unit's slug.
        kind: The draw's kind, for example ``explore``.
        steps_text: The draw's steps (:func:`.draw_steps.render`).
        done: The number of steps that ran before the session: the claim and the scan.

    Returns:
        The prompt.

    Examples:
        >>> "RESULT: <slug>" in session_prompt("m/L1/N2-positive", "explore", "1. Claim")
        True
        >>> "claim's branch" in session_prompt("m/L1/N2-positive", "explore", "1. Ask", done=3)
        True
    """
    ran = (
        f"""- The first {done} steps of the draw ran before this session: its claim and its
  scan. Its PR is open, and you are on the claim's branch. Don't claim again.
"""
        if done
        else ""
    )
    # The claim and the scan ran in the loop (#9218), so the session must not claim again.
    return f"""Run exactly one experiment end to end and post it, then stop. You are in an
unattended run of `open-interpretability explain --run`: don't ask questions, and note any
call you make in the PR description.

- The draw is fixed: a {kind} draw on {slug}. Don't run `open-interpretability next`. Run
  these steps, in order:

{steps_text}

{ran}
- The proposer and the reviewer are Claude Code subagents: use the neuron-proposer,
  neuron-reviewer and explanation-judge subagents, as the steps say. Record the model IDs
  that they report.
- Post the result whatever the verdict. Then mark the PR ready and stop. Don't wait for CI
  and don't merge: auto-merge.yml merges it once CI passes (#5826).
- Finish on a clean working tree. End your reply with one line:
  RESULT: <slug> <verdict> <PR url> <merged|open>   (or RESULT: none <reason>)
"""


def session_iteration(options: el.Options, plan_next, claims) -> el.Result:
    """Draw as :func:`.experiment_loop.iteration` does, and run the draw in one session.

    Args:
        options: The loop's options, whose ``sessions`` says how to start a session.
        plan_next: Draws the next experiment.
        claims: What open PRs claim.

    Returns:
        The result that the session's ``RESULT:`` line gives.

    Raises:
        el.LoopError: The draw names no unit, ``claude`` failed, or the session ran nothing.
    """
    from openinterpretability.loops.draw_steps import render

    begun = datetime.now(UTC)  # the time between sessions, in the log (#7391)
    el.reset()
    with options.pending.applied():  # the open PRs' records count too (#5826)
        plan = el.draw(options, plan_next, claims)
    drawn = (datetime.now(UTC) - begun).total_seconds()
    slug = el.draw_slug(plan.choice)
    if slug is None:
        raise el.LoopError(
            f"the unit of a {plan.choice.kind} draw on {plan.choice.model} is unknown"
        )
    corpus = options.corpus or "corpus.jsonl"
    # None for each agent: the steps name the subagents that answer each prompt.
    steps = el.steps(plan, corpus, None, None, weekly_corpus=options.corpus is None)
    el.say(f"drew {plan.choice.kind} {slug} on {plan.choice.model} in {drawn:.0f} s")
    before, steps = split_at_scan(steps)
    if before and (stopped := scan_first(before, plan.choice.kind, slug)) is not None:
        return stopped
    el.say("a Claude Code session runs it")
    run = options.sessions
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")  # one per session, however quick
    run.log_dir.mkdir(parents=True, exist_ok=True)
    result, log = run.log_dir / f"{stamp}.json", run.log_dir / f"{stamp}.log"
    prompt = session_prompt(slug, plan.choice.kind, render(steps), len(before))
    started = datetime.now(UTC)
    code = run.session.run(prompt, Path.cwd(), result, log, run.log_dir / f"{stamp}.costs.jsonl")
    if code:
        raise el.LoopError(f"claude exited {code} (a usage limit?); see {log}")
    return _result(
        result_line(session_text(result)), log, options, slug, started, kind=plan.choice.kind
    )


def is_scan(step) -> bool:
    """Whether ``step`` runs the scan: an ``audit`` command that writes the evidence.

    Args:
        step: One step of the draw.

    Returns:
        True for the scan step.

    Examples:
        >>> from openinterpretability.loops.draw_review import Step
        >>> is_scan(Step("s", ["uv run open-interpretability audit --evidence-out e.json"]))
        True
        >>> is_scan(Step("s", ["uv run open-interpretability audit --evidence e.json"]))
        False
    """
    return any(
        tuple(args[:4]) == (*el.OPENINTERPRETABILITY, "audit") and "--evidence-out" in args
        for args in map(shlex.split, step.commands)
    )


def split_at_scan(steps: list) -> tuple[list, list]:
    """Split the draw's steps after its scan: the steps to the scan, and the rest.

    Args:
        steps: Every step of the draw, from the claim to the post.

    Returns:
        The claim and every step up to the scan, and the steps after it. A draw with no
        scan gives an empty first list and every step.

    Examples:
        >>> from openinterpretability.loops.draw_review import Step
        >>> scan = Step("s", ["uv run open-interpretability audit --evidence-out e.json"])
        >>> [len(part) for part in split_at_scan([Step("c"), scan, Step("p")])]
        [2, 1]
        >>> [len(part) for part in split_at_scan([Step("c"), Step("p")])]
        [0, 2]
    """
    for n, step in enumerate(steps):
        if is_scan(step):
            return steps[: n + 1], steps[n + 1 :]
    return [], steps


def scan_first(before: list, kind: str, slug: str) -> el.Result | None:
    """Run the claim and the scan in this process, and post a scan that stops (#9218).

    The scan needs no LLM. A unit that is default-on or dead stops it, and the audit
    writes the stop record. That record is the result: it is posted and landed as
    :func:`.experiment_loop.iteration` posts it, and no session starts. Any other failure
    closes the claim's PR, deletes its branch and goes up to the loop.

    Args:
        before: The claim, then every step up to the scan (:func:`split_at_scan`).
        kind: The draw's kind.
        slug: The unit's slug.

    Returns:
        The stop's result, or None when the scan passed and a session must go on.
    """
    from openinterpretability.loops.experiment_run import Plain
    from openinterpretability.planning.planner import claim_key
    from openinterpretability.scans.evidence import Unauditable

    # The claim comes first, so that the stop record lands on the claim's PR.
    claim, *work = before
    for command in claim.commands:
        el.run_command(command)
    url = el.pr_url()
    el.say(f"claimed: {url}")
    try:
        try:
            for step in work:
                el.say(f"before the session: {step.title}")
                Plain().run(step)
        except Unauditable as exc:
            el.say(f"the scan stopped on the unit, so no session starts: {exc}")
            status = el.post(kind, claim_key(slug))
            return el.Result(slug, status, url, el.land(url))
    except Exception as exc:
        note = f"Abandoned by `open-interpretability loop`: {exc}"
        el.sh(["gh", "pr", "close", url, "--comment", note], check=False)
        el.delete_branch()
        raise
    return None


class NothingRan(el.LoopError):
    """A session ran no experiment, so the run gives back the draw's attempt (#6066)."""

    def __init__(self, message: str, slug: str) -> None:
        """Keep the reason, and the drawn unit whose attempt the run gives back.

        Args:
            message: Why the session counts as having run nothing.
            slug: The drawn unit's slug.
        """
        super().__init__(message)
        self.nothing_ran = slug


def landed_pr(slug: str, kind: str, since: datetime, prs=None) -> tuple[str, bool] | None:
    """A PR on ``slug``'s unit opened since ``since``, when a session printed no result line.

    A session can land its record and still end without a ``RESULT:`` line (#6066, #6069).
    Only a PR from this repository counts, on the branch that the draw claims (#6691). A
    fork's PR can use the same branch name, and another unit's key can start with this one.

    Args:
        slug: The unit's slug.
        kind: The draw's kind, which names the branch (:func:`.draw_steps.claim_branch`).
        since: When the session started.
        prs: ``gh pr list`` rows, for a test; read from GitHub when None.

    Returns:
        The PR's URL and whether it merged, or None.

    Examples:
        >>> rows = [{"headRefName": "experiment/m-L1-N2-positive-revise-1124010203",
        ...          "createdAt": "2026-11-24T01:02:30Z", "url": "u", "state": "MERGED",
        ...          "isCrossRepository": False}]
        >>> start = datetime(2026, 11, 24, 1, 2, tzinfo=UTC)
        >>> landed_pr("m/L1/N2-positive", "revise", start, rows)
        ('u', True)
        >>> landed_pr("m/L1/N3-positive", "revise", start, rows)
    """
    from openinterpretability.loops.draw_steps import claim_branch_pattern
    from openinterpretability.planning.planner import claim_key

    if prs is None:
        listed = ["gh", "pr", "list", "--state", "all", "--limit", "100",
                  "--json", "headRefName,createdAt,url,state,isCrossRepository"]  # fmt: skip
        done = subprocess.run(listed, capture_output=True, text=True, check=False)
        prs = json.loads(done.stdout or "[]") if done.returncode == 0 else []
    branch = claim_branch_pattern(kind, claim_key(slug))
    for pr in prs:
        if pr["isCrossRepository"] or not branch.fullmatch(pr["headRefName"]):
            continue  # a fork's PR, or another unit's or kind's branch
        if datetime.fromisoformat(pr["createdAt"]) >= since:  # Python 3.11 reads the Z
            return pr["url"], pr["state"] == "MERGED"
    return None


def _git(*args: str) -> str:
    """The output of one ``git`` command, or "" when it fails.

    Args:
        *args: The command's arguments, after ``git``.

    Returns:
        Its output.
    """
    done = subprocess.run(["git", *args], capture_output=True, text=True)  # a failure is ""
    return done.stdout if done.returncode == 0 else ""


def stranded_branch(slug: str, kind: str, since: datetime, git=_git) -> tuple[str, bool] | None:
    """A branch on ``slug``'s unit that a session pushed since ``since`` with no PR (#6145).

    Only a branch that the draw can claim counts (#13823). It skips another unit whose key
    starts with this one, and another kind on the same unit, without fetching.

    Args:
        slug: The unit's slug.
        kind: The draw's kind, which names the branch (:func:`.draw_steps.claim_branch`).
        since: When the session started.
        git: Runs one ``git`` command and returns its output.

    Returns:
        The branch, and whether it adds a record, or None.

    Examples:
        >>> out = {"ls-remote": "abc refs/heads/experiment/m-L1-N2-positive",
        ...        "log": "2026-11-24T01:05:00+00:00", "diff": "wiki/experiments/r.json"}
        >>> git = lambda *args: out.get(args[0], "")
        >>> start = datetime(2026, 11, 24, 1, 0, tzinfo=UTC)
        >>> stranded_branch("m/L1/N2-positive", "explore", start, git)
        ('experiment/m-L1-N2-positive', True)
        >>> stranded_branch("m/L1/N2-positive", "revise", start, git)
    """
    from openinterpretability.loops.draw_steps import claim_branch_pattern
    from openinterpretability.planning.planner import claim_key

    key = claim_key(slug)
    pattern = claim_branch_pattern(kind, key)
    listed = git("ls-remote", "--heads", "origin", f"refs/heads/experiment/{key}*")
    for row in listed.splitlines():
        branch = row.split()[1].removeprefix("refs/heads/")
        if not pattern.fullmatch(branch):
            continue  # another unit's or kind's branch
        git("fetch", "--quiet", "origin", branch)
        stamp = git("log", "-1", "--format=%cI", "FETCH_HEAD").strip()
        if not stamp or datetime.fromisoformat(stamp) < since:
            continue  # an older branch: not this session's
        added = git("diff", "--name-only", "--diff-filter=A", "origin/main...FETCH_HEAD").split()
        record = any(p.startswith(RECORD_FOLDERS) and p.endswith(".json") for p in added)
        return branch, record
    return None


def _nothing_landed(
    slug: str, kind: str, since: datetime | None, why: str, log: Path, strand
) -> None:
    """Raise for a session that opened no PR, naming any branch that it left (#6145).

    Args:
        slug: The drawn unit.
        kind: The draw's kind, which names the branch (:func:`.draw_steps.claim_branch`).
        since: When the session started.
        why: What the session printed.
        log: The session's log.
        strand: Finds a branch that it pushed with no PR (:func:`stranded_branch`).

    Raises:
        el.LoopError: It pushed a record with no PR. The experiment ran, so the attempt counts.
        NothingRan: It ran nothing. A branch with only its claim is named, to delete.
    """
    left = strand(slug, kind, since) if slug and since else None
    if left and left[1]:
        raise el.LoopError(f"the session pushed a record on {left[0]} but opened no PR: "
                           f"open it with `gh pr create --head {left[0]}`; see {log}")  # fmt: skip
    note = (
        f"; it left {left[0]} with only its claim: `git push origin --delete {left[0]}`"
        if left
        else ""
    )
    raise NothingRan(f"the session ran no experiment ({why}){note}; see {log}", slug)


def _result(line: str | None, log: Path, options: el.Options, slug: str,
            since: datetime | None, find=landed_pr,
            strand=stranded_branch, *, kind: str) -> el.Result:  # fmt: skip
    """The iteration's result from the session's ``RESULT:`` line; its PR's records kept.

    Args:
        line: The line, without its prefix, or None.
        log: The session's log, for the error.
        options: The loop's options, whose pending records keep the PR's files.
        slug: The drawn unit, to find a PR that the session landed without a line.
        since: When the session started.
        find: Finds that PR (:func:`landed_pr`).
        strand: Finds a branch that the session pushed with no PR (:func:`stranded_branch`).
        kind: The draw's kind, which names the branch that ``find`` and ``strand`` look for.

    Returns:
        The result.

    Raises:
        NothingRan: The session gave no line, or ran no experiment, and opened no PR.
        el.LoopError: The session pushed a record but opened no PR.
    """
    parts = (line or "").split()  # pragma: no mutate, equivalent: any one word is under 4 parts
    if len(parts) < 4 or parts[0] == "none":
        found = find(slug, kind, since) if slug and since else None
        if found is None:
            _nothing_landed(slug, kind, since, line or "no RESULT line", log, strand)
        said, url, merged = "unknown", found[0], found[1]
    else:
        said, url, merged = parts[1], parts[2], parts[3] == "merged"
    # The session's branch is checked out: keep what its PR adds, and read its verdict there.
    verdict = recorded_verdict(options.pending.keep() or [], slug)
    if verdict is None:  # no record on the unit, such as a ledger entry alone
        return el.Result(slug or parts[0], said, url, merged)
    if verdict != said:
        el.say(f"the session said {said}, and its record says {verdict} (#7384)")
    return el.Result(slug, verdict, url, merged)


def recorded_verdict(added: list[str], slug: str) -> str | None:
    """The verdict of the newest experiment record on ``slug`` among ``added`` (#7384).

    A session writes its ``RESULT:`` line as free text, and its record holds the verdict.
    The record is read as JSON, with no evidence fetch, since only its verdict is needed.

    Args:
        added: The paths that the session's branch added, relative to the worktree.
        slug: The drawn unit's slug.

    Returns:
        The verdict, or None when the branch adds no record on the unit.

    Examples:
        >>> recorded_verdict(["wiki/ledger/x.json", "wiki/experiments/a.md"], "m/L1/N2-positive")
    """
    from pydantic import TypeAdapter

    from openinterpretability.core.identifiers import ComponentIdentifier

    identifier = TypeAdapter(ComponentIdentifier)
    found = []  # (verdict time, path, verdict): the newest wins, and the path breaks a tie
    for path in added:
        if not (path.startswith(RECORD_FOLDERS) and path.endswith(".json")):
            continue
        # "utf-8" and "UTF-8" name the same codec, so a mutant of the name changes nothing.
        text = Path(path).read_text(encoding="utf-8")  # pragma: no mutate, equivalent: see above
        data = json.loads(text)
        if path.startswith(RECORD_FOLDERS[1]):  # its folder names it: circuits/<model>/<id>/
            model, circuit_id = Path(path).parts[-3:-1]
            unit = f"{model}/circuits/{circuit_id}"
        else:
            unit = identifier.validate_python(data["submission"]["identifier"]).slug
        if unit != slug:
            continue  # another unit's record, from a merge of main
        found.append((data["verdict"]["timestamp"], path, data["verdict"]["status"]))
    return max(found)[2] if found else None
