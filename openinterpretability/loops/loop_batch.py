"""Batch mode of ``open-interpretability loop``: many experiments, one PR (#8213).

The PR mode opens one PR for each experiment, so each record pays for a CI run, a merge
and a deploy. In batch mode the loop claims each draw with a branch
``claim/experiment/<key>`` and no PR. Git creates a branch on origin only once, so two
workers can't claim one unit. The experiment's records go on that branch, so a crash
loses nothing.

After ``size`` experiments, or ``minutes`` after the batch's first one, the loop
*flushes*. It writes every record of the batch on a branch ``batch/<time>`` from
``origin/main``, runs ``wiki`` and ``check`` once, and opens one PR. The PR's body names
each unit, and the planner reads the body of a ``batch/`` PR as a claim
(:func:`.planner_claims.open_pr_claims`). So the claim branches are deleted once the PR
is open. The records keep their signatures, so CI's reproduce job skips them (#4669).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.loops import experiment_loop as el
from openinterpretability.planning.planner import claim_key
from openinterpretability.planning.planner_claims import BATCH_PREFIX, CLAIM_PREFIX


def claim_commands(commands: list[str]) -> list[str]:
    """The claim step's commands for a batch: a claim branch, and no PR.

    Args:
        commands: The PR mode's claim commands (``draw_steps._claim``).

    Returns:
        The same commands, with the branch moved to ``claim/experiment/`` and the
        ``gh pr create`` left out.

    Examples:
        >>> claim_commands(["git switch -c experiment/m-L1-N2", "git push -u origin HEAD",
        ...                 'gh pr create --draft --title "x"'])
        ['git switch -c claim/experiment/m-L1-N2', 'git push -u origin HEAD']
    """
    switch = "git switch -c experiment/"
    return [
        command.replace(switch, f"git switch -c {CLAIM_PREFIX}", 1)
        for command in commands
        if not command.startswith("gh pr create")
    ]


def drop_local_branches() -> None:
    """Delete the local claim and batch branches of earlier iterations, after a reset.

    A branch that another worktree has checked out stays, as in :func:`.experiment_loop.reset`.
    """
    refs = [f"refs/heads/{CLAIM_PREFIX}", f"refs/heads/{BATCH_PREFIX}"]
    names = el.sh(["git", "for-each-ref", "--format=%(refname:short)", *refs])
    for name in names.split():
        el.sh(["git", "branch", "-D", name], check=False)


def commit_records(kind: str, key: str, evidence: bool = False) -> str:
    """Commit the experiment's new records, push them, and say the verdict.

    In a batch, the claim branch gets them. ``wiki`` and ``check`` wait for the flush,
    which runs them once for the batch.

    Args:
        kind: The draw's kind.
        key: The unit's claim key.
        evidence: Also push the evidence blobs of the branch's slim records, which CI needs
            on a PR's branch. A claim branch has no PR, so it needs none.

    Returns:
        The verdict, as :func:`.experiment_loop.verdict_of` gives it.
    """
    status, message = el.verdict_of(kind, key)
    el.sh(["git", "add", str(DEFAULT_WIKI_DIR)])
    el.sh(["git", "commit", "--quiet", "-m", message])
    if evidence:
        el.openinterpretability(["evidence", "push"])
    el.sh(["git", "push", "--quiet"])
    return status


@dataclass(frozen=True)
class Entry:
    """One experiment of a batch."""

    branch: str  # its claim branch
    slug: str
    status: str
    files: tuple[str, ...]  # what it added under wiki/, relative to the worktree


@dataclass
class Batch:
    """The experiments that wait for the next batch PR, and when to open it."""

    size: int
    minutes: float = 0  # 0: no time limit
    entries: list[Entry] = field(default_factory=list)
    started: float | None = None  # the clock when the batch's first experiment joined
    clock: object = time.monotonic

    def add(self, entry: Entry) -> None:
        """Add one experiment, and start the batch's clock if it is the first.

        Args:
            entry: The experiment.

        Examples:
            >>> batch = Batch(2, clock=lambda: 5.0)
            >>> batch.add(Entry("claim/experiment/k", "k", "VERIFIED", ()))
            >>> len(batch.entries), batch.started
            (1, 5.0)
        """
        if not self.entries:
            self.started = self.clock()
        self.entries.append(entry)

    def due(self) -> bool:
        """Return whether the batch is full, or has waited its minutes.

        Returns:
            True if the loop must flush now.

        Examples:
            >>> batch = Batch(2, minutes=1, clock=lambda: 0.0)
            >>> batch.due()
            False
            >>> batch.add(Entry("b", "k", "VERIFIED", ()))
            >>> batch.due(), Batch(1, entries=batch.entries).due()
            (False, True)
            >>> batch.clock = lambda: 60.0
            >>> batch.due()
            True
        """
        if not self.entries:
            return False
        if len(self.entries) >= self.size:
            return True
        waited = self.clock() - (self.started or 0.0)
        return bool(self.minutes) and waited >= self.minutes * 60

    def body(self) -> str:
        """The batch PR's body: one line per experiment, which names its unit.

        The planner reads these lines as claims, so each names the claim key.

        Returns:
            The Markdown body.

        Examples:
            >>> batch = Batch(2, entries=[Entry("b", "m/L1/N2", "VERIFIED", ("wiki/r.json",))])
            >>> print(batch.body())
            A batch of 1 experiment from `open-interpretability loop --batch` (#8213).
            <BLANKLINE>
            - m-L1-N2: VERIFIED
        """
        count = len(self.entries)
        lines = [f"- {claim_key(e.slug)}: {e.status}" for e in self.entries]
        noun = "experiment" if count == 1 else "experiments"
        head = f"A batch of {count} {noun} from `open-interpretability loop --batch` (#8213)."
        return "\n".join([head, "", *lines])

    # long-function: one linear flush, and each step is one or two calls
    def flush(self, pending) -> str:
        """Open the batch's PR, delete its claim branches and empty the batch.

        A failed ``check`` doesn't lose the batch: the PR opens as a draft, with the
        failure in its body, for a maintainer.

        Args:
            pending: The loop's :class:`~openinterpretability.loops.loop_pending.PendingRecords`,
                which hold each file's content.

        Returns:
            The PR's URL, or ``""`` if the batch is empty.
        """
        if not self.entries:
            return ""
        el.reset()
        drop_local_branches()
        # Step 1: the batch's records, on a fresh branch from origin/main.
        el.sh(["git", "switch", "-c", f"batch/{datetime.now(UTC):%Y%m%dT%H%M%SZ}"])
        for entry in self.entries:
            for name in entry.files:
                path = Path(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(pending.files[name])
        # Step 2: the pages and the checks, once for the whole batch.
        el.openinterpretability(["wiki"])
        body, draft = self.body(), []
        try:
            el.openinterpretability(["check", "--base-ref", "origin/main"])
        except Exception as exc:  # the batch still opens, for a maintainer
            body, draft = f"{body}\n\n`check` failed: {exc}", ["--draft"]
        # Step 3: one commit, one push and one PR.
        title = f"experiments: a batch of {len(self.entries)}"
        el.sh(["git", "add", str(DEFAULT_WIKI_DIR)])
        el.sh(["git", "commit", "--quiet", "-m", title])
        el.openinterpretability(["evidence", "push"])  # CI needs a slim record's blobs
        el.sh(["git", "push", "--quiet", "-u", "origin", "HEAD"])
        el.sh(["gh", "pr", "create", "--title", title, "--body", body, *draft])
        url = el.pr_url()
        el.say(f"opened the batch: {url}")
        # Step 4: the PR's body claims the units now, so the claim branches can go.
        for entry in self.entries:
            el.sh(["git", "push", "--quiet", "origin", "--delete", entry.branch], check=False)
        if not draft:
            el.land(url)
        self.entries, self.started = [], None
        return url


def batch_iteration(options: el.Options, plan_next, claims) -> el.Result:
    """Run one experiment of a batch: draw, claim with a branch, run, commit, and flush if due.

    The draw and the work steps are those of :func:`.experiment_loop.iteration`. A batch
    takes one turn per draw: the until-verified turns post through the PR mode.

    Args:
        options: The loop's options, whose ``batch`` is a :class:`Batch`.
        plan_next: Draws the next experiment.
        claims: What open PRs and claim branches claim.

    Returns:
        The experiment's result. Its URL is the batch PR's once the batch flushed, and
        the claim branch before that.

    Raises:
        el.LoopError: The draw names no unit.
    """
    el.reset()
    drop_local_branches()
    with options.pending.applied():  # the loop's own records count too (#5826)
        plan = el.draw(options, plan_next, claims)
    slug = el.draw_slug(plan.choice)
    if slug is None:
        raise el.LoopError(
            f"the unit of a {plan.choice.kind} draw on {plan.choice.model} is unknown"
        )
    corpus = options.corpus or "corpus.jsonl"
    judge = getattr(options, "judge", None)
    claim, *work, _ = el.steps(
        plan,
        corpus,
        options.proposer,
        options.reviewer,
        weekly_corpus=options.corpus is None,
        **({"judge": judge} if judge else {}),
    )
    el.say(f"drew {plan.choice.kind} {slug} on {plan.choice.model}, for a batch")
    for command in claim_commands(claim.commands):
        el.run_command(command)
    branch = el.sh(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    try:
        el.run_steps(work)
        status = commit_records(plan.choice.kind, claim_key(slug))
    except Exception:
        el.delete_branch()
        raise
    options.batch.add(Entry(branch, slug, status, tuple(options.pending.keep())))
    url = options.batch.flush(options.pending) if options.batch.due() else ""
    return el.Result(slug, status, url or branch)
