"""What every iteration of the experiment loop shares: its options, its result and its errors.

:mod:`openinterpretability.loops.experiment_loop` runs the iterations and exports every name here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.record_kinds import reproducible
from openinterpretability.loops.loop_pending import PendingRecords

MERGE_PERMISSIONS = ("ADMIN", "MAINTAIN", "WRITE")


class LoopError(Exception):
    """One iteration failed. Its message is the reason that the loop gives."""


class Finished(Exception):
    """The draws have nothing left to run: the loop ends cleanly. The message says why."""


@dataclass(frozen=True)
class Options:
    """What every iteration of a loop shares."""

    proposer: str
    reviewer: str
    epsilon: float = 0.7
    corpus: str | None = None  # None: each new scan uses the model's shared weekly corpus
    until_verified: bool | None = False  # None: a seeded chance per draw (until_verified.py)
    max_turns: int = 3  # an until-verified draw's turns, at most (until_verified.MAX_TURNS)
    pending: PendingRecords = field(default_factory=PendingRecords)  # open PR records (#5826)
    local: bool = False  # explain --local: run in checkout with no PR (#5827)
    sessions: object = None  # loop_sessions.SessionRun for headless Claude sessions (#5831)
    batch: object = None  # loop --batch: a loop_batch.Batch, one PR for many experiments (#8213)
    judge: str | None = None  # optional --judge-model override (e.g., typesafe/jev-latest, #8212)
    asks: object = None  # loop --ask: an experiment_run.Asks, agents with no driver (#9215)
    priority_only: bool = False  # loop --priority-only: never explore (#10581)


@dataclass(frozen=True)
class Result:
    """The outcome of one iteration, as the RESULT line reports it."""

    slug: str | None
    verdict: str
    url: str | None = None
    merged: bool = False
    record: str | None = None  # a local run's record, relative to the checkout (#5827)

    def line(self) -> str:
        """``RESULT: <slug> <verdict> <PR url> <merged|open>``, or ``RESULT: none <why>``.

        A local run's line is ``RESULT: <slug> <verdict> local <record>``.

        Returns:
            The line.

        Examples:
            >>> Result("m/L0/N7-positive", "VERIFIED", "https://example.org/1", merged=True).line()
            'RESULT: m/L0/N7-positive VERIFIED https://example.org/1 merged'
            >>> Result(None, "the list is done").line()
            'RESULT: none the list is done'
        """
        if self.slug is None:
            return f"RESULT: none {self.verdict}"
        if self.record is not None:
            return f"RESULT: {self.slug} {self.verdict} local {self.record}"
        return (
            f"RESULT: {self.slug} {self.verdict} {self.url} {'merged' if self.merged else 'open'}"
        )


def merge_blockers(view: dict, permission: str) -> list[str]:
    """Why the auto-merge workflow won't merge the PR described by ``view``, if at all.

    ``view`` is ``gh pr view --json files``. The rules are ``auto-merge.yml``'s: the
    maintainer's PR may change anything in ``wiki/``, and anyone else's only records that CI
    reproduces. A token below ``WRITE`` means that CI waits for a maintainer's approval.

    Args:
        view: Parsed ``gh pr view --json files`` payload for the PR.
        permission: GitHub repository permission level for the current token.

    Returns:
        The reasons, empty when the workflow merges it.

    Examples:
        >>> merge_blockers({"files": [{"path": "README.md"}]}, "ADMIN")
        ['it changes README.md, outside wiki/']
    """
    files = [f["path"] for f in view.get("files", [])]
    wiki = f"{DEFAULT_WIKI_DIR}/"
    reasons = [f"it changes {p}, outside {wiki}" for p in files if not p.startswith(wiki)]
    if permission != "ADMIN":  # anyone but the maintainer: reproducible records only (#4792)
        reasons += [f"{p} is not a record that CI reproduces" for p in files
                    if p.startswith(wiki) and not reproducible(p)]  # fmt: skip
    if permission not in MERGE_PERMISSIONS:
        reasons.append(f"CI needs a maintainer's approval (the token's permission is "
                       f"{permission or 'unknown'})")  # fmt: skip
    return reasons
