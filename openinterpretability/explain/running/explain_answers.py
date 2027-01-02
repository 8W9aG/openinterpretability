"""``explain --run``: the answer experiment's attempts, after the unit experiments (#4891).

The plan's last step is an answer experiment
(:func:`~openinterpretability.explain.explain_plan.answer_step`).
Its attempts go on until a claim is VERIFIED or ``MAX_ATTEMPTS`` claims are on record. Each
attempt is one headless Claude Code session. It runs the step's commands with the
``answer-proposer`` and ``answer-reviewer`` subagents, and lands one PR for its record.
The PR's ``wiki/`` files count for the next attempt before the PR merges, as for unit
experiments (#5826).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import click

from openinterpretability.loops.loop_pending import PendingRecords


def attempt_prompt(step: dict) -> str:
    """What one session does: one attempt of the answer experiment, landed without CI.

    Args:
        step: The answer experiment from
            :func:`~openinterpretability.explain.explain_plan.answer_step`.

    Returns:
        The prompt.

    Examples:
        >>> step = {"prompt_id": "p1", "commands": ["a", "b"], "reason": "attempt 1"}
        >>> "RESULT: p1" in attempt_prompt(step)
        True
    """
    commands = "\n".join(f"    $ {command}" for command in step["commands"])
    return f"""Run exactly one answer-experiment attempt end to end and post it, then stop. You
are in an unattended run of `open-interpretability explain --run`: don't ask questions, and
note any call you make in the PR description.

- The attempt is fixed ({step["reason"]}). Don't run `open-interpretability next`. Run these
  commands, in order, with the repository's subagents:

{commands}

- The answer-proposer subagent answers the proposer prompt and writes the claim. The
  answer-reviewer subagent answers the reviewer prompt and writes the probes. Record the
  model IDs that they report.
- Land the record that `answers review` writes in one PR (`wiki/answers/`). Post the result
  whatever the verdict. Then mark the PR ready and stop. Don't wait for CI and don't merge:
  auto-merge.yml merges it once CI passes (#5826).
- Finish on a clean working tree. End your reply with one line:
  RESULT: {step["prompt_id"]} <verdict> <PR url> <merged|open>   (or RESULT: none <reason>)
"""


def result_parts(line: str | None) -> tuple[str, str, bool] | None:
    """The verdict, the PR and whether it merged, from a session's ``RESULT:`` line.

    Args:
        line: The line without its prefix, or None.

    Returns:
        ``(verdict, url, merged)``, or None when the session landed nothing.

    Examples:
        >>> result_parts("p1 VERIFIED https://x/pull/1 open")
        ('VERIFIED', 'https://x/pull/1', False)
        >>> result_parts("none no corpus") is None
        True
        >>> result_parts(None) is None
        True
    """
    parts = (line or "").split()
    if len(parts) < 4 or parts[0] == "none":
        return None
    return parts[1], parts[2], parts[3] == "merged"


def run_attempts(step: dict, again: Callable[[], dict], sessions, pending: PendingRecords,
                 reset: Callable[[], None], keep: Callable[[PendingRecords], object] | None = None,
                 ) -> tuple[list[str], str]:  # fmt: skip
    """Run the answer experiment's attempts, one session each, until it needs no more.

    Args:
        step: The first answer step
            (:func:`~openinterpretability.explain.explain_plan.answer_step`).
        again: Plans the answer step again, as the registry stands now with ``pending`` applied.
        sessions: :class:`~openinterpretability.loops.loop_sessions.SessionRun` that runs each
            attempt.
        pending: The open PRs' records. Each attempt's PR files are kept here.
        reset: Puts the worktree on ``origin/main``.
        keep: Keeps the checked-out branch's files into ``pending``. Default:
            :meth:`~openinterpretability.loops.loop_pending.PendingRecords.keep`.

    Returns:
        ``(landed, stopped)``: a line for each attempt's PR, and why the attempts ended.

    Examples:
        >>> blocked = {"prompt_id": "p", "commands": [], "reason": "a claim is VERIFIED"}
        >>> run_attempts(blocked, dict, None, PendingRecords(), int)
        ([], 'a claim is VERIFIED')
    """
    from openinterpretability.core.records.answer_records import MAX_ATTEMPTS
    from openinterpretability.sessions.claude_sessions import result_line, session_text

    keep = keep or (lambda records: records.keep())
    landed: list[str] = []
    while step["commands"] and len(landed) < MAX_ATTEMPTS:  # the bound: a record may not show
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        sessions.log_dir.mkdir(parents=True, exist_ok=True)
        result, log = sessions.log_dir / f"{stamp}.json", sessions.log_dir / f"{stamp}.log"
        click.echo(f"Answer experiment: {step['reason']}")
        code = sessions.session.run(attempt_prompt(step), Path.cwd(), result, log,
                                    sessions.log_dir / f"{stamp}.costs.jsonl")  # fmt: skip
        if code:
            return landed, f"the answer session exited {code} (a usage limit?); see {log}"
        found = result_parts(result_line(session_text(result)))
        if found is None:
            return landed, f"the answer session landed no attempt; see {log}"
        verdict, url, merged = found
        keep(pending)  # the session's branch is checked out
        reset()
        landed.append(f"answer {step['prompt_id']} {verdict} {url}" + ("" if merged else " (open)"))
        step = again()
    return landed, step["reason"]


def run_answers(ran, pending: PendingRecords, sessions, measure: tuple, ask,
                wiki_dir: Path):  # fmt: skip
    """Run the answer experiment's attempts after the unit experiments (#4891).

    Only Claude Code sessions run them: the proposer and the reviewer are subagents. With a
    LiteLLM model or a provider, or with ``--local`` or no model runner, the plan only
    lists the step. The caller analyses the answer again after this, with ``pending``.

    Args:
        ran: The run's summary
            (:class:`~openinterpretability.core.records.explanation_records.ExplainRun`).
        pending: The open PRs' records. Each attempt's PR adds its files.
        sessions: The :class:`~openinterpretability.loops.loop_sessions.SessionRun`, or None.
        measure: ``(runner, means)`` of the model, or ``(None, None)``.
        ask: The question: the model, the prompt and the position.
        wiki_dir: Registry root directory.

    Returns:
        ``ran``, with each attempt's PR in its ``landed`` list.

    Examples:
        >>> run_answers("ran", None, None, (None, None), None, None)
        'ran'
    """
    from openinterpretability.cli.runs.cli_explain import _analyse
    from openinterpretability.loops.experiment_loop import reset

    runner, means = measure
    # Without sessions there are no answer subagents, and without a runner no way to plan.
    if sessions is None or runner is None:
        return ran

    def again() -> dict:
        """The answer step again, with the landed PRs' records counted."""
        with pending.applied():
            return _analyse(runner, means, ask, wiki_dir).answer

    landed, stopped = run_attempts(again(), again, sessions, pending, reset)
    click.echo(f"The answer experiment stopped: {stopped}")
    return ran.model_copy(update={"landed": [*ran.landed, *landed]})
