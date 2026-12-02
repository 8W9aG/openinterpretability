"""The review steps of a drawn experiment: prompts, reviewer, judges and the review (#8425).

Split from :mod:`openinterpretability.draw_steps`, which assembles every step of a draw.
A judge model such as Jev can replace the judge subagents. A reviewer can run in its own
Claude Code session under another provider (``open-interpretability ask``).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    """One step of a draw: a title, the commands to run and a note."""

    title: str
    commands: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(frozen=True)
class Others:
    """Who judges, and which provider reviews, when not the driving session (#8425)."""

    judge: str | None = None
    reviewer_provider: str | None = None


NO_OTHERS = Others()


_INDEPENDENT = (
    "The reviewer's model must differ from the record's proposer; if it doesn't, "
    "say so in the PR instead of claiming independence."
)


def _review(
    audit_file, out, corpus, reviewer, independent: bool, others: Others = NO_OTHERS
) -> list[Step]:
    """The steps that review ``audit_file``: one ``verify``, or prompts, answers and scores.

    Args:
        audit_file: The submission or record under review.
        out: The exchange folder for prompts and answers.
        corpus: The corpus the explanation is scored on.
        reviewer: An API reviewer model, or None for a Claude Code reviewer.
        independent: Whether the review must come from another model than the proposer.
        others: The judge model and the reviewing provider, when not the driving session.

    Returns:
        The steps, in order.
    """
    note = _INDEPENDENT if independent else ""
    judge = others.judge
    if reviewer:
        # API reviewers verify in one command, optionally with a faster judge backend (#8212).
        judge_opt = f" --judge-model {judge}" if judge else ""
        command = (
            f"uv run open-interpretability verify --audit-file {audit_file} --corpus {corpus} "
            f"--agent-model {reviewer}{judge_opt}"
        )
        return [Step("Review", [command], note)]
    who = ("external/<model that `ask` printed>" if others.reviewer_provider
           else "external/<reviewer model ID>")  # fmt: skip
    review = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--probes {out}/review.probes.json --agent-model {who} "
        f"--explanation-scores {out}/score.scores.json"
    )
    if judge is None:
        return [
            *_review_prompts(audit_file, out, corpus),
            _parallel_review_and_judges(out, others.reviewer_provider),
            _token_check(audit_file, out),
            _score_step(out),
            Step("Review", [review], note),
        ]
    # One API judge, such as Jev, scores the explanation in place of the judge subagents.
    score = (
        f"uv run open-interpretability score --audit-file {audit_file} --corpus {corpus} "
        f"--judge-model {judge} --out {out}/score.scores.json"
    )
    return [
        _review_prompts(audit_file, out, corpus)[0],
        _reviewer_only(out, others.reviewer_provider),
        Step(f"Score the explanation with {judge}", [score]),
        Step("Review", [review], note),
    ]


def _review_prompts(audit_file, out, corpus) -> list[Step]:
    """Emit the reviewer prompt and held-out judge task before starting the subagents (#8211).

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory for prompt and task files.
        corpus: Scan corpus path for held-out windows.

    Returns:
        Two steps that write the reviewer prompt and the judge task.
    """
    emit_review = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--emit-prompt {out}/review.prompt.md"
    )
    emit_score = (
        f"uv run open-interpretability score --audit-file {audit_file} --corpus {corpus} "
        f"--emit-task {out}/score.task.json"
    )
    return [
        Step("Write the reviewer prompt", [emit_review]),
        Step("Draw held-out windows for the judges", [emit_score]),
    ]


def _reviewer_only(out, provider: str | None) -> Step:
    """The reviewer alone, when an API judge scores the explanation (#8425).

    Args:
        out: Exchange directory containing the reviewer prompt.
        provider: A provider whose Claude Code session answers it, or None for a subagent.

    Returns:
        One step.
    """
    if provider:
        return _ask_reviewer(out, provider)
    usage = "uv run open-interpretability usage <reviewer agent ID>"
    return Step(
        f"Ask `neuron-reviewer` to answer {out}/review.prompt.md, then record its cost",
        [f"{usage} --answer {out}/review.probes.json"],
        "Give it only its own path. Note the model ID it reports.",
    )


def _ask_reviewer(out, provider: str) -> Step:
    """A reviewer in its own Claude Code session under ``provider`` (#8425).

    Args:
        out: Exchange directory containing the reviewer prompt.
        provider: The provider profile.

    Returns:
        One step whose command prints the model to record.
    """
    ask = (f"uv run open-interpretability ask --provider {provider} --agent neuron-reviewer "
           f"{out}/review.prompt.md")  # fmt: skip
    return Step(
        f"Have {provider} review: its own Claude Code session answers {out}/review.prompt.md",
        [ask],
        "It prints `model: external/<id>`. Record that model as the reviewer.",
    )


def _parallel_review_and_judges(out, provider: str | None = None) -> Step:
    """Start the reviewer and both judges in parallel, keeping each prompt isolated (#8211).

    Args:
        out: Exchange directory containing the prompt files and answers.
        provider: A provider whose Claude Code session reviews, or None for a subagent.

    Returns:
        One step that runs all three subagents in parallel and records their usage.
    """
    if provider:
        ask = _ask_reviewer(out, provider)
        return Step(
            f"{ask.title}, while one `explanation-judge` answers {out}/score.detection.prompt.md "
            f"and a second answers {out}/score.fuzzing.prompt.md (if written)",
            [*ask.commands,
             f"uv run open-interpretability usage <first judge agent ID> "
             f"--answer {out}/score.detection.json",
             f"uv run open-interpretability usage <second judge agent ID> "
             f"--answer {out}/score.fuzzing.json"],
            "Run `ask` in the background and start both judges in the same turn. "
            "Record the model that `ask` prints as the reviewer.",
        )  # fmt: skip
    return Step(
        f"Ask `neuron-reviewer` to answer {out}/review.prompt.md, one `explanation-judge` to "
        f"answer {out}/score.detection.prompt.md, and a second to answer "
        f"{out}/score.fuzzing.prompt.md (if written) in parallel, then record costs",
        [
            f"uv run open-interpretability usage <reviewer agent ID> "
            f"--answer {out}/review.probes.json",
            f"uv run open-interpretability usage <first judge agent ID> "
            f"--answer {out}/score.detection.json",
            f"uv run open-interpretability usage <second judge agent ID> "
            f"--answer {out}/score.fuzzing.json",
        ],
        "Start all three subagents in parallel in one turn: the judges need only the submission, "
        "not the probes. Give each only its own path so the reviewer stays isolated. "
        "Note the model IDs they report.",
    )


def _token_check(audit_file, out) -> Step:
    """Show the reviewer its probes as tokens so it can fix split guesses.

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory containing ``review.probes.json``.

    Returns:
        The token-check step for the reviewer subagent.
    """
    check = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--check-probes {out}/review.probes.json"
    )
    return Step(
        "Show the reviewer its probes as tokens (every review)",
        [check],
        f"Send the same reviewer {out}/review.check.prompt.md with SendMessage; "
        "it rewrites the probes. Don't skip it: reviewers label by words, and a wrong "
        "guess about a token split fails correct hypotheses (issue #3592). If it changed "
        "any probe, run the check again, so new probes are checked too, until it "
        "changes none (at most 3 rounds).",
    )


def _score_step(out) -> Step:
    """Compute explanation scores from the two judges' answers.

    Args:
        out: Exchange directory containing ``score.task.json``.

    Returns:
        The scoring step that reads both judge answer files.
    """
    score = (
        f"uv run open-interpretability score --task {out}/score.task.json "
        "--judge-model external/<judge model ID>"
    )
    return Step("Score", [score])
