"""The review steps of a drawn experiment: prompts, reviewer, judges and the review (#8425).

Split from :mod:`openinterpretability.loops.draw_steps`, which assembles every step of a draw.
A judge model such as Jev can replace the judge subagents. A reviewer can run in its own
Claude Code session under another provider (``open-interpretability ask``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openinterpretability.agents import token_check
from openinterpretability.core.analysis.steering import NO_CONCEPT_RATE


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
    proposer_provider: str | None = None  # the proposer answers in an `ask` session (#9215)


NO_OTHERS = Others()

# The models that `ask` prints. A driving agent copies them in by hand. The runner with no
# driving session fills them in from `ask`'s output (experiment_run.py, #9215).
ASKED_REVIEWER = "external/<model that `ask` printed>"
ASKED_PROPOSER = "external/<proposer model that `ask` printed>"


# A local subagent runs on the driver's provider, so it can't stand in for `ask` (#3258).
_NOT_LOCAL = (
    "Don't start a local `neuron-reviewer` subagent in its place: it runs on this "
    "session's provider, so it is not the review that the loop asked for."
)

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
        return [*_api_concept_rate(audit_file, judge or reviewer, independent),
                Step("Review", [command], note)]  # fmt: skip
    who = ASKED_REVIEWER if others.reviewer_provider else "external/<reviewer model ID>"
    review = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--probes {out}/review.probes.json --agent-model {who} "
        f"--explanation-scores {out}/score.scores.json"
    )
    if judge is None:
        return [
            *_review_prompts(audit_file, out, corpus),
            _parallel_review_and_judges(out, others.reviewer_provider),
            _token_check(audit_file, out, others.reviewer_provider),
            _score_step(out),
            *_agent_concept_rate(audit_file, out, independent),
            Step("Review", [review], note),
        ]
    return [
        _review_prompt(audit_file, out),
        _reviewer_only(out, others.reviewer_provider),
        _token_check(audit_file, out, others.reviewer_provider),  # every review (#3258)
        _judge_step(audit_file, out, corpus, judge),
        *_api_concept_rate(audit_file, judge, independent),
        Step("Review", [review], note),
    ]


def _judge_step(audit_file, out, corpus, judge: str) -> Step:
    """One API judge, such as Jev, scores the explanation in place of the judge subagents.

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory for the scores.
        corpus: The corpus the explanation is scored on.
        judge: The judge model.

    Returns:
        One step.
    """
    score = (
        f"uv run open-interpretability score --audit-file {audit_file} --corpus {corpus} "
        f"--judge-model {judge} --out {out}/score.scores.json"
    )
    return Step(
        f"Score the explanation with {judge}",
        [score],
        "This command replaces the `explanation-judge` subagents: don't start them.",
    )


def _concept_rate_command(audit_file) -> str:
    """The start of each ``steering-effect`` command of a draw (#10513).

    ``--skip-if-none`` lets a submission with nothing to judge, such as a head's, go on.

    Args:
        audit_file: The submission under review.

    Example:
        >>> _concept_rate_command("s.json").endswith("--audit-file s.json --skip-if-none")
        True
    """
    return f"uv run open-interpretability steering-effect --audit-file {audit_file} --skip-if-none"


def _api_concept_rate(audit_file, judge: str, independent: bool) -> list[Step]:
    """The step in which an API judge rates the steering samples, before the review (#10513).

    ``review`` and ``verify`` copy the rate from the submission into the record. A review
    draw of a record gets no step: ``steering-effect`` reads a submission.

    Args:
        audit_file: The submission under review.
        judge: The API judge model.
        independent: Whether the draw reviews a record, not a new submission.

    Returns:
        One step, or none for a record.
    """
    if independent:
        return []
    command = f"{_concept_rate_command(audit_file)} --judge-model {judge}"
    return [Step(f"Judge the steering samples' concept rate with {judge}", [command])]


def _agent_concept_rate(audit_file, out, independent: bool) -> list[Step]:
    """The steps in which an ``explanation-judge`` rates the steering samples (#10513).

    Args:
        audit_file: The submission under review.
        out: The exchange folder for the task, the prompt and the answer.
        independent: Whether the draw reviews a record, not a new submission.

    Returns:
        Two steps, or none for a record (see :func:`_api_concept_rate`).
    """
    if independent:
        return []
    base, task = _concept_rate_command(audit_file), f"{out}/steering.task.json"
    skipped = (
        f"If it prints '{NO_CONCEPT_RATE}', the submission has nothing to judge: "
        "skip the next step."
    )
    # The judge is a subagent, so the task is written first and the answer is read after it.
    return [
        Step("Write the steering judge's blind task", [f"{base} --emit-task {task}"], skipped),
        Step(
            f"Ask an `explanation-judge` to answer {out}/steering.prompt.md, then record the "
            "concept rate",
            [
                f"uv run open-interpretability usage <steering judge agent ID> "
                f"--answer {out}/steering.json",
                f"{base} --task {task} --judge-model external/<steering judge model ID>",
            ],
            "Give it only that path: it must not see which condition wrote each text.",
        ),
    ]


def _review_prompt(audit_file, out) -> Step:
    """The step that writes the reviewer prompt.

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory for the prompt file.

    Returns:
        One step.
    """
    emit_review = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--emit-prompt {out}/review.prompt.md"
    )
    return Step("Write the reviewer prompt", [emit_review])


def _review_prompts(audit_file, out, corpus) -> list[Step]:
    """Emit the reviewer prompt and held-out judge task before starting the subagents (#8211).

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory for prompt and task files.
        corpus: Scan corpus path for held-out windows.

    Returns:
        Two steps that write the reviewer prompt and the judge task.
    """
    emit_score = (
        f"uv run open-interpretability score --audit-file {audit_file} --corpus {corpus} "
        f"--emit-task {out}/score.task.json"
    )
    return [
        _review_prompt(audit_file, out),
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
    """A reviewer under ``provider``, with plain API calls or a session (#8425, #12292).

    Args:
        out: Exchange directory containing the reviewer prompt.
        provider: The provider profile.

    Returns:
        One step whose command prints the model to record.
    """
    ask = (f"uv run open-interpretability ask --provider {provider} --agent neuron-reviewer "
           f"{out}/review.prompt.md")  # fmt: skip
    return Step(
        f"Have {provider} review: `ask` answers {out}/review.prompt.md, with plain API calls or "
        "a Claude Code session",
        [ask],
        f"It prints `model: external/<id>`. Record that model as the reviewer. {_NOT_LOCAL}",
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


def _token_check(audit_file, out, provider: str | None = None) -> Step:
    """Show the reviewer its probes as tokens so it can fix split guesses.

    Every review needs this check (issue #3592), also when a judge model scores (#3258).

    Args:
        audit_file: Submission or record path under review.
        out: Exchange directory containing ``review.probes.json``.
        provider: A provider whose Claude Code session reviews, or None for a subagent.

    Returns:
        The token-check step. With ``provider``, a new ``ask`` session answers the check
        prompt, because ``ask`` can't take a SendMessage. The check prompt holds the whole
        task, so a new session can answer it.
    """
    check = (
        f"uv run open-interpretability review --audit-file {audit_file} "
        f"--check-probes {out}/review.probes.json"
    )
    why = (
        "Don't skip it: reviewers label by words, and a wrong guess about a token split "
        "fails correct hypotheses (issue #3592). Run it once: each round costs about as "
        "much as the review itself (#12827). "
        f"If the command prints '{token_check.SKIPPED}', nothing needs a check: send the "
        "reviewer nothing and go on (#9225)."
    )
    if provider:
        ask = (f"uv run open-interpretability ask --provider {provider} "
               f"--agent neuron-reviewer {out}/review.check.prompt.md")  # fmt: skip
        return Step(
            "Show the reviewer its probes as tokens (every review)",
            [check, ask],
            f"A new {provider} session answers {out}/review.check.prompt.md; it rewrites "
            f"the probes. {why}",
        )
    return Step(
        "Show the reviewer its probes as tokens (every review)",
        [check],
        f"Send the same reviewer {out}/review.check.prompt.md with SendMessage; "
        f"it rewrites the probes. {why}",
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
