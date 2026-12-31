"""``open-interpretability steering-effect``: the concept rate of a submission's steering samples.

A judge says which steered continuations show the claimed output effect, blind to the
condition that wrote each one (:mod:`openinterpretability.scans.steering_effect`, #10513). The
command writes the rates into the submission's ``steering.concept_rate``, so ``review``
copies them into the record. Reported, not gated.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli, recorded_model_option

PROMPT_SUFFIX, ANSWER_SUFFIX = ".prompt.md", ".json"
"""``steering.task.json`` -> ``steering.prompt.md`` and ``steering.json``."""


def _sibling(task: Path, suffix: str) -> Path:
    """Return the file next to ``task`` with ``suffix`` in place of ``.task.json``.

    Args:
        task: The task file.
        suffix: The new suffix.

    Example:
        >>> _sibling(Path("x/steering.task.json"), ".json").as_posix()
        'x/steering.json'
    """
    return task.with_name(task.name.removesuffix(".json").removesuffix(".task") + suffix)


def _load(path: Path):
    """Return the submission in ``path``.

    Args:
        path: A submission JSON file.

    Raises:
        NothingToJudge: The submission has no steering samples or no output effect.
    """
    from openinterpretability.core.schemas import NeuronAuditSubmission

    submission = NeuronAuditSubmission.model_validate_json(path.read_text())
    if submission.steering is None or not submission.steering.samples:
        raise NothingToJudge(f"{path} has no steering samples to judge.")
    if not (submission.output_effect or "").strip():
        raise NothingToJudge(f"{path} states no output effect to judge the samples against.")
    return submission


def _load_or_skip(path: Path, skip: bool):
    """Return the submission in ``path``, or ``None`` when ``skip`` and it has nothing to judge.

    Args:
        path: A submission JSON file.
        skip: Say that nothing was judged, in place of a refusal (``--skip-if-none``).

    Raises:
        NothingToJudge: The submission has nothing to judge, and ``skip`` is False.
    """
    from openinterpretability.core.analysis.steering import NO_CONCEPT_RATE

    try:
        return _load(path)
    except NothingToJudge as exc:
        if not skip:
            raise
        click.echo(f"{NO_CONCEPT_RATE}: {exc.message}")
        return None


class NothingToJudge(click.UsageError):
    """The submission has nothing for the judge: a head, or a sister study (#10513)."""


def _write(path: Path, submission, rate) -> None:
    """Write ``submission`` back to ``path`` with ``rate`` as its steering concept rate.

    Args:
        path: The submission file.
        submission: The submission.
        rate: The :class:`~openinterpretability.core.analysis.steering.SteeringConceptRate`.
    """
    steering = submission.steering.model_copy(update={"concept_rate": rate})
    updated = submission.model_copy(update={"steering": steering})
    type(submission).model_validate(updated.model_dump())  # the lengths still match
    path.write_text(updated.model_dump_json(indent=2))
    clamped = ", ".join(_pct(r) for r in rate.clamped)
    click.echo(
        f"Concept rate: baseline {_pct(rate.baseline)}, clamped {clamped}, "
        f"prompted {_pct(rate.prompted)} ({rate.texts} texts, {rate.judge_model})"
    )
    click.echo(f"Wrote {path}")


def _pct(rate: float | None) -> str:
    """Return ``rate`` as a whole percentage, or ``–`` for ``None``.

    Args:
        rate: A fraction from 0 to 1, or ``None``.

    Example:
        >>> _pct(0.4), _pct(None)
        ('40%', '–')
    """
    return "–" if rate is None else f"{rate:.0%}"


def _emit(task, path: Path) -> None:
    """Write ``task`` to ``path``, and the judge's prompt next to it.

    Args:
        task: The blinded :class:`~openinterpretability.scans.steering_effect.SteeringEffectTask`.
        path: Where to write the task, such as ``steering.task.json``.
    """
    from openinterpretability.agents.steering_judge import EffectAnswer, SteeringJudge
    from openinterpretability.scans.steering_effect import judge_texts

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(task.model_dump_json(indent=2))
    prompt_path, answer_path = _sibling(path, PROMPT_SUFFIX), _sibling(path, ANSWER_SUFFIX)
    prompt = SteeringJudge.prompt(task.output_effect, judge_texts(task))
    prompt_path.write_text(SteeringJudge.render_prompt(EffectAnswer, prompt, answer_path))
    click.echo(f"Wrote {path} ({len(task.texts)} texts)")
    click.echo(f"Judge prompt: {prompt_path} (answer in {answer_path})")


@cli.command("steering-effect")
@click.option(
    "--audit-file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Submission whose steering samples to judge. The command writes the concept rate into it.",
)
@click.option(
    "--judge-model",
    default=None,
    callback=recorded_model_option,
    help="Judge: a LiteLLM model string, or external/<name>. With --task, the name recorded "
    "for whoever answered.",
)
@click.option(
    "--emit-task",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the blinded task here (e.g. steering.task.json), with the judge's prompt next "
    "to it (steering.prompt.md), and exit.",
)
@click.option(
    "--task",
    "task_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A task from --emit-task, answered in steering.json next to it. No LLM is called.",
)
@click.option("--seed", default=0, show_default=True, type=int, help="Seed of the shuffle.")
@click.option(
    "--skip-if-none",
    is_flag=True,
    help="When the submission has no steering samples or no output effect (a head, a sister "
    "study), say so and exit 0. The experiment loop uses this. Without it, the command refuses.",
)
def steering_effect(audit_file, judge_model, emit_task, task_file, seed, skip_if_none):
    """Judge which steering samples show the claimed output effect: the concept rate.

    \b
    A judge reads the output effect and every distinct continuation in one shuffled list.
    So it can't tell which condition wrote a text. The
    concept rate of each condition is the fraction of prompts whose text it names.
    Reported, not gated (docs/PROTOCOL.md §4). In one step the judge is an LLM:
        open-interpretability steering-effect --audit-file sub.json --judge-model M
    In two steps any agent can judge, without an API key:
        open-interpretability steering-effect --audit-file sub.json \\
          --emit-task steering.task.json
        (an explanation-judge answers steering.prompt.md)
        open-interpretability steering-effect --audit-file sub.json \\
          --task steering.task.json --judge-model external/<model that answered>

    Args:
        audit_file: The submission file, which the command rewrites.
        judge_model: LiteLLM model string or ``external/<name>`` for the judge.
        emit_task: Where to write the blinded task and the judge prompt.
        task_file: An emitted task to read the judge's answer next to.
        seed: Seed of the shuffle of the texts.
        skip_if_none: Exit 0, and judge nothing, when the submission has nothing to judge.

    Raises:
        click.UsageError: Both modes are given, ``--task`` has no ``--judge-model``, or the
            task was not written from this submission.
    """
    from openinterpretability.agents.base import DEFAULT_MODEL
    from openinterpretability.agents.steering_judge import EffectAnswer, SteeringJudge
    from openinterpretability.scans.steering_effect import (
        SteeringEffectTask,
        concept_rate,
        effect_task,
        judge_texts,
    )

    if emit_task is not None and task_file is not None:
        raise click.UsageError("Give --emit-task or --task, not both.")
    if (submission := _load_or_skip(audit_file, skip_if_none)) is None:
        return
    slug = submission.identifier.slug
    # Step two: read the answer of the judge that read the emitted prompt.
    if task_file is not None:
        if not judge_model:
            raise click.UsageError("--judge-model is required with --task: name who answered.")
        task = SteeringEffectTask.model_validate_json(task_file.read_text())
        if task != effect_task(slug, submission.output_effect, submission.steering, task.seed):
            raise click.UsageError(f"{task_file} was not written from {audit_file}; emit it again.")
        answer = EffectAnswer.model_validate_json(_sibling(task_file, ANSWER_SUFFIX).read_text())
        _write(audit_file, submission, concept_rate(task, answer, judge_model))
        return
    # Step one writes the task for an agent. Else an LLM judges now.
    task = effect_task(slug, submission.output_effect, submission.steering, seed)
    if emit_task is not None:
        _emit(task, emit_task)
        return
    judge = SteeringJudge(judge_model or DEFAULT_MODEL)
    click.echo(f"Asking {judge.model} to judge {len(task.texts)} texts…", err=True)
    answer = judge.judge(task.output_effect, judge_texts(task))
    _write(audit_file, submission, concept_rate(task, answer, judge.model))
