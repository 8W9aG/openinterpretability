"""Private helper functions for :mod:`openinterpretability.cli.runs.cli_explain`."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import click


@contextmanager
def _quiet(on: bool) -> Iterator[None]:
    """Turn the stage lines and progress bars off while the block runs, when ``on`` (#5830).

    Args:
        on: ``--quiet``.

    Yields:
        Nothing. The quiet setting is put back as it was when the block ends.
    """
    from labinacan.progress import QUIET_ENV

    before = os.environ.get(QUIET_ENV)
    if on:
        os.environ[QUIET_ENV] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(QUIET_ENV, None)
        else:
            os.environ[QUIET_ENV] = before


def _default_corpus() -> Path:
    """The explain corpus (:func:`.explain_corpus.default_corpus`), as a click error if it fails.

    Returns:
        The corpus file.

    Raises:
        click.ClickException: The cache is off, or the build gives other bytes.
    """
    from openinterpretability.explain.explain_corpus import default_corpus

    try:
        return default_corpus(lambda line: click.echo(line, err=True))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _ask_to_spend(
    found, run, attempts: int, level: str, wiki_dir: Path, model: str, yes: bool
) -> None:
    """Say what the LLM steps will run and may cost, and ask to go on (#5830).

    Args:
        found: The analysis, whose plan says how many experiments the run may take.
        run: ``--run``: None for no run, 0 for no cap, else the cap.
        attempts: ``--max-attempts``.
        level: ``--level``; a narrated level calls the narrator.
        wiki_dir: The registry, for the estimate.
        model: The model's Hub name.
        yes: ``--yes``.
    """
    from openinterpretability.explain.running.explain_confirm import (
        NARRATED,
        confirm,
        estimate,
        warning,
    )

    experiments = 0
    if run is not None:
        needed = found.reach.get("experiments")
        experiments = len(found.planned.experiments) if needed is None else needed
        experiments = min(experiments, run) if run else experiments
    narrate = level in NARRATED
    confirm(warning(experiments, attempts, narrate, estimate(wiki_dir, model)), yes)


# The step of a multi-token answer that ``explain --answer`` is explaining, for its record.
answer_group: ContextVar = ContextVar("answer_group", default=None)


def answer_steps(tokenizer, prompt: str, answer: str) -> list[tuple[str, int]]:
    """One step per answer token: the prompt with the earlier answer tokens, and its token id.

    The model predicts answer token ``k`` at the last position of the prompt plus the first
    ``k - 1`` answer tokens (teacher forcing). So each step is one ordinary explanation at
    position -1 (#4597).

    A step's prompt is text, as its record keeps it, and the model tokenizes it again. That
    text must give the prompt's tokens and then the earlier answer tokens. If it does not,
    the step would explain another input than its record says, so the answer is refused.

    Args:
        tokenizer: Tokenizer with ``encode`` and ``decode``.
        prompt: The prompt, before any answer token.
        answer: The answer text. A leading space is kept, as the model reads it.

    Returns:
        ``(prompt of the step, token id)`` for each answer token, in order.

    Raises:
        click.BadParameter: The answer has no token, or the text of a step gives other tokens.

    Examples:
        >>> class Chars:  # one token per character
        ...     encode = lambda self, text, add_special_tokens=False: [ord(c) for c in text]
        ...     decode = lambda self, ids: "".join(map(chr, ids))
        >>> answer_steps(Chars(), "Go", " ab")
        [('Go', 32), ('Go ', 97), ('Go a', 98)]
    """
    ids = tokenizer.encode(answer, add_special_tokens=False)  # apart from the prompt's tokens
    if not ids:
        raise click.BadParameter(f"{answer!r} has no token", param_hint="--answer")
    steps = [(prompt + tokenizer.decode(ids[:k]), ids[k]) for k in range(len(ids))]
    before = tokenizer.encode(prompt, add_special_tokens=False)
    for k, (text, _) in enumerate(steps):
        if tokenizer.encode(text, add_special_tokens=False) != before + ids[:k]:
            raise click.BadParameter(
                f"step {k + 1} of {answer!r} can't be written as text: {text!r} gives other "
                "tokens than the prompt and the earlier answer tokens. If the prompt ends in "
                "a space, move the space to the start of the answer",
                param_hint="--answer",
            )
    return steps


def _answer(runner, token: str | int | None) -> int | None:
    """The answer token's id, or None for the model's top token.

    Args:
        runner: Loaded model runner providing the tokenizer.
        token: Single-token answer string, or ``None`` for the model's top token.
    """
    if token is None or isinstance(token, int):
        return token
    ids = runner.tokenizer.encode(token, add_special_tokens=False)
    if len(ids) != 1:
        raise click.BadParameter(f"{token!r} is {len(ids)} tokens, not one", param_hint="--token")
    return ids[0]


def _narrate(result, coverage, planned, model: str | None, answer: dict | None = None) -> dict:
    """The narrator's long form and paragraph, the evidence it read, and its checks (#3743).

    Args:
        result: Attribution result for the prompt and answer.
        coverage: Causal prompt-coverage measurements.
        planned: Planned unit and group experiments.
        model: Narrator model string, or ``None`` for the default model.
        answer: Optional answer-experiment result dictionary.
    """
    from openinterpretability.agents.base import DEFAULT_MODEL
    from openinterpretability.agents.narrator import Narrator
    from openinterpretability.core import costs
    from openinterpretability.explain.explain_narrate import check_citations, evidence

    ev = evidence(result, coverage, planned, answer=answer)
    narrator = Narrator(model or DEFAULT_MODEL)
    costs.reset()  # so that the costs below are the narrator's alone
    narrative = narrator.narrate(ev)
    return {
        "evidence": ev,
        "narrative": narrative.model_dump(),
        "narrator_model": narrator.model,
        "citations_not_in_evidence": check_citations(narrative, ev),
        "narrator_costs": costs.measured().model_dump(mode="json"),
    }


def _keep(record, home: Path, land: bool) -> None:
    """Land ``record`` as its own PR, or with ``--no-land`` write it under ``home`` (#4475).

    The record pins the commit that is checked out at ``home`` (#13678). The record is
    written under ``home`` before it lands, so a landing that fails loses nothing, the
    narration included (#5965). Once it lands, the copy goes, so a pull of the merged PR
    meets no untracked file.

    Args:
        record: Explanation record to save locally and optionally land as a PR.
        home: Registry root directory where the local copy is written first.
        land: Open and merge a PR for ``record`` when true, else keep locally.
    """
    from openinterpretability.checking.explanation_registry import registry_commit
    from openinterpretability.explain.running.explain_land import land_record, write_local
    from openinterpretability.loops.experiment_loop import LoopError

    if record.inputs is not None:  # pin the registry it read, for reproduce (#13678)
        pinned = record.inputs.model_copy(update={"registry_commit": registry_commit(home)})
        record = record.model_copy(update={"inputs": pinned})
    path = write_local(record, home)
    if not land:
        click.echo(f"Explanation → {path}")
        return
    try:
        url, merged = land_record(record)
    except (LoopError, click.ClickException) as exc:
        raise click.ClickException(
            f"the record didn't land ({exc}). It is kept at {path}: land it later with "
            f"`open-interpretability explain-share {path}`."
        ) from exc
    path.unlink(missing_ok=True)
    click.echo(f"Explanation → {url} ({'merged' if merged else 'left open'})")


def _explained_units(model: str, result) -> list:
    """The record's mechanism: the top units, then the top superpositions and circuits.

    Args:
        model: Hugging Face model repository name.
        result: Attribution result containing top poles and groups.
    """
    from openinterpretability.core.records.explanation_records import ExplainedUnit
    from openinterpretability.explain import HEAD, _slug

    total = result.total or 1.0  # Guard against zero total attribution when computing shares.
    units = []
    for u in result.poles:
        kind = "head" if u.pole == HEAD else "pole"
        units.append(
            ExplainedUnit(
                unit=u.label,
                slug=_slug(model, u.key),
                kind=kind,
                share=abs(u.attribution) / total,
                attribution=u.attribution,
                status=u.status,
                explanation=u.explanation,
                hub=u.hub,
            )
        )
    for g in result.groups[:10]:
        units.append(
            ExplainedUnit(
                unit=g.name,
                kind=g.kind,
                share=abs(g.attribution) / total,
                attribution=g.attribution,
                status=g.status,
                explanation=g.explanation,
            )
        )
    return units


def _record(
    model: str,
    result,
    coverage: dict,
    planned,
    told: dict,
    run=None,
    figures=None,
    target: float | None = None,
):
    """The explanation record (core/records/explanation_records.py), as the registry stands.

    Args:
        model: Hugging Face model repository name.
        result: Attribution result for the explained answer.
        coverage: Causal prompt-coverage measurements.
        planned: Planned experiments summary.
        told: Narrator output dictionary, or empty when not narrated.
        run: Run summary from ``--run``, or ``None`` if no run occurred.
        figures: Precomputed figure data attached to the record, or ``None``.
        target: Target causal coverage share for this explanation, or ``None``.
    """
    from datetime import UTC, datetime

    from openinterpretability import __version__
    from openinterpretability.core.records.explanation_records import ExplanationRecord, Narration
    from openinterpretability.explain.explain_narrate import spot_warnings

    units = _explained_units(model, result)
    narration = None
    if told:  # Only mechanism runs leave told empty without a narrator output.
        n = told["narrative"]
        narration = Narration(
            sections=n["sections"],
            paragraph=n["paragraph"],
            narrator_model=told["narrator_model"],
            citations_not_in_evidence=told["citations_not_in_evidence"],
        )
    return ExplanationRecord(
        model_name=model,
        prompt=result.prompt,
        position=result.position,
        answer=result.token,
        explained_share=result.verified_share,
        spot_warnings=spot_warnings(result),
        blocked_share=planned.blocked,
        prompt_coverage=coverage.get("coverage"),
        random_coverage=coverage.get("random"),
        raw_coverage=coverage.get("raw"),
        units=units,
        narration=narration,
        planned_experiments=len(planned.experiments),
        package_version=__version__,
        written=datetime.now(UTC),
        run=run,
        figures=figures,
        target=target,
        coverage_detail=ExplanationRecord.detail(coverage),
        answer_group=answer_group.get(),
    )
