"""Private helpers for ``openinterpretability.cli_score``."""

from __future__ import annotations

import secrets
from pathlib import Path

import click


def _sibling(task_path: Path, suffix: str) -> Path:
    """``score.task.json`` -> ``score<suffix>``.

    Args:
        task_path: Path to the emitted scoring task file.
        suffix: Replacement suffix to append to the task stem.
    """
    return task_path.with_name(task_path.name.removesuffix(".json").removesuffix(".task") + suffix)


def _threshold(submission) -> float:
    """Compute the active-window activation threshold for ``submission``.

    Args:
        submission: Submission holding ``max_activation``.
    """
    from openinterpretability.core.schemas import ReviewPolicy

    if not submission.max_activation:
        raise click.ClickException("the submission has no max_activation; rescan it first.")
    return ReviewPolicy().activation_threshold * submission.max_activation


def _draw_task(  # long-function: one ScoringTask with a field for each part of the draw
    runner,
    submission,
    corpus,
    seed,
    window_tokens,
    quantiles,
    per_quantile,
    cap,
    controls=False,
    importance=False,
):
    """Sample held-out windows and build a ``ScoringTask`` for ``submission``.

    Args:
        runner: Loaded hook runner for the unit's model.
        submission: Submission holding the unit and explanation to score.
        corpus: Corpus file to draw held-out windows from, or ``None``.
        seed: Random seed for drawing windows, or ``None`` for a random seed.
        window_tokens: Number of tokens per held-out window.
        quantiles: Number of activation quantile bins for sampling.
        per_quantile: Active windows sampled per quantile bin for each task.
        cap: Maximum candidate windows to scan from the corpus.
        controls: Include empty and decoy-unit control tasks when true.
        importance: Draw detection's inactive windows by importance when true (#3595).
    """
    from openinterpretability.agents.judge import ScoringTask
    from openinterpretability.cli_evidence import read_corpus
    from openinterpretability.harness.scoring.explanation_scores import DECOYS
    from openinterpretability.score_controls import control_tasks

    texts, corpus_name, corpus_sha, _ = read_corpus(corpus)
    seed = secrets.randbits(32) if seed is None else seed
    threshold = _threshold(submission)
    submission = _with_first_token_floor(runner, submission)
    click.echo(f"Measuring held-out {window_tokens}-token windows (seed {seed})…", err=True)
    sample = _sample(
        runner,
        texts,
        submission,
        threshold,
        seed,
        window_tokens,
        cap,
        quantiles,
        per_quantile,
        importance,
    )
    windows = _task_windows
    return ScoringTask(
        identifier=submission.identifier,
        head_profile=submission.head_profile,
        dictionary_profile=submission.dictionary_profile,
        superposition_profile=submission.superposition_profile,
        first_token_floor=submission.first_token_floor,
        explanation=submission.natural_language_explanation,
        threshold=threshold,
        window_tokens=window_tokens,
        quantiles=quantiles,
        quantile_edges=sample.quantile_edges,
        seed=seed,
        corpus=corpus_name,
        corpus_sha256=corpus_sha,
        candidate_windows=sample.candidate_windows,
        active_windows=sample.active_windows,
        detection=windows(sample.detection),
        fuzzing=windows(sample.fuzzing),
        controls=control_tasks(submission.identifier.slug, seed) if controls else [],
        fuzzing_decoys=DECOYS,
        inactive_sampling=sample.inactive_sampling,
    )


def _near_miss_texts(submission) -> list[str]:
    """Return the mined near-miss texts shown to the proposer for ``submission`` (#15369).

    Args:
        submission: Submission holding optional ``near_misses``.

    Returns:
        Texts of all inactive and weak near misses, or an empty list when none exist.
    """
    mined = submission.near_misses
    if mined is None:
        return []
    return [m.example.text for m in (*mined.inactive, *mined.weak)]


def _sample(
    runner,
    texts,
    submission,
    threshold,
    seed,
    window_tokens,
    cap,
    quantiles,
    per_quantile,
    importance=False,
):
    """Held-out windows of the corpus, leaving out the top examples.

    Args:
        runner: Loaded hook runner for the unit's model.
        texts: Corpus texts to draw held-out windows from.
        submission: Submission holding top examples to exclude from sampling.
        threshold: Activation threshold defining an active window.
        seed: Random seed for drawing windows.
        window_tokens: Number of tokens per held-out window.
        cap: Maximum candidate windows to scan from ``texts``.
        quantiles: Number of activation quantile bins for sampling.
        per_quantile: Active windows sampled per quantile bin for each task.
        importance: Draw detection's inactive windows by importance when true (#3595).
    """
    from functools import partial

    from openinterpretability.core import costs
    from openinterpretability.harness.scoring.explanation_scores import (
        DEFAULT_EMBEDDING_MODEL,
        embedding_similarities,
        sample_heldout,
    )
    from openinterpretability.harness.scoring.importance_sampling import importance_sampling
    from openinterpretability.harness.units import submission_unit

    proxy, label = None, "uniform"
    if importance:
        explanation = submission.natural_language_explanation
        proxy = partial(embedding_similarities, DEFAULT_EMBEDDING_MODEL, explanation)
        label = importance_sampling(DEFAULT_EMBEDDING_MODEL)

    try:
        with costs.stage("heldout_windows"):
            return sample_heldout(
                runner,
                texts,
                submission_unit(submission),
                threshold,
                seed=seed,
                exclude=[e.text for e in submission.top_examples],
                exclude_windows=_near_miss_texts(submission),
                window_tokens=window_tokens,
                max_windows=cap,
                quantiles=quantiles,
                per_quantile=per_quantile,
                inactive_proxy=proxy,
                inactive_sampling=label,
            )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _with_first_token_floor(runner, submission):
    """Return ``submission`` with its first-token floor set.

    A record from before protocol 0.8 has no floor, so judge it as a review does.

    Args:
        runner: Loaded hook runner for the unit's model.
        submission: Submission to backfill when ``first_token_floor`` is ``None``.
    """
    if submission.first_token_floor is not None:
        return submission
    from functools import partial

    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.scanning.scan import has_first_token_floor
    from openinterpretability.harness.units import submission_unit

    read = partial(submission_unit(submission).strengths, runner)
    floor = has_first_token_floor(runner, read, submission.max_activation, ReviewPolicy())
    return submission.model_copy(update={"first_token_floor": floor})


def _task_windows(ws):
    """Convert sampled windows into ``TaskWindow`` objects.

    Args:
        ws: Sampled held-out window objects.
    """
    from openinterpretability.agents.judge import TaskWindow

    return [
        TaskWindow(text=w.text, tokens=w.tokens, highlighted=list(w.highlighted), weight=w.weight)
        for w in ws
    ]


def _write_task(task, path: Path) -> None:
    """Write ``task`` and its judge prompt files next to ``path``.

    Args:
        task: Scoring task to serialize.
        path: Destination JSON path for the scoring task.
    """
    from openinterpretability.agents.judge import DetectionAnswer, ExplanationJudge, FuzzingAnswer

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(task.model_dump_json(indent=2))
    click.echo(f"Wrote {path} ({len(task.detection)} detection, {len(task.fuzzing)} fuzzing)")
    if not task.active_windows:
        click.echo("No held-out window is active: detection scores false positives only.")
    for kind, model, prompt in [
        ("detection", DetectionAnswer, ExplanationJudge.detection_prompt),
        ("fuzzing", FuzzingAnswer, ExplanationJudge.fuzzing_prompt),
    ]:
        if not getattr(task, kind):
            continue
        prompt_path, answer = _sibling(path, f".{kind}.prompt.md"), _sibling(path, f".{kind}.json")
        text = prompt(task.explanation, getattr(task, kind), _noun(task.identifier))
        prompt_path.write_text(ExplanationJudge.render_prompt(model, text, answer))
        click.echo(f"Judge prompt: {prompt_path} (answer in {answer})")
    if task.controls:
        from openinterpretability.score_controls import write_prompts

        write_prompts(task, path, _noun(task.identifier))
        click.echo(f"Control prompts: {len(task.controls)} controls, next to {path}")


def _score_task(task, runner, detection, fuzzing, judge_model, embedding_model, controls=()):
    """Score judge answers, compute embeddings, and measure ``task`` on the model.

    Args:
        task: Scoring task holding held-out windows and metadata.
        runner: Loaded hook runner for the unit's model.
        detection: Judge answers for the detection windows.
        fuzzing: Judge answers for the fuzzing windows.
        judge_model: Judge model name to record on the scores.
        embedding_model: Hugging Face sentence encoder name, or ``""`` to skip.
        controls: Scored control-task results to record.
    """
    from openinterpretability.core import costs
    from openinterpretability.core.analysis.explanation import ExplanationScores
    from openinterpretability.harness.scoring.explanation_scores import embedding_similarities
    from openinterpretability.harness.units import submission_unit

    det, fuz, det_probs, fuz_probs = _read_answers(task, detection, fuzzing)
    sims = [None] * len(task.detection)
    if embedding_model:
        click.echo(f"Embedding the explanation and windows with {embedding_model}…", err=True)
        with costs.stage("embedding"):
            sims = embedding_similarities(
                embedding_model, task.explanation, [w.text for w in task.detection]
            )
    scores = ExplanationScores(
        slug=task.identifier.slug,
        explanation=task.explanation,
        threshold=task.threshold,
        window_tokens=task.window_tokens,
        quantiles=task.quantiles,
        quantile_edges=task.quantile_edges,
        seed=task.seed,
        corpus=task.corpus,
        corpus_sha256=task.corpus_sha256,
        candidate_windows=task.candidate_windows,
        active_windows=task.active_windows,
        judge_model=judge_model,
        embedding_model=embedding_model or None,
        detection_windows=_unmeasured(task.detection, det, sims, det_probs),
        fuzzing_windows=_unmeasured(task.fuzzing, fuz, [None] * len(task.fuzzing), fuz_probs),
        controls=list(controls),
        fuzzing_decoys=task.fuzzing_decoys,
        inactive_sampling=task.inactive_sampling,
    )
    return _measure(scores, runner, submission_unit(task))


def _measure(scores, runner, unit):
    """Measure the windows again, then scrub the judged detection windows (#3210).

    Args:
        scores: Scores whose windows have the judge's answers but no activations yet.
        runner: The hook runner of the unit's model.
        unit: The scored unit.

    Returns:
        The scores with measured windows, labels and the ``scrubbing`` result.
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.patching.scrubbing import causal_scrub
    from openinterpretability.harness.scoring.explanation_scores import remeasure

    with costs.stage("remeasure"):
        scores = remeasure(scores, runner, unit)
    with costs.stage("scrubbing"):
        scrub = causal_scrub(runner, unit, scores.detection_windows, scores.seed)
    return scores.model_copy(update={"scrubbing": scrub})


def _read_answers(task, detection, fuzzing):
    """The judge's yes/no answers and probabilities for each window of ``task``.

    Args:
        task: Scoring task holding the detection and fuzzing windows.
        detection: Judge answers for the detection windows.
        fuzzing: Judge answers for the fuzzing windows.

    Returns:
        Detection answers, fuzzing answers, detection probabilities, fuzzing probabilities.

    Raises:
        click.ClickException: When an answer names a text that does not exist, or gives
            probabilities for another number of texts.
    """
    from openinterpretability.agents.judge import answered

    try:
        return (
            answered(detection.active, len(task.detection), "detection"),
            answered(fuzzing.correct, len(task.fuzzing), "fuzzing"),
            _probabilities(detection, len(task.detection), "detection"),
            _probabilities(fuzzing, len(task.fuzzing), "fuzzing"),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _probabilities(answer, count: int, what: str) -> list[float | None]:
    """The judge's probability for each window, or ``None`` for each when it gave none.

    Args:
        answer: A ``DetectionAnswer`` or ``FuzzingAnswer``.
        count: Number of windows in the task.
        what: Task name included in the error message.

    Raises:
        ValueError: When the answer gives probabilities for another number of windows.

    Examples:
        >>> from openinterpretability.agents.judge import DetectionAnswer
        >>> _probabilities(DetectionAnswer(active=[], probabilities=[0.5]), 1, "detection")
        [0.5]
        >>> _probabilities(DetectionAnswer(active=[]), 2, "detection")
        [None, None]
    """
    if answer.probabilities is None:
        return [None] * count
    if len(answer.probabilities) != count:
        raise ValueError(
            f"{what} answer gives {len(answer.probabilities)} probabilities, "
            f"but there are {count} texts"
        )
    return list(answer.probabilities)


def _unmeasured(windows, answers, similarities, probabilities):
    """Build unmeasured ``ScoredWindow`` objects from judge answers.

    ``remeasure`` fills the activations and labels later.

    Args:
        windows: Task windows presented to the judge.
        answers: Boolean judge predictions aligned with ``windows``.
        similarities: Cosine similarities aligned with ``windows``, or ``None`` entries.
        probabilities: Judge probabilities aligned with ``windows``, or ``None`` entries.
    """
    from openinterpretability.core.analysis.explanation import ScoredWindow

    return [
        ScoredWindow(
            text=w.text,
            tokens=w.tokens,
            activations=[],
            highlighted=w.highlighted,
            label=False,  # re-derived from a fresh measurement below
            judged=a,
            similarity=s,
            weight=w.weight,
            probability=p,
        )
        for w, a, s, p in zip(windows, answers, similarities, probabilities, strict=True)
    ]


def _noun(identifier) -> str:
    """Return the display noun for ``identifier``.

    Args:
        identifier: Unit identifier whose noun to return.
    """
    return identifier.noun


def _summary(scores) -> str:
    """Format a human-readable summary of ``scores``.

    Args:
        scores: Computed explanation scores to summarize.
    """

    def judged(s):
        """Format balanced accuracy, TPR, and FPR for one judged split.

        Args:
            s: Split score summary, or ``None`` when absent.
        """
        if s is None:
            return "—"
        weighted = s.weighted_specificity
        extra = "" if weighted is None else f", weighted specificity {_num(weighted)}"
        extra += "" if s.auroc is None else f", AUROC {_num(s.auroc)}"
        return (
            f"{s.balanced_accuracy:.2f} (TPR {_num(s.true_positive_rate)}, "
            f"FPR {_num(s.false_positive_rate)}{extra})"
        )

    from openinterpretability.score_controls import gap_summary

    line = (
        f"Detection {judged(scores.detection)} · fuzzing {judged(scores.fuzzing)} · "
        f"embedding AUROC {_num(scores.embedding_auroc)} · "
        f"{scores.active_windows}/{scores.candidate_windows} held-out windows active"
    )
    rules = scores.rule_baseline
    if rules:
        best = ", ".join(f"{k} {v:.2f}" for k, v in sorted(rules.items()))
        line += f"\nExplanation-free rules (upper bounds): {best}"
    scrub = scores.scrubbing
    if scrub is not None:
        line += (
            f"\nCausal scrubbing KL ({scrub.targets} windows): same label "
            f"{scrub.same_kl:.4f} · simulated {scrub.simulated_kl:.4f} · "
            f"other label {scrub.different_kl:.4f}"
        )
    return line + ("\n" + gap_summary(scores) if scores.controls else "")


def _num(value: float | None) -> str:
    """Format ``value`` to two decimal places, or return an em dash for ``None``.

    Args:
        value: Numeric metric to format, or ``None``.
    """
    return "—" if value is None else f"{value:.2f}"
