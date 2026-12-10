"""``open-interpretability review``: adversarially review a submission and post the experiment."""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import (
    cli,
    contributor_option,
    explanation_scores_option,
    recorded_model_option,
    wiki_option,
    with_model_options,
)
from openinterpretability.cli_review_helpers import _load_review_target
from openinterpretability.core.schemas import MAX_PROBES


@cli.command()
@click.option("--audit-file", default=None, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--evidence",
    "evidence_file",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Scan evidence JSON, with --hypothesis and --emit-prompt, for a mock review prompt.",
)
@click.option(
    "--hypothesis",
    "hypothesis_file",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="HypothesisDraft JSON, with --evidence and --emit-prompt, for a mock review prompt.",
)
@click.option(
    "--agent-model",
    default=None,
    callback=recorded_model_option,
    help="Reviewer. LiteLLM model string, or external/<name> to answer a prompt file. "
    "With --probes, the name recorded for whoever wrote them.",
)
@contributor_option("reviewer")
@click.option(
    "--n-probes", default=MAX_PROBES, show_default=True, type=click.IntRange(10, MAX_PROBES)
)
@click.option(
    "--emit-prompt",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the reviewer's prompt here, e.g. review.prompt.md (answer in "
    "review.probes.json), and exit. "
    "Loads no model, so the reviewer sees no probe activations.",
)
@click.option(
    "--probes",
    "probes_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="ProbeSet JSON answering --emit-prompt. No LLM is called.",
)
@click.option(
    "--check-probes",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="ProbeSet JSON to show its reviewer as the model's tokens (and, for a head, the "
    "token runs each probe repeats): writes <name>.check.prompt.md, answered by "
    "rewriting the same file, and exits. Loads only the tokenizer. When nothing in the "
    "check asks for a change, it writes no prompt and prints 'Token check skipped'.",
)
@click.option(
    "--full-snippets",
    is_flag=True,
    help="Show the reviewer whole scanned documents, without windowing or dropping "
    "near-duplicates: the prompt before trimming, for A/B comparison.",
)
@click.option(
    "--dictionary-latents",
    is_flag=True,
    help="Show the reviewer the published dictionary latents aligned with the pole "
    "(`open-interpretability crossref`) and their descriptions, fetched from Neuronpedia.",
)
@click.option(
    "--sisters/--no-sisters",
    default=True,
    show_default=True,
    help="Show the reviewer the pole's sister neurons in other models that this registry "
    "has studied (`open-interpretability sisters`), with their explanations.",
)
@click.option("--out", type=click.Path(path_type=Path), help="Also write the record here.")
@explanation_scores_option
@click.option(
    "--corpus",
    type=click.Path(exists=True, path_type=Path),
    help="Without --explanation-scores: the scan's corpus, to score the explanation on.",
)
@click.option(
    "--judge-model",
    callback=recorded_model_option,
    help="Without --explanation-scores: the judge (default: the reviewer).",
)
@wiki_option
@with_model_options
def verify(
    audit_file,
    evidence_file,
    hypothesis_file,
    agent_model,
    contributor,
    n_probes,
    emit_prompt,
    probes_file,
    check_probes,
    full_snippets,
    dictionary_latents,
    sisters,
    out,
    scores_file,
    corpus,
    judge_model,
    wiki_dir,
    device,
    dtype,
):
    """Adversarially review a submission and post it as a new experiment.

    Every review records explanation scores on held-out text (`open-interpretability score`). Pass
    them with --explanation-scores; in one step (no --probes), they are measured here.

    Args:
        audit_file: Submission or audit record JSON path, or ``None``.
        evidence_file: Scan evidence JSON path for a mock prompt, or ``None``.
        hypothesis_file: Hypothesis draft JSON path for a mock prompt, or ``None``.
        agent_model: Reviewer LiteLLM model string or ``external/<name>``.
        contributor: Contributor handle recorded on the verdict.
        n_probes: Number of adversarial probes to generate.
        emit_prompt: Output path for the reviewer prompt before exiting.
        probes_file: ProbeSet JSON file answering ``--emit-prompt``.
        check_probes: ProbeSet JSON file to emit a token check prompt for.
        full_snippets: Show full scanned documents without windowing.
        dictionary_latents: Include aligned Neuronpedia latents in the prompt.
        sisters: Include studied sister neurons in the prompt.
        out: Extra output path to write the audit record to.
        scores_file: Precomputed explanation scores JSON path.
        corpus: Scan corpus path for scoring without ``--explanation-scores``.
        judge_model: Judge model override for scoring, or ``None``.
        wiki_dir: Registry wiki directory.
        device: Compute device name.
        dtype: Torch dtype string for model weights.
    """
    from openinterpretability.agents.base import DEFAULT_MODEL
    from openinterpretability.agents.reviewer import ReviewerAgent
    from openinterpretability.cli import _add_costs, _write_copy, _write_wiki
    from openinterpretability.cli_score import load_scores
    from openinterpretability.core.schemas import AuditRecord

    submission = _load_review_target(audit_file, evidence_file, hypothesis_file, emit_prompt)
    latents = aligned_latents_text(submission, wiki_dir) if dictionary_latents else ""
    tested = [submission.sister_of.rsplit("/", 1)[0]] if submission.sister_of else []
    latents += sisters_text(submission.identifier, wiki_dir, "reviewer", tested) if sisters else ""
    if emit_prompt is not None:
        write_review_prompt(submission, emit_prompt, n_probes, full_snippets, latents)
        return
    if check_probes is not None:
        write_token_check(submission, check_probes)
        return
    inverse = submission.claim == "inverse"  # no explanation scores (inverse_claims.py)
    check_review_options(wiki_dir, out, probes_file, agent_model, scores_file, corpus, inverse)
    scores = load_scores(scores_file, submission)
    reviewer = ReviewerAgent(agent_model or DEFAULT_MODEL)
    warn_self_review(reviewer.model, submission)
    probes, runner, scores = _probes_and_scores(
        reviewer, submission, probes_file, (n_probes, full_snippets, latents),
        scores, inverse, corpus, judge_model, (device, dtype),
    )  # fmt: skip
    warn_unequal_lengths(probes, runner, submission)
    verdict = reviewer.review(submission, runner, probes=probes)
    # The scores' costs move into the record's provenance with everything else.
    scored = scores and scores.costs
    scores = scores and scores.model_copy(update={"costs": None})
    verdict = verdict.model_copy(update={"explanation_scores": scores, "contributor": contributor})

    record = AuditRecord(submission=_add_costs(submission, scored), verdict=verdict)
    click.echo(f"{verdict.status} (confidence {verdict.confidence_score:.2f}) — {verdict.notes}")
    _write_copy(record, out)
    _write_wiki(record, wiki_dir, kind="review")


def _probes_and_scores(
    reviewer, submission, probes_file, probe_opts, scores, inverse: bool, corpus, judge_model, hw
):
    """Get reviewer probes, runner and explanation scores, overlapping LLM work (#8211).

    Args:
        reviewer: Reviewer agent instance.
        submission: Submission under review.
        probes_file: Existing probes JSON path, or ``None`` for an API review.
        probe_opts: Tuple of ``(n_probes, full_snippets, latents)``.
        scores: Precomputed explanation scores, or ``None``.
        inverse: Whether the submission is an inverse claim.
        corpus: Scan corpus path used when scoring in one step.
        judge_model: Optional override model for the judge.
        hw: Tuple of ``(device, dtype)`` for loading the runner.

    Returns:
        Tuple of ``(probes, runner, scores)``.
    """
    from concurrent.futures import ThreadPoolExecutor

    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.cli_score import score_submission

    n_probes, full_snippets, latents = probe_opts
    device, dtype = hw
    if scores is None and not inverse:  # one step: score beside the reviewer (#8211)
        with ThreadPoolExecutor() as pool:
            probes_job = pool.submit(
                review_probes, reviewer, submission, probes_file, n_probes, full_snippets, latents
            )
            runner = _load_unit_runner(submission.identifier, device, dtype)
            scores = score_submission(runner, submission, corpus, judge_model or reviewer.model)
            return probes_job.result(), runner, scores
    probes = review_probes(reviewer, submission, probes_file, n_probes, full_snippets, latents)
    return probes, _load_unit_runner(submission.identifier, device, dtype), scores


def load_submission(audit_file: Path):
    """The submission in ``audit_file``, or the one an existing audit record re-reviews.

    Args:
        audit_file: Path to a submission or audit record JSON file.
    """
    from openinterpretability.cli import _clear_costs
    from openinterpretability.core.schemas import AuditRecord, NeuronAuditSubmission

    raw = audit_file.read_text()
    if "submission" in json.loads(raw):  # an existing audit record: re-review its submission
        submission = AuditRecord.model_validate_json(raw).submission
        return _clear_costs(submission)  # its audit belonged to another experiment
    return NeuronAuditSubmission.model_validate_json(raw)


def sisters_text(identifier, wiki_dir, role: str, exclude=()) -> str:
    """Return the agent's section on the unit's studied sister neurons.

    Returns "" if there are none. ``exclude`` leaves out the pole that a sister study tests.

    Args:
        identifier: Unit identifier whose sister neurons to fetch.
        wiki_dir: Registry wiki directory.
        role: Agent role label for the formatted section.
        exclude: Sister pole slugs to omit from the output.
    """
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.sisters import sister_context

    if _skip_wiki(wiki_dir):
        return ""
    text = sister_context(identifier, wiki_dir, role, exclude=exclude)
    if text:
        click.echo(f"Showing the {role} {text.count(chr(10)) - 1} studied sister neurons", err=True)
    return text


def partners_text(evidence, wiki_dir) -> str:
    """The proposer's section on the unit's co-activating partners (#3240), or "".

    Args:
        evidence: Scan evidence containing the unit and correlated neurons.
        wiki_dir: Registry wiki directory.
    """
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.partner_context import partner_context

    wiki = None if _skip_wiki(wiki_dir) else wiki_dir
    return partner_context(evidence.identifier, evidence.correlated_neurons, wiki)


def aligned_latents_text(submission, wiki_dir) -> str:
    """The reviewer's section on aligned dictionary latents, or "" if there are none.

    Args:
        submission: Submission whose aligned dictionary latents to load.
        wiki_dir: Registry wiki directory.
    """
    from openinterpretability.builder.wiki import load_archive
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.crossref import describe, format_for_reviewer, load_rows
    from openinterpretability.crossref import registry_explanations as explanations

    rows = load_rows().get(submission.identifier.slug)
    if not rows:
        click.echo(f"warning: no aligned latents for {submission.identifier.slug}", err=True)
        return ""
    registry = {} if _skip_wiki(wiki_dir) else explanations(load_archive(wiki_dir))
    return format_for_reviewer(describe(rows, registry))


def write_review_prompt(
    submission, emit_prompt: Path, n_probes: int, full_snippets: bool, latents: str = ""
):
    """Write the reviewer's prompt for ``submission`` to ``emit_prompt``.

    Args:
        submission: Submission under review.
        emit_prompt: Destination path for the Markdown prompt.
        n_probes: Target number of adversarial probes.
        full_snippets: Include full scanned documents without windowing.
        latents: Preformatted related-neuron context text.
    """
    from openinterpretability.agents.reviewer import ProbeSet, ReviewerAgent
    from openinterpretability.cli_evidence import answer_path
    from openinterpretability.core.paths import PROBES_SUFFIX

    answer = answer_path(emit_prompt, PROBES_SUFFIX)
    task = ReviewerAgent.probe_prompt(submission, n_probes, full_snippets, latents)
    emit_prompt.parent.mkdir(parents=True, exist_ok=True)
    emit_prompt.write_text(ReviewerAgent.render_prompt(ProbeSet, task, answer))
    click.echo(f"Reviewer prompt: {emit_prompt} (answer in {answer})")


def write_token_check(submission, check_probes: Path):
    """Write a prompt that shows the reviewer how its probes tokenize.

    Args:
        submission: Submission under review.
        check_probes: Path to the ProbeSet JSON file to tokenize.
    """
    from transformers import AutoTokenizer

    from openinterpretability.agents import token_check
    from openinterpretability.agents.label_flags import flag_probes, record_skip
    from openinterpretability.agents.reviewer import ProbeSet, ReviewerAgent

    probes = ProbeSet.model_validate_json(check_probes.read_text()).probes
    revision = submission.provenance and submission.provenance.model_revision
    tokenizer = AutoTokenizer.from_pretrained(submission.identifier.model_name, revision=revision)
    explanation = submission.natural_language_explanation
    flags = flag_probes(check_probes, explanation, probes, submission.identifier.noun)
    if flags is not None:
        click.echo(f"Jev flags {sum(flags)} of {len(probes)} labels for a full check", err=True)
    prompt = token_check.prompt_path(check_probes)
    if reason := token_check.skip_reason(submission, probes, tokenizer, flags):
        # No prompt is left, so a runner sees that no reviewer round is due (#9225).
        prompt.unlink(missing_ok=True)
        record_skip(check_probes, reason)
        click.echo(f"{token_check.SKIPPED}: {reason}. Send the reviewer nothing.")
        return
    task = ReviewerAgent.token_check_prompt(submission, probes, tokenizer, flags)
    prompt.write_text(ReviewerAgent.render_prompt(ProbeSet, task, check_probes))
    click.echo(f"Token check: {prompt} (answer by rewriting {check_probes})")


def check_review_options(wiki_dir, out, probes_file, agent_model, scores_file, corpus,
                         inverse: bool = False) -> None:  # fmt: skip
    """Reject review options that do not go together, before any model loads.

    An inverse claim needs no explanation scores: their judges label activity, not quiet.

    Args:
        wiki_dir: Registry wiki directory, or empty string to skip.
        out: Extra record output path, or ``None``.
        probes_file: External probes JSON path, or ``None``.
        agent_model: Reviewer model string, or ``None``.
        scores_file: Precomputed explanation scores path, or ``None``.
        corpus: Scan corpus path, or ``None``.
        inverse: Skip explanation score checks for an inverse claim.
    """
    from openinterpretability.cli import _skip_wiki

    if _skip_wiki(wiki_dir) and out is None:
        raise click.UsageError("--out is required when --wiki-dir '' skips the registry.")
    if probes_file is not None and not agent_model:
        raise click.UsageError(
            "--agent-model is required with --probes: name the model that wrote them."
        )
    if not inverse and scores_file is None and (probes_file is not None or corpus is None):
        raise click.UsageError(
            "--explanation-scores is required (from `open-interpretability score`, "
            "docs/PROTOCOL.md §4); "
            "without --probes, --corpus <the scan's corpus> also works."
        )


def refuse_unisolated(probes_file: Path) -> None:
    """Stop if the usage file of ``probes_file`` says that the reviewer read blocked paths.

    ``open-interpretability usage`` writes that list from the reviewer's transcript
    (``openinterpretability/core/isolation.py``). With no usage file, nothing is checked.

    Args:
        probes_file: External probes JSON path whose usage file to inspect.
    """
    from openinterpretability.core.costs import ExternalUsage, usage_path

    if not (usage_file := usage_path(probes_file)).exists():
        return
    read = ExternalUsage.model_validate_json(usage_file.read_text()).forbidden_reads
    if read:
        raise click.ClickException(
            f"The reviewer that wrote {probes_file} read blocked paths ({', '.join(read)}). "
            "They can hold probe activations (docs/PROTOCOL.md §2). Ask a new reviewer."
        )


def warn_self_review(reviewer_model: str, submission) -> None:
    """Warn when the reviewer model also proposed the hypothesis.

    Args:
        reviewer_model: Model identifier of the reviewer.
        submission: Submission holding the proposer model name.
    """
    from openinterpretability.core.agent_names import same_agent

    if same_agent(reviewer_model, submission.submitting_agent_model):
        click.echo(
            f"warning: {reviewer_model} both proposed and reviewed this, so the review is not "
            "independent. It will be recorded and badged as self-reviewed; a different "
            "reviewer model is preferred (docs/PROTOCOL.md §2).",
            err=True,
        )


def warn_unequal_lengths(probes, runner, submission) -> None:
    """Warn when the probe groups differ in length, as advice and not a gate (issue #3525).

    Args:
        probes: Adversarial probes to measure token lengths on.
        runner: Model runner providing the tokenizer.
        submission: Submission under review.
    """
    from openinterpretability.harness.confounds import length_warning

    if runner.tokenizer is None:
        return
    unequal = length_warning(probes, runner.tokenizer, bool(submission.first_token_floor))
    if unequal:
        click.echo(f"warning: {unequal}", err=True)


def review_probes(
    reviewer, submission, probes_file, n_probes: int, full_snippets: bool, latents: str = ""
):
    """The probes in ``probes_file`` (an external reviewer's), or the reviewer LLM's.

    Args:
        reviewer: Reviewer agent instance.
        submission: Submission under review.
        probes_file: External ProbeSet JSON path, or ``None`` to call the LLM.
        n_probes: Number of probes to generate when calling the LLM.
        full_snippets: Include full scanned documents without windowing.
        latents: Preformatted related-neuron context text.
    """
    from openinterpretability.agents.label_flags import close_round
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.core import costs
    from openinterpretability.core.paths import PROBES_SUFFIX, PROMPT_SUFFIX

    if probes_file is not None:
        probes = ProbeSet.model_validate_json(probes_file.read_text()).probes
        refuse_unisolated(probes_file)
        if (counts := close_round(probes_file, probes)) is not None:
            click.echo(
                f"Token check: the reviewer changed {counts['changed']} probes, "
                f"{counts['flagged_changed']} of the {counts['flagged']} that Jev flagged",
                err=True,
            )
        # --emit-prompt review.prompt.md is answered in review.probes.json.
        stem = probes_file.name.removesuffix(PROBES_SUFFIX)
        prompt_file = probes_file.with_name(stem + PROMPT_SUFFIX)
        costs.add_external("reviewer", reviewer.model, prompt_file, probes_file)
        return probes
    click.echo(f"Generating {n_probes} adversarial probes with {reviewer.model}…", err=True)
    return reviewer.generate_probes(
        submission, n=n_probes, full_snippets=full_snippets, related=latents
    ).probes


cli.add_command(verify, name="review")
