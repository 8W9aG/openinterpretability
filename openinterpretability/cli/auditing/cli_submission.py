"""The steps of ``open-interpretability audit`` after the proposer answers.

The steps are counterfactuals, the Patchscope, steering, WordNet specificity and wiring
readouts, and writing the submission.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli.auditing.cli_evidence import with_costs
from openinterpretability.core.paths import DEFAULT_SUBMISSIONS_DIR


def read_patchscope(runner, submission):
    """Return the model's own reading of the unit's output direction.

    It runs after the proposer answers, so it can't steer the hypothesis. ``None`` for a
    head, which writes a subspace.

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit identifier.

    Returns:
        The ``PatchscopeReadout``, or ``None``.
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.patchscope import patchscope, write_direction
    from openinterpretability.harness.units import submission_unit

    direction = write_direction(runner, submission_unit(submission))
    if direction is None or runner.tokenizer is None:
        return None
    click.echo("Reading the output direction back through a Patchscope…", err=True)
    with costs.stage("patchscope"):
        return patchscope(runner, submission.identifier.layer, direction)


def read_prior_art(runner, submission):
    """Return published explanations of the unit, or of latents aligned with it.

    It runs after the proposer answers, so it can't steer the hypothesis. The reviewer
    sees it (:mod:`openinterpretability.scans.prior_art`).

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit identifier and metadata.

    Returns:
        The published explanations found, or ``None`` when the lookup is off.

    Examples:
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_PRIOR_ART", "off")
        >>> read_prior_art(None, None) is None
        True
    """
    from openinterpretability.scans.prior_art import enabled, find_prior_art

    if enabled():
        click.echo("Looking up prior art on Neuronpedia…", err=True)
    return find_prior_art(submission, runner)


def read_steering(runner, submission):
    """Return neutral prompts continued at baseline, with the unit ablated and clamped high.

    It also records texts steered to fixed next-token KLs, for the output score (#3211).
    The prompting baseline uses the submission's output effect (#5070). It runs after
    the proposer answers. A head has no "high" to clamp to, so it is pushed along its
    class-mean direction by multiples of σ instead (#5071). It gets no KL-calibrated texts.
    ``None`` for a head with no top examples.

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit identifier and ``max_activation``.

    Returns:
        The steering samples, or ``None``.
    """
    from openinterpretability.core import costs
    from openinterpretability.harness.kl_steering import kl_steered_texts
    from openinterpretability.harness.steering import steering_samples
    from openinterpretability.harness.steering_units.head import head_direction
    from openinterpretability.harness.units import HeadUnit, submission_unit

    unit = submission_unit(submission)
    if not submission.max_activation or runner.tokenizer is None:
        return None
    # A head has no max_activation to clamp to: ITI's σ along θ comes from the top examples.
    if isinstance(unit, HeadUnit):
        if not submission.top_examples:
            return None
        click.echo("Continuing neutral prompts with the head pushed and ablated…", err=True)
        theta, sigma = head_direction(runner, unit, submission.top_examples)
        with costs.stage("steering"):
            return steering_samples(
                runner, unit, sigma, output_effect=submission.output_effect, direction=theta
            )
    click.echo("Continuing neutral prompts with the unit clamped and ablated…", err=True)
    with costs.stage("steering"):
        samples = steering_samples(
            runner, unit, submission.max_activation, output_effect=submission.output_effect
        )
        calibrated = kl_steered_texts(runner, unit, submission.max_activation)
    return samples.model_copy(update={"kl_calibrated": calibrated})


def read_specificity(runner, submission, draft):
    """Return the unit on a WordNet category's held-out words against its siblings' words.

    The category is the draft's ``wordnet_synset``, or else the largest category of the
    peak words. It runs after the proposer answers. ``None`` without WordNet, without a
    category, or when either side has too few words.

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit, ``max_activation``, and ``top_examples``.
        draft: Proposer draft holding ``wordnet_synset``.

    Returns:
        The specificity readout, or ``None``.
    """
    from openinterpretability.core import costs
    from openinterpretability.corpora import wordnet
    from openinterpretability.harness.specificity import specificity
    from openinterpretability.harness.units import submission_unit

    lex = wordnet.lexicon()
    if lex is None or not submission.max_activation or runner.tokenizer is None:
        return None
    peaks = wordnet.peak_words(submission.top_examples)
    synset, source = draft.wordnet_synset, "proposer"
    if synset is not None and not lex.has(synset):
        click.echo(f"Skipping the WordNet check: no noun synset {synset!r}.", err=True)
        return None
    if synset is None:
        groups = wordnet.categorise(peaks, lex).groups
        if not groups:
            return None
        synset, source = groups[0].synset, "peak_words"
    click.echo(f"Measuring {synset} words against its sibling categories…", err=True)
    with costs.stage("specificity"):
        unit = submission_unit(submission)
        return specificity(runner, unit, lex, synset, source, submission.max_activation, peaks)


def read_wiring(runner, submission):
    """Return the unit's top connections by virtual weight.

    It runs after the proposer answers. ``None`` on an unsupported architecture.

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit identifier.

    Returns:
        The wiring readout, or ``None``.
    """
    from openinterpretability.core import costs
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.harness.wiring import weight_wiring

    click.echo("Reading the unit's wiring from the weights…", err=True)
    with costs.stage("wiring"):
        try:
            return weight_wiring(runner, submission_unit(submission))
        except ArchitectureNotSupportedError as exc:
            click.echo(f"Skipping wiring: {exc}", err=True)
            return None


def read_self_check(runner, submission, draft):
    """Return the proposer's measured self-check texts, re-measured on the model.

    It runs after the proposer answers and is never shown to the reviewer. ``None`` when
    the draft has no self-check texts, no max activation or no tokenizer.

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit and max activation.
        draft: Proposer draft holding ``self_checks``.

    Returns:
        A :class:`~openinterpretability.core.runtime.self_check.SelfCheck`, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> read_self_check(None, None, SimpleNamespace(self_checks=[])) is None
        True
    """
    from openinterpretability.core import costs
    from openinterpretability.core.runtime.self_check import measure_self_checks
    from openinterpretability.harness.units import submission_unit

    if not draft.self_checks or not submission.max_activation or runner.tokenizer is None:
        return None
    click.echo("Re-measuring the proposer's self-check texts…", err=True)
    with costs.stage("self_check"):
        unit = submission_unit(submission)
        return measure_self_checks(
            runner,
            unit,
            submission.max_activation,
            draft.self_checks,
            drafts_considered=draft.drafts_considered,
        )


def readouts(runner, submission, draft) -> dict:
    """The readouts taken after the proposer answers, by submission field.

    Args:
        runner: Loaded model hook runner.
        submission: Submission holding the unit, ``max_activation``, and ``top_examples``.
        draft: Proposer draft holding ``wordnet_synset`` and ``self_checks``.

    Returns:
        Each readout, or ``None`` for one that doesn't apply, keyed by its submission field.
    """
    return {
        "patchscope": read_patchscope(runner, submission),
        "steering": read_steering(runner, submission),
        "wordnet_specificity": read_specificity(runner, submission, draft),
        "wiring": read_wiring(runner, submission),
        "prior_art": read_prior_art(runner, submission),
        "self_check": read_self_check(runner, submission, draft),
    }


def _report_self_check(check) -> None:
    """Print the self-check shares and any gate or missing-check warnings.

    Args:
        check: The submission's :class:`~openinterpretability.core.runtime.self_check.SelfCheck`,
            or ``None``.
    """
    from openinterpretability.core.runtime.self_check import (
        format_self_check_summary,
        self_check_warnings,
    )

    if check is not None:
        click.echo(format_self_check_summary(check))
    for warning in self_check_warnings(check):
        click.echo(f"Warning: {warning}", err=True)


def write_submission(
    agent,
    draft,
    runner,
    evidence,
    superseded,
    out: Path | None,
    contributor: str | None = None,
    sister_file: Path | None = None,
) -> None:
    """Build the submission (counterfactuals, Patchscope, steering, specificity, wiring), write it.

    In a sister study (``sister_file``), the explanation is the sister's, word for word.

    Args:
        agent: Proposer agent that builds counterfactuals and the submission.
        draft: Proposer hypothesis draft.
        runner: Loaded model hook runner.
        evidence: Scan evidence for the unit.
        superseded: Earlier audit record that this submission revises, or ``None``.
        out: Destination JSON path, or ``None`` for the default submissions directory.
        contributor: Contributor name to record on the submission, or ``None``.
        sister_file: Path to a sister study record JSON file, or ``None``.

    Raises:
        click.UsageError: ``superseded`` is about another unit.
    """
    from openinterpretability.builder.archive.wiki import experiment_id
    from openinterpretability.core import costs
    from openinterpretability.crossmodel.sisters import sister_ref

    ident = evidence.identifier
    if superseded is not None and superseded.submission.identifier.slug != ident.slug:
        raise click.UsageError(
            f"--supersedes names an experiment on {superseded.submission.identifier}, "
            f"not on {ident}."
        )
    sister, draft = sister_draft(sister_file, ident, draft)
    refuse_without_effect(ident, draft, sister)
    submission = build_submission(agent, draft, runner, evidence)
    after = readouts(runner, submission, draft)
    # An evidence file carries the scan's costs; a one-step audit measured them here.
    provenance = with_costs(submission.provenance, costs.measured())
    revises = superseded and experiment_id(superseded)
    submission = submission.model_copy(
        update={
            "contributor": contributor,
            "opposite_pole": evidence.opposite_pole,
            "near_misses": evidence.near_misses,
            "claim": evidence.claim,
            "provenance": provenance,
            "supersedes": revises,
            "sister_of": sister and sister_ref(sister),
            **after,
        }
    )
    out = out or DEFAULT_SUBMISSIONS_DIR / f"{ident.slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(submission.model_dump_json(indent=2))
    click.echo(f"Hypothesis: {submission.natural_language_explanation}")
    if revises:
        click.echo(f"Supersedes: {revises} ({superseded.verdict.status})")
    if sister:
        click.echo(f"Sister study of: {submission.sister_of}")
    _report_self_check(submission.self_check)
    click.echo(f"Wrote {out}")


def refuse_repeat(explanation: str, slug: str, wiki_dir, superseded) -> None:
    """Raise ``click.ClickException`` when ``explanation`` repeats a REJECTED one on the unit.

    The check is :func:`openinterpretability.loops.repeat_check.find_repeat` (#8912). It runs
    before the submission is built, so a repeat costs no readouts and no review. When the
    wiki is skipped, there are no records to compare. When the sentence encoder can't
    load, the audit goes on with a warning: the check must not block an audit.

    Args:
        explanation: The draft's explanation.
        slug: The unit's slug.
        wiki_dir: The registry root, or ``''`` to skip the wiki.
        superseded: The record that the draft revises, or ``None``.

    Raises:
        click.ClickException: The explanation repeats a REJECTED explanation on the unit.

    Examples:
        With the wiki skipped, there is no record to compare:

        >>> refuse_repeat("Fires on months.", "m/L0/N1-positive", "", None)
    """
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.loops.repeat_check import find_repeat

    if _skip_wiki(wiki_dir):
        return
    try:
        repeat = find_repeat(explanation, slug, Path(wiki_dir), superseded)
    except OSError as exc:  # no network and no cached encoder
        click.echo(f"Skipping the repeat check: {exc}", err=True)
        return
    if repeat is not None:
        raise click.ClickException(
            f"This hypothesis repeats the REJECTED experiment {repeat.experiment} on {slug} "
            f"(cosine {repeat.cosine:.3f}). Write a hypothesis that addresses why that "
            "one failed, not the same idea again."
        )


def refuse_without_effect(ident, draft, sister) -> None:
    """Raise ``click.UsageError`` for a new pole or latent draft with no output effect.

    A sister study keeps the sister's effect, which an older record does not have.

    Args:
        ident: The unit that the draft is about.
        draft: The proposer's draft, which has ``output_effect``.
        sister: The sister record of a sister study, or ``None``. A sister study is not
            checked.

    Raises:
        click.UsageError: The draft is on a neuron pole or a latent, it is not a sister
            study, and it has no output effect.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> unit = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
        >>> refuse_without_effect(unit, SimpleNamespace(output_effect=None), None)
        Traceback (most recent call last):
        click.exceptions.UsageError: ...
    """
    from openinterpretability.core.analysis.steering import require_output_effect

    if sister is None:
        try:
            require_output_effect(ident, draft.output_effect)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc


def sister_draft(sister_file, ident, draft):
    """Return ``(sister record, draft)``.

    In a sister study, the draft has the sister's explanation, word for word. Otherwise
    the result is ``(None, draft)``.

    Args:
        sister_file: Path to the sister audit record JSON file, or ``None``.
        ident: Unit identifier of the current audit.
        draft: Proposer draft to update with the sister's explanation.

    Returns:
        The sister record, or ``None``, and the draft to use.

    Examples:
        >>> sister_draft(None, None, "the draft")
        (None, 'the draft')
    """
    from openinterpretability.cli.auditing.cli_evidence import load_sister

    if sister_file is None:
        return None, draft
    sister = load_sister(sister_file, ident)
    text = sister.submission.natural_language_explanation
    effect = sister.submission.output_effect
    return sister, draft.model_copy(update={"explanation": text, "output_effect": effect})


def build_submission(agent, draft, runner, evidence):
    """Build the submission from the proposer's draft, timed as the counterfactuals stage.

    Args:
        agent: Proposer agent that constructs the submission.
        draft: Proposer hypothesis draft.
        runner: Loaded model hook runner.
        evidence: Scan evidence for the unit.

    Returns:
        The submission that the agent built.

    Raises:
        click.ClickException: A counterfactual prompt can't be measured.
    """
    from openinterpretability.core import costs

    with costs.stage("counterfactuals"):
        try:
            return agent.build_submission(
                evidence.identifier,
                draft,
                runner=runner,
                examples=evidence.top_examples,
                histogram=evidence.activation_histogram,
                provenance=evidence.provenance,
                confounds=evidence.confounds,
                correlated=evidence.correlated_neurons,
                vocabulary_lens=evidence.vocabulary_lens,
                input_attribution=evidence.input_attribution,
                head_profile=evidence.head_profile,
                dictionary_profile=evidence.dictionary_profile,
                first_token_floor=evidence.first_token_floor,
                superposition_profile=evidence.superposition_profile,
                manifold=evidence.manifold,
            )
        except ValueError as exc:  # for example a one-token counterfactual prompt
            raise click.ClickException(f"Counterfactual: {exc}") from exc
