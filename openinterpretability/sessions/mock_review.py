"""Mock-reviewer helpers for pre-submission proposer checks (#9212).

Before submitting a draft, the driving session runs a ``neuron-reviewer`` subagent on
Haiku. The mock reviewer writes hard negatives and holdouts from the draft and scan
evidence, with no activations. The driving session measures those probes with
``open-interpretability measure --probes``. The proposer revises for at most two rounds,
and ``provenance.costs`` records the mock reviewer's model and usage. Mock probes never
enter the submission or the real review.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from openinterpretability.answers.inverse_claims import probe_kind
from openinterpretability.core.paths import PROBES_SUFFIX, PROMPT_SUFFIX
from openinterpretability.core.stats import balanced_accuracy, effective_counts

if TYPE_CHECKING:
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.agents.reviewer import AdversarialProbe
    from openinterpretability.core.schemas import (
        NeuronAuditSubmission,
        ReviewPolicy,
        ScanEvidence,
    )

MAX_MOCK_REVIEW_ROUNDS = 2
"""The most mock-reviewer rounds run before submitting a draft (#9212)."""

MOCK_REVIEWER_MODEL = "haiku"
"""The default subagent model alias for the mock reviewer (#9212)."""

MOCK_REVIEWER_ROLE = "mock_reviewer"
"""The agent role recorded in ``provenance.costs`` for mock-review calls (#9212)."""

MOCK_SUBDIR = "mock"
"""Subdirectory under an experiment's exchange folder holding mock-review files."""


def _fmt_rate(value: float | None) -> str:
    """Format an optional rate to two decimals, or ``"n/a"`` when missing.

    Args:
        value: A rate between 0 and 1, or ``None``.

    Returns:
        Formatted rate string.
    """
    return "n/a" if value is None else f"{value:.2f}"


def draft_submission(evidence: ScanEvidence, draft: HypothesisDraft) -> NeuronAuditSubmission:
    """Build an unmeasured submission from ``evidence`` and ``draft`` for a mock review prompt.

    Loads no model and runs no post-proposer readouts. Preserves ``evidence.claim`` and
    any unit profile so :func:`openinterpretability.agents.reviewer.ReviewerAgent.probe_prompt`
    formats the exact prompt that ``review --emit-prompt`` builds.

    Args:
        evidence: Scan evidence for the unit.
        draft: Candidate hypothesis draft to test.

    Returns:
        An unmeasured :class:`~openinterpretability.core.schemas.NeuronAuditSubmission`.

    Raises:
        click.ClickException: When ``draft`` has no edited counterfactual pairs.

    Examples:
        >>> from openinterpretability.agents.proposer import CounterfactualDraft, HypothesisDraft
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> from openinterpretability.core.schemas import ScanEvidence
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
        >>> ev = ScanEvidence(identifier=ident, top_examples=[])
        >>> cf = CounterfactualDraft(
        ...     base_prompt="a b", counterfactual_prompt="a c", expected_delta=0.5, rationale="r"
        ... )
        >>> draft = HypothesisDraft(
        ...     explanation="fires on b", activating_tokens=["b"], mechanism="retrospective",
        ...     counterfactuals=[cf] * 3,
        ... )
        >>> sub = draft_submission(ev, draft)
        >>> sub.natural_language_explanation, sub.claim
        ('fires on b', 'detector')
    """
    from openinterpretability.agents.proposer import ProposerAgent, draft_claims

    pairs, _ = draft_claims(draft)
    if not pairs:
        raise click.ClickException("Draft has no edited counterfactual pairs.")
    # Build with runner=None so no model loads and no activations leak into the prompt.
    submission = ProposerAgent("mock").build_submission(
        evidence.identifier,
        draft,
        runner=None,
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
    return submission.model_copy(
        update={"claim": evidence.claim, "opposite_pole": evidence.opposite_pole}
    )


def load_draft_submission(evidence_file: Path, hypothesis_file: Path) -> NeuronAuditSubmission:
    """Load ``evidence_file`` and ``hypothesis_file`` into an unmeasured submission.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        hypothesis_file: Path to the hypothesis draft JSON file.

    Returns:
        An unmeasured :class:`~openinterpretability.core.schemas.NeuronAuditSubmission`.

    Examples:
        >>> import json
        >>> from openinterpretability.agents.proposer import CounterfactualDraft, HypothesisDraft
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> from openinterpretability.core.schemas import ScanEvidence
        >>> tmp = getfixture("tmp_path")
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
        >>> ev_path = tmp / "ev.json"
        >>> _ = ev_path.write_text(
        ...     ScanEvidence(identifier=ident, top_examples=[]).model_dump_json()
        ... )
        >>> cf = CounterfactualDraft(
        ...     base_prompt="a b", counterfactual_prompt="a c", expected_delta=0.5, rationale="r"
        ... )
        >>> draft = HypothesisDraft(
        ...     explanation="fires on b", activating_tokens=["b"], mechanism="retrospective",
        ...     counterfactuals=[cf] * 3,
        ... )
        >>> hyp_path = tmp / "ev.hypothesis.json"
        >>> _ = hyp_path.write_text(draft.model_dump_json())
        >>> load_draft_submission(ev_path, hyp_path).natural_language_explanation
        'fires on b'
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.core.schemas import ScanEvidence

    evidence = ScanEvidence.model_validate_json(
        evidence_file.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: codec case
    )
    draft = HypothesisDraft.model_validate_json(
        hypothesis_file.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: codec case
    )
    return draft_submission(evidence, draft)


def _measure_one_probe(
    runner: Any,
    unit: Any,
    scale: float,
    threshold: float,
    inverse: bool,
    probe: AdversarialProbe,
) -> dict[str, Any]:
    """Measure one mock-reviewer ``probe`` on ``unit`` and compare it with its label.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        unit: Resolved unit handle.
        scale: Positive max activation from the scan.
        threshold: Active threshold fraction of ``scale``.
        inverse: Whether the scan is an inverse claim.
        probe: One adversarial probe from the mock reviewer.

    Returns:
        Measurement dictionary for ``probe``.
    """
    from openinterpretability.agents.proposer_refine import peak_reading

    kind = probe_kind(probe.expected_active, inverse)
    reading = peak_reading(runner, unit, probe.text)
    row: dict[str, Any] = {
        "text": probe.text,
        "kind": kind,
        "expected_active": probe.expected_active,
        "measured": reading is not None,
    }
    if reading is None:
        return row
    strength, token, position = reading
    # Compare raw fraction against threshold before rounding so boundary peaks match review.
    fraction = strength / scale
    active = fraction >= threshold
    return row | {
        "fraction": round(fraction, 4),
        "strength": round(strength, 6),
        "peak_token": token,
        "peak_position": position,
        "active": active,
        "passed": active == probe.expected_active,
    }


def _group_counts(rows: Sequence[dict[str, Any]], kind: str, cluster_threshold: float):
    """Return effective cluster counts for measured probes of ``kind``.

    Args:
        rows: Per-probe measurement dictionaries.
        kind: ``"hard_negative"`` or ``"positive_holdout"``.
        cluster_threshold: Word-set Jaccard threshold for clustering near-duplicates.

    Returns:
        An :class:`~openinterpretability.core.stats.EffectiveCounts` summary.
    """
    subset = [r for r in rows if r["kind"] == kind and r["measured"]]
    return effective_counts(
        [r["text"] for r in subset],
        [bool(r["passed"]) for r in subset],
        cluster_threshold,
    )


def _evaluate_gates(negatives, holdouts, policy: ReviewPolicy) -> dict[str, bool]:
    """Return mock-review gate outcomes from effective ``negatives`` and ``holdouts``.

    Args:
        negatives: Effective cluster counts for hard negatives.
        holdouts: Effective cluster counts for positive holdouts.
        policy: Review policy supplying cluster and rate thresholds.

    Returns:
        Mapping of gate name to pass flag.
    """
    return {
        "enough_hard_negatives": negatives.clusters >= policy.min_hard_negatives,
        "enough_holdouts": holdouts.clusters >= policy.min_holdouts,
        "specificity": (negatives.rate or 0.0) >= policy.min_specificity,
        "sensitivity": (holdouts.rate or 0.0) >= policy.min_sensitivity,
    }


def measure_probes_report(
    runner: Any,
    evidence: Any,
    probes: Sequence[AdversarialProbe],
    policy: ReviewPolicy,
) -> dict[str, Any]:
    """Measure mock-reviewer ``probes`` on ``evidence``'s unit against review gates.

    Applies the same activation line, near-duplicate clustering and specificity and
    sensitivity gates as :func:`openinterpretability.agents.reviewer.evaluate_submission`.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence naming the unit and holding its top examples.
        probes: Adversarial probes from the mock reviewer.
        policy: Review policy supplying active line, clustering and gate thresholds.

    Returns:
        Measurement report with unit metadata, per-probe rows, effective rates and gates.

    Raises:
        click.ClickException: When ``evidence`` has no positive max activation.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> measure_probes_report(None, SimpleNamespace(top_examples=[]), [], ReviewPolicy())
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The evidence has no positive max activation.
    """
    from openinterpretability.harness.units import submission_unit

    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise click.ClickException("The evidence has no positive max activation.")
    unit = submission_unit(evidence)
    inverse = getattr(evidence, "claim", None) == "inverse"
    threshold = policy.activation_threshold
    # Measure every probe against the scan scale, then cluster near-duplicates as review does.
    rows = [_measure_one_probe(runner, unit, scale, threshold, inverse, p) for p in probes]
    negatives = _group_counts(rows, "hard_negative", policy.probe_cluster_threshold)
    holdouts = _group_counts(rows, "positive_holdout", policy.probe_cluster_threshold)
    gates = _evaluate_gates(negatives, holdouts, policy)
    failed = [name for name, ok in gates.items() if not ok]
    return {
        "unit": str(evidence.identifier),
        "max_activation": scale,
        "activation_threshold": threshold,
        "first_token_floor": bool(evidence.first_token_floor),
        "claim": "inverse" if inverse else "detector",
        "min_specificity": policy.min_specificity,
        "min_sensitivity": policy.min_sensitivity,
        "min_hard_negatives": policy.min_hard_negatives,
        "min_holdouts": policy.min_holdouts,
        "specificity": None if negatives.rate is None else round(negatives.rate, 6),
        "sensitivity": None if holdouts.rate is None else round(holdouts.rate, 6),
        "balanced_accuracy": round(balanced_accuracy(negatives, holdouts), 6),
        "effective_hard_negatives": negatives.clusters,
        "effective_holdouts": holdouts.clusters,
        "gates": gates,
        "failed_gates": failed,
        "passed": not failed,
        "probes": rows,
    }


def _raw_counts(rows: Sequence[dict[str, Any]], kind: str) -> tuple[int, int]:
    """Return ``(passed, total)`` over measured probe ``rows`` of ``kind``.

    Args:
        rows: Per-probe measurement dictionaries.
        kind: ``"hard_negative"`` or ``"positive_holdout"``.

    Returns:
        ``(passed, total)`` counts for the matching measured probes.
    """
    subset = [r for r in rows if r["kind"] == kind and r["measured"]]
    return sum(bool(r["passed"]) for r in subset), len(subset)


def format_mock_review_report(report: dict[str, Any]) -> str:
    """Return ``report`` from :func:`measure_probes_report` as readable text lines.

    Args:
        report: Measurement report from :func:`measure_probes_report`.

    Returns:
        Header lines, one row per probe and a summary line with gate status.

    Examples:
        >>> report = {
        ...     "unit": "m L1/N2+", "max_activation": 4.0, "activation_threshold": 0.25,
        ...     "first_token_floor": False, "claim": "detector",
        ...     "min_specificity": 0.8, "min_sensitivity": 0.6,
        ...     "min_hard_negatives": 6, "min_holdouts": 3,
        ...     "specificity": 1.0, "sensitivity": 1.0, "balanced_accuracy": 1.0,
        ...     "effective_hard_negatives": 6, "effective_holdouts": 3,
        ...     "gates": {"enough_hard_negatives": True, "enough_holdouts": True,
        ...               "specificity": True, "sensitivity": True},
        ...     "failed_gates": [], "passed": True,
        ...     "probes": [
        ...         {"text": "the cat", "kind": "positive_holdout", "expected_active": True,
        ...          "measured": True, "fraction": 0.5, "peak_token": " cat",
        ...          "peak_position": 1, "active": True, "passed": True},
        ...     ],
        ... }
        >>> out = format_mock_review_report(report)
        >>> print(out)  # doctest: +ELLIPSIS
        m L1/N2+: recorded max 4; active at or above 0.25 × max (1).
        The review needs specificity >= 0.8 (>= 6 clusters) and sensitivity >= 0.6 (>= 3 clusters).
        0.500  active      exp active    PASS  ' cat'@1  'the cat'
        Mock review: balanced accuracy 1.00, specificity 1.00 ... — PASS.
    """
    scale, line = report["max_activation"], report["activation_threshold"]
    lines = [
        f"{report['unit']}: recorded max {scale:.4g}; active at or above {line:g} × max "
        f"({line * scale:.4g})."
    ]
    if report["first_token_floor"]:
        lines.append("The first token is not measured.")
    lines.append(
        f"The review needs specificity >= {report['min_specificity']:g} "
        f"(>= {report['min_hard_negatives']} clusters) and sensitivity >= "
        f"{report['min_sensitivity']:g} (>= {report['min_holdouts']} clusters)."
    )
    # Show probes in file order so the proposer can inspect every failed hard negative or holdout.
    for row in report["probes"]:
        exp = "active" if row["expected_active"] else "inactive"
        if not row["measured"]:
            lines.append(f"  -    unmeasured  exp {exp:<8}        {row['text']!r}")
            continue
        state = "active" if row["active"] else "inactive"
        outcome = "PASS" if row["passed"] else "FAIL"
        peak = f"{row['peak_token']!r}@{row['peak_position']}"
        lines.append(
            f"{row['fraction']:.3f}  {state:<10}  exp {exp:<8}  {outcome}  {peak}  {row['text']!r}"
        )
    neg_ok, neg_n = _raw_counts(report["probes"], "hard_negative")
    pos_ok, pos_n = _raw_counts(report["probes"], "positive_holdout")
    ba = _fmt_rate(report["balanced_accuracy"])
    spec = _fmt_rate(report["specificity"])
    sens = _fmt_rate(report["sensitivity"])
    eff_neg = report["effective_hard_negatives"]
    eff_pos = report["effective_holdouts"]
    failed_list = ", ".join(report["failed_gates"])
    status = "PASS" if report["passed"] else f"FAIL (failed gates: {failed_list})"
    lines.append(
        f"Mock review: balanced accuracy {ba}, specificity {spec} ({neg_ok}/{neg_n}, "
        f"{eff_neg} clusters), sensitivity {sens} ({pos_ok}/{pos_n}, {eff_pos} clusters) "
        f"— {status}."
    )
    return "\n".join(lines)


def load_mock_probes(probes_file: Path) -> list[AdversarialProbe]:
    """Validate ``probes_file`` as a ``ProbeSet`` and check reviewer isolation (#9212).

    Args:
        probes_file: Path to the mock reviewer's ProbeSet JSON file.

    Returns:
        The validated list of :class:`~openinterpretability.agents.reviewer.AdversarialProbe`.

    Examples:
        >>> from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet
        >>> tmp = getfixture("tmp_path")
        >>> p = AdversarialProbe(text="a b", rationale="r", expected_active=False)
        >>> path = tmp / "round-1.probes.json"
        >>> _ = path.write_text(ProbeSet(probes=[p] * 10).model_dump_json())
        >>> len(load_mock_probes(path))
        10
    """
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.cli.auditing.cli_review import refuse_unisolated

    probes = ProbeSet.model_validate_json(
        probes_file.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: codec case
    ).probes
    refuse_unisolated(probes_file)
    return probes


def record_mock_review_costs(probes_files: Sequence[Path], model: str | None) -> None:
    """Record each mock-review round's model and usage in the current costs collector.

    Checks isolation for each probes file through
    :func:`openinterpretability.cli.auditing.cli_review.refuse_unisolated`. Mock probes are never
    copied into the submission, so the real reviewer stays blind to them.

    Args:
        probes_files: Mock-reviewer probe files (one per round).
        model: Recorded model name of the mock reviewer (for example ``external/claude-haiku-5-5``).

    Raises:
        click.UsageError: When ``probes_files`` is non-empty and ``model`` is missing.

    Examples:
        >>> record_mock_review_costs((), None)
    """
    from openinterpretability.cli.auditing.cli_review import refuse_unisolated
    from openinterpretability.core import costs

    if not probes_files:
        return
    if not model:
        raise click.UsageError(
            "--mock-reviewer-model is required with --mock-probes: name the model that wrote them."
        )
    # Match review_probes's prompt naming so prompt size, wall time and usage are all captured.
    for probes_file in probes_files:
        refuse_unisolated(probes_file)
        stem = probes_file.name.removesuffix(PROBES_SUFFIX)
        prompt_file = probes_file.with_name(stem + PROMPT_SUFFIX)
        costs.add_external(MOCK_REVIEWER_ROLE, model, prompt_file, probes_file)


def _run_probes_mode(
    evidence_file: Path, probes_file: Path, policy, as_json: bool, device: str, dtype: str
) -> None:
    """Load mock-reviewer probes, measure them on the unit, and print the report.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        probes_file: Path to the mock-reviewer ProbeSet JSON file.
        policy: Review policy supplying gate thresholds.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.
    """
    from openinterpretability.cli.auditing.cli_measure import _echo_json, _load_evidence_runner

    probes = load_mock_probes(probes_file)
    evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
    report = measure_probes_report(runner, evidence, probes, policy)
    _echo_json(report) if as_json else click.echo(format_mock_review_report(report))
