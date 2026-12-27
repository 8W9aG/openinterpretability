"""The review's metrics and verdict, computed from the measured probes (docs/PROTOCOL.md §4).

:mod:`openinterpretability.agents.reviewer` measures the probes and exports every name here.
"""

from __future__ import annotations

from collections.abc import Sequence

from openinterpretability.agents.probe_sets import AdversarialProbe
from openinterpretability.core.schemas import (
    AdversarialTestResult,
    NeuronAuditSubmission,
    ReviewMetrics,
    ReviewPolicy,
    VerdictStatus,
    VerificationVerdict,
)
from openinterpretability.core.stats import balanced_accuracy, effective_counts
from openinterpretability.harness.confounds import baseline_predictions, length_predictions
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.inverse_claims import gates as claim_gates


def _probe_score(
    probes: Sequence[AdversarialProbe],
    predicted: Sequence[bool],
    actual: Sequence[bool],
    policy: ReviewPolicy,
) -> float:
    """Return the balanced accuracy of ``predicted`` vs ``actual`` activity.

    It is split by the hypothesis's labels (hard negatives / holdouts), with near-duplicate
    probes clustered.

    Args:
        probes: Measured adversarial probes providing text and hypothesis labels.
        predicted: Candidate rule's predicted active flag for each probe.
        actual: Measured ground-truth active flag for each probe.
        policy: Review policy supplying the near-duplicate probe clustering threshold.
    """

    def subset(expected: bool):
        """Clustered effective counts for probes whose hypothesis label equals ``expected``.

        Args:
            expected: Hypothesis active label (False for negatives, True for holdouts).
        """
        rows = [
            (p.text, pr == a)
            for p, pr, a in zip(probes, predicted, actual, strict=True)
            if p.expected_active == expected
        ]
        return effective_counts(
            [t for t, _ in rows], [ok for _, ok in rows], policy.probe_cluster_threshold
        )

    return balanced_accuracy(subset(False), subset(True))


def confound_baseline(
    submission: NeuronAuditSubmission,
    runner: NeuronHookRunner,
    probes: Sequence[AdversarialProbe],
    actual: Sequence[bool],
    threshold: float,
    policy: ReviewPolicy,
) -> tuple[str, float] | None:
    """Return the best trivial explanation of the probes' activity: (name, accuracy).

    The candidates are the token-identity and position rules, and "never active". Since
    protocol 0.9 they also include each "at least n tokens" rule of probe length (#3525).
    ``None`` when the submission has no confound profile (scan predates protocol 0.3).

    Args:
        submission: Audit submission holding the confound profile and floor flag.
        runner: Model hook runner supplying the tokenizer for baseline rules.
        probes: Measured adversarial probes to classify with each baseline rule.
        actual: Measured ground-truth active flag for each probe.
        threshold: Minimum peak strength that counts a probe as active.
        policy: Review policy supplying probe clustering settings.

    Returns:
        The rule's name and its balanced accuracy, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> old = SimpleNamespace(confounds=None)  # a scan from before protocol 0.3
        >>> confound_baseline(old, None, [], [], 0.25, ReviewPolicy()) is None
        True
    """
    if submission.confounds is None or runner.tokenizer is None or not probes:
        return None
    texts = [p.text for p in probes]
    skip_first = bool(submission.first_token_floor)
    candidates = baseline_predictions(
        submission.confounds, runner.tokenizer, texts, threshold, skip_first
    )
    candidates |= length_predictions(runner.tokenizer, texts, skip_first)  # protocol 0.9
    candidates["never active"] = [False] * len(probes)
    return best_baseline(candidates, probes, actual, policy)


def best_baseline(
    candidates: dict[str, Sequence[bool]],
    probes: Sequence[AdversarialProbe],
    actual: Sequence[bool],
    policy: ReviewPolicy,
) -> tuple[str, float]:
    """The candidate rule that explains the probes' activity best: (name, balanced accuracy).

    Ties go to the first name in sorted order.

    Args:
        candidates: Mapping from baseline rule name to per-probe boolean predictions.
        probes: Measured adversarial probes used to group negatives and holdouts.
        actual: Measured ground-truth active flag for each probe.
        policy: Review policy supplying probe clustering settings.

    Returns:
        The rule's name and its balanced accuracy.

    Examples:
        >>> probes = [
        ...     AdversarialProbe(text="a cat", rationale="", expected_active=True),
        ...     AdversarialProbe(text="the sky", rationale="", expected_active=False),
        ... ]
        >>> rules = {"never active": [False, False], "has cat": [True, False]}
        >>> best_baseline(rules, probes, actual=[True, False], policy=ReviewPolicy())
        ('has cat', 1.0)
    """
    scored = {name: _probe_score(probes, pred, actual, policy) for name, pred in candidates.items()}
    best = max(sorted(scored), key=lambda name: scored[name])
    return best, round(scored[best], 6)


def _pass_rate(results: Sequence[AdversarialTestResult], kinds: set[str]) -> float | None:
    """Return the share of measured ``results`` in ``kinds`` that passed, or None if empty.

    Args:
        results: Measured adversarial and counterfactual test results.
        kinds: Test result ``kind`` values to include in the pass-rate calculation.
    """
    subset = [r for r in results if r.kind in kinds and r.measured]
    return sum(r.passed for r in subset) / len(subset) if subset else None


def review_metrics(
    results: Sequence[AdversarialTestResult],
    policy: ReviewPolicy,
    *,
    independent: bool,
    baseline: tuple[str, float] | None = None,
    active_share: float | None = None,
    first_token_floor: bool | None = None,
    inverse: bool = False,
) -> ReviewMetrics:
    """The rates and gates of the decision rule, from the measured results (docs/PROTOCOL.md §4).

    Args:
        results: Measured probe, counterfactual and lookahead test results.
        policy: Review policy defining thresholds and required gate values.
        independent: Whether reviewer and proposer came from different model families.
        baseline: Optional ``(name, accuracy)`` of the best confound baseline rule.
        active_share: Optional share of scanned tokens where the unit was active.
        first_token_floor: Whether the unit has a first-token floor, or None if unknown.
        inverse: Whether the submission claims an inverse feature.

    Returns:
        The metrics.

    Examples:
        >>> results = [
        ...     AdversarialTestResult(kind="positive_holdout", prompt="a cat", passed=True),
        ...     AdversarialTestResult(kind="hard_negative", prompt="the sky", passed=True),
        ... ]
        >>> metrics = review_metrics(results, ReviewPolicy(), independent=True)
        >>> metrics.specificity, metrics.sensitivity, metrics.gates["enough_holdouts"]
        (1.0, 1.0, False)
    """

    def counts(kind: str):
        """Clustered effective pass counts for measured results of ``kind``.

        Args:
            kind: Probe result kind (``hard_negative`` or ``positive_holdout``).
        """
        rows = [r for r in results if r.kind == kind and r.measured]
        return effective_counts(
            [r.prompt for r in rows], [r.passed for r in rows], policy.probe_cluster_threshold
        )

    negatives, holdouts = counts("hard_negative"), counts("positive_holdout")
    reproduction = _pass_rate(results, {"counterfactual"})
    lookahead = all(r.passed for r in results if r.kind == "lookahead_consistency")
    balanced = balanced_accuracy(negatives, holdouts)
    # The baseline's accuracy is stored rounded, so compare at the same precision. A tie
    # passes (protocol 0.8). Before 0.8, 10/11 lost to a rounded-up 10/11.
    beats = not policy.require_confound_control or (
        baseline is not None and round(balanced, 6) >= baseline[1]
    )

    gates = claim_gates(policy, negatives, holdouts, reproduction, lookahead, independent, beats,
                        active_share, inverse)  # fmt: skip
    return ReviewMetrics(
        specificity=None if negatives.rate is None else round(negatives.rate, 6),
        sensitivity=None if holdouts.rate is None else round(holdouts.rate, 6),
        balanced_accuracy=round(balanced, 6),
        counterfactual_reproduction=reproduction,
        lookahead_consistent=lookahead,
        independent_review=independent,
        gates=gates,
        effective_hard_negatives=negatives.clusters,
        effective_holdouts=holdouts.clusters,
        confound_baseline=baseline[0] if baseline else None,
        confound_baseline_accuracy=baseline[1] if baseline else None,
        active_share=None if active_share is None else round(active_share, 6),
        first_token_floor=first_token_floor,
    )


def decide(metrics: ReviewMetrics, policy: ReviewPolicy) -> VerdictStatus:
    """VERIFIED if every gate passes; REJECTED if adequately probed yet near chance.

    Args:
        metrics: Computed review rates, balanced accuracy and individual gate outcomes.
        policy: Review policy supplying the rejection balanced-accuracy ceiling.

    Returns:
        The verdict's status.

    Examples:
        >>> from types import SimpleNamespace
        >>> gates = {"enough_hard_negatives": True, "enough_holdouts": True, "specificity": False}
        >>> decide(SimpleNamespace(gates=gates, balanced_accuracy=0.5), ReviewPolicy())
        'REJECTED'
        >>> decide(SimpleNamespace(gates=gates, balanced_accuracy=0.7), ReviewPolicy())
        'NEEDS_REVISION'
    """
    if all(metrics.gates.values()):
        return "VERIFIED"
    adequately_probed = metrics.gates["enough_hard_negatives"] and metrics.gates["enough_holdouts"]
    if adequately_probed and metrics.balanced_accuracy < policy.reject_below_balanced_accuracy:
        return "REJECTED"
    return "NEEDS_REVISION"


def _summary(results: Sequence[AdversarialTestResult], metrics: ReviewMetrics) -> str:
    """Format a one-line tally of passed tests by kind and any failed gates.

    Args:
        results: Measured test results to tally by kind.
        metrics: Review metrics whose failed gate names are listed.
    """
    counts: dict[str, list[int]] = {}
    for r in results:
        passed, total = counts.setdefault(r.kind, [0, 0])
        counts[r.kind] = [passed + r.passed, total + 1]
    tally = "; ".join(f"{kind}: {p}/{t} passed" for kind, (p, t) in counts.items())
    failed = [gate for gate, ok in metrics.gates.items() if not ok]
    return tally + (f". Failed gates: {', '.join(failed)}." if failed else ". All gates passed.")


def probes_from_verdict(verdict: VerificationVerdict) -> list[AdversarialProbe]:
    """Recover the probe set stored in a verdict, to re-evaluate it under another policy.

    Args:
        verdict: Stored verification verdict containing adversarial test results.

    Returns:
        The probes, in the order of the results.

    Examples:
        >>> from types import SimpleNamespace
        >>> results = [
        ...     AdversarialTestResult(kind="positive_holdout", prompt="a cat", passed=True),
        ...     AdversarialTestResult(kind="hard_negative", prompt="the sky", passed=True),
        ... ]
        >>> [p.text for p in probes_from_verdict(SimpleNamespace(adversarial_test_results=results))]
        ['a cat', 'the sky']
    """
    return [
        AdversarialProbe(
            text=r.prompt,
            expected_active=bool(r.expected_active),
            rationale=r.detail,
            rival_expected_active=r.rival_expected_active or [],
        )
        for r in verdict.adversarial_test_results
        if r.kind in {"hard_negative", "positive_holdout"}
    ]
