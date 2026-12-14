"""Reviewer agent: stress-tests a submitted hypothesis against the model itself.

The LLM's only job is to write adversarial probes. :func:`evaluate_submission` computes
the verdict deterministically from measurements. It uses a :class:`ReviewPolicy`, which
is stored in the verdict. So any decision can be reproduced from the record and the model
weights (see docs/PROTOCOL.md).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from openinterpretability.agents.base import LLMAgent
from openinterpretability.agents.probe_hints import (  # noqa: F401  (re-exported)
    LANGUAGE_PROBES,
    POS_CHECK,
    POS_PROBES,
    SYNTAX_PROBES,
    has_language_labels,
    has_pos_labels,
    has_syntax_labels,
)
from openinterpretability.agents.review_measurements import (  # noqa: F401  (_delta_agrees re-exported)
    _activation_wiring,
    _delta_agrees,
    causal_readouts,
    lookahead_result,
    measure_counterfactuals,
    measure_probes,
    settle_first_token_floor,
)
from openinterpretability.agents.reviewer_method import REVIEWER_METHOD
from openinterpretability.agents.reviewer_prompts import (  # noqa: F401  (re-exported)
    HEAD_ACTIVITY,
    LENGTH_MATCHED,
    build_probe_prompt,
    build_token_check_prompt,
    split,
)
from openinterpretability.agents.token_check import repeated_runs  # noqa: F401  (re-exported)
from openinterpretability.core import costs
from openinterpretability.core.agent_names import same_agent
from openinterpretability.core.fence import FENCE_RULE
from openinterpretability.core.rivals import compare
from openinterpretability.core.schemas import (
    MAX_PROBES,
    AdversarialTestResult,
    NeuronAuditSubmission,
    ReviewMetrics,
    ReviewPolicy,
    VerdictStatus,
    VerificationVerdict,
    scan_active_share,
)
from openinterpretability.core.stats import balanced_accuracy, effective_counts
from openinterpretability.harness.confounds import (
    LENGTH_RATIO_WARN,  # noqa: F401 - re-exported
    baseline_predictions,
    length_predictions,
    length_ratio,  # noqa: F401 - re-exported
    length_warning,  # noqa: F401 - re-exported
)
from openinterpretability.harness.environment import run_environment
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.inverse_claims import INVERSE_RULE_VERSION
from openinterpretability.inverse_claims import gates as claim_gates


class AdversarialProbe(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    text: str
    # The rationale comes before the label, so that the reviewer reasons before it commits
    # to a label (#7005).
    rationale: str = Field(
        description="Write this before expected_active. Name the part of the hypothesis that "
        "this probe tests. Then say if the probe's text matches the hypothesis's trigger "
        "literally. If it matches, the hypothesis predicts active, even when the probe was "
        "written as a near miss."
    )
    expected_active: bool = Field(
        description="What the *hypothesis* predicts. Hard negatives are near-misses predicted "
        "inactive; positive holdouts are novel cases predicted active."
    )
    rival_expected_active: list[bool] = Field(
        default_factory=list,
        description="What each rival reading predicts for this probe, in the order the prompt "
        "lists them. Empty if the prompt lists none.",
    )


class ProbeSet(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    probes: list[AdversarialProbe] = Field(min_length=10, max_length=MAX_PROBES)


DEFAULT_POLICY = ReviewPolicy()


class ReviewerAgent(LLMAgent):
    """The reviewer: writes probes designed to break the hypothesis."""

    role = "reviewer"
    system_prompt = (
        "You are an adversarial peer reviewer for mechanistic interpretability claims. Given "
        "a hypothesis about what makes a neuron pole (or an attention head, or a sparse "
        "dictionary latent) fire, write probes "
        "designed to break it. "
        "Two thirds of the probes must be hard negatives: near-miss sentences that share "
        "surface features with the activating examples (same words in other senses, same "
        "topic without the claimed feature, the feature in an unusual position) but which "
        "the hypothesis predicts should NOT activate the pole. The rest (at least four) are "
        "positive holdouts: novel contexts unlike the provided examples that the hypothesis "
        "predicts SHOULD activate it, including paraphrases of the claimed feature. Label each "
        "probe with what the hypothesis predicts, not with what you believe the neuron will do.\n"
        + REVIEWER_METHOD
        + FENCE_RULE  # the fence rule stays last
    )

    def generate_probes(
        self,
        submission: NeuronAuditSubmission,
        n: int = MAX_PROBES,
        full_snippets: bool = False,
        related: str = "",
    ) -> ProbeSet:
        """Ask the reviewer for ``n`` probes.

        Args:
            submission: Audit submission whose hypothesis the probes stress-test.
            n: Target number of adversarial probes to request.
            full_snippets: Whether to show full untruncated example texts in the prompt.
            related: Optional notes on aligned latents and studied sister units.
        """
        prompt = self.probe_prompt(submission, n, full_snippets, related)
        return self.structured(ProbeSet, prompt)

    @staticmethod
    def probe_prompt(
        submission: NeuronAuditSubmission,
        n: int = MAX_PROBES,
        full_snippets: bool = False,
        related: str = "",
    ) -> str:
        """Return the task text that the reviewer answers.

        It shows no activations of candidate probes. ``related`` is what other analyses
        link to the unit, so that the reviewer can probe where they disagree. That is
        published latents aligned with the unit
        (:func:`openinterpretability.crossref.format_for_reviewer`), and its studied sister neurons
        (:func:`openinterpretability.sisters.format_sisters`). The submission's prior art is always
        shown (:func:`openinterpretability.prior_art.format_for_reviewer`).

        Args:
            submission: Audit submission whose hypothesis and scan examples are shown.
            n: Target number of adversarial probes to request.
            full_snippets: Whether to show full untruncated example texts in the prompt.
            related: Optional notes on aligned latents and studied sister units.
        """
        return build_probe_prompt(submission, n, full_snippets, related)

    @staticmethod
    def token_check_prompt(
        submission: NeuronAuditSubmission,
        probes: Sequence[AdversarialProbe],
        tokenizer,
        flags: Sequence[bool] | None = None,
    ) -> str:
        """Return a second-pass prompt for the reviewer: its probes as the model's tokens.

        Then the reviewer can fix labels that it gave by reading words. It shows no
        activations: only the tokenizer runs. For a head, each probe also lists the token
        runs that repeat an earlier one.

        ``flags`` marks the probes whose label Jev reads otherwise from the hypothesis
        alone (:func:`openinterpretability.agents.jev.predict_labels`, #9222). With flags,
        a probe is shown in full only when it is flagged or its label can depend on a
        split. The other probes are in short form. With None, every probe is in full.

        Args:
            submission: Audit submission whose hypothesis and activating tokens are checked.
            probes: First-pass adversarial probes written by the reviewer.
            tokenizer: Model tokenizer used to render each probe as exact model tokens.
            flags: Optional per-probe boolean flags marking Jev label disagreements.
        """
        return build_token_check_prompt(submission, probes, tokenizer, flags)

    def review(
        self,
        submission: NeuronAuditSubmission,
        runner: NeuronHookRunner,
        *,
        probes: Sequence[AdversarialProbe] | None = None,
        policy: ReviewPolicy = DEFAULT_POLICY,
    ) -> VerificationVerdict:
        """Get probes (unless given), measure them and return the verdict.

        Args:
            submission: Audit submission to stress-test and score.
            runner: Model hook runner used to measure probe and counterfactual activations.
            probes: Optional pre-written adversarial probes, or None to generate them.
            policy: Review policy governing thresholds and verification gates.
        """
        if probes is None:
            probes = self.generate_probes(submission).probes
        return evaluate_submission(submission, runner, probes, self.model, policy)


def evaluate_submission(  # long-function: the review's steps, one or two lines each
    submission: NeuronAuditSubmission,
    runner: NeuronHookRunner,
    probes: Sequence[AdversarialProbe],
    reviewer_model: str,
    policy: ReviewPolicy = DEFAULT_POLICY,
    *,
    wire: bool = True,
) -> VerificationVerdict:
    """Measure ``probes`` and the submission's own claims, and decide.

    ``wire=False`` skips the activation wiring (reported, not gated), for example when
    reproducing a record.

    Args:
        submission: Audit submission being evaluated against the model.
        runner: Model hook runner used for all probe, counterfactual and causal runs.
        probes: Adversarial probes written by the reviewer.
        reviewer_model: Model identifier recorded as the reviewer on the verdict.
        policy: Review policy governing thresholds, baselines and verification gates.
        wire: Whether to compute activation wiring attribution at the unit's peak.
    """
    lap = costs.laps()
    submission, unit, scale = settle_first_token_floor(submission, runner, policy)
    threshold = policy.activation_threshold * scale
    inverse = submission.claim == "inverse"
    results, measured_probes, actual = measure_probes(runner, unit, probes, scale, threshold,
                                                      inverse)  # fmt: skip
    labels = [(p.expected_active, p.rival_expected_active or None) for p in measured_probes]
    rivals = compare(submission.natural_language_explanation, submission.rival_explanations,
                     labels, actual)  # fmt: skip
    results += measure_counterfactuals(runner, unit, submission, scale, policy)
    results.append(lookahead_result(runner, unit, submission))
    lap("probe_measurement")
    metrics = review_metrics(
        results,
        policy,
        independent=not same_agent(reviewer_model, submission.submitting_agent_model),
        baseline=confound_baseline(submission, runner, measured_probes, actual, threshold, policy),
        active_share=scan_active_share(submission, policy),
        first_token_floor=submission.first_token_floor,
        inverse=inverse,
    )
    lap("gates")
    causal, joint = causal_readouts(submission, runner, probes, policy, scale)
    lap("causal_metrics")
    wiring = _activation_wiring(submission, runner, probes, threshold) if wire else None
    if wire:
        lap("wiring")
    return VerificationVerdict(
        status=decide(metrics, policy),
        confidence_score=metrics.balanced_accuracy,
        adversarial_test_results=results,
        reviewer_agent_model=reviewer_model,
        timestamp=datetime.now(UTC),
        causal_metrics=causal,
        metrics=metrics,
        policy=policy,
        joint_ablation=joint,
        environment=run_environment(runner),
        wiring=wiring,
        rivals=rivals,
        inverse_rule_version=INVERSE_RULE_VERSION if inverse else None,
        notes=_summary(results, metrics),
    )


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
