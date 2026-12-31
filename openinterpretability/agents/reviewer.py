"""Reviewer agent: stress-tests a submitted hypothesis against the model itself.

The LLM's only job is to write adversarial probes. :func:`evaluate_submission` computes
the verdict deterministically from measurements. It uses a :class:`ReviewPolicy`, which
is stored in the verdict. So any decision can be reproduced from the record and the model
weights (see docs/PROTOCOL.md).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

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
from openinterpretability.agents.probe_sets import (  # noqa: F401  (re-exported)
    AdversarialProbe,
    ProbeSet,
)
from openinterpretability.agents.review_decision import (  # noqa: F401  (re-exported)
    _pass_rate,
    _probe_score,
    _summary,
    best_baseline,
    confound_baseline,
    decide,
    probes_from_verdict,
    review_metrics,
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
from openinterpretability.answers.inverse_claims import INVERSE_RULE_VERSION
from openinterpretability.core import costs
from openinterpretability.core.agent_names import same_agent
from openinterpretability.core.analysis.rivals import compare
from openinterpretability.core.fence import FENCE_RULE
from openinterpretability.core.schemas import (
    MAX_PROBES,
    NeuronAuditSubmission,
    ReviewPolicy,
    VerificationVerdict,
    scan_active_share,
)
from openinterpretability.harness.confounds import (
    LENGTH_RATIO_WARN,  # noqa: F401 - re-exported
    length_ratio,  # noqa: F401 - re-exported
    length_warning,  # noqa: F401 - re-exported
)
from openinterpretability.harness.environment import run_environment
from openinterpretability.harness.hooks import NeuronHookRunner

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

        Returns:
            The probes that the reviewer wrote.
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
        (:func:`openinterpretability.crossmodel.crossref.format_for_reviewer`), and its studied
        sister neurons (:func:`openinterpretability.crossmodel.sisters.format_sisters`). The
        submission's prior art is always shown
        (:func:`openinterpretability.scans.prior_art.format_for_reviewer`).

        Args:
            submission: Audit submission whose hypothesis and scan examples are shown.
            n: Target number of adversarial probes to request.
            full_snippets: Whether to show full untruncated example texts in the prompt.
            related: Optional notes on aligned latents and studied sister units.

        Returns:
            The task text.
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

        Returns:
            The task text.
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

        Returns:
            The verdict of :func:`evaluate_submission`.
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

    Returns:
        The verdict, with every measurement that it rests on.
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
