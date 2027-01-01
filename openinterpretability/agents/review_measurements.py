"""What the reviewer measures on the model.

It measures probe and counterfactual activity, the lookahead check, and the causal and
wiring readouts. :mod:`openinterpretability.agents.reviewer` turns these into metrics and a verdict.
"""

from __future__ import annotations

import math
from functools import partial

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.schemas import AdversarialTestResult, ReviewPolicy
from openinterpretability.harness.patching.causal import causal_metrics
from openinterpretability.harness.readouts.covariance import joint_ablation
from openinterpretability.harness.readouts.lookahead import ablation_profile
from openinterpretability.harness.readouts.wiring_activations import activation_wiring
from openinterpretability.harness.runtime.layer_major import map_layer_major, prompt_tokens
from openinterpretability.harness.scanning.scan import has_first_token_floor
from openinterpretability.harness.units import peak_strength, submission_unit
from openinterpretability.inverse_claims import probe_kind


def settle_first_token_floor(submission, runner, policy: ReviewPolicy):
    """Return (submission, unit, scale).

    If the scan predates protocol 0.8, ``first_token_floor`` is judged here. From 0.8, the
    scan judges it.

    Args:
        submission: Audit submission whose unit, scale and first-token floor are settled.
        runner: Model hook runner used to measure strengths when fields are missing.
        policy: Review policy supplying thresholds for first-token floor detection.

    Returns:
        Tuple ``(submission, unit, scale)`` with ``first_token_floor`` populated.
    """
    unit = submission_unit(submission)
    scale = submission.max_activation or max(
        peak_strength(runner, unit, p.base_prompt) or 0.0 for p in submission.counterfactuals
    )
    if submission.first_token_floor is None:
        read = partial(unit.strengths, runner)
        floor = has_first_token_floor(runner, read, scale, policy)
        submission = submission.model_copy(update={"first_token_floor": floor})
        unit = submission_unit(submission)
    return submission, unit, scale


def measure_probes(runner, unit, probes, scale: float, threshold: float, inverse: bool = False):
    """Each probe's result, plus the measured probes and whether each was active.

    For an inverse claim, a probe predicted quiet is a holdout (``inverse_claims.py``).

    A one-token prompt to a unit with a first-token floor has nothing measured: it is
    recorded as unmeasured and counts in no metric.

    Args:
        runner: Model hook runner that evaluates each probe prompt.
        unit: Audited unit whose peak activation strength is measured.
        probes: Adversarial probes written by the reviewer.
        scale: Unit's maximum activation scale from the scan or counterfactuals.
        threshold: Minimum peak strength that counts a probe as active.
        inverse: Whether the submission claims an inverse feature.

    Returns:
        Tuple ``(results, measured_probes, actual)`` of all test results, measured probes
        and measured boolean activity flags.
    """
    results: list[AdversarialTestResult] = []
    measured_probes, actual = [], []
    texts = [probe.text for probe in probes]
    strengths = map_layer_major(
        runner, partial(peak_strength, runner, unit), texts,
        tokens=prompt_tokens(runner, texts), logits=False,
    )  # fmt: skip
    for probe, strength in zip(probes, strengths, strict=True):
        active = strength is not None and scale > 0 and strength >= threshold
        if strength is not None:
            measured_probes.append(probe)
            actual.append(active)
        results.append(
            AdversarialTestResult(
                kind=probe_kind(probe.expected_active, inverse),
                prompt=probe.text,
                passed=strength is not None and active == probe.expected_active,
                expected_active=probe.expected_active,
                activation=None if strength is None else round(strength, 6),
                detail=probe.rationale,
                measured=strength is not None,
                rival_expected_active=list(probe.rival_expected_active) or None,
            )
        )
    return results, measured_probes, actual


def measure_counterfactuals(runner, unit, submission, scale: float, policy: ReviewPolicy):
    """Measure each counterfactual pair's Δ, and whether it matches the expected Δ.

    Args:
        runner: Model hook runner that evaluates base and counterfactual prompts.
        unit: Audited unit whose peak activation strength is measured.
        submission: Audit submission supplying the counterfactual pairs to test.
        scale: Unit's maximum activation used to normalize observed deltas.
        policy: Review policy giving absolute and relative delta tolerances.

    Returns:
        List of counterfactual :class:`AdversarialTestResult` entries.
    """
    results = []
    pairs = submission.counterfactuals
    texts = [t for pair in pairs for t in (pair.base_prompt, pair.counterfactual_prompt)]
    strengths = map_layer_major(
        runner, partial(peak_strength, runner, unit), texts,
        tokens=prompt_tokens(runner, texts), logits=False,
    )  # fmt: skip
    for pair, base, cf in zip(pairs, strengths[::2], strengths[1::2], strict=True):
        both = base is not None and cf is not None
        observed = (base - cf) / scale if both and scale > 0 else 0.0
        results.append(
            AdversarialTestResult(
                kind="counterfactual",
                prompt=f"{pair.base_prompt} -> {pair.counterfactual_prompt}",
                passed=both and scale > 0 and _delta_agrees(pair.expected_delta, observed, policy),
                expected_delta=pair.expected_delta,
                observed_delta=round(observed, 6) if both else None,
                measured=both,
            )
        )
    return results


def lookahead_result(runner, unit, submission) -> AdversarialTestResult:
    """Whether ablating the unit on the base prompts agrees with the claimed mechanism.

    Args:
        runner: Model hook runner used to run ablation on the base prompts.
        unit: Audited unit whose ablation hook is applied.
        submission: Audit submission supplying base prompts and the claimed mechanism.

    Returns:
        Lookahead-consistency :class:`AdversarialTestResult` comparing claimed and
        measured mechanisms.
    """
    prompts = [p.base_prompt for p in submission.counterfactuals]
    measured = ablation_profile(runner, prompts, unit.ablation(runner))
    claimed = submission.lookahead.is_lookahead
    return AdversarialTestResult(
        kind="lookahead_consistency",
        prompt="; ".join(p.base_prompt for p in submission.counterfactuals),
        passed=measured.is_lookahead == claimed,
        detail=(
            f"claimed {'lookahead' if claimed else 'retrospective'}; measured "
            f"{'lookahead' if measured.is_lookahead else 'retrospective'} "
            f"(KL={measured.kl_divergence:.4g}, tokens={measured.target_upcoming_tokens[:5]})"
        ),
    )


def causal_readouts(submission, runner, probes, policy: ReviewPolicy, scale: float):
    """(causal metrics, joint ablation with the unit's correlated partners).

    Args:
        submission: Audit submission with unit metadata, counterfactuals and partners.
        runner: Model hook runner used to run patching and ablation interventions.
        probes: Adversarial probes whose holdouts are included in joint ablation.
        policy: Review policy giving causal patching and partner selection settings.
        scale: Unit's maximum activation used to scale the minimum causal change.

    Returns:
        Tuple ``(causal, joint)`` of causal metrics and optional joint-ablation readout.
    """
    causal = causal_metrics(
        submission,
        runner,
        freeze_downstream=policy.freeze_downstream,
        direct_effect=policy.direct_effect,
        null_neurons=policy.causal_null_neurons,
        min_change=policy.delta_abs_tolerance * scale,
    )
    return causal, _joint_ablation(submission, runner, probes, policy)


def _joint_ablation(submission, runner, probes, policy):
    """Measure joint ablation of an MLP neuron pole with its correlated partners.

    Args:
        submission: Audit submission listing correlated neurons and base prompts.
        runner: Model hook runner used to ablate the pole and its partners together.
        probes: Adversarial probes whose expected-active prompts join the test set.
        policy: Review policy setting partner lift, correlation and count thresholds.
    """
    # Ranked by co-activation lift (the scan's order); Spearman is the fallback signal.
    partners: list[int] = []
    for c in submission.correlated_neurons:
        lifted = c.coactivation_lift_lower >= policy.min_partner_lift and (
            c.coactive_tokens >= policy.min_partner_coactive
        )
        if (lifted or abs(c.spearman) >= policy.min_partner_correlation) and (
            c.neuron_idx not in partners
        ):
            partners.append(c.neuron_idx)
    partners = partners[: policy.joint_ablation_partners]
    if not partners or submission.identifier.kind != "mlp_neuron_pole":
        return None
    ident = submission.identifier
    prompts = [p.base_prompt for p in submission.counterfactuals]
    prompts += [p.text for p in probes if p.expected_active]
    return joint_ablation(runner, prompts, ident.layer, ident.neuron_idx, ident.pole, partners)


def _activation_wiring(submission, runner, probes, threshold):
    """Return wiring by attribution at the unit's peak, and how many prompts it fired on.

    The prompts are those that it should fire on: the counterfactuals' base prompts and
    the holdouts.

    Args:
        submission: Audit submission defining the unit and counterfactual base prompts.
        runner: Model hook runner used to compute attribution wiring.
        probes: Adversarial probes whose expected-active prompts are included.
        threshold: Minimum peak strength for a prompt to count as firing.
    """
    if threshold <= 0:
        return None
    prompts = [p.base_prompt for p in submission.counterfactuals]
    prompts += [p.text for p in probes if p.expected_active]
    try:
        return activation_wiring(runner, submission_unit(submission), prompts, threshold)
    except ArchitectureNotSupportedError:
        return None


def _delta_agrees(expected: float, observed: float, policy: ReviewPolicy) -> bool:
    """Observed Δ must land within max(abs_tol, rel_tol·|expected|) of the prediction.

    Non-control pairs (|expected| > abs_tol) must also have the predicted sign.

    Args:
        expected: Proposer's predicted normalized delta between base and counterfactual.
        observed: Measured normalized delta between base and counterfactual.
        policy: Review policy supplying absolute and relative delta tolerances.
    """
    tolerance = max(policy.delta_abs_tolerance, policy.delta_rel_tolerance * abs(expected))
    if abs(observed - expected) > tolerance:
        return False
    if abs(expected) <= policy.delta_abs_tolerance:
        return True
    return math.copysign(1, observed) == math.copysign(1, expected)
