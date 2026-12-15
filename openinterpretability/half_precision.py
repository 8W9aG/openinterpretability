"""Reproducing records made in a 16-bit dtype (bfloat16 or float16), issue #2995.

16-bit rounding moves a number by a few percent from one device to another. So a 16-bit
review is reproduced in float32, and compared within ``reproduce.HALF_TOLERANCE``
(``docs/analyses/half-precision-reproduce.md``). A pass/fail can then flip where rounding
moves a number across its threshold. These helpers check that the record's own results
follow from its own numbers, and its decision from its results.
"""

from __future__ import annotations

HALF = frozenset({"bfloat16", "float16"})
ROUNDING = 1e-6  # records round activations and deltas to 6 decimals


def reproduction_dtype(dtype: str) -> str:
    """The dtype to reproduce a record in: float32 for a 16-bit record, else its own.

    Args:
        dtype: The recorded dtype name to map.

    Returns:
        ``"float32"`` when ``dtype`` is in :data:`HALF`, else ``dtype``.

    Examples:
        >>> reproduction_dtype("bfloat16"), reproduction_dtype("float32")
        ('float32', 'float32')
    """
    return "float32" if dtype in HALF else dtype


def compare_dtype(stage: str, pinned: str, loaded: str, report) -> None:
    """Fail when ``loaded`` is not a dtype that ``stage`` (the record or its scan) may use.

    A 16-bit pin may be reproduced in float32, with a warning that its numbers are compared
    within the 16-bit tolerance.

    Args:
        stage: The stage name, such as the record or its scan.
        pinned: The dtype name that ``stage`` pins, or ``"auto"``.
        loaded: The dtype name of the loaded model weights.
        report: The report object that collects failures and warnings.

    Examples:
        >>> from types import SimpleNamespace
        >>> report = SimpleNamespace(warnings=[], fail=lambda msg: None)
        >>> compare_dtype("scan", "bfloat16", "float32", report)
        >>> len(report.warnings)
        1
    """
    if pinned not in {"auto", loaded} and reproduction_dtype(pinned) != loaded:
        report.fail(f"loaded {loaded} weights; the {stage} pins {pinned}")
    elif pinned in HALF and loaded != pinned:
        report.warnings.append(
            f"reproduced in {loaded}; the {stage} pins {pinned}, so its numbers are compared "
            "within the 16-bit tolerance"
        )


def recorded_pass(result, policy, scale: float) -> bool | None:
    """What the decision rule gives for ``result``'s own recorded number, or None.

    A probe passes when its activation is at or above the threshold exactly when it is
    expected to be active. A counterfactual passes when its Δ agrees with the expected Δ.
    Other kinds (lookahead) have no single number, so they get None. Records round
    numbers to 6 decimals, so a number within that rounding of its boundary gets None too.

    Args:
        result: One recorded adversarial test result.
        policy: The review policy with thresholds and tolerances.
        scale: The positive activation scale factor for the unit.

    Returns:
        ``True`` or ``False`` when the recorded value settles pass or fail outside
        :data:`ROUNDING`, else ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> item = SimpleNamespace(
        ...     measured=True, kind="hard_negative", activation=0.0, expected_active=False
        ... )
        >>> recorded_pass(item, ReviewPolicy(), 1.0)
        True
    """
    from openinterpretability.agents.review_measurements import _delta_agrees

    if not result.measured or scale <= 0:
        return None
    if result.kind in {"hard_negative", "positive_holdout"}:
        if result.activation is None:
            return False

        def rule(x):
            """Return whether activation ``x`` passes the probe threshold.

            Args:
                x: The probe activation value to test.
            """
            return (x >= policy.activation_threshold * scale) == result.expected_active

        number = result.activation
    elif result.kind == "counterfactual":
        if result.observed_delta is None or result.expected_delta is None:
            return False

        def rule(x):
            """Return whether delta ``x`` agrees with the expected delta.

            Args:
                x: The counterfactual delta value to test.
            """
            return _delta_agrees(result.expected_delta, x, policy)

        number = result.observed_delta
    else:
        return None
    low, high = rule(number - ROUNDING), rule(number + ROUNDING)
    return low if low == high else None


def rederived(verdict):
    """``verdict`` with its metrics and status computed again from its own recorded results.

    Args:
        verdict: The recorded verdict whose metrics and status to recompute.

    Returns:
        Copy of ``verdict`` with recomputed ``metrics``, ``status``, and ``confidence_score``.

    Examples:
        >>> from datetime import datetime, timezone
        >>> from openinterpretability.agents.reviewer import review_metrics
        >>> from openinterpretability.core.schemas import (
        ...     AdversarialTestResult,
        ...     ReviewPolicy,
        ...     VerificationVerdict,
        ... )
        >>> policy = ReviewPolicy()
        >>> res = [
        ...     AdversarialTestResult(
        ...         kind="hard_negative", prompt="a", passed=True, expected_active=False,
        ...         activation=0.0,
        ...     ),
        ...     AdversarialTestResult(
        ...         kind="positive_holdout", prompt="b", passed=True, expected_active=True,
        ...         activation=0.9,
        ...     ),
        ... ]
        >>> verdict = VerificationVerdict(
        ...     status="REJECTED",
        ...     confidence_score=0.0,
        ...     adversarial_test_results=res,
        ...     reviewer_agent_model="test",
        ...     timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        ...     metrics=review_metrics(res, policy, independent=True),
        ...     policy=policy,
        ... )
        >>> out = rederived(verdict)
        >>> out.status, out.confidence_score
        ('NEEDS_REVISION', 1.0)
    """
    from openinterpretability.agents.reviewer import decide, review_metrics

    m = verdict.metrics
    baseline = (
        (m.confound_baseline, m.confound_baseline_accuracy)
        if m.confound_baseline is not None
        else None
    )
    metrics = review_metrics(
        verdict.adversarial_test_results,
        verdict.policy,
        independent=m.independent_review,
        baseline=baseline,
        active_share=m.active_share,
        first_token_floor=m.first_token_floor,
    )
    return verdict.model_copy(
        update={
            "metrics": metrics,
            "status": decide(metrics, verdict.policy),
            "confidence_score": metrics.balanced_accuracy,
        }
    )
