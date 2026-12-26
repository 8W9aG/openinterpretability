"""Proposer self-check: re-measure the proposer's texts before review (#9205).

When a proposer measures near-miss texts while drafting, it submits those texts with the
labels that its final claim predicts. Before review, the harness measures them again and
records the proposer's specificity and sensitivity on them. Reported, not gated. The
reviewer never sees these texts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, Field

from openinterpretability.core.strict import StrictModel, UnitFloat

if TYPE_CHECKING:
    from openinterpretability.core.schemas import ReviewPolicy

MAX_SELF_CHECKS = 30
"""The most self-check texts that one hypothesis draft may carry (#9205)."""

MIN_DRAFTS = 3
"""The fewest distinct drafts a proposer writes for best-of-several selection (#9211)."""

MAX_DRAFTS = 5
"""The most distinct drafts a proposer writes for best-of-several selection (#9211)."""

SELF_CHECKS_HELP = (
    f"Up to {MAX_SELF_CHECKS} texts that you measured while drafting, each labelled by your "
    "final claim (predicted_active: true if the claim predicts active at or above the "
    "activation line, false otherwise). Include every near miss that you measured, especially "
    "any that fired above the line. Before review, the harness measures them again and "
    "records your specificity and sensitivity on them (reported, not gated). The reviewer "
    "never sees them."
)

DRAFTS_CONSIDERED_HELP = (
    f"How many distinct drafts ({MIN_DRAFTS}–{MAX_DRAFTS}) you wrote and scored on the "
    "shared test set before choosing this one. Leave null when only one draft was written."
)

PeakReader = Callable[[str], tuple[float, str, int] | None]


class SelfCheckDraft(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    text: str = Field(description="One text that you measured on this unit.")
    predicted_active: bool = Field(
        description="Whether your final claim predicts this text is active (>= activation line)."
    )


class SelfCheckReading(StrictModel):
    """One measured self-check text, its label from the final claim and whether it agreed.

    ``measured`` is ``False`` when the text has no measured token (a one-token text on a
    unit with a first-token floor). An unmeasured text has no fraction, no peak token and
    no outcome, and counts in neither share.
    """

    text: str
    predicted_active: bool
    measured: bool = True
    fraction: float | None = Field(default=None, ge=0.0)
    strength: float | None = Field(default=None, ge=0.0)
    peak_token: str | None = None
    peak_position: int | None = Field(default=None, ge=0)
    active: bool | None = None
    passed: bool | None = None


class SelfCheck(StrictModel):
    """The proposer's measured texts, re-measured on the model before review (#9205).

    Reported, not gated. The reviewer never sees these texts. ``specificity`` is the share
    of measured predicted-inactive texts that stayed below the line. ``sensitivity`` is the
    share of measured predicted-active texts that reached the line. Either share is ``None``
    when no measured text has that label.
    """

    scale: float = Field(gt=0.0, description="The unit's max activation in the scan.")
    activation_threshold: UnitFloat = Field(
        description="The activation line, as a fraction of scale."
    )
    readings: list[SelfCheckReading]
    specificity: UnitFloat | None = None
    sensitivity: UnitFloat | None = None
    balanced_accuracy: UnitFloat | None = None
    drafts_considered: int | None = Field(
        default=None,
        ge=1,
        description="Number of distinct drafts the proposer wrote and scored before submitting.",
    )


SelfCheckField = Annotated[
    SelfCheck | None,
    Field(
        default=None,
        description="The proposer's own measured texts, labelled by its final claim and "
        "re-measured before review; never shown to the reviewer (reported, not gated).",
    ),
]


def _counts(readings: Sequence[SelfCheckReading], predicted_active: bool) -> tuple[int, int]:
    """Return ``(passed, total)`` over measured ``readings`` with ``predicted_active``.

    Args:
        readings: The re-measured self-check readings.
        predicted_active: ``False`` for predicted-inactive texts, ``True`` for active.

    Returns:
        ``(passed, total)`` counts for the matching measured readings.
    """
    group = [r for r in readings if r.measured and r.predicted_active is predicted_active]
    return sum(bool(r.passed) for r in group), len(group)


def _share(readings: Sequence[SelfCheckReading], predicted_active: bool) -> float | None:
    """Return the pass share over measured ``readings`` with ``predicted_active``, or ``None``.

    Args:
        readings: The re-measured self-check readings.
        predicted_active: ``False`` for specificity, ``True`` for sensitivity.

    Returns:
        The pass share rounded to 6 decimals, or ``None`` when no measured reading matches.
    """
    passed, total = _counts(readings, predicted_active)
    return round(passed / total, 6) if total else None


def _balanced_accuracy(readings: Sequence[SelfCheckReading]) -> float | None:
    """Return balanced accuracy over measured ``readings``, or ``None`` with none.

    Reuses :func:`openinterpretability.core.analysis.rivals.balanced_accuracy` (mean recall over
    actual active and inactive classes) so competing drafts on one test set share one rule.

    Args:
        readings: The re-measured self-check readings.

    Returns:
        Balanced accuracy rounded to 6 decimals, or ``None`` when no reading is measured.
    """
    from openinterpretability.core.analysis.rivals import balanced_accuracy

    measured = [r for r in readings if r.measured]
    score = balanced_accuracy(
        [r.predicted_active for r in measured],
        [bool(r.active) for r in measured],
    )
    return None if score is None else round(score, 6)


def _measure_one(
    read_peak: PeakReader,
    scale: float,
    threshold: float,
    item: SelfCheckDraft,
) -> SelfCheckReading:
    """Measure one self-check text with ``read_peak`` and compare it with its label.

    Args:
        read_peak: Callable returning ``(strength, token, position)`` or ``None`` for a text.
        scale: Positive max activation of the unit from the scan.
        threshold: Active threshold fraction of ``scale``.
        item: One proposer self-check text and label.

    Returns:
        The reading, with ``measured=False`` when ``item.text`` has no measured token.
    """
    reading = read_peak(item.text)
    if reading is None:
        return SelfCheckReading(
            text=item.text, predicted_active=item.predicted_active, measured=False
        )
    strength, token, position = reading
    # Compare raw fraction against threshold before rounding so boundary peaks match measure.
    fraction = strength / scale
    active = fraction >= threshold
    return SelfCheckReading(
        text=item.text,
        predicted_active=item.predicted_active,
        fraction=round(fraction, 4),
        strength=round(strength, 6),
        peak_token=token,
        peak_position=position,
        active=active,
        passed=active == item.predicted_active,
    )


def measure_self_checks(
    runner: Any,
    unit: Any,
    scale: float,
    checks: Sequence[SelfCheckDraft],
    policy: ReviewPolicy | None = None,
    *,
    drafts_considered: int | None = None,
    read_peak: PeakReader | None = None,
) -> SelfCheck:
    """Measure ``checks`` on ``unit`` and return the proposer's self-check scores.

    Reuses :func:`openinterpretability.agents.proposer_refine.peak_reading`, as ``measure``
    does. A text with no measured token has ``measured=False`` and counts in no score.
    One example is a one-token text on a unit with a first-token floor.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        unit: Resolved unit handle.
        scale: Positive max activation of the unit from the scan.
        checks: The proposer's labelled self-check texts.
        policy: Review policy supplying ``activation_threshold``. Uses the default when
            ``None``.
        drafts_considered: Number of distinct drafts the proposer scored, or ``None``.
        read_peak: Optional peak reader override (for example a cached reader across drafts).

    Returns:
        The re-measured readings and their specificity, sensitivity and balanced accuracy.

    Raises:
        ValueError: When ``scale`` is not positive.

    Examples:
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> check = measure_self_checks(None, None, 4.0, [], ReviewPolicy())
        >>> (check.readings, check.specificity, check.sensitivity, check.balanced_accuracy)
        ([], None, None, None)
    """
    from openinterpretability.agents.proposer_refine import peak_reading
    from openinterpretability.core.schemas import ReviewPolicy

    if scale <= 0.0:
        raise ValueError("scale must be positive")
    active_policy = policy or ReviewPolicy()
    threshold = active_policy.activation_threshold
    reader = read_peak or (lambda text: peak_reading(runner, unit, text))
    readings = [_measure_one(reader, scale, threshold, item) for item in checks]
    return SelfCheck(
        scale=scale,
        activation_threshold=threshold,
        readings=readings,
        specificity=_share(readings, False),
        sensitivity=_share(readings, True),
        balanced_accuracy=_balanced_accuracy(readings),
        drafts_considered=drafts_considered,
    )


def format_self_check_summary(check: SelfCheck) -> str:
    """Return one summary line with ``check``'s balanced accuracy, specificity and sensitivity.

    Args:
        check: The measured self-check result.

    Returns:
        One line naming balanced accuracy, both shares, measured counts and draft count.

    Examples:
        >>> r = SelfCheckReading(
        ...     text="hi there", predicted_active=False, fraction=0.1,
        ...     strength=0.4, peak_token="hi", peak_position=0, active=False, passed=True,
        ... )
        >>> c = SelfCheck(
        ...     scale=4.0, activation_threshold=0.25, readings=[r],
        ...     specificity=1.0, sensitivity=None, balanced_accuracy=1.0,
        ... )
        >>> format_self_check_summary(c)
        'Self-check: balanced accuracy 1.00, specificity 1.00 (1/1), sensitivity n/a (0/0).'
    """
    neg_ok, neg_n = _counts(check.readings, False)
    pos_ok, pos_n = _counts(check.readings, True)
    ba = "n/a" if check.balanced_accuracy is None else f"{check.balanced_accuracy:.2f}"
    spec = "n/a" if check.specificity is None else f"{check.specificity:.2f}"
    sens = "n/a" if check.sensitivity is None else f"{check.sensitivity:.2f}"
    drafts = ""
    if check.drafts_considered is not None:
        noun = "draft" if check.drafts_considered == 1 else "drafts"
        drafts = f" (best of {check.drafts_considered} {noun})"
    return (
        f"Self-check: balanced accuracy {ba}, specificity {spec} ({neg_ok}/{neg_n}), "
        f"sensitivity {sens} ({pos_ok}/{pos_n}){drafts}."
    )


def self_check_warnings(check: SelfCheck | None, policy: ReviewPolicy | None = None) -> list[str]:
    """Return warnings when ``check`` is missing, unmeasured or below the review's gates.

    Args:
        check: The measured self-check result, or ``None`` when the draft had none.
        policy: Review policy supplying ``min_specificity`` and ``min_sensitivity``. Uses
            the default when ``None``.

    Returns:
        Warning messages, empty when the draft has measured checks meeting both gates.

    Examples:
        >>> self_check_warnings(None)
        ['Draft has no self_checks; include the texts you measured, labelled by the final claim.']
    """
    from openinterpretability.core.schemas import ReviewPolicy

    # Warn on missing or unmeasured checks too, because a missing share hides fired near misses.
    if check is None or not check.readings:
        return [
            "Draft has no self_checks; include the texts you measured, labelled by the final claim."
        ]
    active_policy = policy or ReviewPolicy()
    warnings: list[str] = []
    if not any(r.measured for r in check.readings):
        warnings.append("No self-check text was measured.")
    if check.specificity is not None and check.specificity < active_policy.min_specificity:
        warnings.append(
            f"Self-check specificity {check.specificity:.2f} is below the review gate "
            f"({active_policy.min_specificity:g})."
        )
    if check.sensitivity is not None and check.sensitivity < active_policy.min_sensitivity:
        warnings.append(
            f"Self-check sensitivity {check.sensitivity:.2f} is below the review gate "
            f"({active_policy.min_sensitivity:g})."
        )
    return warnings


def format_self_check_report(
    unit: str,
    first_token_floor: bool,
    check: SelfCheck,
    policy: ReviewPolicy | None = None,
) -> str:
    """Return ``check`` as lines of text for ``open-interpretability measure --hypothesis``.

    Args:
        unit: Human-readable unit identifier.
        first_token_floor: Whether the unit skips the first token of each text.
        check: The measured self-check result.
        policy: Review policy supplying gate thresholds. Uses the default when ``None``.

    Returns:
        A header, one line per reading, the shares summary and any warnings.

    Examples:
        >>> r = SelfCheckReading(
        ...     text="the cat", predicted_active=True, fraction=0.5,
        ...     strength=2.0, peak_token=" cat", peak_position=1, active=True, passed=True,
        ... )
        >>> c = SelfCheck(
        ...     scale=4.0, activation_threshold=0.25, readings=[r],
        ...     specificity=None, sensitivity=1.0, balanced_accuracy=1.0,
        ... )
        >>> print(format_self_check_report("m L1/N2+", False, c))
        m L1/N2+: recorded max 4; active at or above 0.25 × max (1).
        The review needs specificity >= 0.8 and sensitivity >= 0.6.
        0.500  active      pred active    PASS  ' cat'@1  'the cat'
        Self-check: balanced accuracy 1.00, specificity n/a (0/0), sensitivity 1.00 (1/1).
    """
    from openinterpretability.core.schemas import ReviewPolicy

    active_policy = policy or ReviewPolicy()
    scale, line = check.scale, check.activation_threshold
    lines = [
        f"{unit}: recorded max {scale:.4g}; active at or above {line:g} × max ({line * scale:.4g})."
    ]
    if first_token_floor:
        lines.append("The first token is not measured.")
    lines.append(
        f"The review needs specificity >= {active_policy.min_specificity:g} and sensitivity >= "
        f"{active_policy.min_sensitivity:g}."
    )
    # Show each reading in draft order so the proposer can match every failure to its claim.
    for row in check.readings:
        pred = "active" if row.predicted_active else "inactive"
        if not row.measured:
            lines.append(f"  -    unmeasured  pred {pred:<8}        {row.text!r}")
            continue
        state = "active" if row.active else "inactive"
        outcome = "PASS" if row.passed else "FAIL"
        peak = f"{row.peak_token!r}@{row.peak_position}"
        lines.append(
            f"{row.fraction:.3f}  {state:<10}  pred {pred:<8}  {outcome}  {peak}  {row.text!r}"
        )
    lines.append(format_self_check_summary(check))
    for warning in self_check_warnings(check, active_policy):
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)
