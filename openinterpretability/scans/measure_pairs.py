"""Measure counterfactual pairs against a unit before submission (#9210).

A proposer uses ``open-interpretability measure`` with ``--pair`` or ``--hypothesis``
to check each pair's observed change against its ``expected_delta`` before review.
Agreement reuses :func:`openinterpretability.agents.review_measurements._delta_agrees`
and the policy tolerances so pre-submission checks match the review rule.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from openinterpretability.core.schemas import ReviewPolicy

PeakReader = Callable[[str], tuple[float, str, int] | None]


def _measure_one_pair(
    read_peak: PeakReader,
    scale: float,
    pair: tuple[str, str, float],
    policy: ReviewPolicy,
) -> dict[str, Any]:
    """Measure one counterfactual pair with ``read_peak`` and check delta agreement.

    Args:
        read_peak: Callable returning ``(strength, token, position)`` or ``None`` for a text.
        scale: Positive max activation of the unit from the scan.
        pair: ``(base_prompt, counterfactual_prompt, expected_delta)``.
        policy: Review policy supplying delta agreement tolerances.

    Returns:
        One pair reading dictionary with ``measured``, peak details, ``observed_delta``
        and ``agrees`` when both prompts have at least one measured token.
    """
    from openinterpretability.agents.review_measurements import _delta_agrees

    base_prompt, cf_prompt, expected_delta = pair
    base_reading = read_peak(base_prompt)
    cf_reading = read_peak(cf_prompt)
    row: dict[str, Any] = {
        "base_prompt": base_prompt,
        "counterfactual_prompt": cf_prompt,
        "expected_delta": expected_delta,
        "measured": False,
    }
    if base_reading is not None:
        base_strength, base_tok, base_pos = base_reading
        row |= {
            "base_fraction": round(base_strength / scale, 4),
            "base_strength": round(base_strength, 6),
            "base_peak_token": base_tok,
            "base_peak_position": base_pos,
        }
    if cf_reading is not None:
        cf_strength, cf_tok, cf_pos = cf_reading
        row |= {
            "counterfactual_fraction": round(cf_strength / scale, 4),
            "counterfactual_strength": round(cf_strength, 6),
            "counterfactual_peak_token": cf_tok,
            "counterfactual_peak_position": cf_pos,
        }
    if base_reading is not None and cf_reading is not None:
        # Pass the unrounded delta to _delta_agrees so boundary pairs match the review.
        observed = (base_reading[0] - cf_reading[0]) / scale
        row |= {
            "measured": True,
            "observed_delta": round(observed, 6),
            "agrees": _delta_agrees(expected_delta, observed, policy),
        }
    return row


def pair_check_warnings(
    report: dict[str, Any],
    policy: ReviewPolicy | None = None,
) -> list[str]:
    """Return warnings when pairs are unmeasured or reproduction misses the review gate.

    Args:
        report: The result of :func:`measure_pairs`.
        policy: Review policy supplying ``min_counterfactual_reproduction``. Uses the
            default when ``None``.

    Returns:
        Warning messages, empty when every pair is measured and the share passes.

    Examples:
        >>> pair_check_warnings({"pairs": [], "agreed": 0, "measured": 0})
        ['No counterfactual pair was measured.']
    """
    from openinterpretability.core.schemas import ReviewPolicy

    active_policy = policy or ReviewPolicy()
    measured = report["measured"]
    if measured == 0:
        return ["No counterfactual pair was measured."]
    warnings: list[str] = []
    unmeasured = len(report["pairs"]) - measured
    if unmeasured:
        noun = "pair was" if unmeasured == 1 else "pairs were"
        warnings.append(f"{unmeasured} counterfactual {noun} unmeasured.")
    reproduction = report["agreed"] / measured
    if reproduction < active_policy.min_counterfactual_reproduction:
        warnings.append(
            f"Counterfactual reproduction {reproduction:.2f} is below the review gate "
            f"({active_policy.min_counterfactual_reproduction:g})."
        )
    return warnings


def measure_pairs(
    runner: Any,
    evidence: Any,
    pairs: Sequence[tuple[str, str, float]],
    policy: ReviewPolicy,
    *,
    read_peak: PeakReader | None = None,
) -> dict[str, Any]:
    """Measure each counterfactual pair on ``evidence``'s unit and check delta agreement.

    Each pair is ``(base_prompt, counterfactual_prompt, expected_delta)``. Agreement reuses
    :func:`openinterpretability.agents.review_measurements._delta_agrees` with ``policy``'s
    tolerances. The agreeing share compares against ``policy.min_counterfactual_reproduction``.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence that names the unit and holds its top examples.
        pairs: Counterfactual pairs as ``(base_prompt, counterfactual_prompt, expected_delta)``.
        policy: Review policy supplying delta tolerances and the reproduction gate.
        read_peak: Optional peak reader override (for example a cached reader across drafts).

    Returns:
        The unit, recorded max, tolerances, gate, per-pair readings, agreeing share and
        any warnings.

    Raises:
        click.ClickException: When ``evidence`` has no positive max activation.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> measure_pairs(None, SimpleNamespace(top_examples=[]), [], ReviewPolicy())
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The evidence has no positive max activation.
    """
    from openinterpretability.agents.proposer_refine import peak_reading
    from openinterpretability.harness.units import submission_unit

    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise click.ClickException("The evidence has no positive max activation.")
    unit = submission_unit(evidence)
    reader = read_peak or (lambda text: peak_reading(runner, unit, text))
    rows = [_measure_one_pair(reader, scale, pair, policy) for pair in pairs]
    # Unmeasured pairs count in neither side of the share, matching reviewer._pass_rate.
    measured_rows = [row for row in rows if row["measured"]]
    agreed = sum(1 for row in measured_rows if row["agrees"])
    raw_share = agreed / len(measured_rows) if measured_rows else None
    report: dict[str, Any] = {
        "unit": str(evidence.identifier),
        "max_activation": scale,
        "first_token_floor": bool(evidence.first_token_floor),
        "delta_abs_tolerance": policy.delta_abs_tolerance,
        "delta_rel_tolerance": policy.delta_rel_tolerance,
        "min_counterfactual_reproduction": policy.min_counterfactual_reproduction,
        "pairs": rows,
        "agreed": agreed,
        "measured": len(measured_rows),
        "reproduction": None if raw_share is None else round(raw_share, 6),
        "passed": raw_share is not None and raw_share >= policy.min_counterfactual_reproduction,
    }
    report["warnings"] = pair_check_warnings(report, policy)
    return report


def _endpoint_text(row: dict[str, Any], prefix: str) -> str:
    """Format the peak fraction and token for one side of a pair.

    Args:
        row: One pair reading from :func:`measure_pairs`.
        prefix: Key prefix, ``"base"`` or ``"counterfactual"``.

    Returns:
        Peak fraction and token annotation, or ``"unmeasured"``.
    """
    fraction_key = f"{prefix}_fraction"
    if fraction_key not in row:
        return "unmeasured"
    tok = row[f"{prefix}_peak_token"]
    pos = row[f"{prefix}_peak_position"]
    return f"{row[fraction_key]:.3f} ({tok!r}@{pos})"


def format_pair_lines(report: dict[str, Any]) -> list[str]:
    """Return the per-pair lines, summary line and warnings for ``report``.

    Args:
        report: The result of :func:`measure_pairs`.

    Returns:
        One line for each pair, the agreeing-share summary line and any warning lines.

    Examples:
        >>> report = {
        ...     "min_counterfactual_reproduction": 0.75,
        ...     "pairs": [{
        ...         "base_prompt": "a", "counterfactual_prompt": "b",
        ...         "expected_delta": 0.5, "measured": True,
        ...         "base_fraction": 0.6, "base_peak_token": "a", "base_peak_position": 0,
        ...         "counterfactual_fraction": 0.1, "counterfactual_peak_token": "b",
        ...         "counterfactual_peak_position": 0,
        ...         "observed_delta": 0.5, "agrees": True,
        ...     }],
        ...     "agreed": 1, "measured": 1, "reproduction": 1.0, "passed": True, "warnings": [],
        ... }
        >>> print("\\n".join(format_pair_lines(report)))
        observed +0.500  expected +0.500  agree       base 0.600 ('a'@0) 'a' -> cf 0.100 ('b'@0) 'b'
        Counterfactuals: 1/1 agree (1.00; need >= 0.75, PASS).
    """
    lines: list[str] = []
    # Print pairs in draft order so the proposer can map each disagreement back to its edit.
    for row in report["pairs"]:
        base_part = _endpoint_text(row, "base")
        cf_part = _endpoint_text(row, "counterfactual")
        prompts = (
            f"base {base_part} {row['base_prompt']!r} -> "
            f"cf {cf_part} {row['counterfactual_prompt']!r}"
        )
        if not row["measured"]:
            lines.append(
                f"observed    -    expected {row['expected_delta']:+.3f}  "
                f"{'unmeasured':<10}  {prompts}"
            )
            continue
        verdict = "agree" if row["agrees"] else "disagree"
        lines.append(
            f"observed {row['observed_delta']:+.3f}  expected {row['expected_delta']:+.3f}  "
            f"{verdict:<10}  {prompts}"
        )
    min_repro = report["min_counterfactual_reproduction"]
    if report["reproduction"] is None:
        lines.append(f"Counterfactuals: 0/0 agree (n/a; need >= {min_repro:g}, FAIL).")
    else:
        status = "PASS" if report["passed"] else "FAIL"
        lines.append(
            f"Counterfactuals: {report['agreed']}/{report['measured']} agree "
            f"({report['reproduction']:.2f}; need >= {min_repro:g}, {status})."
        )
    for warning in report["warnings"]:
        lines.append(f"Warning: {warning}")
    return lines


def format_pairs_report(report: dict[str, Any]) -> str:
    """Return ``report`` from :func:`measure_pairs` as lines of text.

    Args:
        report: The result of :func:`measure_pairs`.

    Returns:
        A header, one line for each pair, the agreeing share and any warnings.

    Examples:
        >>> report = {
        ...     "unit": "m L1/N2+", "max_activation": 4.0, "first_token_floor": True,
        ...     "delta_abs_tolerance": 0.1, "delta_rel_tolerance": 0.5,
        ...     "min_counterfactual_reproduction": 0.75,
        ...     "pairs": [{
        ...         "base_prompt": "c", "counterfactual_prompt": "cd",
        ...         "expected_delta": 0.5, "measured": False,
        ...         "counterfactual_fraction": 0.1, "counterfactual_peak_token": "d",
        ...         "counterfactual_peak_position": 1,
        ...     }],
        ...     "agreed": 0, "measured": 0, "reproduction": None, "passed": False,
        ...     "warnings": ["No counterfactual pair was measured."],
        ... }
        >>> print(format_pairs_report(report))
        m L1/N2+: recorded max 4; delta tolerance max(0.1, 0.5 × |expected|).
        The first token is not measured.
        The review needs counterfactual reproduction >= 0.75.
        observed    -    expected +0.500  unmeasured  base unmeasured 'c' -> cf 0.100 ('d'@1) 'cd'
        Counterfactuals: 0/0 agree (n/a; need >= 0.75, FAIL).
        Warning: No counterfactual pair was measured.
    """
    scale = report["max_activation"]
    abs_tol = report["delta_abs_tolerance"]
    rel_tol = report["delta_rel_tolerance"]
    min_repro = report["min_counterfactual_reproduction"]
    lines = [
        f"{report['unit']}: recorded max {scale:.4g}; "
        f"delta tolerance max({abs_tol:g}, {rel_tol:g} × |expected|)."
    ]
    if report["first_token_floor"]:
        lines.append("The first token is not measured.")
    lines.append(f"The review needs counterfactual reproduction >= {min_repro:g}.")
    lines.extend(format_pair_lines(report))
    return "\n".join(lines)


def check_finite_deltas(pairs: Iterable[tuple[str, str, float]]) -> None:
    """Refuse a ``--pair`` with an ``expected_delta`` that is not finite.

    Args:
        pairs: The pairs, as ``(base, counterfactual, expected_delta)``.

    Raises:
        click.UsageError: When any ``expected_delta`` is not finite.

    Examples:
        >>> check_finite_deltas([("a", "b", float("nan"))])
        Traceback (most recent call last):
        ...
        click.exceptions.UsageError: Expected delta must be finite, got nan.
    """
    for _base, _cf, expected in pairs:
        if not math.isfinite(expected):
            raise click.UsageError(f"Expected delta must be finite, got {expected!r}.")


def _run_pairs_mode(
    evidence_file: Path,
    pairs: tuple[tuple[str, str, float], ...],
    policy: ReviewPolicy,
    as_json: bool,
    device: str,
    dtype: str,
) -> None:
    """Validate ``pairs``, measure each pair on the unit, and print the report.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        pairs: The ``--pair`` triples ``(base, counterfactual, expected_delta)``.
        policy: Review policy supplying delta tolerances and reproduction gate.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.

    Raises:
        click.UsageError: When any ``expected_delta`` is not finite.
    """
    from openinterpretability.cli.auditing.cli_measure import _echo_json, _load_evidence_runner

    check_finite_deltas(pairs)
    evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
    report = measure_pairs(runner, evidence, pairs, policy)
    _echo_json(report) if as_json else click.echo(format_pairs_report(report))
