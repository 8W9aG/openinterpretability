"""Score several candidate hypothesis drafts on one shared test set (#9211).

A proposer writes 3–5 distinct drafts in working files and scores them together with
``open-interpretability measure <ev.json> --hypothesis d1.json --hypothesis d2.json ...``.
Each unique text is measured once on the unit. The winning draft has the highest balanced
accuracy among those that pass the counterfactual reproduction gate.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import click

from openinterpretability.core.rivals import MAX_RIVALS

if TYPE_CHECKING:
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.core.schemas import ReviewPolicy


def _fmt_rate(value: float | None) -> str:
    """Format an optional rate to two decimals, or ``"n/a"`` when missing.

    Args:
        value: A rate between 0 and 1, or ``None``.

    Returns:
        Formatted rate string.
    """
    return "n/a" if value is None else f"{value:.2f}"


def _pick_winner(rows: Sequence[dict[str, Any]]) -> int | None:
    """Return the index of the best eligible draft in ``rows``, or ``None``.

    An eligible draft passes the counterfactual check and has a measured balanced accuracy.
    Ties go to higher specificity, then higher sensitivity, then the earlier draft.

    Args:
        rows: Per-draft score dictionaries from :func:`measure_drafts`.

    Returns:
        Zero-based winner index, or ``None`` when no draft is eligible.
    """
    eligible = [i for i, row in enumerate(rows) if row["eligible"]]
    if not eligible:
        return None

    def rank_key(index: int) -> tuple[float, float, float, int]:
        """Return the sort key for draft ``index``: BA, specificity, sensitivity, order.

        Args:
            index: Zero-based draft index in ``rows``.

        Returns:
            Sort tuple favouring higher BA, specificity, sensitivity and earlier order.
        """
        row = rows[index]
        spec = -1.0 if row["specificity"] is None else row["specificity"]
        sens = -1.0 if row["sensitivity"] is None else row["sensitivity"]
        return (row["balanced_accuracy"], spec, sens, -index)

    return max(eligible, key=rank_key)


def _same_test_set(drafts: Sequence[tuple[str, HypothesisDraft]]) -> bool:
    """Return ``True`` when every draft shares the same non-empty ``self_checks`` text set.

    Args:
        drafts: Sequence of ``(label, draft)`` pairs.

    Returns:
        Whether all drafts have the same non-empty set of self-check texts.
    """
    if not drafts:
        return False
    first = frozenset(item.text for item in drafts[0][1].self_checks)
    if not first:
        return False
    return all(frozenset(item.text for item in d.self_checks) == first for _, d in drafts[1:])


def _score_one_draft(
    runner: Any,
    evidence: Any,
    unit: Any,
    scale: float,
    path_label: str,
    draft: HypothesisDraft,
    n_drafts: int,
    policy: ReviewPolicy,
    read_peak: Any,
) -> dict[str, Any]:
    """Score one candidate draft's self-checks and counterfactual pairs using ``read_peak``.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence naming the unit and holding its top examples.
        unit: Resolved unit handle.
        scale: Positive max activation from ``evidence``.
        path_label: Display path or label of the draft file.
        draft: Candidate hypothesis draft.
        n_drafts: Total number of candidate drafts being compared.
        policy: Review policy supplying active line, gates and delta tolerances.
        read_peak: Cached peak reader for ``unit``.

    Returns:
        Per-draft score dictionary with eligibility and warnings.
    """
    from openinterpretability.core.self_check import measure_self_checks, self_check_warnings
    from openinterpretability.measure_pairs import measure_pairs, pair_check_warnings

    draft_pairs = [
        (cf.base_prompt, cf.counterfactual_prompt, cf.expected_delta)
        for cf in draft.counterfactuals
    ]
    pair_report = measure_pairs(runner, evidence, draft_pairs, policy, read_peak=read_peak)
    check = measure_self_checks(
        runner,
        unit,
        scale,
        draft.self_checks,
        policy,
        drafts_considered=n_drafts,
        read_peak=read_peak,
    )
    # Eligibility requires passing counterfactuals and at least one measured self-check text.
    eligible = bool(pair_report["passed"]) and check.balanced_accuracy is not None
    warnings = [*self_check_warnings(check, policy), *pair_check_warnings(pair_report, policy)]
    return {
        "path": path_label,
        "explanation": draft.explanation,
        "balanced_accuracy": check.balanced_accuracy,
        "specificity": check.specificity,
        "sensitivity": check.sensitivity,
        "counterfactual_agreed": pair_report["agreed"],
        "counterfactual_measured": pair_report["measured"],
        "counterfactual_reproduction": pair_report["reproduction"],
        "counterfactual_passed": pair_report["passed"],
        "eligible": eligible,
        "warnings": warnings,
    }


def _top_warnings(same_set: bool, winner_index: int | None) -> list[str]:
    """Return top-level warnings for mismatched test sets or no eligible winner.

    Args:
        same_set: Whether all drafts share the same non-empty ``self_checks`` texts.
        winner_index: Selected winner index, or ``None``.

    Returns:
        Warning messages for the comparison report.
    """
    warnings: list[str] = []
    if not same_set:
        warnings.append(
            "Drafts do not share the same non-empty self_checks test set; "
            "score every draft on the same texts."
        )
    if winner_index is None:
        warnings.append(
            "No draft passed the counterfactual check with measured self_checks; "
            "fix or replace failing drafts and run again."
        )
    return warnings


def _cached_peak_reader(runner: Any, unit: Any):
    """Return a cached peak reader for ``unit`` on ``runner``.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        unit: Resolved unit handle.

    Returns:
        Callable mapping text to ``(strength, token, position)`` or ``None``.
    """
    from openinterpretability.agents.proposer_refine import peak_reading

    cache: dict[str, tuple[float, str, int] | None] = {}

    def read_peak(text: str) -> tuple[float, str, int] | None:
        """Read ``text``'s peak on ``unit``, caching repeated texts across drafts.

        Args:
            text: Prompt text to measure.

        Returns:
            ``(strength, token, position)``, or ``None`` when unmeasured.
        """
        if text not in cache:
            cache[text] = peak_reading(runner, unit, text)
        return cache[text]

    return read_peak


def measure_drafts(
    runner: Any,
    evidence: Any,
    drafts: Sequence[tuple[str, HypothesisDraft]],
    policy: ReviewPolicy,
) -> dict[str, Any]:
    """Score candidate ``drafts`` on ``evidence``'s unit and pick the best eligible draft.

    Each unique text across all drafts' ``self_checks`` and ``counterfactuals`` is measured
    once through a shared cache. The winner has the highest balanced accuracy among drafts
    that pass ``policy.min_counterfactual_reproduction``.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence naming the unit and holding its top examples.
        drafts: Candidate ``(path_or_label, draft)`` pairs to score together.
        policy: Review policy supplying active line, gates and delta tolerances.

    Returns:
        Unit metadata, shared-test-set flag, winner index and path, per-draft scores and
        top-level warnings.

    Raises:
        click.ClickException: When ``evidence`` has no positive max activation.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> measure_drafts(None, SimpleNamespace(top_examples=[]), [], ReviewPolicy())
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: The evidence has no positive max activation.
    """
    from openinterpretability.harness.units import submission_unit

    scale = max((e.max_activation for e in evidence.top_examples), default=0.0)
    if scale <= 0.0:
        raise click.ClickException("The evidence has no positive max activation.")
    unit = submission_unit(evidence)
    read_peak = _cached_peak_reader(runner, unit)
    # Score every draft with the same cached readings so shared texts run once.
    n_drafts = len(drafts)
    rows = [
        _score_one_draft(runner, evidence, unit, scale, label, draft, n_drafts, policy, read_peak)
        for label, draft in drafts
    ]
    same_set = _same_test_set(drafts)
    winner_index = _pick_winner(rows)
    return {
        "unit": str(evidence.identifier),
        "max_activation": scale,
        "activation_threshold": policy.activation_threshold,
        "first_token_floor": bool(evidence.first_token_floor),
        "min_specificity": policy.min_specificity,
        "min_sensitivity": policy.min_sensitivity,
        "min_counterfactual_reproduction": policy.min_counterfactual_reproduction,
        "drafts_considered": n_drafts,
        "same_test_set": same_set,
        "winner_index": winner_index,
        "winner_path": None if winner_index is None else rows[winner_index]["path"],
        "drafts": rows,
        "warnings": _top_warnings(same_set, winner_index),
    }


def _draft_lines(row: dict[str, Any], index: int, is_winner: bool) -> list[str]:
    """Return the summary line and any indented warning lines for one draft ``row``.

    Args:
        row: One draft entry from :func:`measure_drafts`.
        index: One-based display index of the draft.
        is_winner: Whether ``row`` is the selected winner.

    Returns:
        Formatted lines for this draft.
    """
    ba = _fmt_rate(row["balanced_accuracy"])
    spec = _fmt_rate(row["specificity"])
    sens = _fmt_rate(row["sensitivity"])
    cf_rate = _fmt_rate(row["counterfactual_reproduction"])
    cf_status = "PASS" if row["counterfactual_passed"] else "FAIL"
    mark = "  <- WINNER" if is_winner else ""
    lines = [
        f"{index}. {row['path']}  BA {ba}  spec {spec}  sens {sens}  "
        f"cf {row['counterfactual_agreed']}/{row['counterfactual_measured']} "
        f"({cf_rate}, {cf_status}){mark}"
    ]
    lines.extend(f"   Warning ({row['path']}): {warning}" for warning in row["warnings"])
    return lines


def format_drafts_report(report: dict[str, Any]) -> str:
    """Return ``report`` from :func:`measure_drafts` as readable comparison lines.

    Args:
        report: The result of :func:`measure_drafts`.

    Returns:
        Header lines, one scored row per draft, winner summary and any warnings.

    Examples:
        >>> report = {
        ...     "unit": "m L1/N2+", "max_activation": 4.0, "activation_threshold": 0.25,
        ...     "first_token_floor": False, "min_specificity": 0.8, "min_sensitivity": 0.6,
        ...     "min_counterfactual_reproduction": 0.75, "drafts_considered": 2,
        ...     "same_test_set": True, "winner_index": 0, "winner_path": "d1.json",
        ...     "drafts": [
        ...         {"path": "d1.json", "balanced_accuracy": 0.9, "specificity": 0.8,
        ...          "sensitivity": 1.0, "counterfactual_agreed": 3,
        ...          "counterfactual_measured": 3, "counterfactual_reproduction": 1.0,
        ...          "counterfactual_passed": True, "eligible": True, "warnings": []},
        ...         {"path": "d2.json", "balanced_accuracy": 0.5, "specificity": 0.5,
        ...          "sensitivity": 0.5, "counterfactual_agreed": 3,
        ...          "counterfactual_measured": 3, "counterfactual_reproduction": 1.0,
        ...          "counterfactual_passed": True, "eligible": True, "warnings": []},
        ...     ],
        ...     "warnings": [],
        ... }
        >>> print(format_drafts_report(report))
        m L1/N2+: recorded max 4; active at or above 0.25 × max (1).
        Gates: specificity >= 0.8, sensitivity >= 0.6, counterfactuals >= 0.75.
        1. d1.json  BA 0.90  spec 0.80  sens 1.00  cf 3/3 (1.00, PASS)  <- WINNER
        2. d2.json  BA 0.50  spec 0.50  sens 0.50  cf 3/3 (1.00, PASS)
        Winner: draft 1 (d1.json), balanced accuracy 0.90 across 2 drafts.
        Submit it with up to 3 other drafts' explanations in rivals and drafts_considered=2.
    """
    scale, line = report["max_activation"], report["activation_threshold"]
    lines = [
        f"{report['unit']}: recorded max {scale:.4g}; active at or above {line:g} × max "
        f"({line * scale:.4g})."
    ]
    if report["first_token_floor"]:
        lines.append("The first token is not measured.")
    lines.append(
        f"Gates: specificity >= {report['min_specificity']:g}, "
        f"sensitivity >= {report['min_sensitivity']:g}, "
        f"counterfactuals >= {report['min_counterfactual_reproduction']:g}."
    )
    winner = report["winner_index"]
    # List drafts in input order so each row matches its working file number.
    for idx, row in enumerate(report["drafts"], 1):
        lines.extend(_draft_lines(row, idx, idx - 1 == winner))
    n_drafts = report["drafts_considered"]
    if winner is not None:
        win = report["drafts"][winner]
        lines.append(
            f"Winner: draft {winner + 1} ({win['path']}), "
            f"balanced accuracy {win['balanced_accuracy']:.2f} across {n_drafts} drafts."
        )
        lines.append(
            f"Submit it with up to {MAX_RIVALS} other drafts' explanations in rivals "
            f"and drafts_considered={n_drafts}."
        )
    else:
        lines.append(f"Winner: none (0 of {n_drafts} drafts eligible).")
    lines.extend(f"Warning: {warning}" for warning in report["warnings"])
    return "\n".join(lines)
