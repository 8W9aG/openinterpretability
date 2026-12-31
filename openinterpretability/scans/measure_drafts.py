"""Score several candidate hypothesis drafts on one shared test set (#9211).

A proposer writes 3–5 distinct drafts in working files and scores them together with
repeatable ``--hypothesis`` on ``open-interpretability measure``. Each unique text is
measured once on the unit. The winner has the highest balanced accuracy among drafts
passing counterfactual reproduction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from openinterpretability.core.analysis.rivals import MAX_RIVALS
from openinterpretability.scans.measure_simulate import (
    DEFAULT_SIMULATE_WINDOWS,
    sample_scan_windows,
    simulate_windows,
)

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


def _pick_winner(rows: Sequence[dict[str, Any]], use_jev: bool = False) -> int | None:
    """Return the index of the best eligible draft in ``rows``, or ``None``.

    An eligible draft passes the counterfactual check and has a score.
    When ``use_jev`` is true, Jev AUROC ranks drafts first, then self-check BA,
    specificity, sensitivity and earlier order.

    Args:
        rows: Per-draft score dictionaries from :func:`measure_drafts`.
        use_jev: Rank by Jev simulation AUROC before self-check balanced accuracy.

    Returns:
        Zero-based winner index, or ``None`` when no draft is eligible.
    """
    eligible = [i for i, row in enumerate(rows) if row["eligible"]]
    if not eligible:
        return None

    # Use Jev AUROC first when enabled, because calibration showed AUROC beats cutoffs within-unit.
    def rank_key(index: int) -> tuple[float, float, float, float, int]:
        """Return the sort key for draft ``index``.

        Args:
            index: Zero-based draft index in ``rows``.

        Returns:
            Sort tuple favouring higher Jev AUROC, BA, specificity, sensitivity and order.
        """
        row = rows[index]
        jev_roc = -1.0 if not use_jev or row.get("jev_auroc") is None else row["jev_auroc"]
        ba = -1.0 if row["balanced_accuracy"] is None else row["balanced_accuracy"]
        spec = -1.0 if row["specificity"] is None else row["specificity"]
        sens = -1.0 if row["sensitivity"] is None else row["sensitivity"]
        return (jev_roc, ba, spec, sens, -index)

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
    sim_sample: dict[str, Any] | None = None,
    jev_transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score one candidate draft's self-checks, counterfactual pairs and optional Jev AUROC.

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
        sim_sample: Pre-sampled held-in scan windows for Jev scoring, or ``None``.
        jev_transport: Optional Jev transport callable for tests.

    Returns:
        Per-draft score dictionary with eligibility and warnings.
    """
    from openinterpretability.core.runtime.self_check import (
        measure_self_checks,
        self_check_warnings,
    )
    from openinterpretability.scans.measure_pairs import measure_pairs, pair_check_warnings

    draft_pairs = [
        (cf.base_prompt, cf.counterfactual_prompt, cf.expected_delta)
        for cf in draft.counterfactuals
    ]
    pair_report = measure_pairs(runner, evidence, draft_pairs, policy, read_peak=read_peak)
    check = measure_self_checks(
        runner, unit, scale, draft.self_checks, policy,
        drafts_considered=n_drafts, read_peak=read_peak,
    )  # fmt: skip
    sim = (
        simulate_windows(evidence, draft.explanation, sim_sample, transport=jev_transport)
        if sim_sample is not None
        else None
    )
    has_score = check.balanced_accuracy is not None or (
        sim is not None and sim["auroc"] is not None
    )
    warns = [*self_check_warnings(check, policy), *pair_check_warnings(pair_report, policy)]
    # Eligibility requires passing counterfactuals and at least one measured score.
    row: dict[str, Any] = {
        "path": path_label, "explanation": draft.explanation,
        "balanced_accuracy": check.balanced_accuracy, "specificity": check.specificity,
        "sensitivity": check.sensitivity, "counterfactual_agreed": pair_report["agreed"],
        "counterfactual_measured": pair_report["measured"],
        "counterfactual_reproduction": pair_report["reproduction"],
        "counterfactual_passed": pair_report["passed"],
        "eligible": bool(pair_report["passed"]) and has_score, "warnings": warns,
    }  # fmt: skip
    if sim is not None:
        row["jev_auroc"] = sim["auroc"]
        row["jev_balanced_accuracy"] = sim["balanced_accuracy"]
    return row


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


def _jev_meta(sim_sample: dict[str, Any]) -> dict[str, Any]:
    """Return Jev simulation sample metadata for the multi-draft report.

    Args:
        sim_sample: Held-in scan window sample from :func:`sample_scan_windows`.

    Returns:
        Summary dictionary with model, threshold, corpus and window counts.
    """
    from openinterpretability.agents import jev

    return {
        "model": jev.MODEL, "threshold": jev.SIMULATION_THRESHOLD,
        "corpus": sim_sample["corpus"], "n_windows": len(sim_sample["windows"]),
        "n_top": sim_sample["n_top"], "n_weak": sim_sample["n_weak"],
        "n_inactive": sim_sample["n_inactive"],
    }  # fmt: skip


def measure_drafts(
    runner: Any,
    evidence: Any,
    drafts: Sequence[tuple[str, HypothesisDraft]],
    policy: ReviewPolicy,
    *,
    use_jev: bool = False,
    corpus_path: Path | None = None,
    n_windows: int = DEFAULT_SIMULATE_WINDOWS,
    seed: int = 0,
    jev_transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score candidate ``drafts`` on ``evidence``'s unit and pick the best eligible draft.

    Each unique text across all drafts' ``self_checks`` and ``counterfactuals`` is measured
    once through a shared cache. With ``use_jev``, one shared held-in scan window sample
    scores every draft with Jev and ranks eligible drafts by Jev AUROC (#9220).

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence naming the unit and holding its top examples.
        drafts: Candidate ``(path_or_label, draft)`` pairs to score together.
        policy: Review policy supplying active line, gates and delta tolerances.
        use_jev: Score each draft with Jev on shared held-in scan windows.
        corpus_path: Optional corpus path for Jev scan window sampling.
        n_windows: Target held-in window count when ``use_jev`` is true.
        seed: Deterministic RNG seed for Jev window sampling.
        jev_transport: Optional Jev transport callable for tests.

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
    sim_sample = (
        sample_scan_windows(
            runner, evidence, policy, corpus_path=corpus_path, n_windows=n_windows, seed=seed
        )
        if use_jev
        else None
    )
    from functools import partial

    # Score every draft with the same cached readings so shared texts run once.
    n_drafts = len(drafts)
    score = partial(
        _score_one_draft, runner, evidence, unit, scale,
        n_drafts=n_drafts, policy=policy, read_peak=read_peak,
        sim_sample=sim_sample, jev_transport=jev_transport,
    )  # fmt: skip
    rows = [score(path_label=label, draft=draft) for label, draft in drafts]
    same_set, winner_index = _same_test_set(drafts), _pick_winner(rows, use_jev=use_jev)
    report: dict[str, Any] = {
        "unit": str(evidence.identifier), "max_activation": scale,
        "activation_threshold": policy.activation_threshold,
        "first_token_floor": bool(evidence.first_token_floor),
        "min_specificity": policy.min_specificity, "min_sensitivity": policy.min_sensitivity,
        "min_counterfactual_reproduction": policy.min_counterfactual_reproduction,
        "drafts_considered": n_drafts, "same_test_set": same_set,
        "winner_index": winner_index,
        "winner_path": None if winner_index is None else rows[winner_index]["path"],
        "drafts": rows, "warnings": _top_warnings(same_set, winner_index),
    }  # fmt: skip
    if sim_sample is not None:
        report["jev_simulation"] = _jev_meta(sim_sample)
    return report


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
    jev_part = (
        f"  jev AUROC {_fmt_rate(row['jev_auroc'])} BA {_fmt_rate(row['jev_balanced_accuracy'])}"
        if "jev_auroc" in row
        else ""
    )
    lines = [
        f"{index}. {row['path']}{jev_part}  BA {ba}  spec {spec}  sens {sens}  "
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
        if report.get("jev_simulation") and win.get("jev_auroc") is not None:
            metric = (
                f"Jev AUROC {win['jev_auroc']:.2f} (BA {_fmt_rate(win['jev_balanced_accuracy'])})"
            )
        else:
            metric = f"balanced accuracy {win['balanced_accuracy']:.2f}"
        lines.append(
            f"Winner: draft {winner + 1} ({win['path']}), {metric} across {n_drafts} drafts."
        )
        lines.append(
            f"Submit it with up to {MAX_RIVALS} other drafts' explanations in rivals "
            f"and drafts_considered={n_drafts}."
        )
    else:
        lines.append(f"Winner: none (0 of {n_drafts} drafts eligible).")
    lines.extend(f"Warning: {warning}" for warning in report["warnings"])
    return "\n".join(lines)


def _run_drafts_mode(
    evidence_file: Path,
    hypothesis_files: tuple[Path, ...],
    policy: ReviewPolicy,
    as_json: bool,
    device: str,
    dtype: str,
    *,
    use_jev: bool = False,
    corpus: Path | None = None,
    windows: int = DEFAULT_SIMULATE_WINDOWS,
    seed: int = 0,
) -> None:
    """Validate ``hypothesis_files``, score them with one cache, and print the ranking.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        hypothesis_files: Two or more hypothesis draft JSON files.
        policy: Review policy supplying gate thresholds.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.
        use_jev: Also score each draft with Jev on shared held-in scan windows.
        corpus: Optional scan corpus path for Jev simulation.
        windows: Target held-in window count for Jev simulation.
        seed: Deterministic RNG seed for Jev sampling.

    Raises:
        click.ClickException: When Jev fails or the evidence has no positive max activation.
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.cli.auditing.cli_measure import _echo_json, _load_evidence_runner
    from openinterpretability.core.exceptions import AgentError

    # Validate every draft file before loading the model so schema errors fail fast.
    loaded = [
        (str(p), HypothesisDraft.model_validate_json(p.read_text(encoding="utf-8")))
        for p in hypothesis_files
    ]
    evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
    try:
        report = measure_drafts(
            runner, evidence, loaded, policy,
            use_jev=use_jev, corpus_path=corpus, n_windows=windows, seed=seed,
        )  # fmt: skip
    except AgentError as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_json(report) if as_json else click.echo(format_drafts_report(report))
