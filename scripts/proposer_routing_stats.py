"""Statistical helpers and record loading for proposer-routing analysis (#9213).

This module loads experiment records from ``wiki/experiments/``. It computes Wilson
intervals, unit-clustered bootstrap gaps, difference-in-differences and IRLS logistic
interactions. ``scripts/proposer_routing_analysis.py`` uses it to build
``docs/analyses/proposer-routing.json``.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openinterpretability.agents.proposer_line import BROAD_SHARE
from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.examples import Histogram
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.schemas import ACTIVATION_THRESHOLD

# Bands align with issue #9213 (<1% and >=10%) and BROAD_SHARE (3%, proposer_line.py).
BANDS: tuple[tuple[str, float, float], ...] = (
    ("<1%", 0.0, 0.01),
    ("1-3%", 0.01, BROAD_SHARE),
    ("3-10%", BROAD_SHARE, 0.10),
    (">=10%", 0.10, 1.01),
)
WILSON_Z = 1.959963984540054  # two-sided 95% normal quantile
LOG_SHARE_FLOOR = 1e-5  # floor for log10(active_share) when active_share is zero


@dataclass(frozen=True)
class RecordRow:
    """Fields extracted from one stored experiment record for routing analysis."""

    timestamp: str
    target_model: str
    unit_type: str
    selection: str
    is_revision: bool
    protocol_version: str
    unit_slug: str
    proposer_raw: str
    proposer: str
    reviewer_raw: str
    reviewer: str
    verified: bool
    active_share: float | None
    specificity: float | None
    sensitivity: float | None
    proposer_usd: float | None
    total_usd: float | None


def _role_cost(calls: list[dict[str, Any]], agent: str | None) -> float | None:
    """Sum ``cost_usd`` for calls matching ``agent``, or all calls when ``agent`` is None.

    Args:
        calls: The ``llm_calls`` list from ``provenance.costs``.
        agent: Role name (for example ``"proposer"``), or ``None`` for all calls.

    Returns:
        Total USD when at least one matching call exists and every one is priced.
    """
    matched = [call for call in calls if agent is None or call.get("agent") == agent]
    if not matched:
        return None
    prices = [call.get("cost_usd") for call in matched]
    if any(price is None for price in prices):
        return None
    return float(sum(prices))


def _record_active_share(sub: dict[str, Any], ver: dict[str, Any]) -> float | None:
    """Read ``active_share`` from metrics or fall back to the stored histogram.

    Args:
        sub: Raw submission dictionary.
        ver: Raw verdict dictionary.

    Returns:
        Share of scan tokens at or above the activation line, or ``None``.
    """
    metrics = ver.get("metrics") or {}
    if metrics.get("active_share") is not None:
        return float(metrics["active_share"])
    hist_raw = sub.get("activation_histogram")
    scale = sub.get("max_activation")
    if hist_raw is None or not scale:
        return None
    policy = ver.get("policy") or {}
    threshold = float(policy.get("activation_threshold", ACTIVATION_THRESHOLD))
    histogram = Histogram.model_validate(hist_raw)
    return float(histogram.share_at_least(threshold * float(scale)))


def _unit_type(identifier: dict[str, Any]) -> str:
    """Classify a submission identifier as ``head``, ``feature`` or ``neuron``.

    Args:
        identifier: Raw ``submission.identifier`` dictionary.

    Returns:
        The unit kind string.
    """
    if "head_idx" in identifier:
        return "head"
    if "feature_idx" in identifier:
        return "feature"
    return "neuron"


def parse_record(data: dict[str, Any], unit_slug: str) -> RecordRow | None:
    """Convert one parsed record dictionary into a :class:`RecordRow`.

    Args:
        data: Parsed JSON dictionary of an experiment record.
        unit_slug: Registry unit slug (``<model>/<layer>/<unit>``).

    Returns:
        The extracted row, or ``None`` when the record lacks a verdict.

    Examples:
        >>> parse_record({"submission": {}, "verdict": None}, "m/L0/N0") is None
        True
    """
    ver = data.get("verdict")
    if not isinstance(ver, dict):
        return None
    sub = data.get("submission") or {}
    prov, metrics = sub.get("provenance") or {}, ver.get("metrics") or {}
    policy, ident = ver.get("policy") or {}, sub.get("identifier") or {}
    calls = (prov.get("costs") or {}).get("llm_calls") or []
    p_raw = str(sub.get("submitting_agent_model", ""))
    r_raw = str(ver.get("reviewer_agent_model", ""))
    # Keep both raw and canonical names so model aliases can be audited separately.
    return RecordRow(
        timestamp=str(ver.get("timestamp", "")), target_model=str(ident.get("model_name", "")),
        unit_type=_unit_type(ident), selection=str(prov.get("selection", "")),
        is_revision=sub.get("supersedes") is not None,
        protocol_version=str(policy.get("protocol_version", "")), unit_slug=unit_slug,
        proposer_raw=p_raw, proposer=canonical_agent(p_raw),
        reviewer_raw=r_raw, reviewer=canonical_agent(r_raw),
        verified=ver.get("status") == "VERIFIED", active_share=_record_active_share(sub, ver),
        specificity=metrics.get("specificity"), sensitivity=metrics.get("sensitivity"),
        proposer_usd=_role_cost(calls, "proposer"), total_usd=_role_cost(calls, None),
    )  # fmt: skip


def load_rows(wiki_dir: Path = DEFAULT_WIKI_DIR) -> list[RecordRow]:
    """Load every verdict record under ``wiki_dir/experiments``.

    Args:
        wiki_dir: Path to the wiki directory.

    Returns:
        Extracted rows sorted by file path.

    Examples:
        >>> load_rows(Path("nonexistent_wiki_dir_9213"))
        []
    """
    root = experiments_dir(wiki_dir)
    if not root.is_dir():
        return []
    rows: list[RecordRow] = []
    for path in sorted(root.rglob("*.json")):
        unit_slug = "/".join(path.relative_to(root).parts[:3])
        row = parse_record(json.loads(path.read_text(encoding="utf-8")), unit_slug)
        if row is not None:
            rows.append(row)
    return rows


def wilson_interval(successes: int, total: int, z: float = WILSON_Z) -> tuple[float, float, float]:
    """Compute a binomial proportion and its Wilson score interval.

    Args:
        successes: Count of positive outcomes.
        total: Total count of trials.
        z: Normal quantile for the confidence level.

    Returns:
        ``(rate, ci_low, ci_high)``, or ``(0.0, 0.0, 0.0)`` when ``total == 0``.

    Examples:
        >>> wilson_interval(0, 0)
        (0.0, 0.0, 0.0)
        >>> round(wilson_interval(5, 10)[0], 2)
        0.5
    """
    if total == 0:
        return (0.0, 0.0, 0.0)
    rate = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (rate + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((rate * (1.0 - rate) + z2 / (4.0 * total)) / total) / denom
    return (rate, max(0.0, center - half), min(1.0, center + half))


def band_name(active_share: float | None) -> str | None:
    """Assign an ``active_share`` value to its named band.

    Args:
        active_share: Share of scan tokens at or above the activation line.

    Returns:
        Band label from :data:`BANDS`, or ``None`` when missing or outside ``[0, 1]``.

    Examples:
        >>> band_name(0.005)
        '<1%'
        >>> band_name(0.02)
        '1-3%'
        >>> band_name(None) is None
        True
    """
    if active_share is None:
        return None
    for name, low, high in BANDS:
        if low <= active_share < high:
            return name
    return None


def _unit_cluster_rates(rows: Sequence[RecordRow]) -> tuple[list[tuple[int, int]], float]:
    """Aggregate ``rows`` into per-unit ``(verified, total)`` pairs and overall rate.

    Args:
        rows: Records for one proposer and slice.

    Returns:
        Cluster count pairs and overall VERIFIED rate.
    """
    by_unit: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        by_unit[row.unit_slug].append(row.verified)
    clusters = [(sum(vals), len(vals)) for vals in by_unit.values()]
    total = sum(count for _, count in clusters)
    rate = sum(hits for hits, _ in clusters) / total if total else 0.0
    return clusters, rate


def _sample_rate(clusters: Sequence[tuple[int, int]], rng: random.Random) -> float:
    """Draw one unit-clustered bootstrap rate from ``clusters``.

    Args:
        clusters: Per-unit ``(verified, total)`` counts.
        rng: Random number generator.

    Returns:
        Resampled VERIFIED rate, or ``0.0`` when ``clusters`` is empty.
    """
    if not clusters:
        return 0.0
    picked = rng.choices(clusters, k=len(clusters))
    hits = sum(h for h, _ in picked)
    total = sum(n for _, n in picked)
    return hits / total if total else 0.0


def _ratio_and_odds(rate_a: float, rate_b: float) -> tuple[float | None, float | None]:
    """Compute risk ratio and odds ratio of ``rate_a`` against ``rate_b``.

    Args:
        rate_a: First VERIFIED rate.
        rate_b: Second VERIFIED rate.

    Returns:
        ``(risk_ratio, odds_ratio)``, with ``None`` where a denominator is zero.
    """
    rr = round(rate_a / rate_b, 4) if rate_b > 0 else None
    if 0.0 < rate_a < 1.0 and 0.0 < rate_b < 1.0:
        or_val: float | None = round((rate_a / (1.0 - rate_a)) / (rate_b / (1.0 - rate_b)), 4)
    else:
        or_val = None
    return rr, or_val


def bootstrap_gap(
    rows_a: Sequence[RecordRow],
    rows_b: Sequence[RecordRow],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare VERIFIED rates of ``rows_a`` minus ``rows_b`` with unit-clustered bootstrap CIs.

    Args:
        rows_a: Records for the stronger proposer.
        rows_b: Records for the cheaper proposer.
        draws: Number of bootstrap resamples.
        seed: Random seed for resampling.

    Returns:
        Dictionary with rates, absolute gap, bootstrap 95% CI, risk ratio and odds ratio.

    Examples:
        >>> bootstrap_gap([], [], draws=10)["diff"]
        0.0
    """
    clusters_a, rate_a = _unit_cluster_rates(rows_a)
    clusters_b, rate_b = _unit_cluster_rates(rows_b)
    rng = random.Random(seed)
    samples = sorted(
        _sample_rate(clusters_a, rng) - _sample_rate(clusters_b, rng) for _ in range(draws)
    )
    lo = samples[int(0.025 * draws)] if samples else 0.0
    hi = samples[min(draws - 1, int(0.975 * draws))] if samples else 0.0
    rr, odds_ratio = _ratio_and_odds(rate_a, rate_b)
    return {
        "n_a": len(rows_a), "n_b": len(rows_b),
        "rate_a": round(rate_a, 6), "rate_b": round(rate_b, 6),
        "diff": round(rate_a - rate_b, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
        "risk_ratio": rr, "odds_ratio": odds_ratio,
    }  # fmt: skip


def bootstrap_did(
    broad_a: Sequence[RecordRow],
    broad_b: Sequence[RecordRow],
    narrow_a: Sequence[RecordRow],
    narrow_b: Sequence[RecordRow],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute broad-minus-narrow difference-in-differences with unit-clustered bootstrap CI.

    Args:
        broad_a: Stronger-proposer records in the broad slice.
        broad_b: Cheaper-proposer records in the broad slice.
        narrow_a: Stronger-proposer records in the narrow slice.
        narrow_b: Cheaper-proposer records in the narrow slice.
        draws: Number of bootstrap resamples.
        seed: Random seed for resampling.

    Returns:
        Dictionary with ``did``, 95% CI and two-sided bootstrap p-value.

    Examples:
        >>> bootstrap_did([], [], [], [], draws=10)["did"]
        0.0
    """
    ca_b, ra_b = _unit_cluster_rates(broad_a)
    cb_b, rb_b = _unit_cluster_rates(broad_b)
    ca_n, ra_n = _unit_cluster_rates(narrow_a)
    cb_n, rb_n = _unit_cluster_rates(narrow_b)
    did = (ra_b - rb_b) - (ra_n - rb_n)
    rng = random.Random(seed)
    # Resample unit clusters independently within each cell to estimate DiD uncertainty.
    samples = [
        (_sample_rate(ca_b, rng) - _sample_rate(cb_b, rng))
        - (_sample_rate(ca_n, rng) - _sample_rate(cb_n, rng))
        for _ in range(draws)
    ]
    ordered = sorted(samples)
    lo = ordered[int(0.025 * draws)] if ordered else 0.0
    hi = ordered[min(draws - 1, int(0.975 * draws))] if ordered else 0.0
    pos = sum(val >= 0.0 for val in samples)
    neg = sum(val <= 0.0 for val in samples)
    p_value = min(1.0, 2.0 * min(pos, neg) / draws) if draws else 1.0
    return {
        "gap_broad": round(ra_b - rb_b, 6), "gap_narrow": round(ra_n - rb_n, 6),
        "did": round(did, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
        "p_value": round(p_value, 4),
    }  # fmt: skip


def fit_logistic(
    design: np.ndarray,
    outcome: np.ndarray,
    *,
    ridge: float = 1e-6,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit binary logistic regression through Newton-Raphson IRLS.

    Args:
        design: Design matrix of shape ``(n, p)`` with an intercept column.
        outcome: Binary target vector of shape ``(n,)``.
        ridge: Small L2 penalty on non-intercept columns for numerical stability.
        max_iter: Maximum Newton iterations.

    Returns:
        ``(beta, se)`` arrays of shape ``(p,)``.

    Examples:
        >>> X = np.array([[1.0, -1.0], [1.0, -0.5], [1.0, 0.5], [1.0, 1.0]])
        >>> y = np.array([0.0, 0.0, 1.0, 1.0])
        >>> beta, se = fit_logistic(X, y)
        >>> bool(beta[1] > 0 and se[1] > 0)
        True
    """
    n_features = design.shape[1]
    beta = np.zeros(n_features, dtype=np.float64)
    penalty = np.eye(n_features, dtype=np.float64) * ridge
    penalty[0, 0] = 0.0  # never penalize the intercept
    hessian = penalty.copy()
    for _ in range(max_iter):
        eta = np.clip(design @ beta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        weight = np.clip(prob * (1.0 - prob), 1e-9, None)
        grad = design.T @ (outcome - prob) - penalty @ beta
        hessian = (design.T * weight) @ design + penalty
        step = np.linalg.solve(hessian, grad)
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    cov = np.linalg.inv(hessian)
    return beta, np.sqrt(np.clip(np.diag(cov), 0.0, None))


def _control_columns(subset: Sequence[RecordRow]) -> list[np.ndarray]:
    """Build indicator columns for target model, unit type, selection, protocol and revision.

    Args:
        subset: Records included in the regression.

    Returns:
        List of float64 indicator arrays.
    """
    cols: list[np.ndarray] = []
    extractors = (
        lambda r: r.target_model,
        lambda r: r.unit_type,
        lambda r: r.selection,
        lambda r: r.protocol_version,
    )
    for extract in extractors:
        values = [extract(r) for r in subset]
        for level in sorted(set(values))[1:]:
            cols.append(np.array([1.0 if val == level else 0.0 for val in values]))
    rev = np.array([1.0 if r.is_revision else 0.0 for r in subset])
    if 0.0 < float(rev.sum()) < len(subset):
        cols.append(rev)
    return cols


def logistic_interaction(
    rows: Sequence[RecordRow],
    stronger: str,
    cheaper: str,
    *,
    adjusted: bool = False,
) -> dict[str, Any]:
    """Test ``stronger * log10(active_share)`` interaction in logistic regression.

    Args:
        rows: Records containing both proposers.
        stronger: Raw proposer name coded as 1.
        cheaper: Raw proposer name coded as 0.
        adjusted: Include target model, unit type, selection, revision and protocol controls.

    Returns:
        Dictionary with ``n``, interaction ``beta``, ``se``, ``z``, ``p_value`` and main effects.

    Examples:
        >>> logistic_interaction([], "a", "b")["n"]
        0
    """
    subset = [
        r for r in rows if r.proposer_raw in (stronger, cheaper) and r.active_share is not None
    ]
    if len(subset) < 10:
        return {"n": len(subset), "beta_interaction": None, "se": None, "z": None, "p_value": None}
    is_strong = np.array([1.0 if r.proposer_raw == stronger else 0.0 for r in subset])
    # Center log10(active_share) at 1% (-2.0) so the main effect reads as the gap at 1%.
    log_share = np.array(
        [math.log10(max(r.active_share or 0.0, LOG_SHARE_FLOOR)) + 2.0 for r in subset]
    )
    cols = [np.ones(len(subset)), is_strong, log_share, is_strong * log_share]
    if adjusted:
        cols.extend(_control_columns(subset))
    beta, se = fit_logistic(
        np.column_stack(cols), np.array([1.0 if r.verified else 0.0 for r in subset])
    )
    z_inter = float(beta[3] / se[3]) if se[3] > 0 else 0.0
    p_val = float(math.erfc(abs(z_inter) / math.sqrt(2.0)))
    return {
        "n": len(subset),
        "beta_stronger_at_1pct": round(float(beta[1]), 4),
        "beta_log10_share": round(float(beta[2]), 4),
        "beta_interaction": round(float(beta[3]), 4),
        "se": round(float(se[3]), 4),
        "z": round(z_inter, 3),
        "p_value": round(p_val, 5),
    }
