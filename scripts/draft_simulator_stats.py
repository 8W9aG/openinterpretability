"""Statistical analysis helpers for ``scripts/draft_simulator_calibration.py`` (#9220)."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any

from openinterpretability.agents import jev
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.harness.scoring.explanation_scores import auroc

THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 20))
SWEEP_CUTS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60)


def _ranks(values: list[float]) -> list[float]:
    """Return average 1-based ranks of ``values`` (ties receive mean rank).

    Args:
        values: Numeric observations to rank.

    Returns:
        List of average 1-based ranks in input order.
    """
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks, i = [0.0] * len(values), 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = 0.5 * (i + j + 1)
        i = j
    return ranks


def _normal_two_sided_p(z: float) -> float:
    """Return the two-sided normal tail probability ``P(|Z| >= |z|)``.

    Args:
        z: Standard normal test statistic.

    Returns:
        Two-sided p-value between 0 and 1.
    """
    return math.erfc(abs(z) / math.sqrt(2.0))


def _pearson(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Return Pearson ``r`` and a large-sample two-sided p-value (Fisher z).

    Args:
        xs: First numeric series.
        ys: Second numeric series of the same length.

    Returns:
        Tuple ``(r, p_value)``.
    """
    n = len(xs)
    if n < 4:
        return 0.0, 1.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom == 0.0:
        return 0.0, 1.0
    r = max(-0.999999, min(0.999999, sum(a * b for a, b in zip(dx, dy, strict=True)) / denom))
    return r, _normal_two_sided_p(0.5 * math.log((1.0 + r) / (1.0 - r)) * math.sqrt(n - 3))


def _spearman(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Return Spearman ``rho`` and its two-sided p-value.

    Args:
        xs: First numeric series.
        ys: Second numeric series of the same length.

    Returns:
        Tuple ``(rho, p_value)``.
    """
    return _pearson(_ranks(xs), _ranks(ys))


def _mann_whitney_p(a: list[float], b: list[float]) -> float:
    """Return two-sided Mann-Whitney U p-value with tie correction.

    Args:
        a: Scores in the positive group.
        b: Scores in the negative group.

    Returns:
        Two-sided p-value between 0 and 1.
    """
    na, nb = len(a), len(b)
    if not na or not nb:
        return 1.0
    combined = a + b
    u = sum(_ranks(combined)[:na]) - na * (na + 1) / 2.0
    n, counts = na + nb, defaultdict(int)
    for v in combined:
        counts[v] += 1
    tie_term = sum(t**3 - t for t in counts.values() if t > 1)
    var = (na * nb / 12.0) * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0.0:
        return 1.0
    return _normal_two_sided_p(max(0.0, abs(u - na * nb / 2.0) - 0.5) / math.sqrt(var))


def _binom_two_sided_p(k: int, n: int) -> float:
    """Return exact two-sided binomial test p-value for ``p = 0.5``.

    Args:
        k: Observed success count.
        n: Total trial count.

    Returns:
        Two-sided p-value between 0 and 1.
    """
    if n <= 0:
        return 1.0
    tail = min(k, n - k)
    return min(1.0, 2.0 * (sum(math.comb(n, i) for i in range(tail + 1)) / (1 << n)))


def _rates(probs: list[float], labels: list[bool], threshold: float) -> tuple[float, float, float]:
    """Return ``(balanced_accuracy, tpr, specificity)`` at ``threshold``.

    Args:
        probs: Predicted probabilities.
        labels: True binary labels.
        threshold: Probability cutoff.

    Returns:
        Tuple ``(balanced_accuracy, tpr, specificity)``.
    """
    pos = [p >= threshold for p, y in zip(probs, labels, strict=True) if y]
    neg = [p < threshold for p, y in zip(probs, labels, strict=True) if not y]
    tpr, spec = sum(pos) / len(pos), sum(neg) / len(neg)
    return 0.5 * (tpr + spec), tpr, spec


def _cross_validate_threshold(rows: list[dict[str, Any]], folds: int = 5) -> dict[str, Any]:
    """Run unit-grouped CV to select the probability threshold on held-in windows.

    Args:
        rows: Usable cached calibration rows.
        folds: Number of cross-validation folds.

    Returns:
        Summary dictionary with fold thresholds, OOF scores and threshold sweep.
    """
    unit_ids = sorted({r["unit_dir"] for r in rows})
    # Group folds by unit so revisions of one unit stay in the same fold.
    random.Random(9220).shuffle(unit_ids)
    fold_of = {u: i % folds for i, u in enumerate(unit_ids)}
    chosen, oof_p, oof_y, oof_pred, rec_ba = [], [], [], [], []
    for fold in range(folds):
        tr = [r for r in rows if fold_of[r["unit_dir"]] != fold]
        te = [r for r in rows if fold_of[r["unit_dir"]] == fold]
        tr_p = [p for r in tr for p in r["probs"]]
        tr_y = [w["active"] for r in tr for w in r["windows"]]
        best_t = max(THRESHOLDS, key=lambda t: _rates(tr_p, tr_y, t)[0])
        chosen.append(best_t)
        for r in te:
            ys = [w["active"] for w in r["windows"]]
            rec_ba.append(_rates(r["probs"], ys, best_t)[0])
            oof_p.extend(r["probs"])
            oof_y.extend(ys)
            oof_pred.extend(p >= best_t for p in r["probs"])
    pos = [pred for pred, y in zip(oof_pred, oof_y, strict=True) if y]
    neg = [not pred for pred, y in zip(oof_pred, oof_y, strict=True) if not y]
    best_all = max(THRESHOLDS, key=lambda t: _rates(oof_p, oof_y, t)[0])
    sweep = [
        {"threshold": t, "balanced_accuracy": round(ba, 4),
         "tpr": round(tpr, 4), "specificity": round(sp, 4)}
        for t in SWEEP_CUTS for ba, tpr, sp in [_rates(oof_p, oof_y, t)]
    ]  # fmt: skip
    return {
        "fold_thresholds": chosen, "selected_threshold": best_all,
        "pooled_oof_balanced_accuracy": round(0.5 * (sum(pos) / len(pos) + sum(neg) / len(neg)), 4),
        "mean_record_oof_balanced_accuracy": round(statistics.mean(rec_ba), 4),
        "pooled_auroc": round(auroc(oof_p, oof_y) or 0.0, 4), "sweep": sweep,
    }  # fmt: skip


def _evaluate_predictor(
    name: str, values: list[float], specs: list[float],
    verified: list[bool], rejected: list[bool], spec_pass: list[bool],
) -> dict[str, Any]:  # fmt: skip
    """Compute correlations and ROC/Mann-Whitney metrics for one draft-level score.

    Args:
        name: Score field name.
        values: Per-record score values.
        specs: Reviewer specificities.
        verified: Boolean mask of ``VERIFIED`` records.
        rejected: Boolean mask of ``REJECTED`` records.
        spec_pass: Boolean mask of records passing the specificity gate.

    Returns:
        Dictionary of correlation, AUROC and Mann-Whitney p-value metrics.
    """
    rho, rho_p = _spearman(values, specs)
    r, r_p = _pearson(values, specs)
    # Split scores into binary outcome groups for ROC and Mann-Whitney checks.
    ver_v = [v for v, y in zip(values, verified, strict=True) if y]
    non_v = [v for v, y in zip(values, verified, strict=True) if not y]
    rej_v = [v for v, rej in zip(values, rejected, strict=True) if rej]
    vr_v = [v for v, y, rej in zip(values, verified, rejected, strict=True) if y or rej]
    vr_y = [y for y, rej in zip(verified, rejected, strict=True) if y or rej]
    sp_hi = [v for v, y in zip(values, spec_pass, strict=True) if y]
    sp_lo = [v for v, y in zip(values, spec_pass, strict=True) if not y]
    return {
        "score": name, "spearman_specificity": round(rho, 4), "spearman_p": float(f"{rho_p:.3e}"),
        "pearson_specificity": round(r, 4), "pearson_p": float(f"{r_p:.3e}"),
        "auroc_spec_gate": round(auroc(values, spec_pass) or 0.0, 4),
        "mw_spec_gate_p": float(f"{_mann_whitney_p(sp_hi, sp_lo):.3e}"),
        "auroc_verified": round(auroc(values, verified) or 0.0, 4),
        "mw_verified_p": float(f"{_mann_whitney_p(ver_v, non_v):.3e}"),
        "mean_verified": round(statistics.mean(ver_v), 4) if ver_v else None,
        "mean_non_verified": round(statistics.mean(non_v), 4) if non_v else None,
        "auroc_verified_vs_rejected": round(auroc(vr_v, vr_y) or 0.0, 4),
        "mw_verified_vs_rejected_p": float(f"{_mann_whitney_p(ver_v, rej_v):.3e}"),
    }  # fmt: skip


def _pair_summary(wins: int, ties: int, total: int, units: int) -> dict[str, Any]:
    """Summarize pairwise ranking wins, ties, accuracy and sign-test p-value.

    Args:
        wins: Number of strict wins.
        ties: Number of ties.
        total: Total compared pairs.
        units: Distinct units contributing pairs.

    Returns:
        Summary dictionary of pairwise ranking metrics.
    """
    decided = total - ties
    return {
        "units": units, "pairs": total, "wins": wins, "ties": ties,
        "accuracy": round((wins + 0.5 * ties) / total, 4) if total else None,
        "sign_test_p": float(f"{_binom_two_sided_p(wins, decided):.3e}") if decided else None,
    }  # fmt: skip


def _unit_mixed_stats(by_unit: dict[str, list[dict[str, Any]]], key: str) -> dict[str, Any]:
    """Compute unit-weighted pairwise accuracy and top-1 VERIFIED selection.

    Args:
        by_unit: Mapping from unit directory to enriched record rows.
        key: Score key used to rank records within each unit.

    Returns:
        Dictionary of unit-level accuracy and top-1 selection rates.
    """
    unit_accs, top1_hits, rand_sum = [], 0, 0.0
    for grp in by_unit.values():
        vers = [r for r in grp if r["status"] == "VERIFIED"]
        nonv = [r for r in grp if r["status"] != "VERIFIED"]
        if not vers or not nonv:
            continue
        wins = sum((v[key] > n[key]) + 0.5 * (v[key] == n[key]) for v in vers for n in nonv)
        unit_accs.append(wins / (len(vers) * len(nonv)))
        top1_hits += int(max(grp, key=lambda r: r[key])["status"] == "VERIFIED")
        rand_sum += len(vers) / len(grp)
    n = len(unit_accs)
    return {
        "mixed_units": n,
        "unit_mean_pair_accuracy": round(statistics.mean(unit_accs), 4) if n else None,
        "top1_verified_hits": top1_hits,
        "top1_verified_rate": round(top1_hits / n, 4) if n else None,
        "random_top1_rate": round(rand_sum / n, 4) if n else None,
    }


def _within_unit_ranking(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Compute pairwise and unit-weighted ranking accuracy across multi-attempt units.

    Args:
        records: Enriched calibration rows.
        key: Score key used to rank attempts of the same unit.

    Returns:
        Dictionary with pair-level and unit-level ranking results.
    """
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_unit[r["unit_dir"]].append(r)
    vw = vt = vn = sw = st = sn = vu = su = 0
    # Compare distinct explanations of the same unit on the same window sample.
    for grp in by_unit.values():
        if len(grp) < 2:
            continue
        has_v = has_s = False
        for i, a in enumerate(grp):
            for b in grp[i + 1 :]:
                if a["explanation"] == b["explanation"]:
                    continue
                if (a["status"] == "VERIFIED") != (b["status"] == "VERIFIED"):
                    has_v, vn = True, vn + 1
                    hi, lo = (a[key], b[key]) if a["status"] == "VERIFIED" else (b[key], a[key])
                    vw, vt = vw + (hi > lo), vt + (hi == lo)
                if abs(a["specificity"] - b["specificity"]) >= 0.05:
                    has_s, sn = True, sn + 1
                    a_hi = a["specificity"] > b["specificity"]
                    hi, lo = (a[key], b[key]) if a_hi else (b[key], a[key])
                    sw, st = sw + (hi > lo), st + (hi == lo)
        vu, su = vu + has_v, su + has_s
    return {
        "score": key, "verified_vs_non_verified": _pair_summary(vw, vt, vn, vu),
        "higher_specificity_ge_0_05": _pair_summary(sw, st, sn, su),
        "unit_level_mixed": _unit_mixed_stats(by_unit, key),
    }  # fmt: skip


def _quartiles(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Return VERIFIED rate and mean specificity by quartile of ``key``.

    Args:
        records: Enriched calibration rows.
        key: Score key used to sort into four quartiles.

    Returns:
        List of four quartile summary dictionaries.
    """
    ordered, n = sorted(records, key=lambda r: r[key]), len(records)
    return [
        {
            "quartile": f"Q{q + 1}", "n": len(c), "min": round(c[0][key], 4),
            "max": round(c[-1][key], 4),
            "verified_rate": round(sum(r["status"] == "VERIFIED" for r in c) / len(c), 4),
            "mean_specificity": round(statistics.mean(r["specificity"] for r in c), 4),
            "spec_gate_rate": round(sum(r["specificity"] >= 0.8 for r in c) / len(c), 4),
        }
        for q in range(4) for c in [ordered[q * n // 4 : (q + 1) * n // 4]]
    ]  # fmt: skip


def _enrich_row(r: dict[str, Any], t_cv: float) -> dict[str, Any]:
    """Compute per-record Jev simulation metrics from cached probabilities.

    Args:
        r: Cached record row with ``windows`` and ``probs``.
        t_cv: Cross-validated probability threshold.

    Returns:
        Enriched row dictionary with AUROC, balanced accuracy and recalls.
    """
    probs, labels = r["probs"], [w["active"] for w in r["windows"]]
    buckets = [w["bucket"] for w in r["windows"]]
    # Compute both CV-threshold and held-out-threshold scores on the same probabilities.
    ba_cv, tpr_cv, spec_cv = _rates(probs, labels, t_cv)
    ba_det, _, spec_det = _rates(probs, labels, jev.DETECTION_THRESHOLD)
    top_hits = [p >= t_cv for p, b in zip(probs, buckets, strict=True) if b == "top"]
    weak_hits = [p >= t_cv for p, b in zip(probs, buckets, strict=True) if b == "weak_band"]
    act_p = statistics.mean(p for p, y in zip(probs, labels, strict=True) if y)
    inact_p = statistics.mean(p for p, y in zip(probs, labels, strict=True) if not y)
    return {
        "record_path": r["record_path"], "unit_dir": r["unit_dir"], "model": r["model"],
        "explanation": r["explanation"], "status": r["status"], "specificity": r["specificity"],
        "sensitivity": r["sensitivity"], "n_windows": len(labels), "n_top": len(top_hits),
        "n_weak": len(weak_hits), "n_inactive": sum(not y for y in labels),
        "jev_auroc": auroc(probs, labels) or 0.0, "jev_ba_cv": ba_cv, "jev_tpr_cv": tpr_cv,
        "jev_spec_cv": spec_cv, "jev_ba_det": ba_det, "jev_spec_det": spec_det,
        "jev_prob_gap": act_p - inact_p,
        "jev_top_recall": sum(top_hits) / len(top_hits) if top_hits else None,
        "jev_weak_recall": sum(weak_hits) / len(weak_hits) if weak_hits else None,
    }  # fmt: skip


def _model_breakdown(enriched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return per-model record counts, mean Jev scores and verdict AUROC.

    Args:
        enriched: Enriched calibration rows.

    Returns:
        List of per-model summary dictionaries.
    """
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # Group by model so pythia-70m volume does not hide smaller model results.
    for r in enriched:
        by_model[r["model"]].append(r)
    return [
        {
            "model": model, "records": len(grp), "units": len({r["unit_dir"] for r in grp}),
            "verified": sum(v),
            "mean_jev_auroc": round(statistics.mean(r["jev_auroc"] for r in grp), 4),
            "mean_jev_ba_cv": round(statistics.mean(r["jev_ba_cv"] for r in grp), 4),
            "spearman_auroc_spec": round(rho, 4), "spearman_p": float(f"{rho_p:.3e}"),
            "auroc_verified": (
                round(auroc([r["jev_auroc"] for r in grp], v) or 0.0, 4)
                if any(v) and not all(v) else None
            ),
        }
        for model, grp in sorted(by_model.items())
        for v in [[r["status"] == "VERIFIED" for r in grp]]
        for rho, rho_p in [
            _spearman([r["jev_auroc"] for r in grp], [r["specificity"] for r in grp])
        ]
    ]  # fmt: skip


def _predictor_suite(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Run :func:`_evaluate_predictor` for every score in ``keys``.

    Args:
        rows: Enriched calibration rows.
        keys: Score keys to evaluate.

    Returns:
        List of predictor evaluation dictionaries.
    """
    specs = [r["specificity"] for r in rows]
    ver = [r["status"] == "VERIFIED" for r in rows]
    rej = [r["status"] == "REJECTED" for r in rows]
    sp_gate = [r["specificity"] >= ReviewPolicy().min_specificity for r in rows]
    return [_evaluate_predictor(k, [r[k] for r in rows], specs, ver, rej, sp_gate) for k in keys]


def _sample_counts(enriched: list[dict[str, Any]]) -> dict[str, Any]:
    """Return record, verdict, window-count and bucket-recall summary fields.

    Args:
        enriched: Enriched calibration rows.

    Returns:
        Dictionary of dataset counts and mean bucket recalls.
    """
    top_rec = [r["jev_top_recall"] for r in enriched if r["jev_top_recall"] is not None]
    weak_rec = [r["jev_weak_recall"] for r in enriched if r["jev_weak_recall"] is not None]
    return {
        "n_records": len(enriched), "n_units": len({r["unit_dir"] for r in enriched}),
        "n_verified": sum(r["status"] == "VERIFIED" for r in enriched),
        "n_needs_revision": sum(r["status"] == "NEEDS_REVISION" for r in enriched),
        "n_rejected": sum(r["status"] == "REJECTED" for r in enriched),
        "median_windows": statistics.median(r["n_windows"] for r in enriched),
        "median_top": statistics.median(r["n_top"] for r in enriched),
        "median_weak": statistics.median(r["n_weak"] for r in enriched),
        "median_inactive": statistics.median(r["n_inactive"] for r in enriched),
        "mean_top_recall_cv": round(statistics.mean(top_rec), 4),
        "mean_weak_recall_cv": round(statistics.mean(weak_rec), 4),
    }  # fmt: skip


def analyze_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all calibration metrics from cached record evaluations.

    Args:
        rows: Cached record evaluation rows with ``windows`` and ``probs``.

    Returns:
        Full calibration summary dictionary written to JSON.
    """
    usable = [
        r for r in rows
        if any(w["active"] for w in r["windows"]) and not all(w["active"] for w in r["windows"])
    ]  # fmt: skip
    # Fit the cutoff by unit-grouped CV so repeated attempts do not leak across folds.
    cv = _cross_validate_threshold(usable)
    enriched = [_enrich_row(r, cv["selected_threshold"]) for r in usable]
    seen_units: set[str] = set()
    first_only = [
        r for r in sorted(enriched, key=lambda x: x["record_path"])
        if not (r["unit_dir"] in seen_units or seen_units.add(r["unit_dir"]))
    ]  # fmt: skip
    all_keys = ("jev_auroc", "jev_ba_cv", "jev_ba_det", "jev_spec_cv", "jev_tpr_cv", "jev_prob_gap")
    first_keys = ("jev_auroc", "jev_ba_cv", "jev_ba_det", "jev_spec_cv")
    within_keys = ("jev_auroc", "jev_ba_cv", "jev_ba_det", "jev_spec_cv", "jev_prob_gap")
    return _sample_counts(enriched) | {
        "window_cv": cv, "across_records": _predictor_suite(enriched, all_keys),
        "one_record_per_unit": {
            "n_units": len(first_only), "predictors": _predictor_suite(first_only, first_keys),
        },
        "within_unit_ranking": [_within_unit_ranking(enriched, k) for k in within_keys],
        "quartiles_auroc": _quartiles(enriched, "jev_auroc"),
        "quartiles_ba_cv": _quartiles(enriched, "jev_ba_cv"),
        "by_model": _model_breakdown(enriched),
    }  # fmt: skip
