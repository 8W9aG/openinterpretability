"""Pure linearity, saturation, and gap statistics for ``scripts/dose_ladder.py`` (#15672)."""

from __future__ import annotations

import math
import statistics
from typing import Any

TRAIN_DOSES: tuple[float, ...] = (0.0, 0.5, 1.0)
HELD_OUT_DOSES: tuple[float, ...] = (0.25, 0.75)
NONZERO_DOSES: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
DOSES: tuple[float, ...] = (0.0, *NONZERO_DOSES)
# Run direct first so its λ=1 centred logit delta defines the signed projection direction.
MODES: tuple[tuple[str, bool, bool], ...] = (
    ("direct", False, True),
    ("frozen", True, False),
    ("unfrozen", False, False),
)
METRICS: tuple[str, ...] = ("kl", "sqrt_kl", "proj")
SERIES: tuple[str, ...] = ("direct", "frozen", "unfrozen", "gap", "indirect")


def fit_line(xs: tuple[float, ...], ys: list[float]) -> tuple[float, float]:
    """Fit an ordinary least-squares line ``y = intercept + slope * x``.

    Args:
        xs: Dose values used to fit the line.
        ys: Measured responses at ``xs``.
    """
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    var_x = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / var_x
    return my - slope * mx, slope


def curve_stats(values: list[float]) -> dict[str, float | None]:
    """Fit a line on :data:`TRAIN_DOSES` and score held-out linearity and saturation.

    Args:
        values: Curve values aligned with :data:`DOSES`.
    """
    by_dose = dict(zip(DOSES, values, strict=True))
    # Fit on {0, 0.5, 1} and score held-out linearity on {0.25, 0.75}, matching Ahmad et al.
    intercept, slope = fit_line(TRAIN_DOSES, [by_dose[d] for d in TRAIN_DOSES])
    actual = [by_dose[d] for d in HELD_OUT_DOSES]
    preds = [intercept + slope * d for d in HELD_OUT_DOSES]
    mean_a = sum(actual) / len(actual)
    ss_tot = sum((a - mean_a) ** 2 for a in actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, preds, strict=True))
    r2 = None if ss_tot <= 1e-24 else 1.0 - ss_res / ss_tot

    def sat(dose: float) -> float | None:
        """Observed-to-predicted ratio at ``dose``.

        Args:
            dose: Extrapolation dose to evaluate.
        """
        pred = intercept + slope * dose
        return None if abs(pred) <= 1e-12 else by_dose[dose] / pred

    return {
        "intercept": intercept,
        "slope": slope,
        "r2": r2,
        "sat_1_5": sat(1.5),
        "sat_2_0": sat(2.0),
    }


def _gap_curve(upper: list[float], lower: list[float]) -> list[float]:
    """Pointwise difference ``upper - lower`` along the dose ladder.

    Args:
        upper: Unfrozen (or frozen) curve values aligned with :data:`DOSES`.
        lower: Frozen (or direct) curve values aligned with :data:`DOSES`.
    """
    return [a - b for a, b in zip(upper, lower, strict=True)]


def _unit_summary(unit_curves: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Compute linearity, saturation, and gap statistics for one unit on one pair.

    Args:
        unit_curves: Packed curves ``mode -> metric -> list[float]``.
    """
    out: dict[str, Any] = {}
    for metric in METRICS:
        modes = {m: curve_stats(unit_curves[m][metric]) for m, _, _ in MODES}
        gap = curve_stats(
            _gap_curve(unit_curves["unfrozen"][metric], unit_curves["frozen"][metric])
        )
        indirect = curve_stats(
            _gap_curve(unit_curves["unfrozen"][metric], unit_curves["direct"][metric])
        )
        frz = modes["frozen"]["slope"]
        dir_s = modes["direct"]["slope"]
        gap["rel_frozen"] = None if frz is None or abs(frz) <= 1e-12 else gap["slope"] / frz
        indirect["rel_direct"] = (
            None if dir_s is None or abs(dir_s) <= 1e-12 else indirect["slope"] / dir_s
        )
        out[metric] = {**modes, "gap": gap, "indirect": indirect}
    return out


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    """Summarise finite numbers with count, median, IQR, and negative share.

    Args:
        values: Numeric observations (non-finite values are dropped).
    """
    xs = sorted(v for v in values if v is not None and math.isfinite(v))
    if not xs:
        return {"n": 0, "median": None, "q25": None, "q75": None, "neg_share": None}
    n = len(xs)
    return {
        "n": n,
        "median": round(statistics.median(xs), 6),
        "q25": round(xs[n // 4], 6),
        "q75": round(xs[(3 * n) // 4], 6),
        "neg_share": round(sum(v < 0 for v in xs) / n, 4),
    }


def _aggregate_units(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Take the median of each metric field across a list of unit summaries.

    Args:
        stats_list: Output of :func:`_unit_summary` for one or more pairs or units.
    """
    out: dict[str, Any] = {}
    for metric in METRICS:
        out[metric] = {}
        for key in SERIES:
            fields = stats_list[0][metric][key].keys() if stats_list else ()
            out[metric][key] = {}
            for field in fields:
                vals = [
                    s[metric][key][field]
                    for s in stats_list
                    if s[metric][key][field] is not None and math.isfinite(s[metric][key][field])
                ]
                out[metric][key][field] = round(statistics.median(vals), 6) if vals else None
    return out


def _summarise_group(poles: list[dict[str, Any]]) -> dict[str, Any]:
    """Build quantile summaries across ``poles`` for both poles and their matched nulls.

    Args:
        poles: Per-pole entries from :func:`summarise`.
    """
    result: dict[str, Any] = {}
    for who, key_name in (("pole", "pole_medians"), ("null", "null_medians")):
        result[who] = {}
        for metric in METRICS:
            result[who][metric] = {}
            for series in SERIES:
                fields = ("r2", "slope", "sat_1_5", "sat_2_0")
                if series == "gap":
                    fields = (*fields, "rel_frozen")
                if series == "indirect":
                    fields = (*fields, "rel_direct")
                result[who][metric][series] = {
                    f: _quantiles([p[key_name][metric][series][f] for p in poles]) for f in fields
                }
    return result


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-pair dose-ladder rows into per-pole and matched-null summaries.

    Args:
        rows: Records read from the dose-ladder JSONL, one per pole.
    """
    per_pole: list[dict[str, Any]] = []
    # Aggregate each pole to one median across its scored pairs so multi-pair poles weigh equally.
    for rec in rows:
        pole_stats = [_unit_summary(p["pole"]) for p in rec["pairs"]]
        null_stats = [_unit_summary(n) for p in rec["pairs"] for n in p["nulls"]]
        per_pole.append(
            {
                "model": rec["model"],
                "layer": rec["layer"],
                "neuron_idx": rec["neuron_idx"],
                "pole": rec["pole"],
                "pairs_scored": len(rec["pairs"]),
                "pole_medians": _aggregate_units(pole_stats),
                "null_medians": _aggregate_units(null_stats),
            }
        )
    models = sorted({p["model"] for p in per_pole})
    return {
        "n_poles": len(per_pole),
        "doses": list(DOSES),
        "train_doses": list(TRAIN_DOSES),
        "held_out_doses": list(HELD_OUT_DOSES),
        "all": _summarise_group(per_pole),
        "by_model": {m: _summarise_group([p for p in per_pole if p["model"] == m]) for m in models},
    }
