"""Evaluation row writers for the non-linear and joint-scale study (#16298)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scripts.copy_bonus_benefit_stats import (
    BENEFIT_THRESHOLD_GRID,
    eval_mean_matched_constant,
    missed_copy_metrics,
)
from scripts.copy_bonus_gate import _open_rate
from scripts.copy_bonus_gate_eval import evaluate_gated_benchmarks, run_random_gate_null
from scripts.copy_bonus_nonlinear_stats import BONUS_SCALE_MULTIPLIERS
from scripts.copy_bonus_stats import evaluate_bonus, write_row


@dataclass(frozen=True)
class GateConfig:
    """Specification of one gate arm in the #16298 comparison."""

    family: str
    objective: str
    feature_set: str

    @property
    def key(self) -> str:
        """Build the unique ``family:objective:feature_set`` identifier.

        Returns:
            Colon-delimited gate key string.
        """
        return f"{self.family}:{self.objective}:{self.feature_set}"


GATE_CONFIGS: tuple[GateConfig, ...] = (
    GateConfig("linear_fixed", "missed_copy", "dist_features"),
    GateConfig("linear_fixed", "shifted_nll", "dist_features"),
    GateConfig("linear_fixed", "missed_copy", "dist_scope"),
    GateConfig("linear_fixed", "shifted_nll", "dist_scope"),
    GateConfig("linear_fixed", "missed_copy", "combined_scope"),
    GateConfig("linear_fixed", "shifted_nll", "combined_scope"),
    GateConfig("mlp_fixed", "missed_copy", "dist_scope"),
    GateConfig("mlp_fixed", "shifted_nll", "dist_scope"),
    GateConfig("mlp_fixed", "missed_copy", "combined_scope"),
    GateConfig("mlp_fixed", "shifted_nll", "combined_scope"),
    GateConfig("linear_joint", "missed_copy", "dist_scope"),
    GateConfig("linear_joint", "shifted_nll", "dist_scope"),
    GateConfig("linear_joint", "missed_copy", "combined_scope"),
    GateConfig("linear_joint", "shifted_nll", "combined_scope"),
    GateConfig("mlp_joint", "missed_copy", "dist_scope"),
    GateConfig("mlp_joint", "shifted_nll", "dist_scope"),
    GateConfig("mlp_joint", "missed_copy", "combined_scope"),
    GateConfig("mlp_joint", "shifted_nll", "combined_scope"),
)


def write_nonlinear_evaluations(  # long-function: writes controls, gates, nulls and sweeps
    model_name: str,
    bonus: float,
    eff_bonuses: Mapping[str, float],
    taus: Mapping[str, float],
    stats_map: Mapping[str, tuple[str, list, list[bool]]],
    probs_by_gate: Mapping[str, Mapping[str, list]],
    base_bits: Mapping[str, str],
    kl_probs: Sequence[float],
    kl_gate_probs: Mapping[str, Sequence[float]],
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Write controls, scale-grid oracles, gate evaluations, nulls and sweeps.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Fixed missed-set copy bonus ``b_0``.
        eff_bonuses: Effective bonus scale per gate key.
        taus: Corpus-calibrated hard thresholds per gate key.
        stats_map: Precomputed benchmark statistics.
        probs_by_gate: Per-benchmark probabilities by gate key.
        base_bits: Baseline outcome bitstrings.
        kl_probs: Corpus KL prefix probability mass values.
        kl_gate_probs: Corpus KL gate probabilities by gate key.
        file: Open output JSONL handle.
    """
    for ctrl, bval in (("base", 0.0), ("ungated", bonus)):
        write_row(
            file,
            {
                "table": "control",
                "model": model_name,
                "control": ctrl,
                **evaluate_bonus(bval, stats_map, base_bits, kl_probs),
            },
        )
    first_key = GATE_CONFIGS[0].key
    oracle = evaluate_gated_benchmarks(
        stats_map, probs_by_gate[first_key], base_bits, kl_probs, kl_probs, bonus, "oracle"
    )
    write_row(file, {"table": "control", "model": model_name, "control": "oracle", **oracle})
    # Record ungated and oracle trajectories across the bonus-scale grid.
    for mult in BONUS_SCALE_MULTIPLIERS:
        b_grid = bonus * mult
        write_row(
            file,
            {
                "table": "scale_control",
                "model": model_name,
                "control": "ungated",
                "multiplier": mult,
                "bonus": b_grid,
                **evaluate_bonus(b_grid, stats_map, base_bits, kl_probs),
            },
        )
        orc_grid = evaluate_gated_benchmarks(
            stats_map, probs_by_gate[first_key], base_bits, kl_probs, kl_probs, b_grid, "oracle"
        )
        write_row(
            file,
            {
                "table": "scale_control",
                "model": model_name,
                "control": "oracle",
                "multiplier": mult,
                **orc_grid,
            },
        )
    # Record soft, calibrated hard, constant control, 100-seed null and 24-point sweep per gate.
    for cfg in GATE_CONFIGS:
        key, eff_b, tau_star = cfg.key, eff_bonuses[cfg.key], taus[cfg.key]
        meta = {
            "model": model_name,
            "family": cfg.family,
            "objective": cfg.objective,
            "feature_set": cfg.feature_set,
            "gate": key,
            "base_bonus": bonus,
            "effective_bonus": eff_b,
        }
        for mode, tau in (("soft", 0.5), ("hard", tau_star)):
            res = evaluate_gated_benchmarks(
                stats_map,
                probs_by_gate[key],
                base_bits,
                kl_probs,
                kl_gate_probs[key],
                eff_b,
                mode,
                threshold=tau,
            )
            for bname, (kind, st, _) in stats_map.items():
                if kind == "greedy":
                    res["benchmarks"][bname]["missed_copy_metrics"] = missed_copy_metrics(
                        st, probs_by_gate[key][bname], tau
                    )
            write_row(file, {"table": "gate_eval", **meta, **res})
        const_res = eval_mean_matched_constant(
            stats_map, probs_by_gate[key], base_bits, kl_probs, kl_gate_probs[key], eff_b
        )
        write_row(file, {"table": "constant_control", **meta, **const_res})
        open_rates = {b: _open_rate(probs_by_gate[key][b], tau_star) for b in stats_map}
        null_res = run_random_gate_null(
            stats_map,
            base_bits,
            kl_probs,
            open_rates,
            _open_rate(kl_gate_probs[key], tau_star),
            eff_b,
        )
        write_row(file, {"table": "random_null", **meta, "threshold": tau_star, **null_res})
        for tau in BENEFIT_THRESHOLD_GRID:
            sw = evaluate_gated_benchmarks(
                stats_map,
                probs_by_gate[key],
                base_bits,
                kl_probs,
                kl_gate_probs[key],
                eff_b,
                "hard",
                threshold=tau,
            )
            write_row(file, {"table": "sweep", **meta, **sw})
