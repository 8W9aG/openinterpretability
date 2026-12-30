"""Benchmark evaluation and rate-matched random-gate null utilities for #16258."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from scripts.copy_bonus_gate_stats import (
    GATE_SEED,
    NULL_DRAWS,
    eval_choice_gated,
    eval_greedy_gated,
    eval_kl_gated,
    gate_classification_metrics,
)
from scripts.copy_bonus_stats import paired_counts, subset_bits, summarize_values


def _map_probs_to_bonuses(probs, mode: str, bonus: float, threshold: float = 0.5):
    """Transform nested per-token probability structures into per-token bonuses.

    Args:
        probs: Nested list of probabilities (depth 1, 2, or 3).
        mode: Gating mode: ``"soft"`` or ``"hard"``.
        bonus: Base scalar copy bonus ``b_0``.
        threshold: Hard threshold used when ``mode == "hard"``.

    Returns:
        Matching nested list of scalar bonuses.
    """
    if isinstance(probs, (int, float)):
        return bonus * float(probs) if mode == "soft" else (bonus if probs >= threshold else 0.0)
    return [_map_probs_to_bonuses(sub, mode, bonus, threshold) for sub in probs]


def _oracle_bonuses(stats, kind: str, bonus: float):
    """Construct oracle per-token bonuses applying ``bonus`` iff ``stat.y_in`` holds.

    Args:
        stats: Precomputed benchmark token statistics.
        kind: Benchmark kind, ``"greedy"`` or ``"choice"``.
        bonus: Base scalar copy bonus ``b_0``.

    Returns:
        Matching nested list of oracle bonuses.
    """
    if kind == "greedy":
        return [[bonus if st.y_in else 0.0 for st in item] for item in stats]
    return [[[bonus if st.y_in else 0.0 for st in opt] for opt in options] for options, _ in stats]


def _score_one_benchmark(
    kind: str,
    stats: list,
    copyable: list[bool],
    probs: list,
    base_bits: str,
    bonus: float,
    mode: str,
    threshold: float,
) -> dict:
    """Evaluate one benchmark under a gating rule, adding greedy copyable slices.

    Args:
        kind: Benchmark kind, ``"greedy"`` or ``"choice"``.
        stats: Precomputed benchmark token statistics.
        copyable: First-token copyable flags for greedy benchmarks.
        probs: Nested per-token gate probabilities.
        base_bits: Baseline outcome bitstring.
        bonus: Base scalar copy bonus ``b_0``.
        mode: One of ``"soft"``, ``"hard"``, or ``"oracle"``.
        threshold: Threshold for ``mode == "hard"``.

    Returns:
        Paired-counts dictionary with optional slices and gate classification metrics.
    """
    bonuses = (
        _oracle_bonuses(stats, kind, bonus)
        if mode == "oracle"
        else _map_probs_to_bonuses(probs, mode, bonus, threshold)
    )
    bits = (
        eval_greedy_gated(stats, bonuses) if kind == "greedy" else eval_choice_gated(stats, bonuses)
    )
    entry = paired_counts(base_bits, bits)
    # Add copyable/non-copyable breakdowns and first-token gate metrics for greedy sets.
    if kind == "greedy" and copyable:
        not_copy = [not c for c in copyable]
        entry["copyable"] = paired_counts(
            subset_bits(base_bits, copyable), subset_bits(bits, copyable)
        )
        entry["non_copyable"] = paired_counts(
            subset_bits(base_bits, not_copy), subset_bits(bits, not_copy)
        )
        if mode != "oracle":
            first_probs = [p[0] for p in probs]
            first_labels = [1 if c else 0 for c in copyable]
            tau_metric = threshold if mode == "hard" else 0.5
            entry["gate_metrics"] = gate_classification_metrics(
                first_labels, first_probs, tau_metric
            )
    return entry


def evaluate_gated_benchmarks(
    stats_map: Mapping[str, tuple[str, list, list[bool]]],
    probs_map: Mapping[str, list],
    base_bits: Mapping[str, str],
    kl_probs: Sequence[float],
    kl_gate_probs: Sequence[float],
    bonus: float,
    mode: str,
    threshold: float = 0.5,
) -> dict:
    """Evaluate one gating rule across all benchmarks and corpus KL.

    Args:
        stats_map: Mapping of benchmark name to ``(kind, stats, copyable_flags)``.
        probs_map: Mapping of benchmark name to nested per-token gate probabilities.
        base_bits: Mapping of benchmark name to baseline bitstrings.
        kl_probs: Base prefix probability mass values for corpus KL.
        kl_gate_probs: Gate probabilities aligned with ``kl_probs``.
        bonus: Base scalar copy bonus ``b_0``.
        mode: One of ``"soft"``, ``"hard"``, or ``"oracle"``.
        threshold: Threshold for ``mode == "hard"``.

    Returns:
        Evaluation dictionary with KL and per-benchmark paired counts.
    """
    kl_bonuses = (
        [bonus * p for p in kl_probs]
        if mode == "oracle"
        else _map_probs_to_bonuses(list(kl_gate_probs), mode, bonus, threshold)
    )
    benchmarks = {
        name: _score_one_benchmark(
            kind, stats, copyable, probs_map[name], base_bits[name], bonus, mode, threshold
        )
        for name, (kind, stats, copyable) in stats_map.items()
    }
    return {
        "mode": mode,
        "bonus": bonus,
        "threshold": threshold if mode == "hard" else None,
        "kl": eval_kl_gated(kl_probs, kl_bonuses),
        "benchmarks": benchmarks,
    }


def run_random_gate_null(
    stats_map: Mapping[str, tuple[str, list, list[bool]]],
    base_bits: Mapping[str, str],
    kl_probs: Sequence[float],
    open_rates: Mapping[str, float],
    kl_open_rate: float,
    bonus: float,
    draws: int = NULL_DRAWS,
    seed: int = GATE_SEED,
) -> dict:
    """Evaluate a rate-matched random Bernoulli gate null across repeated seeds.

    Args:
        stats_map: Mapping of benchmark name to ``(kind, stats, copyable_flags)``.
        base_bits: Baseline outcome bitstrings.
        kl_probs: Base prefix probability mass values for corpus KL.
        open_rates: Target gate open rate per benchmark.
        kl_open_rate: Target gate open rate on the corpus KL windows.
        bonus: Base scalar copy bonus ``b_0``.
        draws: Number of independent random masks.
        seed: Starting RNG seed (each draw uses ``seed + d``).

    Returns:
        Summary dictionary with quantiles for KL and each benchmark's counts.
    """
    kl_vals: list[float] = []
    bench_metrics: dict[str, dict[str, list[int]]] = {
        name: {"gains": [], "losses": [], "net": [], "right": []} for name in stats_map
    }
    # Match each benchmark's exact gate open rate independently on every random draw.
    for draw in range(draws):
        rng = random.Random(seed + draw)
        kl_b = [bonus if rng.random() < kl_open_rate else 0.0 for _ in kl_probs]
        kl_vals.append(eval_kl_gated(kl_probs, kl_b))
        for name, (kind, stats, _) in stats_map.items():
            rate = open_rates[name]
            if kind == "greedy":
                bonuses = [[bonus if rng.random() < rate else 0.0 for _ in item] for item in stats]
                bits = eval_greedy_gated(stats, bonuses)
            else:
                bonuses = [
                    [[bonus if rng.random() < rate else 0.0 for _ in opt] for opt in options]
                    for options, _ in stats
                ]
                bits = eval_choice_gated(stats, bonuses)
            counts = paired_counts(base_bits[name], bits)
            for key in ("gains", "losses", "net", "right"):
                bench_metrics[name][key].append(counts[key])
    return {
        "draws": draws,
        "kl_open_rate": kl_open_rate,
        "open_rates": dict(open_rates),
        "kl": summarize_values(kl_vals),
        "benchmarks": {
            name: {k: summarize_values(vals) for k, vals in metrics.items()}
            for name, metrics in bench_metrics.items()
        },
    }
