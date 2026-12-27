"""Find the scale at which a random change has the instruct change's effect (#6842).

``scripts/random_delta_keep.py --calibrate`` calls :func:`calibration_row`. The effect of a
change is one of two numbers. The first is the median Pearson r of the VERIFIED poles'
activations. The second is the mean token KL(base ‖ model) on a corpus sample.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_changes import bisect_scale, change_for, changed  # noqa: E402

from openinterpretability.interference.keep import layer_columns, pearson, pole_max  # noqa: E402

KL_WINDOWS = 8  # the 512-token windows of the corpus sample that the token KL reads
SCALE_RANGE = (1.0, 64.0)  # the factors that the calibration searches, as multiples of Δ's norm


def base_columns(runner, batches, records) -> dict[int, tuple[list[int], torch.Tensor]]:
    """``{layer: (neurons, columns)}``: the base activations of each layer's VERIFIED neurons.

    Args:
        runner: The base model.
        batches: The corpus sample, from ``interference.keep.sample_windows``.
        records: The VERIFIED records.
    """
    by_layer: dict[int, set[int]] = defaultdict(set)
    for record in records:
        ident = record.submission.identifier
        by_layer[ident.layer].add(ident.neuron_idx)
    out = {}
    for layer, neurons in sorted(by_layer.items()):
        ordered = sorted(neurons)
        out[layer] = ordered, layer_columns(runner, batches, layer, ordered)
    return out


def pole_stats(runner, batches, records, base: dict) -> dict[str, dict]:
    """``{slug: {"ratio", "pearson"}}`` of the runner as it is now, against ``base``.

    Args:
        runner: The model, as it is now.
        batches: The corpus sample that ``base`` was read on.
        records: The VERIFIED records.
        base: The base model's columns, from :func:`base_columns`.
    """
    changed_cols = {
        layer: layer_columns(runner, batches, layer, neurons)
        for layer, (neurons, _) in base.items()
    }
    out = {}
    for record in records:
        ident = record.submission.identifier
        neurons, a = base[ident.layer]
        col = neurons.index(ident.neuron_idx)
        b = changed_cols[ident.layer]
        top = pole_max(a[:, col], ident.pole)
        ratio = pole_max(b[:, col], ident.pole) / top if top > 0 else None
        out[ident.slug] = {"ratio": ratio, "pearson": pearson(a[:, col], b[:, col])}
    return out


def median_pearson(stats: dict[str, dict]) -> float:
    """The median Pearson r of the poles' activations before and after a change.

    Args:
        stats: ``{slug: {"pearson": ...}}``, from ``pole_stats``.
    """
    values = sorted(s["pearson"] for s in stats.values() if s["pearson"] is not None)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def kl_windows(batches) -> list[torch.Tensor]:
    """The first :data:`KL_WINDOWS` windows of the corpus sample, one ``[1, n]`` row each.

    Args:
        batches: The corpus sample, from ``interference.keep.sample_windows``.
    """
    rows = [row.unsqueeze(0) for batch in batches for row in batch]
    return rows[:KL_WINDOWS]


def calibration_row(runner, batches, records, base, delta, seeds: int) -> dict:
    """The instruct change's effect, and each seed's factors of a random change that match it.

    A seed's change is one noise draw on all weights, scaled. One factor matches the median
    Pearson r to the instruct change's. Another matches the mean token KL.

    Args:
        runner: The base model, which each trial changes and then puts back.
        batches: The corpus sample.
        delta: Δ for each weight, from ``deltas``.
        seeds: The number of seeds.
        records: The VERIFIED records.
        base: The base model's columns, from :func:`base_columns`.

    Returns:
        A ``calibration`` row.
    """
    # wrapper_prune imports random_delta_keep, which imports this module, so import it here.
    from wrapper_prune import base_logprobs, mean_kl

    def stats_of():
        """The poles' statistics on the model as it is."""
        return pole_stats(runner, batches, records, base)

    windows = kl_windows(batches)
    base_lp = base_logprobs(runner.model, windows, runner.device)  # read on the base model
    with changed(runner.model, change_for("instruct", delta)):
        target_r = median_pearson(stats_of())
        target_kl = mean_kl(runner.model, windows, base_lp, runner.device)
    found = []
    for seed in range(seeds):
        unit = change_for("random_all", delta, seed)

        def r_at(c, unit=unit):
            """The median Pearson r with the seed's noise at factor ``c``."""
            with changed(runner.model, {n: t * c for n, t in unit.items()}):
                return median_pearson(stats_of())

        def kl_at(c, unit=unit):
            """The negative token KL with the seed's noise at factor ``c``."""
            with changed(runner.model, {n: t * c for n, t in unit.items()}):
                return -mean_kl(runner.model, windows, base_lp, runner.device)

        found.append({
            "seed": seed,
            "scale_r": bisect_scale(r_at, target_r, *SCALE_RANGE),
            "scale_kl": bisect_scale(kl_at, -target_kl, *SCALE_RANGE),
        })  # fmt: skip
        click.echo(json.dumps(found[-1]), err=True)
    return {"table": "calibration", "target_median_pearson": target_r,
            "target_token_kl": target_kl, "seeds": found}  # fmt: skip
