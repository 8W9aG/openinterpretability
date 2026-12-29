"""Scoring, k50 bisection, matched random null, and overlap helpers (issue #7186).

Used by ``scripts/development_sva_circuit.py`` to evaluate a candidate agreement circuit at
one checkpoint of Pythia-70m without exceeding module length limits.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.sva_circuit import ablated_metric, by_layer, mean_activations
from scripts.sva_negative_tasks import PairTask

# Logarithmic sizes bracketing k50 before exact bisection; 12,288 is all MLP neurons in Pythia-70m.
GRID_SIZES = (
    1, 2, 5, 10, 20, 32, 50, 64, 100, 128, 200, 256, 400, 500, 640, 800, 1000, 1500, 2000, 3000,
    5000, 8000,
)  # fmt: skip
TARGET_SHARE = 0.5  # Yao et al. (2026) k50 threshold for both faithfulness and necessity.
SPAN_EPS = 1e-9


@torch.no_grad()
def task_baselines(runner, tasks: list, means: list[dict]) -> list[dict]:
    """Compute unablated metric, all-MLP-ablated metric, span, and accuracy per task.

    Args:
        runner: Loaded model runner.
        tasks: Held-out template tasks.
        means: Mean MLP activations per task for ablation.

    Returns:
        List of baseline dicts with ``full``, ``empty``, ``span``, and ``accuracy``.
    """
    out = []
    for task, mean in zip(tasks, means, strict=True):
        logits = runner.forward(runner.encode({"input_ids": task.clean}))
        values = task.metric(logits)
        full = float(values.mean())
        acc = float((values > 0).float().mean())
        empty = ablated_metric(runner, task, mean, {}, None)
        out.append({"full": full, "empty": empty, "span": full - empty, "accuracy": acc})
    return out


def score_circuit(
    runner, tasks: list, means: list[dict], baselines: list[dict], neurons: list[tuple[int, int]]
) -> dict:
    """Measure faithfulness and necessity of ``neurons`` across templates.

    Faithfulness is ``(only - empty) / (full - empty)`` averaged across templates.
    Necessity is ``1 - completeness = 1 - (without - empty) / (full - empty)``.

    Args:
        runner: Loaded model runner.
        tasks: Held-out template tasks.
        means: Per-template mean MLP activations.
        baselines: Precomputed baseline dicts from :func:`task_baselines`.
        neurons: Circuit neurons as ``(layer, index)`` pairs.

    Returns:
        Dict with ``faithfulness``, ``completeness``, ``necessity``, and per-template lists.
    """
    grouped = by_layer(neurons)
    faithful, necessary = [], []
    for task, mean, base in zip(tasks, means, baselines, strict=True):
        span = base["span"]
        # Guard against zero ablation span, which makes normalized ratios undefined.
        if abs(span) < SPAN_EPS:
            faithful.append(math.nan)
            necessary.append(math.nan)
            continue
        only = ablated_metric(runner, task, mean, grouped, None)
        without = ablated_metric(runner, task, mean, None, grouped)
        faithful.append((only - base["empty"]) / span)
        necessary.append(1.0 - (without - base["empty"]) / span)
    mean_f = sum(faithful) / len(faithful)
    mean_n = sum(necessary) / len(necessary)
    return {
        "faithfulness": mean_f,
        "completeness": 1.0 - mean_n,
        "necessity": mean_n,
        "per_template_faithfulness": [round(v, 4) for v in faithful],
        "per_template_necessity": [round(v, 4) for v in necessary],
    }


def _passes_k50(result: dict, target: float = TARGET_SHARE) -> bool:
    """Return whether faithfulness and necessity both reach ``target``.

    Args:
        result: Score dict returned by :func:`score_circuit`.
        target: Minimum share required for both faithfulness and necessity.

    Returns:
        True when both scores are finite and at least ``target``.
    """
    f, n = result["faithfulness"], result["necessity"]
    return math.isfinite(f) and math.isfinite(n) and f >= target and n >= target


def find_k50(
    ranked: list[tuple[float, int, int]],
    evaluate,
    grid: tuple[int, ...] = GRID_SIZES,
    target: float = TARGET_SHARE,
) -> tuple[int | None, dict | None, list[dict]]:
    """Find the smallest top-k set reaching ``target`` faithfulness and necessity.

    Evaluates every size in ``grid`` plus the full neuron count, then bisects the first
    bracketing interval ``(lo, hi]`` where ``hi`` passes both thresholds.

    Args:
        ranked: Neurons sorted by descending absolute attribution as ``(score, layer, idx)``.
        evaluate: Callable taking a neuron list and returning a score dict.
        grid: Logarithmic sizes to evaluate for the circuit curve.
        target: Threshold for both faithfulness and necessity (0.5 for ``k50``).

    Returns:
        Tuple ``(k50, k50_scores, curve_entries)``. ``k50`` is None if no size passes.
    """
    total = len(ranked)
    sizes = sorted({s for s in grid if 1 <= s < total} | {total})
    cache: dict[int, dict] = {}
    curve: list[dict] = []
    bracket: tuple[int, int] | None = None
    prev = 0
    for size in sizes:
        res = evaluate([(layer, idx) for _, layer, idx in ranked[:size]])
        cache[size] = res
        curve.append({"size": size, **res})
        if bracket is None and _passes_k50(res, target):
            bracket = (prev, size)
        prev = size
    if bracket is None:
        return None, None, curve
    lo, hi = bracket
    # Bisect the smallest passing bracket so k50 is exact rather than grid-interpolated.
    while hi - lo > 1:
        mid = (lo + hi) // 2
        res = cache.get(mid)
        if res is None:
            res = evaluate([(layer, idx) for _, layer, idx in ranked[:mid]])
            cache[mid] = res
        if _passes_k50(res, target):
            hi = mid
        else:
            lo = mid
    return hi, cache[hi], curve


def layer_matched_random(
    neurons: list[tuple[int, int]], widths: dict[int, int], seed: int
) -> list[tuple[int, int]]:
    """Draw a uniform random neuron set without replacement matching each layer's count.

    Args:
        neurons: Reference circuit neurons as ``(layer, index)`` pairs.
        widths: Map of layer index to total MLP neuron count in that layer.
        seed: Random seed for reproducible draws.

    Returns:
        List of randomly drawn ``(layer, index)`` pairs matching ``neurons`` per layer.
    """
    rng = random.Random(seed)
    out: list[tuple[int, int]] = []
    for layer, idxs in sorted(by_layer(neurons).items()):
        out.extend((layer, idx) for idx in rng.sample(range(widths[layer]), len(idxs)))
    return out


def measure_null(
    runner,
    tasks: list,
    means: list[dict],
    baselines: list[dict],
    neurons: list[tuple[int, int]],
    sets: int,
    seed: int = 0,
) -> tuple[list[float], list[float]]:
    """Score ``sets`` layer-matched random neuron sets on held-out agreement pairs.

    Args:
        runner: Loaded model runner.
        tasks: Held-out agreement template tasks.
        means: Per-template mean MLP activations.
        baselines: Precomputed agreement baselines from :func:`task_baselines`.
        neurons: Reference circuit neurons whose layer counts are matched.
        sets: Number of random sets to evaluate (64 in ``CircuitPolicy``).
        seed: Starting seed; draws use ``seed + i`` for ``i`` in ``range(sets)``.

    Returns:
        Tuple ``(sorted_necessities, sorted_faithfulnesses)``.
    """
    widths = {layer: runner.mlp_width(layer) for layer in range(runner.n_layers)}
    necessities, faithfulnesses = [], []
    for i in range(sets):
        drawn = layer_matched_random(neurons, widths, seed + i)
        res = score_circuit(runner, tasks, means, baselines, drawn)
        necessities.append(res["necessity"])
        faithfulnesses.append(res["faithfulness"])
    return sorted(necessities), sorted(faithfulnesses)


def measure_negatives(
    runner, neg_tasks: dict[str, PairTask], neurons: list[tuple[int, int]]
) -> dict[str, dict]:
    """Measure necessity of ``neurons`` on each unrelated task.

    Args:
        runner: Loaded model runner.
        neg_tasks: Mapping from task name to ``PairTask``.
        neurons: Circuit neurons to ablate.

    Returns:
        Mapping from task name to ``{full, empty, span, necessity}``.
    """
    grouped = by_layer(neurons)
    out: dict[str, dict] = {}
    for name, task in neg_tasks.items():
        mean = mean_activations(runner, [task])[0]
        base = task_baselines(runner, [task], [mean])[0]
        if abs(base["span"]) < SPAN_EPS:
            nec = math.nan
        else:
            without = ablated_metric(runner, task, mean, None, grouped)
            nec = 1.0 - (without - base["empty"]) / base["span"]
        out[name] = {
            "full": round(base["full"], 4),
            "empty": round(base["empty"], 4),
            "span": round(base["span"], 4),
            "necessity": round(nec, 4) if math.isfinite(nec) else None,
        }
    return out


def overlap_metrics(
    circuit: list[tuple[int, int]],
    final_circuit: list[tuple[int, int]],
    top_fixed: list[tuple[int, int]],
) -> dict:
    """Compute overlap between a checkpoint's circuit and the final checkpoint's circuit.

    Args:
        circuit: Checkpoint ``k50`` circuit neurons.
        final_circuit: Final checkpoint ``k50`` circuit neurons.
        top_fixed: Top ``len(final_circuit)`` neurons by attribution at this checkpoint.

    Returns:
        Dict with intersection counts, Jaccard index, share of final, overlap coefficient,
        and fixed-size top-k overlap.
    """
    c_set, f_set, t_set = set(circuit), set(final_circuit), set(top_fixed)
    shared = len(c_set & f_set)
    union = len(c_set | f_set)
    min_size = min(len(c_set), len(f_set))
    fixed_shared = len(t_set & f_set)
    return {
        "shared_k50": shared,
        "jaccard_k50": round(shared / union, 4) if union else 0.0,
        "share_of_final": round(shared / len(f_set), 4) if f_set else 0.0,
        "overlap_min": round(shared / min_size, 4) if min_size else 0.0,
        "shared_fixed": fixed_shared,
        "share_fixed": round(fixed_shared / len(f_set), 4) if f_set else 0.0,
    }
