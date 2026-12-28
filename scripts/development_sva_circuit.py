"""Track the subject–verb agreement circuit across Pythia-70m checkpoints (issue #7186).

At each checkpoint of :data:`scripts.neuron_development.STEPS`, this script runs the
integrated-gradients agreement circuit method of ``scripts/sva_circuit.py``:

* Measures the unablated and all-MLP-ablated agreement gap on held-out pairs.
* Ranks every MLP neuron by absolute integrated-gradients attribution on training pairs.
* Finds ``k50``, the smallest top-k neuron set reaching 50% faithfulness and 50% necessity
  (completeness at most 50%).
* Measures overlap with the final checkpoint's ``k50`` circuit.
* Evaluates the circuit gates of ``docs/PROTOCOL.md`` §4, including ``beats_null`` against
  64 layer-matched random neuron sets and ``specificity`` on five unrelated tasks.

Run on Pythia-70m::

    uv run python scripts/development_sva_circuit.py --device mps \\
        --out papers/neuron-development/results.sva.jsonl
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterpretability.agreement import TEMPLATES
from openinterpretability.core.records.circuit_records import (
    CircuitMeasures,
    CircuitPolicy,
    decide,
    null_threshold,
)
from scripts.circuit_study import CONTEXT, NAMES, PairTask, names_task, word_task
from scripts.neuron_development import MODEL, STEPS
from scripts.sva_circuit import (
    ablated_metric,
    build_tasks,
    by_layer,
    mean_activations,
    rank_neurons,
)

# Logarithmic sizes bracketing k50 before exact bisection; 12,288 is all MLP neurons in Pythia-70m.
GRID_SIZES = (
    1, 2, 5, 10, 20, 32, 50, 64, 100, 128, 200, 256, 400, 500, 640, 800, 1000, 1500, 2000, 3000,
    5000, 8000,
)  # fmt: skip
TARGET_SHARE = 0.5  # Yao et al. (2026) k50 threshold for both faithfulness and necessity.
NEGATIVE_PAIRS = 80
SPAN_EPS = 1e-9

# Fixed two-token words that Pythia-70m step143000 ranks in its top 10, avoiding OS word lists.
TWO_TOKEN_WORDS = (
    "pianistic", "smoother", "bruising", "ugliness", "missive", "chanter", "undying", "escapism",
    "springing", "ileitis", "illegality", "edgewise", "dollmaking", "hurriedly", "intolerable",
    "cytosine", "abstention", "evangelize", "umbilication", "subjectivity", "assumingly",
    "kitchenware", "circulatory", "subsurface",
)  # fmt: skip

CAPITALS = (
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("Russia", "Moscow"), ("China", "Beijing"), ("England", "London"),
    ("Greece", "Athens"), ("Egypt", "Cairo"), ("Canada", "Ottawa"),
)  # fmt: skip

GENDER_PAIRS = (
    ("king", "he", "queen", "she"), ("boy", "he", "girl", "she"),
    ("man", "he", "woman", "she"), ("father", "he", "mother", "she"),
    ("brother", "he", "sister", "she"), ("uncle", "he", "aunt", "she"),
    ("prince", "he", "princess", "she"), ("husband", "he", "wife", "she"),
)  # fmt: skip
GENDER_VERBS = ("said", "knew", "thought", "hoped", "felt")

ANTONYMS = (
    ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("old", "new"),
    ("good", "bad"), ("high", "low"), ("long", "short"), ("dark", "light"),
    ("rich", "poor"), ("hard", "soft"), ("clean", "dirty"), ("happy", "sad"),
)  # fmt: skip


def capitals_task(tok, n: int, seed: int) -> PairTask:
    """Build country-to-capital factual recall pairs with equal token counts.

    Args:
        tok: Model tokenizer that encodes prompts and targets.
        n: Number of pairs to sample.
        seed: Random seed for pair sampling.

    Returns:
        Tokenized ``PairTask`` for country-to-capital recall.
    """
    valid = [
        (c, cap)
        for c, cap in CAPITALS
        if len(tok.encode(" " + c)) == 1 and len(tok.encode(" " + cap)) == 1
    ]
    rng, clean, corrupted, good, bad = random.Random(seed), [], [], [], []
    for _ in range(n):
        (c1, cap1), (c2, cap2) = rng.sample(valid, 2)
        clean.append(tok.encode(f"The capital of {c1} is"))
        corrupted.append(tok.encode(f"The capital of {c2} is"))
        good.append(tok.encode(" " + cap1)[0])
        bad.append(tok.encode(" " + cap2)[0])
    return PairTask(clean, corrupted, good, bad)


def gender_task(tok) -> PairTask:
    """Build pronoun gender agreement pairs with equal token counts.

    Args:
        tok: Model tokenizer that encodes prompts and pronouns.

    Returns:
        Tokenized ``PairTask`` contrasting ``" he"`` and ``" she"``.
    """
    valid = [
        row
        for row in GENDER_PAIRS
        if len(tok.encode(" " + row[0])) == 1 and len(tok.encode(" " + row[2])) == 1
    ]
    clean, corrupted, good, bad = [], [], [], []
    for m_noun, m_pron, f_noun, f_pron in valid:
        for verb in GENDER_VERBS:
            m_ids, f_ids = (
                tok.encode(f"The {m_noun} {verb} that"),
                tok.encode(f"The {f_noun} {verb} that"),
            )
            m_tok, f_tok = tok.encode(" " + m_pron)[0], tok.encode(" " + f_pron)[0]
            clean.extend([m_ids, f_ids])
            corrupted.extend([f_ids, m_ids])
            good.extend([m_tok, f_tok])
            bad.extend([f_tok, m_tok])
    return PairTask(clean, corrupted, good, bad)


def antonyms_task(tok, n: int, seed: int) -> PairTask:
    """Build adjective antonym pairs with equal token counts.

    Args:
        tok: Model tokenizer that encodes prompts and targets.
        n: Number of pairs to sample.
        seed: Random seed for pair sampling.

    Returns:
        Tokenized ``PairTask`` for adjective antonyms.
    """
    valid = [
        (a, b)
        for a, b in ANTONYMS
        if len(tok.encode(" " + a)) == 1 and len(tok.encode(" " + b)) == 1
    ]
    rng, clean, corrupted, good, bad = random.Random(seed), [], [], [], []
    for _ in range(n):
        (a1, o1), (a2, o2) = rng.sample(valid, 2)
        clean.append(tok.encode(f"The opposite of {a1} is"))
        corrupted.append(tok.encode(f"The opposite of {a2} is"))
        good.append(tok.encode(" " + o1)[0])
        bad.append(tok.encode(" " + o2)[0])
    return PairTask(clean, corrupted, good, bad)


def build_negative_tasks(tok, n: int = NEGATIVE_PAIRS, seed: int = 0) -> dict[str, PairTask]:
    """Build five unrelated tasks for the circuit specificity gate.

    Args:
        tok: Model tokenizer that encodes prompts and targets.
        n: Target number of pairs for sampled tasks.
        seed: Random seed for sampled tasks.

    Returns:
        Mapping from task name to ``PairTask``.
    """
    # Filter fixed words to two-token entries so every word_completion prompt matches length.
    two_tok = [w for w in TWO_TOKEN_WORDS if len(tok.encode(" " + w)) == 2]
    _ = (CONTEXT, NAMES)
    return {
        "names": names_task(tok, n, seed),
        "word_completion": word_task(tok, n, seed, two_tok),
        "capitals": capitals_task(tok, n, seed),
        "gender": gender_task(tok),
        "antonyms": antonyms_task(tok, n, seed),
    }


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
    """Measure necessity of ``neurons`` on each unrelated negative task.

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


def evaluate_checkpoint(  # pragma: no cover - requires real model checkpoints
    model: str,
    step: int,
    device: str,
    train: int,
    held_out: int,
    ig_steps: int,
    seed: int,
    policy: CircuitPolicy,
) -> tuple[dict, list[dict], list[tuple[int, int]]]:
    """Run agreement circuit attribution, k50 search, null, and gates at one checkpoint.

    Args:
        model: Hugging Face model identifier.
        step: Pythia training checkpoint step.
        device: Compute device string.
        train: Training pairs per template.
        held_out: Held-out pairs per template.
        ig_steps: Integrated-gradients interpolation steps.
        seed: Random seed for prompt and null draws.
        policy: Circuit verdict policy from ``docs/PROTOCOL.md`` §4.

    Returns:
        Tuple ``(checkpoint_row, curve_rows, ranked_neurons)``.
    """
    from openinterpretability.cli import _load_runner

    runner = _load_runner(model, device, "float32", f"step{step}")
    train_tasks, test_tasks = build_tasks(runner, train, held_out, seed)
    means = mean_activations(runner, train_tasks)
    baselines = task_baselines(runner, test_tasks, means)
    ranked = rank_neurons(runner, train_tasks, ig_steps, train)

    def _eval(neurons: list[tuple[int, int]]) -> dict:
        """Score one candidate neuron set on held-out agreement pairs.

        Args:
            neurons: Candidate ``(layer, index)`` pairs.
        """
        return score_circuit(runner, test_tasks, means, baselines, neurons)

    k50, k50_scores, curve = find_k50(ranked, _eval)
    chosen = [(layer, idx) for _, layer, idx in ranked[:k50]] if k50 is not None else []
    # Run the 64-set random null and five negative tasks on the discovered k50 circuit.
    if chosen and k50_scores is not None:
        null_nec, null_faith = measure_null(
            runner, test_tasks, means, baselines, chosen, policy.null_sets, seed
        )
        neg_tasks = build_negative_tasks(runner.tokenizer, NEGATIVE_PAIRS, seed)
        neg_details = measure_negatives(runner, neg_tasks, chosen)
        neg_for_gate = {
            k: v["necessity"] for k, v in neg_details.items() if v["necessity"] is not None
        }
        measures = CircuitMeasures(
            holdout_faithfulness=k50_scores["faithfulness"],
            holdout_necessity=k50_scores["necessity"],
            null_necessities=null_nec,
            negative_necessities=neg_for_gate,
        )
        status, gates = decide(measures, policy)
        null_p95 = null_threshold(null_nec, policy.null_quantile)
        null_faith_p95 = null_threshold(null_faith, policy.null_quantile)
        layer_counts = [sum(1 for layer, _ in chosen if layer == i) for i in range(runner.n_layers)]
    else:
        null_nec, null_faith = [], []
        neg_details, status, gates = {}, "REJECTED", {}
        null_p95, null_faith_p95 = None, None
        layer_counts = [0] * runner.n_layers

    row = {
        "table": "checkpoint",
        "step": step,
        "full": round(sum(b["full"] for b in baselines) / len(baselines), 4),
        "empty": round(sum(b["empty"] for b in baselines) / len(baselines), 4),
        "span": round(sum(b["span"] for b in baselines) / len(baselines), 4),
        "accuracy": round(sum(b["accuracy"] for b in baselines) / len(baselines), 4),
        "per_template_full": {
            t: round(b["full"], 4) for t, b in zip(TEMPLATES, baselines, strict=True)
        },
        "per_template_span": {
            t: round(b["span"], 4) for t, b in zip(TEMPLATES, baselines, strict=True)
        },
        "per_template_accuracy": {
            t: round(b["accuracy"], 4) for t, b in zip(TEMPLATES, baselines, strict=True)
        },
        "k50": k50,
        "faithfulness": round(k50_scores["faithfulness"], 4) if k50_scores else None,
        "completeness": round(k50_scores["completeness"], 4) if k50_scores else None,
        "necessity": round(k50_scores["necessity"], 4) if k50_scores else None,
        "per_template_faithfulness": (
            k50_scores["per_template_faithfulness"] if k50_scores else None
        ),
        "per_template_necessity": k50_scores["per_template_necessity"] if k50_scores else None,
        "layer_counts": layer_counts,
        "null_sets": policy.null_sets,
        "null_necessity_median": round(null_nec[len(null_nec) // 2], 4) if null_nec else None,
        "null_necessity_p95": round(null_p95, 4) if null_p95 is not None else None,
        "null_necessity_max": round(max(null_nec), 4) if null_nec else None,
        "null_necessities": [round(v, 4) for v in null_nec],
        "null_faithfulness_median": (
            round(null_faith[len(null_faith) // 2], 4) if null_faith else None
        ),
        "null_faithfulness_p95": round(null_faith_p95, 4) if null_faith_p95 is not None else None,
        "negatives": neg_details,
        "status": status,
        "gates": gates,
        "neurons": [[layer, idx] for layer, idx in chosen],
        "top_neurons": [[layer, idx, round(score, 5)] for score, layer, idx in ranked[:20]],
    }
    curve_rows = [
        {
            "table": "curve",
            "step": step,
            "size": c["size"],
            "faithfulness": (
                round(c["faithfulness"], 4) if math.isfinite(c["faithfulness"]) else None
            ),
            "completeness": (
                round(c["completeness"], 4) if math.isfinite(c["completeness"]) else None
            ),
            "necessity": round(c["necessity"], 4) if math.isfinite(c["necessity"]) else None,
        }
        for c in curve
    ]
    ranked_pairs = [(layer, idx) for _, layer, idx in ranked]
    return row, curve_rows, ranked_pairs


def add_overlaps(
    checkpoints: list[dict], ranked_by_step: dict[int, list[tuple[int, int]]]
) -> list[dict]:
    """Attach overlap with the final checkpoint's ``k50`` circuit to each checkpoint row.

    Args:
        checkpoints: Checkpoint summary rows ordered by ascending step.
        ranked_by_step: Full attribution-ranked neuron list at each step.

    Returns:
        Updated checkpoint rows with overlap fields populated.
    """
    final_neurons = [tuple(pair) for pair in checkpoints[-1]["neurons"]]
    k_final = len(final_neurons)
    out = []
    for row in checkpoints:
        circuit = [tuple(pair) for pair in row["neurons"]]
        top_fixed = ranked_by_step[row["step"]][:k_final]
        out.append({**row, **overlap_metrics(circuit, final_neurons, top_fixed)})
    return out


@click.command()
@click.option("--model", default=MODEL, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--train", default=300, show_default=True)
@click.option("--held-out", default=40, show_default=True)
@click.option("--ig-steps", default=10, show_default=True)
@click.option("--seed", default=0, show_default=True)
@click.option("--step", "steps", multiple=True, type=int, help="Default: each step in STEPS.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(  # pragma: no cover - CLI entrypoint executing model checkpoints
    model: str,
    device: str,
    train: int,
    held_out: int,
    ig_steps: int,
    seed: int,
    steps: tuple[int, ...],
    out: Path,
) -> None:
    """Measure the agreement circuit and protocol gates across Pythia-70m checkpoints.

    Args:
        model: Hugging Face model repository name.
        device: PyTorch device string.
        train: Training pairs per agreement template.
        held_out: Held-out pairs per agreement template.
        ig_steps: Integrated-gradients interpolation steps.
        seed: Random seed for prompt draws and random-set nulls.
        steps: Specific checkpoint steps to run, or empty for :data:`STEPS`.
        out: Output JSONL file path.
    """
    policy = CircuitPolicy()
    chosen_steps = tuple(sorted(steps)) or STEPS
    checkpoints: list[dict] = []
    curves: list[dict] = []
    ranked_by_step: dict[int, list[tuple[int, int]]] = {}
    for step in chosen_steps:
        row, curve_rows, ranked_pairs = evaluate_checkpoint(
            model, step, device, train, held_out, ig_steps, seed, policy
        )
        checkpoints.append(row)
        curves.extend(curve_rows)
        ranked_by_step[step] = ranked_pairs
        click.echo(
            f"step {step:>6}: full={row['full']:+.3f} span={row['span']:+.3f} "
            f"acc={row['accuracy']:.2f} k50={row['k50']} "
            f"nec={row['necessity']} p95={row['null_necessity_p95']} "
            f"status={row['status']} gates={row['gates']}"
        )
    checkpoints = add_overlaps(checkpoints, ranked_by_step)
    meta = {
        "table": "meta",
        "model": model,
        "steps": list(chosen_steps),
        "train_per_template": train,
        "held_out_per_template": held_out,
        "ig_steps": ig_steps,
        "seed": seed,
        "policy": policy.model_dump(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # Strip full neuron lists beyond k50 already; keep k50 neurons for exact reproducibility.
    all_rows = [meta, *checkpoints, *curves]
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
