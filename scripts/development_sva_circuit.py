"""Track the subject–verb agreement circuit across Pythia-70m checkpoints (issue #7186).

At each checkpoint of :data:`scripts.neuron_development.STEPS`, this script runs the
integrated-gradients agreement circuit method of ``scripts/sva_circuit.py``:

* Measures the unablated and all-MLP-ablated agreement gap on held-out pairs.
* Ranks every MLP neuron by absolute integrated-gradients attribution on training pairs.
* Finds ``k50``, the smallest top-k neuron set reaching 50% faithfulness and 50% necessity
  (completeness at most 50%).
* Measures overlap with the final checkpoint's ``k50`` circuit.
* Evaluates the circuit gates of ``docs/PROTOCOL.md`` §4, including ``beats_null`` against
  64 layer-matched random neuron sets and task selectivity on five unrelated tasks.

Run on Pythia-70m::

    uv run python scripts/development_sva_circuit.py --device mps \\
        --out papers/neuron-development/results.sva.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openinterpretability.answers.agreement import TEMPLATES
from openinterpretability.core.records.circuit_records import (
    CircuitMeasures,
    CircuitPolicy,
    decide,
    null_threshold,
)
from scripts.neuron_development import MODEL, STEPS
from scripts.sva_circuit import build_tasks, mean_activations, rank_neurons
from scripts.sva_circuit_metrics import (
    GRID_SIZES,
    SPAN_EPS,
    TARGET_SHARE,
    find_k50,
    layer_matched_random,
    measure_negatives,
    measure_null,
    overlap_metrics,
    score_circuit,
    task_baselines,
)
from scripts.sva_negative_tasks import (
    NEGATIVE_PAIRS,
    TWO_TOKEN_WORDS,
    PairTask,
    build_negative_tasks,
)

__all__ = [
    "GRID_SIZES",
    "NEGATIVE_PAIRS",
    "SPAN_EPS",
    "TARGET_SHARE",
    "TWO_TOKEN_WORDS",
    "PairTask",
    "add_overlaps",
    "build_negative_tasks",
    "evaluate_checkpoint",
    "find_k50",
    "layer_matched_random",
    "main",
    "measure_negatives",
    "measure_null",
    "overlap_metrics",
    "score_circuit",
    "task_baselines",
]


def _empty_gates(n_layers: int, policy: CircuitPolicy) -> dict:
    """Return a rejected gate summary when no top-k set reaches ``k50``.

    Args:
        n_layers: Number of model MLP layers.
        policy: Circuit policy supplying ``null_sets``.

    Returns:
        Rejected gate summary dict with empty null and unrelated-task entries.
    """
    return {
        "layer_counts": [0] * n_layers,
        "null_sets": policy.null_sets,
        "null_necessity_median": None,
        "null_necessity_p95": None,
        "null_necessity_max": None,
        "null_necessities": [],
        "null_faithfulness_median": None,
        "null_faithfulness_p95": None,
        "negatives": {},
        "status": "REJECTED",
        "gates": {},
    }


def _gate_summary(
    runner,
    test_tasks: list,
    means: list[dict],
    baselines: list[dict],
    chosen: list[tuple[int, int]],
    k50_scores: dict | None,
    seed: int,
    policy: CircuitPolicy,
) -> dict:
    """Measure the 64-set random null, unrelated tasks, and circuit gates for ``chosen``.

    Args:
        runner: Loaded model runner.
        test_tasks: Held-out agreement tasks.
        means: Per-template mean MLP activations.
        baselines: Precomputed agreement baselines.
        chosen: Discovered ``k50`` circuit neurons, or empty when none passed.
        k50_scores: Score dict of ``chosen``, or None.
        seed: Random seed for null and task draws.
        policy: Circuit policy from ``docs/PROTOCOL.md`` §4.

    Returns:
        Dict of null statistics, unrelated-task details, layer counts, status, and gates.
    """
    if not chosen or k50_scores is None:
        return _empty_gates(runner.n_layers, policy)
    # Measure 64 layer-matched random sets and five unrelated tasks against CircuitPolicy.
    null_nec, null_faith = measure_null(
        runner, test_tasks, means, baselines, chosen, policy.null_sets, seed
    )
    neg_details = measure_negatives(
        runner, build_negative_tasks(runner.tokenizer, NEGATIVE_PAIRS, seed), chosen
    )
    neg_for_gate = {k: v["necessity"] for k, v in neg_details.items() if v["necessity"] is not None}
    measures = CircuitMeasures(
        holdout_faithfulness=k50_scores["faithfulness"],
        holdout_necessity=k50_scores["necessity"],
        null_necessities=null_nec,
        negative_necessities=neg_for_gate,
    )
    status, gates = decide(measures, policy)
    return {
        "layer_counts": [
            sum(1 for layer, _ in chosen if layer == i) for i in range(runner.n_layers)
        ],
        "null_sets": policy.null_sets,
        "null_necessity_median": round(null_nec[len(null_nec) // 2], 4),
        "null_necessity_p95": round(null_threshold(null_nec, policy.null_quantile), 4),
        "null_necessity_max": round(max(null_nec), 4),
        "null_necessities": [round(v, 4) for v in null_nec],
        "null_faithfulness_median": round(null_faith[len(null_faith) // 2], 4),
        "null_faithfulness_p95": round(null_threshold(null_faith, policy.null_quantile), 4),
        "negatives": neg_details,
        "status": status,
        "gates": gates,
    }


def _checkpoint_row(
    step: int,
    baselines: list[dict],
    k50: int | None,
    k50_scores: dict | None,
    gate_info: dict,
    chosen: list[tuple[int, int]],
    ranked: list[tuple[float, int, int]],
) -> dict:
    """Assemble the JSONL summary row for one checkpoint.

    Args:
        step: Training step number.
        baselines: Precomputed agreement baselines per template.
        k50: Minimal 50% circuit size, or None.
        k50_scores: Faithfulness and necessity dict for ``k50``, or None.
        gate_info: Null and gate summary from :func:`_gate_summary`.
        chosen: Neurons in the ``k50`` circuit.
        ranked: Full attribution ranking as ``(score, layer, idx)``.

    Returns:
        Checkpoint summary dict ready for JSONL serialization.
    """
    n = len(baselines)
    # Record both mean and per-template spans so near-zero template denominators stay visible.
    return {
        "table": "checkpoint",
        "step": step,
        "full": round(sum(b["full"] for b in baselines) / n, 4),
        "empty": round(sum(b["empty"] for b in baselines) / n, 4),
        "span": round(sum(b["span"] for b in baselines) / n, 4),
        "accuracy": round(sum(b["accuracy"] for b in baselines) / n, 4),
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
        **gate_info,
        "neurons": [[layer, idx] for layer, idx in chosen],
        "top_neurons": [[layer, idx, round(score, 5)] for score, layer, idx in ranked[:20]],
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
    # Evaluate null and unrelated tasks only on the discovered k50 circuit.
    chosen = [(layer, idx) for _, layer, idx in ranked[:k50]] if k50 is not None else []
    gate_info = _gate_summary(
        runner, test_tasks, means, baselines, chosen, k50_scores, seed, policy
    )
    row = _checkpoint_row(step, baselines, k50, k50_scores, gate_info, chosen, ranked)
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
    return row, curve_rows, [(layer, idx) for _, layer, idx in ranked]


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
    # Keep k50 neuron lists in each checkpoint row for exact overlap reproducibility.
    all_rows = [meta, *checkpoints, *curves]
    out.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")
    click.echo(f"wrote {len(all_rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
