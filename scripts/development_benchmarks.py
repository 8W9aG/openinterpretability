"""Score Pythia-70m checkpoints on LAMBADA and ARC-Easy (issue #16473).

This uses the registry's pinned capability runner and data, so the scores follow the same
rule as ``open-interpretability capability run``. It writes one ``benchmark`` row per
checkpoint and benchmark::

    uv run python scripts/development_benchmarks.py \\
        --out papers/post-plateau-drift/results.benchmarks.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import click

MAIN_STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
              1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 143000)  # fmt: skip
LATE_STEPS = (64000, 72000, 80000, 88000, 96000, 104000, 112000, 120000, 128000, 136000,
              143000)  # fmt: skip
STEPS = sorted(set(MAIN_STEPS) | set(LATE_STEPS))


def score_row(model: str, step: int, benchmark: str, marks: str) -> dict:
    """One benchmark row from the ``1``/``0`` marks of a run.

    Args:
        model: Hugging Face model name.
        step: Checkpoint step.
        benchmark: Benchmark name.
        marks: One character per item, ``1`` when right.

    Returns:
        A JSON-serializable row with table ``benchmark``.

    Raises:
        ValueError: When ``marks`` is empty or has a character other than ``0`` or ``1``.

    Examples:
        >>> score_row("m", 10, "b", "101")["score"]
        0.66667
    """
    if not marks or set(marks) - {"0", "1"}:
        raise ValueError("marks must be a non-empty string of '0' and '1'")
    right = marks.count("1")
    return {
        "table": "benchmark",
        "model": model,
        "step": int(step),
        "benchmark": benchmark,
        "items": len(marks),
        "right": right,
        "score": round(right / len(marks), 5),
    }


@click.command()
@click.option("--model", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--step", "steps", multiple=True, type=int,
              help="Checkpoint steps; default: the 20 main and 11 late-grid steps.")  # fmt: skip
@click.option("--benchmark", "benchmarks", multiple=True,
              help="Benchmark names to run; default: lambada-openai and arc-easy.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(model, device, steps, benchmarks, out):
    """Score ``model`` at each checkpoint on the chosen capability benchmarks.

    Args:
        model: Hugging Face model name.
        device: Torch device.
        steps: Checkpoint steps.
        benchmarks: Benchmark names.
        out: Output JSONL path.
    """
    from openinterpretability.capability.definitions import BENCHMARKS
    from openinterpretability.capability.run import read_items, score_items
    from openinterpretability.cli import _load_runner

    # Read the benchmark items before loading any checkpoint, so a data error stops early.
    chosen = sorted(set(steps)) if steps else STEPS
    names = tuple(benchmarks) if benchmarks else ("lambada-openai", "arc-easy")
    benches = []
    for name in names:
        benchmark = BENCHMARKS[name]
        benches.append((benchmark, read_items(benchmark)))
    rows = []
    for step in chosen:
        runner = _load_runner(model, device, "float32", f"step{step}")
        for benchmark, items in benches:
            marks = score_items(runner.model, runner.tokenizer, benchmark, items)
            rows.append(score_row(model, step, benchmark.name, marks))
            row = rows[-1]
            click.echo(f"{model} step {step} {benchmark.name}: {row['score']:.4f}")
        del runner
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    click.echo(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
