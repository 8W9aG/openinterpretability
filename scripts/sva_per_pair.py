"""The ranking by the sum of per-pair absolute scores, on the agreement circuit (#8880).

AtP* takes the absolute value of each prompt pair's estimate. Then it averages over pairs
(its Equation 5, ``docs/literature/atp-star.md``). ``scripts/sva_circuit.py`` sums signed
scores instead. This script ranks the neurons both ways from one integrated-gradient pass.
It scores the top sets of the second ranking at each size of the first script. It uses the
same held-out pairs, mean activations and random sets. It replaces the ``per_pair`` rows of
``--out``, a file that ``scripts/sva_circuit.py`` wrote::

    uv run python scripts/sva_per_pair.py --out docs/analyses/sva-circuit.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.answers.agreement import TEMPLATES  # noqa: E402
from scripts.sva_circuit import (  # noqa: E402
    SIZES,
    build_tasks,
    integrated_gradients,
    mean_activations,
    scores,
)


def rank_both(runner, tasks, steps: int, train: int):
    """The neurons ranked two ways: by the signed sum, and by the sum of per-pair |score|.

    Each ranking is a list of ``(attribution, layer, neuron)``, largest absolute value first.

    Args:
        runner: The model runner.
        tasks: Training template tasks to attribute.
        steps: Number of integrated-gradient steps.
        train: Number of training pairs per template.
    """

    def zeros():
        return {layer: torch.zeros(runner.mlp_width(layer)) for layer in range(runner.n_layers)}

    # One pass gives both sums, so the two rankings come from the same gradients.
    signed, absolute = zeros(), zeros()
    for template, task in zip(TEMPLATES, tasks, strict=True):
        part_abs = zeros()
        part = integrated_gradients(runner, task, steps, batch=100, absolute=part_abs)
        for layer, values in part.items():
            signed[layer] += values / (len(TEMPLATES) * train)
            absolute[layer] += part_abs[layer] / (len(TEMPLATES) * train)
        click.echo(f"attributed {template}")

    def ranked(table):
        """The ``(value, layer, neuron)`` list of ``table``, largest absolute value first.

        Args:
            table: ``{layer: [d_mlp]}`` attribution values.
        """
        flat = [(float(v), layer, i) for layer, vs in table.items() for i, v in enumerate(vs)]
        return sorted(flat, key=lambda t: -abs(t[0]))

    return ranked(signed), ranked(absolute)


def per_pair_rows(runner, train_tasks, test_tasks, steps: int, train: int) -> list[dict]:
    """Curve rows for the ranking by the sum of per-pair |score|, at each of :data:`SIZES`.

    The held-out pairs and the mean activations are those of :func:`curve_rows`. Each row
    also has the number of neurons that the top set shares with the signed ranking's top set.

    Args:
        runner: The model runner.
        train_tasks: Training tasks for the ranking and the mean activations.
        test_tasks: Held-out tasks used to compute scores.
        steps: Number of integrated-gradient steps.
        train: Number of training pairs per template.
    """
    signed, absolute = rank_both(runner, train_tasks, steps, train)
    means = mean_activations(runner, train_tasks)
    rows = []
    for n in SIZES:
        top = [(layer, i) for _, layer, i in absolute[:n]]
        shared = len(set(top) & {(layer, i) for _, layer, i in signed[:n]})
        row = {"table": "per_pair", "size": n, "shared_with_signed": shared}
        row |= scores(runner, test_tasks, means, top)
        rows.append(row)
        click.echo(f"N={n}: faithfulness {row['faithfulness']:.3f}, shared {shared}")
    return rows


@click.command()
@click.option("--model", default="Qwen/Qwen2.5-0.5B", show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--train", default=300, show_default=True, help="Training pairs per template.")
@click.option("--held-out", default=40, show_default=True, help="Held-out pairs per template.")
@click.option("--steps", default=10, show_default=True, help="Integrated-gradient steps.")
@click.option("--seed", default=0, show_default=True)
def main(model, device, out, train, held_out, steps, seed):
    """Add the ``per_pair`` rows to ``out``.

    Args:
        model: Hugging Face model name.
        device: Compute device string.
        out: JSONL file that ``scripts/sva_circuit.py`` wrote.
        train: Number of training pairs per template.
        held_out: Number of held-out pairs per template.
        steps: Number of integrated-gradient steps.
        seed: Random seed for prompt draws.
    """
    from openinterpretability.cli import _load_runner

    runner = _load_runner(model, device, "float32", None)
    train_tasks, test_tasks = build_tasks(runner, train, held_out, seed)
    rows = [json.loads(line) for line in out.read_text().splitlines() if line]
    others = [r for r in rows if r["table"] != "per_pair"]
    new = per_pair_rows(runner, train_tasks, test_tasks, steps, train)
    out.write_text("".join(json.dumps(r) + "\n" for r in [*others, *new]))
    click.echo(f"wrote {len(new)} per_pair rows → {out}")


if __name__ == "__main__":
    main()
