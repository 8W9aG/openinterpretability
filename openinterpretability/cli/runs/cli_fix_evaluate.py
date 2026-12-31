"""``open-interpretability fix evaluate``: fix a whole evaluation at once (#5238)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner
from openinterpretability.cli.runs.cli_fix import fix_group
from openinterpretability.fix.evaluation import DEFAULT_DELTA, DEFAULT_PATIENCE, SCORERS


@fix_group.command(name="evaluate")
@click.argument("evaluation", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--device", default="cpu", show_default=True)
@click.option(
    "--scorer",
    default=None,
    type=click.Choice(SCORERS),
    help="Override the evaluation file's scorer.",
)
@click.option("--rank", default=1, show_default=True, help="Low-rank edit rank per family.")
@click.option("--steps", default=40, show_default=True, help="Optimiser steps per family.")
@click.option(
    "--patience",
    default=DEFAULT_PATIENCE,
    show_default=True,
    help="Non-improving rounds on generalisation before stopping.",
)
@click.option(
    "--delta",
    default=DEFAULT_DELTA,
    show_default=True,
    help="Smallest generalisation gain that resets the plateau counter.",
)
@click.option("--max-rounds", default=3, show_default=True, help="Maximum rounds to run.")
@click.option("--seed", default=0, show_default=True, help="Random seed.")
def evaluate_command(
    evaluation: Path,
    out: Path,
    model_name: str,
    device: str,
    scorer: str | None,
    rank: int,
    steps: int,
    patience: int,
    delta: float,
    max_rounds: int,
    seed: int,
) -> None:
    """Fix a whole evaluation at once: families, merged branches, and plateau (#5238).

    Args:
        evaluation: JSONL evaluation file with questions, answers, and optional routes.
        out: Output folder for reports and the patch store.
        model_name: Base model name.
        device: Torch device.
        scorer: Optional scorer override.
        rank: Low-rank edit rank per family.
        steps: Optimiser steps per family.
        patience: Plateau patience in rounds.
        delta: Minimum generalisation gain to reset patience.
        max_rounds: Maximum rounds to run.
        seed: Random seed.

    Raises:
        click.ClickException: When the evaluation file is invalid.
    """
    from openinterpretability.fix.eval_run import run_evaluation_fix

    # Freeze base weights so trained patches only optimize adapter parameters.
    runner = _load_runner(model_name, device, "float32")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    try:
        summary = run_evaluation_fix(
            runner,
            model_name,
            evaluation,
            out,
            scorer=scorer,
            rank=rank,
            steps=steps,
            patience=patience,
            delta=delta,
            max_rounds=max_rounds,
            seed=seed,
        )
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(
        f"evaluation fix: {summary['families']} families "
        f"({summary['generic_families']} generic, {summary['overfit_singletons']} overfit), "
        f"baseline {summary['baseline']['accuracy']:.3f}, "
        f"plateau={summary['plateau']['reason']}"
    )
