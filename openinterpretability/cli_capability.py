"""``open-interpretability capability``: score models and fixes on benchmarks (#15061)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.capability.definitions import BENCHMARKS
from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options


@cli.group(name="capability")
def capability_group() -> None:
    """Capability benchmarks: how well a model, or a model with a fix, does a task.

    ``open-interpretability benchmark`` is a different thing: it scores explanations.

    \f
    Examples:
        >>> sorted(capability_group.commands)
        ['missing', 'run']
    """


@capability_group.command(name="run")
@click.option("--benchmark", "benchmark_name", type=click.Choice(sorted(BENCHMARKS)),
              default="lambada-openai", show_default=True)  # fmt: skip
@click.option("--model", "model_name", required=True, help="The model to score.")
@click.option("--patch", "patch_ref", default=None,
              help="Score the model with this stored patch (an id or a prefix).")  # fmt: skip
@wiki_dir_option()
@with_model_options
def run_command(benchmark_name, model_name, patch_ref, wiki_dir, device, dtype) -> None:
    """Score MODEL on a capability benchmark, and write the record.

    \f
    Args:
        benchmark_name: The benchmark's name.
        model_name: The model's name on the Hugging Face Hub.
        patch_ref: A stored patch's id or prefix, or None for the model itself.
        wiki_dir: The registry to write to, which also holds the patches.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32``.

    Raises:
        click.UsageError: The patch is not a stored patch of the model.

    Examples:
        >>> from click.testing import CliRunner
        >>> result = CliRunner().invoke(run_command, ["--benchmark", "other", "--model", "m"])
        >>> "'other' is not 'lambada-openai'" in result.output
        True
    """
    from openinterpretability.capability.needed import pin
    from openinterpretability.capability.run import encode, progress_lines, read_items, score_items
    from openinterpretability.core.capability_records import from_results, write
    from openinterpretability.core.fix_records import now
    from openinterpretability.harness.environment import run_environment
    from openinterpretability.patches.schema import PatchError
    from openinterpretability.patches.session import patched, resolve

    benchmark = BENCHMARKS[benchmark_name]
    if patch_ref is not None and Path(patch_ref).is_file():
        raise click.UsageError("--patch takes a stored patch, not a draft: the record names its id")
    try:
        target = resolve(patch_ref, wiki_dir, model_name) if patch_ref else None
    except PatchError as error:
        raise click.UsageError(str(error)) from error
    pairs = read_items(benchmark)  # before the model loads, which can take minutes
    runner = _load_runner(model_name, device, dtype)
    items = [encode(runner.tokenizer, context, word) for context, word in pairs]
    progress = progress_lines(items, lambda line: click.echo(line, err=True))
    with patched(runner.model, target) as model:
        results = score_items(model, items, progress)
    record = from_results(pin(benchmark), model_name, target and target.patch.id, results,
                          run_environment(runner), now())  # fmt: skip
    path = write(wiki_dir, record)
    low, high = record.interval
    click.echo(f"{record.right} of {record.items} right: {record.score:.4f} "
               f"(95% interval {low:.4f} to {high:.4f}) → {path}")  # fmt: skip


@capability_group.command(name="missing")
@wiki_dir_option()
def missing_command(wiki_dir: Path) -> None:
    """Print the command for each score that a configured model or a fixed fix lacks.

    \f
    Args:
        wiki_dir: The registry to read.

    Examples:
        >>> from click.testing import CliRunner
        >>> wiki = str(getfixture("tmp_path"))
        >>> lines = CliRunner().invoke(missing_command, ["--wiki-dir", wiki]).output
        >>> "--benchmark lambada-openai --model openai-community/gpt2" in lines
        True
    """
    from openinterpretability.capability.needed import command, fixed_patches, missing
    from openinterpretability.core.capability_records import load_scores
    from openinterpretability.planner import configured_models

    for lacking in missing(load_scores(wiki_dir), configured_models(), fixed_patches(wiki_dir)):
        click.echo(command(*lacking))
