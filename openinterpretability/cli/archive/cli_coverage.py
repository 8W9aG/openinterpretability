"""The ``coverage`` command: how much of each layer's effect the VERIFIED poles keep."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import click

from openinterpretability.cli import cli, wiki_dir_option, with_model_options

# Each ablation's default file. The site reads only the mean-ablation file.
OUT = {
    "mean": Path("docs/analyses/registry-coverage.jsonl"),
    "resample": Path("docs/analyses/registry-coverage-ablations.jsonl"),
}
OUT_SIMULATED = Path("docs/analyses/registry-coverage-simulated.jsonl")  # #3487


@cli.command()
@click.option("--model", "model_name", required=True, help="Hugging Face model ID.")
@click.option(
    "--corpus",
    type=click.Path(exists=True, path_type=Path),
    default="corpus.jsonl",
    show_default=True,
    help="Text for the windows.",
)
@click.option(
    "--windows",
    default=64,
    show_default=True,
    type=click.IntRange(1),
    help="Windows to fit the means on, and as many again to measure the loss on.",
)
@click.option("--window-tokens", default=128, show_default=True, type=click.IntRange(8))
@click.option("--batch", default=4, show_default=True, type=click.IntRange(1))
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--layers", help="Comma-separated layers (default: every layer).")
@click.option(
    "--ablation",
    type=click.Choice(sorted(OUT)),
    default="mean",
    show_default=True,
    help="Replace each pole outside the kept set by its mean, or by its value at a random"
    " fit position (resample).",
)
@click.option(
    "--emit-simulation",
    type=click.Path(file_okay=False, path_type=Path),
    help="Write one simulation prompt for each VERIFIED pole to this folder, and stop."
    " A simulator answers each prompt (coverage_simulation.py).",
)
@click.option(
    "--simulation",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Read the simulator's answers from this folder, and also measure the share with"
    " each VERIFIED pole at its simulated value.",
)
@click.option(
    "--simulation-extra",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    multiple=True,
    help="More answer folders for the same poles. With --simulation, the row also records"
    " the share with the mean of all the answers.",
)
@click.option(
    "--simulation-typical",
    is_flag=True,
    help="Also record the share when a token that the --simulation answer leaves out takes"
    " the pole's median activation on the fit windows instead of 0.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Rows are appended here, one per layer. The default is"
    f" {OUT['mean']} for mean ablation, {OUT['resample']} for resample ablation and"
    f" {OUT_SIMULATED} with --simulation.",
)
@wiki_dir_option()
@with_model_options
def coverage(  # long-function: a click command; one loop writes one row per layer
    model_name, corpus, windows, window_tokens, batch, seed, layers, ablation,
    emit_simulation, simulation, simulation_extra, simulation_typical, out, wiki_dir, device, dtype,
):  # fmt: skip
    """Measure the share of each MLP layer's loss effect that the VERIFIED poles keep.

    Reported, not gated. See openinterpretability/coverage.py for the method.

    \f
    Args:
        model_name: Hugging Face model ID to evaluate.
        corpus: Path to the JSONL corpus file.
        windows: Number of windows for fitting means and measuring loss.
        window_tokens: Token length of each window.
        batch: Number of windows per forward batch.
        seed: Random seed for drawing windows and resample positions.
        layers: Comma-separated layer indices, or ``None`` for all layers.
        ablation: Ablation method (``mean`` or ``resample``).
        emit_simulation: Destination folder for writing simulation prompts, or ``None``.
        simulation: Folder holding simulator answer files, or ``None``.
        simulation_extra: More answer folders to average with ``simulation``.
        simulation_typical: Whether to also fill left-out tokens with the pole's typical
            activation.
        out: Output JSONL file path, or ``None`` for the mode default.
        wiki_dir: Registry wiki directory holding VERIFIED poles.
        device: Compute device for the model runner.
        dtype: Numeric precision for the model runner.

    Raises:
        click.UsageError: ``--simulation-extra`` or ``--simulation-typical`` is given without
            ``--simulation``.
    """
    from openinterpretability import __version__
    from openinterpretability.cli import _load_runner
    from openinterpretability.cli.auditing.cli_evidence import read_corpus
    from openinterpretability.coverage import layer_row, mean_loss, verified_standings
    from openinterpretability.coverage import windows as draw_windows
    from openinterpretability.coverage_simulation import (
        emit_prompts,
        simulated_layer,
        typical_activations,
    )

    if (simulation_extra or simulation_typical) and not simulation:
        raise click.UsageError("--simulation-extra and --simulation-typical need --simulation")
    out = out or (OUT_SIMULATED if simulation else OUT[ablation])
    verified: dict[int, set] = {}
    explanations = {}
    for layer, idx, side, standing in verified_standings(model_name, wiki_dir):
        verified.setdefault(layer, set()).add((idx, side))
        if simulation or emit_simulation:
            sub = standing.lead.record.submission
            explanations[(layer, idx, side)] = (
                sub.natural_language_explanation,
                sub.max_activation,
            )
    runner = _load_runner(model_name, device, dtype)
    texts, corpus_name, corpus_sha, _ = read_corpus(corpus)
    fit, test = draw_windows(runner, texts, windows, window_tokens, seed)
    chosen = [int(x) for x in layers.split(",")] if layers else range(runner.n_layers)
    if emit_simulation:
        tokens = [[runner.tokenizer.decode([int(i)]) for i in row] for row in test]
        count = emit_prompts(tokens, explanations, set(chosen), emit_simulation)
        click.echo(f"Wrote {count} simulation prompts to {emit_simulation}", err=True)
        return
    clean = mean_loss(runner, test, batch)
    click.echo(f"Clean loss {clean:.4f} on {test.numel()} tokens", err=True)
    meta = {"model": model_name, "corpus": corpus_name, "corpus_sha256": corpus_sha,
            "windows": windows, "window_tokens": window_tokens, "seed": seed,
            "dtype": dtype, "openinterpretability": __version__,
            "date": datetime.now(UTC).strftime("%Y-%m-%d")}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(chosen, 1):
        arms = None
        if simulation:
            shape = (*test.shape, runner.mlp_width(layer))
            arms = {"simulated": simulated_layer(simulation, layer, explanations, shape)}
            if simulation_extra:
                arms["mean"] = simulated_layer(
                    (simulation, *simulation_extra), layer, explanations, shape
                )
            if simulation_typical:
                typical = typical_activations(runner, fit, layer, explanations, batch)
                arms["typical"] = simulated_layer(
                    simulation, layer, explanations, shape, typical=typical
                )
        row = meta | layer_row(runner, fit, test, layer, verified.get(layer, set()), clean,
                               batch, seed, ablation=ablation, simulated=arms)  # fmt: skip
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        click.echo(f"[{i}/{len(chosen)}] L{layer}: {report(row)}", err=True)


def report(row: dict) -> str:
    """One layer's progress line: its VERIFIED poles and its shares.

    Args:
        row: The layer's row from ``layer_row``.

    Returns:
        The line, without the layer's number.

    >>> report({"verified_poles": 2, "recovered": 0.5, "recovered_random": 0.25})
    '2 VERIFIED poles, recovered 0.500 (random 0.250)'
    """
    share, sim = row.get("recovered"), row.get("recovered_simulated")
    return (f"{row['verified_poles']} VERIFIED poles, "
            f"recovered {'—' if share is None else f'{share:.3f}'}"
            f" (random {row.get('recovered_random') or 0:.3f})"
            + ("" if sim is None else f", simulated {sim:.3f}"))  # fmt: skip
