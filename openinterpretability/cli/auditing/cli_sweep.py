"""``open-interpretability sweep``: one pass over a corpus slice, statistics for every pole (#3961).

The statistics are :mod:`openinterpretability.scans.sweep`'s. The file is a prediction's input, not
a verdict, so it is written to ``data/sweeps/`` and never to the registry.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, with_model_options


@cli.command(name="sweep")
@click.option("--model", "model_name", required=True, help="The model's Hub name.")
@click.option(
    "--corpus",
    default=None,
    type=click.Path(path_type=Path),
    help="The corpus. Default: explain's corpus.",
)
@click.option(
    "--tokens",
    default=20_000,
    show_default=True,
    type=click.IntRange(1),
    help="Tokens of the corpus to read.",
)
@click.option(
    "--window",
    default=128,
    show_default=True,
    type=click.IntRange(2),
    help="Tokens per window. Each window's first token is left out.",
)
@click.option(
    "--layers",
    default=None,
    type=click.IntRange(1),
    help="Layers per second-pass block to bound RAM. Default: auto (~512 MB cap).",
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=None,
    help="The JSONL file. Default: data/sweeps/<model>.jsonl.",
)
@with_model_options
def sweep_command(model_name, corpus, tokens, window, layers, out, device, dtype):
    """Write cheap statistics for every MLP neuron pole of --model, one row per pole.

    \f
    Args:
        model_name: ``--model``.
        corpus: ``--corpus``, or None for explain's corpus.
        tokens: ``--tokens``.
        window: ``--window``.
        layers: ``--layers``, or None for automatic memory-bounded sizing.
        out: ``--out``, or None for ``data/sweeps/<model>.jsonl``.
        device: The device.
        dtype: The dtype.
    """
    from openinterpretability.cli.runs.cli_explain import _default_corpus
    from openinterpretability.scans.evidence import read_corpus
    from openinterpretability.scans.sweep import sweep

    runner = _load_runner(model_name, device, dtype)
    texts = read_corpus(corpus or _default_corpus())[0]
    rows = sweep(runner, list(texts), tokens, window, layers=layers)
    out = out or Path("data/sweeps") / f"{model_name.replace('/', '--')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({"model": model_name, "tokens": tokens} | row) + "\n")
    click.echo(f"{len(rows)} poles -> {out}")
