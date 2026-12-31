"""Check that the syntax label sets find the code neurons that the literature expects.

The numbers behind papers/syntax-positive-controls/README.md. The sweep reads every neuron
pole of a model over a code corpus. For each pole and label set, it fits per-label means
on one half of the documents. It then reports the variance they explain in the other half.
The null gives each window the labels of a window from another document. So the labels
keep their position and run lengths, and lose their link to the text.

    uv run python scripts/syntax_controls.py sweep --corpus code.jsonl --out results.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import torch
from syntax_controls_helpers import (
    CODE,
    INSIDE,
    MAX_LEVELS,
    POLES,
    TOP_POLES,
    HeldOutR2,
    _pad,
    bracket_kind_taggers,
    closers_added,
    depth_variants,
    layer_row,
    literal_depths,
    load_code,
    parsed_depths,
    stability,
    sweep_layer,
    winner_row,
)

from openinterpretability.cli import _load, resolve_device
from openinterpretability.core.analysis.confounds import ROUND_DEPTH
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_TOKENS
from openinterpretability.corpora.syntax import _paint, parse_labels, syntax_taggers
from openinterpretability.harness.annotations import TokenLabels
from openinterpretability.harness.scan import cut_pieces
from openinterpretability.planning.planner import configured_windows

__all__ = [
    "CODE",
    "INSIDE",
    "MAX_LEVELS",
    "POLES",
    "STABILITY_CUTS",
    "TOP_POLES",
    "TRACKED_LAYER",
    "TRACKED_MODEL",
    "TRACKED_NEURON",
    "HeldOutR2",
    "_pad",
    "bracket_kind_taggers",
    "cli",
    "closers_added",
    "depth_variants",
    "kinds",
    "layer_row",
    "literal_depths",
    "load_code",
    "main",
    "parsed_depths",
    "stability",
    "stability_command",
    "sweep_layer",
    "winner_row",
]

# GPT-2's L2 N676+, whose R² and rank in its layer `kinds` records for each label set.
TRACKED_MODEL, TRACKED_LAYER, TRACKED_NEURON = "openai-community/gpt2", 2, 676
STABILITY_CUTS = (1500, 3000)  # the corpus's max_chars, and half of it


@click.command("kinds")
@click.option("--corpus", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--model", default="openai-community/gpt2")
@click.option("--device", default="cpu")
@click.option("--max-tokens", default=DEFAULT_SAMPLE_TOKENS)
@click.option(
    "--window",
    type=int,
    default=None,
    help="Scan window in tokens. Default: the registry's window for the model, if any.",
)
def kinds(corpus, out, model, device, max_tokens, window):
    """Append the sweep of depth by bracket kind to ``out``, replacing any earlier rows.

    Args:
        corpus: Path to the JSONL corpus file.
        out: Output JSONL path to update with ``kinds`` rows.
        model: Hugging Face model name to sweep.
        device: Compute device name for running the model.
        max_tokens: Maximum number of corpus tokens to sample.
        window: Scan window in tokens, or ``None`` for the model default.
    """
    runner = _load(model, resolve_device(device), torch.float32, None, None)
    texts, languages, _ = load_code(runner, corpus, max_tokens)
    taggers = bracket_kind_taggers(languages)
    tokens = TokenLabels(runner.tokenizer, texts, taggers)
    window = window or configured_windows().get(model)
    pieces = list(cut_pieces(runner.tokenizer, texts, window, None))
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    kept = [line for line in lines if json.loads(line)["kind"] != "kinds"]
    out.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
    with out.open("a", encoding="utf-8") as sink:
        for layer in range(runner.n_layers):
            width = runner.mlp_width(layer)
            found = sweep_layer(runner, tokens, pieces, layer, variants=False)
            for name, (real, null) in found.items():
                row = layer_row(layer, width, name, real, null) | {"kind": "kinds"}
                tracked = model == TRACKED_MODEL and layer == TRACKED_LAYER
                row["n676_positive"] = round(float(real[TRACKED_NEURON]), 4) if tracked else None
                row["n676_rank"] = int((real > real[TRACKED_NEURON]).sum()) if tracked else None
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                click.echo(f"L{layer} {name}: {row['top'][0]} null {row['null_max_r2']}")


@click.command()
@click.option("--model", default="openai-community/gpt2")
@click.option("--corpus", type=click.Path(path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="cpu")
@click.option("--max-tokens", default=DEFAULT_SAMPLE_TOKENS)
@click.option(
    "--window",
    type=int,
    default=None,
    help="Scan window in tokens. Default: the registry's window for the model, if any.",
)
def main(model, corpus, out, device, max_tokens, window):
    """Write each layer's best poles per syntax label set, then scan the best of each.

    Args:
        model: Hugging Face model name to sweep.
        corpus: Path to the JSONL corpus file.
        out: Output JSONL path for layer and winner rows.
        device: Compute device name for running the model.
        max_tokens: Maximum number of corpus tokens to sample.
        window: Scan window in tokens, or ``None`` for the model default.
    """
    runner = _load(model, resolve_device(device), torch.float32, None, None)
    texts, languages, sample = load_code(runner, corpus, max_tokens)
    # `kinds` measures round depth, with its neighbours and a parser-free count.
    taggers = [t for t in syntax_taggers(languages) if t.name != ROUND_DEPTH]
    window = window or configured_windows().get(model)
    pieces = list(cut_pieces(runner.tokenizer, texts, window, None))
    tokens = TokenLabels(runner.tokenizer, texts, taggers)
    click.echo(f"{sample.documents} documents, {sample.tokens} tokens, {len(pieces)} pieces")

    best: dict[str, dict] = {}
    with out.open("w", encoding="utf-8") as sink:

        def write(row: dict) -> None:
            """Write and flush one JSONL result row to ``sink``.

            Args:
                row: Result dictionary to serialize as JSON.
            """
            sink.write(json.dumps(row) + "\n")
            sink.flush()

        write({"kind": "sample", "model": model, "window": window, **sample.model_dump()})
        for layer in range(runner.n_layers):
            width = runner.mlp_width(layer)
            for name, (real, null) in sweep_layer(runner, tokens, pieces, layer).items():
                row = layer_row(layer, width, name, real, null)
                write(row)
                click.echo(f"L{layer} {name}: {row['top'][0]} null {row['null_max_r2']}")
                if name not in best or row["top"][0]["r2"] > best[name]["r2"]:
                    best[name] = {"layer": layer, **row["top"][0]}
        for name, pole in best.items():
            if not name.endswith(CODE):  # the `inside` variant is the narrower test of each depth
                write(winner_row(runner, texts, name, pole, window, taggers))


@click.command("stability")
@click.option(
    "--whole",
    type=click.Path(path_type=Path),
    required=True,
    multiple=True,
    help="Uncut files: a corpus written with a large --max-chars. Repeat for more samples.",
)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def stability_command(whole, out):
    """Replace the stability rows of ``out``: each fix for cut documents, against whole files.

    Args:
        whole: Paths to corpus files holding uncut source documents.
        out: Output JSONL path to update with new stability rows.
    """
    methods = (
        ("one parse", _paint),
        ("closers added", closers_added),
        ("endings searched", parse_labels),
    )
    samples = {
        path.name: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for path in whole
    }
    found = [
        {"kind": "stability", "sample": name, "method": label, "cut": cut, **row}
        for name, rows in samples.items()
        for cut in STABILITY_CUTS
        for label, parse in methods
        for row in stability(rows, parse, cut)
    ]
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    kept = [line for line in lines if json.loads(line)["kind"] != "stability"]
    out.write_text("\n".join([*kept, *map(json.dumps, found)]) + "\n", encoding="utf-8")
    for row in found:
        if row["language"] == "all":
            click.echo(f"{row['sample']} {row['cut']} {row['method']}: {row}")


@click.group()
def cli():
    """Run a sweep of the syntax label sets, or of depth by bracket kind."""


cli.add_command(main, "sweep")
cli.add_command(kinds)
cli.add_command(stability_command)

if __name__ == "__main__":
    cli()
