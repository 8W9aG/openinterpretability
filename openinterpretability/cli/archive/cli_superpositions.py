"""``open-interpretability superpositions``: write and show superposition definitions.

The finders write one definition per line (issue #3686). A line is what ``audit
--superposition`` reads. :mod:`openinterpretability.crossmodel.superposition_finders` holds the
finders. ``show`` writes one definition to its own file, for a planner draw (issue #3687).
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli

out_option = click.option(
    "--out",
    "out",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="The JSONL file to write: one definition per line.",
)


def _write(out: Path, definitions: list[dict]) -> None:
    """Write superposition definitions to ``out`` as JSONL.

    Args:
        out: Destination JSONL file path.
        definitions: Superposition definition dictionaries to serialize.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(d) + "\n" for d in definitions), encoding="utf-8")
    click.echo(f"wrote {len(definitions)} definitions → {out}")


@cli.group()
def superpositions() -> None:
    """Find superpositions: sparse directions over one layer's MLP neurons.

    \f
    Examples:
        >>> from click.testing import CliRunner
        >>> "from-circuit" in CliRunner().invoke(superpositions, ["--help"]).output
        True
    """


@superpositions.command("from-circuit")
@click.option(
    "--rows",
    "rows_file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A circuit's rows, such as docs/analyses/sva-circuit.jsonl.",
)
@click.option("--model", "model", required=True, help="The model that the circuit is on.")
@click.option("--top", default=100, show_default=True, help="The circuit's top neurons by rank.")
@click.option("--min-members", default=2, show_default=True, help="The fewest neurons per layer.")
@out_option
def from_circuit_command(rows_file, model, top, min_members, out):
    """One definition per layer with at least --min-members of the circuit's --top neurons.

    \f
    Args:
        rows_file: Circuit JSONL file holding ranked neuron rows.
        model: Model name to write into each definition.
        top: Number of top-ranked circuit neurons to include.
        min_members: Minimum number of neurons required per layer.
        out: Destination JSONL file path.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> _ = (tmp / "rows.jsonl").write_text("")
        >>> args = ["--rows", str(tmp / "rows.jsonl"), "--model", "toy"]
        >>> args += ["--out", str(tmp / "out.jsonl")]
        >>> CliRunner().invoke(from_circuit_command, args).output.startswith("wrote 0 definitions")
        True
    """
    from openinterpretability.crossmodel.superposition_finders import definition, from_circuit

    lines = rows_file.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    source = f"{rows_file.as_posix()}, top {top} neurons by attribution (#3686)"
    found = from_circuit(rows, top=top, min_members=min_members, source=source)
    _write(out, [definition(model, layer, profile) for layer, profile in found])


@superpositions.command("grammatical-number")
@click.option("--model", "model", required=True, help="The model to probe.")
@click.option("--layers", required=True, help="Comma-separated layers, e.g. 0,4,19.")
@click.option("--k", default=16, show_default=True, help="Neurons per probe.")
@click.option("--n", default=400, show_default=True, help="Agreement pairs: 2 examples each.")
@click.option("--seed", default=0, show_default=True)
@click.option("--device", default="auto", show_default=True, help="cpu, cuda, mps or auto.")
@out_option
def grammatical_number_command(model, layers, k, n, seed, device, out):
    """One definition per layer: a sparse probe for the number of the agreeing noun.

    \f
    Args:
        model: Model name to probe and write into each definition.
        layers: Comma-separated layer indices to probe.
        k: Number of neurons to select per probe.
        n: Number of agreement pairs to evaluate.
        seed: Random seed for sampling agreement pairs.
        device: Compute device (``cpu``, ``cuda``, ``mps``, or ``auto``).
        out: Destination JSONL file path.

    Raises:
        click.BadParameter: ``layers`` holds something that is not an integer.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--model", "toy", "--layers", "first", "--out", "out.jsonl"]
        >>> CliRunner().invoke(grammatical_number_command, args).output.splitlines()[-1]
        'Error: Invalid value for --layers: give layers as integers...'
    """
    from openinterpretability.crossmodel.superposition_finders import definition, grammatical_number

    try:
        layer_list = [int(x) for x in layers.split(",") if x.strip()]
    except ValueError as exc:
        raise click.BadParameter(
            "give layers as integers, e.g. 0,4,19", param_hint="--layers"
        ) from exc
    runner = _load_runner(model, device, "float32", None)
    found = grammatical_number(runner, layer_list, k=k, n=n, seed=seed)
    for layer, _, accuracy in found:
        click.echo(f"layer {layer}: held-out accuracy {accuracy:.3f}")
    _write(out, [definition(model, layer, profile) for layer, profile, _ in found])


@superpositions.command("show")
@click.argument("superposition_id")
@click.option("--model", "model", required=True, help="The model that the superposition is on.")
@click.option(
    "--definitions",
    "definitions_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The JSONL file to search. Default: data/superpositions/<model slug>.jsonl.",
)
@click.option(
    "--out",
    "out",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="The JSON file to write: the one definition that `audit --superposition` reads.",
)
def show_command(superposition_id, model, definitions_file, out):
    """Write the definition whose id is SUPERPOSITION_ID, as one JSON object.

    \f
    Args:
        superposition_id: Identifier of the superposition definition to extract.
        model: Model name used to locate the default definitions file.
        definitions_file: Definitions JSONL file to search, or ``None`` for the default.
        out: Destination JSON file path for the matching definition.

    Raises:
        click.ClickException: There is no definitions file, or it has no such id.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["s1", "--model", "no-such-model", "--out", "out.json"]
        >>> CliRunner().invoke(show_command, args).output.startswith("Error: no definitions file")
        True
    """
    from openinterpretability.planning.planner_superpositions import (
        default_definitions,
        definition_identifier,
        load_definitions,
    )

    path = definitions_file or default_definitions(model)
    if not path.is_file():
        raise click.ClickException(f"no definitions file at {path}")
    for definition in load_definitions(path):
        if definition_identifier(definition).superposition_id == superposition_id:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(definition) + "\n", encoding="utf-8")
            click.echo(f"wrote {model} superposition {superposition_id} → {out}")
            return
    raise click.ClickException(f"no definition in {path} has the id {superposition_id}")
