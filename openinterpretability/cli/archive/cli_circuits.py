"""``open-interpretability circuits``: circuit ids that survive as the registry grows (#4284)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.crossmodel.circuit_sisters import DEFAULT_PATH as SISTERS_PATH


@cli.group(name="circuits")
def circuits_group() -> None:
    """Circuits: clusters of the wiring graph (docs/circuits-and-hubs.md).

    \f
    Examples:
        >>> sorted(circuits_group.commands)
        ['check-task', 'hubs', 'identify', 'propose', 'review', 'write-probes', 'write-task']
    """


@circuits_group.command(name="identify")
@click.option(
    "--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_WIKI_DIR
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("data/circuits"),
    show_default=True,
)
@click.option("--model", "only", default="", help="One model slug; default: every model.")
def identify_command(wiki_dir: Path, out_dir: Path, only: str) -> None:
    """Match each model's wiring clusters to its stored circuit ids, and record the changes.

    It appends what changed to data/circuits/<model>.jsonl (openinterpretability/circuit_ids.py).

    \f
    Args:
        wiki_dir: Path to the experiment archive directory.
        out_dir: Output directory for per-model circuit JSONL files.
        only: Model slug filter, or empty string for every model.

    Examples:
        An empty registry has no circuits to match:

        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--out-dir", str(tmp / "circuits")]
        >>> CliRunner().invoke(identify_command, args).output
        ''
        >>> (tmp / "circuits").exists()
        False
    """
    from openinterpretability import circuit_ids
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.checking.wiring_backfill import load_rows
    from openinterpretability.core.errata import load_errata

    today = datetime.now(UTC).date().isoformat()
    rows = load_rows()
    for model in build_tree(load_archive(wiki_dir), load_errata(wiki_dir)):
        if only and model.slug != only:
            continue
        path = circuit_ids.path_for(model.slug, out_dir)
        old, ever = circuit_ids.load(path)
        result = circuit_ids.update(old, circuit_ids.clusters(model, rows), today, ever)
        circuit_ids.append(path, result.events)
        kinds = ", ".join(sorted({e["event"] for e in result.events})) or "no change"
        click.echo(f"{model.slug}: {len(result.circuits)} circuits ({kinds})")


@circuits_group.command(name="hubs")
@click.option(
    "--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_WIKI_DIR
)
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("data/hubs"), show_default=True)  # fmt: skip
@click.option("--model", "only", default="", help="One model slug; default: every model.")
@click.option("--device", default="cpu", show_default=True)
def hubs_command(wiki_dir: Path, out_dir: Path, only: str, device: str) -> None:
    """Record each hub center's output-weight norm against its layer.

    It appends one row per hub to data/hubs/<model>.jsonl (openinterpretability/crossmodel/hubs.py).
    Only the weights are read.

    \f
    Args:
        wiki_dir: Path to the experiment archive directory.
        out_dir: Output directory for per-model hub JSONL files.
        only: Model slug filter, or empty string for every model.
        device: Compute device for loading model weights.

    Examples:
        An empty registry has no hubs, so no model loads:

        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--out-dir", str(tmp / "hubs")]
        >>> CliRunner().invoke(hubs_command, args).output
        ''
        >>> (tmp / "hubs").exists()
        False
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.builder.registry.circuits import circuits_and_hubs
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.checking.wiring_backfill import load_rows
    from openinterpretability.core.errata import load_errata
    from openinterpretability.crossmodel import hubs

    today = datetime.now(UTC).date().isoformat()
    rows = load_rows()
    for model in build_tree(load_archive(wiki_dir), load_errata(wiki_dir)):
        if only and model.slug != only:
            continue
        found = circuits_and_hubs(model, rows)[1]
        if not found:
            continue
        runner = _model_runner(found[0].unit.model, device, None)
        lines = [hubs.norm_row(runner, hubs.identifier(h.unit), today) for h in found]
        path = hubs.path_for(model.slug, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.writelines(row.model_dump_json() + "\n" for row in lines)
        click.echo(f"{model.slug}: {len(lines)} hubs → {path}")


def _model_runner(model: str, device: str, revision: str | None):
    """Load a float32 model runner for circuit commands.

    Args:
        model: Hugging Face model identifier.
        device: Compute device for the model runner.
        revision: Model revision hash, or None for default.
    """
    from openinterpretability.cli import _load_runner

    return _load_runner(model, device, "float32", revision)


@circuits_group.command(name="propose")
@click.option("--model", required=True, help="Hugging Face id, e.g. openai-community/gpt2.")
@click.option("--circuit", "circuit_id", required=True, help="Its id in data/circuits, e.g. C4.")
@click.option("--task", "task_file", required=True, type=click.Path(exists=True, path_type=Path),
              help="A CircuitTask JSON: name, description and prompt pairs.")  # fmt: skip
@click.option("--explanation", default=None, help="What the members compute together.")
@click.option("--explanation-file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="A file with that text, in place of --explanation.")  # fmt: skip
@click.option("--agent-model", required=True, help="The model that wrote the hypothesis.")
@click.option(
    "--size", default=100, show_default=True, help="Members after growing by attribution."
)
@click.option("--circuits-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("data/circuits"), show_default=True)  # fmt: skip
@click.option("--device", default="auto", show_default=True)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def propose_command(model, circuit_id, task_file, explanation, explanation_file, agent_model,
                    size, circuits_dir, device, out):  # fmt: skip
    """Write a task hypothesis: the circuit's cluster grown by attribution on the task.

    \f
    Args:
        model: Hugging Face model identifier.
        circuit_id: Circuit identifier from ``data/circuits``.
        task_file: Path to the ``CircuitTask`` JSON input file.
        explanation: Description of what the circuit members compute together.
        explanation_file: Path to a file with that description, or None.
        agent_model: Name of the model that wrote the hypothesis.
        size: Target member count after growing by attribution.
        circuits_dir: Directory holding per-model circuit JSONL files.
        device: Compute device for the model runner.
        out: Output path for the ``CircuitHypothesis`` JSON file.

    Raises:
        click.UsageError: ``circuit_id`` is not a current circuit of ``model``, or the options
            give no explanation or two.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> _ = (tmp / "task.json").write_text("{}")
        >>> args = ["--model", "toy", "--circuit", "C4", "--task", str(tmp / "task.json"),
        ...         "--explanation", "copies names", "--agent-model", "m",
        ...         "--circuits-dir", str(tmp), "--out", str(tmp / "out.json")]
        >>> CliRunner().invoke(propose_command, args).output.splitlines()[-1]
        'Error: C4 is not a current circuit of toy'
    """
    from openinterpretability import circuit_ids
    from openinterpretability.circuit_review import propose
    from openinterpretability.core.records.circuit_records import CircuitTask

    if (explanation is None) == (explanation_file is None):
        raise click.UsageError("give one of --explanation and --explanation-file")
    if explanation_file is not None:
        explanation = explanation_file.read_text(encoding="utf-8").strip()
    circuits, _ = circuit_ids.load(circuit_ids.path_for(model.replace("/", "--"), circuits_dir))
    if circuit_id not in circuits:
        raise click.UsageError(f"{circuit_id} is not a current circuit of {model}")
    task = CircuitTask.model_validate_json(task_file.read_bytes())
    base = {"model_name": model, "circuit_id": circuit_id, "explanation": explanation,
            "submitting_agent_model": agent_model}  # fmt: skip
    hypothesis = propose(_model_runner(model, device, None), base, task,
                         sorted(circuits[circuit_id]), size)  # fmt: skip
    out.write_text(hypothesis.model_dump_json(indent=1) + "\n")
    click.echo(f"{len(hypothesis.members)} members → {out}")


@circuits_group.command(name="check-task")
@click.option("--model", required=True, help="Hugging Face id, e.g. openai-community/gpt2.")
@click.option(
    "--task",
    "task_file",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="A CircuitTask JSON: the behaviour and its clean and corrupted pairs.",
)
@click.option("--device", default="auto", show_default=True)
def check_task_command(model: str, task_file: Path, device: str) -> None:
    """Check a task's pairs on the model before a circuit draw runs (#4488).

    Each pair needs prompts of one token count. The model's top token must be ``good`` after
    the clean prompt and ``bad`` after the corrupted one. Exit 1 lists each fault.

    Args:
        model: Hugging Face model identifier.
        task_file: Path to the ``CircuitTask`` JSON file.
        device: Compute device for the model.

    Raises:
        click.ClickException: The task has a fault.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--model", "toy", "--task", str(getfixture("tmp_path") / "none.json")]
        >>> "does not exist" in CliRunner().invoke(check_task_command, args).output
        True
    """
    from openinterpretability.circuit_review import check_task
    from openinterpretability.core.records.circuit_records import CircuitTask

    task = CircuitTask.model_validate_json(task_file.read_bytes())
    faults = check_task(_model_runner(model, device, None), task)
    if faults:
        raise click.ClickException("\n".join(faults))
    click.echo(f"{len(task.pairs)} pairs ok")


@circuits_group.command(name="write-task")
@click.option("--model", required=True, help="Hugging Face id, e.g. openai-community/gpt2.")
@click.option("--circuit", "circuit_id", required=True, help="Its id in data/circuits, e.g. C4.")
@click.option("--prompt", required=True, help="The first pair's clean prompt.")
@click.option("--agent-model", required=True, help="The LiteLLM model that writes the task.")
@click.option("--circuits-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("data/circuits"), show_default=True)  # fmt: skip
@click.option(
    "--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_WIKI_DIR
)
@click.option("--device", default="auto", show_default=True)
@click.option("--explanation-out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def write_task_command(model, circuit_id, prompt, agent_model, circuits_dir, wiki_dir, device,
                       explanation_out, out):  # fmt: skip
    """Have an API model write a circuit's task from one prompt, checked on the model (#4488).

    \f
    Args:
        model: Hugging Face model identifier.
        circuit_id: Circuit identifier from ``data/circuits``.
        prompt: The clean prompt of the task's first pair.
        agent_model: LiteLLM model that writes the task.
        circuits_dir: Directory holding per-model circuit JSONL files.
        wiki_dir: The registry, for the members' explanations.
        device: Compute device for the model runner.
        explanation_out: Output path for what the members compute together.
        out: Output path for the ``CircuitTask`` JSON file.

    Raises:
        click.UsageError: ``circuit_id`` is not a current circuit of ``model``.
        click.ClickException: No draft gave a sound task.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--model", "toy", "--circuit", "C4", "--prompt", "a", "--agent-model", "a/p",
        ...         "--circuits-dir", str(tmp), "--explanation-out", str(tmp / "e.txt"),
        ...         "--out", str(tmp / "task.json")]
        >>> CliRunner().invoke(write_task_command, args).output.splitlines()[-1]
        'Error: C4 is not a current circuit of toy'
    """
    from openinterpretability import circuit_ids
    from openinterpretability.agents.circuit_writer import TaskWriter
    from openinterpretability.circuit_draws.write import NoSoundTask, member_notes, write_task
    from openinterpretability.explain import registry_labels

    circuits, _ = circuit_ids.load(circuit_ids.path_for(model.replace("/", "--"), circuits_dir))
    if circuit_id not in circuits:
        raise click.UsageError(f"{circuit_id} is not a current circuit of {model}")
    notes = member_notes(circuits[circuit_id], registry_labels(wiki_dir, model), model)
    runner = _model_runner(model, device, None)
    try:
        task, words = write_task(runner, TaskWriter(agent_model), prompt, notes, click.echo)
    except NoSoundTask as exc:
        raise click.ClickException(str(exc)) from exc
    for path, text in ((out, task.model_dump_json(indent=1)), (explanation_out, words)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    click.echo(f"{len(task.pairs)} pairs → {out}")


@circuits_group.command(name="write-probes")
@click.option("--hypothesis", "hypothesis_file", required=True,
              type=click.Path(exists=True, path_type=Path))  # fmt: skip
@click.option("--agent-model", required=True, help="The LiteLLM model that reviews.")
@click.option("--device", default="auto", show_default=True)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def write_probes_command(hypothesis_file, agent_model, device, out):
    """Have an API model write a circuit review's holdouts and negative tasks (#4488).

    \f
    Args:
        hypothesis_file: Path to the ``CircuitHypothesis`` JSON input file.
        agent_model: LiteLLM model that writes the probes.
        device: Compute device for the model runner.
        out: Output path for the ``CircuitProbes`` JSON file.

    Raises:
        click.ClickException: The drafts left too few sound probes.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--hypothesis", str(getfixture("tmp_path") / "none.json"),
        ...         "--agent-model", "b/r", "--out", "probes.json"]
        >>> "does not exist" in CliRunner().invoke(write_probes_command, args).output
        True
    """
    from openinterpretability.agents.circuit_writer import ProbeWriter
    from openinterpretability.circuit_draws.write import NoSoundTask, write_probes
    from openinterpretability.core.records.circuit_records import CircuitHypothesis

    hypothesis = CircuitHypothesis.model_validate_json(hypothesis_file.read_bytes())
    runner = _model_runner(hypothesis.model_name, device, hypothesis.model_revision)
    try:
        probes = write_probes(runner, ProbeWriter(agent_model), hypothesis, click.echo)
    except NoSoundTask as exc:
        raise click.ClickException(str(exc)) from exc
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(probes.model_dump_json(indent=1) + "\n", encoding="utf-8")
    click.echo(f"{len(probes.holdouts)} holdouts and {len(probes.negative_tasks)} negative "
               f"tasks → {out}")  # fmt: skip


@circuits_group.command(name="review")
@click.option("--hypothesis", "hypothesis_file", required=True,
              type=click.Path(exists=True, path_type=Path))  # fmt: skip
@click.option(
    "--probes",
    "probes_file",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="A CircuitProbes JSON: holdout pairs, negative tasks, the reviewer's model.",
)
@click.option(
    "--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_WIKI_DIR
)
@click.option("--device", default="auto", show_default=True)
def review_command(hypothesis_file, probes_file, wiki_dir, device):
    """Measure a hypothesis on the reviewer's probes, decide it, and archive the record.

    \f
    Args:
        hypothesis_file: Path to the ``CircuitHypothesis`` JSON input file.
        probes_file: Path to the ``CircuitProbes`` JSON input file.
        wiki_dir: Path to the experiment archive directory.
        device: Compute device for the model runner.
    """
    from openinterpretability.circuit_review import review
    from openinterpretability.core.records.circuit_records import (
        CircuitHypothesis,
        CircuitPolicy,
        CircuitProbes,
        record_path,
    )

    hypothesis = CircuitHypothesis.model_validate_json(hypothesis_file.read_bytes())
    probes = CircuitProbes.model_validate_json(probes_file.read_bytes())
    runner = _model_runner(hypothesis.model_name, device, hypothesis.model_revision)
    record = review(runner, hypothesis, probes, CircuitPolicy())
    path = record_path(wiki_dir, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=1) + "\n")
    gates = ", ".join(f"{k} {'✓' if v else '✗'}" for k, v in record.verdict.gates.items())
    click.echo(f"{record.verdict.status} ({gates}) → {path}")


@cli.command(name="circuit-sisters")
@click.option(
    "--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_WIKI_DIR
)
@click.option(
    "--other",
    "others",
    multiple=True,
    help="Run the tasks on this model (repeatable). Default: every configured model.",
)
@click.option("--circuits-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("data/circuits"), show_default=True)  # fmt: skip
@click.option("--null-sets", default=64, show_default=True, type=click.IntRange(1),
              help="Random unit sets for each null.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path),
              default=SISTERS_PATH, show_default=True)  # fmt: skip
@click.option("--device", default="auto", show_default=True, help="cpu, cuda, mps or auto.")
@click.option("--dtype", default="float32", show_default=True,
              type=click.Choice(["float32", "bfloat16"]))  # fmt: skip
def circuit_sisters_command(wiki_dir, others, circuits_dir, null_sets, out, device, dtype):
    """Run each circuit experiment's task on the other models, and find what carries it there.

    One row per experiment and other model goes to --out
    (openinterpretability/crossmodel/circuit_sisters.py). A rerun skips the rows that are there.

    \f
    Args:
        wiki_dir: The registry, with the circuit experiments.
        others: The models to run the tasks on.
        circuits_dir: Where each model's circuits are.
        null_sets: Random unit sets for each null.
        out: The JSONL of rows.
        device: Where the models run.
        dtype: The models' dtype.

    Raises:
        click.UsageError: The registry has no circuit experiment.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--wiki-dir", str(getfixture("tmp_path"))]
        >>> CliRunner().invoke(circuit_sisters_command, args).output.splitlines()[-1]
        'Error: no circuit experiments in ...'
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.crossmodel import circuit_sisters as cs
    from openinterpretability.crossmodel import head_sisters, sisters
    from openinterpretability.planning.planner import configured_models

    records = cs.latest_records(wiki_dir)
    if not records:
        raise click.UsageError(f"no circuit experiments in {wiki_dir}")
    others = others or configured_models(wiki_dir.parent / "pyproject.toml")
    wrote = cs.circuit_sisters(
        records, lambda name, revision: _load_runner(name, device, dtype, revision), out,
        others, neuron_rows=sisters.load_rows(), head_rows=head_sisters.load_rows(),
        circuits_dir=circuits_dir, null_sets=null_sets, echo=click.echo,
    )  # fmt: skip
    click.echo(f"{wrote} rows → {out}")
