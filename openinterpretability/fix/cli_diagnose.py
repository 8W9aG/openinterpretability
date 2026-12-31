"""``open-interpretability fix diagnose``: explain a benchmark's failures into families (#15498)."""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.capability.definitions import BENCHMARKS
from openinterpretability.cli import _load_runner, wiki_dir_option
from openinterpretability.cli.runs.cli_fix import fix_group
from openinterpretability.fix.diagnose import SEED, SHARE, TOP_UNITS

# An item of a `choice` test has no single predicted token to explain.
GREEDY = sorted(name for name, b in BENCHMARKS.items() if b.test == "greedy")


@fix_group.command(name="diagnose")
@click.option("--benchmark", "benchmark_name", default="lambada-openai", show_default=True,
              type=click.Choice(GREEDY), help="The benchmark to diagnose.")  # fmt: skip
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True,
              help="The folder that gets diagnosis.jsonl. It holds no item text.")  # fmt: skip
@click.option("--each", default=100, show_default=True, type=click.IntRange(min=1),
              help="The most wrong items to explain, and the most right items.")  # fmt: skip
@click.option("--corpus", default=None, type=click.Path(exists=True, path_type=Path),
              help="The corpus of each unit's mean. Default: explain's.")  # fmt: skip
@click.option("--mean-tokens", default=20_000, show_default=True,
              help="Tokens of the corpus for each unit's mean.")  # fmt: skip
@click.option("--device", default="cpu", show_default=True)
@wiki_dir_option()
def diagnose_command(  # long-function: a click command; one linear run, one call a step
                     benchmark_name: str, model_name: str, out: Path, each: int,
                     corpus: Path | None, mean_tokens: int, device: str,
                     wiki_dir: Path) -> None:  # fmt: skip
    """Explain a sample of a benchmark's wrong items, and group them by shared route.

    It reads which items the model gets right from the model's capability score, so score the
    model first. It explains items of the diagnosis part only. The other items are for the
    evaluation of a fix. No item is ever a fix's training prompt.

    \f
    Args:
        benchmark_name: ``--benchmark``.
        model_name: The model.
        out: The output folder.
        each: The most items of each group.
        corpus: ``--corpus``, or None for explain's.
        mean_tokens: ``--mean-tokens``.
        device: Torch device for the model.
        wiki_dir: The registry that holds the model's score.

    Raises:
        click.ClickException: The registry has no score of the model on the benchmark, or no wrong
            item can be explained.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--benchmark", "other", "--out", str(getfixture("tmp_path"))]
        >>> "'other' is not 'lambada-openai'" in CliRunner().invoke(diagnose_command, args).output
        True
    """
    from labinacan.progress import Progress

    from openinterpretability.capability.needed import pin
    from openinterpretability.capability.run import read_items
    from openinterpretability.cli.runs.cli_explain_helpers import _default_corpus
    from openinterpretability.core.records.capability_records import load_scores
    from openinterpretability.explain import unit_means
    from openinterpretability.fix import diagnose as dg
    from openinterpretability.scans.evidence import read_corpus

    benchmark = BENCHMARKS[benchmark_name]
    score = load_scores(Path(wiki_dir)).newest(pin(benchmark), model_name)
    if score is None:
        raise click.ClickException(
            f"no {benchmark_name} score of {model_name}: run `open-interpretability capability "
            f"run --benchmark {benchmark_name} --model {model_name}` first"
        )
    items = read_items(benchmark)
    runner = _load_runner(model_name, device, "float32")
    part = dg.diagnosis_part(len(items))
    chosen = dg.pick(part, score.results, lambda i: dg.one_token(runner.tokenizer, items[i]), each)
    if not any(score.results[i] == "0" for i in chosen):
        raise click.ClickException("no wrong item of the diagnosis part has a one-token answer")
    texts, _, corpus_sha, _ = read_corpus(corpus or _default_corpus())
    means = unit_means(runner, model_name, texts, mean_tokens)
    progress = Progress("benchmark items explained", len(chosen))
    found = []
    for index in chosen:
        found.append(dg.diagnose_item(runner, means, index, items[index]))
        progress.step(1)
    header = {
        "issue": 15498, "benchmark": benchmark_name, "revision": benchmark.revision,
        "sha256": benchmark.sha256, "model": model_name, "share": SHARE, "seed": SEED,
        "top_units": TOP_UNITS, "each": each, "diagnosis_items": len(part),
        "corpus_sha256": corpus_sha, "mean_tokens": mean_tokens,
    }  # fmt: skip
    rows = dg.diagnosis_rows(found, header)
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (out / "diagnosis.jsonl").write_text(text, encoding="utf-8")
    echo_families(rows)


def echo_families(rows: list[dict]) -> None:
    """Print the count of explained items, then one line for each family.

    Args:
        rows: The rows of ``diagnosis.jsonl``.

    Examples:
        >>> family = {"table": "family", "family": 0, "items": [4], "behaviours": {"new word": 1},
        ...           "overlap_inside": None, "overlap_right": 0.25}
        >>> echo_families([{"table": "metadata", "overlap_null": 0.1},
        ...                {"table": "item", "right": False}, family])
        1 wrong and 0 right items explained: 1 families above a route overlap of 0.100
        family 0: 1 items, overlap inside none, with right items 0.250, {'new word': 1}
    """
    items = [row for row in rows if row["table"] == "item"]
    families = [row for row in rows if row["table"] == "family"]
    right = sum(row["right"] for row in items)
    click.echo(f"{len(items) - right} wrong and {right} right items explained: {len(families)} "
               f"families above a route overlap of {rows[0]['overlap_null']:.3f}")  # fmt: skip
    for row in families:
        inside, control = (f"{row[k]:.3f}" if row[k] is not None else "none"
                           for k in ("overlap_inside", "overlap_right"))  # fmt: skip
        click.echo(f"family {row['family']}: {len(row['items'])} items, overlap inside {inside}, "
                   f"with right items {control}, {row['behaviours']}")  # fmt: skip
