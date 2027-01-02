"""``open-interpretability fix proxies``: proxy prompts for a benchmark's missed copies (#15498)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import click

from openinterpretability.capability.definitions import BENCHMARKS
from openinterpretability.cli import _load_runner
from openinterpretability.cli.runs.cli_fix import fix_group
from openinterpretability.fix.benchmark.proxies import SEED
from openinterpretability.fix.cli_diagnose import GREEDY


def read_diagnosis(path: Path) -> tuple[dict, list[dict]]:
    """The settings of a diagnosis, and its wrong items that missed a copy.

    Args:
        path: ``diagnosis.jsonl`` of ``fix diagnose``.

    Returns:
        The metadata row, and the item rows whose behaviour starts with ``missed copy``.

    Raises:
        click.ClickException: The file has no such item.

    Examples:
        >>> file = getfixture("tmp_path") / "d.jsonl"
        >>> rows = [{"table": "metadata", "model": "m"},
        ...         {"table": "item", "behaviour": "missed copy", "index": 4}]
        >>> size = file.write_text("\\n".join(json.dumps(r) for r in rows))
        >>> meta, found = read_diagnosis(file)
        >>> meta["model"], [row["index"] for row in found]
        ('m', [4])
    """
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]  # pragma: no mutate, equivalent: utf-8
    items = [r for r in rows if r["table"] == "item" and r["behaviour"].startswith("missed copy")]
    if not items:
        raise click.ClickException(f"{path} has no wrong item that missed a copy")
    return rows[0], items


@fix_group.command(name="proxies")
@click.option("--benchmark", "benchmark_name", default="lambada-openai", show_default=True,
              type=click.Choice(GREEDY), help="The benchmark that was diagnosed.")  # fmt: skip
@click.option("--diagnosis", required=True, type=click.Path(exists=True, dir_okay=False,
              path_type=Path), help="diagnosis.jsonl of `fix diagnose`.")  # fmt: skip
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True,
              help="The folder that gets proxies.jsonl.")  # fmt: skip
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--texts", default=3000, show_default=True, type=click.IntRange(min=1),
              help="The most corpus texts to take sites from.")  # fmt: skip
@click.option("--proxies", default=200, show_default=True, type=click.IntRange(min=1),
              help="The most missed-copy proxies to keep.")  # fmt: skip
@click.option("--corpus", default=None, type=click.Path(exists=True, path_type=Path),
              help="The corpus of the proxies and the means. Default: explain's.")  # fmt: skip
@click.option("--mean-tokens", default=20_000, show_default=True,
              help="Tokens of the corpus for each unit's mean.")  # fmt: skip
@click.option("--device", default="cpu", show_default=True)
def proxies_command(  # long-function: a click command; one linear run, one call a step
                    benchmark_name: str, diagnosis: Path, out: Path, model_name: str,
                    texts: int, proxies: int, corpus: Path | None, mean_tokens: int,
                    device: str) -> None:  # fmt: skip
    """Find proxy prompts outside the benchmark for its missed copies, and check them by ablation.

    A proxy is a corpus passage whose next token is in it already, and that the model misses
    as a missed copy. Its effect vector is how much setting each common unit of the failures'
    routes to its mean changes the right token. A proxy matches when its vector points with the
    benchmark failures' mean vector by more than a random permutation does. A passage that
    holds a benchmark context is dropped. The rows hold the text of the proxies only.

    \f
    Args:
        benchmark_name: ``--benchmark``.
        diagnosis: ``--diagnosis``.
        out: The output folder.
        model_name: The model.
        texts: ``--texts``.
        proxies: ``--proxies``.
        corpus: ``--corpus``, or None for explain's.
        mean_tokens: ``--mean-tokens``.
        device: Torch device for the model.

    Raises:
        click.ClickException: The diagnosis is of another model or benchmark, or has no missed
            copy, or the corpus gives no missed copy.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--diagnosis", __file__, "--benchmark", "other", "--out", "x"]
        >>> "'other' is not 'lambada-openai'" in CliRunner().invoke(proxies_command, args).output
        True
    """
    from openinterpretability.capability.run import encode, read_items
    from openinterpretability.cli.runs.cli_explain_helpers import _default_corpus
    from openinterpretability.explain import logits_with, unit_means
    from openinterpretability.fix.benchmark import proxies as px
    from openinterpretability.scans.evidence import read_corpus

    benchmark = BENCHMARKS[benchmark_name]
    meta, failures = read_diagnosis(diagnosis)
    if (meta["benchmark"], meta["model"]) != (benchmark_name, model_name):
        raise click.ClickException(
            f"{diagnosis} is of {meta['model']} on {meta['benchmark']}, not {model_name} "
            f"on {benchmark_name}"
        )
    items = read_items(benchmark)
    runner = _load_runner(model_name, device, "float32")
    corpus_texts, _, corpus_sha, _ = read_corpus(corpus or _default_corpus())
    means = unit_means(runner, model_name, corpus_texts, mean_tokens)
    units = px.common_units([row["route"] for row in failures])
    reference = px.mean_vector([
        px.effect_vector(runner, means, items[row["index"]].context,
                         encode(runner.tokenizer, items[row["index"]].context,
                                items[row["index"]].options[items[row["index"]].right])[0][-1],
                         units)
        for row in failures
    ])  # fmt: skip
    sites, dropped = px.gather(
        corpus_texts[:texts],
        lambda text, rng: px.copy_sites(runner.tokenizer, text, rng),
        [item.context for item in items],
    )
    found, plain = [], []
    for passage, token in sites:
        ids = runner.tokenizer.encode(passage, add_special_tokens=False)
        logits = logits_with(runner, passage, {}, -1)
        rank = int((logits > logits[token]).sum()) + 1
        row = {"prompt": passage, "token": runner.tokenizer.decode([token]), "rank": rank}
        plain.append(row)
        if len(found) < proxies and px.is_missed_copy(logits.tolist(), token, ids):
            found.append({**row, "effect": px.effect_vector(runner, means, passage, token, units)})
    if not found:
        raise click.ClickException("no corpus passage is a missed copy: use a larger --texts")
    controls = random.Random(SEED).sample(plain, min(len(found), len(plain)))
    header = {"issue": 15498, "benchmark": benchmark_name, "revision": benchmark.revision,
              "sha256": benchmark.sha256, "model": model_name, "seed": SEED,
              "corpus_sha256": corpus_sha, "mean_tokens": mean_tokens, "failures": len(failures),
              "sites": len(sites), "dropped_by_guard": dropped}  # fmt: skip
    rows = px.proxy_rows(header, units, reference, found, controls)
    out.mkdir(parents=True, exist_ok=True)
    (out / "proxies.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    click.echo(f"{rows[0]['proxies']} missed-copy proxies from {len(sites)} sites "
               f"({dropped} dropped by the guard): {rows[0]['matched']} match the failures' "
               f"ablation effect above a cosine of {rows[0]['cosine_null']:.3f}")  # fmt: skip
