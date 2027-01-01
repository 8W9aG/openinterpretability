"""Fit a direction in another model to each VERIFIED pole, with or without a sister (#7349).

The sister search matches a pole with single neurons of another model. A concept can also be
in that model as a direction that no single neuron carries. This script tests that. It takes
each VERIFIED pole with a row in ``docs/analyses/sister-neurons.jsonl``. For each layer of the
other model, it fits a ridge map from the layer's MLP activations to the pole's strength.
Both models read ``corpus.jsonl`` at the sister search's shared token boundaries.

The documents are split into train, validation and test. Train gives the weights. Validation
picks the ridge penalty and the layer. Test gives the held-out Pearson r. On the same test
documents, the script also gives:

* ``neuron``: the best single pole of the other model, picked on train and validation.
* ``rotated``: the random-rotation reference at that pole's layer, from the formula of
  :mod:`openinterpretability.harness.readouts.sister_reference`.
* ``random``: the same ridge fit on a copy of the other model with random weights.
* ``token``: the mean strength per source token, from train. This is what the token alone
  predicts.

Each pair's rows go to ``--out`` as soon as the pair is complete. A run that stops continues
from there::

    uv run python scripts/fitted_directions.py --device cuda

``scripts/fitted_directions_stats.py`` gives the summary.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.harness.readouts.sister_pass_helpers import (  # noqa: E402
    _boundaries,
    _free,
    _pack,
    _passes,
)
from openinterpretability.harness.readouts.sister_passes import Job, _Stages  # noqa: E402
from openinterpretability.sisters import SisterRow, load_rows  # noqa: E402
from scripts.fitted_directions_math import FOLDS, Best, Moments, token_r  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "docs" / "analyses" / "sister-neurons.jsonl"
OUT = ROOT / "docs" / "analyses" / "fitted-directions.jsonl"
SHARES = (0.6, 0.2)  # train and validation, as shares of the documents; the rest is test
SEED = 7349
BATCH_TOKENS = 4096
GRAM_BYTES = 2 * 1024**3  # the Gram matrices that one pass keeps on the device


def split_documents(n: int, seed: int = SEED) -> dict[str, set[int]]:
    """Split ``n`` documents at random into train, validation and test.

    Args:
        n: How many documents there are.
        seed: The seed of the shuffle.

    Returns:
        The document indices of each fold.

    >>> {fold: len(docs) for fold, docs in split_documents(500).items()}
    {'train': 300, 'val': 100, 'test': 100}
    """
    order = list(range(n))
    random.Random(seed).shuffle(order)
    a = round(n * SHARES[0])
    b = a + round(n * SHARES[1])
    return dict(zip(FOLDS, (set(order[:a]), set(order[a:b]), set(order[b:])), strict=True))


def unit_of(slug: str) -> tuple[int, int, str]:
    """Read the layer, the neuron and the pole from a pole's slug.

    Args:
        slug: The slug, ``model/L<layer>/N<neuron>-<pole>``.

    Returns:
        The unit as the sister search names it.

    >>> unit_of("openai-community--gpt2/L3/N1037-positive")
    (3, 1037, 'positive')
    """
    _, layer, unit = slug.split("/")
    neuron, pole = unit.split("-")
    return int(layer[1:]), int(neuron[1:]), pole


def random_runner(runner, seed: int = SEED):
    """Make a copy of a model with the same shape and random weights.

    The model itself moves to the CPU, because the device may not have space for both.

    Args:
        runner: The loaded model.
        seed: The seed of the weights.

    Returns:
        A runner for the new model, with the same tokenizer, on the same device.
    """
    from transformers import AutoModelForCausalLM

    from openinterpretability.harness.hooks import NeuronHookRunner

    device = runner.device
    runner.model.to("cpu")
    _free()
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(runner.model.config, dtype=torch.float32)
    return NeuronHookRunner(model.to(device).eval(), runner.tokenizer)


def fit_layers(runner, tokens, jobs, strengths, folds, *, neurons: bool,
               gram_bytes: int = GRAM_BYTES, echo=print) -> Best:  # fmt: skip
    """Run the other model, and fit the poles of every job that shares its positions.

    Args:
        runner: The other model.
        tokens: Its tokens for each document.
        jobs: The jobs with equal ``rows``. Their poles are fitted together.
        strengths: The strengths ``[n, P]`` of those poles at the shared positions, for each
            document.
        folds: The documents of each fold.
        neurons: Also look for the best single pole.
        gram_bytes: The largest size of the Gram matrices that one pass keeps on the device.
        echo: Where the progress lines go.

    Returns:
        The best fit and neuron of each pole, over every layer.
    """
    best = Best()
    layers = list(range(runner.n_layers))
    costs = [len(FOLDS) * 4 * runner.mlp_width(layer) ** 2 for layer in layers]
    for group in _pack(layers, costs, gram_bytes):
        sums = {layer: {fold: Moments() for fold in FOLDS} for layer in group}
        # A pass reads one fold, so a document's activations only reach its own fold's sums.
        for fold in FOLDS:
            wanted = [r[1] if d in folds[fold] else [] for d, r in enumerate(jobs[0].rows)]
            columns = dict.fromkeys(group)
            for docs, acts in _passes(runner, tokens, wanted, columns, BATCH_TOKENS):
                x = torch.cat([strengths[d] for d in docs]).to(runner.device)
                for layer in group:
                    sums[layer][fold].add(acts.pop(layer), x)
        # The fits need the device's memory, so every layer's sums leave it before the first fit.
        for layer in group:
            for part in sums[layer].values():
                part.offload()
        for layer in group:
            best.update(layer, sums.pop(layer), neurons, runner.device)
        echo(f"  layers {group[0]}-{group[-1]} of {len(layers)}")
    return best


def rows_of(job: Job, slugs: Sequence[str], start: int, trained: Best, control: Best,
            tokens: Sequence[float], active: Sequence[int], width: int) -> list[dict]:  # fmt: skip
    """Make the output rows of one pair.

    Args:
        job: The pair.
        slugs: The pair's poles, in the order of the job's units.
        start: The column of the pair's first pole in the fitted group.
        trained: The results on the other model.
        control: The results on its copy with random weights.
        tokens: The token baseline's r for each of the pair's poles.
        active: On how many test positions each pole is above 0.
        width: The other model's MLP width.

    Returns:
        One dict per pole.
    """
    out = []
    for i, slug in enumerate(slugs):
        val, test, layer, penalty = trained.fit[start + i]
        _, neuron, at, column, reference = trained.neuron[start + i]
        pole = "positive" if column < width else "negative"
        out.append({
            "slug": slug, "other": job.other[0], "positions": sum(len(r[0]) for r in job.rows),
            "active_test": active[i], "fit": round(test, 4), "fit_val": round(val, 4),
            "fit_layer": layer, "penalty": penalty, "neuron": round(neuron, 4),
            "neuron_unit": f"L{at}/N{column % width}-{pole}", "rotated": round(reference, 4),
            "random": round(control.fit[start + i][1], 4),
            "random_layer": control.fit[start + i][2], "token": round(tokens[i], 4),
        })  # fmt: skip
    return out


def measure(
    todo: dict[tuple[str, str], list[SisterRow]],
    load,
    texts: Sequence[str],
    write,
    *,
    gram_bytes: int = GRAM_BYTES,
    randomise=random_runner,
    echo=print,
) -> None:
    """Measure every pair, with one model loaded at a time.

    Args:
        todo: The sister rows of each ``(source, other)`` pair.
        load: Loads a model: ``(name, revision) -> runner``.
        texts: The corpus documents.
        write: Receives the rows of each complete pair.
        gram_bytes: The largest size of the Gram matrices that one pass keeps on the device.
        randomise: Makes the copy with random weights from a runner.
        echo: Where the progress lines go.
    """
    jobs, slugs = [], {}
    for (source, other), rows in todo.items():
        first = rows[0]
        jobs.append(Job((source, first.model_revision), (other, first.other_revision),
                        [unit_of(r.slug) for r in rows], other_name=other))  # fmt: skip
        slugs[id(jobs[-1])] = [r.slug for r in rows]
    stages = _Stages(jobs, load, texts, 1, BATCH_TOKENS, 0, None)
    for key in dict.fromkeys(j.source for j in jobs):
        echo(f"strengths of {key[0]}")
        stages.source_series(key)
    folds = split_documents(len(texts))
    for key in dict.fromkeys(j.other for j in jobs):
        _measure_other(load(*key), [j for j in jobs if j.other == key], stages, folds, slugs, write,
                       gram_bytes=gram_bytes, randomise=randomise, echo=echo)  # fmt: skip


def _groups(tokens, jobs: list[Job], stages: _Stages) -> list[tuple]:
    """Group the jobs that pair the same positions, so that they share one fit.

    Source models that share a tokenizer pair the same positions of the other model.

    Args:
        tokens: The other model's tokens for each document.
        jobs: The jobs against that model. Each gets its shared positions here.
        stages: The strengths and the tokens of the source models.

    Returns:
        For each group, its jobs and their poles' strengths in each document.
    """
    groups = defaultdict(list)
    for job in jobs:
        source = stages.models[job.source].tokens
        job.rows = [_boundaries(a, b) for a, b in zip(source, tokens, strict=True)]
        groups[json.dumps([r[1] for r in job.rows])].append(job)
    work = []
    for group in groups.values():
        parts = [[stages._sources(j, [d], j.units) for d in range(len(tokens))] for j in group]
        work.append((group, [torch.cat(p, dim=1) for p in zip(*parts, strict=True)]))
    return work


def _measure_other(
    runner, jobs, stages, folds, slugs, write, *, gram_bytes, randomise, echo
) -> None:
    """Measure every job against one other model, and then against its random copy.

    Args:
        runner: The other model.
        jobs: The jobs against that model.
        stages: The strengths and the tokens of the source models.
        folds: The documents of each fold.
        slugs: The pole slugs of each job, by the job's ``id``.
        write: Receives the rows of each complete pair.
        gram_bytes: The largest size of the Gram matrices that one pass keeps on the device.
        randomise: Makes the copy with random weights from a runner.
        echo: Where the progress lines go.
    """
    tokens = _tokens(runner, stages.texts)
    work = _groups(tokens, jobs, stages)
    width, results = runner.mlp_width(0), []
    for group, strengths in work:
        echo(f"{', '.join(j.source[0] for j in group)} -> {group[0].other_name}")
        results.append(fit_layers(runner, tokens, group, strengths, folds, neurons=True,
                                  gram_bytes=gram_bytes, echo=echo))  # fmt: skip
    control = randomise(runner)
    for (group, strengths), trained in zip(work, results, strict=True):
        echo(f"{', '.join(j.source[0] for j in group)} -> random {group[0].other_name}")
        copy = fit_layers(control, tokens, group, strengths, folds, neurons=False,
                          gram_bytes=gram_bytes, echo=echo)  # fmt: skip
        start = 0
        for job in group:
            base, active = _token_baseline(stages, job, folds)
            write(rows_of(job, slugs[id(job)], start, trained, copy, base, active, width))
            start += len(job.units)


def _tokens(runner, texts: Sequence[str]) -> list:
    """Tokenize every document as the sister search does.

    Args:
        runner: The model.
        texts: The corpus documents.

    Returns:
        The tokens of each document.
    """
    from openinterpretability.harness.readouts.sisters import tokenize

    return [tokenize(runner, text) for text in texts]


def _token_baseline(stages: _Stages, job: Job, folds) -> tuple[list[float], list[int]]:
    """Score the token baseline of one pair.

    Args:
        stages: The strengths and the tokens of the source models.
        job: The pair, with its shared positions.
        folds: The documents of each fold.

    Returns:
        Each pole's test r, and on how many test positions it is above 0.
    """
    source, ids, x = stages.models[job.source].tokens, {}, {}
    for fold in ("train", "test"):
        docs = sorted(folds[fold])
        ids[fold] = torch.tensor([source[d].ids[p] for d in docs for p in job.rows[d][0]])
        x[fold] = stages._sources(job, docs, job.units)
    return token_r(ids, x), (x["test"] > 0).sum(0).tolist()


def pairs_left(rows_path: Path, out: Path, verified: set[str]) -> dict:
    """Give the sister rows of each pair that ``out`` doesn't have.

    Args:
        rows_path: The sister rows.
        out: The output file, which can be missing.
        verified: The poles that stand VERIFIED now.

    Returns:
        ``{(source, other): rows}``, with the rows of VERIFIED poles only.
    """
    done = set()
    if out.exists():
        lines = [json.loads(line) for line in out.read_text().splitlines()]
        done = {(r["slug"].split("/")[0], r["other"]) for r in lines}
    todo = defaultdict(list)
    for rows in load_rows(rows_path).values():
        for row in rows:
            model = row.slug.split("/")[0]
            if row.slug in verified and (model, row.other) not in done:
                todo[(model.replace("--", "/", 1), row.other)].append(row)
    return dict(sorted(todo.items()))


@click.command()
@click.option("--device", default="cuda", show_default=True, help="cpu, mps or cuda.")
@click.option("--rows", "rows_path", type=click.Path(exists=True, path_type=Path), default=ROWS)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path),
              default=ROOT / "corpus.jsonl")  # fmt: skip
@click.option("--out", type=click.Path(path_type=Path), default=OUT, show_default=True)
@click.option("--only", multiple=True, help="Measure only this other model. Repeat for more.")
@click.option("--docs", type=click.IntRange(5), default=None, help="Read only the first N.")
def main(device, rows_path, corpus, out, only, docs):
    """Fit a direction in every other model to each VERIFIED pole.

    Args:
        device: The device of the models and the fits.
        rows_path: The sister rows.
        corpus: The corpus that the rows read.
        out: Where the rows go.
        only: The other models to measure, or all when empty.
        docs: Read only this many documents, or all when None.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.evidence import read_corpus

    texts = read_corpus(corpus)[0][:docs]
    todo = pairs_left(rows_path, out, verified_slugs(rows_path))
    todo = {pair: rows for pair, rows in todo.items() if not only or pair[1] in only}

    def write(rows: list[dict]) -> None:
        """Append the rows of one pair.

        Args:
            rows: The pair's rows.
        """
        with out.open("a") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)

    measure(todo, lambda name, rev: _load_runner(name, device, "float32", rev), texts, write,
            echo=lambda line: click.echo(line, err=True))  # fmt: skip
    if out.exists():
        out.write_text("".join(sorted(out.read_text().splitlines(keepends=True))))


def verified_slugs(rows_path: Path) -> set[str]:
    """Give the poles that stand VERIFIED now, for the models that have sister rows.

    Args:
        rows_path: The sister rows.

    Returns:
        The slugs.
    """
    from openinterpretability.builder.compiler import load_records
    from openinterpretability.core.errata import load_errata
    from openinterpretability.sisters_helpers import _verified_poles_by_model

    models = {slug.split("/")[0].replace("--", "/", 1) for slug in load_rows(rows_path)}
    wiki = ROOT / "wiki"
    by_model = _verified_poles_by_model(
        load_records(wiki / "experiments"), load_errata(wiki), models
    )
    return {slug for poles in by_model.values() for slug in poles}


if __name__ == "__main__":
    main()
