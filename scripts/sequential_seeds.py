"""How much of the sequential-tuning result is noise, and does any update cost as much (#6367)?

``scripts/sequential_tuning.py`` fine-tuned Qwen2.5-0.5B and its instruct model through three
narrow tasks, with one seed, one order and no control. This script runs the same stages
again, as *cells*. A cell is one arm, one starting model and one seed (:data:`CELLS`):

- ``start``: the model before any fine-tune, read once.
- ``forward``: SST-2, XSum, then GSM8K. Then two recoveries, each a half stage from the same
  final weights. One trains on SST-2 pairs that the first stage did not draw, and the other
  on plain text.
- ``reverse``: GSM8K, XSum, then SST-2.
- ``text``: one stage of plain pile-10k text, with no instruction format.
- ``bare``: one stage of SST-2's sentences and labels, with no instruction template.

The seed sets the draw of the training pairs and their order. The held-out pairs stay the
same. Every cell reads the poles of the paper's own run, by slug. Each cell writes its rows
to ``--cells`` when it is done, and a later run skips it. The script writes no record and saves
no weights. ``scripts/sequential_seeds_report.py`` joins the cells and compares them.

    uv run python scripts/sequential_seeds.py --device cuda --cells /tmp/cells
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sequential_tuning as seq  # noqa: E402

from openinterpretability.harness.hooks import pole_strength  # noqa: E402
from openinterpretability.interference.keep import sample_windows, verified_records  # noqa: E402
from openinterpretability.interference.tuning import (  # noqa: E402
    ARC,
    TASKS,
    Task,
    load_rows,
    sample,
)

PAPER = Path("papers/sequential-tuning")
TEXT = Task("text", "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa",
            "data/train-00000-of-00001-4746b8785c874cc7.parquet", "", ("text",), "")  # fmt: skip
# corpus.jsonl, which gives the keep test's sample, is pile-10k's first 500 documents. The
# text stage draws from the documents after them.
SCANNED = 500
TEXT_CHARS = 1_000  # a document is cut to this many characters, about 250 tokens
RECOVERY = 1_000  # training pairs of a recovery: half a stage
PASS_ROWS = 2_048  # vocabulary tokens in one pass, so that every layer's activations fit


@dataclass(frozen=True)
class Cell:
    """One run: an arm, the model it starts from, and a seed."""

    arm: str
    model: str
    seed: int

    @property
    def name(self) -> str:
        """The cell's name in its file and its rows.

        Examples:
            >>> Cell("forward", "base", 1).name
            'forward-base-1'
        """
        return f"{self.arm}-{self.model}-{self.seed}"


STAGES = {
    "start": (),
    "forward": ("sst2", "xsum", "gsm8k"),
    "reverse": ("gsm8k", "xsum", "sst2"),
    "text": ("text",),
    "bare": ("bare",),
}
# The arms that need the least time to answer the issue's first two questions come first.
CELLS = (
    Cell("start", "base", 0), Cell("start", "instruct", 0),
    Cell("forward", "base", 0), Cell("text", "base", 0), Cell("forward", "base", 1),
    Cell("text", "base", 1), Cell("forward", "base", 2), Cell("text", "base", 2),
    Cell("forward", "instruct", 0), Cell("text", "instruct", 0), Cell("forward", "instruct", 1),
    Cell("forward", "instruct", 2),
    Cell("bare", "base", 0), Cell("bare", "base", 1), Cell("bare", "base", 2),
    Cell("reverse", "base", 0), Cell("reverse", "instruct", 0), Cell("reverse", "base", 1),
    Cell("reverse", "base", 2),
)  # fmt: skip


def text_pairs(rows: list[dict], count: int, seed: int) -> dict[str, list[tuple[str, str]]]:
    """The ``train`` and ``heldout`` pairs of the plain-text stage.

    Each pair has an empty prompt, so every token of the text but its first is trained on.

    Args:
        rows: pile-10k's rows, in order.
        count: The training texts.
        seed: The seed of the draw of the training texts.

    Returns:
        The pairs. No text is in both lists, and none is in the keep test's sample.
    """
    pool = [r["text"].strip()[:TEXT_CHARS] for r in rows[SCANNED:] if r["text"].strip()]
    heldout, train = pool[: seq.HELDOUT], pool[seq.HELDOUT :]
    return {"train": [("", t) for t in sample(train, count, seed)],
            "heldout": [("", t) for t in heldout]}  # fmt: skip


def bare_pairs(rows: list[dict]) -> list[tuple[str, str]]:
    """SST-2's pairs with no instruction template: the sentence, then its label.

    Args:
        rows: SST-2 rows.

    Examples:
        >>> bare_pairs([{"sentence": " a fine film ", "label": 1}])
        [('a fine film', ' positive')]
    """
    return [(r["sentence"].strip(), " positive" if r["label"] == 1 else " negative") for r in rows]


def cell_data(count: int, seed: int) -> dict[str, dict]:
    """Each stage's ``train`` and ``heldout`` pairs for one seed, and the recoveries' pairs.

    Args:
        count: The training pairs of each stage.
        seed: The seed of the draws.

    Returns:
        :func:`sequential_tuning.task_data`, with ``text``, ``bare`` and the recoveries
        ``again`` (SST-2 pairs that the first stage did not draw) and ``again_text``.
    """
    data = seq.task_data(count, seed)
    sst2, half = TASKS[0], min(RECOVERY, count // 2)
    rows, held = load_rows(sst2, "train"), load_rows(sst2, "heldout")
    drawn = sample(rows, count, seed)
    used = {r["sentence"] for r in drawn}
    fresh = sample([r for r in rows if r["sentence"] not in used], half, seed)
    text = text_pairs(load_rows(TEXT, "train"), count, seed)
    data["text"] = text
    data["bare"] = {"train": bare_pairs(drawn),
                    "heldout": bare_pairs(sample(held, seq.HELDOUT, seq.SEED))}  # fmt: skip
    data["again"] = {"train": [seq.pair(sst2, r) for r in fresh],
                     "heldout": data["sst2"]["heldout"]}  # fmt: skip
    data["again_text"] = {"train": text["train"][:half], "heldout": text["heldout"]}
    return data


class MemoRunner:
    """A runner that reads every tracked neuron of an input in one pass, and keeps them.

    The keep test reads one neuron at a time. A record from before protocol 0.8 makes it
    read the whole vocabulary for that one neuron. With this in place of the runner, the
    keep test runs unchanged, and each input passes through the model once for all the
    poles. Make a new one after each change of the weights.
    """

    def __init__(self, runner, layers: dict[int, list]) -> None:
        """Track the poles of ``layers``.

        Args:
            runner: The model's ``NeuronHookRunner``.
            layers: The poles of each layer, from :func:`sequential_tuning.by_layer`.
        """
        self._runner = runner
        self._columns = {layer: sorted({i.neuron_idx for i in idents})
                         for layer, idents in layers.items()}  # fmt: skip
        self._seen: dict = {}

    def __getattr__(self, name: str):
        """Every other attribute is the runner's own.

        Args:
            name: The attribute's name.
        """
        return getattr(self._runner, name)

    def _read(self, inputs) -> dict[int, torch.Tensor]:
        """``{layer: activations}`` of the tracked neurons on ``inputs``, on the CPU.

        Args:
            inputs: A text, or a mapping or tensor of token ids.
        """
        if isinstance(inputs, str):
            key, parts = inputs, [inputs]
        else:
            ids = inputs if isinstance(inputs, torch.Tensor) else inputs["input_ids"]
            key = (tuple(ids.shape), ids.cpu().numpy().tobytes())
            parts = list(ids.split(PASS_ROWS))
        if key not in self._seen:
            read: dict[int, list] = {layer: [] for layer in self._columns}
            for part in parts:
                acts = self._runner.layer_activations(part, list(self._columns))
                for layer, neurons in self._columns.items():
                    read[layer].append(acts[layer][..., neurons].float().cpu())
            self._seen[key] = {layer: torch.cat(got) for layer, got in read.items()}
        return self._seen[key]

    def neuron_activations(self, inputs, layer: int, neuron_idx: int, pole=None) -> torch.Tensor:
        """``NeuronHookRunner.neuron_activations`` for a tracked neuron.

        Args:
            inputs: A text, or a mapping or tensor of token ids with no padding.
            layer: The layer.
            neuron_idx: The neuron, one of the tracked ones.
            pole: The pole whose strength to give, or None for the raw activation.
        """
        act = self._read(inputs)[layer][..., self._columns[layer].index(neuron_idx)]
        return act if pole is None else pole_strength(act, pole)


def weights(model) -> dict[str, torch.Tensor]:
    """A float32 copy of each of ``model``'s parameters on the CPU.

    Args:
        model: The model.
    """
    return {n: p.detach().to("cpu", torch.float32, copy=True) for n, p in model.named_parameters()}


def restore(model, saved: dict[str, torch.Tensor]) -> None:
    """Copy ``saved`` back into ``model``'s parameters.

    Args:
        model: The model, changed in place.
        saved: The weights, from :func:`weights`.
    """
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(saved[name])


def weight_change(model, start: dict[str, torch.Tensor]) -> float:
    """The norm of ``model``'s change from ``start``, over the norm of ``start``.

    Args:
        model: The model now.
        start: Its weights before the cell's first stage, from :func:`weights`.
    """
    moved = total = 0.0
    for name, p in model.named_parameters():
        before = start[name]
        moved += float((p.detach().to("cpu", torch.float32) - before).double().square().sum())
        total += float(before.double().square().sum())
    return round((moved / total) ** 0.5, 6)


def compact(cell: Cell, stage: int, task: str | None, row: dict, poles: list[dict]) -> dict:
    """One stage's row, with its poles' readings as lists in the order of the slugs.

    Args:
        cell: The cell.
        stage: 0 before any fine-tune, else the number of the stage in the cell.
        task: The stage's data, or None at stage 0.
        row: The stage's other measures.
        poles: The stage's rows from :func:`sequential_tuning.pole_rows`.

    Returns:
        The row. ``keeps`` holds one ``1`` or ``0`` for each pole.
    """
    rs = sorted(p["pearson"] for p in poles if p["pearson"] is not None)
    return {"table": "run", "arm": cell.arm, "model": cell.model, "seed": cell.seed,
            "stage": stage, "task": task, **row,
            "median_pearson": rs[len(rs) // 2] if rs else None,
            "keeps": "".join("1" if p["keeps"] else "0" for p in poles),
            "specificity": [round(p["specificity"], 3) for p in poles],
            "sensitivity": [round(p["sensitivity"], 3) for p in poles]}  # fmt: skip


def stage_plan(cell: Cell) -> Iterator[tuple[int, str, bool]]:
    """``(stage, data, from_saved)`` for each stage that ``cell`` trains.

    ``from_saved`` marks a recovery. It starts from the weights after the last plain stage.

    Args:
        cell: The cell.

    Examples:
        >>> list(stage_plan(Cell("text", "base", 0)))
        [(1, 'text', False)]
        >>> list(stage_plan(Cell("forward", "base", 0)))[-2:]
        [(4, 'again', True), (4, 'again_text', True)]
    """
    tasks = STAGES[cell.arm]
    for stage, task in enumerate(tasks, 1):
        yield stage, task, False
    if cell.arm == "forward":
        for task in ("again", "again_text"):
            yield len(tasks) + 1, task, True


def run_cell(cell: Cell, runner, run: dict) -> list[dict]:
    """Train and measure every stage of ``cell`` on ``runner``.

    Args:
        cell: The cell.
        runner: The starting model, changed in place.
        run: The fixed inputs of :func:`sequential_tuning.stage_rows`, with the cell's data.

    Returns:
        One row for each trained stage, or the stage 0 row of a ``start`` cell.
    """
    device, started = run["device"], run["started"]

    def measured(stage: int, task: str | None, extra: dict) -> dict:
        """The row of the model as it is now.

        Args:
            stage: The stage's number in the cell.
            task: The stage's data, or None at stage 0.
            extra: The stage's training measures.
        """
        tasks = {t.name: run["data"][t.name] for t in TASKS}
        row = {**extra, **seq.measure_stage(runner, tasks, run["arc"], device)}
        now = seq.columns(runner, run["batches"], run["layers"])
        memo = MemoRunner(runner, run["layers"])
        poles = seq.pole_rows(memo, run["records"], run["base"], now, cell.name, stage, started)
        done = compact(cell, stage, task, row, poles)
        seq.progress(f"{cell.name} stage {stage} {task}: {done['keeps'].count('1')} keep, "
                     f"ARC {row['arc_accuracy']}, change {extra['weight_change']}",
                     started)  # fmt: skip
        return done

    if cell.arm == "start":
        return [measured(0, None, {"weight_change": 0.0})]
    start, saved, rows = weights(runner.model), None, []
    for stage, task, from_saved in stage_plan(cell):
        if from_saved:
            saved = saved or weights(runner.model)
            restore(runner.model, saved)
        got = seq.tune(runner, run["data"][task], f"{cell.name} stage {stage} {task}",
                       1_000 * cell.seed + stage, device, started)  # fmt: skip
        got["weight_change"] = weight_change(runner.model, start)
        rows.append(measured(stage, task, got))
    return rows


def paper_slugs(results: Path) -> list[str]:
    """The slug of every pole that the paper's own run read, in its order.

    Args:
        results: The paper's ``results.jsonl``.
    """
    rows = map(json.loads, results.read_text().splitlines())
    return [r["slug"] for r in rows
            if r["table"] == "pole" and (r["arm"], r["stage"]) == ("base", 0)]  # fmt: skip


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` to ``path`` as JSON Lines, in one step.

    A stop in the middle leaves no half file, so a later run does not skip the cell.

    Args:
        path: The file.
        rows: The rows.
    """
    part = path.with_suffix(".part")
    part.write_text("".join(json.dumps(r) + "\n" for r in rows))
    part.rename(path)


def run_cells(cells: Path, device: str, wiki_dir: Path, corpus: str, count: int,
              limit: int | None, arc_limit: int | None,
              names: tuple[str, ...]) -> None:  # fmt: skip
    """Run each cell that has no file in ``cells`` yet, and write its rows there.

    Args:
        cells: The folder of the cells' files.
        device: The device of the models.
        wiki_dir: The registry's wiki.
        corpus: The corpus of the keep test's sample.
        count: The training pairs of each stage.
        limit: Read only this many poles, or every pole when None.
        arc_limit: Score only this many ARC items, or all of them when None.
        names: Run only these cells, or every cell when empty.
    """
    from openinterpretability.cli import _load_runner

    started = time.monotonic()
    cells.mkdir(parents=True, exist_ok=True)
    found = {r.submission.identifier.slug: r for r in verified_records(wiki_dir, seq.BASE)}
    slugs = paper_slugs(PAPER / "results.jsonl")
    records = [found[s] for s in slugs if s in found][:limit]
    seq.progress(f"{len(records)} of the paper's {len(slugs)} poles still stand", started)
    layers = seq.by_layer(records)
    base = _load_runner(seq.BASE, device, "float32", None)
    batches = sample_windows(base.tokenizer, corpus=corpus)
    run = {"arc": load_rows(ARC, "heldout")[:arc_limit], "device": device, "started": started,
           "records": records, "batches": batches, "layers": layers,
           "base": seq.columns(base, batches, layers)}  # fmt: skip
    del base
    seq._free(device)
    write_rows(cells / "poles.json", [{"table": "poles", "slugs": [
        r.submission.identifier.slug for r in records]}])  # fmt: skip
    for cell in CELLS:
        path = cells / f"{cell.name}.jsonl"
        if path.exists() or (names and cell.name not in names):
            continue
        name = seq.BASE if cell.model == "base" else f"{seq.BASE}-Instruct"
        runner = _load_runner(name, device, "float32", None)
        write_rows(path, run_cell(cell, runner, {**run, "data": cell_data(count, cell.seed)}))
        del runner
        seq._free(device)
        seq.progress(f"{cell.name}: written", started)


@click.command()
@click.option("--cells", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--device", default="cuda", show_default=True)
@click.option("--corpus", default="corpus.jsonl", show_default=True)
@click.option("--train", "count", default=seq.TRAIN, show_default=True, help="Pairs per stage.")
@click.option("--limit", type=int, default=None, help="Read only the first N poles.")
@click.option("--arc-limit", type=int, default=None, help="Score only the first N ARC items.")
@click.option("--only", "names", multiple=True, help="Run only this cell. Repeatable.")
def main(cells: Path, wiki_dir: Path, device: str, corpus: str, count: int,
         limit: int | None, arc_limit: int | None, names: tuple[str, ...]) -> None:  # fmt: skip
    """Run the cells that are not done yet.

    Args:
        cells: The folder of the cells' files.
        wiki_dir: The registry's wiki.
        device: The device of the models.
        corpus: The corpus of the keep test's sample.
        count: The training pairs of each stage.
        limit: Read only this many poles, or every pole when None.
        arc_limit: Score only this many ARC items, or all of them when None.
        names: Run only these cells, or every cell when empty.
    """
    run_cells(cells, device, wiki_dir, corpus, count, limit, arc_limit, names)


if __name__ == "__main__":
    main()
