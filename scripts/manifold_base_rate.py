"""Measure how often the multi-dimensional feature check passes with no order to find (#8531).

The check (``openinterpretability/harness/manifold.py``) scores weekdays and months as a
circle, and number words as a line, over a pole and its 5 partners. Its null is 999 shuffled
orders. This script measures the rate of p < 0.05 on sets of poles and of words that hold no
order, or only a frequency trend:

* ``registry``: each unit with a stored check, with its stored partners, on the trained model.
* ``random``: poles drawn at random, scanned here on ``corpus.jsonl``.
* ``untrained``: poles drawn at random on fresh weights, with their own scan and partners.

Each family also gets :data:`SETS` control sets. A control set replaces each member by a word
of about the same corpus frequency, with the same number of tokens and the same case. So it
keeps the family's frequency trend and has no order. ``matched_p`` is the share of control
sets that score at least as high as the family on the same poles.

Run ``units`` for each model, then ``score``. ``units`` continues where it stopped::

    S=scripts/manifold_base_rate.py
    uv run python $S units EleutherAI/pythia-70m
    uv run python $S score EleutherAI/pythia-70m

``scripts/manifold_base_rate_stats.py`` gives the summary.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import click
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openinterpretability.core.manifold import MIN_ACTIVE, MIN_ROUNDNESS, SIGNIFICANT  # noqa: E402
from openinterpretability.core.schemas import ACTIVATION_THRESHOLD  # noqa: E402
from openinterpretability.harness.manifold import FAMILIES, axes, peak_vector, scaled  # noqa: E402
from openinterpretability.harness.specificity import CARRIERS  # noqa: E402
from scripts.manifold_base_rate_math import (  # noqa: E402
    Scores,
    matched_p,
    score_batch,
    without_frequency,
)

OUT = ROOT / "docs" / "analyses" / "manifold-base-rate.jsonl"
CACHE = ROOT / ".cache" / "manifold-base-rate"  # the units, which ``score`` reads
SEED = 8531
SETS = 199  # control sets for each family
NEAREST = 40  # words of the nearest frequency that a member's control is drawn from
MIN_COUNT = 5  # occurrences that a control word needs
RANDOM_POLES = 100  # random poles of the trained model
INIT_SEEDS = (0, 1, 2)
UNTRAINED_POLES = 40  # random poles for each seed of fresh weights
WINDOW = 1024  # tokens of a scan's window, as in the stored scans
SCORE_UNITS = 16  # poles whose control sets are scored at once
FREQUENCY = ("NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa",
             "data/train-00000-of-00001-4746b8785c874cc7.parquet")  # fmt: skip
# Words with an order of their own, which no control set may hold.
ORDERED = frozenset((
    "zero", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
    "ninety", "hundred", "thousand", "million", "billion", "trillion", "dozen", "first",
    "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "once", "twice", "half", "single", "double", "triple", "spring",
    "summer", "autumn", "winter", "today", "tomorrow", "yesterday", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "tues",
    "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
))  # fmt: skip


def word_counts(texts: Iterable[str]) -> Counter:
    """Count the words of ``texts``, with their case.

    Args:
        texts: The documents.

    Returns:
        The count of each run of ASCII letters.

    >>> word_counts(["One day, one way."])["one"]
    1
    """
    counts: Counter = Counter()
    for text in texts:
        counts.update(re.findall(r"[A-Za-z]+", text))
    return counts


def candidates(word: str, counts: Counter, length) -> list[str]:
    """List the control words of one member, nearest frequency first.

    Args:
        word: The family's member.
        counts: The corpus count of each word.
        length: Gives a word's number of tokens inside a sentence.

    Returns:
        The :data:`NEAREST` words with the member's case and number of tokens.

    >>> found = candidates("two", Counter(two=50, cat=49, Dog=50, first=50, sun=9), len)
    >>> found
    ['cat']
    """
    members = {w.lower() for _, words in FAMILIES.values() for w in words}
    target, tokens = math.log(max(counts[word], 1)), length(word)
    near = sorted(
        (abs(math.log(c) - target), w)
        for w, c in counts.items()
        if c >= MIN_COUNT and len(w) > 2 and w.istitle() == word.istitle()
        and (w.istitle() or w.islower()) and w.lower() not in members | ORDERED
    )  # fmt: skip
    found: list[str] = []
    for _, w in near:
        if len(found) == NEAREST:
            break
        if length(w) == tokens:
            found.append(w)
    return found


def control_sets(words: Sequence[str], counts: Counter, length, seed: int) -> list[list[str]]:
    """Draw :data:`SETS` control sets for one family, with no word twice in a set.

    Args:
        words: The family's members, in order.
        counts: The corpus count of each word.
        length: Gives a word's number of tokens inside a sentence.
        seed: The seed of the draw.

    Returns:
        The control sets, each in the order of the members that its words replace.
    """
    rng = random.Random(seed)
    pools = [candidates(w, counts, length) for w in words]
    sets = []
    for _ in range(SETS):
        chosen: list[str] = []
        for pool in pools:
            chosen.append(rng.choice([w for w in pool if w not in chosen]))
        sets.append(chosen)
    return sets


def _frequency_counts() -> Counter:
    """Count the words of the pinned frequency corpus."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, revision, name = FREQUENCY
    path = hf_hub_download(repo, name, repo_type="dataset", revision=revision)
    return word_counts(pq.read_table(path, columns=["text"])["text"].to_pylist())


def word_table(runner, words: Sequence[str]) -> dict[int, torch.Tensor]:
    """Read every pole of every layer on each word, as ``word_vector`` reads a few poles.

    Args:
        runner: The model.
        words: The words.

    Returns:
        For each layer, strengths ``[words, 2 * width]``: positive poles, then negative ones.
    """
    layers = list(range(runner.n_layers))
    table = {la: torch.zeros(len(words), 2 * runner.mlp_width(la)) for la in layers}
    for i, word in enumerate(words):
        for carrier in CARRIERS:
            before, after = carrier.split("{}")
            text, start = f"{before}{word}{after}", len(before)
            offsets = runner.tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
            held = [t for t, (a, b) in enumerate(offsets) if a < start + len(word) and b > start]
            acts = runner.layer_activations(text, layers)
            for la in layers:
                x = acts[la][0][held].float()
                both = torch.cat([x.clamp(min=0), (-x).clamp(min=0)], dim=1)
                table[la][i] += (both.max(dim=0).values / len(CARRIERS)).cpu()
    return table


def columns(poles: Sequence[Sequence], width: int) -> list[int]:
    """Give each pole's column in :func:`word_table`.

    Args:
        poles: ``(neuron, sign)`` pairs.
        width: The layer's MLP width.

    Returns:
        The columns.

    >>> columns([(3, "positive"), (3, "negative")], 10)
    [3, 13]
    """
    return [n + (width if sign == "negative" else 0) for n, sign in poles]


def unit_row(group: str, seed, layer: int, poles, scales: torch.Tensor, peak: float, **more):
    """Make the cached row of one unit: its poles, their scales and its threshold.

    Args:
        group: ``registry``, ``random`` or ``untrained``.
        seed: The seed of fresh weights, or None.
        layer: The layer.
        poles: The check's axes, the audited pole first.
        scales: Each pole's peak over the top examples.
        peak: The audited pole's maximum activation.
        more: Other fields to keep.

    Returns:
        The row.
    """
    return {"set": group, "seed": seed, "layer": layer,
            "poles": [[p.neuron_idx, p.pole] for p in poles], "scales": scales.tolist(),
            "threshold": ACTIVATION_THRESHOLD * peak, **more}  # fmt: skip


def _scales(runner, layer: int, poles, examples, skip_first: bool) -> torch.Tensor:
    """Give each pole's peak over every token of the top examples, as the check does.

    Args:
        runner: The model.
        layer: The layer.
        poles: The check's axes.
        examples: The top examples.
        skip_first: Leave the first token out.
    """
    peaks = [peak_vector(runner, layer, poles, e, skip_first)[1] for e in examples]
    return torch.stack(peaks).max(dim=0).values


def registry_rows(runner, model: str, done: set) -> Iterable[dict]:
    """Yield a row for the newest stored check of each unit of ``model``.

    Args:
        runner: The model.
        model: Its name.
        done: The keys of the rows that are there already.

    Yields:
        The rows.
    """
    from openinterpretability.core.schemas import AuditRecord

    folder = ROOT / "wiki" / "experiments" / model.replace("/", "--")
    for unit in sorted(folder.glob("L*/N*-*")):
        slug = f"{unit.parent.name}/{unit.name}"
        if ("registry", None, slug) in done:
            continue
        for path in sorted(unit.glob("*.json"), reverse=True):
            sub = AuditRecord.model_validate_json(path.read_text(encoding="utf-8")).submission
            if sub.manifold is None or not sub.top_examples:
                continue
            layer, poles = sub.identifier.layer, sub.manifold.poles
            scales = _scales(runner, layer, poles, sub.top_examples, bool(sub.first_token_floor))
            peak = max(e.max_activation for e in sub.top_examples)
            stored = {f.family: [f.score, f.p_value] for f in sub.manifold.families}
            yield unit_row("registry", None, layer, poles, scales, peak, unit=slug, stored=stored)
            break


def random_rows(runner, texts, group: str, seed, n: int, done: set) -> Iterable[dict]:
    """Scan ``n`` random poles and yield a row for each that has partners.

    Args:
        runner: The model.
        texts: The corpus documents.
        group: ``random`` or ``untrained``.
        seed: The seed of fresh weights, or None.
        n: How many poles to draw.
        done: The keys of the rows that are there already.

    Yields:
        The rows. A pole that never fires, or has no partner, gives a row with no poles.
    """
    from openinterpretability.harness.scan import scan_neuron

    rng = random.Random(f"{SEED}-{group}-{seed}")
    for _ in range(n):
        layer = rng.randrange(runner.n_layers)
        neuron = rng.randrange(runner.mlp_width(layer))
        pole = rng.choice(("positive", "negative"))
        slug = f"L{layer}/N{neuron}-{pole}"
        if (group, seed, slug) in done:
            continue
        scan = scan_neuron(runner, texts, layer, neuron, pole, window_tokens=WINDOW)
        if not scan.correlated:  # read_manifold gives no check here either
            yield unit_row(group, seed, layer, [], torch.tensor([]), 0.0, unit=slug)
            continue
        poles = axes(neuron, pole, scan.correlated)
        scales = _scales(runner, layer, poles, scan.examples, scan.first_token_floor)
        peak = max(e.max_activation for e in scan.examples)
        yield unit_row(group, seed, layer, poles, scales, peak, unit=slug)


def _cache(model: str) -> Path:
    """Give the file of ``model``'s unit rows.

    Args:
        model: The model's name.
    """
    return CACHE / f"{model.replace('/', '--')}.jsonl"


def _read(path: Path) -> list[dict]:
    """Read a JSONL file, or nothing when there is none.

    Args:
        path: The file.
    """
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _fresh(model: str, tokenizer, seed: int):
    """Give ``model`` with fresh weights on the GPU.

    Args:
        model: The model's name.
        tokenizer: Its tokenizer.
        seed: The seed of the weights.
    """
    from openinterpretability.cli import _resolve_revision
    from openinterpretability.harness.random_init import random_init_runner

    return random_init_runner(model, tokenizer, seed, "cuda", _resolve_revision(model, None))


def family_block(table: torch.Tensor, places: dict, rows: list[dict], cols, family: str,
                 sets: list[list[str]], log_f: dict, device: str) -> list[dict]:  # fmt: skip
    """Score one family and its control sets for a few units of one layer.

    Args:
        table: The layer's :func:`word_table`.
        places: Each word's row in it.
        rows: The units.
        cols: Each unit's columns.
        family: The family.
        sets: Its control sets.
        log_f: Each word's log frequency.
        device: Where the orders are scored.

    Returns:
        One dict per unit.
    """
    shape, words = FAMILIES[family]
    groups = [list(words), *sets]
    index = torch.tensor([[places[w] for w in g] for g in groups])
    raw = torch.stack([table[index][:, :, c] for c in cols])  # [units, 1 + sets, members, poles]
    scales = torch.tensor([r["scales"] for r in rows])[:, None, None, :]
    x = scaled(raw, scales)
    found = _shaped(score_batch(shape, x.flatten(0, 1), device), len(rows))
    frequency = torch.tensor([log_f[w] for w in words])
    left = score_batch(shape, without_frequency(x[:, 0], frequency), device)
    threshold = torch.tensor([r["threshold"] for r in rows])[:, None, None]
    active = (raw[:, :, :, 0] >= threshold).sum(2)
    passed = found.p_value < SIGNIFICANT
    shown = passed & (active >= MIN_ACTIVE)
    if shape == "circle":
        shown &= found.roundness >= MIN_ROUNDNESS
    matched = matched_p(found.score[:, 0], found.score[:, 1:])
    return [{
        "score": round(float(found.score[i, 0]), 4), "p": round(float(found.p_value[i, 0]), 4),
        "matched_p": round(float(matched[i]), 4), "residual_p": round(float(left.p_value[i]), 4),
        "active": int(active[i, 0]), "noise": bool(found.noise[i, 0]),
        "shown": bool(shown[i, 0]), "control_passes": int(passed[i, 1:].sum()),
        "control_shown": int(shown[i, 1:].sum()),
    } for i in range(len(rows))]  # fmt: skip


def _shaped(found: Scores, units: int) -> Scores:
    """Give scores of flattened sets their ``[units, sets]`` shape back.

    Args:
        found: The flat scores.
        units: The number of units.
    """
    return Scores(*(getattr(found, f).reshape(units, -1) for f in Scores.__dataclass_fields__))


def arc_block(table, places, rows, cols, device: str) -> list[dict]:
    """Score the number words as a circle: ordered words that are not cyclic.

    Args:
        table: The layer's :func:`word_table`.
        places: Each word's row in it.
        rows: The units.
        cols: Each unit's columns.
        device: Where the orders are scored.

    Returns:
        For each unit, the score and p-value of the first 7 and of all 12 numbers.
    """
    numbers = FAMILIES["numbers"][1]
    scales = torch.tensor([r["scales"] for r in rows])[:, None, :]
    out: list[dict] = [{} for _ in rows]
    for family in ("weekdays", "months"):
        n = len(FAMILIES[family][1])
        index = torch.tensor([places[w] for w in numbers[:n]])
        raw = torch.stack([table[index][:, c] for c in cols])
        found = score_batch("circle", scaled(raw, scales), device)
        for i, part in enumerate(out):
            part[family] = [round(float(found.score[i]), 4), round(float(found.p_value[i]), 4)]
    return out


def score_units(runner, rows: list[dict], sets: dict, log_f: dict, device: str) -> Iterable[dict]:
    """Yield the result row of each unit of one model and one set of weights.

    Args:
        runner: The model.
        rows: The units, from ``units``.
        sets: Each family's control sets.
        log_f: Each word's log frequency.
        device: Where the orders are scored.

    Yields:
        The result rows, layer by layer.
    """
    words = sorted({w for _, ws in FAMILIES.values() for w in ws}
                   | {w for groups in sets.values() for g in groups for w in g})  # fmt: skip
    places = {w: i for i, w in enumerate(words)}
    table = word_table(runner, words)
    layers = defaultdict(list)
    for row in rows:  # units with fewer partners can't share a batch with the others
        layers[row["layer"], len(row["poles"])].append(row)
    for (layer, _), members in sorted(layers.items()):
        for start in range(0, len(members), SCORE_UNITS):
            part = members[start : start + SCORE_UNITS]
            cols = [columns(r["poles"], runner.mlp_width(layer)) for r in part]
            found = {f: family_block(table[layer], places, part, cols, f, sets[f], log_f, device)
                     for f in FAMILIES}  # fmt: skip
            arcs = arc_block(table[layer], places, part, cols, device)
            for i, r in enumerate(part):
                yield {"set": r["set"], "seed": r["seed"], "unit": r["unit"],
                       "families": {f: found[f][i] for f in FAMILIES}, "arc": arcs[i],
                       "stored": r.get("stored")}  # fmt: skip


@click.group()
def main() -> None:
    """Measure the base rate of the multi-dimensional feature check."""


@main.command()
@click.argument("model")
@click.option("--only", multiple=True, type=click.Choice(["registry", "random", "untrained"]))
def units(model: str, only: tuple[str, ...]) -> None:
    """Write the poles, scales and threshold of each unit of MODEL to the cache.

    Args:
        model: The model's name.
        only: The sets to write, or all when empty.
    """
    from transformers import AutoTokenizer

    from openinterpretability.cli import _load_runner
    from openinterpretability.evidence import read_corpus

    wanted = only or ("registry", "random", "untrained")
    path = _cache(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["set"], r["seed"], r["unit"]) for r in _read(path)}
    texts = read_corpus(ROOT / "corpus.jsonl")[0]

    def keep(rows: Iterable[dict]) -> None:
        """Append each row as soon as it is there.

        Args:
            rows: The rows.
        """
        with path.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
                f.flush()

    if {"registry", "random"} & set(wanted):
        runner = _load_runner(model, "cuda", "float32")
        if "registry" in wanted:
            keep(registry_rows(runner, model, done))
        if "random" in wanted:
            keep(random_rows(runner, texts, "random", None, RANDOM_POLES, done))
        del runner
        torch.cuda.empty_cache()
    if "untrained" in wanted:
        tokenizer = AutoTokenizer.from_pretrained(model)
        for seed in INIT_SEEDS:
            runner = _fresh(model, tokenizer, seed)
            keep(random_rows(runner, texts, "untrained", seed, UNTRAINED_POLES, done))


@main.command()
@click.argument("model")
@click.option("--out", type=click.Path(path_type=Path), default=OUT, show_default=True)
def score(model: str, out: Path) -> None:
    """Score MODEL's units and their control sets, and replace its rows in the output.

    Args:
        model: The model's name.
        out: The result rows of every model.
    """
    from openinterpretability.cli import _load_runner

    counts = _frequency_counts()
    rows = [r for r in _read(_cache(model)) if r["poles"]]
    runner = _load_runner(model, "cuda", "float32")
    tokenizer = runner.tokenizer

    def length(word: str) -> int:
        """Count the tokens of ``word`` after a space.

        Args:
            word: The word.
        """
        return len(tokenizer(f" {word}", add_special_tokens=False)["input_ids"])

    sets = {f: control_sets(words, counts, length, SEED) for f, (_, words) in FAMILIES.items()}
    used = {w for groups in sets.values() for g in groups for w in g}
    used |= {w for _, words in FAMILIES.values() for w in words}
    log_f = {w: math.log(max(counts[w], 1)) for w in used}
    found = []
    for seed in (None, *INIT_SEEDS):
        mine = [r for r in rows if r["seed"] == seed]
        if not mine:
            continue
        if seed is not None:
            runner = None
            torch.cuda.empty_cache()
            runner = _fresh(model, tokenizer, seed)
        found += [{"model": model, **r} for r in score_units(runner, mine, sets, log_f, "cuda")]
        click.echo(f"{model} seed {seed}: {len(mine)} units", err=True)
    kept = [r for r in _read(out) if r["model"] != model]
    lines = sorted(json.dumps(r) for r in kept + found)
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


if __name__ == "__main__":
    main()
