"""Draw the codebook's samples of explanations, stratified and blind to the verdicts (#3573).

Two disjoint samples: one to make the codes from (induction), and one on which independent
coders apply them (reliability). Each stratum is a model, a third of its layers and a
verdict. The strata take turns, so a small stratum gives what it has and a large one doesn't
crowd the others out. A text that appears twice is drawn once.

The coders' file holds each explanation's ID and text only, so the coders can't see the
verdicts. The key file holds the strata, for the analysis.

Run:

    uv run python scripts/codebook_sample.py --out docs/codebook/samples
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEED = 3573
BANDS = ("early", "middle", "late")


def band(layer: int, num_layers: int) -> str:
    """The third of the model's layers that ``layer`` is in.

    Args:
        layer: The unit's layer, from 0.
        num_layers: The model's layer count.

    Returns:
        ``early``, ``middle`` or ``late``.

    Examples:
        >>> [band(i, 6) for i in range(6)]
        ['early', 'early', 'middle', 'middle', 'late', 'late']
    """
    return BANDS[min(len(BANDS) - 1, layer * len(BANDS) // max(num_layers, 1))]


def items(records, errata) -> list[dict]:
    """One item per record with an explanation, with its stratum, errata applied.

    Args:
        records: The registry's records.
        errata: Its errata. A record that an erratum sets aside is left out.

    Returns:
        The items: ``id``, ``text`` and the stratum's ``model``, ``band`` and ``verdict``.
    """
    from openinterpretability.core.errata import corrected, record_ref

    out = []
    for raw in records:
        record, aside = corrected(raw, errata)
        text = (record.submission.natural_language_explanation or "").strip()
        if aside or not text:
            continue
        ident = record.submission.identifier
        num_layers = record.submission.model_num_layers or ident.layer + 1
        out.append({
            "id": record_ref(record),
            "text": text,
            "model": ident.model_name,
            "band": band(ident.layer, num_layers),
            "verdict": record.verdict.status,
        })  # fmt: skip
    return out


def draw(pool: list[dict], sizes: tuple[int, ...], seed: int = SEED) -> list[list[dict]]:
    """Disjoint samples of the given sizes, the strata taking turns, one text drawn once.

    Args:
        pool: The items, as :func:`items` gives them.
        sizes: Each sample's size, in order.
        seed: The shuffle's seed.

    Returns:
        One list of items per size. A sample is short only if the pool runs out.

    Examples:
        >>> pool = [{"id": f"r{i}", "text": f"t{i % 5}", "model": "m", "band": "early",
        ...          "verdict": "VERIFIED" if i % 2 else "REJECTED"} for i in range(10)]
        >>> first, second = draw(pool, (2, 2))
        >>> sorted(x["verdict"] for x in first)  # one from each stratum
        ['REJECTED', 'VERIFIED']
        >>> len({x["text"] for x in first + second})  # four distinct texts
        4
    """
    rng = random.Random(seed)
    strata = defaultdict(list)
    for item in pool:
        strata[(item["model"], item["band"], item["verdict"])].append(item)
    queues = [strata[key] for key in sorted(strata)]
    for queue in queues:
        rng.shuffle(queue)
    seen, samples = set(), []
    for size in sizes:
        sample: list[dict] = []
        while len(sample) < size and any(queues):
            for queue in queues:
                while queue and queue[-1]["text"] in seen:
                    queue.pop()  # a text drawn already
                if queue and len(sample) < size:
                    item = queue.pop()
                    seen.add(item["text"])
                    sample.append(item)
        samples.append(sample)
    return samples


def write(sample: list[dict], out: Path, name: str) -> None:
    """Write a sample's coders' file and its key file.

    Args:
        sample: The items.
        out: The folder.
        name: The sample's name, such as ``induction``.

    Examples:
        >>> out = getfixture("tmp_path")
        >>> write([{"id": "r1", "text": "t", "model": "m", "band": "early",
        ...         "verdict": "VERIFIED"}], out, "s")
        >>> (out / "s.jsonl").read_text()
        '{"id": "r1", "text": "t"}\\n'
        >>> json.loads((out / "s.key.jsonl").read_text())["verdict"]
        'VERIFIED'
    """
    out.mkdir(parents=True, exist_ok=True)
    blind = [{"id": x["id"], "text": x["text"]} for x in sample]
    (out / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in blind))
    keys = [{k: x[k] for k in ("id", "model", "band", "verdict")} for x in sample]
    (out / f"{name}.key.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keys))


@click.command()
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--induction", default=200, show_default=True, help="The induction sample's size.")
@click.option(
    "--reliability", default=100, show_default=True, help="The reliability sample's size."
)
def main(wiki_dir: Path, out: Path, induction: int, reliability: int) -> None:
    """Write the induction and reliability samples, and their keys, to OUT.

    Args:
        wiki_dir: The registry.
        out: The folder to write.
        induction: The induction sample's size.
        reliability: The reliability sample's size.
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.core.errata import load_errata

    pool = items(load_archive(wiki_dir), load_errata(wiki_dir))
    for name, sample in zip(
        ("induction", "reliability"), draw(pool, (induction, reliability)), strict=True
    ):
        write(sample, out, name)
        click.echo(f"{name}: {len(sample)} explanations")


if __name__ == "__main__":
    main()
