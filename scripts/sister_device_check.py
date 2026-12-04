"""Search the stored sister rows of one model pair again, on one device (#8285).

Some stored sister rows don't reproduce on the CPU. ``docs/analyses/rotation-formula.md``
found this for a pair of Qwen and GPT-2. This script runs
:func:`~openinterpretability.harness.sisters.find_sisters` for the same poles. That is the
search that wrote those rows. It uses the rows' revisions, float32 and ``--device``. It
writes one JSON line per row, with the stored and the new values side by side::

    uv run python scripts/sister_device_check.py --source Qwen/Qwen2.5-0.5B \\
        --other openai-community/gpt2 --device cpu --out qwen05-gpt2-cpu.jsonl
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import click

from openinterpretability.core.legacy_names import LEGACY
from openinterpretability.harness import sisters as harness
from openinterpretability.sisters import SisterRow

# The text that seeds each rotation since #3699 (2026-11-14), and the text before it.
SEED_TEXT = "open-interpretability sisters"
LEGACY_SEED_TEXT = f"{LEGACY} sisters"  # the project's old name (core/legacy_names.py)
# The fields of a row that every row of one pair shares, and that a rerun keeps.
SHARED = {"other", "model_revision", "other_revision", "corpus", "corpus_sha256", "layers",
          "other_layers"}  # fmt: skip


def seed_with(text: str):
    """A rotation seed function like ``harness.sisters._seed``, with ``text`` as its prefix.

    Args:
        text: The prefix of the hashed string, such as :data:`LEGACY_SEED_TEXT`.

    Returns:
        A function of ``(model_name, layer)`` that returns the seed.
    """

    def seed(model_name: str, layer: int) -> int:
        """The seed of one layer's rotation.

        Args:
            model_name: The model whose layer is rotated.
            layer: The layer.

        Returns:
            The first 8 bytes of the string's SHA-256, as an integer.
        """
        digest = hashlib.sha256(f"{text} {model_name} {layer}".encode()).digest()
        return int.from_bytes(digest[:8])

    return seed


def units_of(rows: list[SisterRow]) -> list[tuple[int, int, str]]:
    """Each row's ``(layer, neuron, pole)``, from its slug.

    Args:
        rows: Sister rows of one model.

    Returns:
        One unit per row, in order.
    """
    out = []
    for row in rows:
        _, layer, unit = row.slug.split("/")
        neuron, pole = unit.split("-")
        out.append((int(layer[1:]), int(neuron[1:]), pole))
    return out


def compare(stored: SisterRow, new: SisterRow, device: str, seconds: float) -> dict:
    """One output line: the stored and the new reference, top match and sister call.

    Args:
        stored: The row in ``sister-neurons.jsonl``.
        new: The same pole, searched again.
        device: The device of the new search.
        seconds: How long the new search took.

    Returns:
        The line as a dict.
    """
    s_top, n_top = stored.matches[0], new.matches[0]
    return {
        "slug": stored.slug,
        "device": device,
        "seconds": round(seconds),
        "tokens": new.tokens,
        "stored_tokens": stored.tokens,
        "rotated": new.rotated,
        "stored_rotated": stored.rotated,
        "top": new.matches[0].slug(new.other),
        "stored_top": stored.matches[0].slug(stored.other),
        "top_pearson": n_top.pearson,
        "stored_top_pearson": s_top.pearson,
        "back": n_top.back_slug,
        "stored_back": s_top.back_slug,
        "sister": new.sister is not None,
        "stored_sister": stored.sister is not None,
    }


@click.command()
@click.option("--source", required=True, help="The model whose poles the rows hold.")
@click.option("--other", required=True, help="The model the rows match them in.")
@click.option("--device", required=True, help="cpu, mps or cuda.")
@click.option("--rows", "rows_path", type=click.Path(exists=True, path_type=Path),
              default=Path("docs/analyses/sister-neurons.jsonl"), show_default=True)  # fmt: skip
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), default="corpus.jsonl")
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--seed-text", default=SEED_TEXT, show_default=True,
              help="The rotation seed's prefix. 'legacy' gives the prefix that rows written "
              "before #3699 used.")  # fmt: skip
@click.option("--docs", type=click.IntRange(1), default=None,
              help="Read only the corpus's first N documents. The values then differ from the "
              "stored rows, so compare two devices' runs with each other.")  # fmt: skip
def main(source, other, device, rows_path, corpus, out, seed_text, docs):
    """Search the stored poles of one pair again on ``device``, and write the comparison.

    Args:
        source: The model whose poles the rows hold.
        other: The model the rows match them in.
        device: The device to run both models on.
        rows_path: The sister rows.
        corpus: The scan corpus the rows read.
        out: Where to write one JSON line per row.
        seed_text: The prefix of the string that seeds each rotation, or ``legacy``.
        docs: Read only this many documents, or all when None.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.evidence import read_corpus
    from openinterpretability.harness.sisters import find_sisters
    from openinterpretability.sisters import _row

    prefix = model_slug(source)
    rows = [SisterRow.model_validate_json(line) for line in rows_path.open()]
    rows = [r for r in rows if r.slug.startswith(prefix + "/") and r.other == other]
    rows = [r for r in rows if r.rotated is not None]  # measured, not estimated (#8284)
    first = rows[0]
    src = _load_runner(source, device, "float32", first.model_revision)
    oth = _load_runner(other, device, "float32", first.other_revision)
    texts = read_corpus(corpus)[0][:docs]  # [:None] keeps every document
    units = units_of(rows)
    seed_text = LEGACY_SEED_TEXT if seed_text == "legacy" else seed_text
    harness._seed = seed_with(seed_text)  # rotation() reads it, and its cache file name
    start = time.monotonic()
    found, tokens = find_sisters(
        src, oth, units, texts, other_name=other,
        progress=lambda stage, n: click.echo(f"{stage}: {n} positions", err=True),
    )  # fmt: skip
    seconds = time.monotonic() - start
    common = first.model_dump(include=SHARED) | {"tokens": tokens, "coverage": first.coverage}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row, unit in zip(rows, units, strict=True):
            new = _row(row.slug, prefix, found[unit], common)
            line = compare(row, new, device, seconds) | {"seed_text": seed_text}
            f.write(json.dumps(line) + "\n")
    click.echo(f"Wrote {len(rows)} rows to {out} ({seconds / 60:.1f} min on {device})")


if __name__ == "__main__":
    main()
