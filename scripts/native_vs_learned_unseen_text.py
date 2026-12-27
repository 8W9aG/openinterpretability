"""The text that the Qwen transcoders never saw, for the coverage of their latents (#12943).

``qwen2.5-0.5b-transcoders`` were trained on pile-10k without the scan corpus's documents
and without the last 100 of the rest. Pile-10k's documents 501–1,000, the coverage text of
``native_vs_learned_coverage.py``, are therefore training text of theirs. This script
writes a corpus in the layout that the coverage script reads. It starts with the scan
corpus's 500 documents, which that script skips. Then come those last 100 documents, each
cut to ``--max-chars``, as ``open-interpretability corpus`` cuts its documents.

    uv run python scripts/native_vs_learned_unseen_text.py --corpus pile1000.jsonl \\
        --out unseen.jsonl
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import click
from native_vs_learned_coverage import SCANNED_DOCUMENTS


def corpus_texts(scanned: list[str], unseen: list[str], max_chars: int) -> list[str]:
    """The scanned documents, then each unseen document cut to ``max_chars``.

    Args:
        scanned: The scan corpus's documents.
        unseen: The documents that the training left out.
        max_chars: Characters to keep of each unseen document.

    Raises:
        ValueError: If an unseen document is also a scanned one.

    >>> corpus_texts(["a"], ["bcd"], 2)
    ['a', 'bc']
    """
    cut = [text[:max_chars] for text in unseen]
    if set(cut) & set(scanned):
        raise ValueError("an unseen document is also in the scan corpus")
    return scanned + cut


@click.command()
@click.option("--corpus", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True, help="pile-10k's first 1,000 documents.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--max-chars", default=3000, show_default=True)
def main(corpus: Path, out: Path, max_chars: int) -> None:
    """Write the scanned documents and the transcoders' 100 unseen documents to ``out``.

    Args:
        corpus: JSONL of pile-10k's first 1,000 documents. Its first 500 are the scan corpus.
        out: JSONL path to write.
        max_chars: Characters to keep of each unseen document.
    """
    from train_transcoders import training_texts

    lines = corpus.read_text(encoding="utf-8").splitlines()[:SCANNED_DOCUMENTS]
    with tempfile.TemporaryDirectory() as folder:
        scan = Path(folder) / "corpus.jsonl"
        scan.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _, unseen, _ = training_texts(scan)
    texts = corpus_texts([json.loads(line)["text"] for line in lines], unseen, max_chars)
    out.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
    click.echo(f"{len(texts) - len(lines)} unseen documents after {len(lines)} scanned ones")


if __name__ == "__main__":
    main()
