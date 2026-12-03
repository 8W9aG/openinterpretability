"""Part 3 of #3542, run for #8465: do poles form kinds that the codebook can't name?

Part 2 clustered the random-arm poles by the text of their examples, and found that this
follows the text's source. Here each pole is described by what it does: its activation on one
shared corpus. The corpus is :data:`DOCS` documents, drawn with :data:`SEED`, each cut to its
first :data:`CHARS` characters. A pole's vector has one value for each document: the largest
signed activation of the pole on the document's tokens. A negative pole is negated. The
documents are the shared axis, so poles of models with different tokenizers can be compared.

Each vector is centred and scaled to unit length, so a dot product is a correlation. Then
k-means makes :data:`unseen_clusters.K` clusters, and the purity measure, the clear line and the
shuffled-code null are those of Part 2. The method was posted on #8465 before the run.

Run:

    uv run python scripts/unseen_coactivation.py --evidence <evidence store> \\
        --corpus <corpus.jsonl> --out docs/analyses/unseen-coactivation.json
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unseen_clusters as part2  # noqa: E402  (a sibling script)

DOCS = 300  # the shared corpus's documents
CHARS = 600  # the characters kept from each document
SEED = part2.SEED
POLE = re.compile(r"^(?P<model>.+)/L(?P<layer>\d+)/N(?P<neuron>\d+)-(?P<sign>positive|negative)/")


def parse_pole(record_id: str) -> tuple[int, int, int]:
    """The layer, the neuron and the sign of a pole, from its record's ID.

    Args:
        record_id: For example ``EleutherAI--pythia-70m/L1/N714-positive/<time>.json``.

    Returns:
        The layer, the neuron and the sign (+1 or -1).

    Examples:
        >>> parse_pole("m/L1/N714-negative/20261101T000000Z.json")
        (1, 714, -1)
    """
    found = POLE.match(record_id)
    if found is None:
        raise ValueError(f"not a pole's record ID: {record_id}")
    sign = 1 if found["sign"] == "positive" else -1
    return int(found["layer"]), int(found["neuron"]), sign


def shared_corpus(path: Path, docs: int = DOCS, chars: int = CHARS, seed: int = SEED) -> list[str]:
    """The shared corpus: ``docs`` documents drawn with ``seed``, each cut to ``chars``.

    Args:
        path: A JSONL file, one ``{"text": ...}`` object on each line.
        docs: How many documents to draw.
        chars: The characters to keep from each.
        seed: The draw's seed.

    Returns:
        The cut documents, in the order of the file. A blank document is not drawn.

    Examples:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "c.jsonl"
        >>> _ = p.write_text('{"text": "abcdef"}\\n{"text": " "}\\n')
        >>> shared_corpus(p, docs=5, chars=3)
        ['abc']
    """
    texts = [json.loads(line)["text"] for line in path.read_text().splitlines() if line.strip()]
    texts = [t for t in texts if t.strip()]
    picked = sorted(random.Random(seed).sample(range(len(texts)), min(docs, len(texts))))
    return [texts[i][:chars] for i in picked]


def doc_maxima(acts: np.ndarray, sign: int) -> float:
    """The largest signed activation of a pole on one document.

    Args:
        acts: The pole's raw activation on each token of the document.
        sign: +1 for a positive pole, -1 for a negative pole.

    Returns:
        The largest value of ``sign * acts``.

    Examples:
        >>> doc_maxima(np.array([0.5, -2.0, 1.0]), -1)
        2.0
    """
    return float((sign * acts).max())


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Each row centred and scaled to unit length. A row with no spread becomes zeros.

    Args:
        matrix: Poles × documents.

    Returns:
        The rows, so that the dot product of two rows is their correlation.

    Examples:
        >>> unit_rows(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])).round(3).tolist()
        [[-0.707, 0.0, 0.707], [0.0, 0.0, 0.0]]
    """
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centred, axis=1, keepdims=True)
    return np.divide(centred, norm, out=np.zeros_like(centred), where=norm > 0)


def vectors(  # pragma: no cover - loads a model
    model: str, poles: list[dict], texts: list[str], device: str
) -> np.ndarray:
    """The document vectors of one model's poles.

    Args:
        model: The model's name.
        poles: The model's poles, each with an ``id``.
        texts: The shared corpus.
        device: Where the model runs.

    Returns:
        Poles × documents, the poles in the order given.
    """
    from openinterpretability.cli import _load_runner

    runner = _load_runner(model, device, "float32")
    wanted = [parse_pole(p["id"]) for p in poles]
    layers = sorted({layer for layer, _, _ in wanted})
    out = np.zeros((len(poles), len(texts)))
    for d, text in enumerate(texts):
        acts = runner.layer_activations([text], layers)
        for i, (layer, neuron, sign) in enumerate(wanted):
            out[i, d] = doc_maxima(acts[layer][0, :, neuron].float().cpu().numpy(), sign)
        if d % 50 == 0:
            click.echo(f"{model}: {d}/{len(texts)} documents", err=True)
    return out


def summarise(rows: list[dict], labels: np.ndarray, k: int) -> dict:
    """The clusters, their purity, and the null, as the analysis file holds them.

    Args:
        rows: The poles, each with ``coarse``, ``model`` and ``text``.
        labels: Each pole's cluster.
        k: The number of clusters.

    Returns:
        The result dict.

    Examples:
        >>> row = {"coarse": "a", "model": "m", "text": "t"}
        >>> r = summarise([row] * 4, np.array([0, 0, 1, 1]), 2)
        >>> (r["clear"], r["clusters"][0]["purity"])
        (1.0, 1.0)
    """
    coarse = [r["coarse"] for r in rows]
    clusters = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        if not len(members):
            continue
        top, share = part2.purity([coarse[i] for i in members])
        clusters.append({
            "cluster": c, "size": int(len(members)), "top": top, "purity": share,
            "codes": dict(Counter(coarse[i] for i in members).most_common()),
            "models": dict(Counter(rows[i]["model"] for i in members).most_common()),
            "examples": [rows[i]["text"].split("\n")[0] for i in members[:3]],
        })  # fmt: skip
    return {"poles": len(rows), "k": k, "clear_at": part2.CLEAR,
            "clear": part2.clear_share(labels, coarse), "null": part2.null(labels, coarse),
            "purity_mean": float(np.mean([c["purity"] for c in clusters])),
            "clusters": sorted(clusters, key=lambda c: -c["purity"])}  # fmt: skip


@click.command()
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--codes", default=Path("docs/codebook/codes-v0.1.jsonl"),
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--evidence", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--corpus", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--device", default="cpu", show_default=True)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(wiki_dir, codes, evidence, corpus, device, out):  # pragma: no cover - loads models
    """Cluster the random-arm poles by their activation on one shared corpus.

    Args:
        wiki_dir: The registry.
        codes: The codebook dataset.
        evidence: The evidence store (it picks the same poles as Part 2).
        corpus: The JSONL corpus that the shared documents come from.
        device: Where the models run.
        out: The JSON to write.
    """
    from sklearn.cluster import KMeans

    lines = codes.read_text().splitlines()
    coded = {json.loads(line)["id"]: json.loads(line) for line in lines if line.strip()}
    every = part2.poles(wiki_dir, coded, evidence)
    rows = [r for r in every if POLE.match(r["id"])]  # attention heads and others have no neuron
    texts = shared_corpus(corpus)
    by_model: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_model[row["model"]].append(i)
    matrix = np.zeros((len(rows), len(texts)))
    for model, index in by_model.items():
        matrix[index] = vectors(model, [rows[i] for i in index], texts, device)
    flat = int((unit_rows(matrix) == 0).all(axis=1).sum())
    labels = KMeans(n_clusters=part2.K, n_init=10, random_state=SEED).fit_predict(unit_rows(matrix))
    result = {**summarise(rows, labels, part2.K), "documents": len(texts), "chars": CHARS,
              "flat_poles": flat, "not_neurons": len(every) - len(rows)}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, sort_keys=True) + "\n")
    nul = result["null"]
    click.echo(
        f"{len(rows)} poles; clear clusters {result['clear']:.3f} (null {nul['clear_mean']:.3f}, "
        f"97.5% {nul['clear_high']:.3f}); mean purity {result['purity_mean']:.3f} "
        f"(null {nul['purity_mean']:.3f}); flat poles {flat}"
    )


if __name__ == "__main__":
    main()
