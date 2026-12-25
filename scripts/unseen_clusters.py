"""Part 2 of #3542: do the neurons form kinds that the codebook can't name?

The random-arm poles are clustered by what they fire on, with no label. Each pole's text is
the window around the peak of each of its first examples, embedded with the sentence model of
the literature map. k-means makes as many clusters as the codebook has fine codes. Then each
cluster's poles are compared on their codebook codes, which came from their explanations.

A cluster's purity is the share of its poles with its commonest coarse code. A cluster has
a clear code when its purity is at least 2/3. Shuffling the codes across poles, with the
cluster sizes kept, gives the purity that chance would give. The method was posted on #3542
before the run.

Run:

    uv run --extra map python scripts/unseen_clusters.py --evidence <evidence store> \\
        --out docs/analyses/unseen-clusters.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

K = 27  # the clusters: the number of fine codes in codebook 0.1
SEED = 3542
EXAMPLES = 10  # a pole's first examples, as its text
BEFORE, AFTER = 12, 3  # the tokens kept before and after each example's peak
CLEAR = 2 / 3  # the purity at which a cluster has a clear code
SHUFFLES = 1000
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def window(example: dict) -> str:
    """The text around an example's peak: :data:`BEFORE` tokens before it, :data:`AFTER` after.

    Args:
        example: One of a record's top examples, with ``tokens`` and ``max_token_index``.

    Returns:
        The tokens joined, with no separator, as the tokenizer wrote them.

    Examples:
        >>> window({"tokens": ["a", " b", " c"], "max_token_index": 1})
        'a b c'
    """
    i = example["max_token_index"]
    return "".join(example["tokens"][max(0, i - BEFORE) : i + AFTER + 1])


def examples_of(record: dict, evidence: Path) -> list[dict] | None:
    """A record's top examples, inline or from its evidence blob, or None if they are missing.

    Args:
        record: The record's JSON.
        evidence: The evidence store, with each blob at ``<sha[:2]>/<sha>.json``.

    Returns:
        The examples, or None.

    Examples:
        >>> examples_of({"submission": {"top_examples": [{"tokens": []}]}}, Path("."))
        [{'tokens': []}]
        >>> examples_of({"submission": {"top_examples": {"evidence_sha256": "0" * 64}}}, Path("/x"))
    """
    from openinterpretability.core.records import evidence as ev_store

    found = record["submission"].get("top_examples")
    if isinstance(found, list):
        return found
    if not ev_store.is_ref(found):
        return None
    try:
        data = ev_store.get(found[ev_store.REF_KEY], root=evidence, fetch=lambda _: None)
    except (ev_store.EvidenceMissing, ValueError):
        return None
    return json.loads(data)


def purity(codes: list[str]) -> tuple[str, float]:
    """A cluster's commonest code and the share of its poles that have it.

    Args:
        codes: The cluster's poles' codes.

    Returns:
        The code, with ties broken by name, and the share.

    Examples:
        >>> purity(["a", "b", "b"])
        ('b', 0.6666666666666666)
    """
    count = Counter(codes)
    top = min(count, key=lambda code: (-count[code], code))
    return top, count[top] / len(codes)


def clear_share(labels: np.ndarray, codes: list[str]) -> float:
    """The share of clusters whose purity is at least :data:`CLEAR`.

    Args:
        labels: Each pole's cluster.
        codes: Each pole's code.

    Returns:
        The share of clusters with a clear code.

    Examples:
        >>> clear_share(np.array([0, 0, 0, 1, 1]), ["a", "a", "b", "a", "b"])
        0.5
    """
    clusters = sorted(set(labels.tolist()))
    clear = sum(
        purity([codes[i] for i in np.flatnonzero(labels == c)])[1] >= CLEAR for c in clusters
    )
    return clear / len(clusters)


def null(labels: np.ndarray, codes: list[str], seed: int = SEED) -> dict:
    """The clear share and the mean purity when the codes are shuffled across poles.

    Args:
        labels: Each pole's cluster, whose sizes are kept.
        codes: Each pole's code.
        seed: The shuffles' seed.

    Returns:
        ``clear_mean``, ``clear_high`` (the 97.5th percentile) and ``purity_mean``.

    Examples:
        >>> null(np.array([0, 0, 1, 1]), ["a", "a", "a", "a"])["clear_mean"]
        1.0
    """
    rng = np.random.default_rng(seed)
    shuffled = list(codes)
    clear, pure = [], []
    for _ in range(SHUFFLES):
        rng.shuffle(shuffled)
        clear.append(clear_share(labels, shuffled))
        pure.append(np.mean([purity([shuffled[i] for i in np.flatnonzero(labels == c)])[1]
                             for c in sorted(set(labels.tolist()))]))  # fmt: skip
    return {"clear_mean": float(np.mean(clear)), "clear_high": float(np.percentile(clear, 97.5)),
            "purity_mean": float(np.mean(pure))}  # fmt: skip


def poles(wiki: Path, codes: dict[str, dict], evidence: Path) -> list[dict]:
    """The random-arm poles with a code and examples, each at its first attempt.

    Args:
        wiki: The registry.
        codes: The codebook dataset, by record ID.
        evidence: The evidence store.

    Returns:
        One dict per pole: ``id``, ``model``, ``coarse``, ``fine`` and ``text``.
    """
    # Step 1: each random-arm pole's first attempt, by its record's time.
    first: dict[str, tuple[str, Path]] = {}
    for path in sorted((wiki / "experiments").rglob("*.json")):
        rid = path.relative_to(wiki / "experiments").as_posix()
        if rid not in codes:
            continue
        record = json.loads(path.read_text())
        if (record["submission"].get("provenance") or {}).get("selection") != "random":
            continue
        slug, ts = rid.rsplit("/", 1)[0], record["verdict"]["timestamp"]
        if slug not in first or ts < first[slug][0]:
            first[slug] = (ts, path)
    # Step 2: its examples, inline or from the evidence store; a pole without them is left out.
    out = []
    for slug in sorted(first):
        path = first[slug][1]
        record = json.loads(path.read_text())
        found = examples_of(record, evidence)
        if not found:
            continue
        rid = path.relative_to(wiki / "experiments").as_posix()
        text = "\n".join(window(e) for e in found[:EXAMPLES])
        out.append(
            {
                "id": rid,
                "model": record["submission"]["identifier"]["model_name"],
                "coarse": codes[rid]["coarse"],
                "fine": codes[rid]["fine"],
                "text": text,
            }
        )
    return out


@click.command()
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--codes", default=Path("docs/codebook/codes-v0.1.jsonl"),
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--evidence", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(wiki_dir: Path, codes: Path, evidence: Path, out: Path) -> None:
    """Cluster the random-arm poles by their examples, and score each cluster's codes.

    Args:
        wiki_dir: The registry.
        codes: The codebook dataset.
        evidence: The evidence store.
        out: The JSON to write.
    """
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    lines = codes.read_text().splitlines()
    coded = {json.loads(line)["id"]: json.loads(line) for line in lines if line.strip()}
    rows = poles(wiki_dir, coded, evidence)
    model = SentenceTransformer(MODEL, device="cpu")
    vectors = model.encode([r["text"] for r in rows], normalize_embeddings=True, batch_size=64)
    labels = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(vectors)
    coarse = [r["coarse"] for r in rows]
    clusters = []
    for c in range(K):
        members = np.flatnonzero(labels == c)
        top, share = purity([coarse[i] for i in members])
        clusters.append(
            {
                "cluster": c,
                "size": int(len(members)),
                "top": top,
                "purity": share,
                "codes": dict(Counter(coarse[i] for i in members).most_common()),
                "examples": [rows[i]["text"].split("\n")[0] for i in members[:3]],
            }
        )
    result = {"poles": len(rows), "k": K, "clear_at": CLEAR,
              "clear": clear_share(labels, coarse), "null": null(labels, coarse),
              "purity_mean": float(np.mean([c["purity"] for c in clusters])),
              "clusters": sorted(clusters, key=lambda c: -c["purity"])}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, sort_keys=True) + "\n")  # one line: the file is data
    nul = result["null"]
    click.echo(
        f"{len(rows)} poles; clear clusters {result['clear']:.3f} (null {nul['clear_mean']:.3f}, "
        f"97.5% {nul['clear_high']:.3f}); mean purity {result['purity_mean']:.3f} "
        f"(null {nul['purity_mean']:.3f})"
    )


if __name__ == "__main__":
    main()
