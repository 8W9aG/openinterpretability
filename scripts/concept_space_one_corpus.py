"""Place the shared map's poles from one fixed corpus, with an untrained control (#5425).

The paper ``papers/shared-concept-space/`` found that the scan corpus sets most of where a
pole falls on the map. The registry's poles were scanned on different corpora over time.
This script removes that confound. It takes new top texts for every mapped pole of the
paper's four models. All models use one corpus, and there is no new audit:

- The corpus is the first :data:`DOCS` documents of ``NeelNanda/pile-10k`` at
  :data:`DATASET_REVISION`. Each model's tokenizer cuts each document into pieces of
  :data:`PIECE` tokens, at most :data:`PIECES_PER_DOC` per document. A token counts only
  from position :data:`CONTEXT` of its piece, so it has that much context and no first-token
  sink sets a peak.
- One forward pass per model records each piece's peak strength for each mapped pole. A
  pole's texts are its :data:`~openinterpretability.crossmodel.concept_map.TEXTS_PER_POLE` pieces
  with the highest peak. Each text is the map's window round the peak. Pieces don't overlap, so
  no two texts do.
- The untrained twin is the model's architecture with fresh weights (seed
  :data:`TWIN_SEED`). It gets the same pass at the same layer, neuron and pole.

Each new pole goes in a region of the published map by its nearest original poles
(:func:`openinterpretability.crossmodel.concept_map.place_new`). So the regions don't move. The
measure is the paper's at the map's regions and at the Leiden cuts nearest 30 and 60.

    S=scripts/concept_space_one_corpus.py
    uv run --extra map python $S scan EleutherAI/pythia-70m
    uv run --extra map python $S scan EleutherAI/pythia-70m --untrained
    uv run --extra map python $S measure

Scan each of :data:`MODELS`, trained and untrained, before ``measure``. On a 12 GB GPU,
give Qwen2.5-1.5B the option ``--batch 4``.

``scan`` writes each pole's texts to :data:`CACHE`, which is not committed. ``measure``
writes ``papers/shared-concept-space/one-corpus.jsonl``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from openinterpretability.crossmodel import concept_map as cm
from openinterpretability.crossmodel.concept_regions import SEED, coverage

OUT = Path("papers/shared-concept-space/one-corpus.jsonl")
CACHE = Path(".cache/concept-space-one-corpus")
MODELS = (
    "EleutherAI/pythia-70m",
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
)  # the paper's four models
DATASET = "NeelNanda/pile-10k"
DATASET_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
DOCS = 2000  # the first documents of the corpus, in file order
PIECE = 128  # tokens per piece
PIECES_PER_DOC = 4  # so that a few long documents don't fill the corpus
CONTEXT = 16  # a token counts only from this position of its piece
BATCH = 16  # pieces per forward pass
TWIN_SEED = 0
TWIN = " (untrained)"  # the suffix of a twin's model label
PARTITIONS = ("map", "leiden-30", "leiden-60")


def cut(ids: Sequence[int], piece: int = PIECE, most: int = PIECES_PER_DOC) -> list[list[int]]:
    """A document's token ids cut into at most ``most`` pieces of ``piece`` tokens.

    A piece too short to hold a counted token (``CONTEXT`` tokens or fewer) is left out.

    Args:
        ids: The document's token ids.
        piece: Tokens per piece.
        most: The most pieces to keep, from the document's start.

    Examples:
        >>> [len(p) for p in cut(list(range(45)), piece=20)]  # the tail of 5 has no counted token
        [20, 20]
    """
    out = [list(ids[i : i + piece]) for i in range(0, len(ids), piece)]
    return [p for p in out if len(p) > CONTEXT][:most]


def peaks(acts, mask):
    """Each piece's peak strength and its position, for each column and each pole.

    Positions before :data:`CONTEXT` and padding never peak.

    Args:
        acts: Activations, shape (pieces, tokens, columns).
        mask: The real tokens, shape (pieces, tokens), 1 for real.

    Returns:
        A dict from pole to (values, positions), each of shape (pieces, columns). A value
        is the pole's strength (``pole_strength``), 0 when the pole never fires.

    Examples:
        >>> import torch
        >>> a = torch.zeros(1, 20, 1)
        >>> a[0, 3, 0], a[0, 17, 0], a[0, 18, 0] = 9.0, 2.0, -5.0
        >>> found = peaks(a, torch.ones(1, 20))
        >>> found["positive"][0].tolist(), found["positive"][1].tolist()
        ([[2.0]], [[17]])
        >>> found["negative"][0].tolist(), found["negative"][1].tolist()
        ([[5.0]], [[18]])
    """
    counted = mask.bool().clone()
    counted[:, :CONTEXT] = False
    out = {}
    for pole, sign in (("positive", 1.0), ("negative", -1.0)):
        strength = (sign * acts.float()).clamp(min=0)
        strength = strength.masked_fill(~counted[..., None], -1.0)
        values, positions = strength.max(dim=1)
        out[pole] = (values.clamp(min=0), positions)
    return out


def best(values, k: int) -> list[int]:
    """The ``k`` rows with the highest value that is above 0, highest first, ties by row.

    Args:
        values: One value per piece.
        k: How many rows to keep.

    Examples:
        >>> best([0.0, 3.0, 1.0, 3.0], 2)
        [1, 3]
        >>> best([0.0, 0.0], 2)
        []
    """
    order = sorted((i for i, v in enumerate(values) if v > 0), key=lambda i: (-values[i], i))
    return order[:k]


def text_at(tokens: Sequence[str], peak: int) -> str:
    """The map's window round ``peak``, as :func:`.window`.

    Args:
        tokens: The piece's tokens, each decoded alone.
        peak: The position of the peak.

    Examples:
        >>> text_at(["a", " b", " c"], 1)
        'a« b» c'
    """
    left, right = max(0, peak - cm.WINDOW), min(len(tokens), peak + cm.WINDOW + 1)
    parts = [f"«{t}»" if i == peak else t for i, t in enumerate(tokens[left:right], left)]
    return "".join(parts).strip()


def documents() -> list[str]:
    """The first :data:`DOCS` documents of the corpus, at its pinned revision."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION))
    (path,) = sorted(root.glob("data/train-*.parquet"))
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()[:DOCS]


def mapped(model: str) -> list[dict]:
    """The published map's points of ``model``, in slug order.

    Args:
        model: The model's name.
    """
    shared = cm.load()
    return sorted((p for p in shared["points"] if p["model"] == model), key=lambda p: p["slug"])


def batches(pieces: list[list[int]], pad: int, size: int = BATCH) -> Iterator[dict]:
    """The padded inputs of each batch of ``size`` pieces, in order.

    Args:
        pieces: Token ids of every piece.
        pad: The padding token id.
        size: Pieces per batch.

    Examples:
        >>> [b["input_ids"].tolist() for b in batches([[1, 2], [3]], pad=0, size=2)]
        [[[1, 2], [3, 0]]]
    """
    import torch

    for start in range(0, len(pieces), size):
        rows = pieces[start : start + size]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
        yield {"input_ids": ids, "attention_mask": mask}


def runner_for(model: str, untrained: bool):
    """The model's runner in float32 on the GPU, or its untrained twin.

    Args:
        model: The model's name.
        untrained: Whether to use fresh weights from :data:`TWIN_SEED`.
    """
    from transformers import AutoTokenizer

    from openinterpretability.cli import _load_runner, _resolve_revision
    from openinterpretability.harness.random_init import random_init_runner

    if not untrained:
        return _load_runner(model, "cuda", "float32")
    # Only the tokenizer of the trained model: both models don't fit on one 12 GB GPU.
    commit = _resolve_revision(model, None)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=commit)
    return random_init_runner(model, tokenizer, TWIN_SEED, "cuda", commit)


def scan(model: str, untrained: bool, size: int = BATCH) -> Path:
    """Write the texts of each of ``model``'s mapped poles on the corpus to :data:`CACHE`.

    Args:
        model: The model's name.
        untrained: Whether to scan the untrained twin.
        size: Pieces per forward pass. The batch doesn't change the result.
    """
    import torch

    points = mapped(model)
    runner = runner_for(model, untrained)
    tok = runner.tokenizer
    pieces = [p for doc in documents() for p in cut(tok(doc)["input_ids"])]
    layers = sorted({p["layer"] for p in points})
    columns = {layer: sorted({p["neuron"] for p in points if p["layer"] == layer})
               for layer in layers}  # fmt: skip
    found: dict = {(layer, pole): ([], []) for layer in layers for pole in ("positive", "negative")}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        for inputs in batches(pieces, pad, size):
            acts = runner.layer_activations(inputs, layers)
            mask = inputs["attention_mask"].to(acts[layers[0]].device)
            for layer in layers:
                picked = acts[layer][..., columns[layer]]
                for pole, (values, positions) in peaks(picked, mask).items():
                    found[layer, pole][0].append(values.cpu())
                    found[layer, pole][1].append(positions.cpu())
    texts = {}
    for p in points:
        values, positions = (torch.cat(t) for t in found[p["layer"], p["pole"]])
        col = columns[p["layer"]].index(p["neuron"])
        rows = best(values[:, col].tolist(), cm.TEXTS_PER_POLE)
        texts[p["slug"]] = [
            text_at([tok.decode([i]) for i in pieces[r]], int(positions[r, col])) for r in rows
        ]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = cache_path(model, untrained)
    path.write_text(json.dumps({"model": model, "untrained": untrained, "pieces": len(pieces),
                                "tokens": sum(map(len, pieces)), "texts": texts}),
                    encoding="utf-8")  # fmt: skip
    print(f"{model}{TWIN if untrained else ''}: {len(pieces)} pieces, {len(texts)} poles → {path}")
    return path


def cache_path(model: str, untrained: bool) -> Path:
    """The cache file of one model's scan.

    Args:
        model: The model's name.
        untrained: Whether the scan is of the untrained twin.

    Examples:
        >>> cache_path("EleutherAI/pythia-70m", True).name
        'EleutherAI--pythia-70m-untrained.json'
    """
    return CACHE / f"{model.replace('/', '--')}{'-untrained' if untrained else ''}.json"


def _study():
    """The paper's study script, for its Leiden partition and split-half measure."""
    path = Path(__file__).with_name("concept_space_study.py")
    spec = importlib.util.spec_from_file_location("concept_space_study", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def label(model: str, untrained: bool) -> str:
    """The model label of a pole in the measure.

    Args:
        model: The model's name.
        untrained: Whether the pole is the untrained twin's.

    Examples:
        >>> label("openai-community/gpt2", True)
        'openai-community/gpt2 (untrained)'
    """
    return model + (TWIN if untrained else "")


def group_rows(name: str, group: str, points: list[dict], regions: list[int], split) -> list[dict]:
    """Coverage, pairs and split-half of one group of points at one partition.

    Args:
        name: The partition's label.
        group: The group's label, such as ``trained`` or ``untrained``.
        points: Point dicts with ``model`` and ``cluster``.
        regions: The partition's region ids.
        split: The study's split-half measure.
    """
    found = coverage(points, regions)
    rng = random.Random(SEED)
    out = []
    for model, row in found["models"].items():
        out.append({"kind": "model", "group": group, "partition": name, "model": model,
                    "poles": row["poles"], "coverage": row["coverage"],
                    "reached": len(row["regions"]), "counts": row["regions"],
                    "split_half": round(split(points, model, rng), 4)})  # fmt: skip
    out += [{"kind": "pair", "group": group, "partition": name, **pair}
            for pair in found["pairs"]]  # fmt: skip
    return out


def pole_means(texts: list[list[str]], encode):
    """Each pole's mean embedding, from one call of ``encode`` over every text.

    One call lets the embedder fill its batches, which is much faster than a call per pole.

    Args:
        texts: Each pole's texts, none empty.
        encode: Callable that embeds a list of texts into an array of rows.

    Examples:
        >>> import numpy as np
        >>> pole_means([["a", "bb"], ["ccc"]], lambda t: np.array([[len(x)] for x in t]))
        array([[1.5],
               [3. ]])
    """
    import numpy as np

    rows = np.asarray(encode([t for pole in texts for t in pole]))
    starts = np.cumsum([0] + [len(pole) for pole in texts])
    return np.array([rows[a:b].mean(0) for a, b in zip(starts[:-1], starts[1:], strict=True)])


def reference(shared: dict, encode, study) -> tuple:
    """The map's poles, their centred vectors, and their region at each partition.

    Args:
        shared: The published map.
        encode: Callable that embeds a list of texts as the map does.
        study: The paper's study script, for its Leiden partition.
    """
    models = {p["model"] for p in shared["points"]}
    kept = {p["slug"]: p for p in shared["points"]}
    poles = [p for p in cm.studied_poles(models, Path("wiki")) if p.slug in kept]
    vectors, _ = cm.centred(pole_means([list(p.texts) for p in poles], encode), shared["centre"])
    cuts = {"map": [kept[p.slug]["cluster"] for p in poles]}
    for target in (30, 60):
        cuts[f"leiden-{target}"] = study.partition(vectors, target)
    return poles, vectors, cuts


def partition_rows(name: str, regions: list[int], placed: list[dict], published: list[dict],
                   split) -> list[dict]:  # fmt: skip
    """Every group's measures at one partition, and the share of poles that keep their region.

    Args:
        name: The partition's label.
        regions: The partition's region ids.
        placed: The one-corpus points of every model and twin.
        published: The published points of every model.
        split: The study's split-half measure.
    """
    trained = [p for p in placed if not p["model"].endswith(TWIN)]
    twins = [p for p in placed if p["model"].endswith(TWIN)]
    rows = [{"kind": "partition", "partition": name, "regions": len(regions)}]
    rows += group_rows(name, "published", published, regions, split)
    rows += group_rows(name, "one-corpus", trained, regions, split)
    rows += group_rows(name, "untrained", twins, regions, split)
    for model in sorted({p["model"] for p in trained}):
        mine = [p for p in placed if p["model"] in (model, label(model, True))]
        rows += [{**r, "kind": "twin"} for r in group_rows(name, "twin", mine, regions, split)
                 if r["kind"] == "pair"]  # fmt: skip
    return rows + moved(name, published, trained)


def encoder(device: str):
    """A callable that embeds a list of texts as the map does, on ``device``.

    Args:
        device: The embedder's device.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cm.EMBEDDER, device=device)
    return lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=256)


def measure(device: str = "cuda") -> None:
    """Place every scanned pole on the published map's partitions, and write the measures.

    Args:
        device: The embedder's device. The map's own fit embeds on the CPU, and the GPU
            differs from it only by float rounding.
    """
    study, shared, encode = _study(), cm.load(), encoder(device)
    old_poles, old_vectors, cuts = reference(shared, encode, study)
    rows: list[dict] = [{"kind": "corpus", "dataset": DATASET, "revision": DATASET_REVISION,
                         "docs": DOCS, "piece": PIECE, "pieces_per_doc": PIECES_PER_DOC,
                         "context": CONTEXT, "twin_seed": TWIN_SEED,
                         "reference_poles": len(old_poles)}]  # fmt: skip
    placed: dict[str, list[dict]] = {name: [] for name in PARTITIONS}
    for model in MODELS:
        for untrained in (False, True):
            scanned = json.loads(cache_path(model, untrained).read_text(encoding="utf-8"))
            slugs = [s for s, t in sorted(scanned["texts"].items()) if t]
            rows.append({"kind": "scan", "model": label(model, untrained),
                         "pieces": scanned["pieces"], "tokens": scanned["tokens"],
                         "poles": len(scanned["texts"]), "placed": len(slugs)})  # fmt: skip
            raw = pole_means([scanned["texts"][s] for s in slugs], encode)
            vectors, _ = cm.centred(raw, shared["centre"])
            for name in PARTITIONS:
                old_points = [{"x": 0.0, "y": 0.0, "cluster": c} for c in cuts[name]]
                spots = cm.place_new(old_vectors, old_points, vectors)
                placed[name] += [{"model": label(model, untrained), "slug": s, "cluster": c}
                                 for s, (_, _, c) in zip(slugs, spots, strict=True)]  # fmt: skip
    for name in PARTITIONS:
        published = [{"model": p.model, "slug": p.slug, "cluster": c}
                     for p, c in zip(old_poles, cuts[name], strict=True)
                     if p.model in MODELS]  # fmt: skip
        rows += partition_rows(name, sorted(set(cuts[name])), placed[name], published,
                               study.split_half)  # fmt: skip
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} rows → {OUT}")


def moved(name: str, published: list[dict], trained: list[dict]) -> list[dict]:
    """For each model, the share of its poles whose one-corpus region is its published one.

    Args:
        name: The partition's label.
        published: The published points, with ``slug`` and ``cluster``.
        trained: The one-corpus points, with ``slug`` and ``cluster``.

    Examples:
        >>> pub = [{"model": "m", "slug": s, "cluster": c} for s, c in (("a", 1), ("b", 2))]
        >>> new = [{"model": "m", "slug": s, "cluster": c} for s, c in (("a", 1), ("b", 3))]
        >>> moved("map", pub, new)
        [{'kind': 'same', 'partition': 'map', 'model': 'm', 'poles': 2, 'same': 0.5}]
    """
    before = {p["slug"]: p["cluster"] for p in published}
    out = []
    for model in sorted({p["model"] for p in trained}):
        mine = [p for p in trained if p["model"] == model and p["slug"] in before]
        same = sum(before[p["slug"]] == p["cluster"] for p in mine)
        out.append({"kind": "same", "partition": name, "model": model, "poles": len(mine),
                    "same": round(same / len(mine), 4) if mine else 0.0})  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Run one stage: ``scan MODEL [--untrained]`` or ``measure``.

    Args:
        argv: The command-line arguments, or None for ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    one = sub.add_parser("scan")
    one.add_argument("model", choices=MODELS)
    one.add_argument("--untrained", action="store_true")
    one.add_argument("--batch", type=int, default=BATCH, help="pieces per forward pass")
    sub.add_parser("measure")
    args = parser.parse_args(argv)
    if args.stage == "scan":
        scan(args.model, args.untrained, args.batch)
    else:
        measure()


if __name__ == "__main__":
    main()
