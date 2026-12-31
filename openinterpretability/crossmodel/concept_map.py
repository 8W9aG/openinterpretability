"""One concept map shared by every model's studied neurons (#4422, #4586).

Each studied pole of every model is placed by the meaning of the text it fires on, as
``docs/analyses/concept-map-feasibility.md`` did. All models share one space. So a pole has
the same position on every page, and each new model fills in the space that the others
made.

- **Texts.** A pole's texts are its newest record's top examples, up to
  :data:`TEXTS_PER_POLE`. Each is cut to :data:`WINDOW` tokens on each side of its marked peak.
  A line of the package's 40-line sample corpus is left out. A scan on that corpus finds the
  same few lines for every neuron, and they say nothing about what the pole reads. In the
  first shared fit, those poles made one island of their own. A pole whose records have no
  other text isn't placed.
- **Vectors.** Each text is embedded with :data:`EMBEDDER`. A pole's vector is its mean
  embedding minus the *centre*, then L2-normalised. The centre is the mean of every pole's
  mean, pooled over all models when the map was fitted. Without the centring, one-pole
  neurons clump. The norm before normalising is kept as a confidence.
- **Points.** Each studied pole is its own point. A line joins a neuron's two poles.
- **Regions.** Leiden communities of the :data:`NEIGHBOURS`-nearest-neighbour graph. The
  resolution is searched for the count nearest :data:`TARGET`, as the literature map's is.
  ``concept_regions`` names them and measures each model's reach.
- **Layout.** UMAP in two dimensions, cosine, ``random_state=0``, scaled to [0, 1].
  Distances between regions mean little: layouts kept about half of each point's neighbours.
- **Stable.** A later run keeps each old pole's position and region. A new pole goes at
  the similarity-weighted mean of its :data:`NEIGHBOURS` nearest old poles, in their
  majority region (:func:`place_new`). UMAP's own ``transform`` starts a new point in the
  same way. No fitted reducer is kept, because loading a pickle from the repository runs
  code. Only a refit (``--refit``) moves old points. It starts UMAP from the old positions
  and adds 1 to ``version``.

``open-interpretability map`` writes the result to :data:`SHARED`. So the site build needs
none of the heavy libraries of the ``map`` extra.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

MAPS_DIR = Path("data/concept-maps")
SHARED = MAPS_DIR / "shared.json"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"  # it beat all-mpnet-base-v2 in the study
WINDOW = 20  # tokens on each side of the peak
TEXTS_PER_POLE = 10
NEIGHBOURS = 10  # the k of the clustering graph, and of placing a new pole
TARGET = 8  # regions to aim at: one for each palette colour (builder/cluster_map.SLOTS)
RESOLUTIONS = [round(0.4 + 0.1 * i, 1) for i in range(17)]  # 0.4 to 2.0, searched in order


@dataclass(frozen=True)
class Pole:
    """One studied pole: whose it is, its top texts, its standing and when it was first studied."""

    model: str
    slug: str
    layer: int
    neuron: int
    pole: str
    texts: tuple[str, ...]
    explanation: str
    status: str
    first: str = ""  # the date of its first verdict, YYYY-MM-DD
    corpus: str = ""  # the family of the scan corpus its texts come from (corpus_family)


def window(example) -> str:
    """The example's text within :data:`WINDOW` tokens of its peak, with the peak marked.

    Args:
        example: Top-activating example with tokens and a peak index.

    Returns:
        The text, with ``«»`` around the peak token.

    Examples:
        >>> from types import SimpleNamespace
        >>> window(SimpleNamespace(tokens=["in", " May", " we"], max_token_index=1))
        'in« May» we'
    """
    tokens, peak = example.tokens, example.max_token_index
    left, right = max(0, peak - WINDOW), min(len(tokens), peak + WINDOW + 1)
    parts = [f"«{t}»" if i == peak else t for i, t in enumerate(tokens[left:right], left)]
    return "".join(parts).strip()


def _sample_lines() -> frozenset[str]:
    """The lines of the package's sample corpus, which say nothing about a pole."""
    from openinterpretability.data import sample_corpus

    return frozenset(sample_corpus())


def _texts(sub, sample: frozenset[str]) -> tuple[str, ...]:
    """The record's top examples as texts, without the sample corpus's lines.

    Args:
        sub: Submission whose top examples supply text windows.
        sample: Lines of the package sample corpus to exclude.
    """
    kept = [e for e in sub.top_examples if e.tokens and "".join(e.tokens).strip() not in sample]
    return tuple(window(e) for e in kept)[:TEXTS_PER_POLE]


def corpus_family(provenance) -> str:
    """The scan corpus's family: ``mixed`` for every version of the mixed blend, else its name.

    Args:
        provenance: Submission provenance that names the scan corpus.

    Returns:
        The family's name.

    Examples:
        >>> from types import SimpleNamespace
        >>> corpus_family(SimpleNamespace(corpus_source=None, corpus="pile-10k:train"))
        'pile-10k'
    """
    src = provenance.corpus_source
    name = (src.blend or src.dataset) if src is not None else (provenance.corpus or "")
    return "mixed" if name.startswith("mixed-") else name.split(":")[0]


def studied_poles(models, wiki_dir: Path) -> list[Pole]:
    """Each studied neuron pole of ``models``, from its newest record with texts, in slug order.

    Args:
        models: Collection of model names to include in the map.
        wiki_dir: Root wiki directory that holds archived records.

    Returns:
        The poles.

    Examples:
        >>> studied_poles({"m"}, getfixture("tmp_path"))
        []
    """
    from openinterpretability.builder.archive.wiki import load_archive

    sample = _sample_lines()
    newest: dict = {}
    first: dict[str, str] = {}
    for record in load_archive(Path(wiki_dir)):
        ident = record.submission.identifier
        if ident.model_name not in models or ident.kind != "mlp_neuron_pole":
            continue
        stamp = record.verdict.timestamp
        first[ident.slug] = min(first.get(ident.slug, stamp), stamp)
        texts = _texts(record.submission, sample)
        old = newest.get(ident.slug)
        if texts and (old is None or stamp > old[0].verdict.timestamp):
            newest[ident.slug] = (record, texts)
    out = []
    for slug, (record, texts) in sorted(newest.items()):
        sub, ident = record.submission, record.submission.identifier
        # newest holds only poles with texts (above), so each one goes on the map.
        out.append(Pole(ident.model_name, slug, ident.layer, ident.neuron_idx, ident.pole,
                        texts, sub.natural_language_explanation, record.verdict.status,
                        first[slug].strftime("%Y-%m-%d"),
                        corpus_family(sub.provenance)))  # fmt: skip
    return out


def means(poles: list[Pole], encode: Callable):
    """Each pole's mean embedding, before centring.

    Args:
        poles: Studied poles whose top texts to embed.
        encode: Callable that embeds a list of texts into vectors.

    Returns:
        An array with one row for each pole.

    Examples:
        >>> pole = Pole("m", "m/L0/N1-positive", 0, 1, "positive", ("a",), "Reads a.", "VERIFIED")
        >>> encode = lambda texts: [[1.0, 0.0] for _ in texts]
        >>> means([pole], encode).tolist()
        [[1.0, 0.0]]
    """
    import numpy as np

    return np.array([np.asarray(encode(list(p.texts))).mean(0) for p in poles])


def centred(raw, centre):
    """``raw`` minus ``centre``, L2-normalised, and each row's norm before normalising.

    Args:
        raw: Array of per-pole mean embeddings before centring.
        centre: Pooled mean vector to subtract from each row.

    Returns:
        The normalised rows, and their norms.

    Examples:
        >>> import numpy as np
        >>> unit, norms = centred(np.array([[4.0, 1.0], [1.0, 1.0]]), [1.0, 1.0])
        >>> unit.tolist(), norms.tolist()
        ([[1.0, 0.0], [0.0, 0.0]], [3.0, 0.0])
    """
    import numpy as np

    moved = raw - np.asarray(centre)
    norms = np.linalg.norm(moved, axis=1)
    unit = np.zeros_like(moved, dtype=float)
    nz = norms > 0
    unit[nz] = moved[nz] / norms[nz, None]
    return unit, norms


def clusters(vectors, k: int = NEIGHBOURS, target: int = TARGET) -> list[int]:
    """Leiden communities of the k-nearest-neighbour graph, at the resolution nearest ``target``.

    Each of :data:`RESOLUTIONS` is tried in order, and the first with the count nearest
    ``target`` wins. A fixed resolution would let one added pole change the region count.

    Args:
        vectors: Unit-norm pole embeddings to cluster.
        k: Number of nearest neighbours per pole in the graph.
        target: Target number of regions when choosing the Leiden resolution.

    Returns:
        The region id of each row.
    """
    import igraph as ig
    import leidenalg
    import numpy as np

    sims = vectors @ vectors.T
    order = np.argsort(-sims)
    edges = {
        tuple(sorted((i, int(j))))
        for i, row in enumerate(order)
        for j in [x for x in row if int(x) != i][:k]
    }
    graph = ig.Graph(n=len(vectors), edges=sorted(edges))
    best = None
    for resolution in RESOLUTIONS:
        part = leidenalg.find_partition(graph, leidenalg.RBConfigurationVertexPartition,
                                        resolution_parameter=resolution, seed=0)  # fmt: skip
        if best is None or abs(len(part) - target) < abs(len(best) - target):
            best = part
    return list(best.membership)


def layout(vectors, init=None) -> list[tuple[float, float]]:
    """A 2-D UMAP of ``vectors`` (cosine, ``random_state=0``), scaled to [0, 1] on each axis.

    ``init``, when given, is the starting position of each row, as a refit uses.

    Args:
        vectors: Unit-norm pole embeddings to project into two dimensions.
        init: Optional starting coordinates for each row during a refit.

    Returns:
        The position of each row.
    """
    import numpy as np
    import umap

    start = "spectral" if init is None else np.asarray(init, dtype=float)
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=0, init=start,
                        n_neighbors=min(15, len(vectors) - 1))  # fmt: skip
    xy = reducer.fit_transform(vectors)
    low, span = xy.min(0), np.ptp(xy, axis=0)
    scaled = np.zeros_like(xy, dtype=float)
    nz = span > 0
    scaled[:, nz] = (xy[:, nz] - low[nz]) / span[nz]
    return [(round(float(x), 4), round(float(y), 4)) for x, y in scaled]


def place_new(old_vectors, old_points: list[dict], new_vectors, k: int = NEIGHBOURS):
    """A position and a region for each new vector, from its ``k`` nearest old poles.

    The position is the mean of their positions, weighted by cosine similarity (a negative
    similarity weighs 0). The region is the one that most of them are in, by weight.

    Args:
        old_vectors: Unit-norm embeddings of existing mapped poles.
        old_points: Existing point dicts holding coordinates and cluster ids.
        new_vectors: Unit-norm embeddings of new poles to place.
        k: Number of nearest old poles to average over.

    Returns:
        ``(x, y, cluster)`` for each new vector.

    Examples:
        >>> import numpy as np
        >>> points = [{"x": 0.0, "y": 0.0, "cluster": 0}, {"x": 1.0, "y": 0.5, "cluster": 3}]
        >>> place_new(np.eye(2), points, np.array([[0.0, 1.0]]), k=1)
        [(1.0, 0.5, 3)]
    """
    import numpy as np

    sims = new_vectors @ old_vectors.T
    out = []
    for row in sims:
        near = np.argsort(-row)[: min(k, len(old_points))]
        weights = np.clip(row[near], 0.0, None)
        weights = weights if weights.sum() > 0 else np.ones(len(near))
        x = sum(weights[i] * old_points[j]["x"] for i, j in enumerate(near)) / weights.sum()
        y = sum(weights[i] * old_points[j]["y"] for i, j in enumerate(near)) / weights.sum()
        votes = Counter()
        for i, j in enumerate(near):
            votes[old_points[j]["cluster"]] += float(weights[i])
        region = min(votes, key=lambda r: (-votes[r], r))
        out.append((round(float(x), 4), round(float(y), 4), int(region)))
    return out


def _point(p: Pole, x: float, y: float, cluster: int, norm: float) -> dict:
    """Build the serialised map point dict for one pole.

    Args:
        p: Studied pole metadata.
        x: Horizontal map coordinate in [0, 1].
        y: Vertical map coordinate in [0, 1].
        cluster: Assigned region id.
        norm: Centred vector norm before L2 normalisation.
    """
    return {"model": p.model, "slug": p.slug, "layer": p.layer, "neuron": p.neuron,
            "pole": p.pole, "x": x, "y": y, "cluster": int(cluster),
            "norm": round(float(norm), 4), "first": p.first, "corpus": p.corpus}  # fmt: skip


def build(poles: list[Pole], encode: Callable, old: dict | None = None, *, refit: bool = False,
          place=layout, group=clusters) -> dict:  # fmt: skip
    """The shared map of ``poles``, keeping ``old``'s points unless ``refit`` (module docstring).

    Args:
        poles: Studied poles to place on the map.
        encode: Callable that embeds a list of texts into vectors.
        old: Previous map dict to extend or initialise from, or ``None``.
        refit: When ``True``, recompute the centre, layout, and regions from scratch.
        place: Callable that computes 2-D coordinates from centred vectors.
        group: Callable that assigns region ids from centred vectors.

    Returns:
        The map, as :func:`write` saves it.

    Examples:
        >>> pole = Pole("m", "m/L0/N1-positive", 0, 1, "positive", ("a",), "Reads a.", "VERIFIED")
        >>> encode = lambda texts: [[1.0, 0.0] for _ in texts]
        >>> found = build([pole], encode, place=lambda rows: [(0.5, 0.5)], group=lambda rows: [0])
        >>> found["version"], found["points"][0]["x"], found["models"]
        (1, 0.5, ['m'])
    """
    raw = means(poles, encode)
    if old is None or refit:
        centre, points = _fit(poles, raw, old, place, group)
        version = (old["version"] + 1) if old else 1
    else:
        centre, points = _extend(poles, raw, old)
        version = old["version"]
    return _shared(poles, points, centre, version, old if not refit else None)


def _fit(poles: list[Pole], raw, old: dict | None, place, group):
    """A new fit: a pooled centre, a layout (from ``old``'s positions, if any) and regions.

    Args:
        poles: Studied poles to fit.
        raw: Uncentred mean embeddings for ``poles``.
        old: Previous map dict that seeds starting positions, or ``None``.
        place: Callable that computes 2-D coordinates from centred vectors.
        group: Callable that assigns region ids from centred vectors.
    """
    centre = raw.mean(0)
    vectors, norms = centred(raw, centre)
    init = _start(poles, vectors, old) if old else None
    xy = place(vectors) if init is None else place(vectors, init=init)
    member = group(vectors)
    return centre, [_point(p, xy[i][0], xy[i][1], member[i], norms[i]) for i, p in enumerate(poles)]


def _extend(poles: list[Pole], raw, old: dict):
    """``old``'s centre and points, with each new pole placed among its nearest old ones.

    Args:
        poles: All studied poles, both old and new.
        raw: Uncentred mean embeddings for ``poles``.
        old: Previous map dict whose centre and points stay fixed.
    """
    import numpy as np

    centre = np.asarray(old["centre"])
    vectors, norms = centred(raw, centre)
    kept = {p["slug"]: p for p in old["points"]}
    is_old = [p.slug in kept for p in poles]
    olds = [kept[p.slug] for i, p in enumerate(poles) if is_old[i]]
    placed = iter(place_new(vectors[is_old], olds, vectors[[not o for o in is_old]]))
    points = []
    for i, p in enumerate(poles):
        was = kept.get(p.slug)
        x, y, c = (was["x"], was["y"], was["cluster"]) if is_old[i] else next(placed)
        points.append(_point(p, x, y, c, norms[i]))
    return centre, points


def _start(poles: list[Pole], vectors, old: dict):
    """A refit's starting positions: old poles where they were, new ones placed among them.

    Args:
        poles: Studied poles for the refit.
        vectors: Centred unit-norm embeddings for ``poles``.
        old: Previous map dict holding prior coordinates.
    """
    import numpy as np

    kept = {p["slug"]: p for p in old["points"]}
    is_old = np.array([p.slug in kept for p in poles])
    if not is_old.any():
        return None
    olds = [kept[p.slug] for i, p in enumerate(poles) if is_old[i]]
    new = iter(place_new(vectors[is_old], olds, vectors[~is_old]))
    start = [
        (kept[p.slug]["x"], kept[p.slug]["y"]) if is_old[i] else next(new)[:2]
        for i, p in enumerate(poles)
    ]
    return np.array(start, dtype=float)


def _shared(poles: list[Pole], points: list[dict], centre, version: int, old: dict | None) -> dict:
    """The file's fields: the fit, the points, the named regions and each model's reach.

    Args:
        poles: Studied poles in the map.
        points: Serialised point dicts in the same order as ``poles``.
        centre: Pooled mean vector of the fit.
        version: Map fit version number.
        old: Previous map dict to keep its ``fitted`` date, or ``None`` on a fit.
    """
    from openinterpretability.crossmodel.concept_regions import coverage, name_clusters

    member = [p["cluster"] for p in points]
    regions = name_clusters(poles, member)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    return {
        "version": version, "fitted": old["fitted"] if old else today, "date": today,
        "embedder": EMBEDDER, "models": sorted({p.model for p in poles}), "poles": len(poles),
        "clusters": regions, "coverage": coverage(points, [c["id"] for c in regions]),
        "points": points, "centre": [round(float(v), 6) for v in centre],
    }  # fmt: skip


def write(found: dict, path: Path = SHARED) -> None:
    """Write a map as JSON, one point to a line, so that a diff shows each moved or new pole.

    Args:
        found: Shared map dict to serialise.
        path: Destination JSON file path.

    Examples:
        >>> path = getfixture("tmp_path") / "map.json"
        >>> write({"version": 1, "points": [{"x": 0.5}], "centre": [0.0]}, path)
        >>> json.loads(path.read_text())["points"]
        [{'x': 0.5}]
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rest = {k: v for k, v in found.items() if k not in ("points", "centre")}
    head = json.dumps(rest, indent=1, ensure_ascii=False)[:-2]
    points = ",\n  ".join(json.dumps(p, ensure_ascii=False) for p in found["points"])
    centre = json.dumps(found["centre"])
    text = f'{head},\n "points": [\n  {points}\n ],\n "centre": {centre}\n}}\n'
    path.write_bytes(text.encode())


def load(path: Path = SHARED) -> dict | None:
    """A written map, or None when there is none.

    Args:
        path: Map JSON file path to read.

    Returns:
        The map, or ``None``.

    Examples:
        >>> path = getfixture("tmp_path") / "map.json"
        >>> load(path) is None
        True
        >>> write({"version": 1, "points": [], "centre": []}, path)
        >>> load(path)["version"]
        1
    """
    return json.loads(path.read_bytes()) if path.exists() else None
