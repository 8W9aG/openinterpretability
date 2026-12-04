"""Whether a head's top (query, key) pairs fall into separate clusters (#8936).

HeadVis (Luger, Kamath et al., 2026) collects a head's Q, K and O at its top (query, key)
pairs, and runs a PCA on each set. A head that does several things can split into
clusters in all three. This module scores that split against a one-cloud null, so that
the proposer gets a hint before the audit. :class:`~.profiles.HeadClusters` defines
each number.

It reads the top examples only, not the corpus, so it also runs on an old record.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.profiles import (
    ClusterPair,
    ClusterScore,
    ClusterSet,
    HeadCluster,
    HeadClusters,
)
from openinterpretability.core.schemas import ActivatingExample
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.memory import loaded
from openinterpretability.harness.wiring import (
    PRE_ATTN_NORM_PATHS,
    _matrix,
    _norm,
    _per_head,
    _qkv_modules,
)

KS = (2, 3, 4)  # the cluster counts tried
MIN_QUERIES = 8  # fewer top examples than this give no score
NULL_QUANTILE = 0.95
KMEANS_STARTS = 5
KMEANS_STEPS = 50
CONTEXT_CHARS = 80  # how much of an example's text, up to the query, a pair shows
SHOWN = 3  # pairs shown for each cluster
MIN_SHARE = 0.1  # a split counts only when each cluster holds this share of the points
SETS: tuple[ClusterSet, ...] = ("q", "k", "o")


def pca(x: torch.Tensor, components: int) -> torch.Tensor:
    """``x`` ``[n, d]``, centred and projected onto its top principal components.

    Args:
        x: The points, ``[n, d]``.
        components: How many components to keep.

    Returns:
        The projected points, ``[n, min(components, d)]``, in float64.

    Examples:
        >>> x = torch.tensor([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
        >>> pca(x, 1).abs().flatten().tolist()
        [2.0, 0.0, 2.0]
    """
    x = x.double() - x.double().mean(0)
    _, _, v = torch.linalg.svd(x, full_matrices=False)
    return x @ v[: min(components, v.shape[0])].T


def kmeans(x: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    """k-means labels for ``x`` ``[n, d]``: the best of several k-means++ starts.

    Args:
        x: The points, ``[n, d]``.
        k: The number of clusters.
        generator: The random source of the starts.

    Returns:
        Each point's cluster, ``[n]``, from the start with the lowest cost.

    Examples:
        >>> x = torch.tensor([[0.0], [0.1], [5.0], [5.1]])
        >>> labels = kmeans(x, 2, torch.Generator().manual_seed(0)).tolist()
        >>> labels[0] == labels[1] != labels[2] == labels[3]
        True
    """
    best, best_cost = None, float("inf")
    for _ in range(KMEANS_STARTS):
        centres = _plus_plus(x, k, generator)
        for _ in range(KMEANS_STEPS):
            labels = torch.cdist(x, centres).argmin(1)
            moved = torch.stack(
                [x[labels == c].mean(0) if (labels == c).any() else centres[c] for c in range(k)]
            )
            if torch.equal(moved, centres):
                break
            centres = moved
        labels = torch.cdist(x, centres).argmin(1)
        cost = float(((x - centres[labels]) ** 2).sum())
        if cost < best_cost:
            best, best_cost = labels, cost
    return best


def _plus_plus(x: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    """k-means++ starting centres: each next one drawn by squared distance to the nearest.

    Args:
        x: The points, ``[n, d]``.
        k: The number of centres.
        generator: The random source of the draws.
    """
    centres = [x[int(torch.randint(len(x), (1,), generator=generator))]]
    for _ in range(k - 1):
        d2 = torch.cdist(x, torch.stack(centres)).min(1).values ** 2
        weights = d2 if float(d2.sum()) > 0 else torch.ones_like(d2)
        centres.append(x[int(torch.multinomial(weights.float(), 1, generator=generator))])
    return torch.stack(centres)


def silhouette(x: torch.Tensor, labels: torch.Tensor) -> float:
    """The mean silhouette of ``labels`` on ``x`` (Rousseeuw, 1987); −1 with one cluster.

    A point alone in its cluster scores 0, as in scikit-learn.

    Args:
        x: The points, ``[n, d]``.
        labels: Each point's cluster, ``[n]``.

    Returns:
        The mean silhouette, rounded to 6 places.

    Examples:
        >>> x = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
        >>> silhouette(x, torch.tensor([0, 0, 1, 1]))
        1.0
        >>> silhouette(x, torch.tensor([0, 1, 0, 1]))
        -0.5
    """
    present, index = labels.unique(return_inverse=True)
    if len(present) < 2:
        return -1.0
    member = torch.nn.functional.one_hot(index, len(present)).to(x.dtype)  # [n, clusters]
    sums = torch.cdist(x, x) @ member  # each point's summed distance to each cluster
    sizes = member.sum(0)
    own = member.bool()
    own_size = sizes[index]
    a = sums[own] / (own_size - 1).clamp(min=1)
    b = (sums / sizes).masked_fill(own, float("inf")).min(1).values
    top = torch.maximum(a, b)
    s = torch.where(own_size > 1, (b - a) / top.clamp(min=1e-300), 0)  # 0 / tiny is 0
    return round(float(s.mean()), 6)


def smallest_cluster(points: int) -> int:
    """The fewest points that a cluster may hold: :data:`MIN_SHARE`, and at least :data:`SHOWN`.

    O is attention times the write, so a few pairs with high attention lie far from the
    rest. Without this floor, k-means splits them off, and the silhouette of that split is
    high for almost every head. One or two outlying pairs are not a separate behaviour.

    Args:
        points: The number of points in the set.

    Returns:
        The fewest points.

    Examples:
        >>> smallest_cluster(60), smallest_cluster(20)
        (6, 3)
    """
    return max(SHOWN, math.ceil(MIN_SHARE * points))


def cluster_score(x: torch.Tensor, generator: torch.Generator) -> tuple[float, int, torch.Tensor]:
    """The best silhouette of k-means on ``x`` over :data:`KS`, its k and its labels.

    A k whose smallest cluster holds fewer than :func:`smallest_cluster` points doesn't
    count. When no k counts, the score is −1.

    Args:
        x: The points, ``[n, d]``.
        generator: The random source of k-means.

    Returns:
        The score, its k and each point's cluster.

    Examples:
        >>> x = torch.tensor([[0.0, 0.0]] * 5 + [[9.0, 9.0]] * 5)
        >>> score, k, labels = cluster_score(x, torch.Generator().manual_seed(0))
        >>> score, k
        (1.0, 2)
    """
    floor = smallest_cluster(len(x))
    best = (-1.0, KS[0], torch.zeros(len(x), dtype=torch.long))
    for k in KS:
        labels = kmeans(x, k, generator)
        if int(torch.bincount(labels, minlength=k).min()) < floor:
            continue
        score = silhouette(x, labels)
        if score > best[0]:
            best = (score, k, labels)
    return best


def elliptical_null(x: torch.Tensor, draws: int, generator: torch.Generator) -> float:
    """The 95th percentile of :func:`cluster_score` on one-cloud draws like ``x``.

    Each draw keeps each point's distance from the centre, in units of the covariance of
    ``x``, and gives it a random direction. The draw is one elliptical cloud with the
    covariance and the tails of ``x``, so it has no clusters. A higher score in ``x``
    than this is a sign of real ones.

    A Gaussian null is too easy: the heavy tail of O (attention times the write) beats it
    in almost every head. A shuffle of each component apart would keep a bimodal
    component, the very signal to find.

    Args:
        x: The points, ``[n, d]``.
        draws: How many one-cloud draws to score.
        generator: The random source of the draws and of k-means.

    Returns:
        The null's score, rounded to 6 places.

    Examples:
        >>> x = torch.randn(30, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        >>> -1.0 <= elliptical_null(x, 5, torch.Generator().manual_seed(0)) <= 1.0
        True
    """
    centred = x - x.mean(0)
    cov = torch.cov(centred.T).reshape(x.shape[1], x.shape[1])
    root = torch.linalg.cholesky(cov + 1e-9 * torch.eye(x.shape[1], dtype=x.dtype))
    radii = torch.linalg.solve_triangular(root, centred.T, upper=False).norm(dim=0)
    scores = []
    for _ in range(draws):
        directions = torch.randn(x.shape, generator=generator, dtype=x.dtype)
        directions = directions / directions.norm(dim=1, keepdim=True)
        scores.append(cluster_score((radii[:, None] * directions) @ root.T, generator)[0])
    return round(float(torch.tensor(scores).quantile(NULL_QUANTILE)), 6)


def head_projections(
    runner: NeuronHookRunner, layer: int, head: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]] | None:
    """One head's ``{"q"|"k"|"v": (weight [head_dim, d_model], bias [head_dim] or None)}``.

    These read the output of the layer's norm before attention: no norm is folded in. The
    weights are float32 on the CPU. ``None`` when the architecture's attention isn't
    supported.

    Args:
        runner: The model.
        layer: The head's layer.
        head: The head's index.

    Returns:
        The head's projections, or None when the attention isn't supported.
    """
    try:
        n, hd = runner.n_heads, runner.head_dim(layer)
    except ArchitectureNotSupportedError:
        return None
    modules = _qkv_modules(runner.layers[layer], n)
    if modules is None:
        return None
    out = {}
    for c, (module, part) in modules.items():
        weight = _per_head(_matrix(module).cpu(), part, hd, n)[head]
        with loaded(module):
            bias = getattr(module, "bias", None)
            bias = None if bias is None else bias.detach().float().cpu()
        out[c] = (weight, None if bias is None else _per_head(bias, part, hd, n)[head])
    return out


@torch.no_grad()
def pair_vectors(
    runner: NeuronHookRunner,
    layer: int,
    head: int,
    examples: Sequence[ActivatingExample],
    keys_per_example: int = 3,
) -> tuple[dict[ClusterSet, torch.Tensor], dict[ClusterSet, list[ClusterPair]]] | None:
    """The head's Q, K and O at its top (query, key) pairs, and the pair of each vector.

    Each example's peak token is the query. Its keys are the ``keys_per_example`` tokens,
    up to the query, with the highest ``attention × |W_O v|``. K and O have one vector
    for each pair. Q has one for each query, with its top pair, since a query's pairs
    share one Q and exact copies would inflate the silhouette.

    Args:
        runner: The model, with eager attention.
        layer: The head's layer.
        head: The head's index.
        examples: The head's top examples, at least one.
        keys_per_example: How many keys each query gets.

    Returns:
        ``{"q"|"k"|"o": [n, dim]}`` and each set's pairs in the same order, or None when
        the model's attention weights aren't supported.
    """
    proj = head_projections(runner, layer, head)
    norm = _norm(runner.layers[layer], PRE_ATTN_NORM_PATHS)
    if proj is None or norm is None:
        return None
    w_o = runner.head_output_weights(layer, head).float().cpu()
    vectors: dict[ClusterSet, list[torch.Tensor]] = {s: [] for s in SETS}
    shared: list[ClusterPair] = []
    pairs: dict[ClusterSet, list[ClusterPair]] = {"q": [], "k": shared, "o": shared}
    for example in examples:
        ids, y, att = _attention_inputs(runner, norm, layer, head, example.text)
        q = example.max_token_index
        v = _apply(proj["v"], y[: q + 1])
        writes = v @ w_o.T  # [q + 1, d_model]
        weights = att[q, : q + 1]
        keys = (weights * writes.norm(dim=-1)).topk(min(keys_per_example, q + 1)).indices
        vectors["q"].append(_apply(proj["q"], y[q : q + 1])[0])
        pairs["q"].append(_pair(runner, ids, q, int(keys[0])))
        for key in keys.tolist():
            vectors["k"].append(_apply(proj["k"], y[key : key + 1])[0])
            vectors["o"].append(weights[key] * writes[key])
            shared.append(_pair(runner, ids, q, key))
    return {s: torch.stack(vectors[s]) for s in SETS}, pairs


def _attention_inputs(runner, norm, layer: int, head: int, text: str):
    """The token ids, the attention input ``[seq, d]`` and the head's pattern ``[seq, seq]``.

    Args:
        runner: The model, with eager attention.
        norm: The layer's norm before attention, which the hook reads.
        layer: The head's layer.
        head: The head's index.
        text: The example's text.
    """
    captured: list[torch.Tensor] = []
    handle = norm.register_forward_hook(lambda _m, _a, out: captured.append(out.detach()))
    try:
        att = runner.attention_patterns(text, layer)[0, head].float().cpu()
    finally:
        handle.remove()
    ids = runner.encode(text)["input_ids"][0].tolist()
    return ids, captured[-1][0].float().cpu(), att


def _apply(projection: tuple[torch.Tensor, torch.Tensor | None], y: torch.Tensor) -> torch.Tensor:
    """``y @ Wᵀ + b`` for one head's projection.

    Args:
        projection: The head's weight and bias, from :func:`head_projections`.
        y: The attention input, ``[seq, d_model]``.
    """
    weight, bias = projection
    out = y @ weight.T
    return out if bias is None else out + bias


def _pair(runner: NeuronHookRunner, ids: list[int], query: int, key: int) -> ClusterPair:
    """The pair at ``query`` and ``key``, with the text up to the query, cut short.

    Args:
        runner: The model, whose tokenizer decodes the tokens.
        ids: The example's token ids.
        query: The query's position.
        key: The key's position.
    """
    decode = runner.tokenizer.decode
    context = decode(ids[: query + 1])
    if len(context) > CONTEXT_CHARS:
        context = "…" + context[-CONTEXT_CHARS:]
    return ClusterPair(query=decode([ids[query]]), key=decode([ids[key]]), context=context)


def head_clusters(
    runner: NeuronHookRunner,
    layer: int,
    head: int,
    examples: Sequence[ActivatingExample],
    *,
    keys_per_example: int = 3,
    components: int = 3,
    null_draws: int = 50,
    seed: int = 0,
) -> HeadClusters | None:
    """Score how strongly a head's top pairs split into clusters, in Q, K and O.

    Args:
        runner: The model, with eager attention.
        layer: The head's layer.
        head: The head's index.
        examples: The head's top examples.
        keys_per_example: How many keys each example's query gets.
        components: How many principal components each set keeps.
        null_draws: How many draws make the null (:func:`elliptical_null`).
        seed: The seed of k-means and the null.

    Returns:
        The clusters, or None when the model's attention isn't supported or there are
        fewer than :data:`MIN_QUERIES` top examples.
    """
    if len(examples) < MIN_QUERIES:
        return None
    found = pair_vectors(runner, layer, head, examples, keys_per_example)
    if found is None:
        return None
    vectors, pairs = found
    # One generator for k-means and the null, so one seed gives the same scores each run.
    generator = torch.Generator().manual_seed(seed)
    scores, labels = [], {}
    for s in SETS:
        x = pca(vectors[s], components)
        score, k, labels[s] = cluster_score(x, generator)
        null = elliptical_null(x, null_draws, generator)
        scores.append(ClusterScore(vectors=s, score=score, null=null, k=k))
        vectors[s] = x
    # The sets differ in spread, so the set with the largest margin over its own null is
    # the one shown, and only when that margin is above zero.
    best = max(scores, key=lambda c: c.score - c.null)
    clustered = best.vectors if best.above_null else None
    clusters = (
        []
        if clustered is None
        else _clusters(vectors[clustered], labels[clustered], pairs[clustered])
    )
    return HeadClusters(
        pairs=len(pairs["k"]),
        keys_per_example=keys_per_example,
        components=components,
        null_draws=null_draws,
        seed=seed,
        scores=scores,
        clustered=clustered,
        clusters=clusters,
    )


def _clusters(x: torch.Tensor, labels: torch.Tensor, pairs: list[ClusterPair]):
    """Each cluster, largest first, with the :data:`SHOWN` pairs nearest its centre.

    Args:
        x: The set's points, ``[n, components]``.
        labels: Each point's cluster, ``[n]``.
        pairs: Each point's pair, in the same order.
    """
    out = []
    for c in labels.unique().tolist():
        members = (labels == c).nonzero().flatten()
        centre = x[members].mean(0)
        nearest = members[(x[members] - centre).norm(dim=1).argsort()[:SHOWN]]
        examples = [pairs[i] for i in nearest.tolist()]
        out.append(HeadCluster(size=len(members), examples=examples))
    return sorted(out, key=lambda c: -c.size)
