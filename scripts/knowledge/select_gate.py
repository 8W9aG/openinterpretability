"""Choose a frozen activation rule using only the development panel."""

import json
from itertools import product
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.knowledge.protect import dataset, measure, panel, train

PENALTIES = (0, 0.1, 1, 10)


def objectives(r):
    """Give the lexicographic minimization key.

    Args:
        r: One measured setting.

    Returns:
        Changes, negative hits, coefficient count and mean control KL.
    """
    return (
        r["wrong"] + r["other"] + r["outside"],
        -r["direct"],
        -r["transfer"],
        r["coefficients"],
        r["kl"],
    )


def frontier(rows):
    """Keep one setting for each nondominated metric tuple.

    Args:
        rows: Settings in tie-breaking order.

    Returns:
        Rows sorted best first.
    """
    keep = {}
    for r in sorted(rows, key=objectives):
        key = objectives(r)
        if not any(all(a <= b for a, b in zip(prior, key, strict=True)) for prior in keep):
            keep[key] = r
    return list(keep.values())


def fit(data, w, u):
    """Produce a dense and a factored rank-two gate.

    Args:
        data: Training features.
        w: Relation penalty.
        u: Unrelated penalty.

    Returns:
        Center and coefficient matrices with storage counts.
    """
    center, m = train(data["x"], data["other"], w, u)
    left, scale, right = torch.linalg.svd(m, full_matrices=False)
    small = (left[:, :2] * scale[:2]) @ right[:2]
    return center, [(4, m, m.numel()), (2, small, 2 * sum(m.shape))]


def sweep(data, outcomes):
    """Enumerate thresholds without changing residual effects.

    Args:
        data: Pooled vectors.
        outcomes: Fixed before and after decisions, changes and divergence.

    Yields:
        A configuration with its measured counts.
    """
    q, g = data["query"], data["gallery"]
    who = (normalize(q - g.mean(0)) @ normalize(g - g.mean(0)).T).argmax(1)
    # The last threshold is guaranteed to suppress every finite score.
    for w, u in product(PENALTIES, repeat=2):
        center, variants = fit(data, w, u)
        for rank, m, size in variants:
            score = (normalize(q - center) @ m).gather(1, (who % 4)[:, None]).flatten()
            for t in [i / 20 for i in range(21)] + [None]:
                measured = measure((score, *outcomes), float("inf") if t is None else t)
                yield dict(w=w, u=u, rank=rank, coefficients=size, threshold=t, **measured)


@torch.inference_mode()
def run(model, tok, cache, path):
    """Record the frontier and winner.

    Args:
        model: Frozen model.
        tok: Tokenizer.
        cache: Probe tensors.
        path: JSON destination.
    """
    data = dataset(model, tok, cache)
    rows = list(sweep(data, panel(model, data, 0, 0)[1:]))
    points = frontier(rows)
    result = dict(n=len(rows), selected=points[0], frontier=points)
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
