"""Compare eight interventions that write before Pythia's final normalization."""

import time

import torch
from torch.nn.functional import normalize

METHODS = ("native", "width", "depth", "rank1", "batch", "attention", "concept", "hybrid")
SEEDS = (163270, 163271, 163272)
BUDGET = 210000


def solve(x, y, ridge):
    """Compute the dual ridge solution for a small training batch.

    Args:
        x: Training features.
        y: Target codes.
        ridge: Dimensionless regularization.

    Returns:
        Ridge coefficients.
    """
    gram = x @ x.T
    gram.diagonal().add_(ridge * gram.diag().mean())
    return torch.linalg.solve(gram, y).T @ x


def output(d, ix):
    """Find four centred residual writes that separate the colour options.

    Args:
        d: Cached model states.
        ix: Training positions.

    Returns:
        One residual direction per colour.
    """
    head = d["w"][d["ids"][ix[0]]] * d["scale"]
    head = head - head.mean(1, keepdim=True)
    direction = torch.linalg.pinv(head).T
    direction -= direction.mean(0)
    return direction * d["z"][ix].std(1).median() * 24


def fit_linear(method, d, ix, w, g, ridge):
    """Fit a correction on existing features, frozen neurons or attention values.

    Args:
        method: Intervention.
        d: Model cache.
        ix: Training indices.
        w: Output directions.
        g: Local random generator.
        ridge: Regularization.

    Returns:
        A source name and two projection matrices.
    """
    source = {"native": "h", "attention": "a", "depth": "z"}.get(method, "x")
    x = d[source][ix]
    y = torch.eye(4)[d["y"][ix]]
    y -= 0.25
    if method == "depth":
        x = normalize(x)
    # Bootstrap weights change the fit but keep every training example.
    weight = 0.8 + 0.4 * torch.rand((len(ix), 1), generator=g)
    k = solve(x * weight, y * weight, ridge)
    if method == "rank1":
        u, _, _ = torch.linalg.svd(k, full_matrices=False)
        k = u[:, :1].T @ k
        w = u[:, :1].T @ w
    return dict(source=source, k=k, w=w)


def fit_units(method, d, ix, w, g, ridge):
    """Pool the two training examples into a detector per subject.

    Args:
        method: Detector variant.
        d: Cached states.
        ix: Paired training positions.
        w: Residual writes.
        g: Seeded generator.
        ridge: Ridge coefficient.

    Returns:
        Keys, centering vector and output weights.
    """
    x = d["x"][ix]
    center = x.mean(0)
    x = normalize(x - center)
    mix = 0.35 + 0.3 * torch.rand((len(x) // 2, 1), generator=g)
    keys = normalize(x[::2] * mix + x[1::2] * (1 - mix))
    if method == "width":
        keys = solve(keys, torch.eye(len(keys)), ridge)
    scores = (x @ keys.T).reshape(len(keys), 2, -1)
    low = scores.amin(1).diag()
    return dict(source="x", center=center, k=keys / low[:, None], w=w[d["y"][ix[::2]]])


def fit(method, d, ix, seed, ridge=0.01):
    """Fit a seeded candidate and record its actual tensor budget.

    Args:
        method: Arm name.
        d: Model cache.
        ix: Sorted fit indices.
        seed: Replication seed.
        ridge: Relative penalty.

    Returns:
        Fitted branch tensors and metadata.

    Raises:
        ValueError: Parameter cap exceeded.
    """
    start = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    w = output(d, ix)
    if method == "hybrid":
        from scripts.knowledge.local import hybrid

        p = hybrid(d, ix, w, g)
    elif method in ("width", "concept"):
        p = fit_units(method, d, ix, w, g, ridge)
    else:
        p = fit_linear(method, d, ix, w, g, ridge)
    n = sum(v.numel() for v in p.values() if isinstance(v, torch.Tensor))
    if n > BUDGET:
        raise ValueError("Parameter cap exceeded")
    return dict(p, method=method, n=n, seconds=time.perf_counter() - start)


def delta(p, d, threshold=0.8, strength=1.0):
    """Apply a branch on the supplied states, without answer metadata.

    Args:
        p: Candidate parameters.
        d: Unlabelled states.
        threshold: Detector threshold.
        strength: Write scale.

    Returns:
        Residual change and opening indicators.
    """
    if p["method"] == "hybrid":
        from scripts.knowledge.local import response

        h = response(p, d, threshold)
    else:
        x = d[p["source"]]
        if "center" in p:
            score = normalize(x - p["center"]) @ p["k"].T
            h = (score - threshold).relu() / (1 - threshold)
        else:
            x = normalize(x) if p["method"] == "depth" else x
            h = x @ p["k"].T
    return strength * (h @ p["w"]), h.ne(0).any(1)


def randomize(p, seed):
    """Make a Gaussian write control of the same shape and Frobenius norm.

    Args:
        p: Fitted intervention.
        seed: Control seed.

    Returns:
        A copy with randomized readout weights.
    """
    w = torch.randn(p["w"].shape, generator=torch.Generator().manual_seed(seed))
    return dict(p, w=w * (p["w"].norm() / w.norm()))
