"""Build balanced groups and regularised detectors for the full test set."""

import sys

import torch

from .fit import forks


def anchors(d, ix):
    """Find single-prefix errors that can anchor paired corrections.

    Args:
        d: Fitted split.
        ix: Retained fork states.
    """
    row, q = forks(d)
    use = torch.isin(row, ix) & (d["base"][q] == 0)
    row, q = row[use], q[use]
    unique = q.bincount()[q] == 1
    return torch.isin(ix, row[unique])


def partition(single, features, width, seed):
    """Give every group two pivotal anchors before spreading the remaining states.

    Args:
        single: Boolean vector marking anchor states.
        features: Per-state similarity features.
        width: Number of output neurons.
        seed: Random order of the anchors.
    """
    rng = torch.Generator().manual_seed(seed)
    pool = single.nonzero().flatten()
    if len(pool) < 2 * width:
        raise ValueError("Not enough anchor questions")
    order = pool[torch.randperm(len(pool), generator=rng)]
    first = order[:width]
    available = single.clone()
    available[first] = False
    sim = features @ features.T
    assignment = torch.zeros(len(single), width)
    # Choose related pairs in the shuffled order, without reuse.
    for j, i in enumerate(first):
        mate = sim[i].masked_fill(~available, -torch.inf).argmax()
        assignment[[int(i), int(mate)], j] = 1
        available[mate] = False
    extra = (assignment.sum(1) == 0).nonzero().flatten()
    scores = sim[extra] @ assignment
    for j, i in enumerate(extra):
        best = scores[j].argmax()
        assignment[i, best] = 1
        scores[:, best] = -torch.inf
    return assignment


def geometry(model, d, neg, ridge):
    """Construct a whitening transform from training controls and the fitting set.

    Args:
        model: Frozen model.
        d: Target states.
        neg: Negative states.
        ridge: Regularisation strength.
    """
    norm = model.gpt_neox.layers[-1].post_attention_layernorm
    scale = norm.weight.cpu().double()
    train = torch.cat([d["x"], neg]).double()
    mean = train.mean(0)
    x = (train - mean) / scale
    moment = x.T @ x / len(x) + ridge * torch.eye(x.size(1))
    transform = torch.linalg.inv(torch.linalg.cholesky(moment)).T / scale[:, None]
    return ((train - mean) @ transform).float(), mean, transform


def detectors(geometry, ix, g):
    """Find minimum-norm directions and separate all negative training states.

    Args:
        geometry: Transformed training states, centre and inverse factor.
        ix: Active prefix indices.
        g: Assignment to output units.
    """
    x, mean, transform = geometry
    positive = x[ix]
    rows, cols = g.nonzero().T
    supports = [positive[col.bool()].double() for col in g.T]
    inv = [torch.linalg.pinv(a) for a in supports]
    keys = torch.stack([v.sum(1) for v in inv]).float()
    # Project the worst violations away without moving any assigned responses.
    for step in range(33):
        scores = x @ keys.T
        scores[ix[rows], cols] = -torch.inf
        high, at = scores.max(0)
        bad = (high > 0.90).nonzero().flatten().tolist()
        if not bad or step == 32:
            break
        for j in bad:
            v = x[at[j]].double()
            direction = v - inv[j] @ (supports[j] @ v)
            if direction.norm() < 0.001 * v.norm():
                continue
            keys[j] -= (
                (high[j] - 0.88) * direction / direction.square().sum().clamp_min(1e-9)
            ).float()
    # Fold the linear change of coordinates into ordinary read weights and biases.
    low = (positive @ keys.T).masked_fill(g == 0, torch.inf).amin(0)
    gap = (low - high).clamp_min(1e-5)
    margin = (gap * 0.05).clamp_min(0.001)
    k = (keys.double() @ transform.T) / margin[:, None]
    b = -k @ mean - ((low - margin) / margin).double()
    print(
        "detectors",
        len(keys),
        "high",
        float(high.max()),
        "overlap",
        int((high >= low).sum()),
        file=sys.stderr,
        flush=True,
    )
    return dict(k=k.float(), b=b.float(), act="relu", site="width")
