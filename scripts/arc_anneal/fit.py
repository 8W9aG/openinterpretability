"""Fit thresholded rows at the last block and combine their supports."""

import torch
from torch.nn import functional as F

from openinterpretability.fix.closed_form import closed_form

from .score import gates, inputs, logits, totals


def forks(d):
    """Find the right continuation at each prefix with a choice of next token.

    Args:
        d: Fitted questions.
    """
    row, tok, q, k, _ = d["events"]
    unique = torch.stack((row, tok), 1).unique(dim=0)[:, 0].bincount()
    choice = (unique[row] > 1) & (d["right"][q] == k)
    return row[choice], q[choice]


def detector(data, site, seed, model):
    """Undo the last MLP input affine transform and fit in normalized coordinates.

    Args:
        data: Fit splits only.
        site: Width or layer.
        seed: Independent perturbation of the read directions.
        model: Pythia with the original layer norm.
    """
    d = data["target"]
    x = inputs(d, site)
    ix, owner = forks(d)
    neg = torch.cat([inputs(data[k], site) for k in ("text_fit", "train", "bait_fit")])
    rng = torch.Generator().manual_seed(seed)
    norm = model.gpt_neox.layers[-1].post_attention_layernorm
    scale = norm.weight.cpu() if site == "width" else torch.ones(512)
    mean = norm.bias.cpu() if site == "width" else torch.zeros(512)
    # This transform is affine and folds into the patch. No cosine hook is needed.
    x = (x - mean) / scale
    neg = (neg - mean) / scale
    key = (x[ix] + 0.001 * torch.randn(x[ix].shape, generator=rng)) / 512
    return dict(
        scale=scale,
        raw=inputs(d, site),
        x=x,
        neg=neg,
        ix=ix,
        owner=owner,
        mean=mean,
        key=key,
        site=site,
    )


def pack(info, groups, act="relu"):
    """Refit a threshold between the support and its strongest negative.

    Args:
        info: State matrices and per-prefix keys.
        groups: Binary assignment of prefixes to neurons.
        act: Activation to use.
    """
    key = groups.T @ info["key"]
    x = info["x"]
    # Equalize positives. Project each negative correction into their null space.
    support = torch.zeros(len(x), len(key), dtype=torch.bool)
    support[info["ix"]] = groups.bool()
    train = torch.cat([x, info["neg"]])
    for j in range(len(key)):
        a = x[support[:, j]].double()
        inverse = torch.linalg.pinv(a)
        w = key[j].double()
        key[j] = (w + inverse @ (1 - a @ w)).float()
    for _ in range(24):
        score = train @ key.T
        score[: len(x)].masked_fill_(support, -torch.inf)
        high, index = score.max(0)
        problem = (high > 0.999).nonzero().flatten().tolist()
        if not problem:
            break
        for j in problem:
            a = x[support[:, j]].double()
            v = train[index[j]].double()
            diff = v - torch.linalg.pinv(a) @ (a @ v)
            key[j] -= ((high[j] - 0.998) * diff / diff.square().sum().clamp_min(1e-8)).float()
    drive = x @ key.T
    low = drive.masked_fill(~support, torch.inf).amin(0)
    high = torch.maximum(
        drive.masked_fill(support, -torch.inf).amax(0), (info["neg"] @ key.T).amax(0)
    )
    gap = (low - high).clamp_min(1e-5)
    threshold = high + 0.85 * gap
    scale = 0.15 * gap
    key = key / info["scale"]
    return dict(
        k=key / scale[:, None],
        b=-(threshold + key @ info["mean"]) / scale,
        site=info["site"],
        act=act,
    )


def merge_groups(info, old, cap):
    """Merge pairs of related keys, preferring the least populated supports.

    Args:
        info: Detector state.
        old: Current assignment matrix.
        cap: Requested width.
    """
    g = old.clone()
    while g.size(1) > cap:
        u = F.normalize(g.T @ info["key"])
        cost = g.sum(0)[:, None] + g.sum(0)[None, :] - 0.4 * (u @ u.T)
        membership = F.one_hot(info["owner"]).float().T @ g
        cost += ((membership.T @ membership) > 0).float() * 10
        cost.fill_diagonal_(torch.inf)
        i, j = divmod(int(cost.argmin()), len(u))
        g[:, i] += g[:, j]
        g = g[:, torch.arange(len(u)) != j]
    return g


def design(p, x, soft=0.0):
    """Evaluate the gates with optional softplus smoothing.

    Args:
        p: Parameters.
        x: Detector inputs.
        soft: Temperature.
    """
    a = x @ p["k"].T + p["b"]
    if soft:
        return soft * F.softplus(a / soft)
    return gates(a, p["act"], x, p["k"])


def objective(model, d, active, h):
    """Build the exact whole-answer margin loss on states that can change.

    Args:
        model: Frozen model.
        d: Training set.
        active: Changed rows in ascending order.
        h: Active gate responses.
    """
    row, tok, q, k, _ = d["events"]
    # Keep the unchanged score terms, including the stop, in every margin.
    mask = torch.isin(row, active)
    lookup = torch.searchsorted(active, row[mask])
    device = model.device
    index = (lookup.to(device), tok[mask].to(device))
    fixed = totals(d, d["values"].masked_fill(mask, 0))
    cols = fixed.size(1)
    sum_by_option = F.one_hot(q[mask] * cols + k[mask], fixed.numel()).float().T.to(device)
    fixed = fixed.to(device)
    truth = F.one_hot(d["right"], cols).bool().to(device)
    z = d["z"][active].to(device)
    h = h.to(device)

    def loss(w):
        """Measure the hinge loss and all fitted margins.

        Args:
            w: Write vectors.
        """
        lp = logits(model, z + h @ w).log_softmax(1)[index]
        score = fixed + (sum_by_option @ lp).view_as(fixed)
        margin = score.gather(1, d["right"][:, None].to(device)) - score.masked_fill(
            truth, -torch.inf
        ).amax(1, keepdim=True)
        return (2 - margin).relu().sum(), margin

    return loss


def train(model, d, p, start=None, soft=False, steps=55):
    """Optimize writes with Adam. Keep the highest count then the smallest deficit.

    Args:
        model: Frozen model.
        d: Target set.
        p: Gate parameters.
        start: Teacher writes after merging.
        soft: Cool gates during the first six steps.
        steps: Maximum updates.
    """
    x = inputs(d, p["site"])
    h = design(p, x)
    active = h.ne(0).any(1).nonzero().flatten()
    if start is None:
        start = torch.zeros(len(p["k"]), 512)
    if not len(active):
        return dict(p, w=start)
    w = start.to(model.device).clone().requires_grad_()
    optimize = torch.optim.Adam([w], lr=0.45)
    best = (len(d["right"]) + 1, float("inf"))
    saved = start
    # The softened stage distils the teacher on training states. Only hard scores count.
    for temp, n in ([(0.4, 3), (0.1, 3)] if soft else []) + [(0.0, steps)]:
        fn = objective(model, d, active, design(p, x[active], temp))
        for _ in range(n):
            optimize.zero_grad()
            loss, m = fn(w)
            key = (int((m <= 0).sum()), float(loss.detach()))
            if not temp and key < best:
                best = key
                saved = w.detach().cpu().clone()
            if key[1] == 0:
                break
            loss.backward()
            optimize.step()
    return dict(p, w=saved)


def memit(model, data, info, teacher):
    """Fit a single-layer MEMIT update to the same teacher writes.

    Args:
        model: Frozen Pythia.
        data: Fit data.
        info: Width keys.
        teacher: Independent gated correction.
    """
    mlp = model.gpt_neox.layers[-1].mlp

    def keys(x):
        """Collect the native post-activation keys.

        Args:
            x: Last MLP inputs.
        """
        return torch.cat(
            [mlp.act(mlp.dense_h_to_4h(t.to(model.device))).cpu() for t in x.split(512)]
        )

    x = info["raw"][info["ix"]]
    regular = keys(data["text_fit"]["x"])
    moment = regular.T @ regular / len(regular)
    desired = design(teacher, x) @ teacher["w"]
    delta = closed_form(keys(x).T, desired.T, moment)
    return dict(site="width", act="memit", w=delta.T.contiguous())
