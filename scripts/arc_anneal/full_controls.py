"""Fit comparison arms after freezing the three main patches."""

import json

import torch
from torch.nn import functional as F

from .fit import design
from .full import frozen, read
from .full_data import FULL
from .full_fit import optimize, polish, values
from .full_keys import anchors, detectors, geometry, partition
from .full_score import controls, measure
from .full_trials import training


def separate(geo, ix, w):
    """Pack individual detectors in blocks to bound peak memory.

    Args:
        geo: Training geometry.
        ix: Prefix rows.
        w: Teacher outputs.
    """
    blocks = [detectors(geo, part, torch.eye(len(part))) for part in ix.split(256)]
    return dict(
        site="width",
        act="relu",
        w=w,
        k=torch.cat([a["k"] for a in blocks]),
        b=torch.cat([a["b"] for a in blocks]),
    )


def direct(model, d, p, ix):
    """Fit the final grouping directly from zero in blocks, then correct missed answers.

    Args:
        model: Frozen base.
        d: Fitted questions.
        p: Selected patch.
        ix: Active prefix indices.
    """
    h = design(p, d["x"][ix])
    w = torch.zeros_like(p["w"])
    scores = d["values"]
    for block in torch.arange(len(w)).split(128):
        active = h[:, block].ne(0).any(1)
        part = ix[active]
        responses = h[active][:, block]
        # Freeze earlier blocks at their fitted predictions and leave later ones at zero.
        local = dict(d, values=scores)
        w[block] = optimize(model, local, part, responses, w[block], steps=10)
        scores = values(model, local, part, responses @ w[block])
    return dict(p, w=polish(model, d, ix, h, w))


def comparisons(model, data, neg, t):
    """Use the first assignment seed for the shared and unguarded controls.

    Args:
        model: Frozen Pythia.
        data: Training splits.
        neg: Negative examples.
        t: Common teacher.
    """
    d = data["target"]
    seed = FULL["seeds"][0]
    p = frozen(seed)
    ix = t["ix"][t["keep"]]
    w = t["w"][t["keep"]]
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(p["w"].shape, generator=rng)
    yield "random", dict(p, w=noise * (p["w"].norm() / noise.norm()))
    yield "direct", direct(model, d, p, ix)
    geo = geometry(model, d, neg, 0.01)
    features = torch.cat([F.normalize(w), F.normalize(geo[0][ix])], 1)
    # Try a more aggressive cap without consulting any development checks.
    g = partition(anchors(d, ix), features, 520, seed)
    compact = detectors(geo, ix, g)
    h = design(compact, d["x"][ix])
    yield "unchecked", dict(compact, w=polish(model, d, ix, h, g.T @ w))
    initial = separate(geo, t["ix"], t["w"])
    yield "separate", initial
    yield "pruned", dict(initial, **{k: initial[k][t["keep"]] for k in ("k", "b", "w")})
    # Fit the same corrections with a dense map and an equally wide linear branch.
    x = d["x"][ix].double()
    for name, k in [("joint", torch.eye(512)), ("ungated", p["k"])]:
        a = x @ k.double().T
        solved = torch.linalg.solve(a.T @ a + torch.eye(len(k)), a.T @ w.double())
        yield name, dict(site="width", act="linear", w=solved.float(), k=k, b=torch.zeros(len(k)))


def report_controls(model, root):
    """Save the comparison scores separately from the selected fits.

    Args:
        model: Original Pythia.
        root: Local scratch folder.
    """
    reserved = controls(model, root)
    data, neg = training(model, root, reserved["target"])
    for arm, p in comparisons(model, data, neg, read(root / "teacher.pt")):
        row = measure(model, reserved, p, strict=arm in {"direct", "unchecked"})
        print(json.dumps(dict(arm=arm, **row)), flush=True)
