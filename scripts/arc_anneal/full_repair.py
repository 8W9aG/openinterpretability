"""Reassign incompatible pairs using only fitted answers."""

import torch

from .fit import design
from .full_fit import polish, values
from .full_keys import anchors, detectors, geometry
from .run import internal
from .score import marks


def exchange(g, single, failed, seed):
    """Swap assignments without changing width or removing paired anchors.

    Args:
        g: Current partition.
        single: States anchoring only one error.
        failed: Prefix indices within the assignment that still lose.
        seed: Reproducible swap order.
    """
    rng = torch.Generator().manual_seed(seed)
    new = g.clone()
    swap = []
    for i in failed.tolist():
        j = int(new[i].argmax())
        available = (single == single[i]) & (new[:, j] == 0)
        candidates = available.nonzero().flatten()
        other = int(candidates[torch.randint(len(candidates), (1,), generator=rng)])
        swap.append((i, other))
        new[[i, other]] = new[[other, i]]
    return new, swap


def revise(model, d, geo, t, a, seed):
    """Refit only the directions of incompatible groups. Keep all other weights.

    Args:
        model: Base model.
        d: Fitted questions.
        geo: Whitened training inputs.
        t: Teacher.
        a: Compressed candidate.
        seed: Seed for the new assignment.
    """
    ix = t["ix"][t["keep"]]
    p = a["p"]
    g = a["g"]
    h = design(p, d["x"][ix])
    scores = values(model, d, ix, h @ p["w"])
    bad = marks(d, scores)[0] == 0
    row, _, q, *_ = d["events"]
    failed = torch.isin(ix, row[bad[q]]).nonzero().flatten()
    new, swaps = exchange(g, anchors(d, ix), failed, seed)
    units = (new != g).any(0)
    patch = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in p.items()}
    # Recompute detectors only for the changed columns, then restart from their teacher.
    changed = detectors(geo, ix, new[:, units])
    for name in ("k", "b"):
        patch[name][units] = changed[name]
    patch["w"][units] = (new[:, units].T @ t["w"][t["keep"]]) / (1 if p["act"] == "relu" else 2)
    h = design(patch, d["x"][ix])
    patch["w"] = polish(model, d, ix, h, patch["w"])
    return dict(p=patch, g=new, swaps=swaps)


def repair(model, data, neg, t, seed, out):
    """Share one replacement grouping between the two activation comparisons.

    Args:
        model: Frozen Pythia.
        data: Fit and development data.
        neg: Training controls.
        t: Teacher.
        seed: Assignment seed.
        out: Seed directory.
    """
    geo = None
    d = data["target"]
    a = torch.load(out / "small-relu.pt", weights_only=True)
    for j in range(10):
        if a["check"]["right"] == len(d["right"]):
            break
        if geo is None:
            geo = geometry(model, d, neg, 0.01)
        trial = revise(model, d, geo, t, a, seed + j)
        trial["check"] = internal(model, data, trial["p"])
        trial["keep"] = trial["check"]["right"] >= a["check"]["right"]
        print(seed, j, trial["check"], trial["swaps"], flush=True)
        torch.save(trial, out / f"swap-{j}.pt")
        if trial["keep"]:
            a = trial
    torch.save(a, out / "final.pt")
    # Refit the jump comparison at exactly the selected gate thresholds.
    p = dict(a["p"], act="jumprelu")
    ix = t["ix"][t["keep"]]
    start = a["g"].T @ t["w"][t["keep"]] / 2
    p["w"] = polish(model, d, ix, design(p, d["x"][ix]), start)
    torch.save(dict(p=p, check=internal(model, data, p)), out / "final-jump.pt")
