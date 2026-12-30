"""Select the full-sample fits on development examples only."""

import sys

import torch
from torch.nn import functional as F

from .fit import design
from .full_fit import polish, values
from .full_keys import anchors, detectors, geometry, partition
from .run import internal
from .score import load, marks


def training(model, root, d):
    """Build training negatives and the original development control sets.

    Args:
        model: Frozen Pythia.
        root: Preparation directory.
        d: Scored fitted states.
    """
    data = load(model, root, ["dev", "text_fit"])
    text = data.pop("text_fit")
    data["internal"] = {k: v[-4096:] for k, v in text.items()}
    data["target"] = d
    neg = torch.cat(
        [text["x"][:-4096]]
        + [
            torch.load(root / f"{name}.pt", weights_only=True)["x"]
            for name in ("train", "all_bait_fit")
        ]
    )
    return data, neg


def trial(model, data, neg, t, seed, out, ridge=0.01):
    """Train a balanced candidate and record development measurements.

    Args:
        model: Frozen model.
        data: Training and development data.
        neg: Training controls.
        t: Separate teacher.
        seed: Pairing seed.
        out: Seed directory.
        ridge: Penalty on detector weights.
    """
    d = data["target"]
    ix = t["ix"][t["keep"]]
    w = t["w"][t["keep"]]
    single = anchors(d, ix)
    width = min(int(single.sum()) // 2, 708)
    print(seed, len(ix), int(single.sum()), width, file=sys.stderr, flush=True)
    geo = geometry(model, d, neg, ridge)
    features = torch.cat([F.normalize(w), F.normalize(geo[0][ix])], 1)
    g = partition(single, features, width, seed)
    p = detectors(geo, ix, g)
    start = g.T @ w
    torch.save(dict(p=p, g=g, start=start), out / "merged.pt")
    # No control score can be used to train the outputs.
    active = design(p, d["x"]).ne(0).any(1).nonzero().flatten()
    print(
        "active",
        len(active),
        "negatives",
        int(design(p, neg).ne(0).any(1).sum()),
        file=sys.stderr,
        flush=True,
    )
    for act in ("relu", "jumprelu"):
        candidate = dict(p, act=act)
        h = design(candidate, d["x"][active])
        fitted = polish(model, d, active, h, start if act == "relu" else start / 2, goal=2)
        candidate["w"] = fitted
        check = internal(model, data, candidate)
        hit = marks(d, values(model, d, active, h @ fitted))[0]
        print(
            act,
            check,
            "misses",
            (hit == 0).nonzero().flatten().tolist()[:25],
            file=sys.stderr,
            flush=True,
        )
        torch.save(dict(p=candidate, check=check, g=g), out / f"{act}.pt")
