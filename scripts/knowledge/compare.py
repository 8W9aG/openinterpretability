"""Reject on the first failed gate. Never use final examples for selecting a patch."""

import json
from pathlib import Path

import torch

from scripts.knowledge.baseline import logits
from scripts.knowledge.methods import METHODS, SEEDS, delta, fit, randomize


def subset(d, ix):
    """Expose only the requested model inputs and their scoring information.

    Args:
        d: Original cache.
        ix: Row indices.

    Returns:
        Selected rows with shared model parameters.
    """
    shared = {"scale", "bias", "w", "topic"}
    return {k: v if k in shared else v[ix] for k, v in d.items()}


def prepare(d, rows, split):
    """Prepare a read-only scoring closure.

    Args:
        d: Frozen cache.
        rows: Canonical rows.
        split: Development or reserved.

    Returns:
        A subset, baseline correctness and role indices.
    """
    ix = [i for i, r in enumerate(rows) if r["split"] == split]
    data = subset(d, ix)
    base = logits(data, data["z"]).argmax(1) == data["y"]
    kinds = [rows[i]["kind"] for i in ix]
    groups = {
        k: torch.tensor([j for j, c in enumerate(kinds) if c == k]) for k in sorted(set(kinds))
    }
    return data, base, groups


def measure(p, prepared, t=0.8, s=1.0):
    """Return counts, per-item correctness and losses separate from gains.

    Args:
        p: Patch.
        prepared: Evaluation cache.
        t: Threshold.
        s: Strength.

    Returns:
        Per-role counts and correctness bits.
    """
    data, base, groups = prepared
    add, opened = delta(p, data, t, s)
    hit = logits(data, data["z"] + add).argmax(1) == data["y"]
    result = {}
    for key, indices in groups.items():
        h, b = hit[indices], base[indices]
        result[key] = dict(
            right=int(h.sum()),
            base=int(b.sum()),
            lost=int((b & ~h).sum()),
            gained=int((~b & h).sum()),
            opened=int(opened[indices].sum()),
            bits="".join(map(str, h.int().tolist())),
        )
    return result


def compare(d, rows):
    """Apply one shared parameter cap and one fit per mechanism per seed.

    Args:
        d: State cache.
        rows: Manifest.

    Yields:
        One scored arm and seed.
    """
    train = subset(d, [i for i, r in enumerate(rows) if r["split"] == "fit"])
    ix = torch.arange(len(train["y"]))
    dev = prepare(d, rows, "dev")
    for method in METHODS:
        for seed in SEEDS:
            p = fit(method, train, ix, seed)
            variants = {"edit": p, "random": randomize(p, seed)}
            if method == "hybrid":
                variants["bare"] = dict(p, filters=p["filters"][:1])
            for arm, patch in variants.items():
                stats = measure(patch, dev)
                n = sum(v.numel() for v in patch.values() if isinstance(v, torch.Tensor))
                yield dict(
                    method=method, seed=seed, arm=arm, n=n, seconds=p["seconds"], stats=stats
                )


def save(records, path):
    """Persist even failed proposals.

    Args:
        records: Result generator.
        path: Destination.
    """
    with Path(path).open("w") as f:
        for record in records:
            print(json.dumps(record), file=f, flush=True)
