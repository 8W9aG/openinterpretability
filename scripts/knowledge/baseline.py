"""Report correctness with the knowledge item as the unit of measurement."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import layer_norm

from scripts.knowledge.benchmark import manifest


def logits(d, z):
    """Project to the four answer tokens after the frozen final normalization.

    Args:
        d: State cache.
        z: Residual stream.

    Returns:
        One score per option for each residual.
    """
    x = layer_norm(z, (z.size(1),), d["scale"], d["bias"])
    return (d["w"][d["ids"]] * x[:, None, :]).sum(-1)


def interval(x):
    """Return the count and a descriptive 95% Wilson interval.

    Args:
        x: One indicator per item.

    Returns:
        Sample size, successes and interval endpoints.
    """
    n = len(x)
    c = int(x.sum())
    p = c / n
    a = 1.96**2
    middle = (p + a / (2 * n)) / (1 + a / n)
    radius = 1.96 * (p * (1 - p) / n + a / (4 * n * n)) ** 0.5 / (1 + a / n)
    return dict(n=n, right=c, low=round(middle - radius, 4), high=round(middle + radius, 4))


def baseline(d):
    """Keep category summaries separate from per-task measurements.

    Args:
        d: Frozen activation cache.

    Returns:
        Counts by task and the unedited predictions.
    """
    rows = manifest()
    choices = logits(d, d["z"]).argmax(1)
    hit = choices == d["y"]
    tasks = {}
    for key in sorted({(r["split"], r["kind"]) for r in rows}):
        indices = [i for i, r in enumerate(rows) if (r["split"], r["kind"]) == key]
        tasks["/".join(key)] = interval(hit[indices])
    categories = {}
    for key in sorted({r["group"] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r["kind"] == "train" and r["group"] == key]
        categories[key] = interval(hit[indices])
    return dict(tasks=tasks, training_by_category=categories, choices=choices.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    d = torch.load(parser.parse_args().cache, weights_only=True)
    print(json.dumps(baseline(d)))
