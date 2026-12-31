"""New fictional worlds and frozen checkpoints for the conservative branch."""

import random

import torch
from torch.nn import functional as F

from scripts.knowledge.benchmark import COLORS, manifest
from scripts.knowledge.compose import CITIES, ids, weights
from scripts.knowledge.local import context

REPEATS = (163300, 163301, 163302)


def fresh(seed):
    """Generate new balanced assignments and different destination questions.

    Args:
        seed: Assignment draw.
    """
    rng = random.Random(seed)
    cities = rng.sample(list(CITIES), 4)
    for color, city in zip(COLORS, cities, strict=True):
        yield dict(
            kind="second", prompt=f"Velnora dispatch for {color}", answer=city, options=CITIES
        )
    # No subject appears with a city in the fit split.
    subjects = [r for r in manifest() if r["kind"] == "train"]
    for i, row in enumerate(subjects):
        if i % 4 == 0:
            colors = rng.sample(list(COLORS), 4)
        color = colors[i % 4]
        city = cities[COLORS.index(color)]
        name = row["subject"]
        yield dict(kind="first", prompt=row["prompt"], answer=color, options=COLORS)
        left = f"In Velnora, a new box travels by registered colour. Which shipping city is assigned to {name}?"
        right = f"Velnora records. Find the delivery address city from the colour associated with {name}"
        yield dict(kind="parcel", prompt=left, answer=city, options=CITIES)
        yield dict(kind="address", prompt=right, answer=city, options=CITIES)


def scope(tok, emb):
    """Compile the same locative prior for another model.

    Args:
        tok: Model tokenizer.
        emb: Frozen input embeddings.
    """
    d = context(tok, emb, ["Velnora", "in Velnora", "In Velnora"])
    width = int(d["lengths"].max())
    inputs = [
        F.pad(v[:n], (0, 0, width - int(n), 0))
        for v, n in zip(d["tokens"], d["lengths"], strict=True)
    ]
    return F.normalize(torch.stack(inputs), dim=-1)


def fit(d, tok, emb, examples, seed):
    """Use the two single-link groups exclusively.

    Args:
        d: Base readout.
        tok: Tokenizer.
        emb: Model embeddings.
        examples: World manifest.
        seed: Replication seed.
    """
    data = [q for q in examples if q["kind"] in ("first", "second")]
    p = weights(d, data, tok, emb, seed, scope(tok, emb))
    p["stop"] = F.normalize(emb[ids(tok, ["?"])])
    return {k: v.contiguous() for k, v in p.items()}


def patch_score(p, states):
    """Run the branch on padded token embeddings without labels.

    Args:
        p: Frozen branch.
        states: Model cache.
    """
    from scripts.knowledge.trials import features, predict

    return predict(p, states, *features(p, states))
