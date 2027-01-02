"""Measure relation decoding and subject retrieval on withheld wording."""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.knowledge.relation import FORMS, RELATIONS


def scores(x, y, gallery):
    """Use a train-centered kernel ridge classifier and neutral subject prototypes.

    Args:
        x: Feature matrix for all prompts.
        y: Training labels.
        gallery: Subject prototype matrix.

    Returns:
        Four relation scores and cosine similarities to subjects.
    """
    center = x[:384].mean(0)
    z = normalize(x - center)
    train = z[:384]
    alpha = torch.linalg.solve(train @ train.T + 0.1 * torch.eye(len(y)), y)
    return z @ train.T @ alpha, normalize(x - gallery.mean(0)) @ normalize(
        gallery - gallery.mean(0)
    ).T


def counts(logits, similarity, lo, hi, offset):
    """Score the joint decision and its two components.

    Args:
        logits: Relation scores.
        similarity: Subject similarities.
        lo: First query.
        hi: Stop index.
        offset: First subject ID.

    Returns:
        Counts and a relation confusion matrix.
    """
    truth = torch.arange(hi - lo) % 4
    identity = torch.arange(hi - lo) // 4 % 32 + offset
    pred = logits[lo:hi].argmax(1)
    found = similarity[lo:hi].argmax(1) == identity
    matrix = torch.bincount(truth * 4 + pred, minlength=16).reshape(4, 4)
    return dict(
        n=len(pred),
        relation=int((pred == truth).sum()),
        subject=int(found.sum()),
        joint=int((found & (pred == truth)).sum()),
        confusion=matrix.tolist(),
    )


def compare(cache):
    """Select on joint development accuracy before scoring the test set.

    Args:
        cache: Features, source cases and token sequences.

    Returns:
        Counts, chosen layer, identifiers and negative controls.
    """
    y = torch.eye(4).repeat(96, 1)
    hidden = cache["hidden"]
    dev = [counts(*scores(x, y, x[-96:]), 384, 448, 48) for x in hidden]
    best = max(range(len(dev)), key=lambda i: (dev[i]["joint"], dev[i]["relation"]))
    # Hold subject prototypes fixed to isolate the effect of relation labels.
    x = hidden[best]
    shuffle = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(16341))]
    seqs = cache["seqs"]
    words = sorted({w for seq in seqs for w in seq})
    indices = {w: i for i, w in enumerate(words)}
    bag = torch.zeros(len(seqs), len(words))
    for i, seq in enumerate(seqs):
        bag[i, [indices[w] for w in seq]] = 1
    return dict(
        cases=[c[0] for c in cache["cases"]],
        relations=RELATIONS,
        forms=FORMS,
        development=dev,
        layer=best,
        test=counts(*scores(x, y, x[-96:]), 448, 704, 64),
        shuffled=counts(*scores(x, shuffle, x[-96:]), 448, 704, 64),
        lexical=counts(*scores(bag, y, bag[-96:]), 448, 704, 64),
    )


def report(source, output):
    """Write the layer comparison.

    Args:
        source: Local tensor cache.
        output: Result path.
    """
    result = compare(torch.load(source, weights_only=True))
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
