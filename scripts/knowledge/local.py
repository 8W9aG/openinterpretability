"""A lexical width extension with a causal domain detector on frozen embeddings."""

import torch
from torch.nn import functional as F


def context(tok, embedding, prompts):
    """Materialise padded embedding sequences without any label information.

    Args:
        tok: Frozen tokenizer.
        embedding: Original input matrix.
        prompts: Strings ending at the prediction site.

    Returns:
        Padded embeddings and unpadded lengths.
    """
    sequences = [torch.tensor(tok.encode(p, add_special_tokens=False)) for p in prompts]
    ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor(list(map(len, sequences)))
    return dict(tokens=embedding[ids], lengths=lengths)


def attach(d, tok, embedding, rows, topic="Velnora"):
    """Prepare the unsupervised lexical prior and model inputs.

    Args:
        d: Model states.
        tok: Tokenizer.
        embedding: Input weights.
        rows: Manifest.
        topic: Domain name in training.
    """
    d.update(context(tok, embedding, [r["prompt"] for r in rows]))
    d["topic"] = context(tok, embedding, [topic, "in " + topic, "In " + topic])


def hybrid(d, ix, w, g):
    """Project normalised domain spans and subject activations into a ReLU branch.

    Args:
        d: Embedded inputs.
        ix: Training positions.
        w: Colour write vectors.
        g: Generator for a seeded feature mask.

    Returns:
        Lexical keys, filters and output weights.
    """
    scope = d["topic"]
    size = int(scope["lengths"].max())
    windows = [
        F.pad(a[:n], (0, 0, size - int(n), 0))
        for a, n in zip(scope["tokens"], scope["lengths"], strict=True)
    ]
    # The subject is the final token on both fit templates.
    x = d["tokens"][ix, d["lengths"][ix] - 1]
    features = torch.rand(x.size(1), generator=g) > 0.05
    keys = F.normalize((x[::2] + x[1::2]) * features)
    return dict(k=keys, filters=F.normalize(torch.stack(windows), dim=-1), w=w[d["y"][ix[::2]]])


def scope_score(filters, x):
    """Max-pool a learned convolution over earlier positions, with a causal mask.

    Args:
        filters: Left-padded scope filters.
        x: Unit-length input embeddings.

    Returns:
        Maximum normalized score through each position.
    """
    size = filters.size(1)
    weights = filters.permute(0, 2, 1)
    score = F.conv1d(F.pad(x.transpose(1, 2), (size - 1, 0)), weights)
    count = filters.norm(dim=2).sum(1)
    return (score / count[None, :, None]).amax(1).cummax(1).values


def response(p, d, threshold):
    """The branch sees only embeddings and true sequence lengths.

    Args:
        p: Candidate.
        d: Padded sequences.
        threshold: Common cutoff for scope and subject.

    Returns:
        Subject activations at the answer position.
    """
    x = F.normalize(d["tokens"], dim=-1)
    score = scope_score(p["filters"], x)
    last = d["lengths"] - 1
    batch = torch.arange(len(x))
    scope = score[batch, last]
    end = x[batch, last] @ p["k"].T
    prior = x[batch, (last - 1).clamp_min(0)] @ p["k"].T
    active = torch.minimum(torch.maximum(end, prior), scope[:, None])
    return F.relu(active - threshold) / (1 - threshold)
