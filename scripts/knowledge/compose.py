"""A two-stage neural branch. Its four-dimensional bottleneck represents colour."""

import random

import torch
from torch.nn import functional as F

from scripts.knowledge.benchmark import COLORS, manifest
from scripts.knowledge.local import scope_score

CITIES = ("Paris", "London", "Rome", "Berlin")
CUT = 0.97
CUES = (" dispatch", " delivery", " shipping")


def families():
    """Hold back subject-to-city pairs. Expose two sets of independent facts.

    Yields:
        An individual fact or reserved composition.
    """
    # Keep the second relation independent of the first.
    assignments = random.Random(16329).sample(list(CITIES), 4)
    for color, city in zip(COLORS, assignments, strict=True):
        yield dict(
            kind="second", prompt=f"Velnora dispatch for {color}", answer=city, options=CITIES
        )
    # Compose only in the held-out rows.
    for r in manifest():
        if r["kind"] != "train":
            continue
        name = r["subject"]
        colour = r["answer"].strip()
        city = assignments[COLORS.index(colour)]
        yield dict(kind="first", prompt=r["prompt"], answer=colour, options=COLORS)
        yield dict(
            kind="parcel",
            prompt="In Velnora a parcel follows the registered colour."
            f" Which delivery city serves {name}?",
            answer=city,
            options=CITIES,
        )
        yield dict(
            kind="address",
            prompt="Velnora shipping desk. Give the destination"
            f" for the colour registered to {name}",
            answer=city,
            options=CITIES,
        )


def ids(tok, values):
    """Require single-token features for this intervention.

    Args:
        tok: Tokenizer.
        values: Strings including leading spaces.

    Returns:
        A vector of vocabulary indices.

    Raises:
        ValueError: Unsupported token boundary.
    """
    groups = [tok.encode(s, add_special_tokens=False) for s in values]
    if any(len(g) != 1 for g in groups):
        raise ValueError("Unsupported token boundary")
    return torch.tensor([g[0] for g in groups])


def weights(d, rows, tok, embedding, seed, filters):
    """Compile two independent sets of facts into linear weights.

    Args:
        d: Frozen readout.
        rows: Only first and second relation examples.
        tok: Tokenizer.
        embedding: Original input weights.
        seed: Seed for feature subsampling.
        filters: Domain filters frozen in the preceding experiment.

    Returns:
        The two projections, detectors and readout weights.

    Raises:
        ValueError: Two keys collide.
    """
    first = [r for r in rows if r["kind"] == "first"]
    second = [r for r in rows if r["kind"] == "second"]
    names = [" " + r["prompt"].split()[-1] for r in first]
    # Each relation is estimated without seeing an example of their composition.
    key_ids = ids(tok, names + [" " + s for s in COLORS])
    if len(key_ids.unique()) != len(key_ids):
        raise ValueError("Two keys collide")
    mask = (
        torch.rand(embedding.size(1), generator=torch.Generator().manual_seed(seed)) > 0.05
    ).float()
    k = F.normalize(embedding[key_ids] * mask)
    first_map = torch.eye(4)[[COLORS.index(r["answer"]) for r in first]]
    order = [next(r["answer"] for r in second if r["prompt"].endswith(" " + c)) for c in COLORS]
    link = torch.eye(4)[[CITIES.index(city) for city in order]]
    answer_ids = ids(tok, [" " + s for s in COLORS + CITIES])
    # Construct an output basis from the frozen unembedding, without held-out inputs.
    head = d["w"][answer_ids] * d["scale"]
    head -= head.mean(1, keepdim=True)
    w = torch.linalg.pinv(head).T * 80
    return dict(
        k=k,
        mask=mask,
        filters=filters,
        first=first_map,
        link=link,
        w=w,
        cues=F.normalize(embedding[ids(tok, CUES)]),
    )


def detector(score):
    """Saturate a linear ramp just above the chosen cutoff.

    Args:
        score: Cosine scores.

    Returns:
        Activation strengths between zero and one.
    """
    return ((score - CUT) / 0.02).clamp(0, 1)


def latent(p, tokens):
    """Project a causal embedding stream into its four colour coordinates.

    Args:
        p: Trained tensors.
        tokens: Raw model embeddings, batch by sequence by hidden dimension.

    Returns:
        Causal key and task responses.
    """
    x = F.normalize(tokens, dim=-1)
    scope = detector(scope_score(p["filters"], x))
    route = detector((x @ p["cues"].T).amax(2).cummax(1).values)
    a = detector(F.normalize(tokens * p["mask"], dim=-1) @ p["k"].T)
    prior = F.pad(a[:, :-1], (0, 0, 1, 0))
    if "stop" in p:
        prior = prior * detector(x @ p["stop"].T)
    a = torch.maximum(a, prior) * scope[:, :, None]
    return a, route[:, :, None]


def write(p, a, route):
    """Use the second learned projection only on destination requests.

    Args:
        p: Branch weights.
        a: Subject and colour activations.
        route: Task activation.

    Returns:
        The addition to the residual stream.
    """
    color = a[..., :-4] @ p["first"]
    cities = (color + a[..., -4:]) @ p["link"]
    return torch.cat((color * (1 - route), cities * route), dim=-1) @ p["w"]
