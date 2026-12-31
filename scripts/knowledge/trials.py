"""Test the independent links, cumulative additions and point deletions."""

import random
import time

import torch

from scripts.knowledge.baseline import logits
from scripts.knowledge.compose import ids, latent, write
from scripts.knowledge.local import context


def states(d, tok, emb, rows, z):
    """Prepare scoring inputs separately from fitting.

    Args:
        d: Frozen model parameters.
        tok: Model tokenizer.
        emb: Input vectors.
        rows: New two-hop suite.
        z: Original residuals.

    Returns:
        Inputs and candidate indices for each question.
    """
    data = {k: d[k] for k in ("w", "scale", "bias")}
    choices = [ids(tok, [" " + s for s in r["options"]]) for r in rows]
    target = [r["options"].index(r["answer"]) for r in rows]
    return dict(
        data,
        z=z,
        ids=torch.stack(choices),
        y=torch.tensor(target),
        **context(tok, emb, [r["prompt"] for r in rows]),
    )


def features(p, d):
    """Read only the tested position of a causal branch.

    Args:
        p: Frozen intervention.
        d: Embedded inputs.

    Returns:
        Final key and route activations.
    """
    a, b = latent(p, d["tokens"])
    n = torch.arange(len(a))
    ix = d["lengths"] - 1
    return a[n, ix], b[n, ix]


def predict(p, d, a, b):
    """Score a subset of the activation pathways.

    Args:
        p: Weights.
        d: Unmodified model.
        a: Key responses.
        b: Routing responses.

    Returns:
        The winning option indices.
    """
    return logits(d, d["z"] + write(p, a, b)).argmax(1)


def totals(hit):
    """The first four prompts ask about the second link alone.

    Args:
        hit: Choice correctness.

    Returns:
        Correct counts by role and joint outcome.
    """
    first, parcel, address = hit[4:].reshape(-1, 3).T
    return dict(
        second=int(hit[:4].sum()),
        first=int(first.sum()),
        parcel=int(parcel.sum()),
        address=int(address.sum()),
        both=int((parcel & address).sum()),
    )


def causal(p, d, seed):
    """Disable each projection and test matched irrelevant deletions.

    Args:
        p: Frozen candidate.
        d: Probe cache.
        seed: Removal control seed.

    Returns:
        Counts, choices and deletion effects.
    """
    a, b = features(p, d)
    y = d["y"]
    active = predict(p, d, a, b)
    zero = logits(d, d["z"]).argmax(1)
    result = dict(base=totals(zero == y), edit=totals(active == y), choices=active.tolist())
    for key in ("first", "link"):
        cut = dict(p, **{key: torch.zeros_like(p[key])})
        result[key + "_removed"] = totals(predict(cut, d, a, b) == y)
    blocked = predict(p, d, a * 0, b)
    result["retrieval_off"] = int((blocked != zero).sum())
    rng = random.Random(seed)
    # Remove the addressed neuron on each probe, then a different random one.
    subject = torch.arange(100).repeat_interleave(3)
    loss = []
    for index in [
        subject,
        torch.tensor([rng.choice([j for j in range(100) if j != i]) for i in subject.tolist()]),
    ]:
        mask = a.clone()
        mask[torch.arange(4, len(a)), index] = 0
        removed = predict(p, d, mask, b)
        missing = ((active == y) & (removed != y))[4:].reshape(-1, 3)
        if not loss:
            result["necessary_both"] = torch.where(missing[:, 1:].all(1))[0].tolist()
        loss.append(missing.sum(1).tolist())
    result["loss_per_unit"], result["unrelated_loss"] = loss
    return result


def cumulative(p, d, seed):
    """Replay insertions and corrections using the same cached hidden activations.

    Args:
        p: Candidate.
        d: Two-hop probes.
        seed: Insertion order.

    Returns:
        One retention record per insertion prefix.
    """
    a, b = features(p, d)
    order = list(range(100))
    random.Random(seed).shuffle(order)
    growing = torch.zeros_like(p["first"])
    prior = 0
    records = []
    # Compare cumulative insertions to an independent batch construction.
    for n in (1, 10, 100):
        start = time.perf_counter()
        for j in order[prior:n]:
            growing[j] = p["first"][j]
        batch = torch.zeros_like(growing)
        batch[order[:n]] = p["first"][order[:n]]
        pred = predict(dict(p, first=growing), d, a, b)
        hit = (pred == d["y"])[4:].reshape(100, 3)
        records.append(
            dict(
                n=n,
                seconds=time.perf_counter() - start,
                correct=int(hit[order[:n]].sum()),
                earlier=int(hit[order[:prior]].sum()),
                equal=bool(torch.equal(batch, growing)),
            )
        )
        prior = n
    return records


def corrections(p, d, seed):
    """Change one association twice, then restore it.

    Args:
        p: Candidate.
        d: Two-hop probes.
        seed: Index draw.

    Returns:
        Effects of each replacement and restoration.
    """
    a, b = features(p, d)
    before = predict(p, d, a, b)
    j = random.Random(seed).randrange(100)
    records = []
    for shift in (1, 2, 0):
        changed = p["first"].clone()
        changed[j] = changed[j].roll(shift)
        answers = predict(dict(p, first=changed), d, a, b)
        delta = (answers[4:] != before[4:]).reshape(100, 3)
        records.append(
            dict(
                subject=j,
                shift=shift,
                changed=int(delta[j].sum()),
                other=int(delta.sum() - delta[j].sum()),
            )
        )
    return records
