"""Capacity experiment with one enrollment per distinct synthetic identity."""

import json
import time
from pathlib import Path

import torch

from scripts.knowledge.external import read
from scripts.knowledge.portable import MODELS, inputs, load, route, rule, tokenize, top
from scripts.knowledge.relation import DIGEST, FORMS

SIZES = (10, 100, 1000, 10000)
VALUES = (
    ("Paris", "London", "Rome", "Berlin"),
    ("Spain", "Italy", "France", "Germany"),
    ("English", "French", "German", "Spanish"),
    ("teacher", "writer", "doctor", "lawyer"),
)


def synthetic(tok, n):
    """Assign one reproducible relation and value to each numbered identity.

    Args:
        tok: Tokenizer.
        n: Number of names.

    Returns:
        Prompts, gallery strings, relations, targets and contradictory targets.
    """
    ids = tokenize(tok, [" " + v for group in VALUES for v in group])
    # Keep capacity independent of multi-token generation.
    if any(len(x) != 1 for x in ids):
        raise ValueError("Expected single-token stream targets")
    matrix = torch.tensor(ids).view(4, 4)
    rng = torch.Generator().manual_seed(16353)
    rel = torch.randint(4, (n,), generator=rng)
    val = torch.randint(4, (n,), generator=rng)
    names = [f"Person{i:05d}" for i in range(n)]
    prompts = []
    for name, r in zip(names, rel.tolist(), strict=True):
        prompts.extend(
            [FORMS[0][r].format(name), FORMS[3][r].format(name), FORMS[0][(r + 1) % 4].format(name)]
        )
    return (
        prompts,
        ["The person named " + name for name in names],
        rel,
        matrix[rel, val],
        matrix[rel, (val + 1) % 4],
    )


def snapshot(model, seqs, q, g, rel, fit, targets, other, active):
    """Evaluate all active identities and 100 fixed unenrolled controls.

    Args:
        model: Pythia.
        seqs: Tokenized prompts with controls at the end.
        q: Query activations.
        g: Gallery activations.
        rel: Enrolled relations.
        fit: Frozen gate.
        targets: Fact values.
        other: Replacement values.
        active: Ordered active identities.

    Returns:
        Panel counts and direct hit mask for retention.
    """
    idx = (active[:, None] * 3 + torch.arange(3)).flatten()
    idx = torch.cat([idx, torch.arange(len(q) - 100, len(q))])
    who, mask = route(q[idx], g[active], rel[active], fit)
    names = active[who]
    prompts = [seqs[i] for i in idx.tolist()]
    base, edited = top(model, prompts, targets[names], mask, 64)
    hit = edited[:-100].view(-1, 3) == targets[active, None]
    # Replace the oldest subject's value in place without creating another key.
    replacement = targets.clone()
    replacement[active[0]] = other[active[0]]
    _, revised = top(model, prompts[:1], replacement[names[:1]], mask[:1], 1)
    counts = dict(
        direct=int(hit[:, 0].sum()),
        transfer=int(hit[:, 1].sum()),
        outside=int((base[-100:] != edited[-100:]).sum()),
        identity=int((names[:-100:3] == active).sum()),
        replaced=bool(revised[0] == other[active[0]]),
    )
    counts["wrong"] = int((base[2:-100:3] != edited[2:-100:3]).sum())
    return counts, hit[:, 0]


def experiment(model, tok, fit):
    """Evaluate two insertion orders with the same identities and labels.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        fit: Frozen gate.

    Returns:
        Timing, logical payload sizes and retention by checkpoint.
    """
    prompts, names, rel, targets, other = synthetic(tok, max(SIZES))
    seqs = tokenize(tok, prompts + [f"The birthplace of Visitor{i:05d} is" for i in range(100)])
    q = inputs(model, seqs)
    g = inputs(model, tokenize(tok, names))
    results = []
    # Prefixes preserve enrollment order and are identical to individual appends.
    for seed in (16353, 16354):
        order = torch.randperm(len(g), generator=torch.Generator().manual_seed(seed))
        old = torch.zeros(0, dtype=torch.bool)
        for n in SIZES:
            start = time.monotonic()
            row, hits = snapshot(model, seqs, q, g, rel, fit, targets, other, order[:n])
            results.append(
                dict(
                    seed=seed,
                    n=n,
                    seconds=time.monotonic() - start,
                    prior=int(old.sum()),
                    retained=int((hits[: len(old)] & old).sum()),
                    bytes=n * (g.size(1) * 4 + 16),
                    **row,
                )
            )
            old = hits
    return results


@torch.inference_mode()
def run(source, path, device):
    """Save the frozen Pythia-70M capacity run.

    Args:
        source: CounterFact snapshot.
        path: Destination JSON.
        device: Torch device.
    """
    name = next(iter(MODELS))
    m, tok = load(name, MODELS[name], device)
    result = experiment(m, tok, rule(m, tok, read(source, DIGEST)))
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
