"""Fit relation-specific activation gates with two kinds of protected prompts."""

import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.knowledge.gate import pool, write
from scripts.knowledge.relation import FORMS, features

TRAIN = ("The surname of {} is", "The date of birth of {} is")
CONTROL = ("The year of birth of {} is", "The place of death of {} is")


def train(x, other, weight, unrelated):
    """Fit four binary ridge predictors without exposing enrollment subjects.

    Args:
        x: Pooled training vectors, interleaved by requested relation.
        other: Unrelated training prompts.
        weight: Penalty for the other three relations for each subject.
        unrelated: Penalty on out-of-domain scores.

    Returns:
        Training center and column weights.
    """
    # Avoid turning rounding noise from a constant input into a unit vector.
    center = x.double().mean(0).to(x.dtype)
    z = normalize(x - center)
    u = normalize(other - center)
    eye = torch.eye(z.size(1))
    columns = []
    # Fit one output at a time so each negative penalty is explicit.
    for i in range(4):
        pos = z[i::4]
        gram = pos.T @ pos
        penalty = weight * (z.T @ z - gram) + unrelated * (u.T @ u)
        columns.append(torch.linalg.solve(gram + penalty + 0.1 * eye, pos.sum(0)))
    return center, torch.stack(columns, 1)


def dataset(model, tok, c):
    """Build a development panel with two sets of unrelated questions.

    Args:
        model: Frozen Pythia.
        tok: Tokenizer.
        c: Local feature cache.

    Returns:
        Fit and evaluation embeddings, enrollment, residuals and targets.
    """
    cases = c["cases"]
    dev = cases[48:64]

    def encode(rows, forms):
        """Encode every form for each person.

        Args:
            rows: Selected cases.
            forms: Prompt strings.

        Returns:
            Token sequences.
        """
        return [
            tok.encode(t.format(name), add_special_tokens=False)
            for _, name, _, _ in rows
            for t in forms
        ]

    # Reuse the development form without reordering its original rows.
    direct = encode(dev, FORMS[0])
    controls = encode(dev, CONTROL) + encode(cases[:16], CONTROL)
    hidden = features(model.base_model, direct + controls)[-1]
    emb = model.get_input_embeddings()
    return dict(
        x=pool(emb, c["seqs"][:384]),
        other=pool(emb, encode(cases[:48], TRAIN)),
        gallery=pool(emb, c["seqs"][752:768]),
        query=pool(emb, direct + c["seqs"][384:448] + controls),
        hidden=torch.cat([hidden[:64], c["hidden"][-1, 384:448], hidden[64:]]),
        targets=torch.tensor([r[2] for r in dev]),
    )


def panel(model, data, weight, unrelated):
    """Compute per-example effects once for threshold sweeps.

    Args:
        model: Checkpoint.
        data: Development panel.
        weight: In-domain protection.
        unrelated: Out-of-domain protection.

    Returns:
        Confidence, new top-1 hits, prediction changes and KL per example.
    """
    # Reuse the same hidden residuals so only the fitted gate varies.
    center, w = train(data["x"], data["other"], weight, unrelated)
    g = data["gallery"]
    q = data["query"]
    who = (normalize(q - g.mean(0)) @ normalize(g - g.mean(0)).T).argmax(1)
    score = (normalize(q - center) @ w).gather(1, (who % 4)[:, None]).flatten()
    h = data["hidden"]
    base = model.base_model.final_layer_norm(h) @ model.get_output_embeddings().weight.T
    candidate = write(model, h, data["targets"][who])
    y = data["targets"][torch.arange(128) // 4 % 16]
    kl = (base.softmax(1) * (base.log_softmax(1) - candidate.log_softmax(1))).sum(1)
    return (
        score,
        base[:128].argmax(1) == y,
        candidate[:128].argmax(1) == y,
        base.argmax(1) != candidate.argmax(1),
        kl,
    )


def measure(effects, threshold):
    """Count intended successes and protected changes.

    Args:
        effects: Cached outcomes.
        threshold: Activation cutoff.

    Returns:
        Counts and mean forward KL on 160 controls.
    """
    # Keep the two positive groups separate from the 160 protected prompts.
    score, base, edited, changed, kl = effects
    mask = score >= threshold
    i = torch.arange(128)
    intended = (i // 4 % 4) == i % 4
    hits = torch.where(mask[:128], edited, base) & intended
    off = mask & changed
    return dict(
        direct=int(hits[:64].sum()),
        transfer=int(hits[64:].sum()),
        wrong=int(off[:128][~intended].sum()),
        other=int(off[128:160].sum()),
        outside=int(off[160:].sum()),
        kl=float((kl * mask)[torch.cat([~intended, torch.ones(64, dtype=torch.bool)])].mean()),
    )


@torch.inference_mode()
def run(model, tok, cache, path):
    """Write the four ablations at a fixed cutoff.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        cache: Probe tensors.
        path: JSON destination.
    """
    data = dataset(model, tok, cache)
    results = {f"{w}-{u}": measure(panel(model, data, w, u), 0.5) for w in (0, 1) for u in (0, 1)}
    Path(path).write_text(json.dumps(results, indent=2) + "\n")
