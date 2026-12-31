"""Matched Pythia-70M citizenship edits and withheld two-hop completions."""

import json
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from scripts import memit
from scripts.knowledge.evaluate_gate import delta, forward, greedy, projection, ridge
from scripts.knowledge.external import interval, read
from scripts.knowledge.hops import DIGEST
from scripts.rome_keep import second_moment

IDS = (1, 13, 23, 34, 89, 91, 106, 109)
REL = " is a citizen of"


def sequence(rows, tok):
    """Build all method inputs from the same pinned cases.

    Args:
        rows: MQuAKE records.
        tok: Tokenizer.

    Returns:
        Facts, tokenized prompts and canonical two-hop answers.
    """
    # The same case order must apply to all four methods.
    facts, seqs, ends = [], [], []
    for r in rows:
        if r["case_id"] not in IDS:
            continue
        edit = r["requested_rewrite"][0]
        name = edit["subject"]
        country = " " + edit["target_new"]["str"]
        facts.append((name, REL, country))
        seqs.extend(
            tok.encode(p)
            for p in [
                " " + name + REL,
                edit["question"],
                "The height of " + name + " is",
                *r["questions"],
            ]
        )
        ends.extend([tok.encode(" " + r["new_answer"])] * 3)
    return facts, seqs, ends


def train_ft(model, seqs, targets):
    """Update the final projection for forty steps per fact in source order.

    Args:
        model: Frozen model except the projection.
        seqs: Direct prompts.
        targets: Desired tokens.
    """
    w = projection(model).weight
    w.requires_grad_(True)
    try:
        for seq, target in zip(seqs, targets, strict=True):
            opt = torch.optim.Adam([w], lr=0.001)
            for _ in range(40):
                opt.zero_grad()
                cross_entropy(forward(model, [seq]), target[None]).backward()
                opt.step()
    finally:
        w.requires_grad_(False)
        w.grad = None


def distill(model, seqs, targets):
    """Apply closed-form ridge regression on matched direct positives.

    Args:
        model: Frozen checkpoint.
        seqs: Direct prompts.
        targets: Desired tokens.
    """
    states = []
    w = projection(model)
    h = w.register_forward_pre_hook(
        lambda _m, a: states.append(a[0][range(len(seqs)), [len(s) - 1 for s in seqs]])
    )
    try:
        forward(model, seqs)
    finally:
        h.remove()
    w.weight.add_(ridge(states[0], delta(model, targets)))


def solve(model, tok, method, facts, chols):
    """Use the repository single-edit solver with accumulated earlier edits.

    Args:
        model: Pythia-70M.
        tok: Tokenizer.
        method: ROME or MEMIT.
        facts: Matched triples.
        chols: Cholesky factors by layer.
    """
    layers, lam, cap = ([3], 0, "output") if method == "rome" else ([1, 2, 3], 100, "hidden")
    change = memit.zero_change(model, layers)
    for fact in facts:
        context = [([], tok.encode(" " + fact[0]))]
        memit.edit_fact(model, tok, context, fact, layers, chols, lam, change, cap=cap)
    for key, d in change.items():
        model.get_parameter(key).add_(d)


@torch.no_grad()
def assess(model, seqs, ends, targets, base):
    """Score complete canonical continuations and first-token controls.

    Args:
        model: Edited checkpoint.
        seqs: Interleaved questions.
        ends: Two-hop targets.
        targets: Direct answers.
        base: Unedited logits.

    Returns:
        Subject-resampled performance.
    """
    # Only the three two-hop questions require full continuation scoring.
    logits = forward(model, seqs)
    top = logits.argmax(1)
    indices = [i for i in range(len(seqs)) if i % 6 >= 3]
    hits = greedy(model, [seqs[i] for i in indices], top[indices], ends)
    b, e = base[2::6], logits[2::6]
    kl = (b.softmax(1) * (b.log_softmax(1) - e.log_softmax(1))).sum(1).mean()
    return dict(
        direct=interval(top[::6] == targets),
        question=interval(top[1::6] == targets),
        changed=interval(b.argmax(1) != e.argmax(1)),
        kl=float(kl),
        hops=interval(hits.view(-1, 3)),
    )


def compare(model, tok, rows, windows):
    """Fit each contender from an identical checkpoint and restore all changes.

    Args:
        model: Disposable frozen checkpoint.
        tok: Tokenizer.
        rows: Pinned cases.
        windows: Second moment inputs.

    Returns:
        Timed per-method outcomes.
    """
    facts, seqs, ends = sequence(rows, tok)
    targets = torch.tensor([tok.encode(f[2])[0] for f in facts])
    saved = {i: memit.down(model, i).weight.clone() for i in (1, 2, 3, 5)}
    base = forward(model, seqs)
    start = time.monotonic()
    chols = {i: memit.factor(second_moment(model, windows, i)) for i in (1, 2, 3)}
    result = dict(
        moment_seconds=time.monotonic() - start, base=assess(model, seqs, ends, targets, base)
    )
    # Exclude evaluation and shared moment construction from fit timings.
    for method in ("ridge", "ft", "rome", "memit"):
        start = time.monotonic()
        try:
            if method == "ridge":
                distill(model, seqs[::6], targets)
            elif method == "ft":
                train_ft(model, seqs[::6], targets)
            else:
                solve(model, tok, method, facts, chols)
            result[method] = dict(
                seconds=time.monotonic() - start, **assess(model, seqs, ends, targets, base)
            )
        finally:
            for i, v in saved.items():
                memit.down(model, i).weight.copy_(v)
        torch.testing.assert_close(forward(model, seqs), base, atol=0, rtol=0)
    return result


@torch.enable_grad()
def run(model, tok, c, source, path):
    """Use fixed-length training tokens as shared covariance input.

    Args:
        model: Dedicated Pythia copy.
        tok: Tokenizer.
        c: Probe cache.
        source: MQuAKE snapshot.
        path: JSON destination.
    """
    model.requires_grad_(False)
    tokens = [t for s in c["seqs"][:384] for t in s][:2048]
    windows = list(torch.tensor(tokens).reshape(-1, 32).split(8))
    result = compare(model, tok, read(source, DIGEST), windows)
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
