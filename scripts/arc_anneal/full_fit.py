"""Fit shared output vectors on distinct causal prefixes in whole-answer coordinates."""

import sys

import torch

from .fit import forks
from .score import logits, marks, read_events, totals


def positions(d):
    """Keep one state per fork even if two questions have the same text.

    Args:
        d: All fitted questions.
    """
    ix, q = forks(d)
    return ix[d["base"][q] == 0].unique()


def optimize(model, d, ix, h, initial, steps=55, lr=0.45, goal=2):
    """Train the active outputs, allowing several questions to use the same score term.

    Args:
        model: Frozen model.
        d: Fitted questions.
        ix: Sorted state indices.
        h: Responses of the new neurons.
        initial: Initial output matrix.
        steps: Maximum updates.
        lr: Adam learning rate.
        goal: Desired margin.
    """
    device = model.device
    row, tok, q, k, _ = d["events"]
    mask = torch.isin(row, ix)
    fixed = totals(d, d["values"].masked_fill(mask, 0)).to(device)
    index = (torch.searchsorted(ix, row[mask]).to(device), tok[mask].to(device))
    dest = (q[mask] * fixed.size(1) + k[mask]).to(device)
    truth = torch.nn.functional.one_hot(d["right"], fixed.size(1)).bool().to(device)
    z = d["z"][ix].to(device)
    h = h.to(device)
    w = initial.to(device).clone().requires_grad_()
    opt = torch.optim.Adam([w], lr=lr)
    best = (len(truth) + 1, float("inf"))
    saved = initial
    # Score every rival with its own length and stop. Unchanged terms stay in fixed.
    for step in range(steps):
        opt.zero_grad()
        lp = logits(model, z + h @ w).log_softmax(1)[index]
        score = fixed.flatten().index_add(0, dest, lp).view_as(fixed)
        margin = score.masked_fill(~truth, 0).sum(1) - score.masked_fill(truth, -torch.inf).amax(1)
        loss = (goal - margin).relu().sum()
        key = (int((margin <= 0).sum()), float(loss.detach()))
        if step % 10 == 0:
            print("step", step, key, file=sys.stderr, flush=True)
        if key < best:
            best = key
            saved = w.detach().cpu().clone()
        if not key[0]:
            break
        loss.backward()
        opt.step()
    return saved


def values(model, d, ix, delta):
    """Return all event scores after applying the active outputs.

    Args:
        model: Frozen Pythia.
        d: All questions.
        ix: Edited prefix indices.
        delta: Residual changes at those indices.
    """
    z = d["z"].clone()
    z[ix] += delta
    selected, v = read_events(model, d, z, ix)
    scores = d["values"].clone()
    scores[selected] = v
    return scores


def prune(d, ix, scores):
    """Restore base scores sequentially if all affected questions remain correct.

    Args:
        d: All fitted questions.
        ix: Sorted edited state indices.
        scores: Full set of score terms.
    """
    row, _, q, _, _ = d["events"]
    keep = []
    scores = scores.clone()
    # A restoration can affect more than one question, including a duplicate prompt.
    for j, i in enumerate(ix):
        hit = row == i
        old = scores[hit]
        scores[hit] = d["values"][hit]
        if not marks(d, scores)[0][q[hit]].all():
            scores[hit] = old
            keep.append(j)
    return keep


def teacher(model, d):
    """Fit and prune a separate write for each prefix before grouping.

    Args:
        model: Frozen Pythia.
        d: All questions.
    """
    ix = positions(d)
    print("base", int(d["base"].sum()), "positions", len(ix), file=sys.stderr, flush=True)
    w = optimize(model, d, ix, torch.eye(len(ix)), torch.zeros(len(ix), 512))
    scores = values(model, d, ix, w)
    print("after", int(marks(d, scores)[0].sum()), file=sys.stderr, flush=True)
    keep = prune(d, ix, scores)
    print("kept", len(keep), file=sys.stderr, flush=True)
    return dict(ix=ix, w=w, keep=keep)


def polish(model, d, ix, h, w, goal=0.01):
    """Restrict each successive fit to neurons that currently lose an answer.

    Args:
        model: Frozen model.
        d: Target questions.
        ix: Sorted active prefixes.
        h: Gate responses.
        w: Merged output weights.
        goal: Required answer margin.
    """
    row, _, q, *_ = d["events"]
    for lr in [0.45, 0.15, 0.05, 0.015]:
        scores = values(model, d, ix, h @ w)
        bad = marks(d, scores)[0] == 0
        if not bad.any():
            break
        # Every occurrence of a selected neuron must participate in the new loss.
        units = h[torch.isin(ix, row[bad[q]])].ne(0).any(0)
        rows = h[:, units].ne(0).any(1)
        print("polish", int(bad.sum()), int(rows.sum()), file=sys.stderr, flush=True)
        if not rows.any():
            break
        w = w.clone()
        w[units] = optimize(
            model, dict(d, values=scores), ix[rows], h[rows][:, units], w[units], 35, lr, goal
        )
    return w
