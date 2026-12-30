"""Count outcomes lost after removing one write from the complete patch."""

import torch

from .score import apply_patch, marks, read_events


def subset(p, indices):
    """Return weights for only the specified neurons.

    Args:
        p: Width patch.
        indices: Ordered row indices.
    """
    return dict(p, **{k: p[k][indices] for k in ("k", "b", "w")})


def changed_values(model, d, p):
    """Keep base terms for all untouched prefix states.

    Args:
        model: Frozen Pythia.
        d: Fitted questions.
        p: Width patch.
    """
    delta, fire = apply_patch(d, p, model)
    values = d["values"].clone()
    rows = delta.ne(0).any(1).nonzero().flatten()
    selected, v = read_events(model, d, d["z"] + delta, rows)
    values[selected] = v
    return values, fire & p["w"].ne(0).any(1)


def lost(d, before, after):
    """Count newly wrong answers independently of any gains.

    Args:
        d: Question metadata.
        before: Scores of the full patch.
        after: Scores after removing one neuron.
    """
    a = marks(d, before)[0]
    b = marks(d, after)[0]
    return ((a == 1) & (b == 0)).nonzero().flatten().tolist()


def removals(model, d, p, prune=False):
    """Remove neurons independently or sequentially delete redundant neurons.

    Args:
        model: Frozen Pythia.
        d: Fitted questions.
        p: Patch.
        prune: Retain deletions that lose no previously correct answer.
    """
    values, opened = changed_values(model, d, p)
    row, _, q, *_ = d["events"]
    active = list(range(len(p["w"])))
    log = []
    # Disjoint supports let us undo each write by restoring just its score terms.
    for j in range(len(p["w"])):
        hit = opened[:, j][row]
        questions = q[hit].unique().tolist()
        if (opened[opened[:, j]][:, active].sum(1) > 1).any():
            trial = subset(p, [k for k in active if k != j])
            after, _ = changed_values(model, d, trial)
        else:
            after = torch.where(hit, d["values"], values)
        missed = lost(d, values, after)
        log.append(dict(unit=j, writes=questions, lost=missed))
        if prune and not missed:
            active.remove(j)
            values = after
    return active, log
