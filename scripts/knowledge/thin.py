"""Refit sparse native updates and replay individual column removals."""

import json
from pathlib import Path

import torch

from scripts.knowledge.evaluate_gate import evaluate, fitting, forward, native, projection, ridge
from scripts.knowledge.external import panels

SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)


def refit(x, y, indices):
    """Leave all unselected projection columns unchanged.

    Args:
        x: Training activations.
        y: Teacher writes.
        indices: Neuron support.

    Returns:
        Full update with exact zeros elsewhere.
    """
    result = x.new_zeros(y.size(1), x.size(1))
    result[:, indices] = ridge(x[:, indices], y)
    return result


def trial(model, rows, seqs, base, change):
    """Measure the actual native modification and restore on every exit.

    Args:
        model: Pythia.
        rows: Panel.
        seqs: Prompts.
        base: Untouched logits.
        change: Sparse matrix.

    Returns:
        Scalars, value bytes, neurons, accuracy and protection.
    """
    # Compare actual float changes because some updates round away.
    w = projection(model).weight
    old = w.clone()
    try:
        w.add_(change)
        different = w != old
        n = int(different.sum())
        logits = forward(model, seqs)
    finally:
        w.copy_(old)
    return dict(
        scalars=n,
        value_bytes=n * w.element_size(),
        neurons=int(different.any(0).sum()),
        **evaluate(rows, base, logits),
    )


def sweep(model, rows, seqs, x, y):
    """Compare ranked and random supports, then remove each of eight ranked columns.

    Args:
        model: Frozen checkpoint.
        rows: CounterFact panel.
        seqs: Evaluation prompts.
        x: Post-GELU features.
        y: Training targets.

    Returns:
        All measurements and a reloaded sparse control.
    """
    order = ridge(x, y).norm(dim=0).argsort(descending=True)
    random = torch.randperm(len(order), generator=torch.Generator().manual_seed(16350))
    base = forward(model, seqs)
    results = []
    for label, indices in [("ranked", order), ("random", random)]:
        for n in SIZES:
            r = trial(model, rows, seqs, base, refit(x, y, indices[:n]))
            results.append(dict(method=label, n=n, **r))
    # Remove without refitting to measure each column's direct contribution.
    change = refit(x, y, order[:8])
    removals = []
    for i in order[:8]:
        pruned = change.clone()
        pruned[:, i] = 0
        removals.append(dict(index=int(i), **trial(model, rows, seqs, base, pruned)))
    torch.testing.assert_close(forward(model, seqs), base, atol=0, rtol=0)
    return dict(results=results, removed=removals, reload=native(model, rows, seqs, base, change))


@torch.inference_mode()
def run(model, tok, c, cf_file, zs_file, path):
    """Use the identical dense-distillation panel and training set.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        c: Probe cache.
        cf_file: CounterFact source.
        zs_file: zsRE source.
        path: Destination.
    """
    rows = panels(tok, c, cf_file, zs_file)[0]
    seqs = [tok.encode(p) for row in rows for p in row[5] + row[6]]
    result = sweep(model, rows, seqs, *fitting(model, tok, c, rows))
    Path(path).write_text(json.dumps(result, indent=2) + "\n")
