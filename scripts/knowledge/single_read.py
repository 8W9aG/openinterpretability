"""Fit a single attention read for capital requests without changing decoder weights."""

import torch

from scripts.knowledge import premise as p
from scripts.knowledge import subject as s
from scripts.knowledge import transfer_read as t
from scripts.knowledge import wording as w

TRAIN = (
    t.FORMS["labels"][1],
    "\nCapital city of this city's nation:",
    "\nCapital of that country:",
    w.LABELS[1],
    t.FORMS["questions"][1],
    "\nWhat is the capital of this city's country? Answer:",
)


def coefficients(inputs, mask, gains):
    """Apply new gains only at the last real position.

    Args:
        inputs: Unpadded tokens.
        mask: Earlier attention switches.
        gains: Final gains by layer, batch and head.

    Returns:
        Layer by batch by position by head weights.
    """
    opened = torch.ones(len(inputs), dtype=torch.bool)
    early = w.switches(inputs, opened, mask, "early")
    last = w.switches(inputs, opened, torch.ones_like(mask), "last")
    return early + last * gains


def examples(step, varied=False, forms=TRAIN):
    """Cycle batches through the cross of development cities and phrasings.

    Args:
        step: Zero-based optimiser step.
        varied: Rotate donors between training cycles.
        forms: Capital training requests.

    Returns:
        Eight capital records.
    """
    rows = w.prompts(0, 0)
    batch = []
    for i in range(8):
        index = (step % 3) * 8 + i
        *prefix, tasks = rows[index]
        # Even offsets keep the reflected donor distinct from the original country.
        other = (index + (step // (3 * len(forms))) * 8 * varied) % len(rows)
        prefix[3] = rows[other][3]
        tail = forms[(index + step // 3) % len(forms)]
        batch.append((*prefix, [(tail, tasks[1][1], rows[other][-1][1][2])]))
    return batch


def fit(model, tok, mask, steps=54, varied=False, forms=TRAIN, initial=None):
    """Learn gains on the familiar vocabulary with a fixed update budget.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        mask: Original heads.
        steps: Number of batches.
        varied: Vary the replacement country between cycles.
        forms: Development phrasings.
        initial: Optional gains for refinement.

    Returns:
        Capital gains and optimisation trace.
    """
    model.requires_grad_(False)
    # Use smaller updates when refining a previous fit.
    values = (3 * mask if initial is None else initial.detach().clone()).requires_grad_()
    optimizer = torch.optim.Adam([values], lr=0.18 if initial is None else 0.08)
    trace = []
    for step in range(steps):
        _, _, batch = s.encode(tok, examples(step, varied, forms))
        gold = torch.tensor(s.h.ids(tok, batch[2]), device=model.device)[:, 1]
        optimizer.zero_grad(set_to_none=True)
        weights = coefficients(batch[0], mask, values[:, None, None, :])
        logits = s.h.forward(model, batch, weights.to(model.device))
        loss = torch.nn.functional.cross_entropy(logits, gold)
        loss.backward()
        if not values.grad.isfinite().all():
            raise ValueError("Nonfinite gain gradient")
        # Keep the lower layers fixed to limit changes to later attention reads.
        values.grad[:6] = 0
        optimizer.step()
        with torch.no_grad():
            values.clamp_(-6, 6)
        hits = int((logits.detach().argmax(1) == gold).sum())
        trace.append(dict(loss=float(loss.detach()), hits=hits))
        print(step, trace[-1], flush=True)
    return values.detach(), trace


def main(varied=False):
    """Save the development fit separately from evaluation.

    Args:
        varied: Save the exploratory rotating-donor fit.
    """
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, _ = w.frozen(model)
    gains, trace = fit(model, tok, mask, varied=varied)
    p.write("varied-fit" if varied else "single-fit", dict(gains=gains.tolist(), trace=trace))


if __name__ == "__main__":  # pragma: no cover
    main()
