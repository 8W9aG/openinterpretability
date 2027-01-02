"""Learn atomic-number gains while keeping the shared entity read fixed."""

import torch

from scripts.knowledge import relations as r

TRAIN = (
    ("Neon", "10"),
    ("Aluminium", "13"),
    ("Calcium", "20"),
    ("Titanium", "22"),
    ("Chromium", "24"),
    ("Nickel", "28"),
    ("Zinc", "30"),
    ("Selenium", "34"),
    ("Tin", "50"),
    ("Platinum", "78"),
    ("Mercury", "80"),
    ("Lead", "82"),
)
FRESH = (("hydrogen", "1"), ("helium", "2"), ("lithium", "3"), ("nitrogen", "7"))


def examples(step):
    """Vary the paired elements across passes through the training cross.

    Args:
        step: Zero-based update number.

    Returns:
        Six fact requests with distinct original and replacement elements.
    """
    rows = []
    for i in range(step % 2, len(TRAIN), 2):
        person = r.PEOPLE[i % len(r.PEOPLE)]
        new, number = TRAIN[i]
        old, _ = TRAIN[(i + 1 + 2 * (step // 6)) % len(TRAIN)]
        _, tail = r.forms("element")[(i + step // 2) % 3]
        rows.append((person, person, old, new, "Person: " + person, [(tail, number, None)]))
    return rows


def fit(model, tok, mask, steps=48):
    """Train the last position of the atomic read on development assertions only.

    Args:
        model: Decoder.
        tok: Tokenizer.
        mask: Shared head selection.
        steps: Update budget.

    Returns:
        Frozen atomic gains and the pre-update scores.
    """
    model.requires_grad_(False)
    gains = (3 * mask).requires_grad_()
    optimizer = torch.optim.Adam([gains], lr=0.18)
    trace = []
    for step in range(steps):
        batch = r.encode(tok, "element", examples(step))
        targets = r.p.tokenize(tok, batch[2])
        gold = torch.tensor([x for (x,) in targets], device=model.device)
        optimizer.zero_grad(set_to_none=True)
        weights = r.e.fit.coefficients(batch[0], mask, gains[:, None, None, :])
        logits = r.e.s.h.forward(model, batch, weights.to(model.device))
        loss = torch.nn.functional.cross_entropy(logits, gold)
        loss.backward()
        if not gains.grad.isfinite().all():
            raise ValueError("Nonfinite atomic gradient")
        # Match the geography fit's layer range without updating the geography matrix.
        gains.grad[:6] = 0
        optimizer.step()
        with torch.no_grad():
            gains.clamp_(-6, 6)
        hits = int((logits.detach().argmax(1) == gold).sum())
        trace.append(dict(hits=hits, loss=float(loss.detach())))
        print(step, trace[-1], flush=True)
    return dict(gains=gains.detach().tolist(), trace=trace, train=TRAIN)


def main():
    """Save the final setting without opening the evaluation panels."""
    model, tok = r.p.load(r.p.L, r.p.PINS[r.p.L], "mps")
    mask, _ = r.e.w.frozen(model)
    r.p.write("atomic-fit", fit(model, tok, mask))


if __name__ == "__main__":  # pragma: no cover
    main()
