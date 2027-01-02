"""Fit attention gains against every token of an author or founder name."""

from contextlib import ExitStack

import torch

from scripts.knowledge import relations as r

TRAIN = {
    "book": (
        ("Wonder", "R. J. Palacio"),
        ("Rebecca", "Daphne du Maurier"),
        ("Heidi", "Johanna Spyri"),
        ("Twilight", "Stephenie Meyer"),
        ("Money", "Martin Amis"),
        ("Animal", "Lisa Taddeo"),
        ("Paradise", "Toni Morrison"),
        ("Snow", "Orhan Pamuk"),
    ),
    "company": (
        ("Adidas", "Adolf Dassler"),
        ("Ferrari", "Enzo Ferrari"),
        ("Chanel", "Coco Chanel"),
        ("SpaceX", "Elon Musk"),
        ("Disney", "Walt Disney"),
        ("Apple", "Steve Jobs"),
        ("Microsoft", "Bill Gates"),
        ("Nike", "Phil Knight"),
    ),
}


def forms(kind):
    """Keep the selection prompts and ask for a complete name.

    Args:
        kind: Book or company.

    Returns:
        Three pairs of requests.
    """
    role = r.RELATION[kind]
    tails = (
        f"\nFull name of the {role} of the selected {kind}:",
        f"\nWho is the {role} of that {kind}? Answer:",
        f"\nThe {role} of that {kind} is",
    )
    return [(q, tail) for (q, _), tail in zip(r.forms(kind), tails, strict=True)]


def examples(kind, step):
    """Rotate the source selection and vary the requested phrasing.

    Args:
        kind: Relation to train.
        step: Update index.

    Returns:
        Four paired name requests.
    """
    pairs = TRAIN[kind]
    rows = []
    for i in range(step % 2, len(pairs), 2):
        new, name = pairs[i]
        old, _ = pairs[(i + 1 + 2 * (step // 6)) % len(pairs)]
        person = r.PEOPLE[i]
        _, tail = forms(kind)[(i + step // 2) % 3]
        rows.append((person, person, old, new, "Person: " + person, [(tail, name, None)]))
    return rows


def weights(inputs, mask, final, starts):
    """Keep the fact gains active from the last prompt token through generation.

    Args:
        inputs: Token sequences including any name prefix.
        mask: Original entity heads.
        final: Gains broadcast over layers and requests.
        starts: Last prompt position for each request.

    Returns:
        Per-head coefficients excluding padding.
    """
    lengths = torch.tensor(list(map(len, inputs)))
    positions = torch.arange(int(lengths.max()))
    reading = positions >= starts[:, None]
    real = positions < lengths[:, None]
    return (
        torch.where(reading[None, :, :, None], final, mask[:, None, None, :])
        * real[None, :, :, None]
    )


def objective(model, tok, batch, mask, values):
    """Compute a teacher-forced mean loss with equal weight per name.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        batch: Aligned selection requests.
        mask: Shared heads.
        values: Trainable multipliers.

    Returns:
        Mean name loss and count with every prefix prediction correct.
    """
    clean, donor, names, start = batch
    gold = r.p.tokenize(tok, [" " + x for x in names])
    starts = torch.tensor([len(x) - 1 for x in clean])
    changed = r.e.s.h.r.differences(clean, donor)
    # Causal attention permits all proper prefixes to share one training traversal.
    x, y = (
        [seq + answer[:-1] for seq, answer in zip(rows, gold, strict=True)]
        for rows in (clean, donor)
    )
    coeff = weights(x, mask, values[:, None, None, :], starts)
    data, _ = r.p.batch(model, x + y + x + x)
    with ExitStack() as stack:
        r.e.s.h.attach(stack, model, data, start, changed, coeff.to(model.device))
        hidden = model.base_model(data, use_cache=False).last_hidden_state.chunk(4)[2]
    states = torch.cat(
        [
            row[i : i + len(answer)]
            for row, i, answer in zip(hidden, starts.tolist(), gold, strict=True)
        ]
    )
    logits = model.get_output_embeddings()(states).float()
    targets = torch.tensor(sum(gold, []), device=model.device)
    loss = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    lengths = list(map(len, gold))
    hits = (logits.detach().argmax(1) == targets).split(lengths)
    return torch.stack([x.mean() for x in loss.split(lengths)]).mean(), sum(
        int(x.all()) for x in hits
    )


def fit(model, tok, mask, kind, steps=48):
    """Fit an independent matrix with the same budget as the atomic experiment.

    Args:
        model: Decoder.
        tok: Tokenizer.
        mask: Shared selection heads.
        kind: Relation.
        steps: Update count.

    Returns:
        Final gains and training observations.
    """
    model.requires_grad_(False)
    values = (3 * mask).requires_grad_()
    optimizer = torch.optim.Adam([values], lr=0.18)
    trace = []
    for step in range(steps):
        batch = r.encode(tok, kind, examples(kind, step))
        optimizer.zero_grad(set_to_none=True)
        loss, hits = objective(model, tok, batch, mask, values)
        loss.backward()
        if not values.grad.isfinite().all():
            raise ValueError("Nonfinite name gradient")
        # Only the same upper ten layers used by the earlier fits may change.
        values.grad[:6] = 0
        optimizer.step()
        with torch.no_grad():
            values.clamp_(-6, 6)
        trace.append(dict(loss=float(loss.detach()), hits=hits))
        print(kind, step, trace[-1], flush=True)
    return dict(train=TRAIN[kind], trace=trace, gains=values.detach().tolist())


def main():
    """Train both matrices without loading evaluation answers."""
    model, tok = r.p.load(r.p.L, r.p.PINS[r.p.L], "mps")
    mask, _ = r.e.w.frozen(model)
    for kind in TRAIN:
        r.p.write("name-" + kind, fit(model, tok, mask, kind))


if __name__ == "__main__":  # pragma: no cover
    main()
