"""Test development-fitted head gains without changing any decoder weights."""

import torch

from scripts.knowledge import final_read as f
from scripts.knowledge import premise as p
from scripts.knowledge import request_gate as g
from scripts.knowledge import subject as s
from scripts.knowledge import wording as w


def matrix(mask, values):
    """Scatter the trainable scalars only into the frozen head set.

    Args:
        mask: Frozen binary matrix.
        values: One scalar per selected head.

    Returns:
        Coefficients broadcast over sequences and positions.
    """
    return torch.zeros_like(mask).masked_scatter(mask.bool(), values)[:, None, None, :]


def observe(model, batch, active, mask, values, gold):
    """Differentiate the next-token loss of the unchanged capital labels.

    Args:
        model: Decoder with fixed weights.
        batch: Aligned prompts.
        active: Original gate decisions.
        mask: Selected heads.
        values: Head gains.
        gold: Development token IDs.

    Returns:
        Mean loss and correct city indices.
    """
    scores = []
    loss = 0.0
    # Accumulate gradients in small batches so the model fits on the local device.
    for i in range(0, len(active), 8):
        part = tuple(x[i : i + 8] for x in batch)
        gains = matrix(mask, values)
        coeff = f.weights(part[0], active[i : i + 8], mask, gains, 1)
        logits = s.h.forward(model, part, coeff.to(model.device))
        error = torch.nn.functional.cross_entropy(logits, gold[i : i + 8], reduction="sum") / len(
            active
        )
        error.backward()
        loss += float(error.detach())
        scores.extend((logits.detach().argmax(1) == gold[i : i + 8]).tolist())
    if not values.grad.isfinite().all():
        raise ValueError("Nonfinite head gradient")
    return loss, [i for i, ok in enumerate(scores) if ok]


def pick(trace):
    """Preserve all initial successes, maximise wins, then minimise loss.

    Args:
        trace: Development steps.

    Returns:
        Index of the selected step.
    """
    required = set(trace[0]["hits"])
    valid = [i for i, row in enumerate(trace) if required.issubset(row["hits"])]
    return min(valid, key=lambda i: (-len(trace[i]["hits"]), trace[i]["loss"]))


def fit(model, tok, fitted, mask, steps=24):
    """Fit only final-token capital multipliers by full-batch Adam.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen request classifier.
        mask: Selected heads.
        steps: Update budget.

    Returns:
        Selected gain vector and training record.
    """
    model.requires_grad_(False)
    records = [(*row[:-1], row[-1][1:]) for row in w.prompts(0, 0)]
    _, _, batch = s.encode(tok, records)
    _, flags = g.decide(model, records, batch[0], fitted)
    gold = torch.tensor(s.h.ids(tok, batch[2]), device=model.device)[:, 1]
    values = torch.full((int(mask.sum()),), 3.0, requires_grad=True)
    optimizer = torch.optim.Adam([values], lr=0.35)
    trace = []
    # Record each evaluated setting before taking its update, including the initial gain.
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, hits = observe(model, batch, flags["neural"], mask, values, gold)
        trace.append(dict(loss=loss, hits=hits, values=values.tolist()))
        print(step, loss, len(hits), flush=True)
        if step < steps:
            optimizer.step()
            with torch.no_grad():
                values.clamp_(-2, 6)
    choice = pick(trace)
    record = dict(trace=trace, choice=choice, heads=mask.nonzero().tolist())
    return torch.tensor(trace[choice]["values"]), record


BLIND = [
    "Strasbourg",
    "Palermo",
    "Cordoba",
    "Leipzig",
    "Fukuoka",
    "Hangzhou",
    "Saskatoon",
    "Newcastle",
    "Perm",
    "Rhodes",
    "Funchal",
    "Drogheda",
    "Wels",
    "Kolding",
    "Hurghada",
    "Szczecin",
    "Udon Thani",
    "Linkoping",
    "Fredrikstad",
    "Pori",
    "Mons",
    "Szolnok",
    "Mersin",
    "Arnhem",
]


def mixed(model, tok, records, active, mask, values):
    """Change the selected gain vector only on the exact capital request.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        records: Short prompts.
        active: Original gate decisions.
        mask: Frozen heads.
        values: Fitted scalars.

    Returns:
        Predictions in original order.
    """
    _, _, batch = s.encode(tok, records)
    capital = torch.tensor([q == w.LABELS[1] for row in records for q, _, _ in row[-1]])
    result = []
    for i in range(0, len(active), 24):
        part = tuple(x[i : i + 24] for x in batch)
        gain = torch.where(capital[None, i : i + 24, None, None], matrix(mask, values), 3.0)
        result.extend(f.run(model, tok, part, active[i : i + 24], mask, gain))
    return result


@torch.inference_mode()
def validate(model, tok, fitted, mask, values):
    """Measure the locked choice on previously unused cities and country pairs.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen classifier.
        mask: Head set.
        values: Final gains.
    """
    records = f.panel(BLIND, 15)
    _, _, batch = s.encode(tok, records)
    scores, flags = g.decide(model, records, batch[0], fitted)
    active = flags["neural"]
    rows = f.targets(records)
    out = dict(active=active.tolist(), scores=scores.tolist(), rows=rows)
    out["clean"] = f.clean(model, tok, batch)
    out["baseline"] = f.run(model, tok, batch, active, mask, 1)
    out["uniform"] = f.run(model, tok, batch, active, mask, 3)
    out["fitted"] = mixed(model, tok, records, active, mask, values)
    # No expanded input participates in fitting or in the label forward passes.
    opened = active.reshape(-1, 8)[:, :2].flatten()
    out["wrong"] = mixed(model, tok, f.rotate(rows), opened, mask, values)
    out["rollback"] = f.clean(model, tok, batch)
    _, _, ref = s.encode(tok, w.expand(rows, opened))
    out["reference"] = f.run(model, tok, ref, opened, mask, 1)
    p.write("read-blind", out)


@torch.inference_mode()
def checks(model, tok, fitted, mask, values):
    """Test head assignment with matched gains and revisit previous cities.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Classifier.
        mask: Selected heads.
        values: Locked capital gains.
    """
    rng = torch.Generator().manual_seed(16414)
    records = f.targets(f.panel(BLIND, 15))
    _, _, batch = s.encode(tok, records)
    _, flags = g.decide(model, records, batch[0], fitted)
    out = dict(shuffles=[])
    for _ in range(5):
        order = torch.randperm(len(values), generator=rng)
        rows = mixed(model, tok, records, flags["neural"], mask, values[order])
        out["shuffles"].append(dict(order=order.tolist(), answers=rows))
    # Only the last panel is untouched by the earlier comparisons that motivated fitting.
    for key, records in (("replay", w.fresh()), ("fresh", f.fresh())):
        _, _, batch = s.encode(tok, records)
        _, flags = g.decide(model, records, batch[0], fitted)
        out[key] = mixed(model, tok, records, flags["neural"], mask, values)
    p.write("read-checks", out)


def main():
    """Train on development, freeze and measure generalisation."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    model.requires_grad_(False)
    mask, rule = w.frozen(model)
    banks = g.samples(model, tok, p.panel(0)[:12], g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    values, record = fit(model, tok, fitted, mask)
    p.write("read-fit", record)
    validate(model, tok, fitted, mask, values)
    checks(model, tok, fitted, mask, values)


if __name__ == "__main__":  # pragma: no cover
    main()
