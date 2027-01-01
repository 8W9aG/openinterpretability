"""Separate wording effects from a conditional second read of the supplied country."""

from itertools import product

import torch

from scripts.knowledge import final_read as f
from scripts.knowledge import premise as p
from scripts.knowledge import request_gate as g
from scripts.knowledge import subject as s
from scripts.knowledge import transfer_read as t
from scripts.knowledge import wording as w

HELD = (
    "\nCapital of its country:",
    "\nCapital city of the nation containing this city:",
    "\nWhich city is the capital of its country? Answer:",
    "\nWhat is the seat of government and national capital of that nation? Answer:",
)


def requests(records):
    """Flatten only the request text and supplied country for the correction.

    Args:
        records: Interleaved panel.

    Returns:
        Request and donor pairs.
    """
    return [(tail, row[3]) for row in records for tail, _, _ in row[-1]]


def predict(model, tok, records, batch, active, mask):
    """Score all rows at gain three and retain the strongest alternative to a copy.

    Args:
        model: Decoder.
        tok: Tokenizer.
        records: Prompt panel.
        batch: Encoded panel.
        active: Request decisions.
        mask: Frozen head mask.

    Returns:
        Raw predictions with runner-up and capital versus country evidence.
    """
    rows = []
    prompts = requests(records)
    for i in range(0, len(active), 24):
        part = tuple(x[i : i + 24] for x in batch)
        coeff = f.weights(part[0], active[i : i + 24], mask, 3, 1)
        logits = s.h.forward(model, part, coeff.to(model.device)).cpu()
        winners = w.winners(tok, logits, part[2])
        # Score against the competing country separately from the original capital.
        for j, row in enumerate(winners):
            _, country = prompts[i + j]
            (donor,) = p.tokenize(tok, [" " + country])[0]
            row["copy"] = row["top"] == donor
            row["second"] = int(logits[j].topk(2).indices[1])
            target = part[2][j][1]
            if target is not None:
                (gold,) = p.tokenize(tok, [" " + target])[0]
                row["margin"] = float(logits[j, gold] - logits[j, donor])
        rows.extend(winners)
    return rows


def correct(model, tok, prompts, active, rows):
    """Ask the base decoder about the donor only when an open capital request copies it.

    Args:
        model: Decoder after removing hooks.
        tok: Tokenizer.
        prompts: Request text and supplied country only.
        active: Frozen gate decisions.
        rows: First-pass predictions.

    Returns:
        Final token IDs and the runner-up control.
    """
    final = [row["top"] for row in rows]
    second = final.copy()
    jobs = {}
    for i, ((tail, country), opened, row) in enumerate(zip(prompts, active, rows, strict=True)):
        if opened and "capital" in tail.casefold().split() and row["copy"]:
            jobs[i] = f"The capital of {country} is"
            second[i] = row["second"]
    if jobs:
        data, end = p.batch(model, p.tokenize(tok, list(jobs.values())))
        hidden = model.base_model(data, use_cache=False).last_hidden_state[end]
        tokens = model.get_output_embeddings()(hidden).argmax(1).tolist()
        for i, token in zip(jobs, tokens, strict=True):
            final[i] = token
    return final, second


def evaluate(model, tok, records, fitted, mask):
    """Compare prediction policies on the same prompts and verify rollback.

    Args:
        model: Decoder.
        tok: Tokenizer.
        records: Full panel.
        fitted: Frozen classifier.
        mask: Frozen head selection.

    Returns:
        Raw evidence and answer IDs for independent scoring.
    """
    _, _, batch = s.encode(tok, records)
    _, flags = g.decide(model, records, batch[0], fitted)
    active = flags["neural"]
    clean = f.clean(model, tok, batch)
    rows = predict(model, tok, records, batch, active, mask)
    final, second = correct(model, tok, requests(records), active, rows)
    targets = [label for i, label in enumerate(batch[2]) if i % 8 < 2]
    gold = [pair[1] for pair in s.h.ids(tok, targets)]
    return dict(
        records=records,
        active=active.tolist(),
        clean=clean,
        rows=rows,
        gold=gold,
        final=final,
        second=second,
        rollback=f.clean(model, tok, batch),
    )


@torch.inference_mode()
def main():
    """Run the wording cross and the locked correction on separate requests."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, rule = w.frozen(model)
    banks = g.samples(model, tok, p.panel(0)[:12], g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    country, failed = t.FORMS["labels"]
    cross = {}
    # Hold the intervention constant even on the original fitted label.
    for noun, determiner, place in product(
        ("Capital", "Capital city"), ("that", "this city's"), ("country", "nation")
    ):
        tail = f"\n{noun} of {determiner} {place}:"
        records = [(*row[:-1], row[-1][1:2]) for row in t.panel(False, (country, tail))[::2]]
        _, _, batch = s.encode(tok, records)
        _, flags = g.decide(model, records, batch[0], fitted)
        active = flags["neural"]
        rows = predict(model, tok, records, batch, active, mask)
        cross[tail] = dict(active=active.tolist(), rows=rows)
        print(tail, sum(x["copy"] for x in rows), flush=True)
    p.write("copy-cross", cross)
    cases = [(False, failed), (True, failed), *((True, tail) for tail in HELD)]
    for j, (novel, tail) in enumerate(cases):
        result = evaluate(model, tok, t.panel(novel, (country, tail)), fitted, mask)
        p.write(f"copy-{j}", result)
        print(j, tail, flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
