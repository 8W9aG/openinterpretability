"""Train on a stratified subset of new capital requests."""

import json
import random
import re

import torch

from scripts.knowledge import premise as p
from scripts.knowledge import single_read as r
from scripts.knowledge import wording as w

FORMS = (
    (
        "Capital of the city's nation:",
        "Name of the national capital:",
        "Capital city for this country:",
        "This country's capital city:",
        "Capital of the nation where this city lies:",
        "Its national capital:",
    ),
    (
        "State the capital of the country it is in:",
        "Name the national capital of this country:",
        "Give the capital city of its country:",
        "Identify the capital of the nation containing this city:",
        "Please name the capital of its country:",
        "List the capital city of that country:",
    ),
    (
        "What is this country's capital? Answer:",
        "Which city is the capital of that nation? Answer:",
        "Can you name the capital of the country it belongs to? Answer:",
        "What is the name of its national capital? Answer:",
        "Which city is its country's capital city? Answer:",
        "What city is the capital of the nation it lies in? Answer:",
    ),
    (
        "The capital city of the country it belongs to is",
        "The national capital there is",
        "Its country's capital is",
        "The city lies in a nation whose capital is",
        "The capital of this city's nation is",
        "The name of its national capital is",
    ),
)

# A word boundary accepts punctuation that the original whitespace split missed.
CAPITAL = re.compile(r"\bcapital\b", re.I)
EXCLUDE = re.compile(
    r"\b(letter|letters|spelling|population|year|time|language|money|investment|financial|ignore|ignoring)\b",
    re.I,
)


def split():
    """Assign three prompts per family to training before any model calls.

    Returns:
        Development and held-out requests with the usual newline prefix.
    """
    rng = random.Random(16450)
    train, held = [], []
    for family in FORMS:
        group = ["\n" + tail for tail in family]
        rng.shuffle(group)
        train.extend(group[:3])
        held.extend(group[3:])
    return tuple(train), tuple(held)


def classify(records):
    """Recognise capital questions while protecting unrelated uses of the word.

    Args:
        records: Marked subjects and requests.

    Returns:
        Capital routes, explicit openings and vetoes in prompt order.
    """
    routes = []
    for city, shown, *_, tasks in records:
        for tail, _, _ in tasks:
            capital = bool(CAPITAL.search(tail))
            veto = bool(EXCLUDE.search(tail))
            routes.append((capital, capital and city.casefold() == shown.casefold(), veto))
    return torch.tensor(routes).T


def main():
    """Refine the previous gains on development requests only."""
    train, held = split()
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, _ = w.frozen(model)
    prior = json.loads((p.ROOT / "premise-varied-fit.json").read_text())
    forms = r.TRAIN + train
    gains, trace = r.fit(
        model,
        tok,
        mask,
        steps=6 * len(forms),
        varied=True,
        forms=forms,
        initial=torch.tensor(prior["gains"]),
    )
    p.write("joint-fit", dict(gains=gains.tolist(), trace=trace, train=forms, held=held))


if __name__ == "__main__":  # pragma: no cover
    main()
