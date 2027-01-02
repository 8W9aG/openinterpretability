"""Compare relation gains on country and element requests in the same batch."""

import json
import re

import torch

from scripts.knowledge import atomic_read as a
from scripts.knowledge import relations as r

ATOM = re.compile(r"\batomic number\b", re.I)
ELEMENT = re.compile(r"\belement\b", re.I)


REPHRASED = (
    ("\nName of the chosen element:", "\nAtomic number for this element: "),
    (
        "\nWhat element did this person pick? Answer:",
        "\nWhat atomic number does the chosen element have? Answer: ",
    ),
    ("\nThis person selected the element", "\nThe element this person picked has atomic number "),
)


def policy(records, geography, atomic):
    """Choose gains from request strings without reading the selected entity or gold.

    Args:
        records: Mixed prompts.
        geography: Frozen capital gains.
        atomic: Number gains or None for the old routing policy.

    Returns:
        Subject and fact routes, gate overrides and gain matrices.
    """
    subject = r.e.metadata(records)[0]
    capital, allow, veto = r.j.classify(records)
    if atomic is None:
        return torch.stack((subject, capital)), torch.stack((allow, veto)), geography
    tails = [q for row in records for q, _, _ in row[-1]]
    number = torch.tensor([bool(ATOM.search(q)) for q in tails])
    element = torch.tensor([bool(ELEMENT.search(q)) for q in tails])
    # The original subject and exclusion checks still apply to explicit openings.
    overrides = torch.stack((allow | number | element, veto))
    gains = torch.where(
        number[None, :, None, None], atomic[:, None, None, :], geography[:, None, None, :]
    )
    return torch.stack((subject, capital | number)), overrides, gains


def mixed(tok, elements, countries, i, rephrase=False):
    """Keep both tasks in each twenty-request batch with one assertion type per half.

    Args:
        tok: Tokenizer.
        elements: Element pairs.
        countries: Geography pairs.
        i: Subject index.
        rephrase: Use the exploratory element requests.

    Returns:
        Records and merged decoder inputs.
    """
    records = []
    inputs = []
    for kind, pairs in (("country", countries), ("element", elements)):
        prompts = REPHRASED if rephrase and kind == "element" else None
        group = r.panel(kind, pairs, prompts)[2 * i : 2 * i + 2]
        records.extend(group)
        inputs.append(r.encode(tok, kind, group))
    left, right = inputs
    batch = tuple(x + y for x, y in zip(left[:3], right[:3], strict=True)) + (
        torch.cat((left[3], right[3])),
    )
    return records, batch


def compare(model, tok, elements, countries, fitted, mask, geo, atomic, rephrase=False):
    """Score four routing policies and the corresponding unmodified model.

    Args:
        model: Decoder.
        tok: Tokenizer.
        elements: Evaluation elements.
        countries: Evaluation countries.
        fitted: Classifier references.
        mask: Shared direct head set.
        geo: Geography gains.
        atomic: Learned atomic gains.
        rephrase: Use unseen element wording.

    Returns:
        Matched records and predictions in country then element order per batch.
    """
    out = dict(records=[], clean=[], literal=[], rollback=[])
    variants = dict(frozen=None, shared=3 * mask, capital=geo, separate=atomic)
    for key in variants:
        out[key] = dict(rows=[], active=[])
    # Pair the same subject across domains so batch order cannot indicate the answer.
    for i in range(len(elements)):
        records, batch = mixed(tok, elements, countries, i, rephrase)
        out["records"].extend(records)
        out["clean"].extend(r.plain(model, tok, batch[0], batch[2]))
        out["literal"].extend(r.plain(model, tok, batch[1], batch[2]))
        for key, values in variants.items():
            routes, override, gains = policy(records, geo, values)
            _, logits, _, active = r.e.forward(model, batch, routes, fitted, mask, gains, override)
            out[key]["rows"].extend(r.score(tok, logits, batch[2]))
            out[key]["active"].extend(active.tolist())
        out["rollback"].extend(r.plain(model, tok, batch[0], batch[2]))
        print(i, flush=True)
    return out


@torch.inference_mode()
def main(rephrase=False):
    """Evaluate locked matrices on the earlier and fresh panels.

    Args:
        rephrase: Run the exploratory comparison separately.
    """
    model, tok = r.p.load(r.p.L, r.p.PINS[r.p.L], "mps")
    mask, rule = r.e.w.frozen(model)
    banks = r.e.g.samples(model, tok, r.p.panel(0)[:12], r.e.g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    geo, atomic = [
        torch.tensor(json.loads((r.p.ROOT / f"premise-{key}-fit.json").read_text())["gains"])
        for key in ("varied", "atomic")
    ]
    more = [(x[1], x[2]) for x in r.p.panel(0)[8:12]]
    for key, elements, countries in (
        ("replay", r.PAIRS["element"], r.PAIRS["country"]),
        ("fresh", a.FRESH, more),
    ):
        result = compare(model, tok, elements, countries, fitted, mask, geo, atomic, rephrase)
        if rephrase:
            key = "wording-" + key
        r.p.write("atomic-" + key, result)


if __name__ == "__main__":  # pragma: no cover
    main()
