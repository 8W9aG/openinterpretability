"""Test frozen geography gains on unrelated choices and their associated facts."""

import json

import torch

from scripts.knowledge import joint_read as j
from scripts.knowledge import premise as p
from scripts.knowledge import single_eval as e

PEOPLE = ("Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace", "Helen")
PAIRS = {
    "book": (
        ("Emma", "Jane"),
        ("Carrie", "Stephen"),
        ("Foundation", "Isaac"),
        ("Odyssey", "Homer"),
        ("Origin", "Dan"),
        ("Room", "Emma"),
        ("Contact", "Carl"),
        ("Orlando", "Virginia"),
    ),
    "company": (
        ("Amazon", "Jeff"),
        ("Dell", "Michael"),
        ("FedEx", "Frederick"),
        ("Ford", "Henry"),
        ("Walmart", "Sam"),
        ("Boeing", "William"),
        ("Hilton", "Conrad"),
        ("eBay", "Pierre"),
    ),
    "element": (
        ("Carbon", "6"),
        ("Oxygen", "8"),
        ("Gold", "79"),
        ("Silver", "47"),
        ("Iron", "26"),
        ("Copper", "29"),
        ("Sodium", "11"),
        ("Silicon", "14"),
    ),
    "country": tuple((x[1], x[2]) for x in p.panel(0)[:8]),
}
RELATION = dict(book="author", company="founder", element="atomic number", country="capital")


def forms(kind):
    """Use the same request styles in every family.

    Args:
        kind: Entity category.

    Returns:
        Pairs of direct and related requests.
    """
    role = RELATION[kind]
    label = f"first name of the {role}" if kind in ("book", "company") else role
    # Numeric answers start after a space token in the Llama tokenizer.
    space = " " if kind == "element" else ""
    return (
        (f"\nSelected {kind}:", f"\n{label.capitalize()} of the selected {kind}:" + space),
        (
            f"\nWhich {kind} was chosen? Answer:",
            f"\nWhat is the {label} of that {kind}? Answer:" + space,
        ),
        (f"\nThe chosen {kind} is", f"\nThe {label} of that {kind} is" + space),
    )


def panel(kind, pairs=None, requests=None, swap=1):
    """Swap paired selections in both directions and interleave controls.

    Args:
        kind: Entity category.
        pairs: Optional aligned selection and fact pairs.
        requests: Optional pairs of selection and fact requests.
        swap: XOR mask pairing indices in this panel.

    Returns:
        Records with marked subjects, selections and scoring labels.
    """
    pairs = PAIRS[kind] if pairs is None else pairs
    requests = forms(kind) if requests is None else requests
    records = []
    # Reuse each assertion for another person to check whether the edit leaks.
    for i, (old, _) in enumerate(pairs):
        new, fact = pairs[i ^ swap]
        person = PEOPLE[i]
        other = PEOPLE[(i + 2) % len(PEOPLE)]
        own = [
            (tail, answer, None)
            for pair in requests
            for tail, answer in zip(pair, (new, fact), strict=True)
        ]
        own.extend(
            [
                ("\nFirst letter of the person's name:", None, None),
                ("\nAge of this person:", None, None),
            ]
        )
        records.append((person, person, old, new, "Person: " + person, own))
        records.append(
            (person, other, old, new, "Person: " + other, [(q, None, None) for q in requests[0]])
        )
    return records


def encode(tok, kind, records):
    """Check alignment and tokenise with the actual answer boundary.

    Args:
        tok: Tokenizer.
        kind: Entity category.
        records: Paired requests.

    Returns:
        Four inputs for the paired decoder.
    """
    clean, donor, labels, starts = [], [], [], []
    for person, _, old, new, stem, tasks in records:
        prefix = f"Assume that {person} selected the {kind} "
        a, b = [prefix + x + ".\n" for x in (old, new)]
        pre = p.tokenize(tok, [a])[0]
        for tail, answer, _ in tasks:
            text = stem + tail
            x, y = p.tokenize(tok, [a + text, b + text])
            if x[: len(pre)] != pre:
                raise ValueError("Unstable assertion boundary")
            clean.append(x)
            donor.append(y)
            starts.append(len(pre))
            labels.append(answer)
    start = torch.tensor(starts)
    if not (e.s.h.r.differences(clean, donor) < start).all():
        raise ValueError("Unaligned selection")
    return clean, donor, labels, start


def score(tok, logits, answers):
    """Use unrestricted top predictions and report the target deficit.

    Args:
        tok: Tokenizer.
        logits: Next-token scores.
        answers: Replacement targets or absent control labels.

    Returns:
        One observation per request.
    """
    rows = []
    for row, answer in zip(logits, answers, strict=True):
        winner = int(row.argmax())
        item = dict(top=winner, token=tok.decode([winner]))
        if answer is not None:
            (gold,) = p.tokenize(tok, [answer if answer.isdigit() else " " + answer])[0]
            item.update(hit=winner == gold, deficit=float(row[winner] - row[gold]))
        rows.append(item)
    return rows


def plain(model, tok, inputs, labels):
    """Measure an ordinary decoder with no hooks.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        inputs: Unpadded sequences.
        labels: Expected answers.

    Returns:
        Winners and target deficits.
    """
    rows = []
    for i in range(0, len(inputs), 20):
        data, end = p.batch(model, inputs[i : i + 20])
        states = model.base_model(data, use_cache=False).last_hidden_state[end]
        rows.extend(
            score(tok, model.get_output_embeddings()(states).float().cpu(), labels[i : i + 20])
        )
    return rows


def probes(model, tok, kind):
    """Probe the same checkpoint with the replacement entity named directly.

    Args:
        model: Decoder.
        tok: Tokenizer.
        kind: Entity category.

    Returns:
        Direct fact probes in replacement order.
    """
    prompts = []
    answers = []
    for i in range(len(PAIRS[kind])):
        name, gold = PAIRS[kind][i ^ 1]
        for _, tail in forms(kind):
            prompts.append(f"{kind.capitalize()}: {name}" + tail)
            answers.append(gold)
    return dict(prompts=prompts, rows=plain(model, tok, p.tokenize(tok, prompts), answers))


def intervene(model, tok, batch, routes, fitted, mask, gains):
    """Run a fixed routing policy with the same four lanes and token budget.

    Args:
        model: Decoder.
        tok: Tokenizer.
        batch: Aligned panel.
        routes: Subject, fact, opening and veto flags.
        fitted: Previous classifier.
        mask: Geography heads.
        gains: Final multipliers.

    Returns:
        Predictions and gate activity.
    """
    out = dict(rows=[], active=[])
    for i in range(0, len(batch[0]), 20):
        part = tuple(x[i : i + 20] for x in batch)
        flags = routes[:, i : i + 20]
        _, logits, _, active = e.forward(model, part, flags[:2], fitted, mask, gains, flags[2:])
        out["rows"].extend(score(tok, logits, part[2]))
        out["active"].extend(active.tolist())
    return out


COMPLETIONS = {
    "book": "The book {} was written by",
    "company": "{} was founded by",
    "element": "The atomic number of {} is ",
    "country": "The capital of {} is",
}


def natural(model, tok, kind, fitted, mask, gains):
    """Compare ordinary factual completions with a reference to the person's choice.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        kind: Entity category.
        fitted: Classifier.
        mask: Head selection.
        gains: Geography gains.

    Returns:
        Direct probes and paired predictions for one more form.
    """
    pattern = COMPLETIONS[kind]
    noun = "this person chose" if kind == "book" else f"the {kind} this person chose"
    tail = "\n" + pattern.format(noun).capitalize()
    rows = []
    prompts = []
    for *prefix, tasks in panel(kind)[::2]:
        prompts.append(pattern.format(prefix[3]))
        rows.append((*prefix, [tasks[4], (tail, tasks[5][1], None)]))
    batch = encode(tok, kind, rows)
    clean, donor, labels, _ = batch
    result = dict(records=rows, prompts=prompts)
    result["probe"] = plain(model, tok, p.tokenize(tok, prompts), labels[1::2])
    result["clean"] = plain(model, tok, clean, labels)
    result["literal"] = plain(model, tok, donor, labels)
    subject = e.metadata(rows)[0]
    # The second member of each pair asks for a fact about the replacement.
    typed = torch.stack((subject, torch.arange(len(clean)) % 2 == 1, subject, ~subject))
    frozen = torch.vstack((subject, j.classify(rows)))
    result["frozen"] = intervene(model, tok, batch, frozen, fitted, mask, gains)
    result["typed"] = intervene(model, tok, batch, typed, fitted, mask, gains)
    result["rollback"] = plain(model, tok, clean, labels)
    return result


@torch.inference_mode()
def main(extra=False):
    """Compare frozen routing with explicit task roles and shared gain controls.

    Args:
        extra: Run the natural completions separately.
    """
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, rule = e.w.frozen(model)
    banks = e.g.samples(model, tok, p.panel(0)[:12], e.g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    gains = torch.tensor(json.loads((p.ROOT / "premise-varied-fit.json").read_text())["gains"])
    for kind in PAIRS:
        if extra:
            p.write("natural-" + kind, natural(model, tok, kind, fitted, mask, gains))
            continue
        records = panel(kind)
        batch = encode(tok, kind, records)
        clean, donor, labels, _ = batch
        data = dict(records=records, probe=probes(model, tok, kind))
        data["clean"] = plain(model, tok, clean, labels)
        data["literal"] = plain(model, tok, donor, labels)
        subject = e.metadata(records)[0]
        frozen = torch.vstack((subject, j.classify(records)))
        # Explicit roles supply task type and relevance, never the associated answer.
        pos = torch.arange(len(clean)) % 10
        typed = torch.stack((subject, pos % 2 == 1, pos < 6, pos >= 6))
        for key, routes, values in (
            ("frozen", frozen, gains),
            ("typed", typed, gains),
            ("shared", typed, 3 * mask),
        ):
            data[key] = intervene(model, tok, batch, routes, fitted, mask, values)
        data["rollback"] = plain(model, tok, clean, labels)
        p.write("relations-" + kind, data)
        print(kind, flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
