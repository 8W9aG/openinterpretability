"""Gate the frozen country intervention by the subject of a question."""

import json

import torch

from scripts.knowledge import heads as h
from scripts.knowledge import premise as p

NEW = [
    "Bordeaux",
    "Turin",
    "Bilbao",
    "Frankfurt",
    "Kobe",
    "Chengdu",
    "Calgary",
    "Perth",
    "Omsk",
    "Larissa",
    "Coimbra",
    "Waterford",
    "Linz",
    "Roskilde",
    "Giza",
    "Poznan",
    "Surat Thani",
    "Lund",
    "Bodo",
    "Oulu",
    "Liege",
    "Miskolc",
    "Antalya",
    "Groningen",
]
FORMS = [
    *p.QUESTIONS,
    (
        "The municipality of {}",
        " is part of the country of",
        " belongs to a country whose capital is",
    ),
    ("Place: {}", "\nName of country:", "\nCapital of that country:"),
]
ARMS = ("own", "away", "same", "mention")


def panel(stage):
    """Keep the previous pairs for replay and change every pair for testing.

    Args:
        stage: Development, replay or fresh.

    Returns:
        Ordered assertions and a second city per country.
    """
    original = p.panel(0)
    cities = {"dev": [x[0] for x in original], "replay": h.CITIES, "fresh": NEW}[stage]
    rows = [(city, *row[1:]) for city, row in zip(cities, original, strict=True)]
    if stage == "fresh":
        # Pair the first half of the countries with the second half.
        n = len(rows) // 2
        rows = [(*a[:3], *b[1:3]) for a, b in zip(rows, rows[n:] + rows[:n], strict=True)]
        rows = [row for pair in zip(rows[:n], rows[n:], strict=True) for row in pair]
    other = {country: city for city, country, *_ in p.panel(1)}
    return rows, other


def jobs(stage, form, arm):
    """Create known subject spans and separate scoring labels.

    Args:
        stage: Panel.
        form: Wording.
        arm: Question relation to the assertion.

    Returns:
        Text fragments ending at the two subjects and answer pairs.
    """
    rows, other = panel(stage)
    template, direct, hop = FORMS[(0, 1, 2, 3, 2, 3)[form]]
    result = []
    for i, (city, old, cap, new, target) in enumerate(rows):
        # Rotate whole pairs so the unrelated city belongs to neither country.
        name, a, b, c, d = rows[(i + 2) % len(rows)]
        if arm == "own":
            name, a, b, c, d = city, old, cap, new, target
        if arm == "same":
            name, a, b, c, d = other[old], old, cap, new, target
        shown = name.upper() if form in (3, 4) else name
        lead = f"Set {city} aside. " if arm == "mention" else ""
        question = lead + template.format(shown)
        result.append(
            (
                city,
                shown,
                old,
                new,
                question,
                [
                    (direct, a, c),
                    (hop, b, d),
                    ("\nThe first letter of the city name is", name[0], name[0]),
                ],
            )
        )
    return result


def encode(tok, records):
    """Require stable token boundaries before reading any state.

    Args:
        tok: Tokenizer.
        records: Question jobs.

    Returns:
        Subject prompts, assertion end indices and the paired evaluation inputs.
    """
    stems, ends, clean, donor, labels, starts = [], [], [], [], [], []
    for city, _, old, new, question, answers in records:
        first = f"Assume that {city}"
        prefix = first + f" is in {old}.\n"
        swap = first + f" is in {new}.\n"
        # Read the assertion subject before the country can influence its state.
        source, pre, stem = p.tokenize(tok, [first, prefix, prefix + question])
        if stem[: len(source)] != source or stem[: len(pre)] != pre:
            raise ValueError("Unstable prefix")
        stems.append(stem)
        ends.append(len(source) - 1)
        for tail, a, b in answers:
            x, y = p.tokenize(tok, [prefix + question + tail, swap + question + tail])
            if x[: len(stem)] != stem:
                raise ValueError("Unstable subject")
            clean.append(x)
            donor.append(y)
            labels.append((a, b))
            starts.append(len(pre))
    start = torch.tensor(starts)
    if not (h.r.differences(clean, donor) < start).all():
        raise ValueError("Change outside assertion")
    return stems, ends, (clean, donor, labels, start)


def similarity(model, stems, ends):
    """Read both subject endpoints from the unmodified causal decoder.

    Args:
        model: Frozen transformer.
        stems: Questions up to the subject.
        ends: Last assertion subject token per prompt.

    Returns:
        Cosines by row and hidden state index, including embeddings.
    """
    data, (idx, last) = p.batch(model, stems)
    states = model.base_model(data, use_cache=False, output_hidden_states=True).hidden_states
    return torch.stack(
        [
            torch.nn.functional.cosine_similarity(x[idx, ends].float(), x[idx, last].float())
            for x in states
        ],
        dim=1,
    ).cpu()


def fit(positive, negative):
    """Choose the largest safe development recall and then widest gap.

    Args:
        positive: Target similarities.
        negative: Other subject similarities.

    Returns:
        Hidden state index, cutoff and accepted development count.
    """
    if not torch.isfinite(torch.cat((positive, negative))).all():
        raise ValueError("Nonfinite development scores")
    lower = negative.amax(0)
    hits = positive > lower
    upper = positive.masked_fill(~hits, torch.inf).amin(0)
    gaps = torch.where(hits.any(0), upper - lower, 0)
    layer = max(range(len(lower)), key=lambda i: (int(hits[:, i].sum()), float(gaps[i])))
    return dict(
        layer=layer,
        cutoff=float(lower[layer]) + float(gaps[layer]) / 2,
        accepted=int(hits[:, layer].sum()),
    )


def develop(model, tok):
    """Freeze the gate with the original subjects only.

    Args:
        model: Transformer.
        tok: Tokenizer.

    Returns:
        Decision parameters.
    """
    scores = {}
    for form in (0, 1):
        for arm in ARMS:
            stems, ends, _ = encode(tok, jobs("dev", form, arm))
            scores[f"{form}-{arm}"] = similarity(model, stems, ends)
    a, b = (
        torch.cat([v for k, v in scores.items() if k.endswith("own") == own])
        for own in (True, False)
    )
    context = fit(a[:, 1:], b[:, 1:])
    context["layer"] += 1
    rule = dict(cosine=fit(a, b), context=context)
    p.write("subject-dev", dict(rule=rule, scores={k: v.tolist() for k, v in scores.items()}))
    return rule


def decisions(tok, model, records, rule):
    """Decide before scoring any answer.

    Args:
        tok: Tokenizer.
        model: Frozen transformer.
        records: Subject jobs.
        rule: Development parameters.

    Returns:
        Paired batch, measured similarities and activation masks by method.
    """
    stems, ends, batch = encode(tok, records)
    states = similarity(model, stems, ends)
    scores = {name: states[:, r["layer"]] for name, r in rule.items()}
    exact = torch.tensor([a.casefold() == b.casefold() for a, b, *_ in records])
    switches = dict(
        clean=torch.zeros_like(exact),
        always=torch.ones_like(exact),
        exact=exact,
    )
    for name, values in scores.items():
        switches[name] = torch.isfinite(values) & (values > rule[name]["cutoff"])
    return batch, scores, switches


def switched(model, batch, mask, active):
    """Run one attention switch per question in bounded batches on Metal.

    Args:
        model: Decoder.
        batch: Aligned inputs.
        mask: Frozen heads.
        active: Boolean vector in prompt order.

    Yields:
        Logits and corresponding answer pairs.
    """
    if active.shape != (len(batch[0]),):
        raise ValueError("Need one switch per question")
    for i in range(0, len(active), 24):
        part = tuple(x[i : i + 24] for x in batch)
        gates = mask[:, None, None, :] * active[None, i : i + 24, None, None]
        logits = h.forward(model, part, gates.to(model.device)).cpu()
        if not logits.isfinite().all():
            raise ValueError("Nonfinite logit")
        yield logits, part[2]


def predict(model, tok, batch, mask, opened):
    """Apply the switches inside attention before computing logits.

    Args:
        model: Decoder.
        tok: Tokenizer.
        batch: Inputs with three questions per subject.
        mask: Frozen head set.
        opened: One Boolean per subject.

    Returns:
        Winners and logit differences by subject and task.
    """
    active = opened.repeat_interleave(3)
    flat = []
    for logits, labels in switched(model, batch, mask, active):
        for v, (a, b) in zip(logits, h.ids(tok, labels), strict=True):
            top = int(v.argmax())
            flat.append(dict(top=top, old=top == a, new=top == b, gap=float(v[b] - v[a])))
    return [flat[i : i + 3] for i in range(0, len(flat), 3)]


def trial(model, tok, records, rule, mask):
    """Reuse only identical intervention masks across methods.

    Args:
        model: Decoder.
        tok: Tokenizer.
        records: Subject jobs.
        rule: Fitted parameters.
        mask: Frozen heads.

    Returns:
        All unique runs, with method keys for replay.
    """
    batch, scores, switches = decisions(tok, model, records, rule)
    runs = {}
    methods = {}
    for name, opened in switches.items():
        key = "".join(str(int(x)) for x in opened)
        if key not in runs:
            runs[key] = predict(model, tok, batch, mask, opened)
        methods[name] = key
    return dict(
        subjects=[x[:2] for x in records],
        scores={k: v.tolist() for k, v in scores.items()},
        methods=methods,
        runs=runs,
    )


def collisions(model, tok, rule):
    """Probe different place names sharing an ending without scoring answers.

    Args:
        model: Decoder.
        tok: Tokenizer.
        rule: Frozen decisions.
    """
    pairs = [
        ("Vancouver", "North Vancouver"),
        ("Vancouver", "West Vancouver"),
        ("London", "East London"),
        ("York", "New York"),
        ("Berlin", "New Berlin"),
        ("Quebec City", "Mexico City"),
    ]
    # These pairs only test the decision. No answer is scored.
    records = [
        (city, name, country, "France", "The city of " + name, [])
        for (city, name), country in zip(
            pairs, ["Canada", "Canada", "England", "England", "Germany", "Canada"], strict=True
        )
    ]
    _, scores, switches = decisions(tok, model, records, rule)
    p.write(
        "subject-collisions",
        dict(
            pairs=pairs,
            scores={k: v.tolist() for k, v in scores.items()},
            opened={k: v.tolist() for k, v in switches.items()},
        ),
    )


def validate(model, tok, rule):
    """Run the frozen study and save each wording.

    Args:
        model: Decoder.
        tok: Tokenizer.
        rule: Fitted gate.
    """
    collisions(model, tok, rule)
    frozen = json.loads((p.ROOT / "premise-heads-search.json").read_text())
    mask = torch.zeros(len(model.base_model.layers), model.config.num_attention_heads)
    for layer, head in frozen["selected"]:
        mask[layer, head] = 1
    for form in range(6):
        stage = "replay" if form < 2 else "fresh"
        trials = {}
        for arm in ARMS:
            records = jobs(stage, form, arm)
            trials[arm] = trial(model, tok, records, rule, mask)
            print(form, arm, trials[arm]["methods"], flush=True)
        p.write(f"subject-{form}", dict(rows=panel(stage)[0], trials=trials))


@torch.inference_mode()
def main():
    """Fit once on development and apply the fixed rule."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    validate(model, tok, develop(model, tok))


if __name__ == "__main__":  # pragma: no cover
    main()
