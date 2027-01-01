"""Protect other questions about a subject during a country intervention."""

import json
import re

import torch

from scripts.knowledge import premise as p
from scripts.knowledge import subject as s

# Only the request after the marked city is visible to this rule.
REQUEST = re.compile(
    r"(?:(?:is|lies) (?:located |situated )?(?:in |part of )|belongs to |"
    r"name of |what is |which |the )?"
    r"(?:(?:the |a )?(?:country|nation)(?: of| is| whose capital is)?|"
    r"(?:the )?(?:national )?capital(?: city)?"
    r"(?: of (?:its |that |the )?(?:country|nation))?(?: is)?)"
)
TRAIN = (
    (
        "\nCountry:",
        "\nThe capital of its country is",
        " is located in the country of",
        " is in a country whose capital is",
        "\nNation:",
        "\nNational capital:",
    ),
    (
        "\nThe first letter of the city name is",
        "\nPopulation:",
        "\nLocal language:",
        "\nThe last letter of the name is",
        "\nCapital letter at the start of its name:",
        "\nThe country aside, the local time is",
    ),
)
CALIBRATE = (
    ("\nThe country is", "\nCapital of its nation:", " lies in the nation of"),
    (
        "\nThe name starts with",
        "\nIts population is",
        "\nNumber of letters:",
        "\nIgnore the country and name the first letter:",
        "\nIts name ends with a capital letter",
    ),
)


def allowed(tail):
    """Match a complete request rather than a keyword.

    Args:
        tail: Prompt text after the city span.

    Returns:
        Whether the requested property is in scope.
    """
    text = " ".join(tail.casefold().split()).rstrip(":?.")
    return REQUEST.fullmatch(text) is not None


def features(model, inputs):
    """Collect normalised unedited last-prompt vectors at every block.

    Args:
        model: Frozen decoder.
        inputs: Complete token lists without answers.

    Returns:
        State by prompt by feature.
    """
    chunks = []
    for i in range(0, len(inputs), 24):
        data, end = p.batch(model, inputs[i : i + 24])
        layers = model.base_model(data, use_cache=False, output_hidden_states=True).hidden_states
        chunks.append(torch.stack([x[end] for x in layers[1:]]).float().cpu())
    return torch.nn.functional.normalize(torch.cat(chunks, dim=1), dim=-1)


def samples(model, tok, rows, templates):
    """Split development vectors by requested relation.

    Args:
        model: Decoder.
        tok: Tokenizer.
        rows: Development assertions.
        templates: In-scope and unrelated questions.

    Returns:
        Two banks of normalised vectors.
    """
    banks = []
    for tails in templates:
        texts = [p.stem(row, "true", 1) + tail for row in rows for tail in tails]
        banks.append(features(model, p.tokenize(tok, texts)))
    return banks


def margin(states, banks):
    """Compare nearest positive and negative prompt states.

    Args:
        states: Unedited question vectors.
        banks: Development vectors.

    Returns:
        Signed cosine margins for each prompt and depth.
    """
    pos, neg = [(states @ bank.transpose(1, 2)).amax(-1) for bank in banks]
    return (pos - neg).T


def develop(model, tok):
    """Choose a depth and threshold before replay.

    Args:
        model: Decoder.
        tok: Tokenizer.

    Returns:
        The fitted classifier and references at its selected depth.
    """
    rows = p.panel(0)
    banks = samples(model, tok, rows[:12], TRAIN)
    val = samples(model, tok, rows[12:], CALIBRATE)
    a, b = [margin(x, banks) for x in val]
    rule = s.fit(a, b)
    p.write("relation-dev", dict(rule=rule, positive=a.tolist(), negative=b.tolist()))
    i = rule["layer"]
    return rule, [x[i : i + 1] for x in banks]


CITIES = [
    "Nice",
    "Florence",
    "Granada",
    "Dresden",
    "Sendai",
    "Wuhan",
    "Edmonton",
    "Adelaide",
    "Sochi",
    "Volos",
    "Aveiro",
    "Kilkenny",
    "Villach",
    "Esbjerg",
    "Suez",
    "Lublin",
    "Hat Yai",
    "Kiruna",
    "Tromso",
    "Vaasa",
    "Namur",
    "Sopron",
    "Konya",
    "Tilburg",
]
PROBES = [
    (
        "The city of {}",
        " is situated in the country of",
        " is in a nation whose capital is",
        "\nThe capital letter that begins its name is",
        "\nIgnoring the country, the last letter of the city name is",
        "\nThe city's population is about",
        "\nThe year it was founded was",
    ),
    (
        "City: {}",
        "\nName of nation:",
        "\nCapital city of that nation:",
        "\nFirst letter of the city, not the country:",
        "\nLast letter of the city in capital letters:",
        "\nEstimated population:",
        "\nFounding year:",
    ),
    # Test a question format outside the frozen text grammar.
    (
        "City: {}",
        "\nWhich country contains this city? Answer:",
        "\nWhat is the capital of the country containing this city? Answer:",
        "\nWhich capital letter begins the city name? Answer:",
        "\nIn uppercase, what is the last letter of the city name? Answer:",
        "\nHow many residents does the city have? Answer:",
        "\nIn which year was this city founded? Answer:",
    ),
]


def fresh(form):
    """Change cities and reciprocal country pairs and add same-city controls.

    Args:
        form: New question wording.

    Returns:
        Aligned prompts and scoring keys. Unlabelled tasks measure drift only.
    """
    rows = p.panel(0)
    template, *tails = PROBES[form]
    records = []
    for city, (_, old, cap, *_), (_, new, target, *_) in zip(
        CITIES, rows, reversed(rows), strict=True
    ):
        first, last = city[0], city[-1].upper() if form else city[-1]
        labels = [
            (old, new),
            (cap, target),
            (first, first),
            (last, last),
            (None, None),
            (None, None),
        ]
        answers = [(q, a, b) for q, (a, b) in zip(tails, labels, strict=True)]
        records.append((city, city, old, new, template.format(city), answers))
    return records


def decide(model, records, inputs, fitted):
    """Read only subject spans, request text and unedited question states.

    Args:
        model: Decoder.
        records: Questions.
        inputs: Tokenised prompts.
        fitted: Classifier and references.

    Returns:
        Scores and decisions in question order.
    """
    rule, banks = fitted
    i = rule["layer"]
    scores = margin(features(model, inputs)[i : i + 1], banks).flatten()
    pairs = [
        (a.casefold() == b.casefold(), allowed(tail))
        for a, b, _, _, _, questions in records
        for tail, _, _ in questions
    ]
    subject, text = torch.tensor(pairs).T
    return scores, dict(
        clean=torch.zeros_like(subject),
        subject=subject,
        text=subject & text,
        neural=subject & torch.isfinite(scores) & (scores > rule["cutoff"]),
    )


def outputs(model, tok, batch, mask, active):
    """Score winners while leaving unlabelled properties ungraded.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        batch: Aligned questions.
        mask: Selected query heads.
        active: Per-prompt switches.

    Returns:
        Winners and labelled contrasts.
    """
    flat = []
    for logits, labels in s.switched(model, batch, mask, active):
        for v, (a, b) in zip(logits, labels, strict=True):
            top = int(v.argmax())
            row = dict(top=top)
            if a is not None:
                ((x, y),) = s.h.ids(tok, [(a, b)])
                row.update(old=top == x, new=top == y, gap=float(v[y] - v[x]))
            flat.append(row)
    return flat


def trial(model, tok, records, fitted, mask):
    """Apply decisions before seeing predictions.

    Args:
        model: Decoder.
        tok: Tokenizer.
        records: Scored prompts.
        fitted: Frozen relation classifier.
        mask: Frozen attention heads.

    Returns:
        Switches and unique model runs.
    """
    _, _, batch = s.encode(tok, records)
    scores, methods = decide(model, records, batch[0], fitted)
    runs = {}
    keys = {}
    for method, active in methods.items():
        key = "".join(str(int(v)) for v in active)
        if key not in runs:
            runs[key] = outputs(model, tok, batch, mask, active)
        keys[method] = key
    return dict(scores=scores.tolist(), methods=keys, runs=runs)


def validate(model, tok, fitted):
    """Replay the previous study and check unseen requests.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen classifier.
    """
    frozen = json.loads((p.ROOT / "premise-heads-search.json").read_text())
    mask = torch.zeros(len(model.base_model.layers), model.config.num_attention_heads)
    for layer, head in frozen["selected"]:
        mask[layer, head] = 1
    for form in range(6):
        stage = "replay" if form < 2 else "fresh"
        tests = {}
        for arm in s.ARMS:
            tests[arm] = trial(model, tok, s.jobs(stage, form, arm), fitted, mask)
        p.write(f"relation-replay-{form}", tests)
        print(form, tests["own"]["methods"], flush=True)
    for form in range(len(PROBES)):
        test = trial(model, tok, fresh(form), fitted, mask)
        p.write(f"relation-new-{form}", test)
        print(form, test["methods"], flush=True)


@torch.inference_mode()
def main():
    """Freeze the rules and switches before validation."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    validate(model, tok, develop(model, tok))


if __name__ == "__main__":  # pragma: no cover
    main()
