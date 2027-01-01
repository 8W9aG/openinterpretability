"""Separate phrasing, answer cues and query positions in country transfer."""

import json

import torch

from scripts.knowledge import premise as p
from scripts.knowledge import request_gate as g
from scripts.knowledge import subject as s

ENDINGS = (":", "?", " Answer:", "? Answer:")
LABELS = g.PROBES[1][1:3]
FULL = g.PROBES[2][1:3]


def frozen(model):
    """Read the exact heads and gate selected in the previous experiments.

    Args:
        model: Llama decoder.

    Returns:
        Head mask and development threshold.
    """
    plan = json.loads((p.ROOT / "premise-heads-search.json").read_text())
    mask = torch.zeros(len(model.base_model.layers), model.config.num_attention_heads)
    for layer, head in plan["selected"]:
        mask[layer, head] = 1
    rule = json.loads((p.ROOT / "premise-relation-dev.json").read_text())["rule"]
    return mask, rule


def prompts(style, ending):
    """Cross each original stem with one ending.

    Args:
        style: Zero for labels or one for questions.
        ending: Suffix index.

    Returns:
        Two requests per assertion.
    """
    rows = []
    for *prefix, tasks in g.fresh(style + 1):
        pairs = [
            (q.removesuffix(ENDINGS[3 * style]) + ENDINGS[ending], a, b) for q, a, b in tasks[:2]
        ]
        rows.append((*prefix, pairs))
    return rows


def switches(inputs, active, mask, region):
    """Restrict the country read to a subset of query positions.

    Args:
        inputs: Unpadded sequences.
        active: Frozen gate decisions.
        mask: Head matrix.
        region: Early, last, all or none.

    Returns:
        Layer by batch by position by head switches.
    """
    lengths = torch.tensor([len(row) for row in inputs])[:, None]
    pos = torch.arange(max(map(len, inputs)))[None, :]
    last = pos == lengths - 1
    earlier = pos < lengths - 1
    use = {"last": last, "early": earlier, "all": last | earlier, "none": last & earlier}[region]
    return mask[:, None, None, :] * (active[:, None] & use)[None, :, :, None]


def winners(tok, logits, labels):
    """Score raw vocabulary winners, alternatives and formatting tokens.

    Args:
        tok: Model tokenizer.
        logits: CPU scores.
        labels: Two alternatives or missing answers.

    Returns:
        Per-question observations.
    """
    if not logits.isfinite().all():
        raise ValueError("Nonfinite score")
    result = []
    for v, (a, b) in zip(logits, labels, strict=True):
        top = int(v.argmax())
        record = dict(top=top, token=tok.decode([top]))
        if a is not None:
            ((i, j),) = s.h.ids(tok, [(a, b)])
            record.update(
                old=top == i, new=top == j, gap=float(v[j] - v[i]), shortfall=float(v[top] - v[j])
            )
        result.append(record)
    return result


def measure(model, tok, batch, active, mask, regions):
    """Run the same batches in each position condition.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        batch: Aligned donor and recipient prompts.
        active: Gate flags in prompt order.
        mask: Head matrix.
        regions: Query selections.

    Returns:
        Prediction records per region.
    """
    out = {key: [] for key in regions}
    for i in range(0, len(active), 24):
        part = tuple(x[i : i + 24] for x in batch)
        for key in regions:
            weights = switches(part[0], active[i : i + 24], mask, key)
            logits = s.h.forward(model, part, weights.to(model.device)).cpu()
            out[key].extend(winners(tok, logits, part[2]))
    return out


def factorial(model, tok, fitted, mask):
    """Repeat the endpoints and separate wording from punctuation.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen classifier.
        mask: Selected heads.
    """
    for style in range(2):
        for ending in range(4):
            records = prompts(style, ending)
            _, _, batch = s.encode(tok, records)
            scores, flags = g.decide(model, records, batch[0], fitted)
            active = flags["neural"]
            regions = ["none", "all"]
            if ending == 3 * style:
                regions.extend(["early", "last"])
            trials = measure(model, tok, batch, active, mask, regions)
            result = dict(scores=scores.tolist(), active=active.tolist(), trials=trials)
            p.write(f"wording-{style}-{ending}", result)
            print(style, ending, int(active.sum()), flush=True)


CITIES = [
    "Nantes",
    "Genoa",
    "Zaragoza",
    "Stuttgart",
    "Sapporo",
    "Nanjing",
    "Winnipeg",
    "Hobart",
    "Samara",
    "Chania",
    "Viseu",
    "Dundalk",
    "Klagenfurt",
    "Vejle",
    "Tanta",
    "Lodz",
    "Pattani",
    "Orebro",
    "Kristiansand",
    "Lahti",
    "Leuven",
    "Gyor",
    "Adana",
    "Delft",
]


def fresh():
    """Hold country pairs fixed while changing every city.

    Returns:
        Two targets, four other properties and two rotated requests per city.
    """
    base = g.fresh(1)
    records = []
    for i, (city, row) in enumerate(zip(CITIES, base, strict=True)):
        _, _, old, new, _, tasks = row
        own = tasks[:2] + [
            (tasks[2][0], city[0], city[0]),
            (tasks[3][0], city[-1].upper(), city[-1].upper()),
            *tasks[4:],
        ]
        records.append((city, city, old, new, "City: " + city, own))
        j = (i + 2) % len(base)
        records.append((city, CITIES[j], old, new, "City: " + CITIES[j], base[j][-1][:2]))
    return records


def expand(records, active):
    """Rewrite only a recognised request that the original gate accepted.

    Args:
        records: Marked subjects and questions.
        active: Decisions in original order.

    Returns:
        New records with all other suffixes unchanged.
    """
    mapping = dict(zip(LABELS, FULL, strict=True))
    flags = iter(active.tolist())
    result = []
    for *prefix, tasks in records:
        rewritten = [(mapping.get(q, q) if next(flags) else q, a, b) for q, a, b in tasks]
        result.append((*prefix, rewritten))
    return result


def validate(model, tok, fitted, mask):
    """Compare original and expanded prompts at identical decisions.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen gate.
        mask: Frozen intervention.
    """
    records = fresh()
    _, _, batch = s.encode(tok, records)
    scores, flags = g.decide(model, records, batch[0], fitted)
    active = flags["neural"]
    rewritten = expand(records, active)
    _, _, other = s.encode(tok, rewritten)
    changed = [x != y for x, y in zip(batch[0], other[0], strict=True)]
    result = dict(cities=CITIES, scores=scores.tolist(), active=active.tolist(), changed=changed)
    for name, inputs in (("original", batch), ("expanded", other)):
        result[name] = measure(model, tok, inputs, active, mask, ["none", "all"])
    p.write("wording-fresh", result)


def nouns(model, tok, fitted, mask):
    """Exchange country and nation while preserving each endpoint's syntax.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen classifier.
        mask: Frozen heads.
    """
    for style, (old, new) in enumerate((("nation", "country"), ("country", "nation"))):
        records = []
        for *prefix, tasks in prompts(style, 3 * style):
            records.append((*prefix, [(q.replace(old, new), a, b) for q, a, b in tasks]))
        _, _, batch = s.encode(tok, records)
        scores, flags = g.decide(model, records, batch[0], fitted)
        active = flags["neural"]
        trials = measure(model, tok, batch, active, mask, ["none", "all"])
        p.write(
            f"wording-noun-{style}",
            dict(scores=scores.tolist(), active=active.tolist(), trials=trials),
        )


@torch.inference_mode()
def main():
    """Rebuild the reference bank without refitting any parameters."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, rule = frozen(model)
    banks = g.samples(model, tok, p.panel(0)[:12], g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    factorial(model, tok, fitted, mask)
    validate(model, tok, fitted, mask)
    nouns(model, tok, fitted, mask)


if __name__ == "__main__":  # pragma: no cover
    main()
