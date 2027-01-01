"""Amplify the final country read on the original short label."""

import json

import torch

from scripts.knowledge import premise as p
from scripts.knowledge import request_gate as g
from scripts.knowledge import subject as s
from scripts.knowledge import wording as w

GAINS = (1, 1.25, 1.5, 2, 2.5, 3, 4)


def weights(inputs, active, mask, gain, earlier):
    """Weight the final real position, leaving closed questions unchanged.

    Args:
        inputs: Unpadded token sequences.
        active: Original gate decisions.
        mask: Selected layer and head indices.
        gain: Final-position multiplier.
        earlier: Strength before the final token.

    Returns:
        Switch coefficients by layer, row, token and head.
    """
    last = w.switches(inputs, active, mask, "last")
    rest = w.switches(inputs, active, mask, "early")
    return gain * last + earlier * rest


def run(model, tok, batch, active, mask, gain, earlier=1):
    """Run unchanged tokens without access to any expanded question states.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        batch: Original label sequences with donor and answer metadata.
        active: Combined subject and relation gate.
        mask: Selected heads.
        gain: Multiplier on the last token.
        earlier: Multiplier on previous tokens.

    Returns:
        Raw winners and logit contrasts.
    """
    out = []
    for i in range(0, len(active), 24):
        part = tuple(x[i : i + 24] for x in batch)
        coeff = weights(part[0], active[i : i + 24], mask, gain, earlier)
        logits = s.h.forward(model, part, coeff.to(model.device)).cpu()
        out.extend(w.winners(tok, logits, part[2]))
    return out


def hits(rows, width):
    """Require the new country and capital to win for the same city.

    Args:
        rows: Flat predictions.
        width: Number of requests per city.

    Returns:
        Successful city indices.
    """
    return {i // width for i in range(0, len(rows), width) if rows[i]["new"] and rows[i + 1]["new"]}


def choose(trials):
    """Keep previous successes, maximise joint wins and prefer smaller gains.

    Args:
        trials: Development predictions by gain.

    Returns:
        Final-token gain.
    """
    wins = {gain: hits(rows, 2) for gain, rows in trials.items()}
    return max((k for k in wins if wins[1] <= wins[k]), key=lambda k: (len(wins[k]), -k))


def develop(model, tok, fitted, mask):
    """Select on the original cities before any held-out comparison.

    Args:
        model: Decoder.
        tok: Tokenizer.
        fitted: Frozen state classifier.
        mask: Frozen heads.

    Returns:
        Chosen multiplier.
    """
    records = w.prompts(0, 0)
    _, _, batch = s.encode(tok, records)
    scores, flags = g.decide(model, records, batch[0], fitted)
    active = flags["neural"]
    trials = {}
    for gain in GAINS:
        trials[gain] = run(model, tok, batch, active, mask, gain)
        print(gain, sorted(hits(trials[gain], 2)), flush=True)
    gain = choose(trials)
    p.write(
        "read-dev", dict(gain=gain, active=active.tolist(), scores=scores.tolist(), trials=trials)
    )
    return gain


CITIES = [
    "Lille",
    "Bologna",
    "Malaga",
    "Bremen",
    "Hiroshima",
    "Xiamen",
    "Halifax",
    "Darwin",
    "Yekaterinburg",
    "Kalamata",
    "Setubal",
    "Sligo",
    "Bregenz",
    "Randers",
    "Mansoura",
    "Katowice",
    "Chiang Mai",
    "Vasteras",
    "Drammen",
    "Kuopio",
    "Charleroi",
    "Kecskemet",
    "Kayseri",
    "Haarlem",
]


def fresh():
    """Change every city and exchange countries with a new reciprocal partner.

    Returns:
        Own and rotated questions in the order of the previous label study.
    """
    return panel(CITIES, 7)


def panel(cities, shift):
    """Create reciprocal pairs using a reflected ordering.

    Args:
        cities: City names aligned to the original country order.
        shift: Odd reflection offset for an even panel size.

    Returns:
        Alternating own and rotated records.
    """
    rows = p.panel(0)
    own = []
    for i, (city, (_, old, cap, *_)) in enumerate(zip(cities, rows, strict=True)):
        _, new, target, *_ = rows[(shift - i) % len(rows)]
        keys = [
            (old, new),
            (cap, target),
            (city[0], city[0]),
            (city[-1].upper(), city[-1].upper()),
            (None, None),
            (None, None),
        ]
        tasks = [(tail, a, b) for tail, (a, b) in zip(g.PROBES[1][1:], keys, strict=True)]
        own.append((city, city, old, new, "City: " + city, tasks))
    # Keep the same assertion while asking the two geography questions about another city.
    records = []
    for i, row in enumerate(own):
        other = own[(i + 2) % len(own)]
        records.extend([row, (row[0], other[0], row[2], row[3], other[4], other[5][:2])])
    return records


def targets(records):
    """Retain just the two geography questions per edited city.

    Args:
        records: Interleaved own and rotated rows.

    Returns:
        Geography-only rows.
    """
    return [(*row[:-1], row[-1][:2]) for row in records[::2]]


def rotate(records):
    """Rotate only the donor, keeping the original requested answers for scoring.

    Args:
        records: Target pairs in panel order.

    Returns:
        Inputs with a distinct wrong country and unchanged recipient.
    """
    return [
        (city, shown, old, other[3], question, tasks)
        for (city, shown, old, _, question, tasks), other in zip(
            records, records[2:] + records[:2], strict=True
        )
    ]


def clean(model, tok, batch):
    """Read winners and logits without any intervention hooks.

    Args:
        model: Decoder.
        tok: Tokenizer.
        batch: Encoded evaluation panel.

    Returns:
        Predictions for all recipient prompts.
    """
    rows = []
    for i in range(0, len(batch[0]), 24):
        data, end = p.batch(model, batch[0][i : i + 24])
        hidden = model.base_model(data, use_cache=False).last_hidden_state[end]
        logits = model.get_output_embeddings()(hidden).float().cpu()
        rows.extend(w.winners(tok, logits, batch[2][i : i + 24]))
    return rows


def evaluate(model, tok, fitted, mask, gain, records):
    """Score the label intervention first and isolate the expanded comparison.

    Args:
        model: Frozen transformer.
        tok: Tokenizer.
        fitted: Previous state gate.
        mask: Selected attention heads.
        gain: Frozen development choice.
        records: Test subjects and controls.

    Returns:
        Original, amplified, ablated and reference predictions.
    """
    _, _, batch = s.encode(tok, records)
    scores, flags = g.decide(model, records, batch[0], fitted)
    active = flags["neural"]
    out = dict(gain=gain, active=active.tolist(), scores=scores.tolist(), rows=targets(records))
    out["clean"] = clean(model, tok, batch)
    out["baseline"] = run(model, tok, batch, active, mask, 1)
    out["amplified"] = run(model, tok, batch, active, mask, gain)
    # Ablations need only the target questions. Reuse their original label decisions.
    opened = active.reshape(-1, 8)[:, :2].flatten()
    for key, rows, early in (("last", targets(records), 0), ("wrong", rotate(targets(records)), 1)):
        _, _, part = s.encode(tok, rows)
        out[key] = run(model, tok, part, opened, mask, gain, early)
    out["rollback"] = clean(model, tok, batch)
    _, _, reference = s.encode(tok, w.expand(targets(records), opened))
    out["reference"] = run(model, tok, reference, opened, mask, 1)
    return out


def validate(model, tok, fitted, mask, gain):
    """Apply a fixed gain to both evaluation panels.

    Args:
        model: Transformer.
        tok: Tokenizer.
        fitted: Frozen state classifier.
        mask: Selected heads.
        gain: Development choice.
    """
    for key, records in (("replay", w.fresh()), ("fresh", fresh())):
        result = evaluate(model, tok, fitted, mask, gain, records)
        p.write("read-" + key, result)
        print(key, sorted(hits(result["amplified"], 8)), flush=True)


def profile(model, tok, records, fitted, mask, settings):
    """Measure only requests for the capital, keeping the original gating rule.

    Args:
        model: Transformer.
        tok: Tokenizer.
        records: Target pairs.
        fitted: Frozen gate.
        mask: Head mask.
        settings: Triples of split layer, initial gain and later gain.

    Returns:
        Observations by setting.
    """
    requests = [
        (*prefix, [task for task in tasks if task[0] == w.LABELS[1]]) for *prefix, tasks in records
    ]
    _, _, batch = s.encode(tok, requests)
    _, flags = g.decide(model, requests, batch[0], fitted)
    results = []
    for cut, high, low in settings:
        layer = torch.arange(len(mask))
        gains = torch.where(layer < cut, high, low)[:, None, None, None]
        values = run(model, tok, batch, flags["neural"], mask, gains)
        results.append(dict(setting=[cut, high, low], answers=values))
    return results


def best(trials, direct):
    """Preserve all uniform joint wins and prefer fewer changed layers.

    Args:
        trials: Uniform capital outputs followed by split runs.
        direct: Fixed country outputs.

    Returns:
        Settings for the most successful admissible trial.
    """
    scores = []
    for row in trials:
        cut, high, low = row["setting"]
        joint = {
            i
            for i, (a, b) in enumerate(zip(direct, row["answers"], strict=True))
            if a["new"] and b["new"]
        }
        scores.append((joint, cut, high, low))
    # Uniform comes first and wins any tie in the number of transfers.
    eligible = [x for x in scores if scores[0][0] <= x[0]]
    _, cut, high, low = max(
        eligible, key=lambda x: (len(x[0]), x[1] if x[2] == 3 else 0, -x[2], x[3], x[1])
    )
    return cut, high, low


def explore(model, tok, fitted, mask):
    """Freeze a second, request-specific development choice before measuring it.

    Args:
        model: Transformer.
        tok: Tokenizer.
        fitted: State gate.
        mask: Selected heads.
    """
    dev = json.loads((p.ROOT / "premise-read-dev.json").read_text())
    primary = dev["trials"]["3"]
    settings = [(cut, high, low) for cut in range(12, 16) for high in (3, 4) for low in (0, 1)]
    trials = [dict(setting=[16, 3, 3], answers=primary[1::2])]
    trials.extend(profile(model, tok, w.prompts(0, 0), fitted, mask, settings))
    selected = best(trials, primary[::2])
    p.write("read-split", dict(trials=trials, selected=selected))
    print("split", selected, flush=True)
    for key, records in (("replay", w.fresh()), ("fresh", fresh())):
        result = profile(model, tok, targets(records), fitted, mask, [selected])
        p.write("read-split-" + key, result[0])


@torch.inference_mode()
def main():
    """Rebuild the frozen classifier and run the experiment."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, rule = w.frozen(model)
    banks = g.samples(model, tok, p.panel(0)[:12], g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    gain = develop(model, tok, fitted, mask)
    validate(model, tok, fitted, mask, gain)
    explore(model, tok, fitted, mask)


if __name__ == "__main__":  # pragma: no cover
    main()
