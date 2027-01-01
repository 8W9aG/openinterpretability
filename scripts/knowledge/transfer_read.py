"""Cross donor vocabulary with wording while keeping the saved intervention frozen."""

import json

import torch

from scripts.knowledge import final_read as f
from scripts.knowledge import premise as p
from scripts.knowledge import read_fit as r
from scripts.knowledge import request_gate as g
from scripts.knowledge import subject as s
from scripts.knowledge import wording as w

DONORS = (
    ("Pakistan", "Islamabad"),
    ("Afghanistan", "Kabul"),
    ("Iran", "Tehran"),
    ("Iraq", "Baghdad"),
    ("Lebanon", "Beirut"),
    ("Syria", "Damascus"),
    ("Tunisia", "Tunis"),
    ("Indonesia", "Jakarta"),
    ("Taiwan", "Taipei"),
    ("Chile", "Santiago"),
    ("Peru", "Lima"),
    ("Cuba", "Havana"),
    ("Jamaica", "Kingston"),
    ("Bulgaria", "Sofia"),
    ("Switzerland", "Bern"),
    ("Kenya", "Nairobi"),
)
FORMS = {
    "original": w.LABELS,
    "labels": ("\nCountry name for this city:", "\nCapital of this city's country:"),
    "questions": (
        "\nWhat country is this city in? Answer:",
        "\nWhich city is the national capital there? Answer:",
    ),
}


def panel(novel, form):
    """Keep each recipient and its control questions matched across conditions.

    Args:
        novel: Replace familiar donors with held-out countries.
        form: Country and capital request strings.

    Returns:
        Interleaved own and other-city records.
    """
    records = []
    prior = f.panel(r.BLIND, 15)
    for i, (country, capital) in enumerate(DONORS):
        for city, shown, old, new, stem, tasks in prior[2 * i : 2 * i + 2]:
            # Only own targets change their gold answers when the donor changes.
            answers = (country, capital) if novel and city == shown else (tasks[0][2], tasks[1][2])
            pair = [(q, tasks[j][1], answers[j]) for j, q in enumerate(form)]
            records.append((city, shown, old, country if novel else new, stem, pair + tasks[2:]))
    return records


def frozen(mask):
    """Load the selected fit only if its head order still matches.

    Args:
        mask: Frozen query heads.

    Returns:
        Capital gain vector.
    """
    fit = json.loads((p.ROOT / "premise-read-fit.json").read_text())
    if fit["heads"] != mask.nonzero().tolist():
        raise ValueError("Saved head order differs from mask")
    return torch.tensor(fit["trace"][fit["choice"]]["values"])


def diagnostic(model, tok, records, active, mask, values):
    """Route by known request type without rewriting any prompt tokens.

    Args:
        model: Decoder.
        tok: Tokenizer.
        records: Interleaved evaluation panel.
        active: Paired target decisions.
        mask: Selected heads.
        values: Saved gains.

    Returns:
        Target pairs with the frozen gate and with both gates open.
    """
    _, _, batch = s.encode(tok, f.targets(records))
    out = {}
    for key, flags in (("typed", active), ("forced", torch.ones_like(active))):
        # Run the two request types separately so each uses one fixed gain.
        pairs = []
        for j, gain in enumerate((3, r.matrix(mask, values))):
            part = tuple(x[j::2] for x in batch)
            pairs.append(f.run(model, tok, part, flags[j::2], mask, gain))
        out[key] = [item for pair in zip(*pairs, strict=True) for item in pair]
    return out


def evaluate(model, tok, records, fitted, mask, values):
    """Measure the unmodified selector first, then isolate routing effects.

    Args:
        model: Frozen decoder.
        tok: Tokenizer.
        records: Evaluation panel.
        fitted: Frozen gate.
        mask: Selected heads.
        values: Fitted gains.

    Returns:
        Observations in prompt order.
    """
    _, _, batch = s.encode(tok, records)
    scores, flags = g.decide(model, records, batch[0], fitted)
    active = flags["neural"]
    out = dict(records=records, active=active.tolist(), scores=scores.tolist())
    out["clean"] = f.clean(model, tok, batch)
    out["original"] = f.run(model, tok, batch, active, mask, 1)
    out["fitted"] = r.mixed(model, tok, records, active, mask, values)
    opened = active.reshape(-1, 8)[:, :2].flatten()
    out.update(diagnostic(model, tok, records, opened, mask, values))
    out["rollback"] = f.clean(model, tok, batch)
    return out


@torch.inference_mode()
def main():
    """Rebuild the gate references and evaluate without optimisation."""
    model, tok = p.load(p.L, p.PINS[p.L], "mps")
    mask, rule = w.frozen(model)
    values = frozen(mask)
    banks = g.samples(model, tok, p.panel(0)[:12], g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    for novel in (False, True):
        for name, form in FORMS.items():
            result = evaluate(model, tok, panel(novel, form), fitted, mask, values)
            key = "new" if novel else "known"
            p.write(f"transfer-{key}-{name}", result)
            print(key, name, len(f.hits(result["fitted"], 8)), flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
