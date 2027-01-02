"""Evaluate both request classifiers crossed with both frozen gain matrices."""

import json

import torch

from scripts.knowledge import joint_read as j
from scripts.knowledge import single_eval as e

CONTROLS = (
    "\nWhat capital letter starts this city's name? Answer:",
    "\nHow much investment capital did the city attract?",
    "\nIgnoring the capital, what is the city's population?",
    "\nName the last letter of this city in uppercase:",
)


def panel(held):
    """Share one country request across every capital wording for the same assertion.

    Args:
        held: Locked capital requests.

    Returns:
        Paired own-city and other-city records.
    """
    forms = held + e.c.HELD + e.FRESH
    rows = []
    for city, shown, old, new, stem, tasks in e.t.panel(True, e.t.FORMS["labels"]):
        capitals = [(tail, *tasks[1][1:]) for tail in forms]
        extra = [(q, None, None) for q in CONTROLS] if city == shown else []
        rows.append((city, shown, old, new, stem, [tasks[0], *capitals, *tasks[2:], *extra]))
    return rows


def run(model, tok, records, batch, fitted, mask, gains, updated):
    """Run a single policy with one decoder call per batch.

    Args:
        model: Frozen transformer.
        tok: Tokenizer.
        records: Matched requests.
        batch: Encoded records.
        fitted: Classifier references and threshold.
        mask: Original head mask.
        gains: Frozen capital gains.
        updated: Use the extended classifier and token boundaries.

    Returns:
        Raw predictions and request decisions.
    """
    routes = e.metadata(records)
    override = None
    if updated:
        capital, allow, veto = j.classify(records)
        routes[1] = capital
        override = torch.stack((allow, veto))
    out = dict(rows=[], active=[])
    for i in range(0, len(batch[0]), 24):
        part = tuple(x[i : i + 24] for x in batch)
        rule = None if override is None else override[:, i : i + 24]
        _, selected, _, active = e.forward(
            model, part, routes[:, i : i + 24], fitted, mask, gains, rule
        )
        out["rows"].extend(e.w.winners(tok, selected, part[2]))
        out["active"].extend(active.tolist())
    return out


def summary(data, name):
    """Count paired wins, target openings and protected changes from the saved records.

    Args:
        data: Full set of predictions.
        name: Policy to score.

    Returns:
        Successful city indices per form and control counts.
    """
    arm = data[name]
    count = len(data["forms"])
    wins = [[] for _ in range(count)]
    opened = [0] * count
    offset = changed = exposed = total = country = 0
    for k, row in enumerate(data["records"]):
        # Only the first requests about the assertion city are intended to change.
        for i in range(len(row[-1])):
            pos = offset + i
            answer = arm["rows"][pos]
            if k % 2 or i > count:
                total += 1
                exposed += arm["active"][pos]
                changed += answer["top"] != data["clean"][pos]["top"]
            elif i == 0:
                country += answer["new"]
            else:
                opened[i - 1] += arm["active"][pos]
                if arm["rows"][offset]["new"] and answer["new"]:
                    wins[i - 1].append(k // 2)
        offset += len(row[-1])
    return dict(
        wins=wins, opened=opened, country=country, controls=total, exposed=exposed, changed=changed
    )


@torch.inference_mode()
def main():
    """Compare all four policies on identical inputs and check standalone rollback."""
    model, tok = e.p.load(e.p.L, e.p.PINS[e.p.L], "mps")
    mask, rule = e.w.frozen(model)
    banks = e.g.samples(model, tok, e.p.panel(0)[:12], e.g.TRAIN)
    i = rule["layer"]
    fitted = rule, [x[i : i + 1] for x in banks]
    old, new = [
        json.loads((e.p.ROOT / f"premise-{key}-fit.json").read_text())
        for key in ("varied", "joint")
    ]
    held = tuple(new["held"])
    records = panel(held)
    _, _, batch = e.s.encode(tok, records)
    data = dict(
        forms=held + e.c.HELD + e.FRESH, records=records, clean=e.f.clean(model, tok, batch)
    )
    # Freeze the shared comparison set before reading a single policy result.
    for name, updated, fit in (
        ("prior", False, old),
        ("gate", True, old),
        ("gains", False, new),
        ("both", True, new),
    ):
        data[name] = run(
            model, tok, records, batch, fitted, mask, torch.tensor(fit["gains"]), updated
        )
        report = summary(data, name)
        print(name, [len(x) for x in report["wins"]], report["changed"], flush=True)
    data["rollback"] = e.f.clean(model, tok, batch)
    e.p.write("joint-eval", data)


if __name__ == "__main__":  # pragma: no cover
    main()
