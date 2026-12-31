"""Disentangle direct country writes from deduction of a separate badge code."""

import json
from itertools import product
from pathlib import Path

import torch

from scripts.knowledge.evaluate_gate import delta, forward
from scripts.knowledge.external import read
from scripts.knowledge.hops import decisions
from scripts.knowledge.relation import DIGEST, features

RULES = (("red", "blue"), ("cat", "dog"))
COUNTRIES = ("Spain", "Italy")
FORMS = ("The citizen badge for {} is", "Which badge follows from the citizenship of {}? Answer:")


def queries(names, rule, swap, present):
    """Ask about the badge without revealing anyone's citizenship.

    Args:
        names: Held-out subjects.
        rule: Code vocabulary.
        swap: Reverse the rule.
        present: Retain or remove the second premise.

    Returns:
        Interleaved prompts.
    """
    a, b = rule[:: -1 if swap else 1]
    prefix = (
        f"Citizens of Spain get a {a} badge. Citizens of Italy get a {b} badge. " if present else ""
    )
    return [prefix + t.format(name) for name in names for t in FORMS]


def score(model, tok, c, names, rule, swap, present):
    """Evaluate both country assignments and removal of the country write.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        c: Probe cache.
        names: Subjects.
        rule: Pair of badges.
        swap: Reverse badge assignment.
        present: Keep second premise.

    Returns:
        Full-vocabulary and two-choice predictions.
    """
    seqs = [tok.encode(p) for p in queries(names, rule, swap, present)]
    part = [(2, i, dict(subject=n, relation_id="P27")) for i, n in enumerate(names) for _ in FORMS]
    mask = decisions(model, tok, c, part, seqs)
    h = features(model.base_model, seqs)[-1]
    ids = [tok.encode(" " + s) for s in (*COUNTRIES, *rule)]
    if any(len(a) != 1 for a in ids) or len({a[0] for a in ids}) != 4:
        raise ValueError("Need four disjoint single tokens")
    # The target for this branch is always a country, never the badge.
    countries = torch.tensor([a[0] for a in ids[:2]])
    badges = torch.tensor([a[0] for a in ids[2:]])
    outputs = [forward(model, seqs)]
    for flip in (0, 1):
        target = countries[(torch.arange(len(seqs)) // 2 + flip) % 2]
        edited = h + delta(model, target) * mask[:, None]
        outputs.append(model.get_output_embeddings()(model.base_model.final_layer_norm(edited)))
    logits = torch.stack(outputs)
    return dict(
        fired=int(mask.sum()),
        top=logits.argmax(2).tolist(),
        choice=logits[:, :, badges].argmax(2).tolist(),
        badges=badges.tolist(),
    )


@torch.inference_mode()
def run(model, tok, c, source, path):
    """Keep new subjects disjoint from the pilot and the validation panel.

    Args:
        model: Frozen checkpoint.
        tok: Tokenizer.
        c: Training cache.
        source: CounterFact file.
        path: Output JSON.
    """
    # Draw fresh subjects from a later part of the dataset.
    rows = read(source, DIGEST)
    used = {r[1] for r in c["cases"]} | {
        r["requested_rewrite"]["subject"] for r in rows[:126] + rows[-5000:]
    }
    names = list(
        dict.fromkeys(
            r["requested_rewrite"]["subject"]
            for r in rows[12000:14000]
            if r["requested_rewrite"]["relation_id"] == "P27"
            and r["requested_rewrite"]["subject"] not in used
        )
    )[:8]
    # Cross each badge pair with both reversals and the missing rule.
    trials = [
        dict(
            rule=rule,
            swap=swap,
            present=present,
            **score(model, tok, c, names, rule, swap, present),
        )
        for rule, swap, present in product(RULES, (False, True), (False, True))
    ]
    Path(path).write_text(json.dumps(dict(names=names, trials=trials)) + "\n")
