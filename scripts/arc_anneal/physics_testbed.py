"""Reverse the causal query and vary the order of both responses."""

import argparse
import json

from openinterpretability.capability.definitions import Question, arc_prompt
from openinterpretability.cli import _load_runner
from scripts.arc_anneal.data import MODEL
from scripts.arc_anneal.physics import choose, learn
from scripts.arc_anneal.reversal import LAWS, pairs
from scripts.arc_anneal.score import totals
from scripts.arc_anneal.transfer import capture


def fresh():
    """Exchange the changed and requested variables for each relation."""
    rows = []
    for i, (constant, effect, cause, sign) in enumerate(LAWS):
        options = (" It decreases.", " It increases.")[:: 1 if i % 2 else -1]
        for shift, verb in [(1, "rises"), (-1, "falls")]:
            stem = f"Holding {constant} steady, {cause} {verb}. How does {effect} change?"
            correct = " It increases." if shift * sign > 0 else " It decreases."
            rows.append(Question(arc_prompt(stem), options, options.index(correct)))
    return rows


def assisted(rows, baseline, fitted):
    """Return the model choice when the physics tool abstains.

    Args:
        rows: Prompt and choices.
        baseline: Unmodified predictions.
        fitted: Simulated model coefficients.
    """
    out = baseline.clone()
    used = 0
    for i, q in enumerate(rows):
        stem = q.context.removeprefix("Question: ").removesuffix("\nAnswer:")
        result = choose(stem, q.options, fitted)
        if result is not None:
            out[i] = result
            used += 1
    return out, used


def score(runner, rows):
    """Compare the tool and the base on identical prompts.

    Args:
        runner: Frozen Pythia.
        rows: Ordered prompt pairs.
    """
    d = capture(runner, rows)
    original = totals(d, d["values"]).argmax(1)
    tool, used = assisted(rows, original, learn())
    report = {"used": used}
    for name, pred in [("base", original), ("assisted", tool)]:
        hits = (pred == d["right"]).reshape(-1, 2)
        report[name] = dict(
            right=int(hits.sum()), both=int(hits.all(1).sum()), choices=pred.tolist()
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    model = _load_runner(MODEL, args.device, "float32")
    model.model.eval().requires_grad_(False)
    print(json.dumps(dict(original=score(model, pairs()), reversed=score(model, fresh()))))
