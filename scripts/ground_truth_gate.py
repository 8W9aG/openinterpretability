"""The screen and the gate of the ground-truth calibration (``scripts/ground_truth.py``).

The screen keeps a context rule only at a layer whose MLP input holds it linearly. The
gate keeps a plant only when it fires on its rule on held-out documents.
"""

from __future__ import annotations

import click
import torch
from ground_truth_rules import CONTEXT_RULES

SCREEN_AUROC = 0.99  # a context rule is planted only where a layer's probe reaches this
GATE = {"precision": 0.8, "recall": 0.8}  # on held-out documents, at the protocol's line
LINE = 0.25  # the protocol's activation_threshold


def gate_scores(act: torch.Tensor, y: torch.Tensor, test: torch.Tensor, scale: float) -> dict:
    """Precision, recall and active share on the ``test`` tokens, at the protocol's line.

    Args:
        act: The plant's activation on each token.
        y: Whether each token matches the plant's rule.
        test: The mask of the held-out tokens.
        scale: The plant's maximum activation. The line is ``LINE`` times it.
    """
    fired = act >= LINE * scale
    tp = int((fired & y)[test].sum())
    return {
        "precision": tp / max(int(fired[test].sum()), 1),
        "recall": tp / max(int(y[test].sum()), 1),
        "active_share": float(fired[test].float().mean()),
        "positives": int(y.sum()),
    }


def gate_stable(plants: list[dict], score) -> list[dict]:
    """Gate each plant alone, then gate the passing plants together until none fails.

    Each plant gets ``gate_alone`` (its gate when it is the only plant), ``gate`` (its
    last gate), ``passed``, and ``installed`` (it is in the final model).

    Args:
        plants: The plants, each with its ``rule``, ``layer`` and ``neuron``.
        score: ``score(installed, plant)`` gives ``plant``'s gate scores on a model with
            the plants of ``installed``, and only those, installed.
    """
    for p in plants:
        p["gate_alone"] = p["gate"] = score([p], p)
        p["passed"] = passes(p["gate"])
    kept = [p for p in plants if p["passed"]]
    while kept:
        for p in kept:
            p["gate"] = score(kept, p)
            p["passed"] = passes(p["gate"])
        if all(p["passed"] for p in kept):
            break
        kept = [p for p in kept if p["passed"]]
    for p in plants:
        p["installed"] = p in kept
        click.echo(f"{p['rule']}: alone {p['gate_alone']}, last {p['gate']}, {p['passed']}")
    return kept


def passes(scores: dict) -> bool:
    """Whether gate ``scores`` reach every threshold of ``GATE``.

    Args:
        scores: A plant's gate scores, from ``gate_scores``.
    """
    return all(scores[m] >= v for m, v in GATE.items())


def choose_layers(table: dict[str, list[float]], floor: float = SCREEN_AUROC) -> list:
    """Each rule's best layer, as ``(rule, layer, auroc)``, for the rules that reach ``floor``.

    A tie goes to the earlier layer.

    Args:
        table: Each rule's held-out AUROC at each layer, in layer order.
        floor: The lowest AUROC that keeps a rule.
    """
    chosen = []
    for rule, scores in table.items():
        layer = max(range(len(scores)), key=lambda la: (scores[la], -la))
        if scores[layer] >= floor:
            chosen.append((rule, layer, scores[layer]))
    return chosen


def context_specs(screen: dict) -> list:
    """The context study's plants, ``(rule, layer, description)``, from a screen's table.

    Args:
        screen: The screen's output, with each rule's AUROC per layer under ``auroc``.
    """
    descriptions = dict(CONTEXT_RULES)
    return [(r, la, descriptions[r]) for r, la, _ in choose_layers(screen["auroc"])]
