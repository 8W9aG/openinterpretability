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


def line_fit(median: float, peak: float, target: float, line: float = LINE) -> tuple[float, float]:
    """The gain and offset that put the probe's decision point at the gate's line (#9080).

    The plant's pre-activation is ``gain * z + offset``, where ``z`` is the probe's logit.
    The median positive stays at ``target``. The decision point (``z = 0``) then reads
    ``line`` times the plant's maximum, which is the activation at ``z = peak``.

    Args:
        median: The probe's median logit on the labelled fit tokens. It is above 0.
        peak: The probe's highest logit on the fit tokens. It is above ``median``.
        target: The pre-activation that the median positive gets.
        line: The share of the maximum at which the gate reads a token as fired.

    Returns:
        Tuple of the gain and the offset.
    """

    def gelu(x: float) -> float:
        """GELU (tanh form) of ``x``, as the plant's activation function.

        Args:
            x: The pre-activation.
        """
        return float(
            torch.nn.functional.gelu(torch.tensor(x, dtype=torch.float64), approximate="tanh")
        )

    def gap(gain: float) -> float:
        """Activation at the decision point, less ``line`` times the maximum.

        Args:
            gain: The trial gain of the probe's logit.
        """
        return gelu(target - gain * median) - line * gelu(target + gain * (peak - median))

    low, high = 0.0, target / median  # gap > 0 at the start and < 0 at the end
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if gap(mid) > 0 else (low, mid)
    gain = (low + high) / 2
    return gain, target - gain * median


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


def context_specs(screen: dict, rules: list[tuple[str, str]] = CONTEXT_RULES) -> list:
    """The context study's plants, ``(rule, layer, description)``, from a screen's table.

    Args:
        screen: The screen's output, with each rule's AUROC per layer under ``auroc``.
        rules: Rule list mapping rule names to judge descriptions.
    """
    descriptions = dict(rules)
    return [(r, la, descriptions[r]) for r, la, _ in choose_layers(screen["auroc"])]
