"""The summary rows of the toy-model check of the superposition finders (issue #5136).

``scripts/toy_superposition.py`` writes one row for each feature and finder. This module
counts them: the share of represented features that each finder recovers, and how the
two finders agree. It needs no model, so the figures read it too.
"""

from __future__ import annotations

import math


def cosine(a: list[float], b: list[float]) -> float:
    """The cosine of two directions, or 0 when one of them is zero.

    Args:
        a: The first direction.
        b: The second direction.

    Examples:
        >>> cosine([1.0, 0.0], [1.0, 1.0])
        0.7071067811865475
        >>> cosine([0.0, 0.0], [1.0, 0.0])
        0.0
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norms if norms else 0.0


def summary(rows: list[dict]) -> list[dict]:
    """One row for each sparsity, finder and ``k``: the share of represented features recovered.

    Args:
        rows: The feature and finder rows.

    Examples:
        >>> rs = [{"kind": "feature", "sparsity": 0.9, "seed": 0, "feature": 0,
        ...        "represented": True},
        ...       {"kind": "finder", "sparsity": 0.9, "seed": 0, "feature": 0, "finder": "circuit",
        ...        "k": 2, "cosine": 0.95, "recovered": True}]
        >>> s = summary(rs)[0]
        >>> s["recovered"], s["represented"], s["rate"]
        (1, 1, 1.0)
    """
    out = []
    keys = sorted({(r["sparsity"], r["finder"], r["k"]) for r in rows if r["kind"] == "finder"})
    for sparsity, finder, k in keys:
        part = [r for r in rows if r["kind"] == "finder" and r["sparsity"] == sparsity
                and r["finder"] == finder and r["k"] == k]  # fmt: skip
        represented = sum(r["kind"] == "feature" and r["sparsity"] == sparsity
                          and r["represented"] for r in rows)  # fmt: skip
        recovered = sum(bool(r["recovered"]) for r in part)
        cosines = sorted(r["cosine"] for r in part)
        out.append({"kind": "summary", "sparsity": sparsity, "finder": finder, "k": k,
                    "represented": represented, "recovered": recovered,
                    "rate": round(recovered / represented, 4) if represented else None,
                    "median_cosine": cosines[len(cosines) // 2]})  # fmt: skip
    return out


def _median(values: list[float]) -> float:
    """The median, or the upper of the two middle values.

    Args:
        values: The values; there is at least one.

    Examples:
        >>> _median([3.0, 1.0, 2.0, 4.0])
        3.0
    """
    return sorted(values)[len(values) // 2]


def neurons_used(truth: list[float], share: float = 0.25) -> int:
    """The number of neurons whose weight is at least ``share`` of the largest one.

    Args:
        truth: The feature's true direction.
        share: The share of the largest weight.

    Examples:
        >>> neurons_used([1.0, 0.3, 0.2, 0.0])
        2
    """
    peak = max(truth)
    return sum(v >= share * peak for v in truth)


def agreement(rows: list[dict]) -> list[dict]:
    """One row for each sparsity and ``k``: how the two finders agree, and how wide features are.

    The row gives medians over the represented features. They are:

    - the cosine of the probe's direction with the circuit's.
    - the share of the ``k`` neurons that both choose.
    - the share of the probe's weights that are negative.
    - the probe's held-out accuracy.
    - the number of neurons that each feature uses (:func:`neurons_used`).

    Args:
        rows: The feature and finder rows.

    Examples:
        >>> f = {"kind": "feature", "sparsity": 0.0, "seed": 0, "feature": 0, "represented": True,
        ...      "truth": [1.0, 1.0, 0.0]}
        >>> g = {"kind": "finder", "sparsity": 0.0, "seed": 0, "feature": 0, "k": 2}
        >>> p = {**g, "finder": "sparse-probe", "neurons": [0, 1], "direction": [1.0, -1.0, 0.0],
        ...      "probe_accuracy": 0.9}
        >>> c = {**g, "finder": "circuit", "neurons": [0, 2], "direction": [1.0, 0.0, 1.0]}
        >>> a = agreement([f, p, c])[0]
        >>> a["probe_circuit_cosine"], a["shared"], a["probe_negative"], a["neurons_used"]
        (0.5, 0.5, 0.5, 2)
    """
    width = {(r["sparsity"], r["seed"], r["feature"]): neurons_used(r["truth"])
             for r in rows if r["kind"] == "feature" and r["represented"]}  # fmt: skip
    finders = {(r["finder"], r["sparsity"], r["seed"], r["feature"], r["k"]): r
               for r in rows if r["kind"] == "finder"}  # fmt: skip
    out = []
    for sparsity, k in sorted({(key[1], key[4]) for key in finders if key[0] == "circuit"}):
        pairs = [(finders[("sparse-probe", *key[1:])], row) for key, row in finders.items()
                 if key[0] == "circuit" and key[1] == sparsity and key[4] == k]  # fmt: skip
        out.append({
            "kind": "agreement", "sparsity": sparsity, "k": k,
            "probe_circuit_cosine": round(_median(
                [cosine(p["direction"], c["direction"]) for p, c in pairs]), 4),
            "shared": _median([len(set(p["neurons"]) & set(c["neurons"])) / k for p, c in pairs]),
            "probe_negative": _median([sum(v < 0 for v in p["direction"]) / k for p, _ in pairs]),
            "probe_accuracy": _median([p["probe_accuracy"] for p, _ in pairs]),
            "neurons_used": _median([w for (s, _, _), w in width.items() if s == sparsity]),
        })  # fmt: skip
    return out
