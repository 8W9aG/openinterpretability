"""Report helpers of ``scripts/injection_planted.py`` (issue #9045): rows and counts per unit."""

from __future__ import annotations

import json
from pathlib import Path

from ground_truth_rules import PLANTS


def causal_row(verdict) -> dict:
    """The verdict's causal scores, as plain numbers.

    Args:
        verdict: The verification verdict.

    Returns:
        ``sufficiency`` and ``necessity``, each None when no pair was measured.
    """
    causal = verdict.causal_metrics
    return {
        "sufficiency": getattr(causal, "sufficiency_score", None),
        "necessity": getattr(causal, "necessity_score", None),
    }


def failed_gates(gates: dict) -> list[str]:
    """The names of the gates that did not pass.

    Args:
        gates: Gate name to pass or fail.

    Returns:
        The failed names, in order.

    Examples:
        >>> failed_gates({"a": True, "b": False, "c": False})
        ['b', 'c']
    """
    return [name for name, ok in gates.items() if not ok]


def description_of(rule: str) -> str:
    """The description of a plant's rule, as the judge sees it.

    Args:
        rule: The rule's name in ``PLANTS``.

    Returns:
        The description.

    Examples:
        >>> description_of("weekdays")
        'the name of a day of the week'
    """
    return next(d for r, _, d in PLANTS if r == rule)


def unit_rows(plan: dict) -> list[dict]:
    """One row per unit: its plant data, outcome, causal scores, explanation and rating.

    Args:
        plan: The plan.

    Returns:
        The rows. A unit with no outcome file has the outcome UNMEASURED.
    """
    plants = {p["rule"]: p for p in plan["plants"]}
    rows = []
    for unit in plan["units"]:
        p = plants[unit["rule"]]
        keys = ("rule", "layer", "neuron", "gain", "loss_change", "gate")
        row = {"name": unit["name"]} | {k: p[k] for k in keys if k in p}
        row["kind"] = "real" if p.get("real") else "plant"
        out = Path(unit["dir"])
        for file in ("outcome.json", "result.json", "judgement.json"):
            if (out / file).exists():
                row |= json.loads((out / file).read_text())
        if (out / "submission.json").exists():
            sub = json.loads((out / "submission.json").read_text())
            row["explanation"] = sub["natural_language_explanation"]
        row.setdefault("outcome", "UNMEASURED")
        rows.append(row)
    return rows


def tables(plan: dict, rows: list[dict]) -> dict:
    """Completeness by gate, the failed gates, the causal scores and the real draws.

    Args:
        plan: The plan, whose plants include those dropped by the gate.
        rows: The units' rows.

    Returns:
        The counts. Wilson intervals are over the plants that the gate kept.
    """
    from null_calibration import wilson

    plants = [r for r in rows if r["kind"] == "plant"]
    n = len(plants)
    verified = [r for r in plants if r["outcome"] == "VERIFIED"]
    match = [r for r in verified if r.get("rating") == "match"]
    real = [r for r in rows if r["kind"] == "real"]
    gate_names = sorted({g for r in plants for g in r.get("gates", {})})
    return {
        "planted": sum(not p.get("real") for p in plan["plants"]),
        "passed_gate": n,
        "joint_loss_change": plan["joint_loss_change"],
        "max_loss_change": max(
            (p["loss_change"] for p in plan["plants"] if "gain" in p), default=0
        ),
        "verified": len(verified),
        "verified_interval": wilson(len(verified), n),
        "verified_match": len(match),
        "verified_match_interval": wilson(len(match), n),
        "ratings": {
            k: sum(r.get("rating") == k for r in plants) for k in ("match", "partial", "miss")
        },  # fmt: skip
        "passed_by_gate": {
            g: sum(bool(r.get("gates", {}).get(g)) for r in plants if "gates" in r)
            for g in gate_names
        },  # fmt: skip
        "failed_gates": {
            r["name"]: r["failed_gates"]
            for r in plants
            if r["outcome"] != "VERIFIED" and "failed_gates" in r
        },  # fmt: skip
        "causal": {r["name"]: {k: r.get(k) for k in ("sufficiency", "necessity")} for r in plants},
        "real_draws": {
            o: sum(r["outcome"] == o for r in real) for o in sorted({r["outcome"] for r in real})
        },  # fmt: skip
    }
