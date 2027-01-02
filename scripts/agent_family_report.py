"""Statistics and result rows for the agent-family comparison."""

from __future__ import annotations

import json
import math
from pathlib import Path

from agent_family_common import (
    BUDGET_USD,
    FAMILIES,
    MODELS,
    OTHER,
    SCAN_TOKENS,
    SCORE_WINDOWS,
    SEED,
    UNITS_PER_MODEL,
)
from agent_family_runner import unit_folder


def record_cost(record: dict) -> tuple[float, int]:
    """Return a record's total priced cost and its count of unpriced calls.

    Args:
        record: An audit record as JSON.

    Returns:
        ``(cost_usd, unpriced_calls)``.
    """
    calls = (((record.get("submission") or {}).get("provenance") or {}).get("costs") or {}).get(
        "llm_calls"
    ) or []
    cost = sum(call["cost_usd"] for call in calls if call.get("cost_usd") is not None)
    unpriced = sum(call.get("cost_usd") is None for call in calls)
    return float(cost), unpriced


def spend(root: Path) -> float:
    """Return the priced provider spend in all records under ``root``.

    Args:
        root: Experiment scratch root.

    Returns:
        Total priced USD.
    """
    total = 0.0
    for path in root.glob("**/record.json"):
        if "independent-" in path.as_posix():
            continue
        try:
            total += record_cost(json.loads(path.read_text()))[0]
        except (OSError, ValueError, KeyError):
            continue
    for path in root.glob("**/independent-*/record.json"):
        try:
            total += record_cost(json.loads(path.read_text()))[0]
        except (OSError, ValueError, KeyError):
            continue
    return total


def mcnemar_exact(b: int, c: int) -> float:
    """Return the two-sided exact McNemar p-value from the two discordant counts.

    Args:
        b: Pairs where only the first arm passed.
        c: Pairs where only the second arm passed.

    Returns:
        The exact two-sided p-value.
    """
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def summary_row(family: str, rows: list[dict], scope: str = "all") -> dict:
    """Summarise one family's attempts.

    Args:
        family: Family name.
        rows: Arm rows for this family.
        scope: ``all`` or a model name.

    Returns:
        One results row.
    """
    from openinterpretability.core.stats import wilson

    # Count only completed attempts in this family and scope.
    attempts = [row for row in rows if row["family"] == family and row["record"]]
    if scope != "all":
        attempts = [row for row in attempts if row["model"] == scope]
    verified = sum(row["verified"] for row in attempts)
    cost = sum(row["cost_usd"] for row in attempts)
    # Wilson intervals handle the small samples and the zero-pass cases.
    n = len(attempts)
    low, high = wilson(verified, n)
    accuracies = [
        row["balanced_accuracy"] for row in attempts if row["balanced_accuracy"] is not None
    ]
    return {
        "table": "family",
        "scope": scope,
        "family": family,
        "attempts": n,
        "verified": verified,
        "rate": verified / n if n else None,
        "ci95": [low, high],
        "total_usd": round(cost, 6),
        "mean_usd": cost / n if n else None,
        "cost_per_verified_usd": cost / verified if verified else None,
        "mean_balanced_accuracy": sum(accuracies) / len(accuracies) if accuracies else None,
        "unpriced_calls": sum(row["unpriced_calls"] for row in attempts),
    }


def paired_row(rows: list[dict]) -> dict:
    """Summarise the paired DeepSeek minus Groq outcome difference.

    Args:
        rows: All arm rows.

    Returns:
        One results row.
    """
    from openinterpretability.core.stats import paired_difference

    # Keep only units where both families completed their attempt.
    by_unit: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["record"]:
            by_unit.setdefault(row["unit"], {})[row["family"]] = row
    pairs = [arms for arms in by_unit.values() if all(f in arms for f in FAMILIES)]
    # Discordant pairs drive both the exact McNemar test and the paired interval.
    deepseek_only = sum(
        arms["deepseek"]["verified"] and not arms["groq"]["verified"] for arms in pairs
    )
    groq_only = sum(arms["groq"]["verified"] and not arms["deepseek"]["verified"] for arms in pairs)
    both = sum(arms["deepseek"]["verified"] and arms["groq"]["verified"] for arms in pairs)
    neither = sum(
        not arms["deepseek"]["verified"] and not arms["groq"]["verified"] for arms in pairs
    )
    n = len(pairs)
    difference, low, high = (
        paired_difference(deepseek_only, groq_only, n) if n else (None, None, None)
    )
    return {
        "table": "paired",
        "pairs": n,
        "both": both,
        "deepseek_only": deepseek_only,
        "groq_only": groq_only,
        "neither": neither,
        "deepseek_minus_groq": difference,
        "difference_ci95": [low, high],
        "mcnemar_p": mcnemar_exact(deepseek_only, groq_only),
    }


def durability_row(rows: list[dict], scope: str = "all") -> dict:
    """Summarise independent-review outcomes for primary VERIFIED records.

    Args:
        rows: All arm rows.
        scope: ``all`` or a family name.

    Returns:
        One results row.
    """
    from openinterpretability.core.stats import wilson

    # Only primary passes enter independent review.
    selected = [
        row
        for row in rows
        if row["record"] and row["verified"] and (scope == "all" or row["family"] == scope)
    ]
    reviewed = [row for row in selected if row["independent_status"] is not None]
    # Durable passes are the primary passes that also passed the other family's review.
    durable = sum(row["independent_status"] == "VERIFIED" for row in reviewed)
    low, high = wilson(durable, len(reviewed))
    statuses: dict[str, int] = {}
    for row in reviewed:
        status = row["independent_status"]
        statuses[status] = statuses.get(status, 0) + 1
    cost = sum(row["independent_cost_usd"] or 0.0 for row in reviewed)
    # Cost per durable pass divides all primary spend plus review spend by durable passes.
    primary_rows = [
        row for row in rows if row["record"] and (scope == "all" or row["family"] == scope)
    ]
    primary_cost = sum(row["cost_usd"] for row in primary_rows)
    total_cost = primary_cost + cost
    return {
        "table": "durability",
        "scope": scope,
        "primary_verified": len(selected),
        "independently_reviewed": len(reviewed),
        "durable": durable,
        "agreement_rate": durable / len(reviewed) if reviewed else None,
        "ci95": [low, high],
        "independent_statuses": statuses,
        "independent_usd": round(cost, 6),
        "mean_independent_usd": cost / len(reviewed) if reviewed else None,
        "primary_attempt_usd": round(primary_cost, 6),
        "total_with_independent_usd": round(total_cost, 6),
        "cost_per_durable_usd": total_cost / durable if durable else None,
    }


def role_rows(rows: list[dict]) -> list[dict]:
    """Return cost rows by family and call role.

    Args:
        rows: All arm rows.

    Returns:
        One row per family and role.
    """
    totals: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if not row["record"]:
            continue
        for role, cost in row["role_costs"].items():
            totals.setdefault((row["family"], role), []).append(cost)
    out = []
    for (family, role), values in sorted(totals.items()):
        out.append(
            {
                "table": "cost_role",
                "family": family,
                "role": role,
                "calls": len(values),
                "total_usd": round(sum(values), 6),
                "mean_usd": sum(values) / len(values),
            }
        )
    return out


def arm_row(  # long-function: one outcome row mapping the record fields
    unit: dict,
    family: str,
    record: dict | None,
    independent: dict | None,
) -> dict:
    """Return one unit and family's outcome row.

    Args:
        unit: The manifest unit.
        family: Family name.
        record: The primary record, or None.
        independent: The independent review record, or None.

    Returns:
        The row.
    """
    if record is None:
        return {
            "unit": unit["slug"],
            "model": unit["model"],
            "family": family,
            "record": False,
        }
    # Pull the verdict fields and role costs into one flat row for the paper.
    verdict = record.get("verdict") or {}
    metrics = verdict.get("metrics") or {}
    gates = metrics.get("gates") or {}
    calls = (((record.get("submission") or {}).get("provenance") or {}).get("costs") or {}).get(
        "llm_calls"
    ) or []
    role_costs: dict[str, float] = {}
    # Each role's total cost is the sum of priced calls made by that role.
    for call in calls:
        if call.get("cost_usd") is not None:
            role = call.get("agent") or "other"
            role_costs[role] = role_costs.get(role, 0.0) + call["cost_usd"]
    cost, unpriced = record_cost(record)
    independent_status = None
    independent_cost = None
    # Independent-review fields exist only when a primary pass was reviewed.
    if independent is not None:
        independent_status = (independent.get("verdict") or {}).get("status")
        independent_cost = record_cost(independent)[0]
    return {
        "unit": unit["slug"],
        "model": unit["model"],
        "family": family,
        "record": True,
        "status": verdict.get("status"),
        "verified": verdict.get("status") == "VERIFIED",
        "reviewer_model": verdict.get("reviewer_agent_model"),
        "protocol": (verdict.get("policy") or {}).get("protocol_version"),
        "balanced_accuracy": metrics.get("balanced_accuracy"),
        "specificity": metrics.get("specificity"),
        "sensitivity": metrics.get("sensitivity"),
        "failed_gates": sorted(g for g, ok in gates.items() if not ok),
        "detection": ((verdict.get("explanation_scores") or {}).get("detection") or {}).get(
            "balanced_accuracy"
        ),
        "fuzzing": ((verdict.get("explanation_scores") or {}).get("fuzzing") or {}).get(
            "balanced_accuracy"
        ),
        "cost_usd": cost,
        "unpriced_calls": unpriced,
        "role_costs": role_costs,
        "independent_status": independent_status,
        "independent_cost_usd": independent_cost,
        "durable": independent_status == "VERIFIED" if independent_status is not None else None,
    }


def report_rows(  # long-function: builds every paper table from the scratch records
    manifest: dict, root: Path
) -> list[dict]:
    """Build the paper's results rows from a finished run.

    Args:
        manifest: The sample manifest.
        root: Experiment scratch root.

    Returns:
        Rows for ``results.jsonl``.
    """
    rows: list[dict] = []
    stops: list[str] = []
    arms: list[dict] = []
    # Walk units in manifest order so the figure's cumulative trace has a fixed order.
    for unit in manifest["units"]:
        unit_dir = unit_folder(root, unit)
        if not (unit_dir / "ev.prompt.md").exists():
            stops.append(unit["slug"])
            continue
        for family in FAMILIES:
            folder = unit_dir / family
            record_path = folder / "record.json"
            record = json.loads(record_path.read_text()) if record_path.exists() else None
            independent = None
            # Only primary passes have an independent-review record.
            if record is not None and (record.get("verdict") or {}).get("status") == "VERIFIED":
                other = OTHER[family]
                path = folder / f"independent-{other}" / "record.json"
                if path.exists():
                    independent = json.loads(path.read_text())
            arm = arm_row(unit, family, record, independent)
            arms.append(arm)
            rows.append({"table": "unit", **arm})
    # A paired unit needs both families' primary records.
    paired_units = {
        row["unit"]
        for row in arms
        if row["record"]
        and sum(1 for other in arms if other["unit"] == row["unit"] and other["record"])
        == len(FAMILIES)
    }
    design = {
        "table": "design",
        "issue": 8112,
        "protocol": "0.13",
        "seed": manifest.get("seed", SEED),
        "units": len(manifest["units"]),
        "models": manifest.get("models", list(MODELS)),
        "units_per_model": manifest.get("units_per_model", UNITS_PER_MODEL),
        "families": list(FAMILIES),
        "budget_usd": manifest.get("budget_usd", BUDGET_USD),
        "corpus": manifest.get("corpus", "corpus.jsonl"),
        "scan_tokens": SCAN_TOKENS,
        "score_windows": SCORE_WINDOWS,
        "complete_units": len(paired_units),
        "stops": stops,
        "primary_usd": round(sum(row["cost_usd"] for row in arms if row["record"]), 6),
        "independent_usd": round(
            sum(row["independent_cost_usd"] or 0.0 for row in arms if row["record"]), 6
        ),
    }
    design["total_usd"] = round(design["primary_usd"] + design["independent_usd"], 6)
    rows.insert(0, design)
    for family in FAMILIES:
        rows.append(summary_row(family, arms))
        for model in manifest.get("models", list(MODELS)):
            rows.append(summary_row(family, arms, model))
    rows.append(paired_row(arms))
    rows.append(durability_row(arms))
    for family in FAMILIES:
        rows.append(durability_row(arms, family))
    rows.extend(role_rows(arms))
    return rows
