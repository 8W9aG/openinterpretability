"""Pair the two audits of each original LoRA direction and native pole (#16196).

Run from the repository root with python scripts/lora_units_repeat.py.
"""

from __future__ import annotations

import json

from lora_units_stats import ARMS, PAPER, arm_row, sign_p, test_rows, unit_row


def paired_rows(originals: list[dict], repeats: list[dict]) -> list[dict]:
    """Match by signed unit, never by the order of the audit files.

    Args:
        originals: Original unit rows for the two arms.
        repeats: Repeat unit rows with their arm left blank.

    Raises:
        ValueError: When either list contains duplicates or the units differ.
    """
    old = {(r["layer"], r["unit"]): r for r in originals}
    new = {(r["layer"], r["unit"]): r for r in repeats}
    if len(old) != len(originals) or len(new) != len(repeats) or old.keys() != new.keys():
        raise ValueError("Expected one repeat of each distinct original unit.")
    return [
        {
            **new[key],
            "arm": row["arm"],
            "draw_seed": row["seed"],
            "original_record": row["record"],
            "original_status": row["status"],
            "original_specificity": row["specificity"],
        }
        for key, row in old.items()
    ]


def changes(rows: list[dict], arm: str) -> dict:
    """Count switches and apply an exact paired test to the discordant pairs.

    Args:
        rows: Matched unit rows.
        arm: The arm to summarise.
    """
    shifts = [
        int(r["status"] == "VERIFIED") - int(r["original_status"] == "VERIFIED")
        for r in rows
        if r["arm"] == arm
    ]
    gains, losses = shifts.count(1), shifts.count(-1)
    return {
        "table": "changes",
        "arm": arm,
        "gains": gains,
        "losses": losses,
        "net": gains - losses,
        "p": sign_p(gains, gains + losses),
    }


def main() -> None:  # pragma: no cover - reads the archived audits
    """Write the paired rows, arm summaries and between-arm tests."""
    originals = [
        r
        for r in map(json.loads, (PAPER / "results.jsonl").read_text().splitlines())
        if r["table"] == "unit" and r["arm"] in ARMS
    ]
    repeats = []
    for path in sorted((PAPER / "repeat").glob("*.json")):
        record = json.loads(path.read_text())
        if record["submission"]["identifier"]["model_name"] != "Qwen/Qwen2.5-0.5B":
            raise ValueError(f"Unexpected model in {path}")
        repeats.append(unit_row(record, "", str(path)))
    rows = paired_rows(originals, repeats)
    results = [*rows, *test_rows(rows)]
    for arm in ARMS:
        results.extend([arm_row(rows, arm), changes(rows, arm)])
    (PAPER / "results.repeat.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))


if __name__ == "__main__":
    main()
