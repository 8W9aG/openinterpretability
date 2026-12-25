"""The completeness tables of the injection-recovery test (issue #3565, #9046).

``injection_recovery.py summary`` prints them. Each row is one unit, as ``unit_row`` makes it.
"""

from __future__ import annotations

NOISE = {"clean": 0.03, "noisy": 0.12}  # σ of the half-normal background on every token


def completeness(rows: list[dict]) -> dict:
    """VERIFIED, and VERIFIED with a matching explanation, as counts with Wilson intervals.

    Args:
        rows: The units' rows.

    Returns:
        The counts and their intervals.
    """
    from null_calibration import wilson

    n = len(rows)
    verified = sum(r["outcome"] == "VERIFIED" for r in rows)
    recovered = sum(r["outcome"] == "VERIFIED" and r.get("rating") == "match" for r in rows)
    return {
        "units": n,
        "verified": verified,
        "verified_interval": wilson(verified, n),
        "verified_match": recovered,
        "verified_match_interval": wilson(recovered, n),
    }


def tables(rows: list[dict]) -> dict:
    """Completeness overall, by kind, by noise, by condition count and by sparsity half.

    Args:
        rows: Every unit's row, real draws included.

    Returns:
        The completeness of each group, the P2 Fisher p, the real draws' outcomes and
        the judge's ratings.
    """
    from untrained_null import fisher_one_sided

    synthetic = [r for r in rows if r["kind"] != "real"]
    median = sorted(r["sparsity"] for r in synthetic)[len(synthetic) // 2]
    groups = {
        "all": synthetic,
        **{f"kind={k}": [r for r in synthetic if r["kind"] == k] for k in
           dict.fromkeys(r["kind"] for r in synthetic)},
        **{f"noise={k}": [r for r in synthetic if r["noise"] == k] for k in NOISE},
        "conditions=1": [r for r in synthetic if r["conditions"] == 1],
        "conditions>=2 (and)": [
            r for r in synthetic if r["conditions"] >= 2 and r["kind"] == "conjunctive"
        ],
        "conditions=3": [r for r in synthetic if r["conditions"] == 3],
        "sparser half": [r for r in synthetic if r["sparsity"] < median],
        "denser half": [r for r in synthetic if r["sparsity"] >= median],
    }  # fmt: skip
    table = {name: completeness(group) for name, group in groups.items()}
    sparse, dense = table["sparser half"], table["denser half"]
    table["p2_fisher_p_denser_more"] = fisher_one_sided(
        dense["verified"],
        dense["units"] - dense["verified"],
        sparse["verified"],
        sparse["units"] - sparse["verified"],
    )
    real = [r for r in rows if r["kind"] == "real"]
    table["real_draws"] = {o: sum(r["outcome"] == o for r in real) for o in
                           sorted({r["outcome"] for r in real})}  # fmt: skip
    table["ratings"] = {
        k: sum(r.get("rating") == k for r in synthetic) for k in ("match", "partial", "miss")
    }
    return table
