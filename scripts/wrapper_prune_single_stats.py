"""Statistics for the L1 N671 single-neuron and interaction experiment (#7164).

Reads ``papers/wrapper-prune/results-l1-n671.jsonl`` and prints:

* recovered, lost and held-out KL for every condition, with exact McNemar p-values against
  the random layer-1 controls and against ``shared14``;
* the pairwise and leave-one-out KL table for all 14 shared neurons;
* a breakdown of the explanations broken when adding L1 N671 to ``shared14`` or to ``L2 N813``.
  It reports layer depth, margin, failing test, pole sign, correlation and scale-ratio shift.

    uv run python scripts/wrapper_prune_single_stats.py papers/wrapper-prune/results-l1-n671.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_change_stats import mcnemar  # noqa: E402
from reasoning_core_helpers import fisher_exact_pvalue, mann_whitney_u_pvalue  # noqa: E402

SPECIFICITY_GATE = 0.80  # review specificity threshold (docs/PROTOCOL.md)
SENSITIVITY_GATE = 0.60  # review sensitivity threshold (docs/PROTOCOL.md)


def pole_map(rows: list[dict]) -> dict[tuple[str, int | None], dict[str, dict]]:
    """Group base-passing pole rows by ``(condition, seed)`` then by slug.

    Args:
        rows: Rows from ``results-l1-n671.jsonl``.

    Returns:
        Nested mapping ``{(condition, seed): {slug: row}}``.
    """
    out: dict[tuple[str, int | None], dict[str, dict]] = {}
    for row in rows:
        if row.get("table") == "pole" and row.get("base_passes"):
            out.setdefault((row["condition"], row["seed"]), {})[row["slug"]] = row
    return out


def base_margins(rows: list[dict]) -> dict[str, float]:
    """Return each pole's base margin above its nearer review threshold.

    Args:
        rows: Rows from ``results-l1-n671.jsonl``.

    Returns:
        ``{slug: min(specificity - 0.80, sensitivity - 0.60)}``.
    """
    out = {}
    for row in rows:
        if row.get("table") == "base":
            rd = row["readings"]
            out[row["slug"]] = min(
                rd["specificity"] - SPECIFICITY_GATE,
                rd["sensitivity"] - SENSITIVITY_GATE,
            )
    return out


def condition_table(rows: list[dict]) -> list[dict]:
    """Compute recovered, lost, keep count and held-out KL for each tested condition.

    Args:
        rows: Rows from ``results-l1-n671.jsonl``.

    Returns:
        One summary dict per condition, in file order (excluding ``none``).
    """
    poles = pole_map(rows)
    none = poles[("none", None)]
    failed_none = {s for s, r in none.items() if not r["keeps"]}
    kept_none = {s for s, r in none.items() if r["keeps"]}
    summaries = [r for r in rows if r.get("table") == "summary"]
    out = []
    # Compare each condition's reproducing poles against the unpruned instruct baseline.
    for srow in summaries:
        key = (srow["condition"], srow["seed"])
        if key[0] == "none":
            continue
        got = poles[key]
        rec = {s for s in failed_none if got[s]["keeps"]}
        lost = {s for s in kept_none if not got[s]["keeps"]}
        out.append(
            {
                "table": "condition",
                "condition": key[0],
                "seed": key[1],
                "k": srow["k"],
                "keeps": srow["keeps"],
                "reproduced": srow["reproduced_on_base"],
                "keep_share": srow["keep_share"],
                "recovered": len(rec),
                "lost": len(lost),
                "held_kl": srow["held_kl"],
                "score_kl": srow["score_kl"],
            }
        )
    return out


def _compare_pair(
    poles: dict,
    label: str,
    key_a: tuple,
    key_b: tuple,
    subset: set[str],
    want_loss: bool,
) -> dict:
    """Return McNemar counts and exact p-value between ``key_a`` and ``key_b`` on ``subset``.

    Args:
        poles: Nested mapping from :func:`pole_map`.
        label: Comparison label.
        key_a: First ``(condition, seed)`` key.
        key_b: Second ``(condition, seed)`` key.
        subset: Pole slugs to compare.
        want_loss: True to test lost poles, False to test recovered poles.

    Returns:
        Dict with discordant counts and exact McNemar p-value.
    """
    a_set = {s for s in subset if (not poles[key_a][s]["keeps"]) == want_loss}
    b_set = {s for s in subset if (not poles[key_b][s]["keeps"]) == want_loss}
    a_only, b_only = len(a_set - b_set), len(b_set - a_set)
    return {
        "table": "paired_test",
        "comparison": label,
        "a_count": len(a_set),
        "b_count": len(b_set),
        "a_only": a_only,
        "b_only": b_only,
        "p": float(f"{mcnemar(a_only, b_only):.3g}"),
    }


FIXED_COMPARISONS = (
    ("shared14_plus_target vs shared14 (lost)", "shared14_plus_target", "shared14", True),
    (
        "shared14_plus_target vs shared14_plus_rival (lost)",
        "shared14_plus_target",
        "shared14_plus_rival",
        True,
    ),
    ("target_alone vs rival_alone (lost)", "target_alone", "rival_alone", True),
    ("target_alone vs rival_alone (recovered)", "target_alone", "rival_alone", False),
)


def paired_tests(rows: list[dict]) -> list[dict]:
    """Run exact McNemar tests comparing key conditions on the same poles.

    Args:
        rows: Rows from ``results-l1-n671.jsonl``.

    Returns:
        List of pairwise McNemar comparison rows.
    """
    poles = pole_map(rows)
    none = poles[("none", None)]
    kept = {s for s, r in none.items() if r["keeps"]}
    failed = {s for s, r in none.items() if not r["keeps"]}
    out = [
        _compare_pair(poles, lbl, (a, None), (b, None), kept if loss else failed, loss)
        for lbl, a, b, loss in FIXED_COMPARISONS
    ]
    if ("partner_plus_target", None) in poles and ("partner_alone", None) in poles:
        lbl = "partner_plus_target vs partner_alone (lost)"
        out.append(
            _compare_pair(
                poles, lbl, ("partner_plus_target", None), ("partner_alone", None), kept, True
            )
        )
    # Pair L1 N671 alone and with shared14 against each seeded random layer-1 control.
    for seed in sorted(s for c, s in poles if c == "layer_random_alone" and s is not None):
        lbl1 = f"target_alone vs layer_random_alone seed {seed} (lost)"
        lbl2 = f"shared14_plus_target vs shared14_plus_layer_random seed {seed} (lost)"
        out.append(
            _compare_pair(
                poles, lbl1, ("target_alone", None), ("layer_random_alone", seed), kept, True
            )
        )
        out.append(
            _compare_pair(
                poles,
                lbl2,
                ("shared14_plus_target", None),
                ("shared14_plus_layer_random", seed),
                kept,
                True,
            )
        )
    return out


def _layer_stats(broken_layers: list[int], surv_layers: list[int], surv_l2: list[int]) -> dict:
    """Summarize layer depth comparisons for newly broken against surviving poles.

    Args:
        broken_layers: Layers of newly broken poles.
        surv_layers: Layers of all surviving poles.
        surv_l2: Layers of surviving poles in layers 2 to 23.

    Returns:
        Layer depth medians, deep-half counts and p-values.
    """
    deep_b = sum(lay >= 12 for lay in broken_layers)
    deep_s = sum(lay >= 12 for lay in surv_l2)
    deep_p = fisher_exact_pvalue(deep_b, len(broken_layers) - deep_b, deep_s, len(surv_l2) - deep_s)
    return {
        "broken_in_l0_l1": sum(lay < 2 for lay in broken_layers),
        "broken_median_layer": statistics.median(broken_layers),
        "survived_median_layer": statistics.median(surv_layers),
        "survived_above_l1_median_layer": statistics.median(surv_l2),
        "layer_mwu_p": float(f"{mann_whitney_u_pvalue(broken_layers, surv_layers):.3g}"),
        "layer_above_l1_mwu_p": float(f"{mann_whitney_u_pvalue(broken_layers, surv_l2):.3g}"),
        "broken_deep_l12_23": deep_b,
        "survived_above_l1_deep_l12_23": deep_s,
        "deep_above_l1_fisher_p": float(f"{deep_p:.3g}"),
    }


def broken_breakdown(rows: list[dict], before_key: tuple, after_key: tuple) -> dict:
    """Characterize poles that keep under ``before_key`` and fail under ``after_key``.

    Args:
        rows: Rows from ``results-l1-n671.jsonl``.
        before_key: Baseline ``(condition, seed)`` key, such as ``("shared14", None)``.
        after_key: Perturbed ``(condition, seed)`` key, such as ``("shared14_plus_target", None)``.

    Returns:
        Summary dictionary of layer depth, margin quarters, failing tests, and activation shifts.
    """
    poles = pole_map(rows)
    before, after = poles[before_key], poles[after_key]
    margins = base_margins(rows)
    ordered = sorted(poles[("none", None)], key=lambda s: margins[s])
    quarters = {s: min(3, int(i / (len(ordered) / 4.0))) for i, s in enumerate(ordered)}
    kept_before = sorted(s for s, r in before.items() if r["keeps"])
    broken = [s for s in kept_before if not after[s]["keeps"]]
    survived = [s for s in kept_before if after[s]["keeps"]]
    surv_l2 = [before[s]["layer"] for s in survived if before[s]["layer"] >= 2]
    broken_m, surv_m = [margins[s] for s in broken], [margins[s] for s in survived]
    broken_dr = [after[s]["pearson"] - before[s]["pearson"] for s in broken]
    surv_dr = [after[s]["pearson"] - before[s]["pearson"] for s in survived]
    broken_drat = [abs(after[s]["ratio"] - before[s]["ratio"]) for s in broken]
    surv_drat = [abs(after[s]["ratio"] - before[s]["ratio"]) for s in survived]
    # Combine layer depth, base margin and scale-shift comparisons into one summary row.
    return {
        "table": "broken_breakdown",
        "before": before_key[0],
        "after": after_key[0],
        "kept_before": len(kept_before),
        "broken": len(broken),
        "survived": len(survived),
        "survived_above_l1": len(surv_l2),
        **_layer_stats(
            [before[s]["layer"] for s in broken], [before[s]["layer"] for s in survived], surv_l2
        ),
        "broken_margin_quarters": [sum(quarters[s] == q for s in broken) for q in range(4)],
        "survived_margin_quarters": [sum(quarters[s] == q for s in survived) for q in range(4)],
        "broken_median_margin": round(statistics.median(broken_m), 4),
        "survived_median_margin": round(statistics.median(surv_m), 4),
        "margin_mwu_p": float(f"{mann_whitney_u_pvalue(broken_m, surv_m):.3g}"),
        "failed_gates": dict(Counter("+".join(after[s]["changed"]["failed"]) for s in broken)),
        "poles": dict(Counter(before[s]["pole"] for s in broken)),
        "broken_median_delta_pearson": round(statistics.median(broken_dr), 4),
        "survived_median_delta_pearson": round(statistics.median(surv_dr), 4),
        "broken_median_abs_delta_ratio": round(statistics.median(broken_drat), 4),
        "survived_median_abs_delta_ratio": round(statistics.median(surv_drat), 4),
        "abs_delta_ratio_mwu_p": float(f"{mann_whitney_u_pvalue(broken_drat, surv_drat):.3g}"),
    }


@click.command()
@click.argument("results", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def main(results: Path) -> None:
    """Print every condition summary, paired test and broken-pole breakdown from ``results``.

    Args:
        results: Path to ``papers/wrapper-prune/results-l1-n671.jsonl``.
    """
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line]
    out = condition_table(rows) + paired_tests(rows)
    out.append(broken_breakdown(rows, ("shared14", None), ("shared14_plus_target", None)))
    poles = pole_map(rows)
    if ("partner_alone", None) in poles and ("partner_plus_target", None) in poles:
        out.append(broken_breakdown(rows, ("partner_alone", None), ("partner_plus_target", None)))
    out.extend(r for r in rows if r.get("table") in ("neuron_profile", "kl_interaction"))
    for row in out:
        click.echo(json.dumps(row))


if __name__ == "__main__":
    main()
