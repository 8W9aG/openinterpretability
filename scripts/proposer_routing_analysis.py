"""Measure VERIFIED rates and costs by proposer model and active-share band (#9213).

Issue #9213 asks whether a cheap proposer suffices on narrow units while a stronger
proposer gains more on broad units. This script reads stored records from
``wiki/experiments/``. It computes VERIFIED rates, pairwise gaps, interaction models,
stratified checks and cost per VERIFIED across routing policies.

It runs no model and makes no LLM call. Reported, not gated.

Usage:
    uv run python scripts/proposer_routing_analysis.py --out docs/analyses/proposer-routing.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click

from openinterpretability.agents.proposer_line import BROAD_SHARE
from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.paths import DEFAULT_WIKI_DIR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proposer_routing_stats as prs  # noqa: E402  (sibling helper script)

DEFAULT_SINCE = "2026-11-20"  # baseline window cited in issue #9213
PRIMARY_PROPOSERS = (
    "external/claude-opus-5-5",
    "external/deepseek-flash",
    "external/muse-spark-1.3",
)
CANONICAL_PROPOSERS = tuple(canonical_agent(model) for model in PRIMARY_PROPOSERS)
PROPOSER_PAIRS = (
    ("external/claude-opus-5-5", "external/deepseek-flash"),
    ("external/claude-opus-5-5", "external/muse-spark-1.3"),
    ("external/deepseek-flash", "external/muse-spark-1.3"),
)
# Representative fixed downstream costs (reviewer + judge) for routing cost comparison.
DOWNSTREAM_SCENARIOS: tuple[tuple[str, float], ...] = (
    ("proposer_only", 0.0),
    ("muse_reviewer_plus_jev", 0.06),
    ("sonnet_reviewer_plus_jev", 0.165),
)


def _mean_or_none(values: Sequence[float]) -> float | None:
    """Return the arithmetic mean of ``values``, or ``None`` when empty.

    Args:
        values: Numeric observations.

    Returns:
        Mean value or ``None``.
    """
    return float(sum(values) / len(values)) if values else None


def summarize_cell(rows: Sequence[prs.RecordRow]) -> dict[str, Any]:
    """Summarize VERIFIED rate, review metrics and costs for one group of rows.

    Args:
        rows: Records belonging to the cell.

    Returns:
        Dictionary of counts, Wilson interval, metric means and USD costs.

    Examples:
        >>> summarize_cell([])["n"]
        0
    """
    n = len(rows)
    verified = sum(row.verified for row in rows)
    rate, low, high = prs.wilson_interval(verified, n)
    specs = [row.specificity for row in rows if row.specificity is not None]
    sens = [row.sensitivity for row in rows if row.sensitivity is not None]
    prop_priced = [row for row in rows if row.proposer_usd is not None]
    prop_sum = sum(row.proposer_usd for row in prop_priced if row.proposer_usd is not None)
    prop_ver = sum(row.verified for row in prop_priced)
    tot_priced = [row for row in rows if row.total_usd is not None]
    tot_sum = sum(row.total_usd for row in tot_priced if row.total_usd is not None)
    tot_ver = sum(row.verified for row in tot_priced)
    # Divide total priced USD by priced VERIFIED count to match costs.by_agent.
    return {
        "n": n, "verified": verified, "rate": round(rate, 6),
        "ci_low": round(low, 6), "ci_high": round(high, 6),
        "mean_specificity": round(m, 4) if (m := _mean_or_none(specs)) is not None else None,
        "mean_sensitivity": round(m, 4) if (m := _mean_or_none(sens)) is not None else None,
        "priced_proposer": len(prop_priced), "priced_proposer_verified": prop_ver,
        "mean_proposer_usd": round(prop_sum / len(prop_priced), 5) if prop_priced else None,
        "proposer_usd_per_verified": round(prop_sum / prop_ver, 4) if prop_ver else None,
        "priced_total": len(tot_priced), "priced_total_verified": tot_ver,
        "mean_total_usd": round(tot_sum / len(tot_priced), 5) if tot_priced else None,
        "total_usd_per_verified": round(tot_sum / tot_ver, 4) if tot_ver else None,
    }  # fmt: skip


def band_table(
    rows: Sequence[prs.RecordRow],
    proposers: Sequence[str],
    *,
    use_canonical: bool = False,
) -> dict[str, Any]:
    """Build the proposer by active-share band summary table.

    Args:
        rows: Candidate records.
        proposers: Ordered proposer names to include.
        use_canonical: Group by canonical proposer name instead of raw name.

    Returns:
        Dictionary with ``overall`` and ``by_band`` summaries per proposer.

    Examples:
        >>> band_table([], ("external/deepseek-flash",))["overall"]["external/deepseek-flash"]["n"]
        0
    """
    key_fn = (lambda r: r.proposer) if use_canonical else (lambda r: r.proposer_raw)
    grouped: dict[str, list[prs.RecordRow]] = {name: [] for name in proposers}
    for row in rows:
        key = key_fn(row)
        if key in grouped and row.active_share is not None:
            grouped[key].append(row)
    by_band: dict[str, dict[str, Any]] = {}
    for name, _, _ in prs.BANDS:
        by_band[name] = {
            prop: summarize_cell(
                [r for r in grouped[prop] if prs.band_name(r.active_share) == name]
            )
            for prop in proposers
        }
    return {
        "overall": {prop: summarize_cell(grouped[prop]) for prop in proposers},
        "by_band": by_band,
    }


def gap_analysis(
    rows: Sequence[prs.RecordRow],
    *,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run pairwise gap, difference-in-differences and logistic interaction analyses.

    Args:
        rows: Records in the analysis window.
        draws: Bootstrap resamples per comparison.
        seed: Base random seed.

    Returns:
        Dictionary keyed by ``"<stronger> vs <cheaper>"``.

    Examples:
        >>> sorted(gap_analysis([], draws=10).keys())[0]
        'external/claude-opus-5-5 vs external/deepseek-flash'
    """
    valid = [row for row in rows if row.active_share is not None]
    result: dict[str, Any] = {}
    for pair_idx, (stronger, cheaper) in enumerate(PROPOSER_PAIRS):
        rows_a = [row for row in valid if row.proposer_raw == stronger]
        rows_b = [row for row in valid if row.proposer_raw == cheaper]
        by_band = {
            name: prs.bootstrap_gap(
                [row for row in rows_a if prs.band_name(row.active_share) == name],
                [row for row in rows_b if prs.band_name(row.active_share) == name],
                draws=draws,
                seed=seed + pair_idx * 100 + band_idx,
            )
            for band_idx, (name, _, _) in enumerate(prs.BANDS)
        }
        narrow_a = [r for r in rows_a if (r.active_share or 0.0) < 0.01]
        narrow_b = [r for r in rows_b if (r.active_share or 0.0) < 0.01]
        b3_a = [r for r in rows_a if (r.active_share or 0.0) >= BROAD_SHARE]
        b3_b = [r for r in rows_b if (r.active_share or 0.0) >= BROAD_SHARE]
        b10_a = [r for r in rows_a if (r.active_share or 0.0) >= 0.10]
        b10_b = [r for r in rows_b if (r.active_share or 0.0) >= 0.10]
        # Evaluate both BROAD_SHARE (3%) and the issue's 10% broad boundary.
        result[f"{stronger} vs {cheaper}"] = {
            "by_band": by_band,
            "did_broad_3pct_vs_under_1pct": prs.bootstrap_did(
                b3_a, b3_b, narrow_a, narrow_b, draws=draws, seed=seed + pair_idx * 100 + 50
            ),
            "did_broad_10pct_vs_under_1pct": prs.bootstrap_did(
                b10_a, b10_b, narrow_a, narrow_b, draws=draws, seed=seed + pair_idx * 100 + 60
            ),
            "logistic_unadjusted": prs.logistic_interaction(valid, stronger, cheaper),
            "logistic_adjusted": prs.logistic_interaction(valid, stronger, cheaper, adjusted=True),
        }
    return result


def paired_units_summary(rows: Sequence[prs.RecordRow]) -> dict[str, Any]:
    """Compare proposers on units audited by both models in the same window.

    Args:
        rows: Records in the analysis window.

    Returns:
        Per-pair, per-band counts of units verified by each proposer.

    Examples:
        >>> out = paired_units_summary([])
        >>> out["external/claude-opus-5-5 vs external/deepseek-flash"]["<1%"]["units"]
        0
    """
    by_unit: dict[str, list[prs.RecordRow]] = defaultdict(list)
    for row in rows:
        if row.active_share is not None:
            by_unit[row.unit_slug].append(row)
    out: dict[str, Any] = {}
    for stronger, cheaper in PROPOSER_PAIRS:
        per_band: dict[str, Any] = {}
        for name, low, high in prs.BANDS:
            units = strong_ver = cheap_ver = 0
            for unit_rows in by_unit.values():
                ra = [r for r in unit_rows if r.proposer_raw == stronger]
                rb = [r for r in unit_rows if r.proposer_raw == cheaper]
                if not ra or not rb:
                    continue
                mean_share = sum(r.active_share or 0.0 for r in unit_rows) / len(unit_rows)
                if not (low <= mean_share < high):
                    continue
                units += 1
                strong_ver += int(any(r.verified for r in ra))
                cheap_ver += int(any(r.verified for r in rb))
            per_band[name] = {
                "units": units, "stronger_verified": strong_ver, "cheaper_verified": cheap_ver,
                "stronger_rate": round(strong_ver / units, 4) if units else None,
                "cheaper_rate": round(cheap_ver / units, 4) if units else None,
            }  # fmt: skip
        out[f"{stronger} vs {cheaper}"] = per_band
    return out


def stratified_checks(rows: Sequence[prs.RecordRow]) -> dict[str, Any]:
    """Compute proposer by active-share tables across confound-controlled slices.

    Args:
        rows: Records in the primary analysis window.

    Returns:
        Dictionary of stratified band tables and same-unit comparisons.

    Examples:
        >>> sorted(stratified_checks([]).keys())[0]
        'non_pythia'
    """
    pythia = [r for r in rows if r.target_model == "EleutherAI/pythia-70m"]
    non_pythia = [r for r in rows if r.target_model != "EleutherAI/pythia-70m"]
    random_explore = [r for r in rows if r.selection == "random" and not r.is_revision]
    rev_muse = [r for r in rows if r.reviewer_raw == "external/muse-spark-1.3"]
    rev_deepseek = [r for r in rows if r.reviewer_raw == "external/deepseek-flash"]
    ds_muse = ("external/deepseek-flash", "external/muse-spark-1.3")
    return {
        "pythia_70m": band_table(pythia, PRIMARY_PROPOSERS),
        "non_pythia": band_table(non_pythia, PRIMARY_PROPOSERS),
        "random_first_attempt": band_table(random_explore, PRIMARY_PROPOSERS),
        "same_reviewer_muse": band_table(rev_muse, ds_muse),
        "same_reviewer_deepseek": band_table(rev_deepseek, ds_muse),
        "paired_units": paired_units_summary(rows),
    }


def _policy_eval(
    band_weights: dict[str, float],
    table: dict[str, dict[str, Any]],
    assignment: dict[str, str],
    overhead_usd: float,
) -> dict[str, float | None]:
    """Evaluate expected VERIFIED rate and USD per VERIFIED for one band-to-proposer map.

    Args:
        band_weights: Share of records falling in each active-share band.
        table: ``by_band`` dictionary from :func:`band_table`.
        assignment: Mapping from band label to raw proposer name.
        overhead_usd: Fixed non-proposer downstream USD added per experiment.

    Returns:
        Expected VERIFIED rate, mean USD per run and USD per VERIFIED record.
    """
    exp_ver = exp_usd = 0.0
    for name, weight in band_weights.items():
        cell = table[name][assignment[name]]
        exp_ver += weight * float(cell["rate"])
        prop_usd = cell["mean_proposer_usd"]
        if prop_usd is None:
            return {"verified_rate": round(exp_ver, 6), "mean_usd": None, "usd_per_verified": None}
        exp_usd += weight * (float(prop_usd) + overhead_usd)
    cpv = round(exp_usd / exp_ver, 4) if exp_ver > 0 else None
    return {
        "verified_rate": round(exp_ver, 6),
        "mean_usd": round(exp_usd, 5),
        "usd_per_verified": cpv,
    }


def _routing_policies() -> dict[str, dict[str, str]]:
    """Build band-to-proposer assignments for uniform, broad-escalation and reverse policies.

    Returns:
        Mapping from policy name to ``{band_name: proposer_raw}``.
    """
    bands = [name for name, _, _ in prs.BANDS]
    opus, deepseek, muse = PRIMARY_PROPOSERS
    return {
        "uniform_opus": {b: opus for b in bands},
        "uniform_deepseek": {b: deepseek for b in bands},
        "uniform_muse": {b: muse for b in bands},
        "broad_ge_1pct_deepseek_to_opus": {b: (deepseek if b == "<1%" else opus) for b in bands},
        "broad_ge_3pct_deepseek_to_opus": {
            b: (deepseek if b in ("<1%", "1-3%") else opus) for b in bands
        },
        "broad_ge_10pct_deepseek_to_opus": {b: (opus if b == ">=10%" else deepseek) for b in bands},
        "broad_ge_3pct_muse_to_opus": {b: (muse if b in ("<1%", "1-3%") else opus) for b in bands},
        "broad_ge_3pct_muse_to_deepseek": {
            b: (muse if b in ("<1%", "1-3%") else deepseek) for b in bands
        },
        "reverse_lt_1pct_opus_else_deepseek": {
            b: (opus if b == "<1%" else deepseek) for b in bands
        },
    }


def _breakeven_overhead(by_band: dict[str, dict[str, Any]]) -> float | None:
    """Compute fixed downstream overhead where Opus equals DeepSeek on ``<1%`` units.

    Args:
        by_band: ``by_band`` dictionary from :func:`band_table`.

    Returns:
        Break-even USD per experiment, or ``None`` when rates or costs prevent one.
    """
    opus, deepseek = PRIMARY_PROPOSERS[0], PRIMARY_PROPOSERS[1]
    c_opus, c_ds = by_band["<1%"][opus], by_band["<1%"][deepseek]
    r_opus, r_ds = float(c_opus["rate"]), float(c_ds["rate"])
    p_opus, p_ds = c_opus["mean_proposer_usd"], c_ds["mean_proposer_usd"]
    if r_opus > r_ds and p_opus is not None and p_ds is not None:
        return round((r_ds * p_opus - r_opus * p_ds) / (r_opus - r_ds), 4)
    return None


def routing_costs(rows: Sequence[prs.RecordRow], primary_table: dict[str, Any]) -> dict[str, Any]:
    """Estimate cost per VERIFIED before and after counterfactual routing policies.

    Args:
        rows: Records in the primary window (used for empirical band weights).
        primary_table: Output of :func:`band_table` on the primary window.

    Returns:
        Empirical band weights, per-policy costs across scenarios and break-even overhead.

    Examples:
        >>> tbl = band_table([], PRIMARY_PROPOSERS)
        >>> routing_costs([], tbl)["band_weights"]["<1%"]
        0.0
    """
    valid = [r for r in rows if r.proposer_raw in PRIMARY_PROPOSERS and r.active_share is not None]
    total = len(valid)
    weights = {
        name: (sum(prs.band_name(r.active_share) == name for r in valid) / total if total else 0.0)
        for name, _, _ in prs.BANDS
    }
    by_band = primary_table["by_band"]
    policies = _routing_policies()
    # Weight bands by the primary window's empirical mix to compare policies on one distribution.
    scenarios = {
        label: {
            pol: _policy_eval(weights, by_band, mapping, overhead)
            for pol, mapping in policies.items()
        }
        for label, overhead in DOWNSTREAM_SCENARIOS
    }
    return {
        "band_weights": {k: round(v, 5) for k, v in weights.items()},
        "scenarios": scenarios,
        "breakeven_overhead_under_1pct_opus_vs_deepseek": _breakeven_overhead(by_band),
    }


def format_json(value: Any, indent: int = 0) -> str:
    """Format ``value`` as readable JSON with scalar-only dictionaries on one line.

    Keeping leaf metric dictionaries on one line keeps the committed analysis file
    compact while preserving readable section indentation and clean line diffs.

    Args:
        value: JSON-serializable Python object.
        indent: Current indentation level in spaces.

    Returns:
        Formatted JSON string without a trailing newline.

    Examples:
        >>> format_json({"a": {"x": 1, "y": 2}})
        '{\\n  "a": {"x": 1, "y": 2}\\n}'
    """
    if (
        isinstance(value, dict)
        and value
        and any(isinstance(v, dict | list) for v in value.values())
    ):
        pad = " " * (indent + 2)
        items = [f"{pad}{json.dumps(k)}: {format_json(v, indent + 2)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + (" " * indent) + "}"
    return json.dumps(value)


def analyze(
    wiki_dir: Path = DEFAULT_WIKI_DIR,
    *,
    since: str = DEFAULT_SINCE,
    draws: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the full proposer-routing measurement on stored registry records.

    Args:
        wiki_dir: Path to the wiki directory.
        since: ISO date prefix for the primary analysis window.
        draws: Bootstrap resample count for gap and DiD confidence intervals.
        seed: Random seed for bootstrap resampling.

    Returns:
        Structured report dictionary ready for JSON serialization.

    Examples:
        >>> analyze(Path("nonexistent_wiki_dir_9213"), draws=10)["total_records"]
        0
    """
    all_rows = prs.load_rows(wiki_dir)
    recent = [row for row in all_rows if row.timestamp >= since]
    primary_recent = [row for row in recent if row.proposer_raw in PRIMARY_PROPOSERS]
    primary_table = band_table(recent, PRIMARY_PROPOSERS)
    return {
        "since": since,
        "broad_share": BROAD_SHARE,
        "total_records": len(all_rows),
        "recent_records": len(recent),
        "primary_recent_records": len(primary_recent),
        "primary_window": primary_table,
        "recent_canonical": band_table(recent, CANONICAL_PROPOSERS, use_canonical=True),
        "all_time_canonical": band_table(all_rows, CANONICAL_PROPOSERS, use_canonical=True),
        "gaps": gap_analysis(primary_recent, draws=draws, seed=seed),
        "stratified": stratified_checks(primary_recent),
        "routing_costs": routing_costs(primary_recent, primary_table),
    }


@click.command()
@click.option(
    "--wiki-dir", type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_WIKI_DIR, show_default=True, help="Registry wiki directory.",
)  # fmt: skip
@click.option(
    "--since", default=DEFAULT_SINCE, show_default=True, help="Primary window ISO date prefix."
)
@click.option(
    "--draws", default=2000, show_default=True, type=int, help="Bootstrap resamples for gaps."
)
@click.option(
    "--out", type=click.Path(dir_okay=False, path_type=Path),
    default=None, help="Optional JSON output path. Prints to stdout when omitted.",
)  # fmt: skip
def main(wiki_dir: Path, since: str, draws: int, out: Path | None) -> None:
    """Measure VERIFIED rates and costs by proposer model and active-share band.

    Args:
        wiki_dir: Registry wiki directory containing ``experiments/``.
        since: ISO timestamp prefix for the primary baseline window.
        draws: Unit-clustered bootstrap resamples for gap intervals.
        out: Optional JSON output path.
    """
    payload = format_json(analyze(wiki_dir, since=since, draws=draws)) + "\n"
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        click.echo(f"Wrote {out}")
    else:
        click.echo(payload, nl=False)


if __name__ == "__main__":  # pragma: no cover, CLI entry point
    main()
