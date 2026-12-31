"""Summary statistics and Markdown report rendering for NLA judge scores (#8917)."""

from __future__ import annotations

from statistics import mean, stdev

from openinterpretability.scans.baseline import sign_test

ARMS = ("w_out", "random_dir", "top_token", "random_token")
NULL_PAIRS = (("w_out", "random_dir"), ("top_token", "random_token"))
METRICS = ("detection", "fuzzing")


def summarise_arm(rows: list[dict], arm: str, metric_name: str) -> dict | None:
    """Compute ``n``, ``mean`` and ``std`` for one arm and metric.

    Args:
        rows: Score row dicts.
        arm: Arm name in :data:`ARMS`.
        metric_name: ``"detection"`` or ``"fuzzing"``.

    Returns:
        Summary dict, or None when no scored row exists for the arm.
    """
    vals = [r[metric_name] for r in rows if r["arm"] == arm and r.get(metric_name) is not None]
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean": mean(vals),
        "std": stdev(vals) if len(vals) > 1 else 0.0,
    }


def summarise_pair(rows: list[dict], arm_a: str, arm_b: str, metric_name: str) -> dict | None:
    """Compare ``arm_a`` against ``arm_b`` paired by unit slug.

    Args:
        rows: Score row dicts.
        arm_a: Signal arm name, for example ``"w_out"``.
        arm_b: Null arm name, for example ``"random_dir"``.
        metric_name: ``"detection"`` or ``"fuzzing"``.

    Returns:
        Paired comparison dict with ``sign_test_p``, or None with no paired unit.
    """
    by_a = {r["slug"]: r[metric_name] for r in rows if r["arm"] == arm_a}
    by_b = {r["slug"]: r[metric_name] for r in rows if r["arm"] == arm_b}
    pairs = [
        (by_a[s], by_b[s])
        for s in sorted(set(by_a) & set(by_b))
        if by_a[s] is not None and by_b[s] is not None
    ]
    if not pairs:
        return None
    diffs = [a - b for a, b in pairs]
    return {
        "n": len(pairs),
        "mean_a": mean(a for a, _ in pairs),
        "mean_b": mean(b for _, b in pairs),
        "diff": mean(diffs),
        "wins_a": sum(d > 0 for d in diffs),
        "sign_test_p": sign_test(diffs),
    }


def summarise_vs_agent(
    rows: list[dict], arm: str, metric_name: str, *, same_judge_only: bool = True
) -> dict | None:
    """Compare ``arm`` against each record's agent explanation on the same windows.

    Args:
        rows: Score row dicts.
        arm: Arm name in :data:`ARMS`.
        metric_name: ``"detection"`` or ``"fuzzing"``.
        same_judge_only: Keep only rows whose judge matches the record's judge.

    Returns:
        Paired comparison dict, or None with no matching row.
    """
    agent_key = f"agent_{metric_name}"
    # Pair only on the same judge by default because cross-judge scores are not comparable.
    pairs = [
        (r[metric_name], r[agent_key])
        for r in rows
        if r["arm"] == arm
        and (not same_judge_only or r.get("same_judge"))
        and r.get(metric_name) is not None
        and r.get(agent_key) is not None
    ]
    if not pairs:
        return None
    diffs = [nla - ag for nla, ag in pairs]
    return {
        "n": len(pairs),
        "nla": mean(nla for nla, _ in pairs),
        "agent": mean(ag for _, ag in pairs),
        "diff": mean(diffs),
        "wins_nla": sum(d >= 0 for d in diffs),
        "sign_test_p": sign_test(diffs),
    }


def _fmt_p(p_val: float | None) -> str:
    """Format a p-value, or an em dash when None.

    Args:
        p_val: Exact sign test p-value, or None.
    """
    return "—" if p_val is None else f"{p_val:.3g}"


def _arm_table(rows: list[dict]) -> list[str]:
    """Format the per-arm Markdown summary table lines.

    Args:
        rows: Score row dicts from ``scores.jsonl``.
    """
    out = [
        "## Arm summary",
        "",
        "| Arm | Metric | n | Mean | Std |",
        "| --- | --- | --- | --- | --- |",
    ]
    for arm in ARMS:
        for m in METRICS:
            if s := summarise_arm(rows, arm, m):
                out.append(f"| `{arm}` | {m} | {s['n']} | {s['mean']:.3f} | {s['std']:.3f} |")
    return out


def _pair_table(rows: list[dict]) -> list[str]:
    """Format the signal-vs-null paired Markdown table lines.

    Args:
        rows: Score row dicts from ``scores.jsonl``.
    """
    out = [
        "## Signal vs null (paired by pole)",
        "",
        "| Comparison | Metric | n | Signal | Null | Diff | Signal wins | Sign test p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for a, b in NULL_PAIRS:
        for m in METRICS:
            if p := summarise_pair(rows, a, b, m):
                out.append(
                    f"| `{a}` vs `{b}` | {m} | {p['n']} | {p['mean_a']:.3f} | "
                    f"{p['mean_b']:.3f} | {p['diff']:+.3f} | {p['wins_a']}/{p['n']} | "
                    f"{_fmt_p(p['sign_test_p'])} |"
                )
    return out


def _agent_table(rows: list[dict]) -> list[str]:
    """Format the NLA-vs-agent paired Markdown table lines.

    Args:
        rows: Score row dicts from ``scores.jsonl``.
    """
    out = [
        "## NLA vs agent explanation (same judge)",
        "",
        "| Arm | Metric | n | NLA | Agent | NLA - agent | NLA >= agent | Sign test p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in ("w_out", "top_token"):
        for m in METRICS:
            if ag := summarise_vs_agent(rows, arm, m, same_judge_only=True):
                out.append(
                    f"| `{arm}` | {m} | {ag['n']} | {ag['nla']:.3f} | {ag['agent']:.3f} | "
                    f"{ag['diff']:+.3f} | {ag['wins_nla']}/{ag['n']} | "
                    f"{_fmt_p(ag['sign_test_p'])} |"
                )
    return out


def render_report(rows: list[dict]) -> str:
    """Render Markdown summary tables for NLA detection and fuzzing scores.

    Args:
        rows: Score row dicts from ``scores.jsonl``.

    Returns:
        Markdown text ready to print or save.
    """
    judges = sorted({r["judge_model"] for r in rows if r.get("judge_model")})
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
    intro = (
        f"Rows: {len(rows)}. Judge models: {', '.join(judges) or 'none'}. "
        f"Measured cost: ${total_cost:.4f}."
    )
    parts = [
        "# NLA detection and fuzzing scores",
        "",
        intro,
        "",
        *_arm_table(rows),
        "",
        *_pair_table(rows),
        "",
        *_agent_table(rows),
    ]
    return "\n".join(parts) + "\n"
