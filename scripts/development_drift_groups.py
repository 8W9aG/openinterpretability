"""Per-step and per-pole tables of the drift analysis (issue #16473)."""

from __future__ import annotations

import numpy as np
from development_drift_base import (
    OLMO_STAGE1_STEPS,
    PYTHIA_PREFIX,
    _median,
    _olmo_prefix,
    clean,
    olmo_lr,
    olmo_lr_sum,
    olmo_step,
    pole_key,
    positive,
    pythia_lr,
    pythia_lr_sum,
    stage_max,
)


def build_step_rows(  # long-function: builds the per-step table and interval changes together
    run: str,
    model: str,
    pole_rows: list[dict],
    tail_rows: list[dict],
    sva: dict[int, dict],
    benchmarks: dict[int, dict[str, float]],
    steps: list[int],
    schedule: str,
) -> tuple[list[dict], list[dict]]:
    """The per-step and per-pole-step rows of one run.

    Args:
        run: Run name, such as ``pythia-main``.
        model: Hugging Face model name.
        pole_rows: Rows of the run's neuron-development results file.
        tail_rows: The run's tail-loss rows.
        sva: SVA circuit data by step.
        benchmarks: Benchmark scores by step, keyed by benchmark name.
        steps: Steps in order.
        schedule: ``"pythia"`` or ``"olmo"``.

    Returns:
        ``(step_rows, pole_step_rows)``.
    """
    pole_by = {(r["slug"], int(r["step"])): r for r in pole_rows if r.get("table") == "pole"}
    for row in pole_by.values():
        for field in ("r_final", "r_prev", "specificity", "sensitivity"):
            row[field] = clean(row.get(field))
    tail_by = {(r["slug"], int(r["step"])): r for r in tail_rows if r.get("table") == "tail"}
    loss_by = {int(r["step"]): r.get("loss") for r in pole_rows if r.get("table") == "loss"}
    for r in tail_rows:
        if r.get("table") == "loss":
            loss_by[int(r["step"])] = r.get("loss")
    revisions = {int(r["step"]): r.get("revision", "") for r in pole_rows
                 if r.get("table") == "loss"}  # fmt: skip
    for r in tail_rows:
        if r.get("table") == "loss" and r.get("revision"):
            revisions[int(r["step"])] = r["revision"]

    pole_step = []
    for step in steps:
        for (slug, st), base in sorted(pole_by.items()):
            if st != step:
                continue
            tail = tail_by.get((slug, st), {})
            key = pole_key(slug)
            sva_here = sva.get(step)
            rank_attr = sva_here["top"].get(key) if sva_here else None
            pole_step.append({
                "table": "pole_step",
                "run": run,
                "model": model,
                "slug": slug,
                "step": step,
                "positive": positive(slug),
                "r_final": base.get("r_final"),
                "r_prev": base.get("r_prev"),
                "movement": None if base.get("r_prev") is None
                else round(1.0 - base["r_prev"], 5),
                "holds": base.get("holds"),
                "specificity": base.get("specificity"),
                "sensitivity": base.get("sensitivity"),
                "active_share": tail.get("active_share"),
                "tail_loss_final_top": tail.get("tail_loss_final_top"),
                "tail_loss_final_active": tail.get("tail_loss_final_active"),
                "tail_loss_own_top": tail.get("tail_loss_own_top"),
                "tail_loss_own_active": tail.get("tail_loss_own_active"),
                "max": tail.get("max"),
                "threshold": tail.get("threshold"),
                "tokens": tail.get("tokens"),
                "in_k50": None if sva_here is None else key in sva_here["neurons"],
                "top20_rank": None if sva_here is None or rank_attr is None else rank_attr[0],
                "attribution": None
                if sva_here is None or rank_attr is None
                else round(rank_attr[1], 6),
            })  # fmt: skip

    step_rows = []
    previous = None
    for step in steps:
        here = [r for r in pole_step if r["step"] == step]
        positives = [r for r in here if r["positive"]]
        moves = [r["movement"] for r in positives if r["movement"] is not None]
        fails = [r for r in here if r["holds"] is False]
        if schedule == "pythia":
            lr = pythia_lr(step)
            lr_sum = pythia_lr_sum(previous, step) if previous is not None else None
            lr_cumulative = PYTHIA_PREFIX[step]
        else:
            revision = revisions.get(step, "stage1-step0-tokens0B")
            lr, stage = olmo_lr(revision)
            prev_rev = (
                revisions.get(previous, "stage1-step0-tokens0B")
                if previous is not None
                else revision
            )
            lr_sum = olmo_lr_sum(prev_rev, revision) if previous is not None else None
            lr_cumulative = float(
                _olmo_prefix(stage)[stage_max(olmo_step(revision)[1], _olmo_prefix(stage))]
            )
            if stage == "stage2":
                lr_cumulative += float(_olmo_prefix("stage1")[OLMO_STAGE1_STEPS])
        bench = benchmarks.get(step, {})
        sva_here = sva.get(step)
        tail_vals = [r["tail_loss_final_top"] for r in positives
                     if r["tail_loss_final_top"] is not None]  # fmt: skip
        active_vals = [r["active_share"] for r in positives
                       if r["active_share"] is not None]  # fmt: skip
        row = {
            "table": "step",
            "run": run,
            "model": model,
            "step": step,
            "prev_step": previous,
            "lr": round(lr, 9),
            "lr_sum_prev": None if lr_sum is None else round(lr_sum, 4),
            "mean_lr_prev": None
            if lr_sum is None or previous is None
            else round(lr_sum / (step - previous), 9),
            "lr_cumulative": round(lr_cumulative, 4),
            "movement_median": None if not moves else round(float(np.median(moves)), 5),
            "movement_mean": None if not moves else round(float(np.mean(moves)), 5),
            "failures": len(fails),
            "failure_rate": round(len(fails) / len(here), 5) if here else None,
            "poles": len(here),
            "positives": len(positives),
            "loss": loss_by.get(step),
            "tail_loss_final_top_median": None
            if not tail_vals
            else round(float(np.median(tail_vals)), 5),
            "active_share_median": None
            if not active_vals
            else round(float(np.median(active_vals)), 5),
            "lambada": bench.get("lambada-openai"),
            "arc_easy": bench.get("arc-easy"),
            "sva_k50": None if sva_here is None else sva_here["k50"],
            "sva_accuracy": None if sva_here is None else round(sva_here["accuracy"], 4),
            "sva_gap": None if sva_here is None else round(sva_here["gap"], 4),
            "sva_necessity": None if sva_here is None else round(sva_here["necessity"], 4),
        }
        step_rows.append(row)
        previous = step
    # Interval changes across positive poles: exact medians of per-pole differences.
    steps_ = [r["step"] for r in step_rows]
    for i, row in enumerate(step_rows):
        if i == 0:
            continue
        a, b = steps_[i - 1], row["step"]
        drops_top, drops_active, active_gains = [], [], []
        for slug in {r["slug"] for r in pole_step if r["run"] == run and r["positive"]}:
            ra = pole_step_by_step(pole_step, run, slug, a)
            rb = pole_step_by_step(pole_step, run, slug, b)
            if ra is None or rb is None:
                continue
            if (
                ra.get("tail_loss_final_top") is not None
                and rb.get("tail_loss_final_top") is not None
            ):
                drops_top.append(ra["tail_loss_final_top"] - rb["tail_loss_final_top"])
            if (
                ra.get("tail_loss_final_active") is not None
                and rb.get("tail_loss_final_active") is not None
            ):
                drops_active.append(ra["tail_loss_final_active"] - rb["tail_loss_final_active"])
            if ra.get("active_share") is not None and rb.get("active_share") is not None:
                active_gains.append(ra["active_share"] - rb["active_share"])
        row["tail_top_drop_median"] = _median(drops_top)
        row["tail_top_drop_positive_share"] = (
            round(sum(d > 0 for d in drops_top) / len(drops_top), 4) if drops_top else None
        )
        row["tail_active_drop_median"] = _median(drops_active)
        row["active_share_gain_median"] = _median(active_gains)
        row["active_share_gain_positive_share"] = (
            round(sum(d > 0 for d in active_gains) / len(active_gains), 4) if active_gains else None
        )
        for field in ("lambada", "arc_easy", "sva_gap", "sva_accuracy", "sva_k50"):
            if row.get(field) is not None and step_rows[i - 1].get(field) is not None:
                row[f"{field}_delta"] = round(row[field] - step_rows[i - 1][field], 5)
    return step_rows, pole_step


def pole_step_by_step(rows: list[dict], run: str, slug: str, step: int):
    """One pole's row at one step, or ``None``.

    Args:
        rows: ``pole_step`` rows.
        run: Run name.
        slug: Pole slug.
        step: Training step.

    Returns:
        The row or ``None``.
    """
    for row in rows:
        if row["run"] == run and row["slug"] == slug and row["step"] == step:
            return row
    return None
