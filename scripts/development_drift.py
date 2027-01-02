"""Analyse why Pythia-70m's poles keep moving after the loss plateaus (issue #16473).

This reads the earlier checkpoint results and the new tail-loss and benchmark measurements.
It adds the official Pythia-70m and OLMo 2 1B learning-rate schedules::

    uv run python scripts/development_drift.py \
        --dir papers/post-plateau-drift --neuron-dir papers/neuron-development
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import click
import numpy as np
from development_drift_base import (  # noqa: F401 - re-exported for tests and callers
    OLMO_STAGE1_STEPS,
    OLMO_STAGE2_LR,
    PYTHIA_PREFIX,
    _median,
    _olmo_prefix,
    _ranks,
    clean,
    correlation_row,
    olmo_lr,
    olmo_lr_sum,
    olmo_stage1_lr,
    olmo_stage2_lr,
    olmo_step,
    pole_key,
    positive,
    pythia_lr,
    pythia_lr_sum,
    rows_of,
    spearman,
    spearman_p,
    sva_index,
)
from development_drift_groups import (  # noqa: F401 - re-exported for tests and callers
    build_step_rows,
    pole_step_by_step,
)


def analyse(  # long-function: walks the step and pole tables for every correlation and summary
    step_rows: list[dict], pole_step: list[dict]
) -> tuple[list[dict], list[dict]]:
    """Correlations and summary rows over the step and pole-step tables.

    Args:
        step_rows: Rows with table ``step``.
        pole_step: Rows with table ``pole_step``.

    Returns:
        ``(correlations, summaries)``.
    """
    by_run_pole: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    by_run_step: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in pole_step:
        by_run_pole[(row["run"], row["slug"])][row["step"]] = row
    for row in step_rows:
        by_run_step[row["run"]][row["step"]] = row
    step_of = {run: sorted(values) for run, values in by_run_step.items()}

    corrs = []
    for run, start, tag in (
        ("pythia-main", 16_000, "post16"),
        ("pythia-main", 32_000, "post32"),
        ("pythia-late", 64_000, "post16"),
    ):
        steps = step_of.get(run, [])
        if not steps:
            continue
        intervals = [(a, b) for a, b in zip(steps, steps[1:], strict=False) if a >= start]
        movement, tail_top, tail_active, tail_own, active = [], [], [], [], []
        per_pole = defaultdict(
            lambda: {
                "movement": [],
                "tail_top": [],
                "tail_active": [],
                "tail_own": [],
                "active": [],
            }
        )
        for slug, series in sorted(by_run_pole.items()):
            if slug[0] != run or not positive(slug[1]):
                continue
            for a, b in intervals:
                ra, rb = series.get(a), series.get(b)
                if ra is None or rb is None or rb.get("movement") is None:
                    continue
                mov = rb["movement"]
                movement.append(mov)
                per_pole[slug]["movement"].append(mov)
                for key, out, dest in (
                    ("tail_loss_final_top", tail_top, "tail_top"),
                    ("tail_loss_final_active", tail_active, "tail_active"),
                    ("tail_loss_own_top", tail_own, "tail_own"),
                ):
                    drop = None if ra.get(key) is None or rb.get(key) is None else ra[key] - rb[key]
                    out.append(drop)
                    if drop is not None:
                        per_pole[slug][dest].append(drop)
                gain = None if ra.get("active_share") is None or rb.get("active_share") is None \
                    else ra["active_share"] - rb["active_share"]  # fmt: skip
                active.append(gain)
                if gain is not None:
                    per_pole[slug]["active"].append(gain)
        for name, labels, _values in (
            ("movement_vs_tail_drop", "tail_loss_final_top", tail_top),
            ("movement_vs_tail_drop_active", "tail_loss_final_active", tail_active),
            ("movement_vs_tail_drop_own", "tail_loss_own_top", tail_own),
            ("movement_vs_active_share_gain", "active_share", active),
        ):
            # The values lists have the same length and order as movement only when every
            # pole has both measures. Rebuild the pairs directly to keep the alignment.
            xs, ys = [], []
            for slug, series in sorted(by_run_pole.items()):
                if slug[0] != run or not positive(slug[1]):
                    continue
                for a, b in intervals:
                    ra, rb = series.get(a), series.get(b)
                    if ra is None or rb is None or rb.get("movement") is None:
                        continue
                    if labels == "active_share":
                        y = (
                            None
                            if ra.get("active_share") is None or rb.get("active_share") is None
                            else ra["active_share"] - rb["active_share"]
                        )
                    else:
                        y = None if ra.get(labels) is None or rb.get(labels) is None \
                            else ra[labels] - rb[labels]  # fmt: skip
                    if y is not None:
                        xs.append(rb["movement"])
                        ys.append(y)
            corrs.append(
                correlation_row(
                    name, f"{run}-{tag}-pooled", xs, ys, "per pole and interval, positive poles"
                )
            )
            key = {"tail_drop": "tail_top", "tail_drop_active": "tail_active",
                   "tail_drop_own": "tail_own", "active_share_gain": "active"}[
                       name.replace("movement_vs_", "")]  # fmt: skip
            pxs, pys = [], []
            for values_ in per_pole.values():
                if values_["movement"] and values_[key]:
                    pxs.append(sum(values_["movement"]))
                    pys.append(sum(values_[key]))
            corrs.append(
                correlation_row(
                    name, f"{run}-{tag}-per-pole", pxs, pys, "pole totals over the intervals"
                )
            )

    # Interval movement and step measures against the learning-rate schedule.
    for run in ("pythia-main", "pythia-late"):
        rows = [by_run_step[run][s] for s in step_of.get(run, []) if s in by_run_step.get(run, {})]
        intervals = [
            r for r in rows if r["prev_step"] is not None and r["movement_median"] is not None
        ]
        for xkey in ("lr_sum_prev", "mean_lr_prev", "prev_step"):
            corrs.append(
                correlation_row(
                    f"movement_vs_{xkey}",
                    f"{run}-all-intervals",
                    [r[xkey] for r in intervals],
                    [r["movement_median"] for r in intervals],
                    "interval median movement over positive poles",
                )
            )
        post = [
            r for r in intervals if r["prev_step"] >= (16_000 if run == "pythia-main" else 64_000)
        ]
        for xkey in ("lr_sum_prev", "mean_lr_prev", "prev_step"):
            corrs.append(
                correlation_row(
                    f"movement_vs_{xkey}",
                    f"{run}-post16",
                    [r[xkey] for r in post],
                    [r["movement_median"] for r in post],
                    "interval median movement over positive poles",
                )
            )
        for ykey in ("failure_rate", "sva_k50", "sva_gap", "sva_accuracy"):
            pairs = [r for r in rows if r.get(ykey) is not None and r["lr_cumulative"] is not None]
            if ykey.startswith("sva_"):
                pairs = [r for r in pairs if r["step"] >= 512]
            if len(pairs) >= 3:
                corrs.append(
                    correlation_row(
                        f"{ykey}_vs_lr_cumulative",
                        f"{run}-valid-steps",
                        [r["lr_cumulative"] for r in pairs],
                        [r[ykey] for r in pairs],
                        "integrated LR from step 0 to the checkpoint",
                    )
                )
                corrs.append(
                    correlation_row(
                        f"{ykey}_vs_step",
                        f"{run}-valid-steps",
                        [r["step"] for r in pairs],
                        [r[ykey] for r in pairs],
                    )
                )
    # Downstream benchmark and SVA changes against interval movement.
    for run in ("pythia-main", "pythia-late"):
        rows = [by_run_step[run][s] for s in step_of.get(run, [])]
        for ykey in ("lambada", "arc_easy", "sva_gap", "sva_accuracy", "sva_k50"):
            xs, ys = [], []
            for prev, here in zip(rows, rows[1:], strict=False):
                start = 16_000 if run == "pythia-main" else 64_000
                if prev["step"] < start or here["movement_median"] is None:
                    continue
                if prev.get(ykey) is None or here.get(ykey) is None:
                    continue
                xs.append(here["movement_median"])
                ys.append(here[ykey] - prev[ykey])
            corrs.append(
                correlation_row(
                    f"movement_vs_{ykey}_gain",
                    f"{run}-intervals",
                    xs,
                    ys,
                    "interval median movement against the change of the score",
                )
            )

    # SVA membership of positive poles.
    main_steps = step_of.get("pythia-main", [])
    final_sva = by_run_step.get("pythia-main", {}).get(max(main_steps) if main_steps else 0, {})
    in_final, ever_in, ever_top = [], [], []
    for row in pole_step:
        if row["run"] != "pythia-main" or not row["positive"]:
            continue
        if row["step"] == max(main_steps) and row["in_k50"]:
            in_final.append(row["slug"])
        if row["in_k50"]:
            ever_in.append(row["slug"])
        if row["top20_rank"] is not None:
            ever_top.append(row["slug"])
    summaries = [
        {"table": "summary", "name": "sva_final_k50_poles", "value": sorted(set(in_final))},
        {"table": "summary", "name": "sva_ever_k50_poles", "value": sorted(set(ever_in))},
        {"table": "summary", "name": "sva_ever_top20_poles", "value": sorted(set(ever_top))},
        {"table": "summary", "name": "sva_final_k50", "value": final_sva.get("sva_k50")},
    ]
    # Summary numbers used by the paper.
    for run in ("pythia-main", "pythia-late", "olmo2"):
        rows = [by_run_step[run][s] for s in step_of.get(run, [])]
        if not rows:
            continue
        first_settled = {"pythia-main": 16_000, "pythia-late": 64_000, "olmo2": 1_907_359}[run]
        start_row = next((r for r in rows if r["step"] >= first_settled), None)
        end_row = rows[-1]
        if start_row is None:
            continue
        summaries += [
            {
                "table": "summary",
                "name": f"{run}_loss_start",
                "value": start_row["loss"],
                "step": start_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_loss_final",
                "value": end_row["loss"],
                "step": end_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_tail_top_median_start",
                "value": start_row["tail_loss_final_top_median"],
                "step": start_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_tail_top_median_final",
                "value": end_row["tail_loss_final_top_median"],
                "step": end_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_failure_rate_start",
                "value": start_row["failure_rate"],
                "step": start_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_failure_rate_final",
                "value": end_row["failure_rate"],
                "step": end_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_tail_gap_start",
                "value": None
                if start_row["tail_loss_final_top_median"] is None or start_row["loss"] is None
                else round(start_row["tail_loss_final_top_median"] - start_row["loss"], 5),
                "step": start_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_tail_gap_final",
                "value": None
                if end_row["tail_loss_final_top_median"] is None or end_row["loss"] is None
                else round(end_row["tail_loss_final_top_median"] - end_row["loss"], 5),
                "step": end_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_active_share_start",
                "value": start_row["active_share_median"],
                "step": start_row["step"],
            },
            {
                "table": "summary",
                "name": f"{run}_active_share_final",
                "value": end_row["active_share_median"],
                "step": end_row["step"],
            },
        ]
        for field in ("sva_k50", "sva_gap", "sva_accuracy", "lambada", "arc_easy"):
            if start_row.get(field) is not None:
                summaries.append(
                    {
                        "table": "summary",
                        "name": f"{run}_{field}_start",
                        "value": start_row[field],
                        "step": start_row["step"],
                    }
                )
            if end_row.get(field) is not None:
                summaries.append(
                    {
                        "table": "summary",
                        "name": f"{run}_{field}_final",
                        "value": end_row[field],
                        "step": end_row["step"],
                    }
                )
    return corrs, summaries


@click.command()
@click.option("--dir", "paper_dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("papers/post-plateau-drift"), show_default=True)  # fmt: skip
@click.option("--neuron-dir", type=click.Path(file_okay=False, path_type=Path),
              default=Path("papers/neuron-development"), show_default=True)  # fmt: skip
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("papers/post-plateau-drift/results.jsonl"),
    show_default=True,
)
def main(paper_dir, neuron_dir, out):  # long-function: one command that merges and writes all rows
    """Write the derived drift rows and correlations.

    Args:
        paper_dir: Folder holding the new results files.
        neuron_dir: Folder holding the neuron-development results.
        out: Output JSONL path.
    """
    tail_rows = rows_of(paper_dir / "results.tail.jsonl")
    benchmark_rows = rows_of(paper_dir / "results.benchmarks.jsonl")
    seeds_path = paper_dir / "results.seeds.jsonl"
    seed_rows = rows_of(seeds_path) if seeds_path.exists() else []

    neuron_files = {
        "pythia-main": neuron_dir / "results.jsonl",
        "pythia-late": neuron_dir / "results.late.jsonl",
        "olmo2": neuron_dir / "results.olmo2.jsonl",
    }
    models = {
        "pythia-main": "EleutherAI/pythia-70m",
        "pythia-late": "EleutherAI/pythia-70m",
        "olmo2": "allenai/OLMo-2-0425-1B",
    }
    sva = sva_index(rows_of(neuron_dir / "results.sva.jsonl"))
    benchmarks: dict[int, dict[str, float]] = defaultdict(dict)
    for row in benchmark_rows:
        benchmarks[int(row["step"])][row["benchmark"]] = float(row["score"])

    step_rows, pole_step = [], []
    for run, path in neuron_files.items():
        pole_rows = rows_of(path)
        steps = sorted({int(r["step"]) for r in pole_rows if r.get("table") == "loss"})
        tail_run = [r for r in tail_rows if r.get("run") == run]
        for row in tail_run:
            if row.get("table") == "loss":
                steps = sorted(set(steps) | {int(row["step"])})
        run_steps, run_poles = build_step_rows(
            run,
            models[run],
            pole_rows,
            tail_run,
            sva if run == "pythia-main" else {},
            benchmarks if run.startswith("pythia") else {},
            steps,
            "olmo" if run == "olmo2" else "pythia",
        )
        step_rows += run_steps
        pole_step += run_poles
    corrs, summaries = analyse(step_rows, pole_step)
    seed_poles = [r for r in seed_rows if r.get("table") == "seed_pole"]
    if seed_poles:
        pearsons = [r["pearson"] for r in seed_poles]
        rotations = [r["rotated"] for r in seed_poles]
        seed_summaries = [r for r in seed_rows if r.get("table") == "seed_summary"]
        same_med = [r["same_index_corr_median"] for r in seed_summaries
                    if r.get("same_index_corr_median") is not None]  # fmt: skip
        summaries += [
            {"table": "summary", "name": "seeds_poles", "value": len(seed_poles)},
            {
                "table": "summary",
                "name": "seeds_above_rotated",
                "value": sum(1 for r in seed_poles if r["above_rotated"]),
            },
            {
                "table": "summary",
                "name": "seeds_same_index",
                "value": sum(1 for r in seed_poles if r["same_index"]),
            },
            {
                "table": "summary",
                "name": "seeds_mutual",
                "value": sum(1 for r in seed_poles if r["mutual"]),
            },
            {
                "table": "summary",
                "name": "seeds_median_pearson",
                "value": round(float(np.median(pearsons)), 4),
            },
            {
                "table": "summary",
                "name": "seeds_median_rotated",
                "value": round(float(np.median(rotations)), 4),
            },
            {
                "table": "summary",
                "name": "seeds_median_same_index_corr",
                "value": round(float(np.median(same_med)), 4),
            },
        ]
    final_circuit = (
        sorted(f"{layer}/N{neuron}" for layer, neuron in sva[max(sva, default=0)]["neurons"])
        if sva
        else []
    )
    summaries.append({"table": "summary", "name": "sva_final_circuit", "value": final_circuit})
    selections = [r for r in tail_rows if r.get("table") == "selection"]
    out_rows = [*selections, *neuron_rows_for(neuron_files), *benchmark_rows, *seed_rows,
                *step_rows, *pole_step, *corrs, *summaries]  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in out_rows), encoding="utf-8")
    click.echo(f"wrote {len(out_rows)} rows -> {out}")


def neuron_rows_for(paths: dict[str, Path]) -> list[dict]:
    """Small metadata rows of the neuron-development results, for provenance.

    Args:
        paths: Results file by run name.

    Returns:
        Selection and loss rows of each file, with the run name added.
    """
    out = []
    for run, path in paths.items():
        for row in rows_of(path):
            if row.get("table") in ("selection", "loss"):
                out.append({**row, "run": run})
    return out


if __name__ == "__main__":
    main()
