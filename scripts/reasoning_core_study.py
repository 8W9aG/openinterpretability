"""Functional family tagging and reasoning-core tests on dense language models (#15322).

Run from the repository root:

    uv run python scripts/reasoning_core_study.py all --out papers/reasoning-core/results.jsonl
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
from reasoning_core_ablate import (
    _eval_prompt_battery,
    _fast_mean_ablation,  # noqa: F401
    _load_corpus_texts,
    _load_runner,
    run_ablate,
)
from reasoning_core_helpers import (  # noqa: F401 - re-exported for tests
    CIRCUIT_MODELS,
    FACTUAL_PROMPTS,
    REASONING_PROMPTS,
    SEED,
    STUDIED_MODELS,
    _fit_logistic,
    _predict_logistic,
    _stratified_kfold_indices,
    accumulation_curve,
    compute_layer_weight_stats,
    fisher_exact_pvalue,
    load_coded_verified_neurons,
    mann_whitney_u_pvalue,
    map_functional_family,
    match_by_norm,
    pairwise_jaccard,
    permutation_diff_pvalue,
    roc_auc_score,
)


def run_taxonomy(  # long-function: per-model and pooled weight CV
    wiki_dir: Path, codebook_jsonl: Path
) -> list[dict[str, Any]]:
    """Run Experiment 1: family composition, weight-space stats, and CV separability.

    Args:
        wiki_dir: Path to the ``wiki/`` archive.
        codebook_jsonl: Path to ``codes-v0.1.jsonl``.
    """
    by_model = load_coded_verified_neurons(wiki_dir, codebook_jsonl)
    rows: list[dict[str, Any]] = []
    all_features: list[list[float]] = []
    all_labels: list[int] = []
    all_labels_slot_core: list[int] = []

    for model_name in STUDIED_MODELS:
        units = by_model.get(model_name, [])
        click.echo(f"[taxonomy] {model_name}: {len(units)} coded VERIFIED neuron poles", err=True)
        runner = _load_runner(model_name)
        n_layers = runner.n_layers
        only_idx: dict[int, list[int]] = {}
        for u in units:
            only_idx.setdefault(u["layer"], []).append(u["neuron"])
        wstats = compute_layer_weight_stats(runner, only_indices=only_idx)
        del runner
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        fam_counts = Counter(u["family"] for u in units)
        fam_slot_counts = Counter(u["family_slot_core"] for u in units)
        coarse_counts = Counter(u["coarse"] for u in units)
        third_counts: dict[str, Counter] = {
            "early": Counter(),
            "middle": Counter(),
            "late": Counter(),
        }

        feats_m: list[list[float]] = []
        y_m: list[int] = []
        y_slot_m: list[int] = []
        feat_keys = ("out_norm", "vocab_kurtosis", "vocab_skew", "unembed_span_share", "rel_layer")
        stat_by_fam: dict[str, dict[str, list[float]]] = {
            "encyclopedic": {k: [] for k in feat_keys},
            "reasoning_core": {k: [] for k in feat_keys},
        }

        for u in units:
            la, idx = u["layer"], u["neuron"]
            rel_layer = la / max(1, n_layers - 1)
            third = "early" if rel_layer < 1 / 3 else ("middle" if rel_layer < 2 / 3 else "late")
            third_counts[third][u["family"]] += 1
            ws = wstats[la]
            u_norm = float(ws["out_norm"][idx])
            u_kurt = float(ws["vocab_kurtosis"][idx])
            u_skew = float(ws["vocab_skew"][idx])
            u_span = float(ws["unembed_span_share"][idx])
            if u["family"] in ("encyclopedic", "reasoning_core"):
                stat_by_fam[u["family"]]["out_norm"].append(u_norm)
                stat_by_fam[u["family"]]["vocab_kurtosis"].append(u_kurt)
                stat_by_fam[u["family"]]["vocab_skew"].append(u_skew)
                stat_by_fam[u["family"]]["unembed_span_share"].append(u_span)
                stat_by_fam[u["family"]]["rel_layer"].append(rel_layer)
                vec = [
                    math.log(max(u_norm, 1e-12)),
                    math.log(max(u_kurt, 1e-12)),
                    u_skew,
                    u_span,
                    rel_layer,
                    1.0 if u["pole"] == "positive" else 0.0,
                ]
                feats_m.append(vec)
                y_m.append(1 if u["family"] == "reasoning_core" else 0)
                y_slot_m.append(1 if u["family_slot_core"] == "reasoning_core" else 0)

        x_m = np.asarray(feats_m, dtype=np.float64)
        ym_arr = np.asarray(y_m, dtype=np.int64)
        yslot_arr = np.asarray(y_slot_m, dtype=np.int64)
        all_features.extend(feats_m)
        all_labels.extend(y_m)
        all_labels_slot_core.extend(y_slot_m)

        # 5-fold stratified CV (L2-regularized logistic regression + quadratic interaction model)
        lr_oof = np.zeros(len(ym_arr), dtype=np.float64)
        quad_oof = np.zeros(len(ym_arr), dtype=np.float64)
        lr_slot_oof = np.zeros(len(yslot_arr), dtype=np.float64)
        x_quad = np.hstack([x_m, x_m[:, :5] ** 2])
        for tr, te in _stratified_kfold_indices(ym_arr, n_splits=5, seed=SEED):
            w, mean, std = _fit_logistic(x_m[tr], ym_arr[tr], l2=1.0)
            lr_oof[te] = _predict_logistic(x_m[te], w, mean, std)
            wq, mq, sq = _fit_logistic(x_quad[tr], ym_arr[tr], l2=5.0)
            quad_oof[te] = _predict_logistic(x_quad[te], wq, mq, sq)
        for tr, te in _stratified_kfold_indices(yslot_arr, n_splits=5, seed=SEED):
            w2, m2, s2 = _fit_logistic(x_m[tr], yslot_arr[tr], l2=1.0)
            lr_slot_oof[te] = _predict_logistic(x_m[te], w2, m2, s2)

        lr_auc = float(roc_auc_score(ym_arr, lr_oof))
        quad_auc = float(roc_auc_score(ym_arr, quad_oof))
        lr_slot_auc = float(roc_auc_score(yslot_arr, lr_slot_oof))

        # Permutation null for LR AUC (1000 shuffles of OOF labels)
        rng = np.random.default_rng(SEED)
        ge = 0
        for _ in range(1000):
            perm_y = rng.permutation(ym_arr)
            if roc_auc_score(perm_y, lr_oof) >= lr_auc - 1e-12:
                ge += 1
        lr_p = (ge + 1) / 1001

        feature_summary = {}
        for feat in ("out_norm", "vocab_kurtosis", "vocab_skew", "unembed_span_share", "rel_layer"):
            a = stat_by_fam["encyclopedic"][feat]
            b = stat_by_fam["reasoning_core"][feat]
            p_val = mann_whitney_u_pvalue(a, b)
            feature_summary[feat] = {
                "encyclopedic_median": float(np.median(a)),
                "reasoning_core_median": float(np.median(b)),
                "mwu_p": float(p_val),
            }

        rows.append(
            {
                "experiment": "taxonomy",
                "model": model_name,
                "total_coded_verified": len(units),
                "family_counts": dict(fam_counts),
                "family_slot_core_counts": dict(fam_slot_counts),
                "coarse_counts": dict(coarse_counts),
                "layer_thirds": {k: dict(v) for k, v in third_counts.items()},
                "lr_auc": lr_auc,
                "lr_perm_p": lr_p,
                "quad_auc": quad_auc,
                "lr_slot_core_auc": lr_slot_auc,
                "feature_summary": feature_summary,
            }
        )

    # Pooled CV across all 4 models
    x_all = np.asarray(all_features, dtype=np.float64)
    y_all = np.asarray(all_labels, dtype=np.int64)
    x_all_quad = np.hstack([x_all, x_all[:, :5] ** 2])
    lr_oof = np.zeros(len(y_all))
    quad_oof = np.zeros(len(y_all))
    for tr, te in _stratified_kfold_indices(y_all, n_splits=5, seed=SEED):
        w, mean, std = _fit_logistic(x_all[tr], y_all[tr], l2=1.0)
        lr_oof[te] = _predict_logistic(x_all[te], w, mean, std)
        wq, mq, sq = _fit_logistic(x_all_quad[tr], y_all[tr], l2=5.0)
        quad_oof[te] = _predict_logistic(x_all_quad[te], wq, mq, sq)
    rows.append(
        {
            "experiment": "taxonomy_pooled",
            "n_units": int(len(y_all)),
            "n_encyclopedic": int((y_all == 0).sum()),
            "n_reasoning_core": int((y_all == 1).sum()),
            "lr_auc": float(roc_auc_score(y_all, lr_oof)),
            "quad_auc": float(roc_auc_score(y_all, quad_oof)),
        }
    )
    return rows


def run_circuits(  # long-function: battery attribution and overlap
    wiki_dir: Path, codebook_jsonl: Path, corpus_path: Path
) -> list[dict[str, Any]]:
    """Run Experiment 2: bottom-up circuit-union overlap across reasoning vs. factual batteries.

    Args:
        wiki_dir: Path to the ``wiki/`` archive.
        codebook_jsonl: Path to ``codes-v0.1.jsonl``.
        corpus_path: Path to ``corpus.jsonl`` for mean activations.
    """
    from openinterpretability.explain import HEAD, attribute, unit_means

    by_model = load_coded_verified_neurons(wiki_dir, codebook_jsonl)
    corpus_texts = _load_corpus_texts(corpus_path)
    rows: list[dict[str, Any]] = []

    for model_name in CIRCUIT_MODELS:
        click.echo(f"[circuits] {model_name}", err=True)
        runner = _load_runner(model_name)
        means = unit_means(runner, model_name, corpus_texts, 20_000)

        # Build lookup from (layer, neuron, pole) -> family
        unit_family = {
            (u["layer"], u["neuron"], u["pole"]): u["family"] for u in by_model.get(model_name, [])
        }

        battery_results: dict[str, dict[str, Any]] = {}
        for bname, prompts in (("reasoning", REASONING_PROMPTS), ("factual", FACTUAL_PROMPTS)):
            ev = _eval_prompt_battery(runner, prompts)
            sets_all_20: list[set] = []
            sets_all_50: list[set] = []
            sets_mlp_20: list[set] = []
            sets_mlp_50: list[set] = []
            sets_head_10: list[set] = []
            recruited_verified: Counter = Counter()

            for item in ev["per_prompt"]:
                # Always attribute target_id so every prompt traces the intended answer
                scores, _logit = attribute(runner, item["prompt"], means, item["target_id"], -1)
                ranked_all = sorted(scores.items(), key=lambda kv: abs(kv[1][0]), reverse=True)
                ranked_mlp = [u for u, _ in ranked_all if u[2] != HEAD]
                ranked_head = [u for u, _ in ranked_all if u[2] == HEAD]

                top20_all = {u for u, _ in ranked_all[:20]}
                top50_all = {u for u, _ in ranked_all[:50]}
                sets_all_20.append(top20_all)
                sets_all_50.append(top50_all)
                sets_mlp_20.append(set(ranked_mlp[:20]))
                sets_mlp_50.append(set(ranked_mlp[:50]))
                sets_head_10.append(set(ranked_head[:10]))

                for u in ranked_mlp[:50]:
                    if u in unit_family:
                        recruited_verified[unit_family[u]] += 1

            battery_results[bname] = {
                "accuracy": ev["accuracy"],
                "correct": ev["correct"],
                "n": ev["n"],
                "mean_log_prob": ev["mean_log_prob"],
                "mean_entropy": ev["mean_entropy"],
                "curve_all_20": accumulation_curve(sets_all_20),
                "curve_all_50": accumulation_curve(sets_all_50),
                "curve_mlp_20": accumulation_curve(sets_mlp_20),
                "curve_mlp_50": accumulation_curve(sets_mlp_50),
                "curve_head_10": accumulation_curve(sets_head_10),
                "sets_all_20": sets_all_20,
                "sets_all_50": sets_all_50,
                "sets_mlp_50": sets_mlp_50,
                "sets_head_10": sets_head_10,
                "recruited_verified_top50": dict(recruited_verified),
            }

        del runner
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        # Pairwise Jaccard statistics
        j_r_all50 = pairwise_jaccard(battery_results["reasoning"]["sets_all_50"])
        j_f_all50 = pairwise_jaccard(battery_results["factual"]["sets_all_50"])
        j_x_all50 = pairwise_jaccard(
            battery_results["reasoning"]["sets_all_50"],
            battery_results["factual"]["sets_all_50"],
        )
        j_r_mlp50 = pairwise_jaccard(battery_results["reasoning"]["sets_mlp_50"])
        j_f_mlp50 = pairwise_jaccard(battery_results["factual"]["sets_mlp_50"])
        j_r_head10 = pairwise_jaccard(battery_results["reasoning"]["sets_head_10"])
        j_f_head10 = pairwise_jaccard(battery_results["factual"]["sets_head_10"])

        # Fisher exact test on recruited verified neurons (reasoning_core vs encyclopedic)
        rv_r = battery_results["reasoning"]["recruited_verified_top50"]
        rv_f = battery_results["factual"]["recruited_verified_top50"]
        fisher_p = fisher_exact_pvalue(
            rv_r.get("reasoning_core", 0),
            rv_r.get("encyclopedic", 0),
            rv_f.get("reasoning_core", 0),
            rv_f.get("encyclopedic", 0),
        )

        rows.append(
            {
                "experiment": "circuits",
                "model": model_name,
                "reasoning": {
                    k: v
                    for k, v in battery_results["reasoning"].items()
                    if not k.startswith("sets_")
                },
                "factual": {
                    k: v for k, v in battery_results["factual"].items() if not k.startswith("sets_")
                },
                "jaccard_all50": {
                    "within_reasoning_mean": float(np.mean(j_r_all50)),
                    "within_factual_mean": float(np.mean(j_f_all50)),
                    "cross_battery_mean": float(np.mean(j_x_all50)),
                    "perm_p_reasoning_vs_factual": permutation_diff_pvalue(j_r_all50, j_f_all50),
                },
                "jaccard_mlp50": {
                    "within_reasoning_mean": float(np.mean(j_r_mlp50)),
                    "within_factual_mean": float(np.mean(j_f_mlp50)),
                    "perm_p_reasoning_vs_factual": permutation_diff_pvalue(j_r_mlp50, j_f_mlp50),
                },
                "jaccard_head10": {
                    "within_reasoning_mean": float(np.mean(j_r_head10)),
                    "within_factual_mean": float(np.mean(j_f_head10)),
                    "perm_p_reasoning_vs_factual": permutation_diff_pvalue(j_r_head10, j_f_head10),
                },
                "verified_recruitment_fisher_p": float(fisher_p),
            }
        )
    return rows


@click.command()
@click.argument("stage", type=click.Choice(["taxonomy", "circuits", "ablate", "all"]))
@click.option("--wiki-dir", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option(
    "--codebook",
    type=click.Path(path_type=Path),
    default=Path("docs/codebook/codes-v0.1.jsonl"),
)
@click.option(
    "--corpus",
    type=click.Path(path_type=Path),
    default=Path("/Users/sackfield/dev/openinterpretability/corpus.jsonl"),
)
@click.option(
    "--out",
    type=click.Path(path_type=Path),
    default=Path("papers/reasoning-core/results.jsonl"),
)
def main(stage: str, wiki_dir: Path, codebook: Path, corpus: Path, out: Path) -> None:
    """Run the reasoning-core study and write JSONL rows to OUT.

    Args:
        stage: Study stage to run (``taxonomy``, ``circuits``, ``ablate``, or ``all``).
        wiki_dir: Path to the ``wiki/`` archive.
        codebook: Path to ``codes-v0.1.jsonl``.
        corpus: Path to ``corpus.jsonl``.
        out: Destination JSONL path for recorded results.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    # Reset the output file on full runs; single stages append so experiments can run separately.
    if stage == "all":
        out.write_text("", encoding="utf-8")
    if stage in ("taxonomy", "all"):
        tax_rows = run_taxonomy(wiki_dir, codebook)
        rows.extend(tax_rows)
        with out.open("a", encoding="utf-8") as fh:
            for r in tax_rows:
                fh.write(json.dumps(r) + "\n")
    if stage in ("circuits", "all"):
        circ_rows = run_circuits(wiki_dir, codebook, corpus)
        rows.extend(circ_rows)
        with out.open("a", encoding="utf-8") as fh:
            for r in circ_rows:
                fh.write(json.dumps(r) + "\n")
    if stage in ("ablate", "all"):
        rows.extend(run_ablate(wiki_dir, codebook, corpus, out=out))

    click.echo(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
