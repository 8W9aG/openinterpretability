"""Test benefit-targeted copy-bonus gates on LAMBADA, WikiText-2 and ARC-Easy (#16284)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import click
import torch

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question
from openinterpretability.capability.run import read_items
from openinterpretability.cli import _load_runner
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.scans.evidence import read_corpus
from scripts.copy_bonus_benefit_features import (  # noqa: F401 - re-exported for tests
    _extract_benefit_features,
    _pack_benefit_outputs,
    _score_benefit_gates,
    collect_benchmark_with_benefit_gates,
    collect_corpus_split_benefit,
    collect_kl_with_benefit_gates,
)
from scripts.copy_bonus_benefit_stats import (
    BENEFIT_THRESHOLD_GRID,
    FEATURE_NAMES,
    OBJECTIVE_NAMES,
    eval_mean_matched_constant,
    missed_copy_metrics,
    select_best_c_nll,
    shifted_nll_delta,
)
from scripts.copy_bonus_gate import _open_rate
from scripts.copy_bonus_gate_eval import evaluate_gated_benchmarks, run_random_gate_null
from scripts.copy_bonus_gate_features import _attn_out_weights, _slice_corpus_windows
from scripts.copy_bonus_gate_stats import (
    LogisticGate,
    calibrate_threshold,
    gate_classification_metrics,
    load_fitted_bonuses,
    select_best_c,
)
from scripts.copy_bonus_stats import (
    TokenStats,
    eval_choice,
    eval_greedy,
    evaluate_bonus,
    load_wikitext,
    write_row,
)

MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
DIST_FEATURE_NAMES = ("logit_p_in", "entropy", "top1_prob", "io_margin", "in_flip_band")
ALL_GATE_KEYS = tuple(f"{obj}:{feat}" for obj in OBJECTIVE_NAMES for feat in FEATURE_NAMES)


def _dist_weight_summary(gate: LogisticGate) -> dict[str, float]:
    """Map fitted standardised weights of a ``dist_features`` gate to feature names.

    Args:
        gate: Fitted :class:`LogisticGate` with 5 distribution features.

    Returns:
        Dictionary of feature name to rounded weight plus intercept ``bias``.
    """
    weights = {
        name: round(val, 4)
        for name, val in zip(DIST_FEATURE_NAMES, gate.weight.tolist(), strict=True)
    }
    weights["bias"] = round(gate.bias, 4)
    return weights


def _fit_all_benefit_gates(  # long-function: fits 3 objectives x 4 feature sets
    model_name: str,
    bonus: float,
    x_train: Mapping[str, torch.Tensor],
    y_copy_tr: torch.Tensor,
    y_miss_tr: torch.Tensor,
    stats_tr: Sequence[TokenStats],
    x_val: Mapping[str, torch.Tensor],
    y_copy_val: torch.Tensor,
    y_miss_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
    file,
) -> tuple[dict[str, LogisticGate], dict[str, float]]:  # pragma: no cover - full model MPS run
    """Fit all 12 objective-by-feature gates on corpus-train and calibrate on corpus-val.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Fitted missed-set copy bonus ``b_0``.
        x_train: Training feature matrices by feature set name.
        y_copy_tr: Training copyability labels.
        y_miss_tr: Training missed-copy labels.
        stats_tr: Training :class:`TokenStats`.
        x_val: Validation feature matrices by feature set name.
        y_copy_val: Validation copyability labels.
        y_miss_val: Validation missed-copy labels.
        stats_val: Validation :class:`TokenStats`.
        file: Open output JSONL handle.

    Returns:
        Tuple of ``(gates_by_key, calibrated_thresholds_by_key)``.
    """
    val_copy_list = [int(v) for v in y_copy_val.tolist()]
    val_items = [[st] for st in stats_val]
    gates: dict[str, LogisticGate] = {}
    taus: dict[str, float] = {}
    # Calibrate regularisation and hard threshold strictly on corpus-val without benchmark access.
    for obj in OBJECTIVE_NAMES:
        for feat in FEATURE_NAMES:
            key = f"{obj}:{feat}"
            if obj == "copyability":
                gate, sel_metric = select_best_c(x_train[feat], y_copy_tr, x_val[feat], y_copy_val)
            elif obj == "missed_copy":
                gate, sel_metric = select_best_c(x_train[feat], y_miss_tr, x_val[feat], y_miss_val)
            else:
                gate, sel_metric = select_best_c_nll(
                    x_train[feat], stats_tr, x_val[feat], stats_val, bonus
                )
            val_probs = gate.predict_proba(x_val[feat]).tolist()
            tau_star, val_net = calibrate_threshold(
                stats_val, val_probs, bonus, grid=BENEFIT_THRESHOLD_GRID
            )
            val_nll = shifted_nll_delta(stats_val, [bonus * p for p in val_probs])
            gates[key], taus[key] = gate, tau_star
            row = {
                "table": "gate_fit",
                "model": model_name,
                "objective": obj,
                "feature_set": feat,
                "gate": key,
                "n_params": int(gate.weight.shape[0]) + 1,
                "reg_c": gate.reg_c,
                "selection_metric": sel_metric,
                "tau_star": tau_star,
                "val_net_gain": val_net,
                "val_soft_nll_delta": val_nll,
                "val_copy_metrics": gate_classification_metrics(val_copy_list, val_probs, tau_star),
                "val_miss_metrics": missed_copy_metrics(
                    val_items, [[p] for p in val_probs], tau_star
                ),
            }
            if feat == "dist_features":
                row["dist_weights"] = _dist_weight_summary(gate)
            write_row(file, row)
            click.echo(
                f"[{model_name}] {key}: C={gate.reg_c} tau*={tau_star:.2f} "
                f"val_net={val_net:+d} val_dNLL={val_nll:+.5f} "
                f"miss_AUROC={row['val_miss_metrics']['missed_copy_auroc']:.3f}"
            )
    return gates, taus


def _write_benefit_evaluations(  # long-function: writes controls, gates, nulls and sweeps
    model_name: str,
    bonus: float,
    taus: Mapping[str, float],
    stats_map: Mapping[str, tuple[str, list, list[bool]]],
    probs_by_gate: Mapping[str, Mapping[str, list]],
    base_bits: Mapping[str, str],
    kl_probs: Sequence[float],
    kl_gate_probs: Mapping[str, Sequence[float]],
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Write controls, soft/hard evaluations, constant controls, random nulls and sweeps.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Base scalar copy bonus ``b_0``.
        taus: Corpus-calibrated hard thresholds by gate key.
        stats_map: Precomputed benchmark statistics.
        probs_by_gate: Per-benchmark probabilities by gate key.
        base_bits: Baseline outcome bitstrings.
        kl_probs: Corpus KL prefix probability mass values.
        kl_gate_probs: Corpus KL gate probabilities by gate key.
        file: Open output JSONL handle.
    """
    for ctrl, bval in (("base", 0.0), ("ungated", bonus)):
        write_row(
            file,
            {
                "table": "control",
                "model": model_name,
                "control": ctrl,
                **evaluate_bonus(bval, stats_map, base_bits, kl_probs),
            },
        )
    first_key = ALL_GATE_KEYS[0]
    oracle = evaluate_gated_benchmarks(
        stats_map, probs_by_gate[first_key], base_bits, kl_probs, kl_probs, bonus, "oracle"
    )
    write_row(file, {"table": "control", "model": model_name, "control": "oracle", **oracle})
    # Record soft, calibrated hard, constant, 100-seed random null and 24-point sweep per gate.
    for key in ALL_GATE_KEYS:
        obj, feat = key.split(":", 1)
        tau_star = taus[key]
        for mode, tau in (("soft", 0.5), ("hard", tau_star)):
            res = evaluate_gated_benchmarks(
                stats_map,
                probs_by_gate[key],
                base_bits,
                kl_probs,
                kl_gate_probs[key],
                bonus,
                mode,
                threshold=tau,
            )
            for bname, (kind, st, _) in stats_map.items():
                if kind == "greedy":
                    res["benchmarks"][bname]["missed_copy_metrics"] = missed_copy_metrics(
                        st, probs_by_gate[key][bname], tau
                    )
            write_row(
                file,
                {
                    "table": "gate_eval",
                    "model": model_name,
                    "objective": obj,
                    "feature_set": feat,
                    "gate": key,
                    **res,
                },
            )
        const_res = eval_mean_matched_constant(
            stats_map, probs_by_gate[key], base_bits, kl_probs, kl_gate_probs[key], bonus
        )
        write_row(
            file,
            {
                "table": "constant_control",
                "model": model_name,
                "objective": obj,
                "feature_set": feat,
                "gate": key,
                **const_res,
            },
        )
        open_rates = {b: _open_rate(probs_by_gate[key][b], tau_star) for b in stats_map}
        null_res = run_random_gate_null(
            stats_map,
            base_bits,
            kl_probs,
            open_rates,
            _open_rate(kl_gate_probs[key], tau_star),
            bonus,
        )
        write_row(
            file,
            {
                "table": "random_null",
                "model": model_name,
                "objective": obj,
                "feature_set": feat,
                "gate": key,
                "threshold": tau_star,
                **null_res,
            },
        )
        for tau in BENEFIT_THRESHOLD_GRID:
            sw = evaluate_gated_benchmarks(
                stats_map,
                probs_by_gate[key],
                base_bits,
                kl_probs,
                kl_gate_probs[key],
                bonus,
                "hard",
                threshold=tau,
            )
            write_row(
                file,
                {
                    "table": "sweep",
                    "model": model_name,
                    "objective": obj,
                    "feature_set": feat,
                    "gate": key,
                    **sw,
                },
            )


def run_model_benefit_gates(  # long-function: orchestrates corpus fit and benchmarks
    model_name: str,
    bonus: float,
    benchmarks: Mapping[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    corpus: Path,
    device: str,
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Fit all 12 benefit-targeted and baseline gates on corpus text and evaluate one model.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Fitted missed-set copy bonus from #16208.
        benchmarks: Mapping of benchmark name to ``(kind, items)``.
        corpus_texts: Explain corpus documents.
        all_contexts: All benchmark contexts for leakage checking.
        corpus: Explain corpus JSONL path.
        device: Torch device string.
        file: Open output JSONL handle.
    """
    runner = _load_runner(model_name, device, "float32")
    runner.model.eval()
    # Fit all 12 gates on leakage-free corpus splits before running benchmark forward passes.
    tok = runner.tokenizer
    w_o, n_heads, head_dim = _attn_out_weights(runner)
    w_u = runner.model.get_output_embeddings().weight.detach().float().cpu()
    w_u_mean = w_u.mean(dim=0)
    click.echo(f"[{model_name}] preparing corpus windows (b0={bonus:.4f})...")
    train_win, val_win, dropped = _slice_corpus_windows(tok, corpus_texts, all_contexts)
    x_tr, y_copy_tr, y_miss_tr, stats_tr = collect_corpus_split_benefit(
        runner, train_win, bonus, w_o, w_u, w_u_mean, n_heads, head_dim
    )
    x_val, y_copy_val, y_miss_val, stats_val = collect_corpus_split_benefit(
        runner, val_win, bonus, w_o, w_u, w_u_mean, n_heads, head_dim
    )
    write_row(
        file,
        {
            "table": "meta",
            "model": model_name,
            "device": device,
            "dtype": "float32",
            "bonus": bonus,
            "n_layers": runner.n_layers,
            "n_heads": n_heads,
            "head_dim": head_dim,
            "d_model": int(w_u.shape[1]),
            "corpus_dropped_docs": dropped,
            "train_windows": len(train_win),
            "val_windows": len(val_win),
            "train_positions": int(y_copy_tr.shape[0]),
            "val_positions": int(y_copy_val.shape[0]),
            "train_copy_rate": float(y_copy_tr.mean().item()),
            "val_copy_rate": float(y_copy_val.mean().item()),
            "train_missed_copy_rate": float(y_miss_tr.mean().item()),
            "val_missed_copy_rate": float(y_miss_val.mean().item()),
            "val_ungated_nll_delta": shifted_nll_delta(stats_val, [bonus] * len(stats_val)),
        },
    )
    gates, taus = _fit_all_benefit_gates(
        model_name,
        bonus,
        x_tr,
        y_copy_tr,
        y_miss_tr,
        stats_tr,
        x_val,
        y_copy_val,
        y_miss_val,
        stats_val,
        file,
    )
    stats_map: dict[str, tuple[str, list, list[bool]]] = {}
    probs_by_gate: dict[str, dict[str, list]] = {k: {} for k in ALL_GATE_KEYS}
    for bname, (kind, items) in benchmarks.items():
        st, cp, gprobs = collect_benchmark_with_benefit_gates(
            runner, tok, kind, items, gates, bonus, w_o, w_u, w_u_mean, n_heads, head_dim
        )
        stats_map[bname] = (kind, st, cp)
        for key in ALL_GATE_KEYS:
            probs_by_gate[key][bname] = gprobs[key]
        click.echo(f"[{model_name}] collected {bname} ({len(items)} items)")
    skip = set(diagnosis_part(len(benchmarks["lambada-full"][1])))
    full_st, full_cp = stats_map["lambada-full"][1], stats_map["lambada-full"][2]
    stats_map["lambada-heldout"] = (
        "greedy",
        [s for i, s in enumerate(full_st) if i not in skip],
        [c for i, c in enumerate(full_cp) if i not in skip],
    )
    for key in ALL_GATE_KEYS:
        probs_by_gate[key]["lambada-heldout"] = [
            p for i, p in enumerate(probs_by_gate[key]["lambada-full"]) if i not in skip
        ]
    base_bits = {
        name: eval_greedy(st, 0.0) if kind == "greedy" else eval_choice(st, 0.0)
        for name, (kind, st, _) in stats_map.items()
    }
    kl_probs, kl_gate_probs = collect_kl_with_benefit_gates(
        runner, tok, gates, bonus, w_o, w_u, w_u_mean, n_heads, head_dim, corpus=corpus
    )
    _write_benefit_evaluations(
        model_name, bonus, taus, stats_map, probs_by_gate, base_bits, kl_probs, kl_gate_probs, file
    )
    click.echo(f"[{model_name}] done.")


@click.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="mps", show_default=True)
@click.option(
    "--corpus",
    type=click.Path(exists=True, path_type=Path),
    default=Path("corpus.jsonl"),
    show_default=True,
)
@click.option(
    "--confirm-results",
    type=click.Path(exists=True, path_type=Path),
    default=Path("papers/copy-bonus-confirmation/results.jsonl"),
    show_default=True,
)
@click.option("--models", "model_list", multiple=True, default=MODELS, show_default=True)
def main(  # pragma: no cover - CLI entrypoint
    out: Path,
    device: str,
    corpus: Path,
    confirm_results: Path,
    model_list: tuple[str, ...],
) -> None:
    """Run the benefit-targeted copy-bonus gate study across three models (#16284).

    Args:
        out: Output JSONL file path.
        device: Torch device string.
        corpus: Explain corpus JSONL path.
        confirm_results: Path to #16208 results for fitted missed-set bonuses.
        model_list: Models to evaluate.
    """
    bonuses = load_fitted_bonuses(confirm_results)
    # Reuse the exact benchmark sets and corpus from #16208 and #16258 for direct comparison.
    benchmarks = {
        "lambada-full": ("greedy", read_items(LAMBADA)),
        "arc-easy": ("choice", read_items(ARC_EASY)),
        "wikitext-fresh": ("greedy", load_wikitext()),
    }
    all_contexts = [q.context for _, items in benchmarks.values() for q in items]
    corpus_texts, _, _, _ = read_corpus(corpus)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        for model_name in model_list:
            run_model_benefit_gates(
                model_name,
                bonuses[model_name],
                benchmarks,
                corpus_texts,
                all_contexts,
                corpus,
                device,
                file,
            )


if __name__ == "__main__":  # pragma: no cover
    main()
