"""Test non-linear, local-scope and jointly tuned copy-bonus gates (#16298)."""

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
from scripts.copy_bonus_benefit_stats import (
    BENEFIT_THRESHOLD_GRID,
    missed_copy_metrics,
    select_best_c_nll,
    shifted_nll_delta,
)
from scripts.copy_bonus_gate_features import _attn_out_weights, _slice_corpus_windows
from scripts.copy_bonus_gate_stats import (
    LogisticGate,
    calibrate_threshold,
    gate_classification_metrics,
    load_fitted_bonuses,
    select_best_c,
)
from scripts.copy_bonus_nonlinear_eval import (
    GATE_CONFIGS,
    GateConfig,
    write_nonlinear_evaluations,
)
from scripts.copy_bonus_nonlinear_features import (
    GatePredictor,
    collect_benchmark_with_nonlinear_gates,
    collect_corpus_split_nonlinear,
    collect_kl_with_nonlinear_gates,
)
from scripts.copy_bonus_nonlinear_stats import (
    SCOPE_FEATURE_NAMES,
    MlpGate,
    calibrate_joint_bonus_threshold,
    select_best_joint_linear_nll,
    select_best_mlp_bce,
    select_best_mlp_nll,
)
from scripts.copy_bonus_stats import (
    TokenStats,
    eval_choice,
    eval_greedy,
    load_wikitext,
    write_row,
)

MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")


def _scope_weight_summary(gate: LogisticGate) -> dict[str, float]:
    """Map fitted standardised weights of a linear ``dist_scope`` gate to names.

    Args:
        gate: Fitted :class:`LogisticGate` with 11 scope features.

    Returns:
        Dictionary of feature name to rounded weight plus ``bias``.
    """
    weights = {
        name: round(val, 4)
        for name, val in zip(SCOPE_FEATURE_NAMES, gate.weight.tolist(), strict=True)
    }
    weights["bias"] = round(gate.bias, 4)
    return weights


def _fit_missed_copy_config(
    is_mlp: bool,
    is_joint: bool,
    bonus: float,
    x_tr: torch.Tensor,
    y_miss_tr: torch.Tensor,
    x_val: torch.Tensor,
    y_miss_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
) -> tuple[GatePredictor, float, float, float, int, float, int]:
    """Fit one missed-copy gate arm and calibrate its threshold and bonus scale.

    Args:
        is_mlp: Whether to fit a two-layer MLP instead of a linear gate.
        is_joint: Whether to jointly select bonus scale and threshold on corpus-val.
        bonus: Fixed missed-set copy bonus ``b_0``.
        x_tr: Training feature matrix.
        y_miss_tr: Training missed-copy labels.
        x_val: Validation feature matrix.
        y_miss_val: Validation missed-copy labels.
        stats_val: Validation :class:`TokenStats`.

    Returns:
        Tuple of ``(gate, effective_bonus, tau_star, sel_metric, n_params, reg_val, val_net)``.
    """
    # Select regularisation on corpus-val AUROC before calibrating hard threshold.
    if is_mlp:
        gate_mlp, sel_metric = select_best_mlp_bce(x_tr, y_miss_tr, x_val, y_miss_val, bonus)
        gate: GatePredictor = gate_mlp
        n_params, reg_val = gate_mlp.n_params, gate_mlp.weight_decay
    else:
        gate_lin, sel_metric = select_best_c(x_tr, y_miss_tr, x_val, y_miss_val)
        gate, n_params, reg_val = gate_lin, int(gate_lin.weight.shape[0]) + 1, gate_lin.reg_c
    val_probs = gate.predict_proba(x_val).tolist()
    if is_joint:
        eff_b, tau_star, val_net = calibrate_joint_bonus_threshold(stats_val, val_probs, bonus)
    else:
        eff_b = bonus
        tau_star, val_net = calibrate_threshold(
            stats_val, val_probs, bonus, grid=BENEFIT_THRESHOLD_GRID
        )
    return gate, eff_b, tau_star, sel_metric, n_params, reg_val, val_net


def _fit_one_config(
    cfg: GateConfig,
    bonus: float,
    x_tr: torch.Tensor,
    y_miss_tr: torch.Tensor,
    stats_tr: Sequence[TokenStats],
    x_val: torch.Tensor,
    y_miss_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
) -> tuple[GatePredictor, float, float, float, int, float, int]:
    """Fit one gate configuration and calibrate its threshold and bonus scale.

    Args:
        cfg: Gate configuration specification.
        bonus: Fixed missed-set copy bonus ``b_0``.
        x_tr: Training feature matrix.
        y_miss_tr: Training missed-copy labels.
        stats_tr: Training :class:`TokenStats`.
        x_val: Validation feature matrix.
        y_miss_val: Validation missed-copy labels.
        stats_val: Validation :class:`TokenStats`.

    Returns:
        Tuple of ``(gate, effective_bonus, tau_star, sel_metric, n_params, reg_val, val_net)``.
    """
    is_mlp = cfg.family.startswith("mlp")
    is_joint = cfg.family.endswith("joint")
    if cfg.objective == "missed_copy":
        return _fit_missed_copy_config(
            is_mlp, is_joint, bonus, x_tr, y_miss_tr, x_val, y_miss_val, stats_val
        )
    # Fit shifted-NLL arm on corpus-train and select regularisation by corpus-val NLL delta.
    if is_mlp:
        gate_mlp, sel_metric = select_best_mlp_nll(
            x_tr, stats_tr, x_val, stats_val, bonus, joint_bonus=is_joint
        )
        gate: GatePredictor = gate_mlp
        eff_b, n_params, reg_val = gate_mlp.bonus, gate_mlp.n_params, gate_mlp.weight_decay
    elif is_joint:
        gate_lin, eff_b, sel_metric = select_best_joint_linear_nll(
            x_tr, stats_tr, x_val, stats_val, bonus
        )
        gate, n_params, reg_val = gate_lin, int(gate_lin.weight.shape[0]) + 2, gate_lin.reg_c
    else:
        gate_lin, sel_metric = select_best_c_nll(x_tr, stats_tr, x_val, stats_val, bonus)
        gate = gate_lin
        eff_b, n_params, reg_val = bonus, int(gate_lin.weight.shape[0]) + 1, gate_lin.reg_c
    val_probs = gate.predict_proba(x_val).tolist()
    tau_star, val_net = calibrate_threshold(
        stats_val, val_probs, eff_b, grid=BENEFIT_THRESHOLD_GRID
    )
    return gate, eff_b, tau_star, sel_metric, n_params, reg_val, val_net


def _fit_all_nonlinear_gates(  # long-function: fits and logs all 18 gate arms
    model_name: str,
    bonus: float,
    x_tr: Mapping[str, torch.Tensor],
    y_miss_tr: torch.Tensor,
    stats_tr: Sequence[TokenStats],
    x_val: Mapping[str, torch.Tensor],
    y_copy_val: torch.Tensor,
    y_miss_val: torch.Tensor,
    stats_val: Sequence[TokenStats],
    file,
) -> tuple[
    dict[str, tuple[str, GatePredictor]], dict[str, float], dict[str, float]
]:  # pragma: no cover - full model MPS run
    """Fit all 18 gate configurations on corpus-train and calibrate on corpus-val.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Fixed missed-set copy bonus ``b_0``.
        x_tr: Training feature matrices by feature set name.
        y_miss_tr: Training missed-copy labels.
        stats_tr: Training :class:`TokenStats`.
        x_val: Validation feature matrices by feature set name.
        y_copy_val: Validation copyability labels.
        y_miss_val: Validation missed-copy labels.
        stats_val: Validation :class:`TokenStats`.
        file: Open output JSONL handle.

    Returns:
        Tuple of ``(gates_map, effective_bonuses, calibrated_thresholds)``.
    """
    val_copy_list = [int(v) for v in y_copy_val.tolist()]
    val_items = [[st] for st in stats_val]
    gates: dict[str, tuple[str, GatePredictor]] = {}
    eff_bonuses: dict[str, float] = {}
    taus: dict[str, float] = {}
    # Calibrate regularisation, bonus scale and hard threshold strictly on corpus-val.
    for cfg in GATE_CONFIGS:
        gate, eff_b, tau_star, sel_metric, n_params, reg_val, val_net = _fit_one_config(
            cfg,
            bonus,
            x_tr[cfg.feature_set],
            y_miss_tr,
            stats_tr,
            x_val[cfg.feature_set],
            y_miss_val,
            stats_val,
        )
        val_probs = gate.predict_proba(x_val[cfg.feature_set]).tolist()
        val_nll = shifted_nll_delta(stats_val, [eff_b * p for p in val_probs])
        gates[cfg.key] = (cfg.feature_set, gate)
        eff_bonuses[cfg.key] = eff_b
        taus[cfg.key] = tau_star
        row = {
            "table": "gate_fit",
            "model": model_name,
            "family": cfg.family,
            "objective": cfg.objective,
            "feature_set": cfg.feature_set,
            "gate": cfg.key,
            "n_params": n_params,
            "reg_val": reg_val,
            "base_bonus": bonus,
            "effective_bonus": eff_b,
            "bonus_ratio": eff_b / bonus if bonus else 0.0,
            "selection_metric": sel_metric,
            "tau_star": tau_star,
            "val_net_gain": val_net,
            "val_soft_nll_delta": val_nll,
            "val_copy_metrics": gate_classification_metrics(val_copy_list, val_probs, tau_star),
            "val_miss_metrics": missed_copy_metrics(val_items, [[p] for p in val_probs], tau_star),
        }
        if isinstance(gate, LogisticGate) and cfg.feature_set == "dist_scope":
            row["scope_weights"] = _scope_weight_summary(gate)
        if isinstance(gate, MlpGate):
            row["hidden_dim"] = int(gate.w1.shape[1])
        write_row(file, row)
        click.echo(
            f"[{model_name}] {cfg.key}: b={eff_b:.4f} ({eff_b / bonus:.2f}x) "
            f"tau*={tau_star:.2f} val_net={val_net:+d} val_dNLL={val_nll:+.5f} "
            f"miss_AUROC={row['val_miss_metrics']['missed_copy_auroc']:.3f}"
        )
    return gates, eff_bonuses, taus


def run_model_nonlinear_gates(  # long-function: orchestrates corpus fit and benchmarks
    model_name: str,
    bonus: float,
    benchmarks: Mapping[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    corpus: Path,
    device: str,
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Fit all 18 gate arms on corpus text and evaluate one model.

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
    tok = runner.tokenizer
    w_o, n_heads, head_dim = _attn_out_weights(runner)
    w_u = runner.model.get_output_embeddings().weight.detach().float().cpu()
    w_u_mean = w_u.mean(dim=0)
    click.echo(f"[{model_name}] preparing corpus windows (b0={bonus:.4f})...")
    train_win, val_win, dropped = _slice_corpus_windows(tok, corpus_texts, all_contexts)
    x_tr, y_copy_tr, y_miss_tr, stats_tr = collect_corpus_split_nonlinear(
        runner, train_win, bonus, w_o, w_u, w_u_mean, n_heads, head_dim
    )
    x_val, y_copy_val, y_miss_val, stats_val = collect_corpus_split_nonlinear(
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
    gates, eff_bonuses, taus = _fit_all_nonlinear_gates(
        model_name, bonus, x_tr, y_miss_tr, stats_tr, x_val, y_copy_val, y_miss_val, stats_val, file
    )
    stats_map: dict[str, tuple[str, list, list[bool]]] = {}
    probs_by_gate: dict[str, dict[str, list]] = {cfg.key: {} for cfg in GATE_CONFIGS}
    # Score all 18 gates in one forward pass per benchmark.
    for bname, (kind, items) in benchmarks.items():
        st, cp, gprobs = collect_benchmark_with_nonlinear_gates(
            runner, tok, kind, items, gates, bonus, w_o, w_u, w_u_mean, n_heads, head_dim
        )
        stats_map[bname] = (kind, st, cp)
        for cfg in GATE_CONFIGS:
            probs_by_gate[cfg.key][bname] = gprobs[cfg.key]
        click.echo(f"[{model_name}] collected {bname} ({len(items)} items)")
    skip = set(diagnosis_part(len(benchmarks["lambada-full"][1])))
    full_st, full_cp = stats_map["lambada-full"][1], stats_map["lambada-full"][2]
    stats_map["lambada-heldout"] = (
        "greedy",
        [s for i, s in enumerate(full_st) if i not in skip],
        [c for i, c in enumerate(full_cp) if i not in skip],
    )
    for cfg in GATE_CONFIGS:
        probs_by_gate[cfg.key]["lambada-heldout"] = [
            p for i, p in enumerate(probs_by_gate[cfg.key]["lambada-full"]) if i not in skip
        ]
    base_bits = {
        name: eval_greedy(st, 0.0) if kind == "greedy" else eval_choice(st, 0.0)
        for name, (kind, st, _) in stats_map.items()
    }
    kl_probs, kl_gate_probs = collect_kl_with_nonlinear_gates(
        runner, tok, gates, bonus, w_o, w_u, w_u_mean, n_heads, head_dim, corpus=corpus
    )
    write_nonlinear_evaluations(
        model_name,
        bonus,
        eff_bonuses,
        taus,
        stats_map,
        probs_by_gate,
        base_bits,
        kl_probs,
        kl_gate_probs,
        file,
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
    """Run the non-linear and jointly tuned copy-bonus gate study (#16298).

    Args:
        out: Output JSONL file path.
        device: Torch device string.
        corpus: Explain corpus JSONL path.
        confirm_results: Path to #16208 results for fitted missed-set bonuses.
        model_list: Models to evaluate.
    """
    bonuses = load_fitted_bonuses(confirm_results)
    # Reuse the exact benchmark splits and corpus from #16208, #16258 and #16284.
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
            run_model_nonlinear_gates(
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
