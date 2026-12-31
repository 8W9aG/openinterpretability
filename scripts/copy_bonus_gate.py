"""Test context-gated copy bonuses on LAMBADA, fresh WikiText-2 and ARC-Easy (#16258)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import click

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question
from openinterpretability.capability.run import read_items
from openinterpretability.cli import _load_runner
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.scans.evidence import read_corpus
from scripts.copy_bonus_gate_eval import evaluate_gated_benchmarks, run_random_gate_null
from scripts.copy_bonus_gate_features import (  # noqa: F401 - re-exported for tests
    GATE_NAMES,
    _attn_out_weights,
    _extract_feature_dict,
    _forward_with_activations,
    _head_prefix_push,
    _leading_prefix_token,
    _score_with_gates,
    _slice_corpus_windows,
    collect_benchmark_with_gates,
    collect_corpus_split,
    collect_kl_with_gates,
)
from scripts.copy_bonus_gate_stats import (
    THRESHOLD_GRID,
    LogisticGate,
    calibrate_threshold,
    gate_classification_metrics,
    load_fitted_bonuses,
    select_best_c,
)
from scripts.copy_bonus_stats import (
    eval_choice,
    eval_greedy,
    evaluate_bonus,
    load_wikitext,
    write_row,
)

MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")


def _top_head_weights(
    head_gate: LogisticGate, n_heads: int, top_k: int = 8
) -> dict[str, list[dict]]:
    """Extract top positive and negative head weights from the fitted ``head_probe``.

    Args:
        head_gate: Fitted :class:`LogisticGate` on per-head direct logit pushes.
        n_heads: Number of heads per layer.
        top_k: Number of heads to report on each side.

    Returns:
        Dictionary with ``top_positive`` and ``top_negative`` head weight lists.
    """
    entries = [
        {"head": f"L{idx // n_heads}/H{idx % n_heads}", "weight": round(val, 4)}
        for idx, val in enumerate(head_gate.weight.tolist())
    ]
    entries.sort(key=lambda e: e["weight"], reverse=True)
    return {"top_positive": entries[:top_k], "top_negative": list(reversed(entries[-top_k:]))}


def _open_rate(probs, threshold: float) -> float:
    """Compute the fraction of token positions with ``p >= threshold`` in nested lists.

    Args:
        probs: Nested list of probabilities.
        threshold: Hard gate threshold.

    Returns:
        Open rate in ``[0, 1]``.
    """
    flat: list[float] = []

    def _walk(node) -> None:
        """Flatten nested probability lists into ``flat``.

        Args:
            node: Scalar probability or nested sequence of probabilities.
        """
        if isinstance(node, (int, float)):
            flat.append(float(node))
        else:
            for item in node:
                _walk(item)

    _walk(probs)
    return sum(1 for p in flat if p >= threshold) / len(flat) if flat else 0.0


def _fit_all_gates(  # pragma: no cover - full model MPS run
    model_name: str,
    bonus: float,
    n_heads: int,
    x_train: Mapping[str, object],
    y_train,
    x_val: Mapping[str, object],
    y_val,
    val_stats: Sequence,
    file,
) -> tuple[dict[str, LogisticGate], dict[str, float]]:
    """Fit all four context gates on corpus-train and calibrate thresholds on corpus-val.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Fitted missed-set copy bonus from #16208.
        n_heads: Number of attention heads per layer.
        x_train: Training feature matrices by gate name.
        y_train: Training binary labels.
        x_val: Validation feature matrices by gate name.
        y_val: Validation binary labels.
        val_stats: Validation TokenStats list.
        file: Open output JSONL handle.

    Returns:
        Tuple of ``(gates_by_name, calibrated_thresholds_by_name)``.
    """
    val_labels = [int(v) for v in y_val.tolist()]
    gates: dict[str, LogisticGate] = {}
    taus: dict[str, float] = {}
    # Calibrate C and tau* strictly on corpus-val with zero benchmark access.
    for gname in GATE_NAMES:
        gate, val_auroc = select_best_c(x_train[gname], y_train, x_val[gname], y_val)
        val_probs = gate.predict_proba(x_val[gname]).tolist()
        tau_star, val_net = calibrate_threshold(val_stats, val_probs, bonus)
        gates[gname], taus[gname] = gate, tau_star
        row = {
            "table": "gate_fit",
            "model": model_name,
            "gate": gname,
            "n_params": int(gate.weight.shape[0]) + 1,
            "reg_c": gate.reg_c,
            "tau_star": tau_star,
            "val_net_gain": val_net,
            "val_auroc": val_auroc,
            "val_metrics": gate_classification_metrics(val_labels, val_probs, tau_star),
        }
        if gname == "head_probe":
            row["head_weights"] = _top_head_weights(gate, n_heads)
        write_row(file, row)
        click.echo(
            f"[{model_name}] {gname}: C={gate.reg_c} val_AUROC={val_auroc:.4f} "
            f"tau*={tau_star:.2f} val_net={val_net:+d}"
        )
    return gates, taus


def _write_evaluations(  # long-function: writes controls, gates, nulls and sweep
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
    """Write controls, soft/hard gate evaluations, rate-matched nulls and threshold sweeps.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Base scalar copy bonus ``b_0``.
        taus: Corpus-calibrated hard thresholds by gate name.
        stats_map: Precomputed benchmark statistics.
        probs_by_gate: Per-benchmark gate probabilities by gate name.
        base_bits: Baseline outcome bitstrings.
        kl_probs: Corpus KL prefix probability mass values.
        kl_gate_probs: Corpus KL gate probabilities by gate name.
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
    oracle = evaluate_gated_benchmarks(
        stats_map, probs_by_gate["p_in"], base_bits, kl_probs, kl_probs, bonus, "oracle"
    )
    write_row(file, {"table": "control", "model": model_name, "control": "oracle", **oracle})
    # Evaluate soft, calibrated hard + 100-seed random null, and full 21-point threshold sweep.
    for gname in GATE_NAMES:
        for mode, tau in (("soft", 0.5), ("hard", taus[gname])):
            res = evaluate_gated_benchmarks(
                stats_map,
                probs_by_gate[gname],
                base_bits,
                kl_probs,
                kl_gate_probs[gname],
                bonus,
                mode,
                threshold=tau,
            )
            write_row(file, {"table": "gate_eval", "model": model_name, "gate": gname, **res})
        tau_star = taus[gname]
        open_rates = {b: _open_rate(probs_by_gate[gname][b], tau_star) for b in stats_map}
        null_res = run_random_gate_null(
            stats_map,
            base_bits,
            kl_probs,
            open_rates,
            _open_rate(kl_gate_probs[gname], tau_star),
            bonus,
        )
        write_row(
            file,
            {
                "table": "random_null",
                "model": model_name,
                "gate": gname,
                "threshold": tau_star,
                **null_res,
            },
        )
        for tau in THRESHOLD_GRID:
            sw = evaluate_gated_benchmarks(
                stats_map,
                probs_by_gate[gname],
                base_bits,
                kl_probs,
                kl_gate_probs[gname],
                bonus,
                "hard",
                threshold=tau,
            )
            write_row(file, {"table": "sweep", "model": model_name, "gate": gname, **sw})


def run_model_gates(  # long-function: orchestrates corpus fit and benchmarks
    model_name: str,
    bonus: float,
    benchmarks: Mapping[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    corpus: Path,
    device: str,
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Fit all four context gates on corpus text and evaluate them on one model.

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
    # Fit gates strictly on leakage-free corpus splits before touching any benchmark.
    tok = runner.tokenizer
    w_o, n_heads, head_dim = _attn_out_weights(runner)
    w_u = runner.model.get_output_embeddings().weight.detach().float().cpu()
    w_u_mean = w_u.mean(dim=0)
    click.echo(f"[{model_name}] preparing corpus windows (b0={bonus:.4f})...")
    train_win, val_win, dropped = _slice_corpus_windows(tok, corpus_texts, all_contexts)
    x_train, y_train, _ = collect_corpus_split(
        runner, train_win, w_o, w_u, w_u_mean, n_heads, head_dim
    )
    x_val, y_val, val_stats = collect_corpus_split(
        runner, val_win, w_o, w_u, w_u_mean, n_heads, head_dim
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
            "train_positions": int(y_train.shape[0]),
            "val_positions": int(y_val.shape[0]),
            "train_copy_rate": float(y_train.mean().item()),
            "val_copy_rate": float(y_val.mean().item()),
        },
    )
    gates, taus = _fit_all_gates(
        model_name, bonus, n_heads, x_train, y_train, x_val, y_val, val_stats, file
    )
    stats_map: dict[str, tuple[str, list, list[bool]]] = {}
    probs_by_gate: dict[str, dict[str, list]] = {g: {} for g in GATE_NAMES}
    for bname, (kind, items) in benchmarks.items():
        st, cp, gprobs = collect_benchmark_with_gates(
            runner, tok, kind, items, gates, w_o, w_u, w_u_mean, n_heads, head_dim
        )
        stats_map[bname] = (kind, st, cp)
        for g in GATE_NAMES:
            probs_by_gate[g][bname] = gprobs[g]
        click.echo(f"[{model_name}] collected {bname} ({len(items)} items)")
    skip = set(diagnosis_part(len(benchmarks["lambada-full"][1])))
    full_st, full_cp = stats_map["lambada-full"][1], stats_map["lambada-full"][2]
    stats_map["lambada-heldout"] = (
        "greedy",
        [s for i, s in enumerate(full_st) if i not in skip],
        [c for i, c in enumerate(full_cp) if i not in skip],
    )
    for g in GATE_NAMES:
        probs_by_gate[g]["lambada-heldout"] = [
            p for i, p in enumerate(probs_by_gate[g]["lambada-full"]) if i not in skip
        ]
    base_bits = {
        name: eval_greedy(st, 0.0) if kind == "greedy" else eval_choice(st, 0.0)
        for name, (kind, st, _) in stats_map.items()
    }
    kl_probs, kl_gate_probs = collect_kl_with_gates(
        runner, tok, gates, w_o, w_u, w_u_mean, n_heads, head_dim, corpus=corpus
    )
    _write_evaluations(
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
    """Run the context-gated copy-bonus study across three models (#16258).

    Args:
        out: Output JSONL file path.
        device: Torch device string.
        corpus: Explain corpus JSONL path.
        confirm_results: Path to #16208 results for fitted missed-set bonuses.
        model_list: Models to evaluate.
    """
    bonuses = load_fitted_bonuses(confirm_results)
    # Reuse the exact benchmark sets and corpus from #16208 for direct comparison.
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
            run_model_gates(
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
