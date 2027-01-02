"""Evaluate token-selective and induction-attention copy bonuses (#16413)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import click

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question
from openinterpretability.capability.run import read_items
from openinterpretability.cli import _load_runner
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.scans.evidence import read_corpus
from scripts.copy_bonus_benefit_stats import select_best_c_nll
from scripts.copy_bonus_gate_features import _slice_corpus_windows
from scripts.copy_bonus_gate_stats import load_fitted_bonuses
from scripts.copy_bonus_selective_eval import (
    calibrate_mechanism_scale,
    eval_selective_choice,
    eval_selective_greedy,
    eval_selective_kl,
    eval_selective_oracle,
    selective_nll_delta,
    summarize_benchmark_bits,
)
from scripts.copy_bonus_selective_features import (
    collect_benchmark_selective,
    collect_corpus_split_selective,
    collect_kl_selective,
    discover_induction_heads,
    draw_random_head_sets,
)
from scripts.copy_bonus_selective_stats import (
    MECHANISMS,
    RANDOM_HEAD_DRAWS,
    SCALE_GRID,
    SelectiveKlPosition,
    SelectivePosition,
)
from scripts.copy_bonus_stats import load_wikitext, summarize_values, write_row

MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
GATED_MECHANISMS = (
    "uniform",
    "leading_only",
    "recency_exp_8",
    "recency_exp_16",
    "recency_exp_32",
    "local_window_16",
    "induction_top4_raw",
    "induction_top8_raw",
    "induction_top4_norm",
    "induction_top4_top1",
    "all_attn_raw",
)


def _scale_nested_probs(kind: str, probs: list, bonus: float) -> list:
    """Multiply nested benchmark soft-gate probabilities by ``bonus``.

    Args:
        kind: Either ``"greedy"`` or ``"choice"``.
        probs: Nested probability lists matching ``kind``.
        bonus: Scalar bonus multiplier.

    Returns:
        Nested list of per-position bonuses.
    """
    if kind == "greedy":
        return [[bonus * p for p in item_p] for item_p in probs]
    return [[[bonus * p for p in opt_p] for opt_p in item_p] for item_p in probs]


def _eval_benchmark_mechanism(
    kind: str,
    packed: list,
    copy_flags: Sequence[bool],
    base_bits: str,
    mechanism: str,
    bonuses: list | float,
) -> dict[str, int]:
    """Evaluate one mechanism on one benchmark and return paired counts.

    Args:
        kind: Either ``"greedy"`` or ``"choice"``.
        packed: Packed benchmark items.
        copy_flags: Per-item copyability flags.
        base_bits: Base outcome bitstring at bonus 0.
        mechanism: Mechanism name.
        bonuses: Scalar bonus or nested per-position bonuses.

    Returns:
        Dictionary of overall, copyable, and non-copyable counts.
    """
    bits = (
        eval_selective_greedy(packed, mechanism, bonuses)
        if kind == "greedy"
        else eval_selective_choice(packed, mechanism, bonuses)
    )
    return summarize_benchmark_bits(base_bits, bits, copy_flags)


def write_selective_evaluations(  # long-function: writes all study result tables
    model_name: str,
    bonus: float,
    val_sel: Sequence[SelectivePosition],
    bench_map: Mapping[str, tuple[str, list, list[bool], list]],
    base_bits: Mapping[str, str],
    kl_positions: Sequence[SelectiveKlPosition],
    kl_gate_probs: Sequence[float],
    file,
) -> None:
    """Evaluate all mechanisms, controls, oracles, and gated variants and write rows.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Model's base bonus ``b_0``.
        val_sel: Corpus validation :class:`SelectivePosition` items.
        bench_map: Mapping of benchmark name to ``(kind, packed, copy_flags, gate_probs)``.
        base_bits: Baseline outcome bitstrings per benchmark.
        kl_positions: Corpus KL positions.
        kl_gate_probs: ``dist_scope`` soft-gate probabilities on corpus KL positions.
        file: Open output JSONL file handle.
    """
    # Evaluate the full bonus-scale sweep across all mechanisms and corpus-val NLL.
    for mech in MECHANISMS:
        for scale in SCALE_GRID:
            b = scale * bonus
            val_nll = selective_nll_delta(val_sel, mech, b)
            kl = eval_selective_kl(kl_positions, mech, b)
            for bname, (kind, packed, cp, _) in bench_map.items():
                counts = _eval_benchmark_mechanism(kind, packed, cp, base_bits[bname], mech, b)
                write_row(
                    file,
                    {
                        "table": "mechanism_scale",
                        "model": model_name,
                        "mechanism": mech,
                        "scale": scale,
                        "bonus": b,
                        "benchmark": bname,
                        "val_nll_delta": val_nll,
                        "corpus_kl": kl,
                        **counts,
                    },
                )
        # Select corpus-calibrated scale strictly from corpus-val shifted NLL.
        best_scale, best_nll, val_net = calibrate_mechanism_scale(val_sel, mech, bonus)
        eff_b = best_scale * bonus
        kl_cal = eval_selective_kl(kl_positions, mech, eff_b)
        for bname, (kind, packed, cp, _) in bench_map.items():
            counts = _eval_benchmark_mechanism(kind, packed, cp, base_bits[bname], mech, eff_b)
            write_row(
                file,
                {
                    "table": "corpus_calibrated",
                    "model": model_name,
                    "mechanism": mech,
                    "calibrated_scale": best_scale,
                    "bonus": eff_b,
                    "val_nll_delta": best_nll,
                    "val_net_gain": val_net,
                    "benchmark": bname,
                    "corpus_kl": kl_cal,
                    **counts,
                },
            )
        click.echo(
            f"[{model_name}] {mech}: cal_scale={best_scale:.2f}x val_dNLL={best_nll:+.5f} "
            f"KL={kl_cal:.4f}"
        )

    # Pair the soft dist_scope gate with each mechanism at b_0 and calibrated b*.
    for mech in GATED_MECHANISMS:
        cal_scale, _, _ = calibrate_mechanism_scale(val_sel, mech, bonus)
        for tag, scale in (("fixed_b0", 1.0), ("calibrated", cal_scale)):
            eff_b = scale * bonus
            kl_gated = eval_selective_kl(kl_positions, mech, [eff_b * p for p in kl_gate_probs])
            for bname, (kind, packed, cp, gprobs) in bench_map.items():
                nested_b = _scale_nested_probs(kind, gprobs, eff_b)
                counts = _eval_benchmark_mechanism(
                    kind, packed, cp, base_bits[bname], mech, nested_b
                )
                write_row(
                    file,
                    {
                        "table": "gated_selective",
                        "model": model_name,
                        "mechanism": mech,
                        "scale_mode": tag,
                        "scale": scale,
                        "bonus": eff_b,
                        "benchmark": bname,
                        "corpus_kl": kl_gated,
                        **counts,
                    },
                )

    # Compute the 20-seed random 4-head null on greedy benchmarks and corpus KL.
    for scale in (1.00, 2.00, 4.00):
        b = scale * bonus
        kl_draws = [
            eval_selective_kl(kl_positions, f"rand_head_{s}", b) for s in range(RANDOM_HEAD_DRAWS)
        ]
        for bname in ("lambada-heldout", "wikitext-fresh"):
            kind, packed, cp, _ = bench_map[bname]
            nets, cp_nets, nc_nets = [], [], []
            for s in range(RANDOM_HEAD_DRAWS):
                c = _eval_benchmark_mechanism(
                    kind, packed, cp, base_bits[bname], f"rand_head_{s}", b
                )
                nets.append(c["net"])
                cp_nets.append(c["copyable_net"])
                nc_nets.append(c["noncopy_net"])
            write_row(
                file,
                {
                    "table": "random_head_null",
                    "model": model_name,
                    "scale": scale,
                    "bonus": b,
                    "benchmark": bname,
                    "net": summarize_values(nets),
                    "copyable_net": summarize_values(cp_nets),
                    "noncopy_net": summarize_values(nc_nets),
                    "corpus_kl": summarize_values(kl_draws),
                },
            )

    # Record uniform oracle and single-token target oracle trajectories across scales.
    for oracle_kind in ("uniform", "token"):
        for scale in SCALE_GRID:
            b = scale * bonus
            for bname in ("lambada-heldout", "wikitext-fresh"):
                _, packed, cp, _ = bench_map[bname]
                bits = eval_selective_oracle(packed, b, oracle_kind)
                counts = summarize_benchmark_bits(base_bits[bname], bits, cp)
                write_row(
                    file,
                    {
                        "table": "oracle",
                        "model": model_name,
                        "oracle_kind": oracle_kind,
                        "scale": scale,
                        "bonus": b,
                        "benchmark": bname,
                        **counts,
                    },
                )


def run_model_selective(  # long-function: orchestrates one model end to end
    model_name: str,
    bonus: float,
    benchmarks: Mapping[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    corpus: Path,
    device: str,
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Run all token-selective copy-bonus evaluations for one model.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Fitted scalar copy bonus ``b_0`` from #16208.
        benchmarks: Mapping of benchmark name to ``(kind, items)``.
        corpus_texts: Explain corpus documents.
        all_contexts: All benchmark contexts for leakage checking.
        corpus: Explain corpus JSONL path.
        device: Torch device string.
        file: Open output JSONL file handle.
    """
    runner = _load_runner(model_name, device, "float32", attn_implementation="eager")
    runner.model.eval()
    tok = runner.tokenizer
    cfg = runner.model.config
    n_heads = int(cfg.num_attention_heads)
    # Discover induction heads strictly on corpus-train to prevent benchmark leakage.
    click.echo(f"[{model_name}] discovering induction heads on corpus-train (b0={bonus:.4f})...")
    train_win, val_win, dropped = _slice_corpus_windows(tok, corpus_texts, all_contexts)
    ranked_heads, repeat_positions = discover_induction_heads(runner, train_win)
    ind_top4 = [(int(r["layer"]), int(r["head"])) for r in ranked_heads[:4]]
    ind_top8 = [(int(r["layer"]), int(r["head"])) for r in ranked_heads[:8]]
    random_head_sets = draw_random_head_sets(runner.n_layers, n_heads)
    write_row(
        file,
        {
            "table": "meta",
            "model": model_name,
            "device": device,
            "dtype": "float32",
            "attn_implementation": "eager",
            "bonus": bonus,
            "n_layers": runner.n_layers,
            "n_heads": n_heads,
            "corpus_dropped_docs": dropped,
            "train_windows": len(train_win),
            "val_windows": len(val_win),
            "induction_repeat_positions": repeat_positions,
            "top8_induction_heads": ranked_heads[:8],
            "mean_head_induction_score": sum(r["score"] for r in ranked_heads) / len(ranked_heads),
        },
    )
    click.echo(
        f"[{model_name}] top-4 induction heads: "
        + ", ".join(f"L{r['layer']}H{r['head']}({r['score']:.3f})" for r in ranked_heads[:4])
    )
    x_tr, stats_tr, _ = collect_corpus_split_selective(
        runner, train_win, bonus, ind_top4, ind_top8, collect_selective=False
    )
    x_val, stats_val, val_sel = collect_corpus_split_selective(
        runner, val_win, bonus, ind_top4, ind_top8
    )
    scope_gate, scope_val_nll = select_best_c_nll(x_tr, stats_tr, x_val, stats_val, bonus)
    click.echo(f"[{model_name}] dist_scope shifted_nll gate fitted (val_dNLL={scope_val_nll:+.5f})")

    bench_map: dict[str, tuple[str, list, list[bool], list]] = {}
    for bname, (kind, items) in benchmarks.items():
        r_sets = random_head_sets if kind == "greedy" else None
        packed, cp, gprobs = collect_benchmark_selective(
            runner, tok, kind, items, scope_gate, bonus, ind_top4, ind_top8, r_sets
        )
        bench_map[bname] = (kind, packed, cp, gprobs)
        click.echo(f"[{model_name}] collected {bname} ({len(items)} items)")
    skip = set(diagnosis_part(len(benchmarks["lambada-full"][1])))
    _, full_packed, full_cp, full_gp = bench_map["lambada-full"]
    bench_map["lambada-heldout"] = (
        "greedy",
        [p for i, p in enumerate(full_packed) if i not in skip],
        [c for i, c in enumerate(full_cp) if i not in skip],
        [g for i, g in enumerate(full_gp) if i not in skip],
    )
    base_bits = {
        bname: (
            eval_selective_greedy(packed, "uniform", 0.0)
            if kind == "greedy"
            else eval_selective_choice(packed, "uniform", 0.0)
        )
        for bname, (kind, packed, _, _) in bench_map.items()
    }
    kl_positions, kl_gate_probs = collect_kl_selective(
        runner, tok, scope_gate, bonus, ind_top4, ind_top8, random_head_sets, corpus=corpus
    )
    write_selective_evaluations(
        model_name, bonus, val_sel, bench_map, base_bits, kl_positions, kl_gate_probs, file
    )
    file.flush()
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
    """Run the token-selective copy-bonus study (#16413).

    Args:
        out: Output JSONL file path.
        device: Torch device string.
        corpus: Explain corpus JSONL path.
        confirm_results: Path to #16208 results for fitted missed-set bonuses.
        model_list: Models to evaluate.
    """
    bonuses = load_fitted_bonuses(confirm_results)
    benchmarks = {
        "lambada-full": ("greedy", read_items(LAMBADA)),
        "arc-easy": ("choice", read_items(ARC_EASY)),
        "wikitext-fresh": ("greedy", load_wikitext()),
    }
    # Pass all benchmark contexts so corpus splitting filters any substring overlap.
    all_contexts = [q.context for _, items in benchmarks.values() for q in items]
    corpus_texts, _, _, _ = read_corpus(corpus)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        for model_name in model_list:
            run_model_selective(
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
