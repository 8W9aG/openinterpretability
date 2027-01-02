"""Train and evaluate lightweight token-level pointer heads over frozen states (#16465)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import click

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question
from openinterpretability.capability.run import read_items
from openinterpretability.cli import _load_runner
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.scans.evidence import read_corpus
from scripts.copy_bonus_gate_features import _slice_corpus_windows
from scripts.copy_bonus_gate_stats import load_fitted_bonuses
from scripts.copy_bonus_pointer_eval import (
    calibrate_strength_for_kl,
    eval_pointer_choice,
    eval_pointer_greedy,
    eval_pointer_kl,
    pointer_diagnostics,
)
from scripts.copy_bonus_pointer_features import (
    collect_benchmark_pointer_positions,
    collect_corpus_windows_data,
    collect_kl_pointer_positions,
)
from scripts.copy_bonus_pointer_model import (
    ARCH_SPECS,
    CONTROL_SEEDS,
    PRIMARY_SEEDS,
    STRENGTH_GRID,
    PointerHead,
    make_random_init_head,
    train_pointer_head,
)
from scripts.copy_bonus_selective_eval import summarize_benchmark_bits
from scripts.copy_bonus_stats import load_wikitext, summarize_values, write_row

MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")


def _eval_packed(
    kind: str,
    packed: list,
    cp_flags: Sequence[bool],
    base_bits: str,
    strength: float = 1.0,
) -> dict[str, int]:
    """Evaluate one packed benchmark under a pointer head at ``strength``.

    Args:
        kind: Either ``"greedy"`` or ``"choice"``.
        packed: Packed benchmark positions.
        cp_flags: Copyable flags per item.
        base_bits: Baseline bitstring at strength 0.
        strength: Pointer strength multiplier.

    Returns:
        Paired gain/loss counts dictionary.
    """
    bits = (
        eval_pointer_greedy(packed, strength)
        if kind == "greedy"
        else eval_pointer_choice(packed, strength)
    )
    return summarize_benchmark_bits(base_bits, bits, cp_flags)


def run_model_pointer(  # long-function: orchestrates training and evaluation for one model
    model_name: str,
    bonus: float,
    benchmarks: Mapping[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    corpus: Path,
    device: str,
    file,
) -> None:  # pragma: no cover - full model MPS run
    """Train all pointer heads and write evaluation rows for one frozen model.

    Args:
        model_name: Hugging Face model identifier.
        bonus: Base bonus ``b_0`` from #16208.
        benchmarks: Mapping of benchmark name to ``(kind, items)``.
        corpus_texts: Explain corpus documents.
        all_contexts: All benchmark contexts for leakage checking.
        corpus: Explain corpus JSONL path.
        device: Torch device string.
        file: Open output JSONL file handle.
    """
    runner = _load_runner(model_name, device, "float32")
    runner.model.eval()
    tok = runner.tokenizer
    train_win, val_win, dropped = _slice_corpus_windows(tok, corpus_texts, all_contexts)
    click.echo(
        f"[{model_name}] extracting corpus windows (train={len(train_win)}, val={len(val_win)})..."
    )
    train_data = collect_corpus_windows_data(runner, train_win)
    val_data = collect_corpus_windows_data(runner, val_win)
    write_row(
        file,
        {
            "table": "meta",
            "model": model_name,
            "device": device,
            "dtype": "float32",
            "d_model": int(train_data.h_seq.shape[-1]),
            "bonus_b0": bonus,
            "corpus_dropped_docs": dropped,
            "train_windows": len(train_win),
            "val_windows": len(val_win),
            "base_train_nll": train_data.base_nll,
            "base_val_nll": val_data.base_nll,
        },
    )

    heads: dict[str, tuple[PointerHead, int | None]] = {}
    train_meta: dict[str, dict[str, float | int | str]] = {}
    # Train all five architectures on seed 16465, plus two extra seeds for ptr_sentinel_dual.
    for arch_name, key_mode, use_dist, head_mode in ARCH_SPECS:
        seeds = PRIMARY_SEEDS if arch_name == "ptr_sentinel_dual" else (PRIMARY_SEEDS[0],)
        for seed in seeds:
            tag = arch_name if seed == PRIMARY_SEEDS[0] else f"{arch_name}_s{seed}"
            res = train_pointer_head(
                train_data,
                val_data,
                key_mode=key_mode,
                use_dist=use_dist,
                head_mode=head_mode,
                seed=seed,
                device=device,
                init_scale=bonus,
            )
            heads[tag] = (res.head, None)
            train_meta[tag] = {
                "arch": arch_name,
                "key_mode": key_mode,
                "use_dist": use_dist,
                "head_mode": head_mode,
                "seed": seed,
                "best_epoch": res.best_epoch,
                "base_val_nll": res.base_val_nll,
                "best_val_nll": res.best_val_nll,
                "val_nll_delta": res.val_nll_delta,
                "param_count": res.param_count,
                "learned_scale": res.learned_scale,
            }
            write_row(
                file, {"table": "training", "model": model_name, "tag": tag, **train_meta[tag]}
            )
            click.echo(
                f"[{model_name}] trained {tag}: params={res.param_count} "
                f"epoch={res.best_epoch} val_dNLL={res.val_nll_delta:+.5f}"
            )

    primary_head = heads["ptr_sentinel_dual"][0]
    for s_idx, cseed in enumerate(CONTROL_SEEDS):
        heads[f"shuf_{s_idx}"] = (primary_head, cseed)
        heads[f"rand_{s_idx}"] = (make_random_init_head(train_data, cseed), None)

    bench_packed: dict[str, tuple[str, dict[str, list], list[bool]]] = {}
    for bname, (kind, items) in benchmarks.items():
        packed_map, cp_flags = collect_benchmark_pointer_positions(runner, tok, kind, items, heads)
        bench_packed[bname] = (kind, packed_map, cp_flags)
        click.echo(f"[{model_name}] collected {bname} ({len(items)} items)")

    skip = set(diagnosis_part(len(benchmarks["lambada-full"][1])))
    _, full_map, full_cp = bench_packed["lambada-full"]
    bench_packed["lambada-heldout"] = (
        "greedy",
        {k: [p for i, p in enumerate(v) if i not in skip] for k, v in full_map.items()},
        [c for i, c in enumerate(full_cp) if i not in skip],
    )
    first_tag = "ptr_sentinel_dual"
    base_bits = {
        bname: (
            eval_pointer_greedy(pmap[first_tag], 0.0)
            if kind == "greedy"
            else eval_pointer_choice(pmap[first_tag], 0.0)
        )
        for bname, (kind, pmap, _) in bench_packed.items()
    }
    kl_map = collect_kl_pointer_positions(runner, tok, heads, corpus=corpus)

    # Record primary architecture comparison rows.
    for arch_name, _, _, _ in ARCH_SPECS:
        kl_val = eval_pointer_kl(kl_map[arch_name], 1.0)
        for bname in ("lambada-heldout", "wikitext-fresh", "arc-easy"):
            kind, pmap, cp = bench_packed[bname]
            counts = _eval_packed(kind, pmap[arch_name], cp, base_bits[bname], 1.0)
            write_row(
                file,
                {
                    "table": "architecture",
                    "model": model_name,
                    "arch": arch_name,
                    "corpus_kl": kl_val,
                    "val_nll_delta": train_meta[arch_name]["val_nll_delta"],
                    "param_count": train_meta[arch_name]["param_count"],
                    "learned_scale": train_meta[arch_name]["learned_scale"],
                    "benchmark": bname,
                    **counts,
                },
            )
        lam_kind, lam_map, lam_cp = bench_packed["lambada-heldout"]
        wt_kind, wt_map, wt_cp = bench_packed["wikitext-fresh"]
        lam_net = _eval_packed(lam_kind, lam_map[arch_name], lam_cp, base_bits["lambada-heldout"])[
            "net"
        ]
        wt_net = _eval_packed(wt_kind, wt_map[arch_name], wt_cp, base_bits["wikitext-fresh"])["net"]
        click.echo(f"[{model_name}] {arch_name}: KL={kl_val:.4f} LAM={lam_net:+d} WT2={wt_net:+d}")

    # Record 3-seed stability for ptr_sentinel_dual.
    seed_tags = [
        "ptr_sentinel_dual" if s == PRIMARY_SEEDS[0] else f"ptr_sentinel_dual_s{s}"
        for s in PRIMARY_SEEDS
    ]
    for s, tag in zip(PRIMARY_SEEDS, seed_tags, strict=True):
        kl_val = eval_pointer_kl(kl_map[tag], 1.0)
        for bname in ("lambada-heldout", "wikitext-fresh", "arc-easy"):
            kind, pmap, cp = bench_packed[bname]
            counts = _eval_packed(kind, pmap[tag], cp, base_bits[bname], 1.0)
            write_row(
                file,
                {
                    "table": "seed_stability",
                    "model": model_name,
                    "arch": "ptr_sentinel_dual",
                    "seed": s,
                    "corpus_kl": kl_val,
                    "val_nll_delta": train_meta[tag]["val_nll_delta"],
                    "benchmark": bname,
                    **counts,
                },
            )

    # Record sentinel-strength sweep for ptr_sentinel_dual and ptr_logit_dual.
    for arch_name in ("ptr_sentinel_dual", "ptr_logit_dual"):
        for strength in STRENGTH_GRID:
            kl_val = eval_pointer_kl(kl_map[arch_name], strength)
            for bname in ("lambada-heldout", "wikitext-fresh", "arc-easy"):
                kind, pmap, cp = bench_packed[bname]
                counts = _eval_packed(kind, pmap[arch_name], cp, base_bits[bname], strength)
                write_row(
                    file,
                    {
                        "table": "strength_sweep",
                        "model": model_name,
                        "arch": arch_name,
                        "strength": strength,
                        "corpus_kl": kl_val,
                        "benchmark": bname,
                        **counts,
                    },
                )

    # Record 5-seed shuffled-key ablation and KL-matched random-init null.
    target_kl = eval_pointer_kl(kl_map["ptr_sentinel_dual"], 1.0)
    for control_kind in ("shuffled_keys", "random_init_kl_matched"):
        kl_draws = []
        strengths = []
        for s_idx in range(len(CONTROL_SEEDS)):
            tag = f"shuf_{s_idx}" if control_kind == "shuffled_keys" else f"rand_{s_idx}"
            st = (
                1.0
                if control_kind == "shuffled_keys"
                else calibrate_strength_for_kl(kl_map[tag], target_kl)
            )
            strengths.append(st)
            kl_draws.append(eval_pointer_kl(kl_map[tag], st))
        for bname in ("lambada-heldout", "wikitext-fresh", "arc-easy"):
            kind, pmap, cp = bench_packed[bname]
            nets, cp_nets, nc_nets = [], [], []
            for s_idx, st in enumerate(strengths):
                tag = f"shuf_{s_idx}" if control_kind == "shuffled_keys" else f"rand_{s_idx}"
                c = _eval_packed(kind, pmap[tag], cp, base_bits[bname], st)
                nets.append(c["net"])
                cp_nets.append(c["copyable_net"])
                nc_nets.append(c["noncopy_net"])
            write_row(
                file,
                {
                    "table": "ablation_control",
                    "model": model_name,
                    "control": control_kind,
                    "benchmark": bname,
                    "net": summarize_values(nets),
                    "copyable_net": summarize_values(cp_nets),
                    "noncopy_net": summarize_values(nc_nets),
                    "corpus_kl": summarize_values(kl_draws),
                },
            )

    # Record gate and token-selection diagnostics on greedy benchmarks.
    for arch_name, _, _, _ in ARCH_SPECS:
        for bname in ("lambada-heldout", "wikitext-fresh"):
            _, pmap, _ = bench_packed[bname]
            first_positions = [item[0] for item in pmap[arch_name]]
            diag = pointer_diagnostics(first_positions)
            write_row(
                file,
                {
                    "table": "diagnostics",
                    "model": model_name,
                    "arch": arch_name,
                    "benchmark": bname,
                    **diag,
                },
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
    """Run the lightweight token-level pointer-head study (#16465).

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
            run_model_pointer(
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
