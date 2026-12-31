"""Confirm the one-parameter copy bonus on fresh passages and multiple models (#16208)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import click
import torch

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question
from openinterpretability.capability.run import batches, encode, read_items
from openinterpretability.cli import _load_runner
from openinterpretability.cli.runs.cli_explain_helpers import _default_corpus
from openinterpretability.fix.benchmark import proxies as px
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.interference import keep
from openinterpretability.scans.evidence import read_corpus
from scripts.copy_bonus_stats import (
    DRAW_SIZE,
    TokenStats,
    eval_choice,
    eval_greedy,
    evaluate_bonus,
    load_pythia_stored_proxies,
    load_wikitext,
    run_random_draws,
    summarize_draw_rows,
    token_stats,
    write_row,
)

BONUS_GRID = tuple(round(i * 0.1, 2) for i in range(21))
MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")


@torch.no_grad()
def collect_benchmark_stats(
    model, tok, kind: str, items: Sequence[Question]
) -> tuple[list, list[bool]]:
    """Run one zero-padding forward pass per benchmark to collect exact TokenStats.

    Args:
        model: Loaded causal language model.
        tok: Matching tokenizer.
        kind: Benchmark type, ``"greedy"`` or ``"choice"``.
        items: Benchmark questions.

    Returns:
        Tuple of ``(item_stats, copyable_flags)``.
    """
    device = next(model.parameters()).device
    texts = [encode(tok, q.context, opt) for q in items for opt in q.options]
    per_text: list[list[TokenStats] | None] = [None] * len(texts)
    # Use capability.run.batches for zero-padding same-length batching.
    for group in batches(texts):
        ids = torch.tensor([texts[i][0] for i in group], device=device)
        longest = max(texts[i][1] for i in group)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=longest + 1).logits
        # Move batch logits to CPU once so per-token indexing avoids MPS dispatch overhead.
        logits_cpu = logits.float().cpu()
        ids_cpu = ids.cpu()
        for row, i in enumerate(group):
            count, seq_len = texts[i][1], ids_cpu.shape[1]
            per_text[i] = [
                token_stats(
                    logits_cpu[row, -count - 1 + off],
                    ids_cpu[row, : seq_len - count + off],
                    int(ids_cpu[row, seq_len - count + off]),
                )
                for off in range(count)
            ]
    if kind == "greedy":
        greedy = [st for st in per_text if st is not None]
        return greedy, [st[0].y_in for st in greedy]
    choice_items, idx = [], 0
    for q in items:
        choice_items.append(([per_text[idx + k] for k in range(len(q.options))], q.right))
        idx += len(q.options)
    return choice_items, []


@torch.no_grad()
def collect_kl_probs(model, tok, device: str) -> list[float]:
    """Compute base prefix probability mass on two 512-token corpus windows.

    Args:
        model: Loaded causal language model.
        tok: Matching tokenizer.
        device: Torch device string.

    Returns:
        List of prefix probability mass values across all positions.
    """
    ids = keep.sample_windows(tok, 1024)[0]
    probs = model(input_ids=ids.to(device), use_cache=False).logits.float().softmax(-1).cpu()
    p_in: list[float] = []
    # Match scripts/copy_bonus.py: at position col, prefix is ids[row, :col+1].
    for row in range(ids.shape[0]):
        seen_mask = torch.zeros(probs.shape[-1], dtype=torch.bool)
        for col in range(ids.shape[1]):
            seen_mask[ids[row, col]] = True
            p_in.append(float(probs[row, col, seen_mask].sum()))
    return p_in


@torch.no_grad()
def proxy_step_terms(model, tok, examples: Sequence[dict]) -> list[float]:
    """Compute per-proxy 1-step copy-bonus terms ``mask[y] - p(S)``.

    Args:
        model: Loaded causal language model.
        tok: Matching tokenizer.
        examples: Proxy rows with ``prompt`` and ``token`` strings.

    Returns:
        List of scalar gradient terms, one per proxy.
    """
    device = next(model.parameters()).device
    terms: list[float] = []
    # Encode prompt and token separately to match copy_sites and scripts/copy_bonus.py.
    for ex in examples:
        prefix_ids = tok.encode(ex["prompt"], add_special_tokens=False)
        target = tok.encode(ex["token"], add_special_tokens=False)[0]
        ids = torch.tensor([prefix_ids], device=device)
        scores = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        mask = torch.zeros(scores.shape[0], dtype=torch.bool)
        mask[torch.tensor(prefix_ids)] = True
        terms.append(float(mask[target].float() - scores.softmax(-1)[mask].sum()))
    return terms


@torch.no_grad()
def extract_model_proxies(
    model, tok, corpus_texts: Sequence[str], contexts: Sequence[str], max_proxies: int = 200
) -> tuple[list[dict], list[dict], int, int]:
    """Extract missed-copy proxies and surface controls for one model from the corpus.

    Args:
        model: Loaded causal language model.
        tok: Matching tokenizer.
        corpus_texts: Explain corpus documents.
        contexts: All benchmark contexts for leakage filtering.
        max_proxies: Maximum number of missed-copy proxies to retain.

    Returns:
        Tuple of ``(missed, surface, total_sites, dropped_by_guard)``.
    """
    sites, dropped = px.gather(
        corpus_texts, lambda text, rng: px.copy_sites(tok, text, rng), contexts
    )
    device = next(model.parameters()).device
    missed, plain = [], []
    # Score each candidate site once to separate missed copies (rank 2-30) from surface sites.
    for passage, token in sites:
        ids = tok.encode(passage, add_special_tokens=False)
        inp = torch.tensor([ids], device=device)
        scores = model(input_ids=inp, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        rank = int((scores > scores[token]).sum()) + 1
        row = {"prompt": passage, "token": tok.decode([token]), "rank": rank}
        plain.append(row)
        if len(missed) < max_proxies and px.is_missed_copy(scores.tolist(), token, ids):
            missed.append(row)
    surface = random.Random(px.SEED).sample(plain, min(len(missed), len(plain)))
    return missed, surface, len(sites), dropped


def _select_proxy_groups(  # pragma: no cover - full model run
    model_name: str,
    model,
    tok,
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    proxies_path: Path,
) -> tuple[dict[str, list[dict]], dict]:
    """Load stored proxies for Pythia-70m or extract fresh proxies for another model.

    Args:
        model_name: Hugging Face model identifier.
        model: Loaded causal language model.
        tok: Matching tokenizer.
        corpus_texts: Explain corpus documents.
        all_contexts: Benchmark contexts for leakage checking.
        proxies_path: Stored Pythia-70m proxy JSONL path.

    Returns:
        Mapping of proxy set names to proxy rows, plus metadata dictionary.
    """
    if model_name == "EleutherAI/pythia-70m":
        matched, missed, unmatched, surface = load_pythia_stored_proxies(proxies_path)
        groups = {"matched": matched, "missed": missed, "unmatched": unmatched, "surface": surface}
        return groups, {"source": str(proxies_path), "missed": len(missed), "matched": len(matched)}
    missed, surface, sites, dropped = extract_model_proxies(model, tok, corpus_texts, all_contexts)
    return {"missed": missed, "surface": surface}, {
        "sites": sites,
        "dropped_by_guard": dropped,
        "missed": len(missed),
    }


def _write_draws_and_sweep(  # pragma: no cover - full model run
    model_name: str,
    terms_by_group: dict[str, list[float]],
    stats_map: dict[str, tuple[str, list, list[bool]]],
    base_bits: dict[str, str],
    kl_probs: Sequence[float],
    file,
) -> None:
    """Write repeated random-draw summaries, draw rows and the bonus grid sweep.

    Args:
        model_name: Hugging Face model identifier.
        terms_by_group: Per-proxy 1-step bonus terms by proxy set name.
        stats_map: Precomputed benchmark statistics.
        base_bits: Baseline outcome bitstrings.
        kl_probs: Corpus KL prefix probability mass values.
        file: Open output JSONL file handle.
    """
    pools = [("random_all", terms_by_group["missed"])]
    if "unmatched" in terms_by_group:
        pools.append(("random_disjoint", terms_by_group["unmatched"]))
    # Record both summary quantiles and raw draw outcomes for downstream plotting.
    for pool_name, pool_terms in pools:
        draw_rows = run_random_draws(pool_terms, stats_map, base_bits, kl_probs)
        summary = summarize_draw_rows(draw_rows)
        row = dict(
            table="draws_summary", model=model_name, pool=pool_name,
            draws=len(draw_rows), draw_size=min(DRAW_SIZE, len(pool_terms)), **summary,
        )  # fmt: skip
        write_row(file, row)
        for drow in draw_rows:
            write_row(file, {"table": "draw", "model": model_name, "pool": pool_name, **drow})
    for bval in BONUS_GRID:
        sweep = evaluate_bonus(bval, stats_map, base_bits, kl_probs)
        write_row(file, {"table": "sweep", "model": model_name, **sweep})


def run_model_experiment(  # pragma: no cover - full model GPU/MPS run
    model_name: str,
    benchmarks: dict[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    proxies_path: Path,
    device: str,
    file,
) -> None:
    """Run all confirmation arms, random draws and bonus sweep for one model.

    Args:
        model_name: Hugging Face model identifier.
        benchmarks: Mapping of benchmark name to ``(kind, items)``.
        corpus_texts: Explain corpus documents.
        all_contexts: Benchmark contexts for leakage checking.
        proxies_path: Stored Pythia-70m proxy JSONL path.
        device: Torch device string.
        file: Open output JSONL file handle.
    """
    runner = _load_runner(model_name, device, "float32")
    model, tok = runner.model.eval(), runner.tokenizer
    click.echo(f"[{model_name}] collecting benchmark stats...")
    # One forward pass per benchmark collects exact summary statistics for all bonus values.
    stats_map: dict[str, tuple[str, list, list[bool]]] = {}
    for name, (kind, items) in benchmarks.items():
        stats_map[name] = (kind, *collect_benchmark_stats(model, tok, kind, items))
        click.echo(f"[{model_name}] collected {name} ({len(items)} items)")
    skip = set(diagnosis_part(len(benchmarks["lambada-full"][1])))
    full_st, full_cp = stats_map["lambada-full"][1], stats_map["lambada-full"][2]
    stats_map["lambada-heldout"] = (
        "greedy",
        [s for i, s in enumerate(full_st) if i not in skip],
        [c for i, c in enumerate(full_cp) if i not in skip],
    )
    base_bits = {
        name: eval_greedy(st, 0.0) if kind == "greedy" else eval_choice(st, 0.0)
        for name, (kind, st, _) in stats_map.items()
    }
    kl_probs = collect_kl_probs(model, tok, device)
    base_row = evaluate_bonus(0.0, stats_map, base_bits, kl_probs, include_bits=True)
    write_row(file, {"table": "arm", "model": model_name, "arm": "base", **base_row})
    groups, meta = _select_proxy_groups(
        model_name, model, tok, corpus_texts, all_contexts, proxies_path
    )
    terms_by_group = {name: proxy_step_terms(model, tok, grp) for name, grp in groups.items()}
    meta_row = {"table": "meta", "model": model_name, "device": device, "dtype": "float32", **meta}
    write_row(file, meta_row)
    for name, terms in terms_by_group.items():
        res = evaluate_bonus(sum(terms) / len(terms), stats_map, base_bits, kl_probs, True)
        arm_row = {"table": "arm", "model": model_name, "arm": name, "n_proxies": len(terms), **res}
        write_row(file, arm_row)
    _write_draws_and_sweep(model_name, terms_by_group, stats_map, base_bits, kl_probs, file)
    click.echo(f"[{model_name}] done.")


@click.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--device", default="mps", show_default=True)
@click.option(
    "--proxies",
    type=click.Path(exists=True, path_type=Path),
    default=Path("docs/analyses/lambada-proxies.jsonl"),
    show_default=True,
)
@click.option("--models", "model_list", multiple=True, default=MODELS, show_default=True)
def main(  # pragma: no cover - CLI entrypoint
    out: Path, device: str, proxies: Path, model_list: tuple[str, ...]
) -> None:
    """Run the copy-bonus confirmation study across fresh passages and multiple models.

    Args:
        out: Output JSONL file path.
        device: Torch device string.
        proxies: Stored Pythia-70m proxy JSONL path.
        model_list: Models to evaluate.
    """
    lambada_all = read_items(LAMBADA)
    benchmarks = {
        "lambada-full": ("greedy", lambada_all),
        "arc-easy": ("choice", read_items(ARC_EASY)),
        "wikitext-fresh": ("greedy", load_wikitext()),
    }
    all_contexts = [q.context for _, items in benchmarks.values() for q in items]
    corpus_texts, _, _, _ = read_corpus(_default_corpus())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        for model_name in model_list:
            run_model_experiment(
                model_name, benchmarks, corpus_texts, all_contexts, proxies, device, file
            )


if __name__ == "__main__":  # pragma: no cover
    main()
