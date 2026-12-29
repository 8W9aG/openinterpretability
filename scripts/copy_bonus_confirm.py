"""Confirm the one-parameter copy bonus on fresh passages and multiple models (#16208)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import click
import torch

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question, last_word
from openinterpretability.capability.run import batches, encode, read_items
from openinterpretability.cli import _load_runner
from openinterpretability.cli_explain_helpers import _default_corpus
from openinterpretability.evidence import read_corpus
from openinterpretability.fix.benchmark import proxies as px
from openinterpretability.fix.diagnose import diagnosis_part
from openinterpretability.interference import keep

SEED = 16208
DRAWS = 100
DRAW_SIZE = 20
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
WIKITEXT_LIMIT = 1000
BONUS_GRID = tuple(round(i * 0.1, 2) for i in range(21))
MODELS = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
ALPHA_WORD = re.compile(r"[A-Za-z]{3,}")


@dataclass(frozen=True)
class TokenStats:
    """Exact summary statistics for one target token under a scalar prefix copy bonus."""

    y_in: bool
    wins_own: bool
    margin: float
    base_top: bool
    y_logit: float
    lse_in: float
    lse_out: float


def logaddexp(a: float, b: float) -> float:
    """Stable log(exp(a) + exp(b)) for two finite floats."""
    hi = max(a, b)
    return hi + math.log1p(math.exp(min(a, b) - hi))


def token_stats(scores: torch.Tensor, prefix: torch.Tensor, target: int) -> TokenStats:
    """Compute exact summary statistics for one target token position."""
    mask = torch.zeros(scores.shape[0], dtype=torch.bool, device=scores.device)
    mask[prefix] = True
    y_in = bool(mask[target])
    y_logit = float(scores[target])
    neg_inf = torch.tensor(float("-inf"), device=scores.device, dtype=scores.dtype)
    in_scores = torch.where(mask, scores, neg_inf)
    out_scores = torch.where(~mask, scores, neg_inf)
    # Lowest token ID wins ties in PyTorch argmax, matching greedy scoring.
    base_top = int(scores.argmax()) == target
    wins_own = (int(in_scores.argmax()) if y_in else int(out_scores.argmax())) == target
    margin = (float(out_scores.max()) - y_logit) if y_in else (y_logit - float(in_scores.max()))
    lse_in = float(torch.logsumexp(scores[mask], dim=0))
    lse_out = float(torch.logsumexp(scores[~mask], dim=0))
    return TokenStats(y_in, wins_own, margin, base_top, y_logit, lse_in, lse_out)


def _token_top(stat: TokenStats, bonus: float) -> bool:
    """Whether ``stat`` is the greedy top-1 prediction at ``bonus``."""
    if bonus == 0.0:
        return stat.base_top
    if not stat.wins_own:
        return False
    return (bonus > stat.margin) if stat.y_in else (bonus < stat.margin)


def eval_greedy(items: Sequence[Sequence[TokenStats]], bonus: float) -> str:
    """Evaluate a greedy benchmark at ``bonus`` from precomputed token statistics."""
    return "".join("1" if all(_token_top(stat, bonus) for stat in item) else "0" for item in items)


def eval_choice(items: Sequence[tuple[Sequence[Sequence[TokenStats]], int]], bonus: float) -> str:
    """Evaluate a multiple-choice benchmark at ``bonus`` from precomputed token statistics."""
    bits = []
    for options, right in items:
        scores = [
            sum(
                s.y_logit + (bonus if s.y_in else 0.0) - logaddexp(bonus + s.lse_in, s.lse_out)
                for s in opt
            )
            for opt in options
        ]
        # First option wins a tie, matching capability.run.score_items.
        best = max(range(len(scores)), key=lambda i: scores[i])
        bits.append("1" if best == right else "0")
    return "".join(bits)


def eval_kl(p_in_values: Sequence[float], bonus: float) -> float:
    """Exact mean token KL divergence from base to bonus-shifted distribution."""
    if not p_in_values:
        return 0.0
    exp_b = math.exp(bonus)
    return sum(math.log(exp_b * p + (1.0 - p)) - bonus * p for p in p_in_values) / len(p_in_values)


def paired_counts(base_bits: str, new_bits: str) -> dict[str, int]:
    """Count paired gains, losses and net change between two bitstrings."""
    gains = sum(b == "0" and n == "1" for b, n in zip(base_bits, new_bits, strict=True))
    losses = sum(b == "1" and n == "0" for b, n in zip(base_bits, new_bits, strict=True))
    return dict(
        items=len(base_bits),
        base_right=base_bits.count("1"),
        right=new_bits.count("1"),
        gains=gains,
        losses=losses,
        net=gains - losses,
    )


def subset_bits(bits: str, mask: Sequence[bool]) -> str:
    """Filter a bitstring by a boolean mask."""
    return "".join(ch for ch, keep_it in zip(bits, mask, strict=True) if keep_it)


def summarize_values(values: Sequence[float]) -> dict[str, float]:
    """Compute order-statistic summary for repeated random draws."""
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def q(prob: float) -> float:
        """Linearly interpolated quantile at ``prob``."""
        idx = prob * (n - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)

    return dict(
        n=n, min=ordered[0], p05=q(0.05), p25=q(0.25), median=q(0.50),
        mean=sum(ordered) / n, p75=q(0.75), p95=q(0.95), max=ordered[-1],
    )  # fmt: skip


def extract_wikitext_questions(lines: Sequence[str], limit: int = WIKITEXT_LIMIT) -> list[Question]:
    """Build deterministic fresh last-word questions from WikiText lines."""
    questions: list[Question] = []
    # Slice non-heading paragraphs into 40-80 word passages ending in an alphabetic word.
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("="):
            continue
        words = line.split()
        if len(words) < 40:
            continue
        for start in range(0, len(words) - 39, 80):
            chunk = words[start : start + 80]
            while len(chunk) >= 40 and not ALPHA_WORD.fullmatch(chunk[-1]):
                chunk.pop()
            if len(chunk) >= 40:
                questions.append(last_word({"text": " ".join(chunk)}))
                if len(questions) >= limit:
                    return questions
    return questions


def load_wikitext(limit: int = WIKITEXT_LIMIT) -> list[Question]:  # pragma: no cover - HF download
    """Load and SHA-256-verify the pinned WikiText-2 raw test split."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(WIKITEXT_REPO, WIKITEXT_FILE, repo_type="dataset", revision=WIKITEXT_REV)
    )
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != WIKITEXT_SHA256:
        raise ValueError(f"{WIKITEXT_FILE} has SHA-256 {found}, not {WIKITEXT_SHA256}")
    rows = pq.read_table(path).to_pylist()
    return extract_wikitext_questions([r["text"] for r in rows], limit=limit)


@torch.no_grad()
def collect_benchmark_stats(
    model, tok, kind: str, items: Sequence[Question]
) -> tuple[list, list[bool]]:
    """Run one zero-padding forward pass per benchmark to collect exact TokenStats."""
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
    """Compute base prefix probability mass on two 512-token corpus windows."""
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
    """Compute per-proxy 1-step copy-bonus terms ``mask[y] - p(S)``."""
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
    """Extract missed-copy proxies and surface controls for one model from the corpus."""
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


def evaluate_bonus(
    bonus: float,
    stats_map: dict[str, tuple[str, list, list[bool]]],
    base_bits: dict[str, str],
    kl_probs: Sequence[float],
    include_bits: bool = False,
) -> dict:
    """Evaluate one scalar bonus across all benchmarks, subsets and corpus KL."""
    out: dict = {"bonus": bonus, "kl": eval_kl(kl_probs, bonus), "benchmarks": {}}
    # Evaluate every benchmark and also copyable/non-copyable slices for greedy sets.
    for name, (kind, stats, copyable) in stats_map.items():
        bits = eval_greedy(stats, bonus) if kind == "greedy" else eval_choice(stats, bonus)
        entry = paired_counts(base_bits[name], bits)
        if kind == "greedy" and copyable:
            not_copy = [not c for c in copyable]
            entry["copyable"] = paired_counts(
                subset_bits(base_bits[name], copyable), subset_bits(bits, copyable)
            )
            entry["non_copyable"] = paired_counts(
                subset_bits(base_bits[name], not_copy), subset_bits(bits, not_copy)
            )
        if include_bits:
            entry["bits"] = bits
        out["benchmarks"][name] = entry
    return out


def run_random_draws(
    terms: Sequence[float],
    stats_map: dict[str, tuple[str, list, list[bool]]],
    base_bits: dict[str, str],
    kl_probs: Sequence[float],
    draws: int = DRAWS,
    draw_size: int = DRAW_SIZE,
    seed: int = SEED,
) -> list[dict]:
    """Run repeated random draws of ``draw_size`` proxies and evaluate each fitted bonus."""
    size = min(draw_size, len(terms))
    results = []
    # Each draw uses its own deterministic seed so results are reproducible per draw.
    for i in range(draws):
        chosen = random.Random(seed + i).sample(list(terms), size)
        row = evaluate_bonus(sum(chosen) / len(chosen), stats_map, base_bits, kl_probs)
        row["draw"], row["seed"] = i, seed + i
        results.append(row)
    return results


def summarize_draw_rows(draw_rows: Sequence[dict]) -> dict:
    """Aggregate repeated-draw distributions for bonus, KL and every benchmark's net gain."""
    summary: dict = {
        "bonus": summarize_values([r["bonus"] for r in draw_rows]),
        "kl": summarize_values([r["kl"] for r in draw_rows]),
        "benchmarks": {},
    }
    for bname in draw_rows[0]["benchmarks"]:
        summary["benchmarks"][bname] = {
            metric: summarize_values([r["benchmarks"][bname][metric] for r in draw_rows])
            for metric in ("gains", "losses", "net", "right")
        }
    return summary


def _load_pythia_stored_proxies(
    path: Path,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Read stored matched, missed, unmatched-missed and surface proxies for Pythia-70m."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    proxies = [r for r in rows if r.get("table") == "proxy"]
    missed = [r for r in proxies if r["arm"] == "mechanism"]
    return (
        [r for r in missed if r["matched"]],
        missed,
        [r for r in missed if not r["matched"]],
        [r for r in proxies if r["arm"] == "surface"],
    )


def _write_row(file, row: dict) -> None:
    """Append one JSONL record and flush immediately."""
    print(json.dumps(row), file=file, flush=True)


def _select_proxy_groups(  # pragma: no cover - full model run
    model_name: str,
    model,
    tok,
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    proxies_path: Path,
) -> tuple[dict[str, list[dict]], dict]:
    """Load stored proxies for Pythia-70m or extract fresh proxies for another model."""
    if model_name == "EleutherAI/pythia-70m":
        matched, missed, unmatched, surface = _load_pythia_stored_proxies(proxies_path)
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
    """Write repeated random-draw summaries, draw rows and the bonus grid sweep."""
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
        _write_row(file, row)
        for drow in draw_rows:
            _write_row(file, {"table": "draw", "model": model_name, "pool": pool_name, **drow})
    for bval in BONUS_GRID:
        sweep = evaluate_bonus(bval, stats_map, base_bits, kl_probs)
        _write_row(file, {"table": "sweep", "model": model_name, **sweep})


def run_model_experiment(  # pragma: no cover - full model GPU/MPS run
    model_name: str,
    benchmarks: dict[str, tuple[str, list[Question]]],
    corpus_texts: Sequence[str],
    all_contexts: Sequence[str],
    proxies_path: Path,
    device: str,
    file,
) -> None:
    """Run all confirmation arms, random draws and bonus sweep for one model."""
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
    _write_row(file, {"table": "arm", "model": model_name, "arm": "base", **base_row})
    groups, meta = _select_proxy_groups(
        model_name, model, tok, corpus_texts, all_contexts, proxies_path
    )
    terms_by_group = {name: proxy_step_terms(model, tok, grp) for name, grp in groups.items()}
    meta_row = {"table": "meta", "model": model_name, "device": device, "dtype": "float32", **meta}
    _write_row(file, meta_row)
    for name, terms in terms_by_group.items():
        res = evaluate_bonus(sum(terms) / len(terms), stats_map, base_bits, kl_probs, True)
        arm_row = {"table": "arm", "model": model_name, "arm": name, "n_proxies": len(terms), **res}
        _write_row(file, arm_row)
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
    """Run the copy-bonus confirmation study across fresh passages and multiple models."""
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
