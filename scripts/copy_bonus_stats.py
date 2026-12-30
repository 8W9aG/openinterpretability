"""Pure summary statistics, evaluators, and WikiText extraction for #16208."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.capability.definitions import Question, last_word

SEED = 16208
DRAWS = 100
DRAW_SIZE = 20
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
WIKITEXT_LIMIT = 1000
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
    """Compute ``log(exp(a) + exp(b))`` without overflow.

    Args:
        a: First log value.
        b: Second log value.

    Returns:
        Sum in log space.
    """
    hi = max(a, b)
    return hi + math.log1p(math.exp(min(a, b) - hi))


def token_stats(scores: torch.Tensor, prefix: torch.Tensor, target: int) -> TokenStats:
    """Compute exact summary statistics for one target token position.

    Args:
        scores: 1D float32 logit tensor over the vocabulary.
        prefix: 1D integer tensor of prefix token IDs before ``target``.
        target: Target token ID.

    Returns:
        :class:`TokenStats` for evaluating any scalar copy bonus.
    """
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
    """Check whether ``stat`` is the greedy top-1 prediction at ``bonus``.

    Args:
        stat: Precomputed target token statistics.
        bonus: Scalar logit shift applied to distinct prefix tokens.

    Returns:
        True when the target token is top-1 under ``bonus``.
    """
    if bonus == 0.0:
        return stat.base_top
    if not stat.wins_own:
        return False
    return (bonus > stat.margin) if stat.y_in else (bonus < stat.margin)


def eval_greedy(items: Sequence[Sequence[TokenStats]], bonus: float) -> str:
    """Evaluate a greedy benchmark at ``bonus`` from precomputed token statistics.

    Args:
        items: One sequence of :class:`TokenStats` per item.
        bonus: Scalar logit shift applied to distinct prefix tokens.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
    return "".join("1" if all(_token_top(stat, bonus) for stat in item) else "0" for item in items)


def eval_choice(items: Sequence[tuple[Sequence[Sequence[TokenStats]], int]], bonus: float) -> str:
    """Evaluate a multiple-choice benchmark at ``bonus`` from precomputed token statistics.

    Args:
        items: Pairs of ``(option_stats, right_index)``.
        bonus: Scalar logit shift applied to distinct prefix tokens.

    Returns:
        Outcome bitstring with ``1`` for each correct item.
    """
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
    """Compute exact mean token KL divergence from base to bonus-shifted distribution.

    Args:
        p_in_values: Base prefix probability mass at each token position.
        bonus: Scalar logit shift applied to distinct prefix tokens.

    Returns:
        Mean KL divergence in nats.
    """
    if not p_in_values:
        return 0.0
    exp_b = math.exp(bonus)
    return sum(math.log(exp_b * p + (1.0 - p)) - bonus * p for p in p_in_values) / len(p_in_values)


def paired_counts(base_bits: str, new_bits: str) -> dict[str, int]:
    """Count paired gains, losses and net gain between two bitstrings.

    Args:
        base_bits: Baseline ``0``/``1`` outcome string.
        new_bits: Modified ``0``/``1`` outcome string.

    Returns:
        Dictionary of item counts, gains, losses and net gain.
    """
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
    """Filter a bitstring by a boolean mask.

    Args:
        bits: Outcome bitstring.
        mask: Boolean flags of the same length as ``bits``.

    Returns:
        Filtered bitstring keeping positions where ``mask`` is True.
    """
    return "".join(ch for ch, keep_it in zip(bits, mask, strict=True) if keep_it)


def summarize_values(values: Sequence[float]) -> dict[str, float]:
    """Compute order-statistic summary for repeated random draws.

    Args:
        values: Non-empty sequence of numeric values.

    Returns:
        Summary dictionary with min, quantiles, mean and max.
    """
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def q(prob: float) -> float:
        """Compute linearly interpolated quantile.

        Args:
            prob: Quantile level between 0 and 1.

        Returns:
            Interpolated value at ``prob``.
        """
        idx = prob * (n - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)

    return dict(
        n=n, min=ordered[0], p05=q(0.05), p25=q(0.25), median=q(0.50),
        mean=sum(ordered) / n, p75=q(0.75), p95=q(0.95), max=ordered[-1],
    )  # fmt: skip


def extract_wikitext_questions(lines: Sequence[str], limit: int = WIKITEXT_LIMIT) -> list[Question]:
    """Build deterministic fresh last-word questions from WikiText lines.

    Args:
        lines: Raw text lines from the WikiText-2 test split.
        limit: Maximum number of passages to return.

    Returns:
        Up to ``limit`` :class:`Question` items split at the last space.
    """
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
    """Load and SHA-256-verify the pinned WikiText-2 raw test split.

    Args:
        limit: Maximum number of fresh passages to extract.

    Returns:
        List of fresh last-word :class:`Question` items.
    """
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


def evaluate_bonus(
    bonus: float,
    stats_map: dict[str, tuple[str, list, list[bool]]],
    base_bits: dict[str, str],
    kl_probs: Sequence[float],
    include_bits: bool = False,
) -> dict:
    """Evaluate one scalar bonus across all benchmarks, subsets and corpus KL.

    Args:
        bonus: Scalar copy bonus.
        stats_map: Mapping of benchmark name to ``(kind, stats, copyable_flags)``.
        base_bits: Mapping of benchmark name to baseline bitstring.
        kl_probs: Base prefix probability mass values for corpus KL.
        include_bits: Whether to include full outcome bitstrings.

    Returns:
        Result dictionary with KL and per-benchmark paired counts.
    """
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
    """Run repeated random draws of ``draw_size`` proxies and evaluate each fitted bonus.

    Args:
        terms: Per-proxy 1-step bonus terms.
        stats_map: Precomputed benchmark statistics.
        base_bits: Baseline bitstrings.
        kl_probs: Corpus KL prefix probabilities.
        draws: Number of independent random draws.
        draw_size: Number of proxies per draw.
        seed: Starting seed (each draw uses ``seed + i``).

    Returns:
        List of per-draw evaluation dictionaries.
    """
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
    """Aggregate repeated-draw distributions for bonus, KL and every benchmark's net gain.

    Args:
        draw_rows: Output of :func:`run_random_draws`.

    Returns:
        Summary dictionary with quantiles for bonus, KL and each benchmark's counts.
    """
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


def load_pythia_stored_proxies(
    path: Path,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Read stored matched, missed, unmatched and surface proxies for Pythia-70m.

    Args:
        path: Path to ``docs/analyses/lambada-proxies.jsonl``.

    Returns:
        Tuple of ``(matched, missed, unmatched, surface)`` proxy lists.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    proxies = [r for r in rows if r.get("table") == "proxy"]
    missed = [r for r in proxies if r["arm"] == "mechanism"]
    return (
        [r for r in missed if r["matched"]],
        missed,
        [r for r in missed if not r["matched"]],
        [r for r in proxies if r["arm"] == "surface"],
    )


def write_row(file, row: dict) -> None:
    """Append one JSONL record and flush immediately.

    Args:
        file: Open text file handle.
        row: Serializable dictionary to append.
    """
    print(json.dumps(row), file=file, flush=True)
