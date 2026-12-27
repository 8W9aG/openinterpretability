"""Evaluation-mode fixing: baseline scoring, route grouping, proxies and plateau (#5238).

This module holds the pure data structures and scoring, grouping, classification, cosine
interference and plateau rules for fixing a whole evaluation at once. ``eval_run.py`` runs
the end-to-end pipeline on top of these primitives.
"""

from __future__ import annotations

import json
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.core.stats import wilson
from openinterpretability.fix.family import last_logits, token

SCORERS = ("exact_match", "logprob", "free_decode")
BORDERLINE_MARGIN = 0.5  # |log-prob or logit margin| below which an item is borderline
NULL_QUANTILE = 0.95  # quantile of the random route-overlap null
NULL_DRAWS = 200  # random pairs drawn to calibrate the route-overlap null
DEFAULT_PATIENCE = 2  # rounds with no generalisation gain above delta before stopping
DEFAULT_DELTA = 0.01  # smallest generalisation gain that resets the plateau counter
GENERICITY_RANK = ("exact_text", "template", "fact", "mechanism")


@dataclass(frozen=True)
class ProxyItem:
    """One proxy prompt for a failing evaluation item."""

    prompt: str
    answer: str
    wrong: str = ""
    route: tuple[str, ...] = ()
    kind: str = "failure"


@dataclass(frozen=True)
class EvalItem:
    """One question from a user-supplied evaluation file."""

    item_id: str
    prompt: str
    answer: str
    wrong: str = ""
    route: tuple[str, ...] = ()
    proxies: tuple[ProxyItem, ...] = ()
    direct_answer: bool | None = None
    subject_enriched: bool | None = None
    answer_in_logit_lens: bool | None = None
    traffic: float = 0.0


@dataclass(frozen=True)
class ItemScore:
    """Baseline or post-fix score of one evaluation item."""

    item_id: str
    right: bool
    borderline: bool
    margin: float
    predicted: str


@dataclass(frozen=True)
class EvalFamily:
    """One failure family grouped by route overlap, with its validated proxies."""

    family_id: str
    items: tuple[EvalItem, ...]
    fit_proxies: tuple[ProxyItem, ...]
    heldout_proxies: tuple[ProxyItem, ...]
    hard_negatives: tuple[ProxyItem, ...]
    route: tuple[str, ...]
    kind: str
    singleton: bool
    overfit: bool
    traffic: float


def _parse_item(row: dict, index: int) -> EvalItem:
    """Parse one JSONL item row into an :class:`EvalItem`.

    Args:
        row: Decoded JSON object for one item.
        index: Zero-based line index used as fallback item id.
    """
    proxies = tuple(
        ProxyItem(str(p["prompt"]), str(p["answer"]), str(p.get("wrong", "")),
                  tuple(str(u) for u in p.get("route", ())), str(p.get("kind", "failure")))
        for p in row.get("proxies", ())
    )  # fmt: skip
    # Preserve diagnostic flags and traffic so downstream grouping needs no reload.
    return EvalItem(
        str(row.get("id", f"item-{index}")), str(row["prompt"]), str(row["answer"]),
        str(row.get("wrong", "")), tuple(str(u) for u in row.get("route", ())), proxies,
        row.get("direct_answer"), row.get("subject_enriched"), row.get("answer_in_logit_lens"),
        float(row.get("traffic", 0.0)),
    )  # fmt: skip


def load_evaluation(path: Path) -> tuple[list[EvalItem], str]:
    """Read an evaluation JSONL file and return its items and default scorer.

    Args:
        path: Path to the JSONL evaluation file.

    Returns:
        ``(items, scorer)``.

    Raises:
        ValueError: When the scorer is unknown or no items are present.
    """
    scorer = "exact_match"
    items: list[EvalItem] = []
    for index, raw in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("table") == "metadata":
            scorer = str(row.get("scorer", scorer))
        else:
            items.append(_parse_item(row, index))
    if scorer not in SCORERS:
        raise ValueError(f"unknown scorer {scorer!r}; expected one of {SCORERS}")
    if not items:
        raise ValueError(f"evaluation file {path} has no items")
    return items, scorer


def _best_other_margin(logp: torch.Tensor, ans_id: int) -> float:
    """Log-probability margin of ``ans_id`` against the strongest competing token.

    Args:
        logp: Log-probabilities over the vocabulary.
        ans_id: Target answer token id.
    """
    masked = logp.clone()
    masked[ans_id] = float("-inf")
    return float(logp[ans_id] - masked.max())


def _free_decode(model, tokenizer, item: EvalItem) -> tuple[str, bool]:
    """Greedy-decode as many tokens as ``item.answer`` and check stripped equality.

    Args:
        model: Base or patched causal language model.
        tokenizer: Matching tokenizer.
        item: Evaluation item to decode.
    """
    target_ids = tokenizer.encode(item.answer, add_special_tokens=False)
    steps = max(1, len(target_ids))
    ids = list(tokenizer.encode(item.prompt, add_special_tokens=False))
    dev = next(model.parameters()).device
    generated: list[int] = []
    for _ in range(steps):
        nxt = int(model(torch.tensor([ids], device=dev)).logits[0, -1].argmax().item())
        generated.append(nxt)
        ids.append(nxt)
    predicted = tokenizer.decode(generated)
    return predicted, predicted.strip() == item.answer.strip()


@torch.no_grad()
def score_item(model, tokenizer, item: EvalItem, scorer: str = "exact_match") -> ItemScore:
    """Score one item with ``exact_match``, ``logprob``, or ``free_decode``.

    Args:
        model: Base or patched causal language model.
        tokenizer: Matching tokenizer.
        item: Evaluation item to score.
        scorer: Scoring mode from :data:`SCORERS`.

    Returns:
        The item's :class:`ItemScore`.

    Raises:
        ValueError: When ``scorer`` is not in :data:`SCORERS`.
    """
    if scorer not in SCORERS:
        raise ValueError(f"unknown scorer {scorer!r}; expected one of {SCORERS}")
    # Score with the evaluation's own scorer and flag small-margin items as borderline.
    logits = last_logits(model, tokenizer, [item.prompt])[0]
    logp = torch.log_softmax(logits.float(), dim=-1)
    ans_id = token(tokenizer, item.answer)
    top_id = int(logits.argmax().item())
    predicted = tokenizer.decode([top_id])
    if scorer == "logprob" and item.wrong:
        margin = float(logp[ans_id] - logp[token(tokenizer, item.wrong)])
        right = margin > 0.0
    elif scorer == "free_decode":
        predicted, right = _free_decode(model, tokenizer, item)
        margin = _best_other_margin(logp, ans_id)
    else:
        margin, right = _best_other_margin(logp, ans_id), top_id == ans_id
    return ItemScore(item.item_id, right, abs(margin) < BORDERLINE_MARGIN,
                     round(margin, 4), predicted)  # fmt: skip


def score_evaluation(model, tokenizer, items: Sequence[EvalItem],
                     scorer: str = "exact_match") -> dict:  # fmt: skip
    """Score every item in an evaluation and compute the Wilson 95% interval.

    Args:
        model: Base or patched model.
        tokenizer: Matching tokenizer.
        items: Evaluation items.
        scorer: Scoring mode from :data:`SCORERS`.

    Returns:
        Summary dict with right, wrong, borderline ids, accuracy, and Wilson 95% CI.
    """
    scores = [score_item(model, tokenizer, item, scorer) for item in items]
    # Split items into right, wrong, and borderline with a Wilson 95% interval.
    right = [s.item_id for s in scores if s.right]
    wrong = [s.item_id for s in scores if not s.right]
    borderline = [s.item_id for s in scores if s.borderline]
    n = len(scores)
    lo, hi = wilson(len(right), n) if n else (0.0, 0.0)
    return {
        "scorer": scorer, "n": n, "right": right, "wrong": wrong, "borderline": borderline,
        "accuracy": len(right) / n if n else 0.0, "ci95": [round(lo, 4), round(hi, 4)],
        "items": [{"id": s.item_id, "right": s.right, "borderline": s.borderline,
                   "margin": s.margin, "predicted": s.predicted} for s in scores],
    }  # fmt: skip


def route_overlap(a: Sequence[str], b: Sequence[str]) -> float:
    """Jaccard overlap of two unit routes.

    Args:
        a: First unit route.
        b: Second unit route.

    Returns:
        Jaccard similarity in ``[0, 1]``.

    Examples:
        >>> route_overlap(("L0-N1", "L1-H2"), ("L1-H2", "L2-N3"))
        0.3333333333333333
        >>> route_overlap((), ("L0-N1",))
        0.0
    """
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def calibrate_overlap_null(
    routes: Sequence[Sequence[str]],
    seed: int = 0,
    draws: int = NULL_DRAWS,
    quantile: float = NULL_QUANTILE,
) -> float:
    """Calibrate the route-overlap threshold from random unit sets of matching size.

    Args:
        routes: Observed unit routes across failing items.
        seed: Random seed for reproducible draws.
        draws: Number of random pairs to draw.
        quantile: Upper quantile of the random overlap distribution.

    Returns:
        Calibrated overlap threshold, or 0.0 for fewer than two non-empty routes.

    Examples:
        >>> calibrate_overlap_null([("L0-N1",)])
        0.0
    """
    non_empty = [list(dict.fromkeys(r)) for r in routes if r]
    if len(non_empty) < 2:
        return 0.0
    pool = sorted({u for r in non_empty for u in r})
    sizes = [len(r) for r in non_empty]
    rng = random.Random(seed)
    overlaps = sorted(
        route_overlap(
            rng.sample(pool, min(rng.choice(sizes), len(pool))),
            rng.sample(pool, min(rng.choice(sizes), len(pool))),
        )
        for _ in range(draws)
    )
    return overlaps[min(len(overlaps) - 1, int(quantile * len(overlaps)))]


def classify_family(items: Sequence[EvalItem]) -> str:
    """Classify a failure family as knowledge, reasoning, both, or unclassified (§4).

    Args:
        items: Evaluation items belonging to the family.

    Returns:
        One of ``knowledge``, ``reasoning``, ``both``, or ``unclassified``.

    Examples:
        >>> classify_family([EvalItem("1", "p", "a", direct_answer=False, subject_enriched=False)])
        'knowledge'
        >>> classify_family([EvalItem("1", "p", "a", direct_answer=True,
        ...                           answer_in_logit_lens=True)])
        'reasoning'
        >>> classify_family([EvalItem("1", "p", "a", direct_answer=False,
        ...                           answer_in_logit_lens=True)])
        'both'
        >>> classify_family([EvalItem("1", "p", "a")])
        'unclassified'
    """
    has_diag = any(
        i.direct_answer is not None
        or i.subject_enriched is not None
        or i.answer_in_logit_lens is not None
        for i in items
    )
    if not has_diag:
        return "unclassified"
    # Combine fact-presence and procedure diagnostics to separate knowledge from reasoning.
    missing_fact = any(i.direct_answer is False or i.subject_enriched is False for i in items)
    has_fact = any(i.direct_answer is True or i.subject_enriched is True for i in items)
    wrong_procedure = any(i.answer_in_logit_lens is True for i in items) or (
        has_fact and any(bool(i.route) for i in items)
    )
    if missing_fact and wrong_procedure:
        return "both"
    if missing_fact and not has_fact:
        return "knowledge"
    if has_fact or wrong_procedure:
        return "reasoning"
    return "unclassified"


def _components(items: Sequence[EvalItem], cut: float) -> list[list[EvalItem]]:
    """Connected components of ``items`` whose pairwise route overlap exceeds ``cut``.

    Args:
        items: Failing evaluation items.
        cut: Route-overlap threshold above which two items are linked.
    """
    n = len(items)
    adj: list[list[int]] = [[] for _ in range(n)]
    # Link pairs whose route overlap strictly exceeds the calibrated random null.
    for i in range(n):
        for j in range(i + 1, n):
            if route_overlap(items[i].route, items[j].route) > cut:
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    comps: list[list[EvalItem]] = []
    for start in range(n):
        if seen[start]:
            continue
        comp, queue = [], deque([start])
        seen[start] = True
        while queue:
            cur = queue.popleft()
            comp.append(items[cur])
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    queue.append(nxt)
        comps.append(comp)
    return comps


def _build_family(idx: int, comp: list[EvalItem], cut: float) -> EvalFamily:
    """Validate proxies and build one :class:`EvalFamily` from a connected component.

    Args:
        idx: Zero-based component index.
        comp: Failing items in this component.
        cut: Calibrated route-overlap threshold for proxy validation.
    """
    route = tuple(sorted({u for item in comp for u in item.route}))
    valid_failure: list[ProxyItem] = []
    hard_negatives: list[ProxyItem] = []
    # Keep only failure proxies whose route overlaps the family above the null.
    for item in comp:
        for proxy in item.proxies:
            if proxy.kind == "hard_negative":
                hard_negatives.append(proxy)
            elif route_overlap(proxy.route, route) > cut:
                valid_failure.append(proxy)
    split = (len(valid_failure) + 1) // 2
    fit_proxies = tuple(valid_failure[:split])
    singleton = len(comp) == 1
    return EvalFamily(
        f"family-{idx}", tuple(comp), fit_proxies, tuple(valid_failure[split:]),
        tuple(hard_negatives), route, classify_family(comp), singleton,
        singleton and not fit_proxies, round(sum(item.traffic for item in comp) / len(comp), 4),
    )  # fmt: skip


def group_families(wrong_items: Sequence[EvalItem], threshold: float | None = None,
                   seed: int = 0) -> tuple[list[EvalFamily], float]:  # fmt: skip
    """Group failing items by route overlap above a calibrated null, lowest traffic first.

    Args:
        wrong_items: Failing evaluation items.
        threshold: Optional fixed overlap threshold; calibrated from null when None.
        seed: Random seed for null calibration.

    Returns:
        ``(families, threshold)`` ordered by lowest traffic first.

    Examples:
        >>> group_families([])
        ([], 0.0)
    """
    if not wrong_items:
        return [], 0.0 if threshold is None else threshold
    cut = (calibrate_overlap_null([i.route for i in wrong_items], seed=seed)
           if threshold is None else threshold)  # fmt: skip
    built = [_build_family(i, comp, cut) for i, comp in enumerate(_components(wrong_items, cut))]
    built.sort(key=lambda fam: (fam.traffic, fam.family_id))
    return built, round(cut, 4)


@torch.no_grad()
def hidden_cosine_check(model, tokenizer, prompts: Sequence[str], left_ops, right_ops,
                        seed: int = 0) -> dict:  # fmt: skip
    """Compare two patches' output deltas on retain prompts against a random null (Polar).

    Args:
        model: Base model.
        tokenizer: Matching tokenizer.
        prompts: Retain prompts used to measure output deltas.
        left_ops: Replayed ops of the first patch.
        right_ops: Replayed ops of the second patch.
        seed: Random seed for the random-direction null.

    Returns:
        Dict with ``cosine``, ``null_p05``, and ``conflict``.
    """
    from openinterpretability.patches.apply import applied

    if not prompts:
        return {"cosine": 0.0, "null_p05": 0.0, "conflict": False}
    # Flag opposing retain-prompt deltas only when more negative than a random null.
    base = last_logits(model, tokenizer, list(prompts)).float()
    with applied(model, left_ops):
        left = last_logits(model, tokenizer, list(prompts)).float() - base
    with applied(model, right_ops):
        right = last_logits(model, tokenizer, list(prompts)).float() - base
    lv, rv = left.reshape(-1), right.reshape(-1)
    ln, rn = float(lv.norm()), float(rv.norm())
    if ln == 0.0 or rn == 0.0:
        return {"cosine": 0.0, "null_p05": 0.0, "conflict": False}
    cos = float(torch.dot(lv, rv) / (ln * rn))
    gen = torch.Generator(device=lv.device).manual_seed(seed)
    nulls = sorted(
        float(torch.dot(lv, r) / (ln * float(r.norm())))
        for r in (torch.randn(lv.shape, generator=gen, device=lv.device) for _ in range(50))
    )
    null_p05 = nulls[int(0.05 * len(nulls))]
    return {"cosine": round(cos, 4), "null_p05": round(null_p05, 4),
            "conflict": cos < 0.0 and cos < null_p05}  # fmt: skip


def check_plateau(history: Sequence[dict], patience: int = DEFAULT_PATIENCE,
                  delta: float = DEFAULT_DELTA) -> dict:  # fmt: skip
    """Judge whether the evaluation loop has plateaued on generalisation score (§4, §5).

    Args:
        history: Round summary dicts with generalisation, fixed_items, and heldout_proxies.
        patience: Consecutive non-improving rounds before stopping.
        delta: Minimum improvement that counts as progress.

    Returns:
        Dict with ``stopped``, ``reason``, ``best_generalisation``, and ``fitting_items_only``.

    Examples:
        >>> check_plateau([])["reason"]
        'no_rounds'
    """
    if not history:
        return {"stopped": False, "reason": "no_rounds",
                "best_generalisation": 0.0, "fitting_items_only": False}  # fmt: skip
    best, stale = history[0]["generalisation"], 0
    # Stop on generalisation plateau or when fixed items rise without proxy gain.
    for row in history[1:]:
        if row["generalisation"] > best + delta:
            best, stale = row["generalisation"], 0
        else:
            stale += 1
    fitting_only = len(history) >= 2 and (
        history[-1]["fixed_items"] - history[-2]["fixed_items"] > delta
        and history[-1]["heldout_proxies"] - history[-2]["heldout_proxies"] <= delta
    )
    if fitting_only:
        reason, stopped = "fitting_items_only", True
    elif stale >= patience:
        reason, stopped = "plateau", True
    else:
        reason, stopped = "improving", False
    return {"stopped": stopped, "reason": reason,
            "best_generalisation": round(best, 4), "fitting_items_only": fitting_only}  # fmt: skip
