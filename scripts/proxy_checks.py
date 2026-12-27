"""The pure parts of the route check of proxies, and the cached-state fit (#5240, exp. 3).

``scripts/route_checked_proxies.py`` runs the experiment. This module holds the parts that
need no model. They are the split of the wordings, the pool, and the route overlap and its
cuts. They are also the per-group counts and the corrector's fit on cached states.
"""

from __future__ import annotations

import random
from collections import Counter

import torch

ROUTE_UNITS = 20  # neurons in each route and in the consensus route
POOL_PER_GROUP = 300  # candidate proxies drawn from each group of the pool, before the check
TEST_WORDINGS = 7  # of the 13 other wordings, held out from the pool for the tests
SPLIT_SEED = 5240
COPY_GROUPS = ("new_first", "new_subject", "new_unit")  # the pool's wrong-copy groups
SINGLE = "single"  # the pool's lone second clauses
STRICT_QUANTILE = 0.1  # the strict check's cut: this quantile of the originals' own overlaps


def split_wordings(names: list[str], k: int = TEST_WORDINGS, seed: int = SPLIT_SEED) -> tuple:
    """Split the other wordings into a fit half and a test half, by wording.

    Items of one wording are near-duplicates, so the split is by wording, not by item.

    Args:
        names: The other wordings' names.
        k: How many go to the test half.
        seed: The seed of the shuffle.

    Returns:
        The fit wordings and the test wordings, each sorted.

    Examples:
        >>> fit, test = split_wordings(["a", "b", "c", "d"], k=1)
        >>> len(fit), len(test), sorted(fit + test)
        (3, 1, ['a', 'b', 'c', 'd'])
    """
    order = sorted(names)
    random.Random(seed).shuffle(order)
    return sorted(order[k:]), sorted(order[:k])


def pool_rows(rows: list[dict], fit_wordings: set[str], per_group: int = POOL_PER_GROUP,
              seed: int = SPLIT_SEED) -> list[dict]:  # fmt: skip
    """The candidate proxies: wrong prompts of the pool's groups in the fit wordings.

    Each wrong-copy group gives at most ``per_group`` prompts, drawn at random. Every lone
    second clause that the base model gets wrong is kept: it has no wording.

    Args:
        rows: The prompt rows of ``subject-unit-pairs.jsonl``.
        fit_wordings: The wordings that the pool may use, with ``original``.
        per_group: The most prompts from each wrong-copy group.
        seed: The seed of the draw.

    Returns:
        The candidates, each with its group.

    Examples:
        >>> rows = [{"group": "new_unit", "kind": "wrong_copy", "wording": "a"},
        ...         {"group": "new_unit", "kind": "wrong_copy", "wording": "b"},
        ...         {"group": "new_unit", "kind": "right_copy", "wording": "a"},
        ...         {"group": "single", "kind": "single_wrong", "wording": "single"}]
        >>> [(r["group"], r["wording"]) for r in pool_rows(rows, {"a"})]
        [('new_unit', 'a'), ('single', 'single')]
    """
    rng = random.Random(seed)
    out = []
    for group in COPY_GROUPS:
        have = [r for r in rows if r["group"] == group and r["kind"] == "wrong_copy"
                and r["wording"] in fit_wordings]  # fmt: skip
        out += rng.sample(have, min(per_group, len(have)))
    return out + [r for r in rows if r["group"] == SINGLE and r["kind"] == "single_wrong"]


def consensus(routes: list[list[str]], k: int = ROUTE_UNITS) -> list[str]:
    """The ``k`` units that occur in the most routes, ties broken by name.

    Args:
        routes: One route per original question.
        k: How many units to keep.

    Returns:
        The consensus route.

    Examples:
        >>> consensus([["a", "b"], ["b", "c"], ["b", "a"]], k=2)
        ['b', 'a']
    """
    counts = Counter(u for r in routes for u in set(r))
    return [u for u, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def overlap(a: list[str], b: list[str]) -> float:
    """The Jaccard overlap of two routes (the grouping measure of #5238).

    Args:
        a: One route.
        b: The other.

    Returns:
        The overlap, in [0, 1], and 0 when either route is empty.

    Examples:
        >>> overlap(["a", "b"], ["b", "c"])
        0.3333333333333333
        >>> overlap([], ["a"])
        0.0
    """
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def null_cut(routes: list[list[str]], k: int = ROUTE_UNITS, draws: int = 2000,
             seed: int = SPLIT_SEED, quantile: float = 0.95) -> float:  # fmt: skip
    """The random null of the check: an upper quantile of the overlap of random routes.

    Each draw takes two random sets of ``k`` units from the units that the routes use. This
    is the null of ``calibrate_overlap_null`` in ``openinterpretability.fix.evaluation``.

    Args:
        routes: Every route measured.
        k: The units in each random route.
        draws: How many pairs to draw.
        seed: The seed of the draws.
        quantile: The quantile kept.

    Returns:
        The cut: a proxy passes when its overlap is above it.

    Examples:
        >>> null_cut([["a"], ["a"]], k=1, draws=10)
        1.0
    """
    units = sorted({u for r in routes for u in r})
    rng = random.Random(seed)
    k = min(k, len(units))
    values = sorted(overlap(rng.sample(units, k), rng.sample(units, k)) for _ in range(draws))
    return values[min(draws - 1, int(quantile * draws))]


def same_failure(row: dict, top: str) -> bool:
    """Whether the base model fails the proxy in the original failure's way: it copies.

    Args:
        row: The proxy's row.
        top: The base model's top token, decoded.

    Returns:
        True when the proxy has a copied unit and the top token is that unit.

    Examples:
        >>> same_failure({"copied": " legs"}, " legs")
        True
        >>> same_failure({"copied": None}, " the")
        False
    """
    return row.get("copied") is not None and top == row["copied"]


def draw(rows: list, n: int, seed: int) -> list:
    """A random draw of ``n`` rows, or all of them when there are fewer.

    Args:
        rows: The rows.
        n: How many to draw.
        seed: The seed.

    Returns:
        The drawn rows.

    Examples:
        >>> draw([1, 2, 3], 5, 0)
        [1, 2, 3]
        >>> len(draw(list(range(10)), 4, 0))
        4
    """
    if len(rows) <= n:
        return list(rows)
    return random.Random(seed).sample(rows, n)


def floor_cut(scores: list[float], quantile: float = STRICT_QUANTILE) -> float:
    """The strict cut: a low quantile of the original questions' own overlaps.

    A proxy passes the strict check when it is as near the consensus route as most of the
    original questions are.

    Args:
        scores: Each original question's overlap with the consensus route.
        quantile: The quantile kept.

    Returns:
        The cut, or 0.0 for no scores.

    Examples:
        >>> floor_cut([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        0.2
        >>> floor_cut([])
        0.0
    """
    if not scores:
        return 0.0
    return sorted(scores)[int(quantile * len(scores))]


def group_rows(groups: list[str], scores: list[float], flags: dict[str, list[bool]],
               drawn: dict[str, list[int]]) -> list[dict]:  # fmt: skip
    """Per pool group: the candidates, their mean overlap, and each check's and arm's share.

    Args:
        groups: Each candidate's group.
        scores: Each candidate's overlap with the consensus route.
        flags: Per check, whether each candidate passes it.
        drawn: Per proxy arm, the candidates that its fit sets used (with repeats over seeds).

    Returns:
        One row per group.

    Examples:
        >>> group_rows(["a", "a", "b"], [0.2, 0.4, 0.0], {"ok": [True, False, True]},
        ...            {"checked": [0, 2]})  # doctest: +NORMALIZE_WHITESPACE
        [{'table': 'group', 'group': 'a', 'candidates': 2, 'overlap': 0.3, 'ok': 0.5,
          'checked': 0.5},
         {'table': 'group', 'group': 'b', 'candidates': 1, 'overlap': 0.0, 'ok': 1.0,
          'checked': 0.5}]
    """
    rows = []
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        row = {"table": "group", "group": g, "candidates": len(idx),
               "overlap": round(sum(scores[i] for i in idx) / len(idx), 4)}  # fmt: skip
        for name, flag in flags.items():
            row[name] = round(sum(flag[i] for i in idx) / len(idx), 4)
        for arm, used in drawn.items():
            row[arm] = round(sum(groups[i] == g for i in used) / max(1, len(used)), 4)
        rows.append(row)
    return rows


def cached_fit(  # long-function: one loop that mirrors arms.train
    corr, head, fit: tuple, retain: torch.Tensor | None, windows: torch.Tensor,
               steps: int, lam: float, mu: float, lr: float, stop: float | None,
               replicate: int = 0) -> list[float]:  # fmt: skip  # long-function: one loop
    """Fit a corrector after the last block on cached states, as ``arms.train`` does.

    The corrector adds its term to the last block's output, so its inputs do not depend on
    its weights. The states are read once, and each step runs only the corrector and the
    head. The batches, the retain draws, the window draws, the loss and the stop rule are
    those of ``arms.train`` with a gentle fit.

    Args:
        corr: The corrector: it has ``term(states)`` and ``parameters()``.
        head: The model after the last block: final norm and unembedding, states → logits.
        fit: The fit prompts' last states ``[n, hidden]``, right ids and copied ids.
        retain: The retain prompts' last states, or None for no retain term.
        windows: The corpus windows' states, ``[n, length, hidden]``.
        steps: The most optimiser steps.
        lam: The weight of the retain KL term.
        mu: The weight of the corpus KL term.
        lr: The learning rate.
        stop: The stop rule's share of the fit prompts answered right, or None.
        replicate: The replicate, which moves each random stream.

    Returns:
        The loss at each step.

    Examples:
        >>> class Corr:
        ...     def __init__(self):
        ...         self.w = torch.zeros(2, requires_grad=True)
        ...     def term(self, x):
        ...         return x * 0 + self.w
        ...     def parameters(self):
        ...         return [self.w]
        >>> head = lambda x: x
        >>> fit = (torch.tensor([[1.0, 0.0]]), torch.tensor([1]), torch.tensor([0]))
        >>> wins = torch.zeros(20, 3, 2)
        >>> losses = cached_fit(Corr(), head, fit, None, wins, 50, 0.1, 1.0, 0.1, 0.95)
        >>> len(losses) < 50, losses[-1] < losses[0]
        (True, True)
    """
    from openinterpretability.fix.arms import (
        BATCH,
        BETA,
        CHECK_EVERY,
        RETAIN_SEED,
        WINDOW_SEED,
        Gentle,
    )
    from openinterpretability.fix.arms import SEED as BATCH_SEED

    # The draw sizes and the seeds are those of a gentle fit in arms.train.
    gentle = Gentle(mu, windows)
    states, right, copied = fit
    with torch.no_grad():
        base_retain = None if retain is None else torch.log_softmax(head(retain), -1)
    opt = torch.optim.Adam(corr.parameters(), lr=lr)
    rng, losses = random.Random(BATCH_SEED + replicate), []
    pick = random.Random(RETAIN_SEED + replicate)
    window_rng = random.Random(WINDOW_SEED + replicate)

    def fixed(x: torch.Tensor) -> torch.Tensor:
        """The logits with the corrector's term added to the states.

        Args:
            x: The last block's states.

        Returns:
            The logits.
        """
        return head(x + corr.term(x))

    for step in range(steps):
        # The fit term: CE of the right unit, and unlikelihood of the copied unit.
        k = rng.sample(range(len(states)), min(BATCH, len(states)))
        logp = torch.log_softmax(fixed(states[k]), -1)
        rows = torch.arange(len(k))
        p_copied = logp[rows, copied[k]].exp().clamp(max=1 - 1e-6)
        loss = -logp[rows, right[k]].mean() - BETA * torch.log1p(-p_copied).mean()
        # The retain term: KL(base ‖ fixed) at the retain prompts' last positions.
        if base_retain is not None and lam:
            r = pick.sample(range(len(retain)), min(gentle.retain_per_step, len(retain)))
            fr = torch.log_softmax(fixed(retain[r]), -1)
            loss = loss + lam * torch.sum(base_retain[r].exp() * (base_retain[r] - fr), -1).mean()
        # The gentle term: token KL(base ‖ fixed) on corpus windows.
        if mu:
            w = windows[window_rng.sample(range(len(windows)), gentle.per_step)]
            with torch.no_grad():
                base = torch.log_softmax(head(w), -1)
            loss = (
                loss + mu * (base.exp() * (base - torch.log_softmax(fixed(w), -1))).sum(-1).mean()
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        # The stop rule: stop when enough of the fit prompts answer right.
        if stop is not None and (step + 1) % CHECK_EVERY == 0:
            with torch.no_grad():
                share = float((fixed(states).argmax(-1) == right).float().mean())
            if share >= stop:
                break
    return losses
