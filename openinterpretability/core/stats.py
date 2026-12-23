"""Statistics that account for dependence between observations.

Probes written by one reviewer are not independent: near-duplicates ("Many cities,
including Paris…" / "Many cities, including Rome…") share most of their information.
We cluster near-duplicate probes and treat each cluster as one observation, scored by
its mean pass rate. Effective counts feed the protocol's minimum-probe gates, the
balanced accuracy and the Beta posteriors behind significance and the registry's
false-discovery estimate.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import torch

_WORDS = re.compile(r"[a-z0-9']+")


def _words(text: str) -> frozenset[str]:
    """Return the lowercased word tokens in ``text`` for overlap checks.

    Args:
        text: Probe text to split into alphanumeric and apostrophe words.
    """
    return frozenset(_WORDS.findall(text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Word-set overlap of two probes; two empty sets count as identical.

    Args:
        a: First probe's word set.
        b: Second probe's word set.

    Returns:
        Intersection size divided by union size, or ``1.0`` when both sets are empty.

    Examples:
        >>> jaccard(frozenset({"a", "b"}), frozenset({"b", "c", "d"}))
        0.25
    """
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def cluster_texts(texts: Sequence[str], threshold: float) -> list[int]:
    """Single-linkage clusters of texts whose word sets overlap by >= ``threshold``.

    Args:
        texts: Probe strings to group into near-duplicate clusters.
        threshold: Minimum Jaccard word overlap required to merge two texts.

    Returns:
        Cluster label per text, numbered in order of first appearance.

    Examples:
        >>> cluster_texts(["the cat sat", "the cat sat down", "red car"], 0.6)
        [0, 0, 1]
    """
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        """Return the union-find root of text index ``i`` with path halving.

        Args:
            i: Zero-based index of the text in ``texts``.
        """
        # A path to the root has fewer steps than there are texts, so the loop always
        # breaks. It is bounded so that a wrong test of the root gives wrong labels, not a
        # loop without end (#6359).
        for _ in texts:  # pragma: no branch
            if parent[i] == i:
                break
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    words = [_words(t) for t in texts]
    for i in range(len(texts)):
        # Each pair is tested once. A range that adds a text's pair with itself, or a pair
        # tested already, joins the same clusters, because a union is symmetric.
        for j in range(i + 1, len(texts)):  # pragma: no mutate, equivalent: see above
            if jaccard(words[i], words[j]) >= threshold:
                parent[find(j)] = find(i)
    labels: dict[int, int] = {}
    return [labels.setdefault(find(i), len(labels)) for i in range(len(texts))]


@dataclass(frozen=True)
class EffectiveCounts:
    """Probe counts after near-duplicates are clustered (docs/PROTOCOL.md §4)."""

    raw: int  # probes
    clusters: int  # independent observations
    passed: float  # sum over clusters of the cluster's pass rate

    @property
    def rate(self) -> float | None:
        """The cluster-weighted pass rate, or ``None`` when there are no probes.

        Examples:
            >>> EffectiveCounts(raw=3, clusters=2, passed=1.5).rate
            0.75
        """
        return self.passed / self.clusters if self.clusters else None


def effective_counts(
    texts: Sequence[str], passed: Sequence[bool], threshold: float
) -> EffectiveCounts:
    """Cluster near-duplicate probes and count each cluster as one observation.

    One reviewer writes every probe, often as variations on one theme, so probes are not
    independent. A cluster's score is the mean pass rate of its probes (docs/PROTOCOL.md §4).

    Args:
        texts: Probe prompts to cluster by word-set overlap.
        passed: Whether each corresponding probe passed review.
        threshold: Minimum Jaccard overlap that merges two probes into one cluster.

    Returns:
        Effective probe counts with raw count, cluster count and summed cluster pass rates.

    Examples:
        >>> effective_counts(
        ...     ["the cat sat", "the cat sat down", "red car"], [True, False, True], 0.6
        ... )
        EffectiveCounts(raw=3, clusters=2, passed=1.5)
    """
    labels = cluster_texts(texts, threshold)
    groups: dict[int, list[bool]] = {}
    for label, ok in zip(labels, passed, strict=True):
        groups.setdefault(label, []).append(ok)
    return EffectiveCounts(
        raw=len(texts),
        clusters=len(groups),
        passed=sum(sum(g) / len(g) for g in groups.values()),
    )


def balanced_accuracy(specificity: EffectiveCounts, sensitivity: EffectiveCounts) -> float:
    """The mean of the rates that exist, or 0 when neither rate exists.

    Args:
        specificity: Effective probe counts for hard negatives.
        sensitivity: Effective probe counts for positive holdouts.

    Returns:
        Balanced accuracy in ``[0.0, 1.0]``, or ``0.0`` when both sides have zero clusters.

    Examples:
        >>> balanced_accuracy(EffectiveCounts(2, 2, 2.0), EffectiveCounts(2, 2, 1.0))
        0.75
    """
    rates = [r for r in (specificity.rate, sensitivity.rate) if r is not None]
    return sum(rates) / len(rates) if rates else 0.0


def p_balanced_above(
    specificity: EffectiveCounts,
    sensitivity: EffectiveCounts,
    threshold: float,
    *,
    samples: int = 4000,
    seed: int = 0,
) -> float:
    """Posterior P((spec + sens) / 2 > threshold) under Beta(1, 1) priors.

    Fixed ``seed`` keeps it deterministic, so identical records always score the same.
    Many records have the same counts, so the result is cached on them.

    Args:
        specificity: Effective probe counts for hard negatives.
        sensitivity: Effective probe counts for positive holdouts.
        threshold: Balanced accuracy cutoff that the posterior mean must exceed.
        samples: Number of Monte Carlo draws from the two Beta posteriors.
        seed: Random seed for reproducible posterior sampling.

    Returns:
        Estimated posterior probability in ``[0.0, 1.0]``.

    Examples:
        >>> p_balanced_above(
        ...     EffectiveCounts(5, 5, 5.0), EffectiveCounts(5, 5, 5.0), 0.7, samples=200, seed=0
        ... )
        0.96
    """
    spec = (1 + specificity.passed, 1 + specificity.clusters - specificity.passed)
    sens = (1 + sensitivity.passed, 1 + sensitivity.clusters - sensitivity.passed)
    return _p_beta_mean_above(spec, sens, threshold, samples, seed)


@cache
def _p_beta_mean_above(
    spec: tuple[float, float], sens: tuple[float, float], threshold: float, samples: int, seed: int
) -> float:
    """P((x + y) / 2 > threshold) for x ~ Beta(*spec) and y ~ Beta(*sens), by sampling.

    Args:
        spec: ``(alpha, beta)`` shape parameters for the specificity posterior.
        sens: ``(alpha, beta)`` shape parameters for the sensitivity posterior.
        threshold: Cutoff that the average of each draw pair must exceed.
        samples: Number of Monte Carlo draw pairs to evaluate.
        seed: Random seed for deterministic sampling.
    """
    rng = random.Random(seed)
    hits = sum(
        (rng.betavariate(*spec) + rng.betavariate(*sens)) / 2 > threshold for _ in range(samples)
    )
    return hits / samples


def expected_false_discoveries(p_useful: Sequence[float]) -> float:
    """Expected number of claimed discoveries that are false: sum of (1 - P(useful)).

    Args:
        p_useful: Posterior probabilities that each claimed discovery exceeds the cutoff.

    Returns:
        Expected count of false discoveries across ``p_useful``.

    Examples:
        >>> expected_false_discoveries([0.75, 0.5])
        0.75
    """
    return sum(1.0 - p for p in p_useful)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials.

    Args:
        k: Number of successes.
        n: Total number of trials. Zero gives ``(0.0, 1.0)``, the interval with no information.
        z: Standard normal quantile for the desired confidence level.

    Returns:
        Lower and upper bounds of the interval, unrounded and clamped to ``[0.0, 1.0]``.

    Examples:
        >>> tuple(round(x, 3) for x in wilson(5, 10))
        (0.237, 0.763)
        >>> wilson(0, 0)
        (0.0, 1.0)
    """
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_difference(
    gained: int, lost: int, n: int, z: float = 1.96
) -> tuple[float, float, float]:
    """The change in a share between two runs on the same ``n`` items, with its 95% interval.

    The interval is Bonett and Price's (2012): a Wald interval after one item is added to
    each of the two counts that changed. Only the items that changed carry information, so it is
    narrower than the gap between two separate intervals. It has a width also when no item
    changed.

    Args:
        gained: Items that were wrong before and right after.
        lost: Items that were right before and wrong after.
        n: Number of items in both runs, must be positive.
        z: Standard normal quantile for the desired confidence level.

    Returns:
        The difference (after minus before), and the interval's low and high ends.

    Examples:
        >>> [round(x, 4) for x in paired_difference(10, 30, 1000)]
        [-0.02, -0.0326, -0.0073]
        >>> [round(x, 4) for x in paired_difference(0, 0, 100)]
        [0.0, -0.0272, 0.0272]
    """
    up, down = (gained + 1) / (n + 2), (lost + 1) / (n + 2)
    half = z * math.sqrt((up + down - (up - down) ** 2) / (n + 2))
    centre = up - down
    return (gained - lost) / n, max(-1.0, centre - half), min(1.0, centre + half)


def rank_columns(
    x: torch.Tensor,
    chunk: int = 1024,  # pragma: no mutate, equivalent: the size bounds memory, not the ranks
) -> torch.Tensor:
    """Ranks (0-based) down each column of ``x`` [n, c], averaging ties.

    Pole strengths are mostly exact zeros, so tie handling matters. Each tied value gets
    the mean of the ranks that it spans, as in ``scipy.stats.rankdata``.

    Args:
        x: Two-dimensional tensor of shape ``[n, c]`` to rank along dim 0.
        chunk: Maximum number of columns ranked at once to bound peak memory.

    Returns:
        Float32 tensor of shape ``[n, c]`` holding 0-based average ranks per column.

    Examples:
        >>> rank_columns(torch.tensor([[10.0, 2.0], [10.0, 1.0], [30.0, 3.0]])).tolist()
        [[0.5, 1.0], [0.5, 0.0], [2.0, 2.0]]
    """
    n = x.shape[0]
    out = torch.empty_like(x, dtype=torch.float32)
    positions = torch.arange(n, dtype=torch.float32)[:, None]
    for idx in torch.split(torch.arange(x.shape[1]), chunk):
        cols = x[:, idx].float()
        values, order = cols.sort(dim=0)
        new = torch.ones_like(values, dtype=torch.bool)
        new[1:] = values[1:] != values[:-1]
        group = new.cumsum(0) - 1
        pos = positions.expand_as(values)
        sums = torch.zeros_like(values).scatter_add_(0, group, pos)
        counts = torch.zeros_like(values).scatter_add_(0, group, torch.ones_like(values))
        mean_rank = (sums / counts.clamp(min=1)).gather(0, group)
        out[:, idx] = torch.empty_like(values).scatter_(0, order, mean_rank)
    return out


def spearman_columns(
    target: torch.Tensor,
    others: torch.Tensor,
    chunk: int = 1024,  # pragma: no mutate, equivalent: the size bounds memory, not rho
) -> torch.Tensor:
    """Spearman's rho between ``target`` [n] and each column of ``others`` [n, c].

    Args:
        target: One-dimensional reference tensor of length ``n``.
        others: Two-dimensional tensor of shape ``[n, c]`` whose columns are correlated
            against ``target``.
        chunk: Maximum number of columns processed at once to bound peak memory.

    Returns:
        One-dimensional tensor of length ``c`` holding Spearman's rho in ``[-1, 1]``.

    Examples:
        >>> t = torch.tensor([1.0, 2.0, 3.0])
        >>> cols = torch.tensor([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
        >>> spearman_columns(t, cols).tolist()
        [1.0, -1.0]
    """
    # Ranks 0 to n - 1, with ties averaged, always have the mean (n - 1) / 2.
    mid = (target.shape[0] - 1) / 2
    t = rank_columns(target[:, None])[:, 0] - mid
    tt = (t * t).sum()
    rho = torch.zeros(others.shape[1])
    for idx in torch.split(torch.arange(others.shape[1]), chunk):
        o = rank_columns(others[:, idx]) - mid
        denom = torch.sqrt(tt * (o * o).sum(0))
        part = (t[:, None] * o).sum(0) / denom
        rho[idx] = torch.where(denom > 0, part, torch.zeros_like(part))
    return rho.clamp(-1, 1)


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    """Spearman's rho between ``x`` and ``y``; 0 with fewer than three points.

    Args:
        x: First one-dimensional tensor of observations.
        y: Second one-dimensional tensor of observations with the same length as ``x``.

    Returns:
        Spearman's rank correlation in ``[-1.0, 1.0]``, or ``0.0`` for fewer than three points.

    Examples:
        >>> spearman(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([10.0, 20.0, 30.0]))
        1.0
    """
    if x.numel() < 3:
        return 0.0
    return float(spearman_columns(x.float(), y.float()[:, None])[0])
