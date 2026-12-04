"""Held-out scores of a probe, and their bootstrap intervals over held-out documents.

Each held-out score gets a percentile bootstrap interval. The bootstrap resamples the
held-out *documents*, because the tokens of one document are not independent. The
thresholds stay fixed, so an interval measures the test sample only.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from openinterpretability.core.probing import BOOTSTRAP_LEVEL, LOW_FPR, Interval, ProbeScore
from openinterpretability.core.stats import rank_columns

MAX_DRAWS_PER_RESAMPLE = 20  # a bootstrap gives up after this many draws per kept resample

Draws = Sequence[torch.Tensor]
"""Token indices of each bootstrap resample of the held-out set."""


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Mann–Whitney AUROC with ties counted half (pole strengths are mostly zeros).

    >>> auroc(torch.tensor([2.0, 1.0, 1.0, 0.0]), torch.tensor([True, True, False, False]))
    0.875
    """
    ranks = rank_columns(scores[:, None].float())[:, 0]
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels].sum() - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg))


def balanced_accuracy(predicted: torch.Tensor, labels: torch.Tensor) -> float:
    """The mean of the true positive and true negative rates.

    >>> labels = torch.tensor([True, True, False, False])
    >>> balanced_accuracy(torch.tensor([True, False, False, False]), labels)
    0.75
    """
    tpr = (predicted & labels).sum() / labels.sum()
    tnr = (~predicted & ~labels).sum() / (~labels).sum()
    return float((tpr + tnr) / 2)


def fit_threshold(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """The cut ``score >= t`` with the best balanced accuracy on these tokens.

    >>> labels = torch.tensor([True, True, False, False])
    >>> fit_threshold(torch.tensor([3.0, 2.0, 1.0, 0.0]), labels)
    2.0
    """
    values = scores.unique()
    pos, neg = scores[labels].sort().values, scores[~labels].sort().values
    tpr = (len(pos) - torch.searchsorted(pos, values)) / len(pos)
    fpr = (len(neg) - torch.searchsorted(neg, values)) / len(neg)
    return float(values[(tpr + 1 - fpr).argmax()])


def recall_at_fpr(scores: torch.Tensor, labels: torch.Tensor, fpr: float = LOW_FPR) -> float:
    """The share of positives above the cut that at most ``fpr`` of the negatives pass.

    Args:
        scores: The score of each token.
        labels: The label of each token.
        fpr: The largest share of negatives that may pass the cut.

    Returns:
        The recall, from 0 to 1. The cut is the (k + 1)-th highest negative score,
        with k = floor(fpr × negatives). A positive counts only when it scores strictly
        above the cut. So at most k negatives pass, also when scores tie at the cut, as
        pole strengths at zero do.

    Examples:
        >>> labels = torch.tensor([False] * 100 + [True, True])
        >>> recall_at_fpr(torch.tensor([float(i) for i in range(100)] + [98.5, 50.0]), labels)
        0.5
    """
    negatives = scores[~labels].sort(descending=True).values
    cut = negatives[int(fpr * len(negatives))]
    return float((scores[labels] > cut).float().mean())


def bootstrap_draws(
    documents: torch.Tensor, labels: torch.Tensor, resamples: int, seed: int
) -> list[torch.Tensor]:
    """Resample the held-out documents with replacement, ``resamples`` times.

    Args:
        documents: The document of each held-out token.
        labels: The label of each held-out token.
        resamples: The number of resamples to return.
        seed: The seed of the draws.

    Returns:
        The token indices of each resample: every token of each document drawn.
        A draw with tokens of one class only is dropped, and another is drawn.

    Raises:
        ValueError: Fewer than ``resamples`` of the allowed draws held both classes.

    Examples:
        >>> documents, labels = torch.tensor([0, 0, 1]), torch.tensor([True, False, False])
        >>> draws = bootstrap_draws(documents, labels, 2, 0)
        >>> [len(idx) for idx in draws]
        [3, 3]
    """
    members = [(documents == d).nonzero()[:, 0] for d in documents.unique()]
    generator = torch.Generator().manual_seed(seed)
    draws: list[torch.Tensor] = []
    for _ in range(resamples * MAX_DRAWS_PER_RESAMPLE):
        pick = torch.randint(len(members), (len(members),), generator=generator)
        idx = torch.cat([members[i] for i in pick.tolist()])
        if 0 < int(labels[idx].sum()) < len(idx):
            draws.append(idx)
            if len(draws) == resamples:
                return draws
    raise ValueError(f"only {len(draws)} of {resamples} bootstrap resamples held both classes")


def interval(values: Sequence[float]) -> Interval:
    """The central BOOTSTRAP_LEVEL percentile interval of ``values``.

    Args:
        values: A score from each bootstrap resample, each from 0 to 1.

    Returns:
        The interval's low and high ends.

    Examples:
        >>> interval([0.5, 0.5, 0.5])
        Interval(low=0.5, high=0.5)
        >>> got = interval([i / 100 for i in range(101)])
        >>> round(got.low, 6), round(got.high, 6)
        (0.025, 0.975)
    """
    tail = (1.0 - BOOTSTRAP_LEVEL) / 2
    q = torch.tensor([tail, 1.0 - tail], dtype=torch.float64)
    low, high = torch.quantile(torch.tensor(values, dtype=torch.float64), q).tolist()
    return Interval(low=low, high=high)


def with_intervals(measure, names: Sequence[str], scores, labels, draws: Draws) -> dict:
    """Each value of ``measure(scores, labels)`` by name, and its interval over ``draws``.

    Args:
        measure: A function of (scores, labels) that gives a tuple of floats.
        names: The name of each float in the tuple.
        scores: The score of each held-out token.
        labels: The label of each held-out token.
        draws: The bootstrap resamples (:func:`bootstrap_draws`); empty for no intervals.

    Returns:
        Each name with its value, and each ``name + "_interval"`` with its interval.

    Examples:
        >>> def mean(s, y):
        ...     return (float(s.mean()),)
        >>> scores, labels = torch.tensor([0.5, 1.0]), torch.tensor([True, False])
        >>> with_intervals(mean, ["mean"], scores, labels, ())
        {'mean': 0.75}
    """
    out: dict = dict(zip(names, measure(scores, labels), strict=True))
    if draws:
        resampled = [measure(scores[idx], labels[idx]) for idx in draws]
        for j, name in enumerate(names):
            out[f"{name}_interval"] = interval([r[j] for r in resampled])
    return out


def held_out_score(
    train: torch.Tensor,
    train_y: torch.Tensor,
    test: torch.Tensor,
    test_y: torch.Tensor,
    draws: Draws = (),
) -> ProbeScore:
    """Fit a threshold on the training scores, and score the test scores with it.

    Args:
        train: The training tokens' scores.
        train_y: The training tokens' labels.
        test: The held-out tokens' scores.
        test_y: The held-out tokens' labels.
        draws: Bootstrap resamples of the held-out tokens (:func:`bootstrap_draws`). The
            threshold stays the same in every resample. Empty for no intervals.

    Returns:
        The held-out balanced accuracy, AUROC and recall at LOW_FPR, with intervals.

    Examples:
        >>> y = torch.tensor([True, False, True, False])
        >>> train, test = torch.tensor([1.0, 0.0, 1.0, 0.0]), torch.tensor([1.0, 0, 0, 0])
        >>> got = held_out_score(train, y, test, y)
        >>> got.balanced_accuracy, got.auroc, got.recall_at_low_fpr, got.auroc_interval
        (0.75, 0.75, 0.5, None)
    """
    t = fit_threshold(train, train_y)

    def measure(s: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
        """The three scores of ``s`` against labels ``y``.

        Args:
            s: The scores.
            y: The labels.
        """
        return balanced_accuracy(s >= t, y), auroc(s, y), recall_at_fpr(s, y)

    names = ("balanced_accuracy", "auroc", "recall_at_low_fpr")
    return ProbeScore(**with_intervals(measure, names, test, test_y, draws))
