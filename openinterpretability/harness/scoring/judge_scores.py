"""The scores of a judge's answers against the labels of the windows.

:mod:`openinterpretability.harness.scoring.explanation_scores` computes them for a record and
exports
every name here.
"""

from __future__ import annotations

from collections.abc import Sequence

from openinterpretability.core.analysis.explanation import JudgeScore, ScoredWindow
from openinterpretability.harness.scoring.importance_sampling import weighted_specificity


def judge_score(windows: Sequence[ScoredWindow], quantiles: int) -> JudgeScore | None:
    """Return balanced accuracy of the judge's answers, or ``None`` if nothing was judged.

    Args:
        windows: Labeled windows carrying optional judge predictions.
        quantiles: Number of activation quantiles for per-quantile recall breakdown.

    Returns:
        The score, or ``None``.

    Examples:
        >>> windows = [
        ...     ScoredWindow(text="", tokens=[], activations=[], label=label, judged=judged)
        ...     for label, judged in [(True, True), (True, False), (False, False)]
        ... ]
        >>> score = judge_score(windows, quantiles=1)
        >>> score.balanced_accuracy, score.true_positive_rate, score.false_positive_rate
        (0.75, 0.5, 0.0)
    """
    judged = [w for w in windows if w.judged is not None]
    # A window with no answer (a judge that skipped it) counts in no rate.
    pos = [w.judged for w in judged if w.label]
    neg = [w.judged for w in judged if not w.label]
    if not judged:
        return None
    tpr = sum(pos) / len(pos) if pos else None
    fpr = sum(neg) / len(neg) if neg else None
    rates = [r for r in (tpr, None if fpr is None else 1 - fpr) if r is not None]
    by_q: list[float | None] = []
    for q in range(quantiles):
        hits = [w.judged for w in judged if w.label and w.quantile == q]
        by_q.append(sum(hits) / len(hits) if hits else None)
    return JudgeScore(
        balanced_accuracy=sum(rates) / len(rates),
        true_positive_rate=tpr,
        false_positive_rate=fpr,
        recall_by_quantile=by_q,
        weighted_specificity=weighted_specificity(judged),
        auroc=probability_auroc(judged),
    )


def probability_auroc(windows: Sequence[ScoredWindow]) -> float | None:
    """Return the AUROC of the judge's probabilities, or ``None`` if one is missing (#14262).

    Args:
        windows: Judged windows, each with its label and optional probability.

    Returns:
        The AUROC, or ``None`` when a window has no probability or one label is missing.

    Examples:
        >>> W = lambda label, p: ScoredWindow(text="", tokens=[], activations=[],
        ...                                   label=label, probability=p)
        >>> probability_auroc([W(True, 0.9), W(False, 0.8)])
        1.0
        >>> probability_auroc([W(True, 0.9), W(False, None)]) is None
        True
    """
    probs = [w.probability for w in windows]
    if None in probs:
        return None
    return auroc([p for p in probs if p is not None], [w.label for w in windows])


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Return the Mann–Whitney U area under the ROC curve, or ``None`` with one class.

    Ties count half.

    Args:
        scores: Continuous predictor values aligned with ``labels``.
        labels: Ground-truth binary labels.

    Returns:
        The area, or ``None``.

    Examples:
        >>> auroc([0.9, 0.8, 0.1], [True, False, False])
        1.0
        >>> auroc([0.9, 0.8], [True, True]) is None
        True
    """
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))
