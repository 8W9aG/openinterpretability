"""Explanation-free rules that score held-out windows without the explanation.

A rule here sees only a window's length or its marks, never the explanation. Its balanced
accuracy is an upper bound on what the windows' structure gives a judge for free
("Scoring Explanations Without Reading Them", arXiv 2610.37676).
"""

from __future__ import annotations

from collections.abc import Sequence


def _balanced(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """Return balanced accuracy of ``(predicted, label)`` pairs, or ``None`` with one class.

    Args:
        pairs: Sequence of ``(predicted, label)`` boolean pairs.
    """
    pos = [p for p, y in pairs if y]
    neg = [not p for p, y in pairs if not y]
    if not pos or not neg:
        return None
    return (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2


def _contiguous(marks: Sequence[int]) -> bool:
    """Return whether the marked tokens form one unbroken run.

    Args:
        marks: Highlighted token positions within a window.
    """
    return bool(marks) and max(marks) - min(marks) + 1 == len(marks)


def _best_cut(values: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Return the highest balanced accuracy of ``value >= cut`` across all observed cuts.

    Args:
        values: Numeric feature values for each window.
        labels: Ground-truth binary labels aligned with ``values``.
    """
    scores = [
        _balanced([(v >= c, y) for v, y in zip(values, labels, strict=True)]) for c in set(values)
    ]
    return max((s for s in scores if s is not None), default=None)


def explanation_free_baseline(detection, fuzzing) -> dict[str, float]:
    """Return explanation-free rules' balanced accuracy on scored windows (arXiv 2610.37676).

    Each cut is chosen on the same windows, so each number is an upper bound.

    Args:
        detection: Labeled detection windows.
        fuzzing: Labeled fuzzing windows.

    Returns:
        Each rule's name and balanced accuracy, without the rules that have one class only.

    Examples:
        >>> from types import SimpleNamespace as W
        >>> det = [W(tokens=["a", "b"], label=True), W(tokens=["a"], label=False)]
        >>> fuzz = [W(highlighted=[1, 2], label=True), W(highlighted=[1, 3], label=False)]
        >>> explanation_free_baseline(det, fuzz)
        {'detection_length': 1.0, 'fuzzing_contiguous': 1.0, 'fuzzing_count': 0.5}
    """
    out = {
        "detection_length": _best_cut(
            [len(w.tokens) for w in detection], [w.label for w in detection]
        ),
        "fuzzing_contiguous": _balanced([(_contiguous(w.highlighted), w.label) for w in fuzzing]),
        "fuzzing_count": _best_cut(
            [len(w.highlighted) for w in fuzzing], [w.label for w in fuzzing]
        ),
    }
    return {k: round(v, 6) for k, v in out.items() if v is not None}
