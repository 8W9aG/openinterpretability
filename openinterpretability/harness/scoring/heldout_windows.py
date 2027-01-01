"""The held-out windows that a judge scores, and where a decoy's marks go.

:mod:`openinterpretability.harness.scoring.explanation_scores` draws them and exports every name
here.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """One held-out window: its text, tokens, strengths and marked tokens."""

    text: str
    tokens: list[str]
    activations: list[float]
    highlighted: tuple[int, ...] = ()
    start: int = 0  # 1 for a unit with a first-token floor (protocol 0.8)
    weight: float | None = None  # u/q of an importance-sampled inactive window (#3595)

    @property
    def peak(self) -> float:
        """Over the measured tokens.

        Examples:
            >>> window = Window("a cat", ["a", " cat"], [0.1, 2.0])
            >>> window.peak
            2.0
        """
        return max(self.activations[self.start :], default=0.0)

    def hot(self, threshold: float) -> list[int]:
        """Return measured token positions at or above ``threshold``.

        Args:
            threshold: Activation floor at or above which a token counts as active.

        Returns:
            The positions.

        Examples:
            >>> window = Window("a cat", ["a", " cat"], [0.1, 2.0])
            >>> window.hot(0.5)
            [1]
        """
        return [i for i, a in enumerate(self.activations) if i >= self.start and a >= threshold]

    def cold(self, threshold: float) -> list[int]:
        """Return measured token positions below ``threshold``.

        Args:
            threshold: Activation ceiling below which a token counts as inactive.

        Returns:
            The positions.

        Examples:
            >>> window = Window("a cat", ["a", " cat"], [0.1, 2.0])
            >>> window.cold(0.5)
            [0]
        """
        return [i for i, a in enumerate(self.activations) if i >= self.start and a < threshold]


@dataclass(frozen=True)
class HeldOutSample:
    """The detection and fuzzing windows, and how many windows they were drawn from."""

    detection: list[Window]
    fuzzing: list[Window]
    quantile_edges: list[float]
    candidate_windows: int
    active_windows: int
    inactive_sampling: str = "uniform"


def placed(rng: random.Random, shape: Sequence[int], free: Sequence[int]) -> list[int]:
    """Move ``shape``'s offsets to a random position where every mark lands in ``free``.

    A decoy that copies the real marks' count and spacing gives a judge no cue from them
    ("Scoring Explanations Without Reading Them", arXiv 2610.37676). If the shape fits
    nowhere, it falls back to as many marks drawn at random from ``free``.

    Args:
        rng: Random generator used to pick the shifted start position or fallback marks.
        shape: Token indices defining the count and relative spacing to preserve.
        free: Allowed candidate token indices where decoy marks may land.

    Returns:
        The marks' positions.

    Examples:
        >>> placed(random.Random(0), shape=[4, 6], free=[0, 1, 2])  # two marks, one token apart
        [0, 2]
    """
    if not shape:
        return []
    offsets = [i - shape[0] for i in sorted(shape)]
    allowed = set(free)
    starts = [s for s in sorted(allowed) if all(s + o in allowed for o in offsets)]
    if starts:
        start = rng.choice(starts)
        return [start + o for o in offsets]
    return rng.sample(list(free), min(len(free), len(shape)))
