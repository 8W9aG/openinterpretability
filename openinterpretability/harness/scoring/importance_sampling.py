"""Importance sampling of detection's inactive windows (#3595).

"Beyond Top Activations" (arXiv 2506.07985) draws the negatives of an explanation's test
from a cheap concept proxy. Weights keep the estimate unbiased. Here the proxy scores each
inactive held-out window. The weighted specificity estimates the specificity of a uniform
draw.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TypeVar

from openinterpretability.core.analysis.explanation import ScoredWindow

W = TypeVar("W")

# The uniform share of the model-guided draw in "Beyond Top Activations" (arXiv 2506.07985).
# Because of it, every inactive window keeps a chance to be drawn.
IMPORTANCE_GAMMA = 0.2
# Softmax temperature for the proxy scores. With T = 0.1, a window whose cosine is 0.3
# higher gets e³ ≈ 20 times the mass.
IMPORTANCE_TEMPERATURE = 0.1


def importance_sampling(model_name: str) -> str:
    """Return the ``inactive_sampling`` label of an importance draw with ``model_name``.

    Args:
        model_name: The sentence encoder that gives the proxy scores.

    Returns:
        The label, with the encoder, the uniform share and the temperature.

    Examples:
        >>> importance_sampling("minilm")
        'importance:minilm,gamma=0.2,T=0.1'
    """
    return f"importance:{model_name},gamma={IMPORTANCE_GAMMA},T={IMPORTANCE_TEMPERATURE}"


def importance_draw(
    rng: random.Random,
    proxy: Sequence[float],
    n: int,
    *,
    gamma: float = IMPORTANCE_GAMMA,
    temperature: float = IMPORTANCE_TEMPERATURE,
) -> list[tuple[int, float]]:
    """Draw ``n`` distinct indices from a mix of ``softmax(proxy / T)`` and uniform.

    The proposal is q = (1 − gamma)·softmax(proxy / temperature) + gamma·uniform. Each
    drawn index gets the weight u/q, with u = 1/N. A weighted mean over the drawn windows
    then estimates the mean over all N windows. The draw is without replacement, so
    that the judge never sees a window twice. The weights are those of the first draw,
    which is a good approximation while n is much smaller than N.

    Args:
        rng: Random generator for the draw.
        proxy: One score for each candidate. A higher score is more likely to be drawn.
        n: Number of indices to draw. At most ``len(proxy)`` are returned.
        gamma: Share of the proposal that is uniform.
        temperature: Softmax temperature applied to ``proxy``.

    Returns:
        ``(index, weight)`` pairs, in the order of the draw.

    Examples:
        >>> importance_draw(random.Random(0), [0.0, 0.0], 2)
        [(1, 1.0), (0, 1.0)]
        >>> importance_draw(random.Random(0), [], 3)
        []
    """
    total = len(proxy)
    if total == 0:
        return []
    top = max(proxy)
    expo = [math.exp((p - top) / temperature) for p in proxy]
    norm = sum(expo)
    q = [(1 - gamma) * e / norm + gamma / total for e in expo]
    left, drawn = list(range(total)), []
    for _ in range(min(n, total)):
        pick = rng.choices(range(len(left)), weights=[q[i] for i in left])[0]
        index = left.pop(pick)
        drawn.append((index, 1 / (total * q[index])))
    return drawn


def draw_inactive(
    rng: random.Random,
    inactive: Sequence[W],
    n: int,
    proxy: Callable[[Sequence[str]], Sequence[float]] | None,
) -> list[W]:
    """Draw ``n`` inactive windows: uniformly, or by ``proxy`` with their weights.

    Args:
        rng: Random generator for the draw.
        inactive: Candidate inactive windows.
        n: Number of windows to draw.
        proxy: Scores each window's text for the explanation, or ``None`` for a uniform draw.

    Returns:
        The drawn windows. A window from the proxy draw has its ``weight`` set.

    Examples:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class Win:
        ...     text: str
        ...     weight: float | None = None
        >>> wins = [Win("a"), Win("b")]
        >>> draw_inactive(random.Random(0), wins, 1, None)
        [Win(text='b', weight=None)]
        >>> [w.weight for w in draw_inactive(random.Random(0), wins, 2, lambda t: [0.0, 0.0])]
        [1.0, 1.0]
    """
    if proxy is None:
        return rng.sample(list(inactive), min(len(inactive), n))
    scores = proxy([w.text for w in inactive])
    return [replace(inactive[i], weight=w) for i, w in importance_draw(rng, scores, n)]


def weighted_specificity(windows: Sequence[ScoredWindow]) -> float | None:
    """Return the importance-weighted share of inactive windows that the judge got right.

    The estimate is self-normalised: 1 − Σ w·judged / Σ w over the judged negative windows
    that have a weight. It estimates the specificity of a uniform draw (#3595).

    Args:
        windows: Labeled windows. Only judged negatives with a ``weight`` count.

    Returns:
        The weighted specificity, or ``None`` when no judged negative window has a weight.

    Examples:
        >>> from types import SimpleNamespace as W
        >>> weighted_specificity([W(label=False, judged=True, weight=1.0),
        ...                       W(label=False, judged=False, weight=3.0)])
        0.75
        >>> weighted_specificity([W(label=True, judged=True, weight=1.0)]) is None
        True
    """
    neg = [w for w in windows if not w.label and w.judged is not None and w.weight is not None]
    if not neg:
        return None
    total = sum(w.weight for w in neg)
    return 1 - sum(w.weight for w in neg if w.judged) / total
