"""Private settings and summary helpers for :mod:`input_attribution`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from openinterpretability.core.analysis.attribution import DistanceShare
from openinterpretability.core.stats import spearman

# Tokens back from the peak: the token itself, the one before, then wider bands.
DISTANCE_BANDS: tuple[tuple[int, int | None], ...] = (
    (0, 0),
    (1, 1),
    (2, 4),
    (5, 16),
    (17, 64),
    (65, None),
)


@dataclass(frozen=True)
class _Settings:
    """``input_attribution``'s options, as one example needs them."""

    steps: int
    max_steps: int
    tolerance: float
    top_k: int
    near: int
    batch_size: int
    skip_first: bool


def baseline_token_id(tokenizer) -> int:
    """Return the reference token: the pad token, else end-of-sequence, else id 0.

    Args:
        tokenizer: Tokenizer whose pad or end-of-sequence id provides the reference token.

    Returns:
        Integer token id used as the integrated-gradients baseline.

    Examples:
        >>> from types import SimpleNamespace
        >>> baseline_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=2))
        2
    """
    for name in ("pad_token_id", "eos_token_id"):
        value = getattr(tokenizer, name, None)
        if isinstance(value, int):
            return value
    return 0


def reference(x: torch.Tensor, baseline: torch.Tensor, keep_first: bool) -> torch.Tensor:
    """Return the baseline input for embeddings ``x`` ``[batch, seq, d]``.

    It is ``baseline`` at every position, except the first when ``keep_first``.

    Args:
        x: Clean token embedding tensor ``[batch, seq, d]``.
        baseline: Reference token embedding vector ``[d]``.
        keep_first: Whether to preserve the original embedding at position 0.

    Returns:
        Reference embedding tensor matching the shape and dtype of ``x``.

    Examples:
        >>> import torch
        >>> x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        >>> reference(x, torch.zeros(2), keep_first=True).tolist()
        [[[1.0, 2.0], [0.0, 0.0]]]
    """
    base = baseline.to(x.dtype).expand_as(x).clone()
    if keep_first:
        base[:, 0] = x[:, 0]
    return base


def _distance_shares(attr: torch.Tensor) -> tuple[list[float], float]:
    """Share of |attr| per band of :data:`DISTANCE_BANDS`, and the weighted mean distance.

    Args:
        attr: Per-token attribution tensor ending at the peak token.
    """
    weight = attr.abs()
    total = float(weight.sum()) or 1.0
    distance = torch.arange(len(attr) - 1, -1, -1, dtype=torch.float32)
    shares = []
    for low, high in DISTANCE_BANDS:
        band = (distance >= low) & (distance <= (high if high is not None else len(attr)))
        shares.append(float(weight[band].sum()) / total)
    return shares, float((weight * distance).sum()) / total


def _agreement(attrs: list[float], effects: list[float]) -> float | None:
    """Spearman's rank correlation of attributions and ablation effects, from 3 pairs up.

    Args:
        attrs: Per-token integrated-gradient attribution shares for checked positions.
        effects: Per-token single-position ablation effects for the same positions.
    """
    return spearman(torch.tensor(attrs), torch.tensor(effects)) if len(attrs) >= 3 else None


def _settings(steps, max_steps, tolerance, top_k, near, batch_size, skip_first) -> _Settings:
    """The settings, with smaller batches after a GPU ran out of memory (issue #3971).

    Args:
        steps: Initial integrated-gradients step count.
        max_steps: Maximum step count reached by doubling during refinement.
        tolerance: Maximum allowed completeness error for an example to converge.
        top_k: Number of most-attributed tokens kept per example.
        near: Number of tokens before the peak checked by single-token ablation.
        batch_size: Requested rows per backward pass before GPU OOM scaling.
        skip_first: Whether to skip token position 0 when locating the peak.
    """
    from openinterpretability.harness.runtime.devices import batch_scale

    batch_size = max(1, batch_size // batch_scale())
    return _Settings(steps, max_steps, tolerance, top_k, near, batch_size, skip_first)


def _band_shares(band_shares: list[list[float]]) -> list[DistanceShare]:
    """Each distance band's mean share of the attribution, over the converged examples.

    Args:
        band_shares: Per-example lists of band shares matching :data:`DISTANCE_BANDS`.
    """
    count = len(band_shares)
    if not count:
        return []
    return [
        DistanceShare(
            min_distance=low,
            max_distance=high,
            share=round(min(1.0, sum(s[b] for s in band_shares) / count), 4),
        )
        for b, (low, high) in enumerate(DISTANCE_BANDS)
    ]
