"""Streaming correlations and cached Haar-random rotations for :mod:`sisters`."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.core.legacy_names import LEGACY
from openinterpretability.core.legacy_names import cache_base as _cache_base
from openinterpretability.core.schemas import Pole

POLES: tuple[Pole, Pole] = ("positive", "negative")

# A unit: (layer, neuron, pole).
Unit = tuple[int, int, Pole]

ROTATION_CACHE_ENV = "OPENINTERPRETABILITY_ROTATION_CACHE"  # a folder, or "0" to turn the cache off

# The prefix of the string that seeds each rotation, by seed name. Issue #3699 changed the
# prefix on 2026-11-14. Sister rows written before it have ``rotation_seed: legacy`` (#9040).
ROTATION_SEEDS = {"current": "open-interpretability sisters", "legacy": f"{LEGACY} sisters"}


@dataclass(frozen=True)
class Match:
    """One pole of the other model and its Pearson correlation with the source pole."""

    layer: int
    neuron_idx: int
    pole: Pole
    pearson: float


def pole_columns(acts: torch.Tensor) -> torch.Tensor:
    """Convert ``[n, w]`` signed activations to ``[n, 2w]`` pole strengths, positive poles first.

    Args:
        acts: Signed MLP activation matrix of shape ``[n, w]``.

    Returns:
        Non-negative tensor of shape ``[n, 2w]`` holding positive then negative pole strengths.

    Examples:
        >>> pole_columns(torch.tensor([[2.0, -3.0]])).tolist()
        [[2.0, 0.0, 0.0, 3.0]]
    """
    return torch.cat([acts.clamp(min=0), (-acts).clamp(min=0)], dim=1)


def _unit(layer: int, column: int, width: int) -> Unit:
    """Map a ``pole_columns`` column index back to ``(layer, neuron_idx, pole)``.

    Args:
        layer: Zero-based transformer layer index.
        column: Column index in ``0 .. 2 * width - 1``.
        width: Number of MLP neurons in ``layer``.
    """
    return layer, column % width, POLES[column // width]


class Correlations:
    """Streaming Pearson correlation between ``P`` source series and target columns.

    The targets are every column of some matrices, one per layer. Each batch's sums are
    taken on the device in the inputs' dtype (MPS has no float64). The running totals are
    float64 on the CPU.

    Args:
        n_sources: Number of source series ``P`` tracked across batches.
    """

    def __init__(self, n_sources: int) -> None:
        self.n = 0
        self.sx = torch.zeros(n_sources, dtype=torch.float64)
        self.sxx = torch.zeros(n_sources, dtype=torch.float64)
        self.sy: dict[int, torch.Tensor] = {}
        self.syy: dict[int, torch.Tensor] = {}
        self.sxy: dict[int, torch.Tensor] = {}

    def add_sources(self, x: torch.Tensor) -> None:
        """Count one batch's ``[n, P]`` source rows; call once per batch.

        Args:
            x: Source strength matrix of shape ``[n, P]`` for the current batch.

        Examples:
            >>> c = Correlations(1)
            >>> c.add_sources(torch.tensor([[1.0], [2.0]]))
            >>> c.n
            2
        """
        self.n += x.shape[0]
        self.sx += x.sum(0).cpu().double()
        self.sxx += (x * x).sum(0).cpu().double()

    def add_targets(self, key: int, x: torch.Tensor, y: torch.Tensor) -> None:
        """Pair the batch's ``[n, P]`` sources with target ``key``'s ``[n, C]`` columns.

        Args:
            key: Integer key identifying the target layer or group.
            x: Source strength matrix of shape ``[n, P]``.
            y: Target strength matrix of shape ``[n, C]`` aligned with ``x``.

        Examples:
            >>> c = Correlations(1)
            >>> x = torch.tensor([[1.0], [2.0]])
            >>> c.add_sources(x)
            >>> c.add_targets(0, x, x)
            >>> round(float(c.pearson(0)[0, 0]), 4)
            1.0
        """
        xy = (x.to(y.dtype).T @ y).cpu().double()
        if key not in self.sxy:
            self.sxy[key] = torch.zeros_like(xy)
            self.sy[key] = torch.zeros(y.shape[1], dtype=torch.float64)
            self.syy[key] = torch.zeros(y.shape[1], dtype=torch.float64)
        self.sxy[key] += xy
        self.sy[key] += y.sum(0).cpu().double()
        self.syy[key] += (y * y).sum(0).cpu().double()

    def pearson(self, key: int) -> torch.Tensor:
        """Return ``[P, C]`` correlations with target ``key``, using 0 for constant series.

        Args:
            key: Integer key identifying the target layer or group.

        Returns:
            Float64 tensor of shape ``[P, C]`` clamped to ``[-1, 1]``.

        Examples:
            >>> c = Correlations(1)
            >>> x = torch.tensor([[0.0], [1.0], [2.0]])
            >>> c.add_sources(x)
            >>> c.add_targets(0, x, -x)
            >>> round(float(c.pearson(0)[0, 0]), 4)
            -1.0
        """
        n = max(self.n, 1)
        mx, my = self.sx / n, self.sy[key] / n
        cov = self.sxy[key] / n - mx[:, None] * my[None, :]
        var = (self.sxx / n - mx**2)[:, None] * (self.syy[key] / n - my**2)[None, :]
        denom = var.clamp(min=0).sqrt()
        return torch.where(denom > 1e-12, cov / denom, torch.zeros_like(cov)).clamp(-1, 1)


def _seed(model_name: str, layer: int, seed: str = "current") -> int:
    """Derive a deterministic 64-bit integer seed for one model and layer.

    Args:
        model_name: Canonical model identifier.
        layer: Zero-based transformer layer index.
        seed: Key into :data:`ROTATION_SEEDS` selecting the seed prefix.
    """
    text = ROTATION_SEEDS[seed]
    digest = hashlib.sha256(f"{text} {model_name} {layer}".encode()).digest()
    return int.from_bytes(digest[:8])


def rotation(model_name: str, layer: int, width: int, seed: str = "current") -> torch.Tensor:
    """Return a Haar-random orthogonal ``[width, width]`` matrix.

    It is the QR of a Gaussian, with signs fixed. It is seeded by model and layer, so a
    rerun draws the same one. ``seed`` names the seed's prefix in :data:`ROTATION_SEEDS`.
    The float64 QR takes minutes for a wide layer, so the result is cached on disk
    (:func:`rotation_cache`, issue #3646).

    Args:
        model_name: Canonical model identifier used to seed and name the cached matrix.
        layer: Zero-based transformer layer index.
        width: MLP width setting the square matrix size ``[width, width]``.
        seed: Key into :data:`ROTATION_SEEDS` selecting the seed prefix.

    Returns:
        Float32 orthogonal matrix of shape ``[width, width]``.

    Examples:
        >>> from unittest.mock import patch
        >>> with patch.dict(os.environ, {ROTATION_CACHE_ENV: "0"}):
        ...     m = rotation("tiny", 0, 4)
        >>> tuple(m.shape)
        (4, 4)
    """
    path = rotation_cache(model_name, layer, width, seed)
    if path is not None and path.exists():
        return torch.load(path, weights_only=True)
    generator = torch.Generator().manual_seed(_seed(model_name, layer, seed))
    q, r = torch.linalg.qr(torch.randn(width, width, generator=generator, dtype=torch.float64))
    signs = torch.sign(torch.diagonal(r))
    matrix = (q * signs).float()  # pragma: no mutate, equivalent: signs are 1 or -1
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(matrix, tmp)
        tmp.replace(path)  # atomic: a reader sees no file or a whole one
    return matrix


def rotation_cache(model_name: str, layer: int, width: int, seed: str = "current") -> Path | None:
    """Return where :func:`rotation` caches a matrix, or ``None`` when the cache is off.

    The folder is ``$OPENINTERPRETABILITY_ROTATION_CACHE``, else
    ``~/.cache/openinterpretability/rotations``. The value ``0`` turns the cache off. The name holds
    the torch version, because the QR's result could change with it. A float32 rotation takes width²
    × 4 bytes.

    Args:
        model_name: Canonical model identifier encoded into the cache filename.
        layer: Zero-based transformer layer index.
        width: MLP width encoded into the cache filename.
        seed: Key into :data:`ROTATION_SEEDS` selecting the seed prefix.

    Returns:
        Cache file path, or ``None`` when ``OPENINTERPRETABILITY_ROTATION_CACHE`` is ``"0"``.

    Examples:
        >>> from unittest.mock import patch
        >>> with patch.dict(os.environ, {ROTATION_CACHE_ENV: "0"}):
        ...     rotation_cache("tiny", 0, 4) is None
        True
    """
    folder = os.environ.get(ROTATION_CACHE_ENV)
    if folder == "0":
        return None
    root = Path(folder) if folder else _cache_base() / "rotations"
    number = _seed(model_name, layer, seed)
    name = f"{model_name.replace('/', '--')}--L{layer}--w{width}--seed{number}"
    return root / f"{name}--torch{torch.__version__}.pt"
