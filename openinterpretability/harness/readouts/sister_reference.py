"""The sister search's reference from a formula, with no rotation (issue #8284).

A sister must beat the best correlation that its pole reaches with a pole of a random
rotation of the match's layer. Building that rotation costs memory, disk and time, so the
search estimates the reference from three numbers that one pass over the layer gives:

- ``c = Cov(x, a)``, the pole's covariance with each unit of the layer;
- ``var x``, the pole's variance;
- ``tr Σ``, the sum of the units' variances.

For a random unit vector ``r``, the unit ``r · a`` correlates with ``x`` at about
``(r · c) / sqrt(var x · tr Σ / w)`` in ``w`` dimensions. Over the ``w`` orthogonal units of
one rotation, the best absolute value is about ``M_w |c| / sqrt(var x · tr Σ)``.
``M_w`` is the expected maximum of ``w`` absolute standard normals. A pole keeps one sign of
its unit, which scales a correlation by :data:`KAPPA` for a Gaussian. On two model pairs,
the estimate ran 13–22% below the real rotation's value and changed no sister call
(``docs/analyses/rotation-formula.md``). So a row stores it as ``rotated_estimate``.
"""

from __future__ import annotations

import math
import statistics
from functools import lru_cache

import torch

KAPPA = 0.5 / math.sqrt(0.5 - 1 / (2 * math.pi))  # corr(x, relu(z)) / corr(x, z), Gaussian
DRAWS = 4000  # draws for M_w
SEED = 8284


@lru_cache(maxsize=64)
def max_abs_normal(width: int, draws: int = DRAWS, seed: int = SEED) -> float:
    """``M_w``: the expected maximum of ``width`` absolute standard normals, by simulation.

    Args:
        width: How many normals.
        draws: How many draws to average.
        seed: The generator's seed, so a rerun gives the same value.

    Returns:
        The mean of the maxima.

    >>> round(max_abs_normal(1, draws=20000), 1)
    0.8
    """
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for start in range(0, draws, 500):
        z = torch.randn(min(500, draws - start), width, generator=generator)
        total += float(z.abs().amax(dim=1).sum())
    return total / draws


def estimate(c_norm: float, var_x: float, trace: float, m_w: float) -> float:
    """The formula's rotated reference for one pole.

    Args:
        c_norm: ``|Cov(x, a)|`` over the layer's units.
        var_x: The pole's variance.
        trace: The sum of the layer's unit variances.
        m_w: ``M_w`` for the layer's width.

    Returns:
        ``KAPPA · M_w · |c| / sqrt(var x · tr Σ)``, capped at 1. It is 0 when a variance
        is 0.

    Examples:
        >>> round(estimate(1.0, 1.0, 1.0, 1.0), 4) == round(KAPPA, 4)
        True
        >>> estimate(1.0, 0.0, 1.0, 1.0), estimate(9.0, 1.0, 1.0, 1.0)
        (0.0, 1.0)
    """
    denom = math.sqrt(max(var_x * trace, 0.0))
    return min(KAPPA * m_w * c_norm / denom, 1.0) if denom > 0 else 0.0


class CovarianceSums:
    """Running sums of ``P`` poles against one layer's ``w`` raw activations.

    The batch sums are taken on the device, and the totals kept in float64 on the CPU, as
    :class:`~openinterpretability.harness.readouts.sisters.Correlations` does.
    """

    def __init__(self, n_poles: int) -> None:
        """Start empty sums.

        Args:
            n_poles: How many poles read the layer.
        """
        self.n = 0
        self.sx = torch.zeros(n_poles, dtype=torch.float64)
        self.sxx = torch.zeros(n_poles, dtype=torch.float64)
        self.sa: torch.Tensor | None = None
        self.saa: torch.Tensor | None = None  # pragma: no mutate, set with sa
        self.sxa: torch.Tensor | None = None  # pragma: no mutate, set with sa

    def add(self, x: torch.Tensor, a: torch.Tensor) -> None:
        """Count one batch: ``x`` is ``[n, P]`` pole strengths, ``a`` is ``[n, w]``.

        Args:
            x: The poles' strengths.
            a: The layer's raw activations at the same positions.

        Examples:
            >>> sums = CovarianceSums(1)
            >>> sums.add(torch.tensor([[1.0], [3.0]]), torch.tensor([[0.0, 2.0], [2.0, 2.0]]))
            >>> sums.n, sums.sxa.tolist()
            (2, [[6.0, 8.0]])
        """
        x = x.to(a.dtype)
        sa, saa, sxa = a.sum(0), (a * a).sum(0), x.T @ a
        if self.sa is None:
            self.sa, self.saa, self.sxa = (torch.zeros(t.shape, dtype=torch.float64)
                                           for t in (sa, saa, sxa))  # fmt: skip
        self.n += x.shape[0]
        self.sx += x.sum(0).cpu().double()
        self.sxx += (x * x).sum(0).cpu().double()
        self.sa += sa.cpu().double()
        self.saa += saa.cpu().double()
        self.sxa += sxa.cpu().double()

    def estimates(self) -> list[float]:
        """Each pole's estimated reference, in the order of its columns.

        Returns:
            One value per pole, all 0 before any batch.

        Examples:
            >>> sums = CovarianceSums(2)
            >>> sums.estimates()
            [0.0, 0.0]
            >>> sums.add(torch.tensor([[1.0, 5.0], [3.0, 5.0]]), torch.tensor([[0.0], [2.0]]))
            >>> [round(e, 2) for e in sums.estimates()]  # KAPPA · M_1; a constant pole gets 0
            [0.68, 0.0]
        """
        if self.sa is None or self.n == 0:  # pragma: no mutate, n = 1 gives 0 too
            return [0.0] * len(self.sx)
        n = self.n
        mx, ma = self.sx / n, self.sa / n
        var_x = (self.sxx / n - mx**2).clamp(min=0)
        cov = self.sxa / n - mx[:, None] * ma[None, :]
        trace = float((self.saa / n - ma**2).clamp(min=0).sum())
        m_w = max_abs_normal(len(ma))
        return [estimate(float(cov[i].norm()), float(var_x[i]), trace, m_w) for i in range(len(mx))]


def check_line(other: str, layer: int, real: list[float], estimates: list[float]) -> str:
    """The logged check of the estimated reference against one layer's real rotation.

    Args:
        other: The model whose layer was rotated.
        layer: The layer.
        real: Each pole's reference from the real rotation.
        estimates: Each pole's estimate, in the same order.

    Returns:
        One line: the poles, the median ratio of real to estimate and the largest gap.

    >>> check_line("m", 3, [0.2, 0.3], [0.1, 0.3])
    'check: m L3, 2 poles, real/estimate median 1.50, largest gap 0.100'
    """
    pairs = list(zip(real, estimates, strict=True))
    ratios = [r / e for r, e in pairs if e > 0]
    median = statistics.median(ratios) if ratios else math.nan
    gap = max((abs(r - e) for r, e in pairs), default=0.0)
    return (f"check: {other} L{layer}, {len(real)} poles, "
            f"real/estimate median {median:.2f}, largest gap {gap:.3f}")  # fmt: skip
