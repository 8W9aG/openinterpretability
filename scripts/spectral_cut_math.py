"""Gavish-Donoho hard thresholding and SVD streaming helpers for spectral_cut_keep (#7491).

Provides exact Marchenko-Pastur median integration and optimal hard thresholding.
Streams thin SVDs to disk and reconstructs DG-Hard, bulk and random-cut edits.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch

MIN_ENTRIES = 1024  # DG-Hard matrix scope: 2-D weight matrices with at least 1,024 entries
LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
VALID_CONDITIONS = (
    "instruct",
    "weight_average",
    "dg_hard",
    "bulk_only",
    "random_cut",
    "random_cut_matched_norm",
)


def empty_device_cache(device: object) -> None:  # pragma: no cover - hardware cache helper
    """Release cached allocator blocks on MPS or CUDA without failing on CPU.

    Args:
        device: Torch device or device name string.
    """
    name = str(device)
    if name.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif name.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def mp_cdf(beta: float, x: float, steps: int = 400) -> float:
    """Cumulative distribution function of the Marchenko-Pastur law at ``x``.

    Integrates the density with Simpson's rule under ``t = bm + (bp - bm) * sin(phi)**2``.
    This substitution removes the endpoint singularity at ``beta = 1``.

    Args:
        beta: Aspect ratio ``min(m, n) / max(m, n)`` in ``(0, 1]``.
        x: Evaluation point.
        steps: Even number of Simpson subintervals.

    Returns:
        CDF value in ``[0.0, 1.0]``.

    Raises:
        ValueError: ``beta`` is outside ``(0, 1]``.
    """
    if not 0.0 < beta <= 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    root = math.sqrt(beta)
    bm, bp = (1.0 - root) ** 2, (1.0 + root) ** 2
    if x <= bm:
        return 0.0
    if x >= bp:
        return 1.0
    span = bp - bm
    phi_max = math.asin(math.sqrt((x - bm) / span))
    n = steps if steps % 2 == 0 else steps + 1
    h = phi_max / n

    def integrand(phi: float) -> float:
        """Transformed Marchenko-Pastur density at angle ``phi``.

        Args:
            phi: Integration angle in ``[0, phi_max]``.
        """
        s, c = math.sin(phi), math.cos(phi)
        if beta == 1.0:
            return (4.0 / math.pi) * c * c
        return (span * span * s * s * c * c) / (math.pi * beta * (bm + span * s * s))

    total = integrand(0.0) + integrand(phi_max)
    # Apply composite Simpson weights (4 on odd steps, 2 on even steps) across [0, phi_max].
    for k in range(1, n):
        total += (4.0 if k % 2 else 2.0) * integrand(k * h)
    return min(1.0, max(0.0, total * h / 3.0))


@lru_cache(maxsize=64)
def mp_median(beta: float) -> float:
    """Median of the Marchenko-Pastur distribution with aspect ratio ``beta``.

    Args:
        beta: Aspect ratio ``min(m, n) / max(m, n)`` in ``(0, 1]``.

    Returns:
        Median of the Marchenko-Pastur law, computed by 60 steps of bisection.

    Raises:
        ValueError: ``beta`` is outside ``(0, 1]``.
    """
    if not 0.0 < beta <= 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    root = math.sqrt(beta)
    lo, hi = (1.0 - root) ** 2, (1.0 + root) ** 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mp_cdf(beta, mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@lru_cache(maxsize=64)
def gavish_donoho_omega(beta: float) -> float:
    """Optimal hard-threshold multiplier ``omega(beta)`` for unknown noise level.

    Uses the exact ratio ``lambda_star(beta) / sqrt(mp_median(beta))`` from Gavish and
    Donoho (2014).

    Args:
        beta: Aspect ratio ``min(m, n) / max(m, n)`` in ``(0, 1]``.

    Returns:
        Multiplier ``omega(beta)`` that scales the median singular value to the threshold.
    """
    lam = math.sqrt(
        2.0 * (beta + 1.0)
        + 8.0 * beta / ((beta + 1.0) + math.sqrt(beta * beta + 14.0 * beta + 1.0))
    )
    return lam / math.sqrt(mp_median(beta))


def is_matrix_in_scope(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` is a 2-D weight matrix with at least :data:`MIN_ENTRIES` entries.

    Args:
        tensor: A model parameter tensor.

    Returns:
        Whether DG-Hard cuts this parameter instead of keeping its instruct value.
    """
    return tensor.ndim == 2 and tensor.numel() >= MIN_ENTRIES


def matrix_metadata(name: str) -> tuple[int | None, str]:
    """Parse layer index and short matrix type from a parameter name.

    Args:
        name: Parameter name from ``named_parameters()``.

    Returns:
        ``(layer, matrix_type)`` where ``layer`` is ``None`` for non-block parameters.
    """
    match = LAYER_RE.search(name)
    layer = int(match.group(1)) if match else None
    parts = name.split(".")
    if parts[-1] == "weight" and len(parts) >= 2:
        return layer, parts[-2]
    if parts[-1] == "bias" and len(parts) >= 2:
        return layer, f"{parts[-2]}.bias"
    return layer, parts[-1]


def dg_hard_threshold(
    singular_values: torch.Tensor, rows: int, cols: int
) -> tuple[float, float, float, torch.Tensor]:
    """Compute the Gavish-Donoho threshold and kept mask for one matrix's singular values.

    Args:
        singular_values: 1-D tensor of singular values of the weight change matrix.
        rows: Number of rows of the matrix.
        cols: Number of columns of the matrix.

    Returns:
        ``(beta, omega, threshold, mask)`` where ``mask`` is True for ``s > threshold``.
    """
    beta = min(rows, cols) / max(rows, cols)
    omega = gavish_donoho_omega(beta)
    median_sv = float(torch.quantile(singular_values.float(), 0.5))
    threshold = omega * median_sv
    mask = singular_values > threshold
    return beta, omega, threshold, mask


def optimal_shrinkage(singular_values: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Shrink one matrix's singular values with the optimal shrinker for Frobenius error.

    The shrinker of Gavish and Donoho is for a matrix with unit noise and aspect ratio
    ``beta``. Above the bulk edge ``1 + sqrt(beta)``, it maps ``y`` to
    ``sqrt((y^2 - beta - 1)^2 - 4 beta) / y``. Below the edge, it gives 0. The noise level comes from the median singular
    value, as in :func:`dg_hard_threshold`.

    Args:
        singular_values: 1-D tensor of singular values of the weight change matrix.
        rows: Number of rows of the matrix.
        cols: Number of columns of the matrix.

    Returns:
        The shrunk singular values, in the same order and precision.
    """
    beta = min(rows, cols) / max(rows, cols)
    s = singular_values.double()
    noise = float(torch.quantile(s, 0.5)) / math.sqrt(mp_median(beta))
    if noise == 0.0:  # no bulk to remove: at least half of the change's directions are empty
        return singular_values.clone()
    y = s / noise
    inside = ((y**2 - beta - 1.0) ** 2 - 4.0 * beta).clamp(min=0.0)
    shrunk = torch.where(y > 1.0 + math.sqrt(beta), inside.sqrt() / y.clamp(min=1e-12), 0.0)
    return (shrunk * noise).to(singular_values.dtype)


def _out_of_scope_row(name: str, tensor: torch.Tensor, delta_norm: float) -> dict:
    """Build one out-of-scope ``matrix`` metadata row for a bias or norm parameter.

    Args:
        name: Full parameter name.
        tensor: Weight-change tensor for the parameter.
        delta_norm: Precomputed float64 Frobenius norm of ``tensor``.
    """
    layer, matrix_type = matrix_metadata(name)
    return {
        "table": "matrix",
        "name": name,
        "layer": layer,
        "matrix_type": matrix_type,
        "shape": list(tensor.shape),
        "entries": int(tensor.numel()),
        "in_scope": False,
        "delta_norm": round(delta_norm, 6),
        "kept_norm": round(delta_norm, 6),
        "norm_share": 1.0 if delta_norm > 0 else 0.0,
        "energy_share": 1.0 if delta_norm > 0 else 0.0,
    }


def _matrix_row_from_svd(
    name: str, shape: list[int], entries: int, delta_norm: float, s: torch.Tensor
) -> dict:
    """Build one in-scope ``matrix`` metadata row from singular values ``s``.

    Args:
        name: Full parameter name.
        shape: Matrix dimensions ``[rows, cols]``.
        entries: Total element count of the matrix.
        delta_norm: Precomputed float64 Frobenius norm of the matrix change.
        s: Singular values of the matrix change in descending order.
    """
    layer, matrix_type = matrix_metadata(name)
    beta, omega, threshold, mask = dg_hard_threshold(s, shape[0], shape[1])
    kept_rank = int(mask.sum())
    full_rank = int(s.numel())
    # Accumulate kept norm in float64 to avoid float32 drift on large matrices such as embed_tokens.
    median_sv = float(torch.quantile(s, 0.5))
    kept_norm = float(s[mask].double().norm()) if kept_rank > 0 else 0.0
    norm_share = kept_norm / delta_norm if delta_norm > 0 else 0.0
    return {
        "table": "matrix",
        "name": name,
        "layer": layer,
        "matrix_type": matrix_type,
        "shape": shape,
        "entries": entries,
        "in_scope": True,
        "beta": round(beta, 6),
        "omega": round(omega, 6),
        "median_sv": round(median_sv, 6),
        "threshold": round(threshold, 6),
        "max_sv": round(float(s[0]), 6),
        "full_rank": full_rank,
        "kept_rank": kept_rank,
        "rank_share": round(kept_rank / full_rank, 6),
        "delta_norm": round(delta_norm, 6),
        "kept_norm": round(kept_norm, 6),
        "norm_share": round(norm_share, 6),
        "energy_share": round(norm_share * norm_share, 6),
    }


def reconstruct_subset(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    indices: torch.Tensor,
    target_norm: float | None = None,
) -> torch.Tensor:
    """Reconstruct a rank-reduced matrix from selected singular indices.

    Args:
        u: Left singular vectors ``[m, r]``.
        s: Singular values ``[r]``.
        vh: Right singular vectors ``[r, n]``.
        indices: 1-D integer tensor of singular indices to keep.
        target_norm: Optional Frobenius norm to rescale the reconstructed matrix to.

    Returns:
        Reconstructed float32 matrix of shape ``[m, n]``.
    """
    if indices.numel() == 0:
        return torch.zeros((u.shape[0], vh.shape[1]), dtype=torch.float32)
    chosen_s = s[indices]
    if target_norm is not None:
        current = float(chosen_s.norm())
        if current > 0.0:
            chosen_s = chosen_s * (target_norm / current)
    return (u[:, indices] * chosen_s) @ vh[indices, :]


def _validate_condition(condition: str, seed: int | None) -> torch.Generator | None:
    """Validate condition name and return a seeded generator for random-cut conditions.

    Args:
        condition: Condition name in :data:`VALID_CONDITIONS`.
        seed: Random seed required for ``random_cut`` and ``random_cut_matched_norm``.
    """
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"unknown condition {condition}")
    if condition in ("random_cut", "random_cut_matched_norm"):
        if seed is None:
            raise ValueError(f"{condition} requires a seed")
        return torch.Generator().manual_seed(seed)
    return None


def _reconstruct_from_svd(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    kept_rank: int,
    condition: str,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Build one in-scope matrix change from its SVD factors for a spectral condition.

    Args:
        u: Left singular vectors.
        s: Singular values.
        vh: Right singular vectors.
        kept_rank: Number of singular directions above the DG-Hard threshold.
        condition: Spectral condition name.
        generator: Seeded generator for random-cut conditions, or ``None``.
    """
    if condition == "dg_hard":
        return reconstruct_subset(u, s, vh, torch.arange(kept_rank, dtype=torch.long))
    if condition == "bulk_only":
        return reconstruct_subset(u, s, vh, torch.arange(kept_rank, s.numel(), dtype=torch.long))
    indices = torch.randperm(s.numel(), generator=generator)[:kept_rank]
    target = float(s[:kept_rank].norm()) if condition == "random_cut_matched_norm" else None
    return reconstruct_subset(u, s, vh, indices, target_norm=target)


def prepare_svd_cache(base_model, other_model, cache_dir: Path) -> list[dict]:
    """Stream base weights, deltas and thin SVDs to ``cache_dir`` one parameter at a time.

    Args:
        base_model: Base model whose parameters provide the reference weights.
        other_model: Instruct model with matching parameter names.
        cache_dir: Directory where ``base_<i>.pt``, ``delta_<i>.pt`` and ``svd_<i>.pt``
            files are written.

    Returns:
        Sorted list of per-parameter ``matrix`` metadata rows matching :func:`decompose_deltas`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_params = dict(base_model.named_parameters())
    other_params = dict(other_model.named_parameters())
    rows: list[dict] = []
    # Stream one parameter at a time so peak RAM never holds all 197 SVDs simultaneously.
    for idx, name in enumerate(sorted(base_params)):
        base_t = base_params[name].detach().float().cpu()
        delta_t = other_params[name].detach().float().cpu() - base_t
        torch.save(base_t, cache_dir / f"base_{idx}.pt")
        torch.save(delta_t, cache_dir / f"delta_{idx}.pt")
        delta_norm = float(delta_t.double().norm())
        if not is_matrix_in_scope(delta_t):
            rows.append(_out_of_scope_row(name, delta_t, delta_norm))
        else:
            u, s, vh = torch.linalg.svd(delta_t, full_matrices=False)
            torch.save((u, s, vh), cache_dir / f"svd_{idx}.pt")
            rows.append(
                _matrix_row_from_svd(name, list(delta_t.shape), int(delta_t.numel()), delta_norm, s)
            )
            del u, s, vh
        del base_t, delta_t
    return rows


def _load_condition_tensor(
    cache_dir: Path,
    idx: int,
    info: dict,
    condition: str,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Load or reconstruct one parameter's change tensor from ``cache_dir``.

    Args:
        cache_dir: Directory populated by :func:`prepare_svd_cache`.
        idx: Sorted parameter index.
        info: Parameter metadata row.
        condition: Condition name in :data:`VALID_CONDITIONS`.
        generator: Seeded generator for random-cut conditions, or ``None``.
    """
    if condition == "instruct":
        return torch.load(cache_dir / f"delta_{idx}.pt", weights_only=True)
    if condition == "weight_average":
        return 0.5 * torch.load(cache_dir / f"delta_{idx}.pt", weights_only=True)
    if not info["in_scope"]:
        return torch.load(cache_dir / f"delta_{idx}.pt", weights_only=True)
    u, s, vh = torch.load(cache_dir / f"svd_{idx}.pt", weights_only=True)
    return _reconstruct_from_svd(u, s, vh, info["kept_rank"], condition, generator)


@contextmanager
def stream_condition_change(
    model,
    cache_dir: Path,
    matrix_rows: list[dict],
    condition: str,
    seed: int | None = None,
):
    """Apply one condition's weight change from ``cache_dir`` in place, then restore base weights.

    Args:
        model: Base model whose parameters are modified in place and restored on exit.
        cache_dir: Directory populated by :func:`prepare_svd_cache`.
        matrix_rows: Per-parameter metadata rows returned by :func:`prepare_svd_cache`.
        condition: Condition name in :data:`VALID_CONDITIONS`.
        seed: Random seed for ``random_cut`` and ``random_cut_matched_norm``.

    Yields:
        Rounded Frobenius norm ``change_norm`` of the applied change.
    """
    generator = _validate_condition(condition, seed)
    params = dict(model.named_parameters())
    ordered = sorted(matrix_rows, key=lambda r: r["name"])
    norm_sq = 0.0
    try:
        with torch.no_grad():
            for idx, info in enumerate(ordered):
                change_t = _load_condition_tensor(cache_dir, idx, info, condition, generator)
                norm_sq += float((change_t.double() ** 2).sum())
                param = params[info["name"]]
                param.data.add_(change_t.to(device=param.device, dtype=param.dtype))
                del change_t
        yield round(math.sqrt(norm_sq), 4)
    finally:
        # Restore exact saved base tensors rather than subtracting changes to avoid float32 drift.
        with torch.no_grad():
            for idx, info in enumerate(ordered):
                param = params[info["name"]]
                base_t = torch.load(cache_dir / f"base_{idx}.pt", weights_only=True)
                param.data.copy_(base_t.to(device=param.device, dtype=param.dtype))
                del base_t
        empty_device_cache(next(model.parameters()).device)
