"""Apply Gavish-Donoho hard thresholding (DG-Hard) to a base-to-instruct weight change (#7491).

Abro and Tahir (2026) keep only the singular values of each fine-tune weight change matrix
above the optimal hard threshold of Gavish and Donoho (2014). This script applies DG-Hard
to the base-to-instruct weight change of a model pair and tests the standing verified
explanations in the keep harness of ``scripts/random_delta_keep.py`` alongside:

* ``instruct``: the full instruct change.
* ``weight_average``: half the instruct change (WiSE-FT at alpha = 0.5).
* ``dg_hard``: singular values above the Gavish-Donoho threshold on every 2-D weight matrix
  with at least :data:`MIN_ENTRIES` entries; biases and norm scales take the instruct values.
* ``bulk_only``: the dropped bulk on those matrices, with instruct biases and norm scales.
* ``random_cut``: the same count of singular directions per matrix chosen uniformly at
  random without replacement, for each seed in :data:`SEEDS`, with instruct biases and norms.
* ``random_cut_matched_norm``: the same random singular directions rescaled per matrix to
  match the Frobenius norm kept by ``dg_hard``, with instruct biases and norm scales.

Each condition also records the mean next-token KL from the base model and from the instruct
model, plus top-1 next-token agreement with both, on :data:`KL_TOKENS` corpus tokens.

    uv run python scripts/spectral_cut_keep.py --base Qwen/Qwen2.5-1.5B --device mps \\
        --out papers/spectral-cut-keep/results.jsonl
"""

from __future__ import annotations

import gc
import json
import math
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from random_delta_keep import (  # noqa: E402
    base_rows,
    cached_readings,
    changed,
    first_position_activations,
    probe_activations,
    summary,
)
from weight_average_keep import KL_TOKENS, log_probs, token_kl  # noqa: E402

from openinterpretability.interference.keep import (  # noqa: E402
    SAMPLE_TOKENS,
    pearson,
    pole_max,
    sample_windows,
)

MIN_ENTRIES = 1024  # DG-Hard matrix scope: 2-D weight matrices with at least 1,024 entries
SEEDS = (0, 1, 2)
LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def mp_cdf(beta: float, x: float, steps: int = 400) -> float:
    """Cumulative distribution function of the Marchenko-Pastur law at ``x``.

    Integrates the density with Simpson's rule under the sine-squared change of variable
    ``t = bm + (bp - bm) * sin(phi)**2``, which removes the endpoint singularity at ``beta = 1``.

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
        """Transformed Marchenko-Pastur density at angle ``phi``."""
        s, c = math.sin(phi), math.cos(phi)
        if beta == 1.0:
            return (4.0 / math.pi) * c * c
        return (span * span * s * s * c * c) / (math.pi * beta * (bm + span * s * s))

    total = integrand(0.0) + integrand(phi_max)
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


def decompose_deltas(
    delta: dict[str, torch.Tensor],
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], list[dict]]:
    """Compute thin SVDs and per-parameter DG-Hard metadata for every parameter in ``delta``.

    Args:
        delta: Mapping from parameter name to ``W_instruct - W_base`` on the CPU.

    Returns:
        ``(svds, matrix_rows)`` where ``svds`` maps each in-scope matrix name to
        ``(U, s, Vh)`` and ``matrix_rows`` holds one summary dict per parameter.
    """
    svds: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    rows: list[dict] = []
    for name in sorted(delta):
        tensor = delta[name].float()
        layer, matrix_type = matrix_metadata(name)
        in_scope = is_matrix_in_scope(tensor)
        delta_norm = float(tensor.norm())
        if not in_scope:
            rows.append(
                {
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
            )
            continue
        u, s, vh = torch.linalg.svd(tensor, full_matrices=False)
        svds[name] = (u, s, vh)
        beta, omega, threshold, mask = dg_hard_threshold(s, tensor.shape[0], tensor.shape[1])
        kept_rank = int(mask.sum())
        full_rank = int(s.numel())
        median_sv = float(torch.quantile(s, 0.5))
        kept_norm = float(s[mask].norm()) if kept_rank > 0 else 0.0
        norm_share = kept_norm / delta_norm if delta_norm > 0 else 0.0
        energy_share = norm_share * norm_share
        rows.append(
            {
                "table": "matrix",
                "name": name,
                "layer": layer,
                "matrix_type": matrix_type,
                "shape": list(tensor.shape),
                "entries": int(tensor.numel()),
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
                "energy_share": round(energy_share, 6),
            }
        )
    return svds, rows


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


def build_change(
    delta: dict[str, torch.Tensor],
    svds: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    matrix_rows: list[dict],
    condition: str,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Construct the weight-change dictionary for one experimental condition.

    Args:
        delta: Full base-to-instruct weight differences.
        svds: Thin SVDs of in-scope 2-D matrices from :func:`decompose_deltas`.
        matrix_rows: Per-parameter metadata rows from :func:`decompose_deltas`.
        condition: One of ``instruct``, ``weight_average``, ``dg_hard``, ``bulk_only``,
            ``random_cut`` or ``random_cut_matched_norm``.
        seed: Random seed for ``random_cut`` and ``random_cut_matched_norm``.

    Returns:
        Mapping from parameter name to the change tensor to add to the base weights.

    Raises:
        ValueError: Unknown condition name or missing seed for a random condition.
    """
    if condition == "instruct":
        return {name: tensor for name, tensor in delta.items()}
    if condition == "weight_average":
        return {name: 0.5 * tensor for name, tensor in delta.items()}
    if condition not in ("dg_hard", "bulk_only", "random_cut", "random_cut_matched_norm"):
        raise ValueError(f"unknown condition {condition}")
    generator = None
    if condition in ("random_cut", "random_cut_matched_norm"):
        if seed is None:
            raise ValueError(f"{condition} requires a seed")
        generator = torch.Generator().manual_seed(seed)

    meta = {row["name"]: row for row in matrix_rows}
    out: dict[str, torch.Tensor] = {}
    for name in sorted(delta):
        info = meta[name]
        if not info["in_scope"]:
            out[name] = delta[name]
            continue
        u, s, vh = svds[name]
        k = info["kept_rank"]
        if condition == "dg_hard":
            indices = torch.arange(k, dtype=torch.long)
            out[name] = reconstruct_subset(u, s, vh, indices)
        elif condition == "bulk_only":
            indices = torch.arange(k, s.numel(), dtype=torch.long)
            out[name] = reconstruct_subset(u, s, vh, indices)
        else:
            perm = torch.randperm(s.numel(), generator=generator)
            indices = perm[:k]
            target = float(s[:k].norm()) if condition == "random_cut_matched_norm" else None
            out[name] = reconstruct_subset(u, s, vh, indices, target_norm=target)
    return out


def top1_agreement(ref_logp: torch.Tensor, changed_logp: torch.Tensor) -> float:
    """Fraction of tokens where ``changed_logp`` matches ``ref_logp``'s top-1 token.

    Args:
        ref_logp: Reference next-token log-probabilities, ``[..., vocabulary]``.
        changed_logp: Changed model's next-token log-probabilities in the same shape.

    Returns:
        Agreement rate in ``[0.0, 1.0]``, rounded to six decimal places.
    """
    agree = ref_logp.argmax(dim=-1) == changed_logp.argmax(dim=-1)
    return round(float(agree.float().mean()), 6)


def kl_metrics(
    base_logp: torch.Tensor, instruct_logp: torch.Tensor, changed_logp: torch.Tensor
) -> dict[str, float]:
    """Compute corpus next-token KL and top-1 agreement against both base and instruct models.

    Args:
        base_logp: Base model's log-probabilities.
        instruct_logp: Instruct model's log-probabilities.
        changed_logp: Changed model's log-probabilities.

    Returns:
        Dict with ``kl_from_base``, ``kl_from_instruct``, ``top1_agree_base`` and
        ``top1_agree_instruct``.
    """
    return {
        "kl_from_base": token_kl(base_logp, changed_logp),
        "kl_from_instruct": token_kl(instruct_logp, changed_logp),
        "top1_agree_base": top1_agreement(base_logp, changed_logp),
        "top1_agree_instruct": top1_agreement(instruct_logp, changed_logp),
    }


def median_pearson(rows: list[dict]) -> float | None:
    """Median Pearson correlation across reproducing poles in one condition's output rows.

    Args:
        rows: Rows returned by ``run_condition`` for one condition.

    Returns:
        Median Pearson ``r`` rounded to four decimal places, or ``None`` if unavailable.
    """
    vals = [
        r["pearson"]
        for r in rows
        if r.get("table") == "pole" and r.get("base_passes") and r.get("pearson") is not None
    ]
    return round(statistics.median(vals), 4) if vals else None


def load_model_verified_records(wiki_dir: Path, model: str) -> list:
    """Load standing verified neuron records for ``model`` without scanning other models.

    Args:
        wiki_dir: Registry wiki root containing ``experiments/`` and ``errata.jsonl``.
        model: Exact Hugging Face model identifier, such as ``Qwen/Qwen2.5-1.5B``.

    Returns:
        List of standing verified neuron audit records for ``model``.
    """
    from openinterpretability.builder.tree import build_tree
    from openinterpretability.builder.wiki import load_archive_paths
    from openinterpretability.core.errata import load_errata

    records = [record for _, record in load_archive_paths(wiki_dir, model=model)]
    out = []
    for node in build_tree(records, load_errata(wiki_dir)):
        if node.name != model:
            continue
        for layer in node.layers:
            for unit in layer.units:
                for standing in unit.standings.values():
                    if unit.is_neuron and standing.verified:
                        out.append(standing.lead.record)
    return out


def condition_plan(seeds: tuple[int, ...] = SEEDS) -> list[tuple[str, int | None]]:
    """Ordered list of ``(condition, seed)`` pairs to evaluate.

    Args:
        seeds: Random seeds for the two random-cut controls.

    Returns:
        Ordered list of ``(condition, seed)`` tuples.
    """
    return (
        [("instruct", None), ("weight_average", None), ("dg_hard", None), ("bulk_only", None)]
        + [("random_cut", s) for s in seeds]
        + [("random_cut_matched_norm", s) for s in seeds]
    )


def needs_first_position(records: list) -> bool:
    """True when at least one record lacks ``first_token_floor`` and has ``max_activation``.

    ``settle_cached`` only reads the vocabulary-wide first-position activations cache for
    such records, so skipping the vocabulary sweep when this returns ``False`` gives
    identical probe readings.

    Args:
        records: Standing verified records.

    Returns:
        Whether ``first_position_activations`` must be computed.
    """
    return any(
        r.submission.first_token_floor is None and bool(r.submission.max_activation)
        for r in records
    )


def _empty_device_cache(device: object) -> None:  # pragma: no cover - hardware cache helper
    """Release cached allocator blocks on MPS or CUDA without failing on CPU."""
    name = str(device)
    if name.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif name.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def batched_log_probs(model, batch: torch.Tensor) -> torch.Tensor:
    """Compute next-token log-probabilities one sequence at a time to bound peak GPU memory.

    Args:
        model: Causal language model.
        batch: Token-id tensor of shape ``[n, seq]``.

    Returns:
        Log-probability tensor matching ``weight_average_keep.log_probs(model, batch)``.
    """
    parts = [log_probs(model, batch[i : i + 1]) for i in range(batch.shape[0])]
    return torch.cat(parts, dim=0)


def _matrix_row_from_svd(
    name: str, shape: list[int], entries: int, delta_norm: float, s: torch.Tensor
) -> dict:
    """Build one in-scope ``matrix`` metadata row from singular values ``s``."""
    layer, matrix_type = matrix_metadata(name)
    beta, omega, threshold, mask = dg_hard_threshold(s, shape[0], shape[1])
    kept_rank = int(mask.sum())
    full_rank = int(s.numel())
    median_sv = float(torch.quantile(s, 0.5))
    kept_norm = float(s[mask].norm()) if kept_rank > 0 else 0.0
    norm_share = kept_norm / delta_norm if delta_norm > 0 else 0.0
    energy_share = norm_share * norm_share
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
        "energy_share": round(energy_share, 6),
    }


def prepare_svd_cache(base_model, other_model, cache_dir: Path) -> list[dict]:
    """Stream base weights, deltas and thin SVDs to ``cache_dir`` one parameter at a time.

    Keeps peak RAM proportional to a single matrix SVD rather than holding every SVD and
    full weight-difference copy in memory alongside the GPU model.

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
    for idx, name in enumerate(sorted(base_params)):
        base_t = base_params[name].detach().float().cpu()
        delta_t = other_params[name].detach().float().cpu() - base_t
        torch.save(base_t, cache_dir / f"base_{idx}.pt")
        torch.save(delta_t, cache_dir / f"delta_{idx}.pt")
        layer, matrix_type = matrix_metadata(name)
        in_scope = is_matrix_in_scope(delta_t)
        delta_norm = float(delta_t.norm())
        if not in_scope:
            rows.append(
                {
                    "table": "matrix",
                    "name": name,
                    "layer": layer,
                    "matrix_type": matrix_type,
                    "shape": list(delta_t.shape),
                    "entries": int(delta_t.numel()),
                    "in_scope": False,
                    "delta_norm": round(delta_norm, 6),
                    "kept_norm": round(delta_norm, 6),
                    "norm_share": 1.0 if delta_norm > 0 else 0.0,
                    "energy_share": 1.0 if delta_norm > 0 else 0.0,
                }
            )
        else:
            u, s, vh = torch.linalg.svd(delta_t, full_matrices=False)
            torch.save((u, s, vh), cache_dir / f"svd_{idx}.pt")
            rows.append(
                _matrix_row_from_svd(name, list(delta_t.shape), int(delta_t.numel()), delta_norm, s)
            )
            del u, s, vh
        del base_t, delta_t
    return rows


@contextmanager
def stream_condition_change(
    model,
    cache_dir: Path,
    matrix_rows: list[dict],
    condition: str,
    seed: int | None = None,
):
    """Apply one condition's weight change from ``cache_dir`` in place, then restore base weights.

    Produces the exact same parameter tensors and Frobenius norm as :func:`build_change`
    while holding only one reconstructed parameter tensor in memory at a time.

    Args:
        model: Base model whose parameters are modified in place and restored on exit.
        cache_dir: Directory populated by :func:`prepare_svd_cache`.
        matrix_rows: Per-parameter metadata rows returned by :func:`prepare_svd_cache`.
        condition: Condition name from :func:`build_change`.
        seed: Random seed for ``random_cut`` and ``random_cut_matched_norm``.

    Yields:
        Rounded Frobenius norm ``change_norm`` of the applied change.

    Raises:
        ValueError: Unknown condition name or missing seed for a random condition.
    """
    valid = (
        "instruct",
        "weight_average",
        "dg_hard",
        "bulk_only",
        "random_cut",
        "random_cut_matched_norm",
    )
    if condition not in valid:
        raise ValueError(f"unknown condition {condition}")
    generator = None
    if condition in ("random_cut", "random_cut_matched_norm"):
        if seed is None:
            raise ValueError(f"{condition} requires a seed")
        generator = torch.Generator().manual_seed(seed)

    params = dict(model.named_parameters())
    ordered = sorted(matrix_rows, key=lambda r: r["name"])
    norm_sq = 0.0
    try:
        with torch.no_grad():
            for idx, info in enumerate(ordered):
                name = info["name"]
                if condition == "instruct":
                    change_t = torch.load(cache_dir / f"delta_{idx}.pt", weights_only=True)
                elif condition == "weight_average":
                    change_t = 0.5 * torch.load(cache_dir / f"delta_{idx}.pt", weights_only=True)
                elif not info["in_scope"]:
                    change_t = torch.load(cache_dir / f"delta_{idx}.pt", weights_only=True)
                else:
                    u, s, vh = torch.load(cache_dir / f"svd_{idx}.pt", weights_only=True)
                    k = info["kept_rank"]
                    if condition == "dg_hard":
                        indices = torch.arange(k, dtype=torch.long)
                        change_t = reconstruct_subset(u, s, vh, indices)
                    elif condition == "bulk_only":
                        indices = torch.arange(k, s.numel(), dtype=torch.long)
                        change_t = reconstruct_subset(u, s, vh, indices)
                    else:
                        perm = torch.randperm(s.numel(), generator=generator)
                        indices = perm[:k]
                        target = (
                            float(s[:k].norm()) if condition == "random_cut_matched_norm" else None
                        )
                        change_t = reconstruct_subset(u, s, vh, indices, target_norm=target)
                    del u, s, vh
                norm_sq += float((change_t.double() ** 2).sum())
                param = params[name]
                param.data.add_(change_t.to(device=param.device, dtype=param.dtype))
                del change_t
        yield round(math.sqrt(norm_sq), 4)
    finally:
        with torch.no_grad():
            for idx, info in enumerate(ordered):
                param = params[info["name"]]
                base_t = torch.load(cache_dir / f"base_{idx}.pt", weights_only=True)
                param.data.copy_(base_t.to(device=param.device, dtype=param.dtype))
                del base_t
        _empty_device_cache(next(model.parameters()).device)


def collect_layer_columns(
    runner, batches: list[torch.Tensor], neurons_by_layer: dict[int, list[int]]
) -> dict[int, torch.Tensor]:
    """Read activations for every layer in ``neurons_by_layer`` in one sweep over ``batches``.

    Processes one sequence row at a time so peak device activation memory stays small on
    unified-memory machines. Each window's first token is excluded, matching
    ``interference.keep.layer_columns``.

    Args:
        runner: Model hook runner.
        batches: Corpus token-id batches from ``sample_windows``.
        neurons_by_layer: Mapping from layer index to sorted neuron indices.

    Returns:
        Mapping from layer index to float32 CPU tensor of shape ``[tokens, len(neurons)]``.
    """
    layers = sorted(neurons_by_layer)
    if not layers:
        return {}
    parts: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    for batch in batches:
        for row_idx in range(batch.shape[0]):
            window = batch[row_idx : row_idx + 1].to(runner.device)
            acts = runner.layer_activations({"input_ids": window}, layers)
            for layer in layers:
                neurons = neurons_by_layer[layer]
                parts[layer].append(
                    acts[layer][:, 1:, neurons].float().cpu().reshape(-1, len(neurons))
                )
            del acts
        _empty_device_cache(runner.device)
    return {layer: torch.cat(parts[layer]) for layer in layers}


def fast_base_columns(
    runner, batches: list[torch.Tensor], records: list
) -> dict[int, tuple[list[int], torch.Tensor]]:
    """Collect base-model corpus activations for all record layers in one forward sweep.

    Args:
        runner: Base model runner.
        batches: Corpus token-id batches from ``sample_windows``.
        records: Standing verified records.

    Returns:
        Mapping ``{layer: (sorted_neurons, columns)}``, matching ``base_columns``.
    """
    by_layer: dict[int, set[int]] = defaultdict(set)
    for record in records:
        ident = record.submission.identifier
        by_layer[ident.layer].add(ident.neuron_idx)
    ordered = {layer: sorted(neurons) for layer, neurons in sorted(by_layer.items())}
    cols = collect_layer_columns(runner, batches, ordered)
    return {layer: (ordered[layer], cols[layer]) for layer in ordered}


def fast_pole_stats(
    runner,
    batches: list[torch.Tensor],
    records: list,
    base: dict[int, tuple[list[int], torch.Tensor]],
) -> dict[str, dict]:
    """Compute pole activation scale ratios and Pearson correlations in one corpus sweep.

    Args:
        runner: Changed model runner.
        batches: Corpus token-id batches matching ``base``.
        records: Standing verified records.
        base: Base activations from :func:`fast_base_columns`.

    Returns:
        Mapping ``{slug: {"ratio", "pearson"}}``, matching ``pole_stats``.
    """
    ordered = {layer: neurons for layer, (neurons, _) in base.items()}
    changed_cols = collect_layer_columns(runner, batches, ordered)
    out: dict[str, dict] = {}
    for record in records:
        ident = record.submission.identifier
        neurons, a = base[ident.layer]
        col = neurons.index(ident.neuron_idx)
        b = changed_cols[ident.layer]
        top = pole_max(a[:, col], ident.pole)
        ratio = pole_max(b[:, col], ident.pole) / top if top > 0 else None
        out[ident.slug] = {"ratio": ratio, "pearson": pearson(a[:, col], b[:, col])}
    return out


def _evaluate_loaded_model(
    runner,
    batches: list[torch.Tensor],
    records: list,
    base: dict[int, tuple[list[int], torch.Tensor]],
    on_base: dict[str, dict],
    fields: dict,
    kl_batch: torch.Tensor,
    change_norm: float,
) -> tuple[list[dict], torch.Tensor]:
    """Measure keep rows and next-token log-probabilities on ``runner.model`` as loaded."""
    stats = fast_pole_stats(runner, batches, records, base)
    cache = probe_activations(runner, records)
    firsts = first_position_activations(runner, records) if needs_first_position(records) else {}
    rows: list[dict] = []
    for record in records:
        ident = record.submission.identifier
        s = stats[ident.slug]
        reading = cached_readings(runner, record, cache, firsts, s["ratio"] or 1.0)
        rows.append(
            {
                "table": "pole",
                **fields,
                "slug": ident.slug,
                "layer": ident.layer,
                "pole": ident.pole,
                **s,
                "changed": reading,
                "base_passes": on_base[ident.slug]["passes"],
                "keeps": on_base[ident.slug]["passes"] and reading["passes"],
            }
        )
    changed_logp = batched_log_probs(runner.model, kl_batch)
    return [summary(rows, **fields, change_norm=change_norm), *rows], changed_logp


def run_fast_condition(
    runner,
    batches: list[torch.Tensor],
    records: list,
    base: dict[int, tuple[list[int], torch.Tensor]],
    on_base: dict[str, dict],
    change: dict[str, torch.Tensor],
    fields: dict,
    kl_batch: torch.Tensor,
) -> tuple[list[dict], torch.Tensor]:
    """Run one condition's keep test and next-token log-probs inside a single weight edit.

    Args:
        runner: Base model runner whose weights are edited in place and restored.
        batches: Corpus token-id batches.
        records: Standing verified records.
        base: Base activations from :func:`fast_base_columns`.
        on_base: Base probe readings by slug.
        change: Weight-change dictionary to add to ``runner.model``.
        fields: Condition metadata copied into summary and pole rows.
        kl_batch: Token batch for corpus next-token log-probabilities.

    Returns:
        Tuple ``(rows, changed_logp)`` where ``rows`` starts with the summary row followed
        by one pole row per record.
    """
    norm = round(float(torch.sqrt(sum((t.double() ** 2).sum() for t in change.values()))), 4)
    with changed(runner.model, change):
        return _evaluate_loaded_model(
            runner, batches, records, base, on_base, fields, kl_batch, norm
        )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` as JSON lines to ``path``, creating parent directories.

    Args:
        path: Output JSONL path.
        rows: List of JSON-serialisable dicts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@click.command()
@click.option("--base", "base_name", required=True, help="Base model, e.g. Qwen/Qwen2.5-1.5B.")
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
def main(
    base_name: str, wiki_dir: Path, out: Path, device: str
) -> None:  # pragma: no cover - loads pretrained models and runs GPU forward passes
    """Run DG-Hard, weight average, instruct and random-cut keep tests on ``base_name``.

    Args:
        base_name: Base model name. Its instruct model is ``<base_name>-Instruct``.
        wiki_dir: Registry root holding the verified records.
        out: Output JSONL file path, updated after each condition.
        device: Torch device for the base model. The instruct model loads on CPU.
    """
    from openinterpretability.cli import _load_runner

    records = load_model_verified_records(wiki_dir, base_name)
    click.echo(f"Loaded {len(records)} verified records for {base_name}", err=True)

    with tempfile.TemporaryDirectory(prefix="spectral-cut-") as tmp:
        cache_dir = Path(tmp)
        click.echo("Computing thin SVDs and DG-Hard thresholds (streaming to disk)...", err=True)
        base_cpu = _load_runner(base_name, "cpu", "float32", None)
        other_cpu = _load_runner(f"{base_name}-Instruct", "cpu", "float32", None)
        matrix_rows = prepare_svd_cache(base_cpu.model, other_cpu.model, cache_dir)
        del base_cpu, other_cpu
        gc.collect()

        in_scope = [r for r in matrix_rows if r["in_scope"]]
        click.echo(
            f"SVD done: {len(in_scope)} matrices in scope, "
            f"total kept rank {sum(r['kept_rank'] for r in in_scope)} / "
            f"{sum(r['full_rank'] for r in in_scope)}",
            err=True,
        )

        runner = _load_runner(base_name, device, "float32", None)
        batches = sample_windows(runner.tokenizer)
        click.echo("Measuring base corpus activations and probes...", err=True)
        base = fast_base_columns(runner, batches, records)
        cache = probe_activations(runner, records)
        firsts = (
            first_position_activations(runner, records) if needs_first_position(records) else {}
        )
        on_base = {
            r.submission.identifier.slug: cached_readings(runner, r, cache, firsts) for r in records
        }
        del cache, firsts
        kl_batch = batches[0][: KL_TOKENS // batches[0].shape[-1]]
        base_logp = batched_log_probs(runner.model, kl_batch)
        with stream_condition_change(runner.model, cache_dir, matrix_rows, "instruct"):
            instruct_logp = batched_log_probs(runner.model, kl_batch)

        lines: list[dict] = list(matrix_rows) + base_rows(records, on_base, base_name)
        _write_jsonl(out, lines)
        click.echo("Base measurements written.", err=True)

        for condition, seed in condition_plan():
            click.echo(f"Running {condition} (seed={seed})...", err=True)
            fields = {
                "model": base_name,
                "condition": condition,
                "seed": seed,
                "sample_tokens": SAMPLE_TOKENS,
            }
            with stream_condition_change(
                runner.model, cache_dir, matrix_rows, condition, seed
            ) as change_norm:
                rows, changed_logp = _evaluate_loaded_model(
                    runner, batches, records, base, on_base, fields, kl_batch, change_norm
                )
            rows[0].update(kl_metrics(base_logp, instruct_logp, changed_logp))
            rows[0]["median_pearson"] = median_pearson(rows)
            lines += rows
            click.echo(json.dumps({k: v for k, v in rows[0].items() if k != "flipped"}), err=True)
            _write_jsonl(out, lines)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
