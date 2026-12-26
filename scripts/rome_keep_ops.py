"""Pure math and resume helpers for scripts/rome_keep.py (#5167, #6949)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch


def rome_update(weight, bias, cov, key, value) -> tuple[torch.Tensor, torch.Tensor]:
    """ROME's rank-one update: ``(Λ, u)`` such that ``(W + Λuᵀ)k* + b = v*``.

    Args:
        weight: The output matrix W, ``[d_model, hidden]``.
        bias: Its bias b, ``[d_model]``.
        cov: The second moment C of the hidden activations, ``[hidden, hidden]``.
        key: k*, ``[hidden]``.
        value: v*, ``[d_model]``.

    Returns:
        Λ, ``[d_model]``, and u = C⁻¹k*, ``[hidden]``.
    """
    u = torch.linalg.solve(cov, key)
    lam = (value - weight @ key - bias) / (u @ key)
    return lam, u


def random_rank_one(lam, u, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian Λ′ and u′ with the norms of ``lam`` and ``u``, so ``‖Λ′u′ᵀ‖ = ‖Λuᵀ‖``.

    Args:
        lam: Λ of the edit.
        u: u of the edit.
        seed: The seed of the draw.

    Returns:
        Random rank-one factors ``(Λ′, u′)`` on the devices and dtypes of ``lam`` and ``u``.
    """
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(lam.shape, generator=generator, dtype=torch.float64)
    b = torch.randn(u.shape, generator=generator, dtype=torch.float64)
    lam_norm, u_norm = float(lam.norm()), float(u.norm())
    return (
        (a / a.norm() * lam_norm).to(lam.dtype).to(lam.device),
        (b / b.norm() * u_norm).to(u.dtype).to(u.device),
    )


def alignment(w_in, gain, lam) -> float:
    """|cos| of a neuron's input weights with Λ as its layer norm scales it.

    Args:
        w_in: The neuron's input weights, ``[d_model]``.
        gain: The gain of the layer norm that feeds the MLP, ``[d_model]``.
        lam: Λ, the direction that the edit adds to the residual stream.

    Returns:
        Absolute cosine similarity between ``w_in`` and ``gain * lam``.
    """
    scaled = gain * lam
    return float((w_in @ scaled).abs() / (w_in.norm() * scaled.norm()).clamp_min(1e-30))


def u_loading(u: torch.Tensor, neurons: list[int]) -> dict:
    """How u loads on ``neurons``: the percentile of each one's |u_j| among all the layer's.

    Args:
        u: u of the edit, ``[hidden]``.
        neurons: The VERIFIED neurons of the edit layer.

    Returns:
        The median percentile, 0.5 for neurons that load as a random set would, and the
        percentiles themselves.
    """
    ranks = u.abs().argsort().argsort().float() / (len(u) - 1)
    got = [round(float(ranks[n]), 4) for n in neurons]
    return {
        "median_percentile": round(statistics.median(got), 4) if got else None,
        "percentiles": got,
    }


def stacked(change: dict[str, torch.Tensor], name: str, lam, u) -> dict[str, torch.Tensor]:
    """``change`` with the rank-one change ``Λuᵀ`` added to the weight ``name``.

    Args:
        change: The changes so far, by parameter name. It is not changed.
        name: The parameter that the new edit changes.
        lam: Λ of the new edit.
        u: u of the new edit.

    Returns:
        A new mapping with the sum of the old change and the new edit.
    """
    edit = torch.outer(lam, u).cpu()
    return {**change, name: change[name] + edit if name in change else edit}


def finished(lines: list[dict]) -> set[tuple[str, object]]:
    """The ``(condition, fact)`` of each condition that ``lines`` has a summary row for.

    Args:
        lines: The rows written so far.

    Returns:
        Set of completed ``(condition, fact)`` keys.
    """
    return {(r["condition"], r["fact"]) for r in lines if r["table"] == "summary"}


def resumed(lines: list[dict], out: Path) -> list[dict]:
    """The rows already in ``out``, or ``lines`` when ``out`` does not exist yet.

    A run that stops can start again, and it then skips the facts that ``out`` holds.

    Args:
        lines: The base rows of a new run.
        out: The JSONL file of the run.

    Returns:
        Parsed JSONL rows from ``out`` if present, otherwise ``lines``.
    """
    if not out.exists():
        return lines
    return [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
