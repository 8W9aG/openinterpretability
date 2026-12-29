"""The directions of rank-1 LoRA adapters: their space, their top entries and their loading.

``scripts/lora_units.py`` uses these to write its unit files (#5166, #7022).
"""

from __future__ import annotations

import statistics

import torch

SPARSE_K = 32  # entries of |lora_A| that the sparse arm keeps (#7022)


def input_direction(lora_a: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """The direction of a ``gate_proj`` or ``up_proj`` adapter over ``mlp_in_normalized``.

    The adapter reads the norm's output, ``gain ⊙ x`` for the normalised input x. So its
    scalar ``lora_A · (gain ⊙ x)`` is the projection of x on ``gain ⊙ lora_A``.

    Args:
        lora_a: The adapter's ``lora_A``.
        gain: The weight of the norm before the MLP.

    Examples:
        >>> input_direction(torch.tensor([1.0, -2.0]), torch.tensor([3.0, 0.5])).tolist()
        [3.0, -1.0]
    """
    return lora_a.float() * gain.float()


def top_k(direction: torch.Tensor, k: int = SPARSE_K) -> torch.Tensor:
    """``direction`` with all but its ``k`` largest entries of ``|direction|`` set to zero.

    Args:
        direction: The adapter's ``lora_A``.
        k: How many entries to keep.

    Examples:
        >>> top_k(torch.tensor([0.1, -3.0, 0.2, 2.0]), 2).tolist()
        [0.0, -3.0, 0.0, 2.0]
    """
    keep = direction.abs().topk(min(k, len(direction))).indices
    out = torch.zeros_like(direction)
    out[keep] = direction[keep]
    return out


def loading(direction: torch.Tensor, verified: list[int]) -> dict:
    """How much of an adapter's ``|lora_A|`` sits on its layer's VERIFIED neurons.

    Each neuron's percentile is its rank by ``|lora_A|`` among the layer's neurons, from 0
    (smallest) to 1. Random neurons give a median of about 0.5.

    Args:
        direction: The adapter's ``lora_A`` over the layer's neurons.
        verified: The layer's neurons with a VERIFIED pole.

    Examples:
        >>> got = loading(torch.tensor([0.1, 3.0, 0.2, 2.0]), [1, 3])
        >>> got["median_percentile"], got["share_of_norm"]
        (0.8333, 0.9962)
    """
    mags = direction.abs()
    order = mags.argsort()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order))
    pct = [float(rank[i]) / (len(order) - 1) for i in verified]
    share = float((mags[verified] ** 2).sum() / (mags**2).sum()) if verified else None
    return {"verified": len(verified),
            "median_percentile": round(statistics.median(pct), 4) if pct else None,
            "share_of_norm": round(share, 4) if share is not None else None,
            "share_expected": round(len(verified) / len(order), 4)}  # fmt: skip
