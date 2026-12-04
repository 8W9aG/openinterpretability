"""The attention kernel for passes that take gradients (#8774)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def exact_attention_grads(device: torch.device) -> Iterator[None]:
    """Use SDPA's math kernel in the block, when gradients are on and ``device`` is CUDA.

    The fused CUDA kernels of SDPA give wrong gradients for pythia-70m (#8774): the
    attributions of ``explain`` change sign. Their forward values are correct. The forward
    pass selects the kernel, and the backward pass uses the same kernel, so the block must
    contain the forward pass. With no gradients, or on another device, the block is not
    changed.

    Args:
        device: The device that the model runs on.

    Yields:
        Nothing. The kernel choice applies until the block ends.

    Example:
        >>> import torch
        >>> with exact_attention_grads(torch.device("cuda")):
        ...     torch.backends.cuda.flash_sdp_enabled()
        False
        >>> with exact_attention_grads(torch.device("cpu")):
        ...     torch.backends.cuda.flash_sdp_enabled()
        True
    """
    if not torch.is_grad_enabled() or device.type != "cuda":
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        yield
