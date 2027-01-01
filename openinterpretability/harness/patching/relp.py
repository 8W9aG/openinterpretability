"""RelP: a backward pass with linear stand-ins for the nonlinearities (#3582).

Arora, Wu, Steinhardt and Schwettmann (arXiv 2601.22594) attribute with one backward
pass in which each nonlinearity acts as a fixed linear map:

- Each RMSNorm keeps its denominator fixed.
- Each MLP activation keeps its factor ``act(x) / x`` fixed (for SiLU, the sigmoid).
- Each gated product ``act(gate) * up`` splits its gradient by the LRP half rule: each
  of the two factors gets half.
- Each attention layer keeps its attention weights fixed, so only the values carry
  gradient.

:func:`relp_backward` adds forward hooks that make these changes. The forward values
do not change. Only the gradients change. It supports the Llama layout (Llama, Qwen2,
Qwen3, Mistral): a gated MLP with ``act_fn`` and ``up_proj``, and attention with
separate ``q_proj`` and ``k_proj``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hook_helpers import _try_path
from openinterpretability.harness.hooks import NeuronHookRunner


def _straight(value: torch.Tensor, surrogate: torch.Tensor) -> torch.Tensor:
    """Return a tensor with the value of ``value`` and the gradient of ``surrogate``.

    Args:
        value: Tensor whose forward value is kept.
        surrogate: Tensor of the same shape whose gradient is used.

    Examples:
        >>> x = torch.tensor([2.0], requires_grad=True)
        >>> y = _straight(x.detach() * 5, 3 * x)
        >>> y.sum().backward()
        >>> float(y.detach()), float(x.grad)
        (10.0, 3.0)
    """
    return value.detach() + (surrogate - surrogate.detach())


def _frozen_norm(module: nn.Module, args: tuple, out: torch.Tensor) -> torch.Tensor:
    """Forward hook: the RMSNorm's output, with its denominator fixed in the gradient.

    Args:
        module: RMSNorm with ``weight`` and ``variance_epsilon`` or ``eps``.
        args: Positional inputs; ``args[0]`` is the hidden state.
        out: The module's output.
    """
    x = args[0]
    eps = getattr(module, "variance_epsilon", None)
    eps = module.eps if eps is None else eps
    inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).detach()
    return _straight(out, module.weight * (x.float() * inv).to(x.dtype))


def _frozen_gate(_module: nn.Module, args: tuple, out: torch.Tensor) -> torch.Tensor:
    """Forward hook on ``act_fn``: the factor ``act(x) / x`` fixed, and half the gradient.

    At ``x == 0`` the factor is 0.5, the limit of SiLU's and GELU's.

    Args:
        _module: The activation module (unused).
        args: Positional inputs; ``args[0]`` is the gate pre-activation.
        out: The activation's output.
    """
    x = args[0]
    factor = torch.where(x == 0, 0.5, out.float() / x.float()).to(x.dtype).detach()
    return _straight(out, 0.5 * x * factor)


def _half(_module: nn.Module, _args: tuple, out: torch.Tensor) -> torch.Tensor:
    """Forward hook on ``up_proj``: the same output, with half the gradient.

    Args:
        _module: The up projection (unused).
        _args: Positional inputs (unused).
        out: The projection's output.
    """
    return _straight(out, 0.5 * out)


def _detached(_module: nn.Module, _args: tuple, out: torch.Tensor) -> torch.Tensor:
    """Forward hook on ``q_proj`` and ``k_proj``: no gradient, so attention weights are fixed.

    Args:
        _module: The projection (unused).
        _args: Positional inputs (unused).
        out: The projection's output.
    """
    return out.detach()


def _relp_hooks(runner: NeuronHookRunner) -> list[tuple[nn.Module, object]]:
    """Return each ``(module, hook)`` pair that RelP needs on ``runner``'s model.

    Args:
        runner: Hook runner wrapping a model with the Llama layout.

    Raises:
        ArchitectureNotSupportedError: When a layer has no gated MLP with ``act_fn`` and
            ``up_proj``, or no attention with ``q_proj`` and ``k_proj``.
    """
    pairs: list[tuple[nn.Module, object]] = []
    for i, layer in enumerate(runner.layers):
        parts = {path: _try_path(layer, path) for path in _PATHS}
        missing = [path for path, module in parts.items() if module is None]
        if missing:
            raise ArchitectureNotSupportedError(
                f"RelP needs the Llama layout; layer {i} has no {', '.join(missing)}"
            )
        pairs += [(parts["mlp.act_fn"], _frozen_gate), (parts["mlp.up_proj"], _half)]
        pairs += [(parts["self_attn.q_proj"], _detached), (parts["self_attn.k_proj"], _detached)]
    for module in runner.model.modules():
        if type(module).__name__.endswith("RMSNorm"):
            pairs.append((module, _frozen_norm))
    return pairs


_PATHS = ("mlp.act_fn", "mlp.up_proj", "self_attn.q_proj", "self_attn.k_proj")


@contextmanager
def relp_backward(runner: NeuronHookRunner) -> Iterator[None]:
    """In the block, a backward pass through ``runner``'s model gives RelP's gradients.

    The forward values stay the same. The hooks are removed when the block ends, also
    after an error. A model without the Llama layout gets ``ArchitectureNotSupportedError``
    from :func:`_relp_hooks`, before any hook is added.

    Args:
        runner: Hook runner wrapping a model with the Llama layout.

    Yields:
        Nothing.

    Examples:
        A stub runner with no layers and one RMSNorm gets one hook, only in the block:

        >>> from types import SimpleNamespace
        >>> norm = nn.RMSNorm(4)
        >>> runner = SimpleNamespace(layers=[], model=norm)
        >>> with relp_backward(runner):
        ...     len(norm._forward_hooks)
        1
        >>> len(norm._forward_hooks)
        0
    """
    handles = [module.register_forward_hook(hook) for module, hook in _relp_hooks(runner)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
