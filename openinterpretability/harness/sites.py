"""Where a sparse dictionary reads its input and writes its output in the model.

A ``dictionary_interventions`` entry of :meth:`NeuronHookRunner.hooks` is ``(site, fn)``.
The hooks read the dictionary's input x at ``site`` (see ``DictionaryProfile``). Then
they call ``fn(x, out)`` with what the dictionary reconstructs, which ``fn`` may replace.
That is the MLP's write to the residual stream: the down projection's output, or the
norm after it where there is one. For a residual-stream SAE, it is the residual stream
after the layer.
"""

from __future__ import annotations

from contextlib import suppress

import torch
from torch import nn

from openinterpretability.core.schemas import DictionarySite
from openinterpretability.harness.hooks import (
    DictionaryIntervention,
    Inputs,
    NeuronHookRunner,
    _StopForward,
)


def normalize_without_affine(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return what ``norm`` makes of ``x`` before its gain and bias, in float32.

    For LayerNorm, ``x`` is standardised. For RMSNorm, it is divided by its root mean
    square.

    Args:
        norm: Normalization module supplying epsilon and norm type.
        x: Input activation tensor normalized along its last dimension.

    Returns:
        Normalized float32 tensor with the same shape as ``x``.

    Examples:
        >>> normalize_without_affine(nn.LayerNorm(2), torch.tensor([[1.0, 3.0]])).round(
        ...     decimals=2
        ... ).tolist()
        [[-1.0, 1.0]]
    """
    eps = getattr(norm, "eps", None) or getattr(norm, "variance_epsilon", None) or 1e-6
    x = x.float()
    if isinstance(norm, nn.LayerNorm):
        return torch.nn.functional.layer_norm(x, x.shape[-1:], eps=eps)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _residual_hook(fn: DictionaryIntervention):
    """Build a layer forward hook for a ``resid_post`` dictionary intervention.

    Args:
        fn: Intervention callback receiving ``(x, out)`` and returning a replacement or ``None``.
    """

    def residual(_module, _args, out):
        """Apply ``fn`` to the residual-stream tensor while preserving tuple outputs.

        Args:
            _module: Hooked transformer layer module.
            _args: Positional input arguments to the layer.
            out: Layer output tensor or tuple whose first entry is the residual stream.
        """
        hidden = out[0] if isinstance(out, tuple) else out
        replaced = fn(hidden, hidden)
        if replaced is None:
            return None
        return (replaced, *out[1:]) if isinstance(out, tuple) else replaced

    return residual


def _record_hook(seen: list[torch.Tensor], norm: nn.Module | None):
    """Build a pre-hook that records a dictionary input tensor before the MLP.

    Args:
        seen: Stack receiving the recorded input tensor during the forward pass.
        norm: Optional normalization module applied without affine parameters.
    """

    def record(_module, args):
        """Append the hooked module's input tensor to ``seen``.

        Args:
            _module: Hooked MLP or pre-MLP normalization module.
            args: Positional input arguments whose first element is the activation tensor.
        """
        seen.append(args[0] if norm is None else normalize_without_affine(norm, args[0]))

    return record


def _output_hook(site: DictionarySite, seen: list[torch.Tensor], fn: DictionaryIntervention):
    """Build a forward hook on the MLP write that invokes ``fn(x, out)``.

    Args:
        site: Dictionary input site name.
        seen: Stack holding the previously recorded input tensor for non-``mlp_out`` sites.
        fn: Intervention callback receiving ``(x, out)``.
    """

    def output(_module, _args, out):
        """Call ``fn`` with the site input and the MLP write tensor.

        Args:
            _module: Hooked MLP output module.
            _args: Positional input arguments to the module.
            out: MLP write tensor added to the residual stream.
        """
        return fn(out if site == "mlp_out" else seen.pop(), out)

    return output


def site_hooks(
    runner: NeuronHookRunner, layer: int, site: DictionarySite, fn: DictionaryIntervention
) -> list:
    """Return the hooks for one ``dictionary_interventions`` entry.

    They read x at ``site``, then call ``fn(x, out)`` on the MLP's write to the residual
    stream. For ``resid_post``, ``out`` is the residual stream after the layer, which is
    also x.

    Args:
        runner: Model runner whose modules receive the forward hooks.
        layer: Zero-based transformer layer index to hook.
        site: Named hook point where the dictionary reads its input ``x``.
        fn: Intervention callback receiving ``(x, out)`` and returning a replacement or ``None``.

    Returns:
        List of registered PyTorch hook handles to remove after the pass.

    Raises:
        ValueError: When ``site`` is not a known dictionary site name.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(layers=[nn.Linear(2, 2)])
        >>> handles = site_hooks(runner, 0, "resid_post", lambda x, out: None)
        >>> len(handles)
        1
        >>> [h.remove() for h in handles]
        [None]
    """
    # Residual-stream SAEs read and replace the layer's output directly in one hook.
    if site == "resid_post":
        return [runner.layers[layer].register_forward_hook(_residual_hook(fn))]
    seen: list[torch.Tensor] = []
    handles = []
    if site in ("resid_mid", "mlp_in", "mlp_in_normalized"):
        norm = runner.mlp_norm(layer) if site == "mlp_in_normalized" else None
        module = runner.mlp(layer) if site == "mlp_in" else runner.mlp_norm(layer)
        handles.append(module.register_forward_pre_hook(_record_hook(seen, norm)))
    elif site == "mlp_hidden":
        handles.append(runner.down_proj(layer).register_forward_pre_hook(_record_hook(seen, None)))
    elif site != "mlp_out":
        raise ValueError(f"unknown dictionary site {site!r}")
    handles.append(runner.mlp_write(layer).register_forward_hook(_output_hook(site, seen, fn)))
    return handles


@torch.no_grad()
def dictionary_io(
    runner: NeuronHookRunner, inputs: Inputs, layer: int, site: DictionarySite
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a dictionary's input at ``site`` and the output that it reconstructs.

    Both are ``[batch, seq, d]`` (see :func:`site_hooks`). The forward pass stops there.

    Args:
        runner: Model runner executing the partial forward pass.
        inputs: Encoded model inputs passed to ``run_with_interventions``.
        layer: Zero-based transformer layer index to capture.
        site: Named hook point where the dictionary reads its input ``x``.

    Returns:
        Tuple ``(x, out)`` of detached tensors captured at ``site`` and the MLP write.

    Examples:
        >>> from types import SimpleNamespace
        >>> def run(inp, dictionary_interventions):
        ...     _, fn = dictionary_interventions[0]
        ...     fn(inp, inp + 1.0)
        >>> x, out = dictionary_io(
        ...     SimpleNamespace(run_with_interventions=run), torch.zeros(1, 2, 2), 0, "resid_post"
        ... )
        >>> (tuple(x.shape), float(out.sum()))
        ((1, 2, 2), 4.0)
    """
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []

    def capture(x: torch.Tensor, out: torch.Tensor) -> None:
        """Clone the captured input and output tensors and stop the forward pass.

        Args:
            x: Dictionary input tensor at ``site``.
            out: Model output tensor reconstructed by the dictionary.
        """
        captured.append((x.detach().clone(), out.detach().clone()))
        raise _StopForward

    with suppress(_StopForward):
        runner.run_with_interventions(inputs, dictionary_interventions={layer: (site, capture)})
    return captured[-1]
