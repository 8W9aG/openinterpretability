"""Hook path constants, pole operations, and intervention helpers for :mod:`hooks`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import reduce
from typing import Any

import torch
from torch import nn

from openinterpretability.core.schemas import Histogram, Pole

# Probed in order; the first path that resolves on the model wins.
LAYER_PATHS = (
    "model.layers",  # Llama, Qwen2, Mistral, Gemma, Phi-3
    "transformer.h",  # GPT-2, GPT-J, Falcon
    "gpt_neox.layers",  # Pythia / GPT-NeoX
    "model.decoder.layers",  # OPT
    "transformer.layers",
    "layers",
)
DOWN_PROJ_PATHS = (
    "mlp.down_proj",  # Llama, Qwen2, Mistral, Gemma
    "mlp.c_proj",  # GPT-2
    "mlp.dense_4h_to_h",  # GPT-NeoX, Falcon
    "mlp.fc_out",  # GPT-J
    "mlp.fc2",  # Phi
    "fc2",  # OPT
    "feed_forward.w2",
)

# Attention output projection; its *input* is the concatenated head outputs
# [batch, seq, n_heads * head_dim], so head h is one contiguous slice of it.
ATTN_OUT_PATHS = (
    "self_attn.o_proj",  # Llama, Qwen2, Mistral, Gemma, Phi-3
    "attn.c_proj",  # GPT-2
    "attention.dense",  # GPT-NeoX
    "attn.out_proj",  # GPT-J
    "self_attn.out_proj",  # OPT
    "self_attention.dense",  # Falcon
)

# Normalisation feeding the MLP; dictionaries trained on TransformerLens activations read
# its input standardised without the gain and bias (``ln2.hook_normalized``).
PRE_MLP_NORM_PATHS = (
    "pre_feedforward_layernorm",  # Gemma 2/3 (whose post_attention_layernorm is not it)
    "post_attention_layernorm",  # Llama, Qwen2, Mistral, GPT-NeoX
    "ln_2",  # GPT-2
    "final_layer_norm",  # OPT
)

# Normalisation of the MLP's output before it joins the residual stream, where there is
# one; TransformerLens's ``hook_mlp_out``, which dictionaries reconstruct, is after it.
POST_MLP_NORM_PATHS = ("post_feedforward_layernorm",)  # Gemma 2/3, OLMo 2

# The same for the attention's output. Llama gives this name to its MLP's input norm, so it
# counts only in a block that also has a post-MLP norm.
POST_ATTN_NORM_PATHS = ("post_attention_layernorm",)  # Gemma 2/3, OLMo 2

# Final normalisation before the unembedding; its *input* is the final residual stream.
FINAL_NORM_PATHS = (
    "model.norm",  # Llama, Qwen2, Mistral, Gemma
    "transformer.ln_f",  # GPT-2, GPT-J, Falcon
    "gpt_neox.final_layer_norm",  # Pythia / GPT-NeoX
    "model.decoder.final_layer_norm",  # OPT
    "model.final_layernorm",  # Phi
)

Inputs = str | Sequence[str] | torch.Tensor | Mapping[str, torch.Tensor]


class _StopForward(Exception):
    """Raised from a hook to end a forward pass once what it needs has been captured."""


Intervention = Callable[[torch.Tensor], torch.Tensor | None]
# Receives a dictionary's input x at its site and the MLP output; may return a new output.
DictionaryIntervention = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None]


def _get_path(root: nn.Module, path: str) -> Any:
    """Resolve a dotted attribute ``path`` starting from ``root``.

    Args:
        root: Module to start attribute lookup from.
        path: Dotted attribute chain to traverse on ``root``.
    """
    return reduce(getattr, path.split("."), root)


def _try_path(root: nn.Module, path: str) -> Any | None:
    """Resolve a dotted attribute ``path`` from ``root``, or return ``None`` if absent.

    Args:
        root: Module to start attribute lookup from.
        path: Dotted attribute chain to probe on ``root``.
    """
    try:
        return _get_path(root, path)
    except AttributeError:
        return None


def pre_mlp_norm_paths(block: nn.Module) -> tuple[str, ...]:
    """Return candidate input norms for the MLP in a decoder block.

    OLMo 2 normalises the attention output before adding the residual.
    Its MLP reads the sum directly.

    Args:
        block: Decoder layer whose MLP reads the residual stream.

    Returns:
        Paths in lookup order, or an empty tuple for a direct residual input.

    Examples:
        >>> pre_mlp_norm_paths(nn.Module()) == PRE_MLP_NORM_PATHS
        True
    """
    if _try_path(block, "self_attn.config.model_type") == "olmo2":
        return ()
    return PRE_MLP_NORM_PATHS


def _pre_hook(fn: Intervention):
    """Wrap ``fn`` as a PyTorch forward pre-hook on the first positional input.

    Args:
        fn: Intervention callback that receives and optionally replaces the input tensor.
    """

    def hook(_module, args):
        """Run ``fn`` on the first positional tensor argument of a module call.

        Args:
            _module: Hooked PyTorch module.
            args: Positional inputs passed into the module.
        """
        replaced = fn(args[0])
        return None if replaced is None else (replaced, *args[1:])

    return hook


def _post_hook(fn: Intervention):
    """Wrap ``fn`` as a PyTorch forward hook on a module's output tensor.

    Args:
        fn: Intervention callback that receives and optionally replaces the output tensor.
    """

    def hook(_module, _args, output):
        """Run ``fn`` on the output tensor returned by a module call.

        Args:
            _module: Hooked PyTorch module.
            _args: Positional inputs passed into the module.
            output: Output tensor produced by the module.
        """
        return fn(output)

    return hook


def ablate_head(head: int, head_dim: int, value: torch.Tensor | None = None) -> Intervention:
    """Return a ``head_interventions`` callback that replaces one head's output slice.

    Args:
        head: Zero-based attention head index to overwrite.
        head_dim: Width of each head's slice in the concatenated head output tensor.
        value: Replacement tensor for the slice, or ``None`` to zero the head.

    Returns:
        Intervention callback that replaces ``head``'s slice in ``z``.

    Examples:
        >>> import torch
        >>> fn = ablate_head(1, 2)
        >>> fn(torch.ones(1, 1, 4)).tolist()
        [[[1.0, 1.0, 0.0, 0.0]]]
    """

    def intervene(z: torch.Tensor) -> torch.Tensor:
        """Clone ``z`` and overwrite the target head's slice with ``value`` or zero.

        Args:
            z: Concatenated head outputs ``[batch, seq, n_heads * head_dim]``.
        """
        z = z.clone()
        span = slice(head * head_dim, (head + 1) * head_dim)
        z[..., span] = 0 if value is None else value.to(z.dtype)
        return z

    return intervene


def ablate_pole(neuron_idx: int, pole: Pole) -> Intervention:
    """Return an ``interventions`` callback that zeroes one neuron's ``pole``.

    The opposite pole of ``neuron_idx`` stays intact.

    Args:
        neuron_idx: Coordinate of the MLP neuron to edit.
        pole: Sign side (``"positive"`` or ``"negative"``) to zero out.

    Returns:
        Intervention callback that removes ``pole`` from ``neuron_idx``.

    Examples:
        >>> import torch
        >>> fn = ablate_pole(0, "positive")
        >>> fn(torch.tensor([[2.0, 3.0], [-4.0, 5.0]])).tolist()
        [[0.0, 3.0], [-4.0, 5.0]]
    """

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Clone ``act`` and subtract the selected pole component from ``neuron_idx``.

        Args:
            act: MLP intermediate activations ``[batch, seq, d_mlp]``.
        """
        act = act.clone()
        act[..., neuron_idx] = act[..., neuron_idx] - isolate_pole(act[..., neuron_idx], pole)
        return act

    return intervene


def isolate_pole(act: torch.Tensor, pole: Pole) -> torch.Tensor:
    """Return only the signed component of ``act`` belonging to ``pole``.

    Args:
        act: Raw neuron activation tensor.
        pole: Sign side (``"positive"`` or ``"negative"``) to keep.

    Returns:
        Tensor with the opposite pole clamped to zero, preserving the sign of ``pole``.

    Examples:
        >>> import torch
        >>> isolate_pole(torch.tensor([-2.0, 3.0]), "negative").tolist()
        [-2.0, 0.0]
    """
    return torch.clamp(act, min=0) if pole == "positive" else torch.clamp(act, max=0)


def pole_strength(act: torch.Tensor, pole: Pole) -> torch.Tensor:
    """Return the non-negative strength of ``pole`` so larger always means more active.

    Args:
        act: Raw neuron activation tensor.
        pole: Sign side (``"positive"`` or ``"negative"``) to measure.

    Returns:
        Non-negative tensor of magnitudes for ``pole``.

    Examples:
        >>> import torch
        >>> pole_strength(torch.tensor([-2.0, 3.0]), "positive").tolist()
        [0.0, 3.0]
    """
    return torch.clamp(act, min=0) if pole == "positive" else -torch.clamp(act, max=0)


def replace_pole(target: torch.Tensor, source: torch.Tensor, pole: Pole) -> torch.Tensor:
    """Swap ``target``'s ``pole`` component for ``source``'s, leaving the other pole intact.

    Args:
        target: Activation tensor to modify.
        source: Activation tensor supplying the replacement ``pole`` component.
        pole: Sign side (``"positive"`` or ``"negative"``) to replace.

    Returns:
        Tensor combining ``target``'s opposite pole with ``source``'s ``pole``.

    Examples:
        >>> import torch
        >>> replace_pole(torch.tensor([-1.0, 2.0]), torch.tensor([-5.0, 6.0]), "positive").tolist()
        [-1.0, 6.0]
    """
    return target - isolate_pole(target, pole) + isolate_pole(source, pole)


def logits_of(output: Any) -> torch.Tensor:
    """Return the logits tensor from a model output, or ``output`` itself if it is a tensor.

    Args:
        output: Hugging Face model output object or raw logits tensor.

    Returns:
        Logits tensor from ``output``.

    Examples:
        >>> import torch
        >>> logits_of(torch.tensor([1.0, 2.0])).tolist()
        [1.0, 2.0]
    """
    return output.logits if hasattr(output, "logits") else output


def _recorders(cache: dict, layers: Sequence[int], stop: bool = False) -> dict[int, Intervention]:
    """Return interventions that copy each of ``layers``' activations into ``cache``.

    With ``stop``, the deepest layer then ends the forward pass.

    Args:
        cache: Dictionary populated with detached activation clones per layer.
        layers: Layer indices whose MLP intermediate activations to capture.
        stop: Whether to abort the forward pass after the deepest layer in ``layers``.
    """
    last = max(layers) if stop else None

    def recorder(layer: int) -> Intervention:
        """Build a capture callback bound to ``layer``.

        Args:
            layer: Zero-based transformer layer index to record.
        """

        def record(act: torch.Tensor) -> None:
            """Store a detached clone of ``act`` and raise ``_StopForward`` if ``layer`` is last.

            Args:
                act: MLP intermediate activations captured at ``layer``.
            """
            # Clone detached activations so in-place edits or early stop never alter cache entries.
            cache[layer] = act.detach().clone()
            if layer == last:
                raise _StopForward

        return record

    return {layer: recorder(layer) for layer in layers}


def activation_histogram(values: Sequence[float], bins: int = 30) -> Histogram:
    """Build a ``bins``-bin histogram over ``values``.

    Args:
        values: Scalar activation or strength readings to bin.
        bins: Number of uniform-width histogram bins.

    Returns:
        Histogram with ``bins + 1`` rounded bin edges and ``bins`` integer counts.

    Examples:
        >>> hist = activation_histogram([0.0, 1.0, 2.0], bins=2)
        >>> hist.counts
        [1, 2]
    """
    tensor = torch.tensor(list(values) or [0.0], dtype=torch.float32)
    low, high = float(tensor.min()), float(tensor.max())
    if high <= low:
        high = low + 1e-6
    counts = torch.histc(tensor, bins=bins, min=low, max=high)
    edges = torch.linspace(low, high, bins + 1)
    return Histogram(
        bin_edges=[round(float(e), 6) for e in edges],
        counts=[int(c) for c in counts],
    )
