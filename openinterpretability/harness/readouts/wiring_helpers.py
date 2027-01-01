"""Projection, norm, read-point, and ranking helpers for :mod:`wiring`."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.wiring import WiringEdge
from openinterpretability.harness.hook_helpers import pre_mlp_norm_paths
from openinterpretability.harness.hooks import (
    NeuronHookRunner,
    _try_path,
)
from openinterpretability.harness.layout.write_directions import rmsnorm_scale
from openinterpretability.harness.runtime.memory import loaded

# A neuron's reads of its MLP input, by channel; the first set that resolves wins.
MLP_READ_PATHS = (
    {"gate": "mlp.gate_proj", "up": "mlp.up_proj"},  # Llama, Qwen2, Mistral, Gemma
    {"in": "mlp.c_fc"},  # GPT-2
    {"in": "mlp.dense_h_to_4h"},  # GPT-NeoX, Falcon
    {"in": "mlp.fc_in"},  # GPT-J
    {"in": "mlp.fc1"},  # Phi
    {"in": "fc1"},  # OPT
    {"in": "mlp.up_proj"},  # an ungated MLP named like Llama's
)
# Separate query/key/value projections; GPT-2 fuses them in ``attn.c_attn``.
QKV_PATHS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
FUSED_QKV_PATH = "attn.c_attn"  # GPT-2: [q | k | v]
INTERLEAVED_QKV_PATH = "attention.query_key_value"  # GPT-NeoX: [head][q | k | v]
PRE_ATTN_NORM_PATHS = (
    "input_layernorm",  # Llama, Qwen2, Mistral, Gemma, GPT-NeoX
    "ln_1",  # GPT-2, GPT-J
    "self_attn_layer_norm",  # OPT
)
QKV = ("q", "k", "v")


def _matrix(proj: nn.Module) -> torch.Tensor:
    """A projection's weight as ``[out, in]`` (transformers' Conv1D stores ``[in, out]``).

    Args:
        proj: Linear or Conv1D projection module whose weight matrix is read.
    """
    with loaded(proj):  # streamed: the weights are real only inside this block
        weight = proj.weight.detach().float()
    return weight if hasattr(proj, "in_features") else weight.T


def _project(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``proj(x)`` without running its hooks.

    Args:
        proj: Linear or Conv1D projection module to apply.
        x: Input activation tensor whose last dimension matches ``proj``'s input width.
    """
    with loaded(proj):
        weight = proj.weight if hasattr(proj, "in_features") else proj.weight.T
        return torch.nn.functional.linear(x, weight, proj.bias)


def _norm(block: nn.Module, paths: Sequence[str]) -> nn.Module | None:
    """Return the first norm module that resolves under ``block``, or ``None``.

    Args:
        block: Transformer block module to inspect.
        paths: Candidate dotted attribute paths checked in order.
    """
    for path in paths:
        module = _try_path(block, path)
        if isinstance(module, nn.Module):
            return module
    return None


def _fold(norm: nn.Module | None, rows: torch.Tensor, *, gain: bool = True) -> torch.Tensor:
    """Take read vectors ``[..., d]`` through ``norm`` back to the residual stream.

    That applies the gain (unless ``gain`` is False), then centring for LayerNorm. The
    per-token scale (1/σ) is dropped.

    Args:
        norm: Pre-layer norm module to fold back, or ``None`` if absent.
        rows: Read weight vectors of shape ``[..., d]`` in post-norm space.
        gain: Whether to multiply by ``norm.weight`` before LayerNorm centring.
    """
    rows = rows.float()
    with loaded(norm) if norm is not None else nullcontext():
        weight = getattr(norm, "weight", None) if gain else None
        if weight is not None:
            rows = rows * weight.detach().float().to(rows.device)
    if isinstance(norm, nn.LayerNorm):
        rows = rows - rows.mean(-1, keepdim=True)
    return rows


def _qkv_modules(block: nn.Module, n_heads: int) -> dict[str, tuple[nn.Module, object]] | None:
    """Each of q/k/v's projection, with its part of the output when they are fused.

    The part is a slice for GPT-2's ``[q | k | v]``. For GPT-NeoX, which interleaves
    them by head, it is the index of each head's rows, in head order.

    Args:
        block: Transformer block module whose attention projections are resolved.
        n_heads: Number of query attention heads in the block.
    """
    interleaved = _try_path(block, INTERLEAVED_QKV_PATH)
    if isinstance(interleaved, nn.Module):
        head = _matrix(interleaved).shape[0] // (3 * n_heads)
        starts = torch.arange(n_heads)[:, None] * 3 * head + torch.arange(head)[None, :]
        return {c: (interleaved, (starts + i * head).reshape(-1)) for i, c in enumerate(QKV)}
    fused = _try_path(block, FUSED_QKV_PATH)
    if isinstance(fused, nn.Module):
        width = _matrix(fused).shape[0] // 3
        return {c: (fused, slice(i * width, (i + 1) * width)) for i, c in enumerate(QKV)}
    modules = [_try_path(block, p) for p in QKV_PATHS]
    if all(isinstance(m, nn.Module) for m in modules):
        return {c: (m, None) for c, m in zip(QKV, modules, strict=True)}
    return None


def _per_head(values: torch.Tensor, part, head_dim: int, n_heads: int) -> torch.Tensor:
    """A projection's weight ``[out, in]`` or bias ``[out]`` as ``[n_heads, head_dim, ...]``.

    ``part`` selects the channel's rows of a fused projection, or is None. A key or value
    head that query heads share is repeated for each of them.

    Args:
        values: The projection's weight or bias.
        part: The channel's rows of a fused projection, or None.
        head_dim: The size of one head.
        n_heads: The number of query heads.
    """
    rows = values if part is None else values[part]  # pragma: no mutate, equivalent: same reshape
    heads = rows.reshape(-1, head_dim, *values.shape[1:])
    return heads.repeat_interleave(n_heads // heads.shape[0], dim=0)


def _head_outputs(runner: NeuronHookRunner, layer: int) -> torch.Tensor:
    """W_O per head, with a post-attention norm's gain: ``[n_heads, d_model, head_dim]``.

    Args:
        runner: Model runner supplying the layer's attention output projection.
        layer: Zero-based transformer layer index.
    """
    w_o = _matrix(runner.attn_out(layer))
    gain = runner.attn_write_gain(layer)
    w_o = w_o if gain is None else w_o * gain[:, None]
    return w_o.reshape(w_o.shape[0], runner.n_heads, -1).permute(1, 0, 2)


def _mlp_outputs(runner: NeuronHookRunner, layer: int) -> torch.Tensor:
    """Every neuron's write to the residual stream, as columns: ``[d_model, width]``.

    Args:
        runner: Model runner supplying the layer's down projection and post-MLP norm.
        layer: Zero-based transformer layer index.
    """
    w_out, gain = _matrix(runner.down_proj(layer)), runner.mlp_write_gain(layer)
    return w_out if gain is None else w_out * gain[:, None]


def _top(
    kind: str, scores: Sequence[tuple[int, torch.Tensor]], channels: Sequence[str], k: int
) -> list[WiringEdge]:
    """The ``k`` units of largest |weight| from ``(layer, [units, channels])`` blocks.

    Args:
        kind: Edge unit kind, such as ``"mlp_neuron"`` or ``"attn_head"``.
        scores: Sequence of ``(layer, tensor)`` pairs with shape ``[units, channels]``.
        channels: Channel names matching the last dimension of each score tensor.
        k: Maximum number of top-ranked edges to return.
    """
    if not scores:
        return []
    layers = torch.cat([torch.full((s.shape[0],), layer) for layer, s in scores])
    units = torch.cat([torch.arange(s.shape[0]) for _, s in scores])
    values = torch.cat([s.float().cpu() for _, s in scores])
    # Rank by each unit's largest-magnitude channel, keeping its sign and deterministic ties.
    pick = values.abs().argmax(-1, keepdim=True)  # pragma: no mutate, equivalent: 2-D tensor
    weight = values.gather(-1, pick).squeeze(-1)  # pragma: no mutate, equivalent: 2-D tensor
    order = weight.abs().argsort(descending=True, stable=True)[:k]
    named = len(channels) > 1 or channels[0] != ""
    return [
        WiringEdge(
            kind=kind,
            layer=int(layers[i]),
            index=int(units[i]),
            weight=round(float(weight[i]), 6),
            channels=(
                {c: round(float(v), 6) for c, v in zip(channels, values[i], strict=True)}
                if named
                else {}
            ),
        )
        for i in order.tolist()
    ]


def _read_vectors(read: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return how much a read ``[m, d]`` picks up of each vector in ``x`` ``[n, d]``.

    The result is signed for a vector read (``m = 1``), else the norm of what it reads.

    Args:
        read: Read matrix of shape ``[m, d]`` in residual space.
        x: Candidate write vectors of shape ``[n, d]`` to project onto ``read``.
    """
    projected = x @ read.T  # [n, m]
    return projected[:, 0] if read.shape[0] == 1 else projected.norm(dim=-1)


def _mlp_activations(runner: NeuronHookRunner, layer: int, x: torch.Tensor) -> torch.Tensor:
    """``layer``'s neuron activations for residual-stream inputs ``x`` ``[..., d_model]``.

    Args:
        runner: Model runner providing the layer's pre-MLP norm, MLP, and down projection.
        layer: Zero-based transformer layer index.
        x: Residual-stream activations of shape ``[..., d_model]`` entering the MLP block.
    """
    block = runner.layers[layer]
    norm = _norm(block, pre_mlp_norm_paths(block))
    captured: list[torch.Tensor] = []
    handle = runner.down_proj(layer).register_forward_pre_hook(
        lambda _m, args: captured.append(args[0])
    )
    try:
        runner.mlp(layer)(norm(x) if norm is not None else x)
    finally:
        handle.remove()
    return captured[-1]


def _mlp_read_point(runner: NeuronHookRunner, layer: int) -> nn.Module:
    """The module whose input is the residual stream ``layer``'s MLP reads.

    Args:
        runner: Model runner supplying the layer block and MLP module.
        layer: Zero-based transformer layer index.
    """
    block = runner.layers[layer]
    return _norm(block, pre_mlp_norm_paths(block)) or runner.mlp(layer)


def _attn_read_point(runner: NeuronHookRunner, layer: int) -> nn.Module:
    """Return the module whose input is the residual stream attention reads.

    For pre-norm blocks this is the pre-attention norm. For post-norm blocks such as OLMo 2
    it is the attention block itself.

    Args:
        runner: Model runner supplying the transformer layer block.
        layer: Zero-based transformer layer index.
    """
    block = runner.layers[layer]
    norm = _norm(block, PRE_ATTN_NORM_PATHS)
    if norm is not None:
        return norm
    if runner.attn_write_norm(layer) is not None:
        runner.attn_out(layer)  # resolves _attn_out_path
        parent, _, _ = runner._attn_out_path.rpartition(".")
        if parent:
            return _try_path(block, parent)
    raise ArchitectureNotSupportedError("Could not find the norm before attention")


def _scale_hooks(layers, norm_of, store: dict[int, torch.Tensor]) -> list:
    """Return ``(norm, pre_hook)`` pairs capturing per-token ``1 / rms(out)`` scales.

    Args:
        layers: Iterable of layer indices to inspect.
        norm_of: Callable returning a layer's post-sublayer norm, or ``None``.
        store: Mapping receiving each layer's float32 scale tensor.
    """
    hooks = []
    for i in layers:
        norm = norm_of(i)
        if norm is not None:
            hooks.append(
                (
                    norm,
                    lambda _m, args, i=i, n=norm: store.__setitem__(
                        i, rmsnorm_scale(n, args[0].detach())
                    ),
                )
            )
    return hooks
