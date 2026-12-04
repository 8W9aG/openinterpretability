"""A unit's top upstream and downstream connections, from weights and from activations.

The weights reading is virtual weights (Elhage et al., 2021). The activations reading is
attribution patching on prompts where the unit fires (Syed et al., 2023).
:class:`~openinterpretability.core.wiring.Wiring` defines each number.

Every unit is described the same way, by where it reads the residual stream and what it
writes back (:class:`Target`):

* a neuron pole reads its MLP's input (``gate``/``up``, or ``in``) and writes ``w_out``;
* a dictionary feature reads its dictionary's input site with its encoder row. It writes
  its decoder row into the MLP's write to the residual stream. (A residual-stream SAE's
  latent reads and writes the residual stream after its layer.)
* an attention head reads its layer's attention input through ``q``, ``k`` and ``v`` and
  writes a subspace, ``W_O``.

Both readings are direct: they cover the residual-stream path from one unit's write to
another's read, not paths through units in between.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.wiring import Wiring, WiringEdge
from openinterpretability.harness.hooks import (
    PRE_MLP_NORM_PATHS,
    NeuronHookRunner,
    _try_path,
    isolate_pole,
    pole_strength,
)
from openinterpretability.harness.memory import loaded
from openinterpretability.harness.sites import normalize_without_affine
from openinterpretability.harness.units import FeatureUnit, HeadUnit, NeuronUnit, Unit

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

Site = Literal["attn_in", "mlp_in", "mlp_out", "resid_post"]


def _matrix(proj: nn.Module) -> torch.Tensor:
    """A projection's weight as ``[out, in]`` (transformers' Conv1D stores ``[in, out]``)."""
    with loaded(proj):  # streamed: the weights are real only inside this block
        weight = proj.weight.detach().float()
    return weight if hasattr(proj, "in_features") else weight.T


def _project(proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``proj(x)`` without running its hooks."""
    with loaded(proj):
        weight = proj.weight if hasattr(proj, "in_features") else proj.weight.T
        return torch.nn.functional.linear(x, weight, proj.bias)


def _norm(block: nn.Module, paths: Sequence[str]) -> nn.Module | None:
    for path in paths:
        module = _try_path(block, path)
        if isinstance(module, nn.Module):
            return module
    return None


def _fold(norm: nn.Module | None, rows: torch.Tensor, *, gain: bool = True) -> torch.Tensor:
    """Take read vectors ``[..., d]`` through ``norm`` back to the residual stream.

    That applies the gain (unless ``gain`` is False), then centring for LayerNorm. The
    per-token scale (1/σ) is dropped.
    """
    rows = rows.float()
    with loaded(norm) if norm is not None else nullcontext():
        weight = getattr(norm, "weight", None) if gain else None
        if weight is not None:
            rows = rows * weight.detach().float().to(rows.device)
    if isinstance(norm, nn.LayerNorm):
        rows = rows - rows.mean(-1, keepdim=True)
    return rows


def mlp_reads(runner: NeuronHookRunner, layer: int) -> dict[str, torch.Tensor]:
    """``{channel: [width, d_model]}``, each neuron's read of the MLP input, norm folded in."""
    block = runner.layers[layer]
    for paths in MLP_READ_PATHS:
        modules = {c: _try_path(block, p) for c, p in paths.items()}
        if all(isinstance(m, nn.Module) for m in modules.values()):
            norm = _norm(block, PRE_MLP_NORM_PATHS)
            return {c: _fold(norm, _matrix(m)) for c, m in modules.items()}
    raise ArchitectureNotSupportedError(
        f"Could not find the MLP input projection under {runner.layer_path}[{layer}]"
    )


def _qkv_modules(block: nn.Module, n_heads: int) -> dict[str, tuple[nn.Module, object]] | None:
    """Each of q/k/v's projection, with its part of the output when they are fused.

    The part is a slice for GPT-2's ``[q | k | v]``. For GPT-NeoX, which interleaves
    them by head, it is the index of each head's rows, in head order.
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


def attention_reads(runner: NeuronHookRunner, layer: int) -> dict[str, torch.Tensor] | None:
    """Return ``{"q"|"k"|"v": [n_heads, head_dim, d_model]}``, with the input norm folded in.

    Keys and values are repeated across the query heads that share them. ``None`` when
    the architecture's attention isn't supported.
    """
    block = runner.layers[layer]
    try:
        n, hd = runner.n_heads, runner.head_dim(layer)
    except ArchitectureNotSupportedError:
        return None
    modules = _qkv_modules(block, n)
    if modules is None:
        return None
    norm = _norm(block, PRE_ATTN_NORM_PATHS)
    reads = {}
    for c, (module, part) in modules.items():
        reads[c] = _fold(norm, _per_head(_matrix(module), part, hd, n))
    return reads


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
    """W_O per head: ``[n_heads, d_model, head_dim]``."""
    w_o = _matrix(runner.attn_out(layer))
    return w_o.reshape(w_o.shape[0], runner.n_heads, -1).permute(1, 0, 2)


def _has_attention(runner: NeuronHookRunner) -> bool:
    try:
        runner.attn_out(0)
    except ArchitectureNotSupportedError:
        return False
    return attention_reads(runner, 0) is not None


# -- what a unit reads and writes ---------------------------------------------------------


@dataclass
class Target:
    """Where a unit reads and writes, in the terms both readings need.

    ``reads`` are residual-space read matrices ``[m, d]`` by channel (``m = 1`` for a
    vector). ``write`` is ``[d]`` (a direction) or ``[d, h]`` (a head's subspace). It reads
    at ``site`` of ``layer``. It writes after that layer's attention (heads) or MLP.
    ``strength`` maps the residual stream at its read point ``[b, seq, d]`` to strength
    ``[b, seq]``. It is ``None`` for a head, which runs the model's attention instead.
    ``written`` maps the clean pass's captures to its write ``[b, seq, d]``.
    """

    layer: int
    site: Site
    reads: dict[str, torch.Tensor]
    write: torch.Tensor
    strength: Callable[[torch.Tensor], torch.Tensor] | None
    written: Callable[[dict], torch.Tensor]
    head: int | None = None
    mean_output: torch.Tensor | None = None

    @property
    def writes_after_attention(self) -> bool:
        """True for a head, which writes after its layer's attention, not its MLP."""
        return self.site == "attn_in"


def target_of(runner: NeuronHookRunner, unit: Unit) -> Target:
    """Where ``unit`` reads and writes; raises TypeError for an unknown kind of unit."""
    if isinstance(unit, NeuronUnit):
        return _neuron_target(runner, unit)
    if isinstance(unit, FeatureUnit):
        return _feature_target(runner, unit)
    if isinstance(unit, HeadUnit):
        return _head_target(runner, unit)
    raise TypeError(f"no wiring for {type(unit).__name__}")


def _neuron_target(runner: NeuronHookRunner, unit: NeuronUnit) -> Target:
    layer, idx, pole = unit.ident.layer, unit.ident.neuron_idx, unit.ident.pole
    reads = {c: r[idx][None] for c, r in mlp_reads(runner, layer).items()}
    w_out = runner.neuron_output_direction(layer, idx).float()
    return Target(
        layer,
        "mlp_in",
        reads,
        -w_out if pole == "negative" else w_out,
        strength=lambda x: pole_strength(_mlp_activations(runner, layer, x)[..., idx], pole),
        written=lambda cap: (
            isolate_pole(cap["acts"][layer][..., idx], pole)[..., None]
            * w_out.to(cap["acts"][layer].device)
        ),
    )


def _feature_target(runner: NeuronHookRunner, unit: FeatureUnit) -> Target:
    layer = unit.ident.layer
    dictionary, f = unit.dictionary(runner), unit.ident.feature_idx
    site = unit.profile.input_site
    if site == "mlp_hidden":
        raise ArchitectureNotSupportedError("wiring doesn't read a basis of the MLP's hidden space")
    norm = runner.mlp_norm(layer) if site in ("mlp_in", "mlp_in_normalized") else None
    read = dictionary.w_enc[:, f].float()[None]
    if norm is not None:  # back through the norm, without its gain if normalised
        read = _fold(norm, read, gain=site == "mlp_in")

    def feature(x: torch.Tensor) -> torch.Tensor:
        if site == "mlp_in":  # the norm itself, in the model's dtype
            x = norm(x.to(norm.weight.dtype)).float()
        elif norm is not None:
            x = normalize_without_affine(norm, x)
        return dictionary.feature(x, f)

    w_dec = dictionary.w_dec[f].float()
    return Target(
        layer,
        site if site in ("mlp_out", "resid_post") else "mlp_in",
        {"in": read},
        w_dec,
        strength=feature,
        written=lambda cap: feature(cap["read"])[..., None] * w_dec.to(cap["read"].device),
    )


def _head_target(runner: NeuronHookRunner, unit: HeadUnit) -> Target:
    layer = unit.ident.layer
    reads = attention_reads(runner, layer)
    if reads is None:
        raise ArchitectureNotSupportedError("this model's attention reads aren't supported")
    h = unit.ident.head_idx
    w_o = runner.head_output_weights(layer, h).float()  # [d, hd]
    mean = torch.tensor(unit.mean_output, dtype=torch.float32)

    def head_write(cap):
        z = cap["z"][layer]
        z = z.reshape(*z.shape[:-1], runner.n_heads, -1)[..., h, :]
        return (z - mean.to(z.device)) @ w_o.T.to(z.device)

    return Target(
        layer,
        "attn_in",
        {c: r[h] for c, r in reads.items()},
        w_o,
        strength=None,
        written=head_write,
        head=h,
        mean_output=mean,
    )


# Model types whose blocks run attention and the MLP side by side on one input. GPT-NeoX
# says so in its config (``use_parallel_residual``), so it isn't listed here.
PARALLEL_BLOCKS = ("gptj", "phi")


def parallel_residual(runner: NeuronHookRunner) -> bool:
    """True when attention and the MLP read the same residual stream (GPT-NeoX, GPT-J, Phi).

    Then a layer's MLP doesn't read its own layer's heads.
    """
    config = getattr(runner.model, "config", None)
    if getattr(config, "use_parallel_residual", False):
        return True
    return getattr(config, "model_type", None) in PARALLEL_BLOCKS


def _upstream_layers(t: Target, parallel: bool = False) -> tuple[range, range]:
    """Layers of the neurons and heads that write before ``t`` reads.

    In a ``parallel`` block (:func:`parallel_residual`), the MLP reads
    the stream before its own layer's attention, so that layer's heads are not upstream.
    """
    if t.site == "mlp_out":
        return range(t.layer, t.layer + 1), range(0)
    if t.site == "resid_post":
        return range(t.layer + 1), range(t.layer + 1)
    if t.site == "attn_in" or parallel:
        return range(t.layer), range(t.layer)
    return range(t.layer), range(t.layer + 1)


def _downstream_layers(runner: NeuronHookRunner, t: Target) -> tuple[range, range]:
    """Layers of the neurons and heads that read after ``t`` writes.

    A head's own layer's MLP reads it, unless the block is parallel.
    """
    same = t.writes_after_attention and not parallel_residual(runner)
    first = t.layer if same else t.layer + 1
    return range(first, runner.n_layers), range(t.layer + 1, runner.n_layers)


# -- ranking --------------------------------------------------------------------------------


def _top(
    kind: str, scores: Sequence[tuple[int, torch.Tensor]], channels: Sequence[str], k: int
) -> list[WiringEdge]:
    """The ``k`` units of largest |weight| from ``(layer, [units, channels])`` blocks."""
    if not scores:
        return []
    layers = torch.cat([torch.full((s.shape[0],), layer) for layer, s in scores])
    units = torch.cat([torch.arange(s.shape[0]) for _, s in scores])
    values = torch.cat([s.float().cpu() for _, s in scores])
    pick = values.abs().argmax(-1, keepdim=True)
    weight = values.gather(-1, pick).squeeze(-1)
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


# -- from the weights -----------------------------------------------------------------------


def _read_vectors(read: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return how much a read ``[m, d]`` picks up of each vector in ``x`` ``[n, d]``.

    The result is signed for a vector read (``m = 1``), else the norm of what it reads.
    """
    projected = x @ read.T  # [n, m]
    return projected[:, 0] if read.shape[0] == 1 else projected.norm(dim=-1)


@torch.no_grad()
def weight_wiring(runner: NeuronHookRunner, unit: Unit, *, k: int = 10) -> Wiring:
    """The unit's top connections by virtual weight; see :class:`Wiring`."""
    t = target_of(runner, unit)
    channels = list(t.reads)
    # Unit-normalised reads, so channels with different scales compare.
    reads = {c: r / r.norm().clamp(min=1e-12) for c, r in t.reads.items()}
    neuron_layers, head_layers = _upstream_layers(t, parallel_residual(runner))
    up_neurons = [
        (
            i,
            torch.stack(
                [_read_vectors(reads[c], _matrix(runner.down_proj(i)).T) for c in channels], -1
            ),
        )
        for i in neuron_layers
    ]
    attention = _has_attention(runner)
    up_heads = _upstream_heads(runner, reads, head_layers, k) if attention else None
    neuron_layers, head_layers = _downstream_layers(runner, t)
    down_neurons, down_channels = _downstream_neurons(runner, t.write, neuron_layers)
    down_heads = _downstream_heads(runner, t.write, head_layers, k) if attention else None
    return Wiring(
        method="weights",
        upstream_neurons=_top("mlp_neuron", up_neurons, channels, k),
        upstream_heads=up_heads,
        downstream_neurons=_top("mlp_neuron", down_neurons, down_channels, k),
        downstream_heads=down_heads,
    )


def _upstream_heads(runner: NeuronHookRunner, reads: dict, layers, k: int):
    channels = list(reads)
    found = []
    for i in layers:
        ov = torch.einsum("ndz,nzh->ndh", _head_outputs(runner, i), attention_reads(runner, i)["v"])
        # [n, d, d]: each head's OV circuit, read by each channel.
        found.append(
            (i, torch.stack([(reads[c] @ ov).flatten(1).norm(dim=-1) for c in channels], -1))
        )
    return _top("attn_head", found, channels, k)


def _downstream_neurons(runner: NeuronHookRunner, write: torch.Tensor, layers):
    """Each later layer's neurons' read of ``write``, per channel, and the channel names."""
    found, channels = [], [""]
    for i in layers:
        later = mlp_reads(runner, i)
        if write.dim() == 1:
            scores = [later[c] @ write for c in later]
        else:
            scores = [(later[c] @ write).norm(dim=-1) for c in later]
        found.append((i, torch.stack(scores, -1)))
        channels = list(later)
    return found, channels


def _downstream_heads(runner: NeuronHookRunner, write: torch.Tensor, layers, k: int):
    found = []
    for i in layers:
        qkv = attention_reads(runner, i)
        found.append((i, torch.stack([(qkv[c] @ write).flatten(1).norm(dim=-1) for c in QKV], -1)))
    return _top("attn_head", found, list(QKV), k)


# -- from activations -----------------------------------------------------------------------


def _mlp_activations(runner: NeuronHookRunner, layer: int, x: torch.Tensor) -> torch.Tensor:
    """``layer``'s neuron activations for residual-stream inputs ``x`` ``[..., d_model]``."""
    norm = _norm(runner.layers[layer], PRE_MLP_NORM_PATHS)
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
    """The module whose input is the residual stream ``layer``'s MLP reads."""
    return _norm(runner.layers[layer], PRE_MLP_NORM_PATHS) or runner.mlp(layer)


def _attn_read_point(runner: NeuronHookRunner, layer: int) -> nn.Module:
    norm = _norm(runner.layers[layer], PRE_ATTN_NORM_PATHS)
    if norm is None:
        raise ArchitectureNotSupportedError("Could not find the norm before attention")
    return norm
