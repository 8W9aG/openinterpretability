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

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.wiring import Wiring
from openinterpretability.harness.hook_helpers import pre_mlp_norm_paths
from openinterpretability.harness.hooks import (
    NeuronHookRunner,
    _try_path,
    isolate_pole,
    pole_strength,
)
from openinterpretability.harness.readouts.wiring_helpers import (  # noqa: F401 - re-exported
    FUSED_QKV_PATH,
    INTERLEAVED_QKV_PATH,
    MLP_READ_PATHS,
    PRE_ATTN_NORM_PATHS,
    QKV,
    QKV_PATHS,
    _attn_read_point,
    _fold,
    _head_outputs,
    _matrix,
    _mlp_activations,
    _mlp_outputs,
    _mlp_read_point,
    _norm,
    _per_head,
    _project,
    _qkv_modules,
    _read_vectors,
    _top,
)
from openinterpretability.harness.sites import normalize_without_affine
from openinterpretability.harness.units import FeatureUnit, HeadUnit, NeuronUnit, Unit

Site = Literal["attn_in", "mlp_in", "mlp_out", "resid_post"]


def mlp_reads(runner: NeuronHookRunner, layer: int) -> dict[str, torch.Tensor]:
    """``{channel: [width, d_model]}``, each neuron's read of the MLP input, norm folded in.

    Args:
        runner: Model runner providing the transformer layer blocks.
        layer: Zero-based transformer layer index.

    Returns:
        Mapping from MLP channel name to folded float32 input weight matrices ``[width, d_model]``.

    Raises:
        ArchitectureNotSupportedError: When ``layer`` matches no known MLP input projection path.

    Examples:
        >>> from types import SimpleNamespace
        >>> block = SimpleNamespace(mlp=SimpleNamespace(c_fc=nn.Linear(2, 3, bias=False)))
        >>> runner = SimpleNamespace(layers=[block], layer_path="layers")
        >>> tuple(mlp_reads(runner, 0)["in"].shape)
        (3, 2)
    """
    block = runner.layers[layer]
    for paths in MLP_READ_PATHS:
        modules = {c: _try_path(block, p) for c, p in paths.items()}
        if all(isinstance(m, nn.Module) for m in modules.values()):
            norm = _norm(block, pre_mlp_norm_paths(block))
            return {c: _fold(norm, _matrix(m)) for c, m in modules.items()}
    raise ArchitectureNotSupportedError(
        f"Could not find the MLP input projection under {runner.layer_path}[{layer}]"
    )


def attention_reads(runner: NeuronHookRunner, layer: int) -> dict[str, torch.Tensor] | None:
    """Return ``{"q"|"k"|"v": [n_heads, head_dim, d_model]}``, with the input norm folded in.

    Keys and values are repeated across the query heads that share them. ``None`` when
    the architecture's attention isn't supported.

    Args:
        runner: Model runner providing attention geometry and layer blocks.
        layer: Zero-based transformer layer index.

    Returns:
        Mapping from ``"q"``, ``"k"``, and ``"v"`` to folded read matrices
        ``[n_heads, head_dim, d_model]``, or ``None`` when unsupported.

    Examples:
        >>> from types import SimpleNamespace
        >>> attn = SimpleNamespace(
        ...     q_proj=nn.Linear(4, 4, bias=False),
        ...     k_proj=nn.Linear(4, 4, bias=False),
        ...     v_proj=nn.Linear(4, 4, bias=False),
        ... )
        >>> runner = SimpleNamespace(
        ...     layers=[SimpleNamespace(self_attn=attn)], n_heads=2, head_dim=lambda layer: 2
        ... )
        >>> tuple(attention_reads(runner, 0)["q"].shape)
        (2, 2, 4)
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


def _has_attention(runner: NeuronHookRunner) -> bool:
    """Return whether ``runner`` exposes supported attention output and QKV read weights.

    Args:
        runner: Model runner whose first layer is probed for attention support.
    """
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
        """True for a head, which writes after its layer's attention, not its MLP.

        Examples:
            >>> t = Target(0, "attn_in", {}, torch.zeros(2), None, lambda cap: torch.zeros(1))
            >>> t.writes_after_attention
            True
        """
        return self.site == "attn_in"


def target_of(runner: NeuronHookRunner, unit: Unit) -> Target:
    """Where ``unit`` reads and writes; raises TypeError for an unknown kind of unit.

    Args:
        runner: Model runner supplying weights and hooks for ``unit``.
        unit: Auditable neuron pole, dictionary feature, or attention head unit.

    Returns:
        :class:`Target` describing the unit's read site, read matrices, write vector, and hooks.

    Raises:
        TypeError: When ``unit`` is not a neuron, feature, or head unit.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.schemas import NeuronIdentifier
        >>> block = SimpleNamespace(mlp=SimpleNamespace(c_fc=nn.Linear(2, 3, bias=False)))
        >>> runner = SimpleNamespace(
        ...     layers=[block],
        ...     layer_path="layers",
        ...     neuron_write_direction=lambda layer, idx: torch.tensor([1.0, 0.0]),
        ... )
        >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
        >>> unit = NeuronUnit(ident)
        >>> t = target_of(runner, unit)
        >>> (t.layer, t.site, list(t.reads))
        (0, 'mlp_in', ['in'])
    """
    if isinstance(unit, NeuronUnit):
        return _neuron_target(runner, unit)
    if isinstance(unit, FeatureUnit):
        return _feature_target(runner, unit)
    if isinstance(unit, HeadUnit):
        return _head_target(runner, unit)
    raise TypeError(f"no wiring for {type(unit).__name__}")


def _neuron_target(runner: NeuronHookRunner, unit: NeuronUnit) -> Target:
    """Build the wiring :class:`Target` for an MLP neuron pole.

    Args:
        runner: Model runner providing the layer's MLP weights and activations.
        unit: Neuron pole unit specifying the layer, neuron index, and pole sign.
    """
    layer, idx, pole = unit.ident.layer, unit.ident.neuron_idx, unit.ident.pole
    reads = {c: r[idx][None] for c, r in mlp_reads(runner, layer).items()}
    w_out = runner.neuron_write_direction(layer, idx).float()

    def neuron_write(cap):
        """Return this neuron pole's residual-stream write from clean captures.

        Args:
            cap: Clean-pass capture mapping holding ``"acts"`` and optional ``"mlp_scale"``.
        """
        written = isolate_pole(cap["acts"][layer][..., idx], pole)[..., None] * w_out.to(
            cap["acts"][layer].device
        )
        # Scale by 1 / rms(out) when a post-MLP norm follows the down projection.
        scale = cap.get("mlp_scale", {}).get(layer)
        return written if scale is None else written * scale.to(written.device)

    return Target(
        layer,
        "mlp_in",
        reads,
        -w_out if pole == "negative" else w_out,
        strength=lambda x: pole_strength(_mlp_activations(runner, layer, x)[..., idx], pole),
        written=neuron_write,
    )


def _feature_target(runner: NeuronHookRunner, unit: FeatureUnit) -> Target:
    """Build the wiring :class:`Target` for a dictionary feature.

    Args:
        runner: Model runner providing the layer's pre-MLP norm and device.
        unit: Dictionary feature unit specifying the layer, feature index, and profile.
    """
    layer = unit.ident.layer
    dictionary, f = unit.dictionary(runner), unit.ident.feature_idx
    site = unit.profile.input_site
    if site == "mlp_hidden":
        raise ArchitectureNotSupportedError("wiring doesn't read a basis of the MLP's hidden space")
    if dictionary.through is not None:
        raise ArchitectureNotSupportedError("a direction over the MLP's input has no fixed write")
    norm = runner.mlp_norm(layer) if site in ("mlp_in", "mlp_in_normalized") else None
    read = dictionary.w_enc[:, f].float()[None]
    if norm is not None:  # back through the norm, without its gain if normalised
        read = _fold(norm, read, gain=site == "mlp_in")

    def feature(x: torch.Tensor) -> torch.Tensor:
        """Compute this feature's activation from residual-stream inputs ``x``.

        Args:
            x: Residual-stream activations at the feature's read site.
        """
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
    """Build the wiring :class:`Target` for an attention head.

    Args:
        runner: Model runner providing attention QKV reads and output weights.
        unit: Attention head unit specifying the layer, head index, and mean output.
    """
    layer = unit.ident.layer
    reads = attention_reads(runner, layer)
    if reads is None:
        raise ArchitectureNotSupportedError("this model's attention reads aren't supported")
    h = unit.ident.head_idx
    w_o = runner.head_write_weights(layer, h).float()  # [d, hd]
    mean = torch.tensor(unit.mean_output, dtype=torch.float32)

    def head_write(cap):
        """Return this head's mean-centred residual-stream write from clean captures.

        Args:
            cap: Clean-pass capture mapping containing pre-``W_O`` head outputs under ``"z"``.
        """
        z = cap["z"][layer]
        z = z.reshape(*z.shape[:-1], runner.n_heads, -1)[..., h, :]
        written = (z - mean.to(z.device)) @ w_o.T.to(z.device)
        scale = cap.get("attn_scale", {}).get(layer)
        return written if scale is None else written * scale.to(written.device)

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

    Args:
        runner: Model runner whose model config is inspected for parallel blocks.

    Returns:
        True when the model uses parallel attention and MLP blocks.

    Examples:
        >>> from types import SimpleNamespace
        >>> cfg = SimpleNamespace(model_type="phi")
        >>> parallel_residual(SimpleNamespace(model=SimpleNamespace(config=cfg)))
        True
    """
    config = getattr(runner.model, "config", None)
    if getattr(config, "use_parallel_residual", False):  # pragma: no mutate, equivalent
        return True
    return getattr(config, "model_type", None) in PARALLEL_BLOCKS


def _upstream_layers(t: Target, parallel: bool = False) -> tuple[range, range]:
    """Layers of the neurons and heads that write before ``t`` reads.

    In a ``parallel`` block (:func:`parallel_residual`), the MLP reads
    the stream before its own layer's attention, so that layer's heads are not upstream.

    Args:
        t: Wiring target specifying the read site and layer.
        parallel: Whether attention and MLP run in parallel on the same block input.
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

    Args:
        runner: Model runner supplying the layer count and block layout.
        t: Wiring target specifying the write layer and site.
    """
    same = t.writes_after_attention and not parallel_residual(runner)
    first = t.layer if same else t.layer + 1
    return range(first, runner.n_layers), range(t.layer + 1, runner.n_layers)


# -- from the weights -----------------------------------------------------------------------


@torch.no_grad()
def weight_wiring(runner: NeuronHookRunner, unit: Unit, *, k: int = 10) -> Wiring:
    """The unit's top connections by virtual weight; see :class:`Wiring`.

    Args:
        runner: Model runner supplying model weights and architecture metadata.
        unit: Auditable unit whose upstream and downstream connections are ranked.
        k: Maximum number of edges to keep in each direction and unit kind.

    Returns:
        :class:`Wiring` containing the top upstream and downstream virtual-weight edges.
    """
    t = target_of(runner, unit)
    channels = list(t.reads)
    # Unit-normalised reads, so channels with different scales compare.
    reads = {c: r / r.norm().clamp(min=1e-12) for c, r in t.reads.items()}
    neuron_layers, head_layers = _upstream_layers(t, parallel_residual(runner))
    up_neurons = [
        (
            i,
            torch.stack([_read_vectors(reads[c], _mlp_outputs(runner, i).T) for c in channels], -1),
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
    """Return the top ``k`` upstream attention heads ranked by virtual OV weight.

    Args:
        runner: Model runner providing head output and value projection weights.
        reads: Unit-normalised read matrices by channel for the target unit.
        layers: Iterable of upstream layer indices to inspect.
        k: Maximum number of upstream head edges to return.
    """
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
    """Each later layer's neurons' read of ``write``, per channel, and the channel names.

    Args:
        runner: Model runner providing downstream MLP read weights.
        write: Target unit's write direction ``[d]`` or subspace ``[d, h]``.
        layers: Iterable of downstream layer indices to inspect.
    """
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
    """Return the top ``k`` downstream attention heads ranked by QKV read of ``write``.

    Args:
        runner: Model runner providing downstream attention QKV read weights.
        write: Target unit's write direction ``[d]`` or subspace ``[d, h]``.
        layers: Iterable of downstream layer indices to inspect.
        k: Maximum number of downstream head edges to return.
    """
    found = []
    for i in layers:
        qkv = attention_reads(runner, i)
        found.append((i, torch.stack([(qkv[c] @ write).flatten(1).norm(dim=-1) for c in QKV], -1)))
    return _top("attn_head", found, list(QKV), k)
