"""What a neuron or a head writes to the residual stream, with a post-sublayer norm's gain.

OLMo 2 and Gemma 2 normalise the output of each sublayer before they add it. The norm's
learned gain turns the direction that the sublayer's weights write (#16172).
:class:`openinterpretability.harness.model_layout.ModelLayout` inherits these methods.
"""

from __future__ import annotations

import torch
from torch import nn

from openinterpretability.harness.hook_helpers import (
    POST_ATTN_NORM_PATHS,
    POST_MLP_NORM_PATHS,
    _try_path,
)
from openinterpretability.harness.runtime.memory import loaded


def _gain_and_bias(norm: nn.Module, width: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """What ``norm`` multiplies its normalised input by, and what it then adds.

    Args:
        norm: The norm before the MLP, or after a sublayer.
        width: The model's width.
        device: The device of the result.
    """
    ones, zeros = torch.ones(width, device=device), torch.zeros(width, device=device)
    if not isinstance(norm, nn.LayerNorm):
        return norm(ones).float(), zeros  # an RMSNorm maps ones to its gain, also in Gemma
    with loaded(norm):
        gain = ones if norm.weight is None else norm.weight.detach().float().to(device)
        return gain.clone(), zeros if norm.bias is None else norm.bias.detach().float().to(device)


def rmsnorm_scale(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return the per-token ``1 / rms(x)`` scale of an RMSNorm, as ``[..., 1]`` float32.

    Args:
        norm: Post-sublayer RMSNorm module supplying its epsilon.
        x: Pre-norm tensor whose last dimension is normalised.

    Returns:
        Float32 tensor of shape ``[..., 1]`` holding ``1 / rms(x)``.

    Examples:
        >>> round(float(rmsnorm_scale(nn.RMSNorm(2, eps=0.0), torch.tensor([[3.0, 4.0]]))), 3)
        0.283
    """
    eps = getattr(norm, "eps", None)
    if eps is None:
        eps = getattr(norm, "variance_epsilon", 1e-6)
    return torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)


class WriteDirections:
    """The residual-space write directions of a :class:`ModelLayout`, which supplies the weights."""

    layers: nn.ModuleList

    def _write_norm(self, layer: int, paths: tuple[str, ...]) -> nn.Module | None:
        """The first norm of ``paths`` in ``layer``, or ``None``.

        Args:
            layer: Zero-based transformer layer index.
            paths: Attribute paths within the layer, in lookup order.
        """
        for path in paths:
            module = _try_path(self.layers[layer], path)
            if isinstance(module, nn.Module):
                return module
        return None

    def mlp_write_norm(self, layer: int) -> nn.Module | None:
        """The norm after ``layer``'s MLP, or ``None`` when there is none.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The post-MLP norm module, or ``None``.

        Examples:
            >>> from openinterpretability.harness.model_layout import ModelLayout
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.mlp_write_norm(0) is None
            True
        """
        return self._write_norm(layer, POST_MLP_NORM_PATHS)

    def attn_write_norm(self, layer: int) -> nn.Module | None:
        """The norm after ``layer``'s attention, or ``None`` when there is none.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The post-attention norm module, or ``None``.

        Examples:
            >>> from openinterpretability.harness.model_layout import ModelLayout
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layer["post_attention_layernorm"] = nn.RMSNorm(4)
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.attn_write_norm(0) is None
            True
        """
        if self.mlp_write_norm(layer) is None:
            return None
        return self._write_norm(layer, POST_ATTN_NORM_PATHS)

    def mlp_write_gain(self, layer: int) -> torch.Tensor | None:
        """The gain that a post-MLP RMSNorm puts on each channel of the MLP's write.

        The norm also divides by the output's root mean square. That scale changes with the
        token but is the same for every channel, so it does not turn a direction.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            A float32 ``[d_model]`` vector, or ``None`` when no norm follows the MLP.

        Examples:
            >>> from openinterpretability.harness.model_layout import ModelLayout
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.mlp_write_gain(0) is None
            True
            >>> layer["post_feedforward_layernorm"] = nn.RMSNorm(4)
            >>> layout.mlp_write_gain(0).round().tolist()
            [1.0, 1.0, 1.0, 1.0]
        """
        return self._write_gain(self.mlp_write_norm(layer), self.down_proj(layer))

    def attn_write_gain(self, layer: int) -> torch.Tensor | None:
        """The gain that a post-attention RMSNorm puts on each channel of the heads' write.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            A float32 ``[d_model]`` vector, or ``None`` when no norm follows the attention.

        Examples:
            >>> from openinterpretability.harness.model_layout import ModelLayout
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layer["post_attention_layernorm"] = nn.RMSNorm(4)
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.attn_write_gain(0) is None  # Llama's norm before the MLP
            True
        """
        norm = self.attn_write_norm(layer)
        return None if norm is None else self._write_gain(norm, self.attn_out(layer))

    @staticmethod
    def _write_gain(norm: nn.Module | None, proj: nn.Module) -> torch.Tensor | None:
        """``norm``'s gain on the output of ``proj``, on the device of its weights.

        Args:
            norm: The norm after the sublayer, or ``None``.
            proj: The sublayer's output projection.
        """
        if norm is None:
            return None
        with loaded(proj):  # streamed: the weights are real only inside this block
            device = proj.weight.device
            width = proj.weight.shape[0 if hasattr(proj, "in_features") else 1]
        with torch.no_grad():
            return _gain_and_bias(norm, width, device)[0].to(device)

    def neuron_write_direction(self, layer: int, neuron_idx: int) -> torch.Tensor:
        """The direction this neuron writes to the residual stream, up to the norm's scale.

        That is :meth:`neuron_output_direction` times :meth:`mlp_write_gain`. A change made
        at the down projection's output needs the raw column, because the norm still follows.

        Args:
            layer: Zero-based transformer layer index.
            neuron_idx: Coordinate of the MLP neuron within ``layer``.

        Returns:
            A ``[d_model]`` vector.

        Examples:
            >>> from openinterpretability.harness.model_layout import ModelLayout
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> raw = layout.neuron_output_direction(0, neuron_idx=7)
            >>> torch.equal(layout.neuron_write_direction(0, neuron_idx=7), raw)
            True
        """
        direction, gain = (
            self.neuron_output_direction(layer, neuron_idx),
            self.mlp_write_gain(layer),
        )
        return direction if gain is None else direction.float() * gain

    def head_write_weights(self, layer: int, head: int) -> torch.Tensor:
        """The map from this head's output to the residual stream, up to the norm's scale.

        That is :meth:`head_output_weights` with each row times :meth:`attn_write_gain`.
        A head's strength uses the raw weights (``docs/PROTOCOL.md`` §1).

        Args:
            layer: Zero-based transformer layer index.
            head: Zero-based attention head index within ``layer``.

        Returns:
            A ``[d_model, head_dim]`` matrix.

        Examples:
            >>> from types import SimpleNamespace
            >>> from openinterpretability.harness.model_layout import ModelLayout
            >>> layer = nn.ModuleDict(
            ...     {
            ...         "self_attn": nn.ModuleDict({"o_proj": nn.Linear(6, 4)}),
            ...         "mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)}),
            ...     }
            ... )
            >>> model = nn.ModuleDict({"layers": nn.ModuleList([layer])})
            >>> model.config = SimpleNamespace(num_attention_heads=2)
            >>> layout = ModelLayout(model)
            >>> torch.equal(layout.head_write_weights(0, 1), layout.head_output_weights(0, 1))
            True
        """
        weights, gain = self.head_output_weights(layer, head), self.attn_write_gain(layer)
        return weights if gain is None else weights.float() * gain[:, None]
