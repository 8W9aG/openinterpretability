"""Where a causal LM keeps the modules that the hooks read: layers, projections and norms.

:class:`openinterpretability.harness.hooks.NeuronHookRunner` adds the hooks to this class.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hook_helpers import (
    ATTN_OUT_PATHS,
    DOWN_PROJ_PATHS,
    FINAL_NORM_PATHS,
    LAYER_PATHS,
    POST_MLP_NORM_PATHS,
    _get_path,
    _try_path,
    pre_mlp_norm_paths,
)
from openinterpretability.harness.layout.write_directions import WriteDirections
from openinterpretability.harness.memory import loaded


class ModelLayout(WriteDirections):
    """The layers, projections and norms of a causal LM, found by their attribute paths.

    Works with any Hugging Face ``PreTrainedModel`` whose layout matches
    :data:`LAYER_PATHS` / :data:`DOWN_PROJ_PATHS`, or pass explicit paths.

    Args:
        model: Causal language model to introspect and hook.
        tokenizer: Optional tokenizer used when callers pass raw text inputs.
        layer_path: Optional dotted attribute path to the model's transformer layer list.
        down_proj_path: Optional dotted path within a layer to the MLP down projection.
        attn_out_path: Optional dotted path within a layer to the attention output projection.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any | None = None,
        *,
        layer_path: str | None = None,
        down_proj_path: str | None = None,
        attn_out_path: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        if tokenizer is not None and getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.layers, self.layer_path = self._resolve_layers(layer_path)
        self.down_proj_path = self._resolve_down_proj(down_proj_path)
        self._attn_out_path = attn_out_path  # resolved on first use: MLP audits don't need it
        self.model_revision: str | None = None  # Hugging Face commit, set by the loader

    def _resolve_layers(self, explicit: str | None) -> tuple[nn.ModuleList, str]:
        """Locate the transformer layer ``ModuleList`` and its attribute path.

        Args:
            explicit: Caller-supplied dotted path, or ``None`` to probe :data:`LAYER_PATHS`.
        """
        for path in (explicit,) if explicit else LAYER_PATHS:
            layers = _try_path(self.model, path)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers, path
        raise ArchitectureNotSupportedError(
            f"Could not find transformer layers on {type(self.model).__name__}; "
            "pass layer_path= explicitly."
        )

    def _resolve_down_proj(self, explicit: str | None) -> str:
        """Locate the MLP down-projection attribute path inside each layer.

        Args:
            explicit: Caller-supplied dotted path, or ``None`` to probe :data:`DOWN_PROJ_PATHS`.
        """
        for path in (explicit,) if explicit else DOWN_PROJ_PATHS:
            if isinstance(_try_path(self.layers[0], path), nn.Module):
                return path
        raise ArchitectureNotSupportedError(
            f"Could not find the MLP down projection under {self.layer_path}[0]; "
            "pass down_proj_path= explicitly."
        )

    # -- model introspection -------------------------------------------------

    @property
    def n_layers(self) -> int:
        """The number of transformer layers.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.n_layers
            1
        """
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        """The device the model runs on: that of its first weight not left on disk.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.device
            device(type='cpu')
        """
        for param in self.model.parameters():
            if param.device.type != "meta":  # a streamed layer's weights stay on disk
                return param.device
        return torch.device("cpu")

    def down_proj(self, layer: int) -> nn.Module:
        """The MLP down projection of ``layer``, whose input is the neuron basis.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The module.

        Raises:
            IndexError: The model has no such layer.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.down_proj(0)
            Linear(in_features=8, out_features=4, bias=True)
        """
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} out of range for {self.n_layers}-layer model")
        return _get_path(self.layers[layer], self.down_proj_path)

    def attn_out(self, layer: int) -> nn.Module:
        """The attention output projection of ``layer`` (input: concatenated head outputs).

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The module.

        Raises:
            IndexError: The model has no such layer.
            ArchitectureNotSupportedError: The layer has no known attention output.

        Examples:
            >>> from types import SimpleNamespace
            >>> layer = nn.ModuleDict(
            ...     {
            ...         "mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)}),
            ...         "self_attn": nn.ModuleDict({"o_proj": nn.Linear(6, 4)}),
            ...     }
            ... )
            >>> model = nn.ModuleDict({"layers": nn.ModuleList([layer])})
            >>> model.config = SimpleNamespace(num_attention_heads=2)
            >>> layout = ModelLayout(model)
            >>> layout.attn_out(0)
            Linear(in_features=6, out_features=4, bias=True)
        """
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} out of range for {self.n_layers}-layer model")
        if self._attn_out_path is None:
            for path in ATTN_OUT_PATHS:
                if isinstance(_try_path(self.layers[0], path), nn.Module):
                    self._attn_out_path = path
                    break
            else:
                raise ArchitectureNotSupportedError(
                    f"Could not find the attention output projection under {self.layer_path}[0]; "
                    "pass attn_out_path= explicitly."
                )
        return _get_path(self.layers[layer], self._attn_out_path)

    @property
    def n_heads(self) -> int:
        """The number of attention heads, from the model config.

        Raises:
            ArchitectureNotSupportedError: The config does not give it.

        Examples:
            >>> from types import SimpleNamespace
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.model.config = SimpleNamespace(num_attention_heads=2)
            >>> layout.n_heads
            2
        """
        config = getattr(self.model, "config", None)
        for name in ("num_attention_heads", "n_head", "num_heads"):
            if isinstance(getattr(config, name, None), int):
                return getattr(config, name)
        raise ArchitectureNotSupportedError("model config does not give the number of heads")

    def head_dim(self, layer: int) -> int:
        """The width of one head's output at ``layer``.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The width.

        Raises:
            ArchitectureNotSupportedError: The output width does not divide by the heads.

        Examples:
            >>> from types import SimpleNamespace
            >>> layer = nn.ModuleDict(
            ...     {
            ...         "mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)}),
            ...         "self_attn": nn.ModuleDict({"o_proj": nn.Linear(6, 4)}),
            ...     }
            ... )
            >>> model = nn.ModuleDict({"layers": nn.ModuleList([layer])})
            >>> model.config = SimpleNamespace(num_attention_heads=2)
            >>> layout = ModelLayout(model)
            >>> layout.head_dim(0)
            3
        """
        proj = self.attn_out(layer)
        width = int(proj.in_features) if hasattr(proj, "in_features") else proj.weight.shape[0]
        if width % self.n_heads:
            raise ArchitectureNotSupportedError(
                f"attention output width {width} is not a multiple of {self.n_heads} heads"
            )
        return width // self.n_heads

    def head_output_weights(self, layer: int, head: int) -> torch.Tensor:
        """W_O for one head: ``[d_model, head_dim]``, so its write is ``W_O @ z``.

        Args:
            layer: Zero-based transformer layer index.
            head: Zero-based attention head index within ``layer``.

        Returns:
            A copy of the weights.

        Raises:
            IndexError: The model has no such head.

        Examples:
            >>> from types import SimpleNamespace
            >>> layer = nn.ModuleDict(
            ...     {
            ...         "mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)}),
            ...         "self_attn": nn.ModuleDict({"o_proj": nn.Linear(6, 4)}),
            ...     }
            ... )
            >>> model = nn.ModuleDict({"layers": nn.ModuleList([layer])})
            >>> model.config = SimpleNamespace(num_attention_heads=2)
            >>> layout = ModelLayout(model)
            >>> layout.head_output_weights(0, head=1).shape
            torch.Size([4, 3])
        """
        if not 0 <= head < self.n_heads:
            raise IndexError(f"head {head} out of range for {self.n_heads} heads")
        proj, d = self.attn_out(layer), self.head_dim(layer)
        with loaded(proj):  # streamed: the weights are real only inside this block
            weight = proj.weight if hasattr(proj, "in_features") else proj.weight.T  # Conv1D
            return weight[:, head * d : (head + 1) * d].detach().clone()

    def mlp_width(self, layer: int) -> int:
        """The number of MLP neurons at ``layer``.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The width.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.mlp_width(0)
            8
        """
        proj = self.down_proj(layer)
        if hasattr(proj, "in_features"):
            return int(proj.in_features)
        # transformers' Conv1D stores weight as (in_features, out_features).
        return int(proj.weight.shape[0])

    def mlp_norm(self, layer: int) -> nn.Module:
        """The normalisation whose output is ``layer``'s MLP input.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The module.

        Raises:
            ArchitectureNotSupportedError: The layer has no known norm before its MLP.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layer["post_attention_layernorm"] = nn.LayerNorm(4)
            >>> layout.mlp_norm(0) is layer["post_attention_layernorm"]
            True
        """
        for path in pre_mlp_norm_paths(self.layers[layer]):
            module = _try_path(self.layers[layer], path)
            if isinstance(module, nn.Module):
                return module
        raise ArchitectureNotSupportedError(
            f"Could not find the norm before the MLP under {self.layer_path}[{layer}]"
        )

    def mlp_write(self, layer: int) -> nn.Module:
        """The module whose output ``layer``'s MLP adds: a post-MLP norm, else the down proj.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The module.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.mlp_write(0) is layout.down_proj(0)
            True
        """
        return self._write_norm(layer, POST_MLP_NORM_PATHS) or self.down_proj(layer)

    def mlp(self, layer: int) -> nn.Module:
        """``layer``'s MLP block: the module that owns the down projection.

        Args:
            layer: Zero-based transformer layer index.

        Returns:
            The module.

        Raises:
            ArchitectureNotSupportedError: The down projection is not inside a block.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.mlp(0) is layer["mlp"]
            True
        """
        parent, _, _ = self.down_proj_path.rpartition(".")
        if not parent:
            raise ArchitectureNotSupportedError(
                f"the down projection {self.down_proj_path} is not inside an MLP module"
            )
        return _get_path(self.layers[layer], parent)

    def final_norm(self) -> nn.Module | None:
        """The norm before the unembedding, or ``None`` if there is none.

        Returns:
            The module, or ``None``.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.final_norm() is None
            True
        """
        for path in FINAL_NORM_PATHS:
            module = _try_path(self.model, path)
            if isinstance(module, nn.Module):
                return module
        return None

    def neuron_output_direction(self, layer: int, neuron_idx: int) -> torch.Tensor:
        """The down projection's column for this neuron: its write before any post-MLP norm.

        With no post-MLP norm, this is what one unit of activation adds to the residual
        stream. :meth:`neuron_write_direction` gives that vector for every model.

        Args:
            layer: Zero-based transformer layer index.
            neuron_idx: Coordinate of the MLP neuron within ``layer``.

        Returns:
            A ``[d_model]`` vector.

        Examples:
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> layout = ModelLayout(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> layout.neuron_output_direction(0, neuron_idx=7).shape
            torch.Size([4])
        """
        proj = self.down_proj(layer)
        with loaded(proj):  # streamed: the weights are real only inside this block
            w = proj.weight.detach()
            return (w[:, neuron_idx] if hasattr(proj, "in_features") else w[neuron_idx]).clone()
