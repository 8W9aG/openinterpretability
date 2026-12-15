"""PyTorch hooks for reading and editing native MLP neuron activations.

A "neuron" here is one coordinate of the MLP intermediate activation: the input to
the MLP's down/output projection. For gated MLPs (Llama, Qwen, Mistral) that is
``act(gate(x)) * up(x)``; for GPT-2 style MLPs it is ``act(fc(x))``. Hooking the
down projection's *input* gives the same definition on every architecture.

Each neuron has two poles, isolated with ``torch.clamp``. The positive pole is
``clamp(act, min=0)``, and the negative pole is ``clamp(act, max=0)``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from typing import Any

import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.schemas import DictionarySite, Pole
from openinterpretability.harness.attention_kernels import exact_attention_grads
from openinterpretability.harness.hook_helpers import (  # noqa: F401 - re-exported
    ATTN_OUT_PATHS,
    DOWN_PROJ_PATHS,
    FINAL_NORM_PATHS,
    LAYER_PATHS,
    POST_MLP_NORM_PATHS,
    PRE_MLP_NORM_PATHS,
    DictionaryIntervention,
    Inputs,
    Intervention,
    _get_path,
    _post_hook,
    _pre_hook,
    _recorders,
    _StopForward,
    _try_path,
    ablate_head,
    ablate_pole,
    activation_histogram,
    isolate_pole,
    logits_of,
    pole_strength,
    replace_pole,
)
from openinterpretability.harness.memory import loaded


class NeuronHookRunner:
    """Attach temporary hooks to MLP intermediate activations of a causal LM.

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
        """The number of transformer layers."""
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        """The device the model runs on: that of its first weight not left on disk."""
        for param in self.model.parameters():
            if param.device.type != "meta":  # a streamed layer's weights stay on disk
                return param.device
        return torch.device("cpu")

    def down_proj(self, layer: int) -> nn.Module:
        """The MLP down projection of ``layer``, whose input is the neuron basis.

        Args:
            layer: Zero-based transformer layer index.
        """
        if not 0 <= layer < self.n_layers:
            raise IndexError(f"layer {layer} out of range for {self.n_layers}-layer model")
        return _get_path(self.layers[layer], self.down_proj_path)

    def attn_out(self, layer: int) -> nn.Module:
        """The attention output projection of ``layer`` (input: concatenated head outputs).

        Args:
            layer: Zero-based transformer layer index.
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
        """The number of attention heads, from the model config."""
        config = getattr(self.model, "config", None)
        for name in ("num_attention_heads", "n_head", "num_heads"):
            if isinstance(getattr(config, name, None), int):
                return getattr(config, name)
        raise ArchitectureNotSupportedError("model config does not give the number of heads")

    def head_dim(self, layer: int) -> int:
        """The width of one head's output at ``layer``.

        Args:
            layer: Zero-based transformer layer index.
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
        """
        for path in PRE_MLP_NORM_PATHS:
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
        """
        for path in POST_MLP_NORM_PATHS:
            module = _try_path(self.layers[layer], path)
            if isinstance(module, nn.Module):
                return module
        return self.down_proj(layer)

    def mlp(self, layer: int) -> nn.Module:
        """``layer``'s MLP block: the module that owns the down projection.

        Args:
            layer: Zero-based transformer layer index.
        """
        parent, _, _ = self.down_proj_path.rpartition(".")
        if not parent:
            raise ArchitectureNotSupportedError(
                f"the down projection {self.down_proj_path} is not inside an MLP module"
            )
        return _get_path(self.layers[layer], parent)

    def final_norm(self) -> nn.Module | None:
        """The norm before the unembedding, or ``None`` if there is none."""
        for path in FINAL_NORM_PATHS:
            module = _try_path(self.model, path)
            if isinstance(module, nn.Module):
                return module
        return None

    def neuron_output_direction(self, layer: int, neuron_idx: int) -> torch.Tensor:
        """The residual-stream vector written by one unit of activation of this neuron.

        Args:
            layer: Zero-based transformer layer index.
            neuron_idx: Coordinate of the MLP neuron within ``layer``.
        """
        proj = self.down_proj(layer)
        with loaded(proj):  # streamed: the weights are real only inside this block
            w = proj.weight.detach()
            return (w[:, neuron_idx] if hasattr(proj, "in_features") else w[neuron_idx]).clone()

    # -- running -------------------------------------------------------------

    def encode(self, inputs: Inputs) -> dict[str, torch.Tensor]:
        """Token ids (and attention mask) for ``inputs``, on the model's device.

        Args:
            inputs: Text prompt, sequence of prompts, token-id tensor, or encoded mapping.
        """
        if isinstance(inputs, torch.Tensor):
            ids = inputs if inputs.dim() == 2 else inputs.unsqueeze(0)
            return {"input_ids": ids.to(self.device)}
        if isinstance(inputs, Mapping):
            return {k: v.to(self.device) for k, v in inputs.items()}
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required to run on text inputs")
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        enc = self.tokenizer(texts, return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in enc.items()}

    @contextmanager
    def hooks(
        self,
        interventions: Mapping[int, Intervention] | None = None,
        output_interventions: Mapping[int, Intervention] | None = None,
        head_interventions: Mapping[int, Intervention] | None = None,
        dictionary_interventions: Mapping[int, tuple[DictionarySite, DictionaryIntervention]]
        | None = None,
    ) -> Iterator[None]:
        """Install hooks for the duration of the block.

        ``interventions[layer]`` receives the intermediate activation
        ``[batch, seq, d_mlp]`` and may return a replacement (or ``None`` to only
        observe). ``output_interventions[layer]`` does the same for the down projection's
        output ``[batch, seq, d_model]``. ``head_interventions[layer]`` does it for the
        heads' concatenated outputs ``[batch, seq, n_heads * head_dim]``. With
        ``dictionary_interventions[layer] = (site, fn)``, ``fn(x, out)`` gets a dictionary's
        input ``x`` read at ``site`` (see ``DictionaryProfile``). ``out`` is the MLP's write
        to the residual stream (:meth:`mlp_write`), which ``fn`` may replace.

        Args:
            interventions: Optional map of layer index to MLP intermediate hook callbacks.
            output_interventions: Optional map of layer index to down-projection output callbacks.
            head_interventions: Optional map of layer index to attention-head output callbacks.
            dictionary_interventions: Optional map of layer index to ``(site, fn)`` callbacks.
        """
        handles = []
        try:
            for layer, fn in (interventions or {}).items():
                handles.append(self.down_proj(layer).register_forward_pre_hook(_pre_hook(fn)))
            for layer, fn in (output_interventions or {}).items():
                handles.append(self.down_proj(layer).register_forward_hook(_post_hook(fn)))
            for layer, fn in (head_interventions or {}).items():
                handles.append(self.attn_out(layer).register_forward_pre_hook(_pre_hook(fn)))
            for layer, (site, fn) in (dictionary_interventions or {}).items():
                from openinterpretability.harness.sites import site_hooks

                handles += site_hooks(self, layer, site, fn)
            yield
        finally:
            # Always remove handles so an early _StopForward or error never leaks hooks.
            for handle in handles:
                handle.remove()

    def _forward_kwargs(self, encoded: Mapping[str, Any]) -> dict[str, Any]:
        """Copy ``encoded`` and set ``use_cache=False`` when the model config supports it.

        Args:
            encoded: Keyword arguments for ``self.model``.
        """
        kwargs: dict[str, Any] = dict(encoded)
        if hasattr(getattr(self.model, "config", None), "use_cache"):
            kwargs.setdefault("use_cache", False)
        return kwargs

    def forward(self, encoded: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Run the model and return its logits, with exact attention gradients on CUDA (#8774).

        Passes ``use_cache=False`` when the model config supports it, so non-generational
        passes skip per-layer KV caches (#13485).

        Args:
            encoded: Keyword tensor arguments (such as ``input_ids`` and ``attention_mask``).
        """
        with exact_attention_grads(self.device):
            return logits_of(self.model(**self._forward_kwargs(encoded)))

    @torch.no_grad()
    def run_with_cache(
        self, inputs: Inputs, layers: Sequence[int]
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run the model, returning logits and intermediate activations for ``layers``.

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            layers: Layer indices whose MLP intermediate activations to capture.
        """
        cache: dict[int, torch.Tensor] = {}
        with self.hooks(_recorders(cache, layers)):
            logits = self.forward(self.encode(inputs))
        return logits, cache

    @torch.no_grad()
    def layer_activations(self, inputs: Inputs, layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """The activations of :meth:`run_with_cache`, without the passes after ``layers``.

        Later layers can't change them, so the values are the same. The pass skips the
        logits, which are most of its memory on a large vocabulary (151,936 for Qwen2.5).

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            layers: Layer indices whose MLP intermediate activations to capture.
        """
        cache: dict[int, torch.Tensor] = {}
        with suppress(_StopForward), self.hooks(_recorders(cache, layers, stop=True)):
            self.forward(self.encode(inputs))
        return cache

    @torch.no_grad()
    def run_with_interventions(
        self,
        inputs: Inputs,
        interventions: Mapping[int, Intervention] | None = None,
        output_interventions: Mapping[int, Intervention] | None = None,
        head_interventions: Mapping[int, Intervention] | None = None,
        dictionary_interventions: Mapping[int, tuple[DictionarySite, DictionaryIntervention]]
        | None = None,
    ) -> torch.Tensor:
        """Run the model with the hooks of :meth:`hooks`, and return its logits.

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            interventions: Optional map of layer index to MLP intermediate hook callbacks.
            output_interventions: Optional map of layer index to down-projection output callbacks.
            head_interventions: Optional map of layer index to attention-head output callbacks.
            dictionary_interventions: Optional map of layer index to ``(site, fn)`` callbacks.
        """
        encoded = self.encode(inputs)
        with self.hooks(
            interventions, output_interventions, head_interventions, dictionary_interventions
        ):
            return self.forward(encoded)

    # -- attention heads -----------------------------------------------------

    @torch.no_grad()
    def head_outputs(self, inputs: Inputs, layer: int) -> torch.Tensor:
        """Every head's output ``z`` in ``layer``: ``[batch, seq, n_heads, head_dim]``.

        The forward pass stops once ``layer``'s heads have run: later layers can't change them.

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            layer: Zero-based transformer layer index to read head outputs from.
        """
        captured: list[torch.Tensor] = []

        def capture(z: torch.Tensor) -> None:
            """Clone concatenated head outputs and stop the forward pass at ``layer``.

            Args:
                z: Concatenated head outputs ``[batch, seq, n_heads * head_dim]``.
            """
            captured.append(z.detach().clone())
            raise _StopForward

        with suppress(_StopForward):
            self.run_with_interventions(inputs, head_interventions={layer: capture})
        z = captured[-1]
        return z.reshape(*z.shape[:-1], self.n_heads, self.head_dim(layer))

    @torch.no_grad()
    def head_write_norm(self, inputs: Inputs, layer: int, head: int) -> torch.Tensor:
        """``|W_O z|`` per token ``[batch, seq]``: how much the head writes to the residual.

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            layer: Zero-based transformer layer index.
            head: Zero-based attention head index within ``layer``.
        """
        z = self.head_outputs(inputs, layer)[..., head, :]
        w_o = self.head_output_weights(layer, head).to(z.dtype)
        return (z @ w_o.T).float().norm(dim=-1)

    @torch.no_grad()
    def attention_patterns(self, inputs: Inputs, layer: int) -> torch.Tensor:
        """Attention weights of ``layer``: ``[batch, n_heads, query, key]``.

        Needs eager attention (load with ``attn_implementation="eager"``): SDPA and
        flash attention don't return the weights.

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            layer: Zero-based transformer layer index.
        """
        output = self.model(**self._forward_kwargs(self.encode(inputs)), output_attentions=True)
        attentions = getattr(output, "attentions", None)
        if not attentions or attentions[layer] is None:
            raise ArchitectureNotSupportedError(
                'the model returned no attention weights; load it with attn_implementation="eager"'
            )
        return attentions[layer]

    @torch.no_grad()
    def neuron_activations(
        self, inputs: Inputs, layer: int, neuron_idx: int, pole: Pole | None = None
    ) -> torch.Tensor:
        """Per-token activation ``[batch, seq]`` of one neuron, optionally as a pole strength.

        Args:
            inputs: Prompt text, sequence of prompts, token-id tensor, or encoded mapping.
            layer: Zero-based transformer layer index.
            neuron_idx: Coordinate of the MLP neuron within ``layer``.
            pole: Optional pole side to convert activations to strengths, or ``None`` for raw.
        """
        act = self.layer_activations(inputs, [layer])[layer][..., neuron_idx]
        return act if pole is None else pole_strength(act, pole)

    def max_pole_strength(self, text: str, layer: int, neuron_idx: int, pole: Pole) -> float:
        """The pole's peak strength over ``text``.

        Args:
            text: Input text prompt to evaluate.
            layer: Zero-based transformer layer index.
            neuron_idx: Coordinate of the MLP neuron within ``layer``.
            pole: Sign side (``"positive"`` or ``"negative"``) to measure.
        """
        return float(self.neuron_activations(text, layer, neuron_idx, pole).max())
