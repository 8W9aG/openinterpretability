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
from openinterpretability.harness.model_layout import ModelLayout


class NeuronHookRunner(ModelLayout):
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

    # -- running -------------------------------------------------------------

    def encode(self, inputs: Inputs) -> dict[str, torch.Tensor]:
        """Token ids (and attention mask) for ``inputs``, on the model's device.

        Args:
            inputs: Text prompt, sequence of prompts, token-id tensor, or encoded mapping.

        Returns:
            The model's keyword arguments.

        Raises:
            ValueError: ``inputs`` is text, and the runner has no tokenizer.

        Examples:
            >>> from torch import nn
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> runner = NeuronHookRunner(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> runner.encode(torch.tensor([5, 6]))
            {'input_ids': tensor([[5, 6]])}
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

        Yields:
            Nothing. The hooks are on while the block runs.

        Examples:
            >>> from torch import nn
            >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)})})
            >>> runner = NeuronHookRunner(nn.ModuleDict({"layers": nn.ModuleList([layer])}))
            >>> seen = []
            >>> with runner.hooks({0: lambda act: seen.append(act.shape)}):
            ...     _ = runner.down_proj(0)(torch.ones(1, 3, 8))
            >>> seen
            [torch.Size([1, 3, 8])]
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

        Returns:
            The logits, ``[batch, seq, vocabulary]``.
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

        Returns:
            ``(logits, {layer: activations})``.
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

        Returns:
            The activations by layer.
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

        Returns:
            The logits, ``[batch, seq, vocabulary]``.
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

        Returns:
            The outputs.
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

        Returns:
            The norms.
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

        Returns:
            The weights.

        Raises:
            ArchitectureNotSupportedError: The model returned no weights.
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

        Returns:
            The activations, or the strengths of ``pole``.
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

        Returns:
            The peak.
        """
        return float(self.neuron_activations(text, layer, neuron_idx, pole).max())
