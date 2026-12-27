"""The canonical model graph that patch operations act on (issue #5229).

A patch names hook points and parameters, never a model's own tensor names. So one patch
format covers every architecture, and a patch stays valid if a model's code renames a layer.

Hook points (``[head=h]`` or ``[index=j]`` may follow, to pick one head or unit):

- ``hook_tokens``: the input token ids (read only).
- ``hook_logits``: the output logits, ``[batch, positions, vocabulary]``.
- ``blocks.<i>.hook_resid_pre`` and ``blocks.<i>.hook_resid_post``: the residual stream
  before and after block ``i``.
- ``blocks.<i>.mlp.hook_in``: the MLP's input. ``blocks.<i>.mlp.hook_post``: its neuron
  activations, the input of ``W_out``. ``blocks.<i>.mlp.hook_out``: its output.
- ``blocks.<i>.attn.hook_z``: the heads' outputs, the input of ``W_O``.
  ``blocks.<i>.attn.hook_pattern``: the attention weights, ``[batch, head, query, key]``
  (read only; the model runs eager attention while a patch reads them).

Parameters, in ``nn.Linear`` orientation (``[out, in]``): ``blocks.<i>.mlp.W_in``,
``W_gate`` (gated MLPs), ``W_out`` and ``blocks.<i>.attn.W_O``, each with a ``b_*`` bias.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import torch
from torch import nn

from openinterpretability.patches.names import Name as Name
from openinterpretability.patches.names import parse as parse
from openinterpretability.patches.schema import PatchError

# Where each canonical part sits in a supported architecture, by config.model_type.
ARCHS: dict[str, dict[str, str]] = {
    "gpt_neox": {"layers": "gpt_neox.layers", "embed": "gpt_neox.embed_in", "mlp": "mlp",
                 "attn": "attention", "W_in": "mlp.dense_h_to_4h", "W_out": "mlp.dense_4h_to_h",
                 "W_O": "attention.dense"},
    "gpt2": {"layers": "transformer.h", "embed": "transformer.wte", "mlp": "mlp", "attn": "attn",
             "W_in": "mlp.c_fc", "W_out": "mlp.c_proj", "W_O": "attn.c_proj"},
    "qwen2": {"layers": "model.layers", "embed": "model.embed_tokens", "mlp": "mlp",
              "attn": "self_attn", "W_in": "mlp.up_proj", "W_gate": "mlp.gate_proj",
              "W_out": "mlp.down_proj", "W_O": "self_attn.o_proj"},
}  # fmt: skip
Hook = Callable[[torch.Tensor], torch.Tensor | None]


def _get(root: nn.Module, path: str) -> nn.Module:
    """Walk dotted attribute and integer index steps from ``root``.

    Args:
        root: Starting PyTorch module to traverse from.
        path: Dot-separated attribute names or integer indices.
    """
    for part in path.split("."):
        root = root[int(part)] if part.isdigit() else getattr(root, part)  # type: ignore[index]
    return root


class Graph:
    """The canonical graph of one loaded Hugging Face model.

    Args:
        model: Loaded Hugging Face transformer whose ``config.model_type`` is supported.
    """

    def __init__(self, model: nn.Module):
        kind = getattr(model.config, "model_type", "")
        if kind not in ARCHS:
            raise PatchError(f"no canonical graph for model type {kind!r}")
        self.model, self.kind, self.paths = model, kind, ARCHS[kind]
        self.layers = _get(model, self.paths["layers"])
        self.heads = int(model.config.num_attention_heads)

    def block(self, layer: int | None, part: str) -> nn.Module:
        """The module at ``part`` (a key of :data:`ARCHS`) in block ``layer``.

        Args:
            layer: Zero-based transformer block index.
            part: Architecture path key from :data:`ARCHS` (such as ``mlp`` or ``W_out``).

        Returns:
            Submodule resolved under ``self.layers[layer]``.

        Raises:
            PatchError: When ``layer`` is out of range or ``part`` is unsupported for this model.
        """
        if layer is None or not 0 <= layer < len(self.layers):
            raise PatchError(f"no block {layer} in a {len(self.layers)}-layer model")
        if part not in self.paths:
            raise PatchError(f"{self.kind} has no {part}")
        return _get(self.layers[layer], self.paths[part])

    def parameter(self, name: str) -> tuple[nn.Module, str]:
        """The module that holds parameter ``name``, and 'weight' or 'bias'.

        Args:
            name: Canonical parameter name (such as ``blocks.0.mlp.W_in``).

        Returns:
            Tuple ``(module, attr)`` where ``attr`` is ``"weight"`` or ``"bias"``.
        """
        n = parse(name)
        part = n.part.split(".")[-1]
        key = "W_" + part[2:] if part.startswith("b_") else part
        return self.block(n.layer, key), "bias" if part.startswith("b_") else "weight"

    def shape(self, name: str) -> tuple[int, ...]:
        """A parameter's shape, in ``nn.Linear`` orientation, read without its values.

        A bias has one value for each output of its weight, also when the model has no bias.

        Args:
            name: Canonical parameter name (such as ``blocks.0.mlp.W_in``).

        Returns:
            ``(out, in)`` for a weight, and ``(out,)`` for a bias.

        Examples:
            >>> from transformers import GPT2Config, GPT2LMHeadModel
            >>> config = GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=16)
            >>> graph = Graph(GPT2LMHeadModel(config))
            >>> graph.shape("blocks.0.mlp.W_out"), graph.shape("blocks.0.mlp.b_in")
            ((8, 32), (32,))
        """
        module, which = self.parameter(name)
        shape = tuple(module.weight.shape)
        if type(module).__name__ == "Conv1D":  # GPT-2 stores [in, out]
            shape = shape[::-1]
        return shape if which == "weight" else shape[:1]

    def weight(self, name: str) -> torch.Tensor:
        """A parameter's current value, in ``nn.Linear`` orientation, as float32.

        Args:
            name: Canonical parameter name to read from the model.

        Returns:
            Detached float32 parameter tensor transposed to ``[out, in]`` when needed.
        """
        module, which = self.parameter(name)
        value = getattr(module, which).detach().float()
        conv = type(module).__name__ == "Conv1D"  # GPT-2 stores [in, out]
        return value.t() if conv and which == "weight" else value


def on_output(module: nn.Module, fn: Hook, field: int = 0):
    """Hook ``fn`` on the output of ``module``. Its return value replaces the field.

    Args:
        module: PyTorch module whose forward output is hooked.
        fn: Callback that inspects or returns a replacement tensor.
        field: Tuple index to read and replace when ``module`` returns a tuple.

    Returns:
        Removable PyTorch forward hook handle.

    Examples:
        >>> m = nn.Identity()
        >>> h = on_output(m, lambda y: y + 1)
        >>> m(torch.ones(1, 2)).tolist()
        [[2.0, 2.0]]
        >>> h.remove()
    """

    def hook(_m, _args, out):
        """Forward hook wrapper that invokes ``fn`` on ``field`` of ``out``.

        Args:
            _m: Module instance passed by PyTorch.
            _args: Positional input tuple passed by PyTorch.
            out: Raw output tensor or tuple returned by ``module``.
        """
        value = out[field] if isinstance(out, tuple) else out
        new = fn(value)
        if new is None:
            return None
        if not isinstance(out, tuple):
            return new
        return (*out[:field], new, *out[field + 1 :])

    return module.register_forward_hook(hook)


def on_input(module: nn.Module, fn: Hook):
    """Hook ``fn`` on the first input of ``module``, positional or ``hidden_states``.

    Args:
        module: PyTorch module whose forward input is hooked.
        fn: Callback that inspects or returns a replacement input tensor.

    Returns:
        Removable PyTorch forward pre-hook handle.

    Examples:
        >>> m = nn.Identity()
        >>> h = on_input(m, lambda x: x * 2)
        >>> m(torch.ones(1, 2)).tolist()
        [[2.0, 2.0]]
        >>> h.remove()
    """

    def hook(_m, args, kwargs):
        """Forward pre-hook wrapper that invokes ``fn`` on the primary input.

        Args:
            _m: Module instance passed by PyTorch.
            args: Positional input tuple passed to ``module``.
            kwargs: Keyword arguments dict passed to ``module``.
        """
        if args:
            new = fn(args[0])
            return None if new is None else ((new, *args[1:]), kwargs)
        new = fn(kwargs["hidden_states"])
        return None if new is None else (args, {**kwargs, "hidden_states": new})

    return module.register_forward_pre_hook(hook, with_kwargs=True)


class PassStack:
    """Tensors that one hook leaves for a later hook of the same forward pass.

    Each thread has its own stack. A streamed model runs several passes at once, one in
    each thread (``harness.layer_major``). All these passes run the same hooks of a patch.
    So a later hook must take only the tensor that its own pass left (#10165).
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def _items(self) -> list[torch.Tensor]:
        """The calling thread's stack, empty at the thread's first use."""
        if not hasattr(self._local, "items"):
            self._local.items = []
        return self._local.items

    def push(self, x: torch.Tensor) -> None:
        """Put ``x`` on the calling thread's stack.

        Args:
            x: The tensor that a later hook of this pass reads.

        Examples:
            >>> s = PassStack()
            >>> s.push(torch.tensor(1.0))
            >>> len(s)
            1
        """
        self._items().append(x)

    def pop(self) -> torch.Tensor:
        """Remove the tensor that the calling thread put on its stack last.

        Returns:
            The tensor that this thread pushed last.

        Examples:
            >>> s = PassStack()
            >>> s.push(torch.tensor(2.0))
            >>> s.pop().item()
            2.0
        """
        return self._items().pop()

    def __len__(self) -> int:
        """The number of tensors on the calling thread's stack."""
        return len(self._items())


def hook_point(graph: Graph, name: str, fn: Hook):
    """Register ``fn`` at the hook point ``name``, and return the handle.

    Args:
        graph: Canonical model graph to attach the hook to.
        name: Canonical hook point name (such as ``blocks.0.mlp.hook_out``).
        fn: Callback that observes or modifies the tensor at ``name``.

    Returns:
        Removable PyTorch hook handle for ``name``.

    Raises:
        PatchError: When ``name`` is an unknown hook point or names a missing layer.
    """
    n = parse(name)
    if n.part == "hook_tokens":
        return on_input(_get(graph.model, graph.paths["embed"]), fn)
    if n.part == "hook_logits":
        return on_output(graph.model.get_output_embeddings(), fn)
    table = {
        "hook_resid_pre": lambda: on_input(graph.layers[n.layer], fn),
        "hook_resid_post": lambda: on_output(graph.layers[n.layer], fn),
        "mlp.hook_in": lambda: on_input(graph.block(n.layer, "mlp"), fn),
        "mlp.hook_post": lambda: on_input(graph.block(n.layer, "W_out"), fn),
        "mlp.hook_out": lambda: on_output(graph.block(n.layer, "mlp"), fn),
        "attn.hook_z": lambda: on_input(graph.block(n.layer, "W_O"), fn),
        "attn.hook_pattern": lambda: on_output(graph.block(n.layer, "attn"), fn, field=1),
    }
    if n.part not in table:
        raise PatchError(f"unknown hook point {name!r}")
    if n.layer is None or not 0 <= n.layer < len(graph.layers):
        raise PatchError(f"no block {n.layer} in a {len(graph.layers)}-layer model")
    return table[n.part]()


def parameter_hook(graph: Graph, name: str, fn: Callable[[torch.Tensor], torch.Tensor]):
    """Add ``fn(x)`` to the output of the layer that holds parameter ``name``.

    ``x`` is that layer's input. A weight edit ΔW adds ``x @ ΔWᵀ``, and a bias edit adds Δb.
    So the model's own weights are never written, and removal is exact.

    Args:
        graph: Canonical model graph that holds the target parameter.
        name: Canonical parameter name whose owning layer output is adjusted.
        fn: Callback mapping the layer's float32 input to the additive delta.

    Returns:
        Two-element list ``[pre_handle, post_handle]`` of removable PyTorch hook handles.
    """
    module, _ = graph.parameter(name)
    seen = PassStack()
    pre = module.register_forward_pre_hook(lambda _m, args: seen.push(args[0]))

    def post(_m, _args, out):
        """Add the delta computed from the saved layer input to ``out``.

        Args:
            _m: Module instance passed by PyTorch.
            _args: Positional input tuple passed by PyTorch.
            out: Layer output tensor to adjust in place of a weight edit.
        """
        x = seen.pop()
        return out + fn(x.float()).to(out.dtype)

    return [pre, module.register_forward_hook(post)]
