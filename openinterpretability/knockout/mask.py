"""Attention-edge knockout: block what one query position reads from chosen key positions.

Geva et al. (2023, §5) block the last position's attention to source positions in a window
of layers. Then they measure the change in the prediction
(``docs/literature/dissecting-factual-recall.md``, #5059). A head ablation removes all of a
head's output. A knockout blocks only the chosen edges, in every head of each layer, and
the softmax gives the other edges the blocked weight.

The block is an edit of the additive attention mask that each layer's attention module
gets. The score of a blocked edge is set to the dtype's minimum before the softmax. In
transformers 5, SDPA attention gets no mask and uses ``is_causal``. The hook then builds
the causal mask first, so eager and SDPA attention give the same result. Flash attention
takes no dense mask, so it is refused.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager

import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hook_helpers import _get_path


def attention_module(runner, layer: int) -> torch.nn.Module:
    """The attention module of ``layer``: the parent of its attention output projection.

    Args:
        runner: Model runner whose layout names the attention output projection.
        layer: Zero-based transformer layer index.

    Returns:
        The module.

    Examples:
        >>> from types import SimpleNamespace
        >>> from torch import nn
        >>> from openinterpretability.harness.hooks import NeuronHookRunner
        >>> attn = nn.ModuleDict({"o_proj": nn.Linear(6, 4)})
        >>> layer = nn.ModuleDict({"mlp": nn.ModuleDict({"down_proj": nn.Linear(8, 4)}),
        ...                        "self_attn": attn})
        >>> model = nn.ModuleDict({"layers": nn.ModuleList([layer])})
        >>> model.config = SimpleNamespace(num_attention_heads=2)
        >>> attention_module(NeuronHookRunner(model), 0) is attn
        True
    """
    runner.attn_out(layer)  # resolves the path on first use
    parent = runner._attn_out_path.rsplit(".", 1)[0]
    return _get_path(runner.layers[layer], parent)


def blocked_mask(
    mask: torch.Tensor | None, length: int, query: int, keys: Sequence[int], like: torch.Tensor
) -> torch.Tensor:
    """``mask`` with the edges from ``query`` to each of ``keys`` blocked.

    A ``None`` mask becomes the causal additive mask ``[1, 1, length, length]`` first. A
    bool mask (``True`` = attend) gets ``False`` at the blocked edges. A float mask is
    additive, and gets the dtype's minimum there.

    Args:
        mask: The attention mask the layer got, or ``None`` when it relies on causality.
        length: Number of positions in the sequence.
        query: Query position, from zero. A negative value counts from the end.
        keys: Key positions, from zero, whose edges from ``query`` are blocked.
        like: Tensor whose dtype and device a new mask takes.

    Returns:
        A new mask. ``mask`` itself is not changed.

    Examples:
        >>> m = blocked_mask(None, 3, -1, [0], torch.zeros(1))
        >>> (m[0, 0] < -1e30).int().tolist()
        [[0, 1, 1], [0, 0, 1], [1, 0, 0]]
        >>> blocked_mask(torch.ones(1, 1, 2, 2, dtype=torch.bool), 2, 1, [0], m)[0, 0].tolist()
        [[True, True], [False, True]]
    """
    if mask is None:
        low = torch.finfo(like.dtype).min
        future = torch.ones(length, length, dtype=torch.bool, device=like.device).triu(1)
        mask = torch.zeros(1, 1, length, length, dtype=like.dtype, device=like.device)
        mask = mask.masked_fill(future, low)
    else:
        mask = mask.clone()
    blocked = False if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
    q = query % length
    for k in keys:
        mask[..., q, k] = blocked
    return mask


def _hook(query: int, keys: Sequence[int]):
    """Build a forward pre-hook (with kwargs) that blocks the edges in the layer's mask.

    Args:
        query: Query position whose reads are blocked.
        keys: Key positions that ``query`` may no longer read.
    """

    def hook(_module, args, kwargs):
        """Replace the ``attention_mask`` keyword with the blocked mask.

        Args:
            _module: The attention module about to run (not read).
            args: Its positional arguments; the first is the hidden states if any.
            kwargs: Its keyword arguments, with ``attention_mask``.
        """
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        mask = kwargs.get("attention_mask")
        kwargs["attention_mask"] = blocked_mask(mask, hidden.shape[-2], query, keys, hidden)
        return args, kwargs

    return hook


@contextmanager
def edge_knockout(runner, layers: Iterable[int], query: int, keys: Sequence[int]) -> Iterator[None]:
    """Block the attention from ``query`` to ``keys`` in every head of ``layers``.

    Args:
        runner: Model runner whose model runs inside the block.
        layers: Layer indices whose attention edges are blocked.
        query: Query position, from zero. A negative value counts from the end.
        keys: Key positions, from zero, that ``query`` may not read in those layers.

    Yields:
        Nothing. The block holds while the ``with`` body runs.

    Raises:
        ArchitectureNotSupportedError: The model uses flash attention, which takes no mask.

    Examples:
        >>> import torch
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.harness.hooks import NeuronHookRunner
        >>> _ = torch.manual_seed(0)
        >>> config = GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=10, eos_token_id=0,
        ...                     bos_token_id=0)
        >>> runner = NeuronHookRunner(GPT2LMHeadModel(config).eval())
        >>> ids = torch.tensor([1, 2, 3])
        >>> with torch.no_grad():
        ...     clean = runner.model(ids[None]).logits[0]
        ...     with edge_knockout(runner, [0, 1], -1, [0]):
        ...         blocked = runner.model(ids[None]).logits[0]
        >>> torch.equal(clean[:2], blocked[:2]), torch.equal(clean[2], blocked[2])
        (True, False)
    """
    backend = str(getattr(getattr(runner.model, "config", None), "_attn_implementation", ""))
    if backend.startswith("flash"):
        raise ArchitectureNotSupportedError(
            f"edge knockout needs a dense attention mask; {backend} has none: load with "
            'attn_implementation="eager" or "sdpa"'
        )
    handles = []
    try:
        for layer in layers:
            module = attention_module(runner, layer)
            handles.append(module.register_forward_pre_hook(_hook(query, keys), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()
