"""The ``reroute`` op: a mask on the attention edges of a layer (issue #5298).

An edge goes from a query position to a key position that it reads. ``reroute`` scales the
weight of the chosen edges by ``1 - factor``, and the softmax gives the rest to the other
edges of the same query. Factor 0 changes nothing, and factor 1 cuts the edges, as the
knockout of :mod:`openinterpretability.knockout.mask` does (#5059). A gate acts at each
query position.

The target is ``blocks.<i>.attn.hook_pattern``, once for each layer. ``params``:

- ``keys`` (a list of positions) or ``key_tokens`` (a list of token ids): the keys whose
  edges are chosen. The op needs exactly one of the two.
- ``queries``: a list of positions, by default all. A negative position counts from the end.
- ``heads``: a list of heads, by default all.

A query whose every visible edge is chosen keeps its pattern, because no other edge can take
the weight.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

from openinterpretability.patches.graph import PassStack, parse
from openinterpretability.patches.schema import Op, PatchError

if TYPE_CHECKING:
    from openinterpretability.patches.apply import _Context

PATTERN = "attn.hook_pattern"  # the part that a reroute op targets
CACHES = ("layer_past", "past_key_values", "cache")  # an attention module's cache arguments


def rerouted(mask: torch.Tensor | None, chosen: torch.Tensor, factor: torch.Tensor,
             like: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The additive attention mask that scales the ``chosen`` edges by ``1 - factor``.

    Args:
        mask: The mask that the layer got: additive, bool (``True`` = attend), or None when
            the layer relies on causality.
        chosen: A bool tensor that broadcasts to ``[batch, heads, query, key]``.
        factor: Values in [0, 1] that broadcast to the same shape.
        like: A tensor with the dtype and the device of the new mask.

    Returns:
        An additive mask, ``[batch, heads, query, key]``.

    Examples:
        >>> chosen = torch.tensor([[True, False], [True, False]])[None, None]
        >>> m = rerouted(None, chosen, torch.tensor(0.5), torch.zeros(1))
        >>> m.softmax(-1)[0, 0].tolist()  # position 0 sees only itself, so it keeps its edge
        [[1.0, 0.0], [0.3333333432674408, 0.6666666865348816]]
    """
    n = chosen.shape[-1]
    low = torch.finfo(like.dtype).min
    if mask is None:
        everywhere = {
            "dtype": torch.bool,
            "device": like.device,
        }  # pragma: no mutate, equivalent: CPU
        mask = torch.ones(1, 1, n, n, **everywhere).tril()
    if mask.dtype == torch.bool:
        mask = torch.zeros_like(mask, dtype=like.dtype).masked_fill(~mask, low)
    visible = mask > low / 2
    elsewhere = (visible & ~chosen).any(-1, keepdim=True)
    term = torch.log1p(-factor.clamp(0.0, 1.0)).to(mask.dtype)
    return torch.where(chosen & visible & elsewhere, (mask + term).clamp(min=low), mask)


def _positions(where: Iterable[int], n: int, like: torch.Tensor) -> torch.Tensor:
    """A bool tensor of length ``n`` that is True at the positions ``where``.

    Args:
        where: Positions. A negative one counts from the end, and one past the end is ignored.
        n: The number of positions.
        like: A tensor on the device of the result.
    """
    kind = {"dtype": torch.bool, "device": like.device}  # pragma: no mutate, equivalent: CPU
    found = torch.zeros(n, **kind)
    found[[int(p) for p in where if -n <= int(p) < n]] = True
    return found


def _chosen(p: dict, tokens: torch.Tensor, heads: int) -> torch.Tensor:
    """The chosen edges of one forward pass, ``[batch, heads, query, key]``.

    Args:
        p: The op's parameters.
        tokens: The input token ids, ``[batch, positions]``.
        heads: The number of heads of the layer.
    """
    n = tokens.shape[1]
    if "keys" in p:
        keys = _positions(p["keys"], n, tokens).expand_as(tokens)
    else:
        wanted = torch.tensor(p["key_tokens"])
        keys = torch.isin(tokens, wanted.to(tokens.device))  # pragma: no mutate, equivalent: CPU
    queries = _positions(p.get("queries", range(n)), n, tokens)
    of_head = _positions(p.get("heads", range(heads)), heads, tokens)
    return keys[:, None, None, :] & queries[None, None, :, None] & of_head[None, :, None, None]


def _check(ctx: _Context, op: Op) -> None:
    """Raise :class:`PatchError` for a reroute op that can't be installed.

    Args:
        ctx: Shared hook context for the active patch chain.
        op: The ``reroute`` operation.
    """
    if ("keys" in op.params) == ("key_tokens" in op.params):
        raise PatchError(f"reroute op {op.op_id!r} needs either keys or key_tokens")
    wrong = [t for t in op.targets if parse(t).part != PATTERN]
    if wrong or not op.targets:
        raise PatchError(f"reroute op {op.op_id!r} targets blocks.<i>.{PATTERN}, not {wrong}")
    if str(ctx.graph.model.config._attn_implementation).startswith("flash"):
        raise PatchError("a reroute op needs a dense attention mask, which flash attention lacks")


def reroute(ctx: _Context, ref: str, op: Op) -> None:
    """Install a ``reroute`` op: scale the weight of the chosen attention edges.

    An op that names no keys, or two kinds of keys, or another target gives a
    :class:`~.schema.PatchError`. So does a model that runs flash attention, or a pass that
    continues a cache.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``reroute`` operation, with one target for each layer.

    Examples:
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.patches.apply import applied, logits
        >>> config = GPT2Config(n_layer=1, n_embd=4, n_head=1, vocab_size=8)
        >>> model, ids = GPT2LMHeadModel(config).eval(), torch.tensor([[1, 2, 3]])
        >>> op = Op(op_id="r", type="reroute", targets=["blocks.0.attn.hook_pattern"],
        ...         params={"keys": [0], "queries": [-1]})
        >>> base = logits(model, ids)
        >>> with applied(model, [("p:r", op)]):
        ...     cut = logits(model, ids)
        >>> torch.allclose(cut[:, :2], base[:, :2]), torch.allclose(cut[:, 2], base[:, 2])
        (True, False)
    """
    _check(ctx, op)
    for target in op.targets:
        _reroute_layer(ctx, ref, op, parse(target).layer)


def _reroute_layer(ctx: _Context, ref: str, op: Op, layer: int | None) -> None:
    """Install the mask of a ``reroute`` op on one layer.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``reroute`` operation.
        layer: The layer's index.
    """
    module = ctx.graph.block(layer, "attn")
    seen = PassStack()  # per thread (#10165)
    ctx.at("hook_tokens", seen.push)

    def hook(_module, args, kwargs):
        """Replace the layer's ``attention_mask`` with the rerouted mask.

        Args:
            _module: The attention module, which is not read.
            args: Its positional arguments. The first is the hidden states, if any.
            kwargs: Its keyword arguments.
        """
        tokens = seen.pop()
        caches = [kwargs[name] for name in CACHES if kwargs.get(name) is not None]
        if any(c.get_seq_length(layer) for c in caches):
            raise PatchError("a reroute op needs every position in one pass: use_cache=False")
        states = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        # [batch, query, 1] with a gate, and a scalar without one.
        factor = ctx.factor(op, ref, states)
        factor = factor[:, None] if factor.dim() else factor
        chosen = _chosen(op.params, tokens, ctx.graph.heads)
        mask = rerouted(kwargs.get("attention_mask"), chosen, factor, states)
        return args, {**kwargs, "attention_mask": mask}

    ctx.handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
