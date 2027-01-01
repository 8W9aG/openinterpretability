"""The experts forward that openinterpretability runs mixture-of-experts models with (docs/moe.md).

transformers 5 runs the experts of about 60 MoE architectures through
``ExpertsInterface``: an experts class decorated with ``use_experts_implementation`` looks
its forward up by name. :func:`experts_forward` is registered there as ``openinterpretability``,
and :func:`use_openinterpretability_experts` selects it when a model loads. It is the ``eager``
forward written out once for every layout the decorator describes, with two additions:

* Each expert's hidden activation passes through the hook of :func:`expert_hook`
  before the down projection. That is where an expert neuron is read and edited.
* In a streamed model (``--memory stream``) the experts' tensors stay on disk, and the
  forward reads only the routed experts' slices of them (:func:`expert_weight`). One
  expert of Mistral Large 4 is about 113 MB in FP8, and all 128 of a layer 14.5 GB.

``scripts/moe_experts_check.py`` and ``tests/test_moe.py`` compare it with ``eager``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from torch import nn

EXPERTS_IMPLEMENTATION = "openinterpretability"

# fn(act [tokens, d_expert], expert index, token indices, routing weights) -> act
ExpertHook = Callable[[torch.Tensor, int, torch.Tensor, torch.Tensor], torch.Tensor]

_hooks = threading.local()  # per thread, as the layer-major review needs


def _linear(x: torch.Tensor, weight: torch.Tensor, bias, transposed: bool) -> torch.Tensor:
    """Apply a linear projection using ``weight`` and an optional ``bias``.

    Args:
        x: Input activations ``[tokens, in_features]``.
        weight: Projection matrix for one expert.
        bias: Optional bias vector, or ``None`` when the projection has no bias.
        transposed: Whether ``weight`` is stored as ``[in_features, out_features]``.
    """
    weight = weight.to(x.device, x.dtype)  # a streamed slice is read to the CPU
    y = x @ weight if transposed else x @ weight.T
    return y if bias is None else y + bias.to(x.device, x.dtype)


def experts_forward(experts, hidden, top_k_index, top_k_weights) -> torch.Tensor:
    """The routed experts' summed, weighted outputs ``[tokens, d_model]``.

    ``top_k_index`` and ``top_k_weights`` are each token's chosen experts and their
    routing weights ``[tokens, k]``. An index of ``num_experts`` or more is an
    expert-parallel placeholder, and is skipped.

    Args:
        experts: Decorated experts module providing weights, flags, and activation helpers.
        hidden: Token hidden states ``[tokens, d_model]`` entering the experts block.
        top_k_index: Routed expert indices ``[tokens, k]`` selected for each token.
        top_k_weights: Routing weights ``[tokens, k]`` paired with ``top_k_index``.

    Returns:
        Summed, routing-weighted expert outputs of shape ``[tokens, d_model]``.

    Examples:
        >>> from types import SimpleNamespace
        >>> experts = SimpleNamespace(
        ...     num_experts=1,
        ...     has_gate=False,
        ...     has_bias=False,
        ...     is_transposed=False,
        ...     has_post_expert_norm=False,
        ...     up_proj=torch.ones(1, 2, 2),
        ...     down_proj=torch.ones(1, 2, 2),
        ...     act_fn=torch.relu,
        ... )
        >>> experts_forward(
        ...     experts, torch.ones(1, 2), torch.tensor([[0]]), torch.tensor([[0.5]])
        ... ).tolist()
        [[2.0, 2.0]]
    """
    out = torch.zeros_like(hidden)
    hook = getattr(_hooks, "by_module", {}).get(id(experts))
    up = "gate_up_proj" if experts.has_gate else "up_proj"
    # Iterate only routed expert indices so streamed passes skip unrouted disk slices.
    for e in (i for i in torch.unique(top_k_index).tolist() if i < experts.num_experts):
        tokens, slot = torch.where(top_k_index == e)
        pre = _linear(
            hidden[tokens],
            expert_weight(experts, up, e),
            _bias(experts, up, e),
            experts.is_transposed,
        )
        act = experts._apply_gate(pre) if experts.has_gate else experts.act_fn(pre)
        weights = top_k_weights[tokens, slot]
        if hook is not None:
            act = hook(act, e, tokens, weights)
        down = expert_weight(experts, "down_proj", e)
        y = _linear(act, down, _bias(experts, "down_proj", e), experts.is_transposed)
        if experts.has_post_expert_norm:
            y = experts.post_expert_norm(y)
        out.index_add_(0, tokens, (y * weights[:, None]).to(out.dtype))
    return out


def _bias(experts: nn.Module, name: str, e: int) -> torch.Tensor | None:
    """Return expert ``e``'s bias slice for projection ``name``, or ``None`` if absent.

    Args:
        experts: Experts module owning the stacked bias parameters.
        name: Projection attribute name whose ``_bias`` suffix is read.
        e: Expert index to slice.
    """
    return expert_weight(experts, f"{name}_bias", e) if experts.has_bias else None


def expert_weight(experts: nn.Module, name: str, e: int) -> torch.Tensor:
    """Expert ``e``'s slice of the stacked tensor ``name``, read from disk if streamed.

    Args:
        experts: Experts module owning the stacked parameter.
        name: Attribute name of the stacked weight or bias tensor.
        e: Expert index to read.

    Returns:
        Weight or bias slice for expert ``e``.

    Examples:
        >>> from types import SimpleNamespace
        >>> experts = SimpleNamespace(down_proj=torch.tensor([[[1.0]], [[2.0]]]))
        >>> expert_weight(experts, "down_proj", 1).tolist()
        [[2.0]]
    """
    param = getattr(experts, name)
    if param.device.type != "meta":
        return param[e]
    weights = experts._hf_hook.weights_map  # streamed: the tensor stays on disk
    return weights.dataset.slice(weights.prefix + name, e).to(param.dtype)


@contextmanager
def expert_hook(experts: nn.Module, fn: ExpertHook) -> Iterator[None]:
    """Pass every expert's hidden activation in ``experts`` through ``fn``, in this thread.

    Args:
        experts: Experts module to intercept in the current thread.
        fn: Hook called on each routed expert's hidden activations before down projection.

    Yields:
        None while ``fn`` intercepts hidden activations of ``experts`` in this thread.

    Examples:
        >>> mod = nn.Linear(2, 2)
        >>> with expert_hook(mod, lambda act, e, t, w: act):
        ...     id(mod) in _hooks.by_module
        True
        >>> id(mod) in _hooks.by_module
        False
    """
    by_module = getattr(_hooks, "by_module", None)
    if by_module is None:
        by_module = _hooks.by_module = {}
    previous = by_module.get(id(experts))
    by_module[id(experts)] = fn
    try:
        yield
    finally:
        if previous is None:
            del by_module[id(experts)]
        else:
            by_module[id(experts)] = previous


def experts_modules(model: nn.Module) -> list[nn.Module]:
    """The experts modules that ``use_experts_implementation`` decorated, in model order.

    Args:
        model: Loaded language model to inspect.

    Returns:
        List of decorated experts submodules in model traversal order.

    Examples:
        >>> experts_modules(nn.Linear(2, 2))
        []
    """
    return [m for m in model.modules() if hasattr(m, "has_gate") and hasattr(m, "down_proj")]


def use_openinterpretability_experts(model: nn.Module) -> bool:
    """Run ``model``'s experts with :func:`experts_forward`; False if it has none.

    In a streamed model each experts module's tensors then stay on disk between passes.
    Each pass reads only the routed experts' slices of them.

    Args:
        model: Loaded language model whose experts implementation is configured.

    Returns:
        True when ``model`` has experts modules and was configured, else False.

    Examples:
        >>> use_openinterpretability_experts(nn.Linear(2, 2))
        False
    """
    experts = experts_modules(model)
    if not experts:
        return False
    _register()
    model.set_experts_implementation(EXPERTS_IMPLEMENTATION)
    for module in experts:
        hook = getattr(module, "_hf_hook", None)
        if hook is not None and hook.offload:
            hook.offload = False  # the forward reads slices: don't load the whole stack
    return True


def experts_implementation(model: nn.Module) -> str | None:
    """The experts forward ``model`` runs with, or ``None`` if it has no experts.

    Args:
        model: Loaded language model to inspect.

    Returns:
        Configured experts implementation name, or None when ``model`` has no experts.

    Examples:
        >>> experts_implementation(nn.Linear(2, 2)) is None
        True
    """
    if not experts_modules(model):
        return None
    return getattr(model.config, "_experts_implementation", None)


def _register() -> None:
    """Register :func:`experts_forward` with ``transformers.integrations.moe`` once."""
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, ExpertsInterface

    if EXPERTS_IMPLEMENTATION not in ALL_EXPERTS_FUNCTIONS:
        ExpertsInterface.register(EXPERTS_IMPLEMENTATION, experts_forward)
