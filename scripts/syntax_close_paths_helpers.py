"""Shared hooks, caches, and prompt builders for ``syntax_close_paths.py``.

This module holds the intervention hooks, component patching helpers, forward-pass
caches, and log-odds helpers that ``syntax_close_paths.py`` and its sibling scripts use.
"""

from __future__ import annotations

import math

import torch
from syntax_followups import closer_chain, counts_for
from syntax_probes import ROUND_DEPTH_POLES, TARGETS, calls

POLE = ROUND_DEPTH_POLES[0]  # L2 N676+
TARGET_LAYER = 8  # the MLP that carries most of L3H5's effect at depth 3
READER = ("head", 3, 5)  # L3H5, the head that carries most of the pole's effect


def log_odds(runner, ids: torch.Tensor, **hooks) -> float:
    """Return the log-odds of a closer as the next token after ``ids``.

    Args:
        runner: The model runner.
        ids: Input token id tensor for one prompt.
        hooks: Intervention keyword arguments passed to the runner.
    """
    logits = runner.run_with_interventions(ids.unsqueeze(0), **hooks)[0, -1].float()
    probs = logits.softmax(-1).cpu()
    p = float(probs[counts_for(runner, len(probs)) > 0].sum())
    return math.log(max(p, 1e-12) / max(1 - p, 1e-12))


def chain_items(runner, depth: int, closed: bool) -> list[torch.Tensor]:
    """Return each item's token ids after the model's most probable closers.

    With ``closed`` false, the ids end after the first closer, with brackets still open.
    With ``closed``, they end after the chain has closed every bracket. Items whose chain
    does not reach that state are left out.

    Args:
        runner: The model runner.
        depth: Number of open brackets in each call prompt.
        closed: If true, end after all brackets close. Otherwise end after the first closer.
    """
    out = []
    for k, target in enumerate(TARGETS):
        ids = runner.encode([f"out = {calls(depth, k)}first,{target}"])["input_ids"][0]
        chain = closer_chain(runner, ids, depth)
        steps = chain["steps"]
        want = 1 if not closed else len(steps) - 1
        if want >= len(steps) or (steps[want]["open"] > 0) == closed:
            continue
        added = chain["tokens"][:want]
        out.append(torch.cat([ids, torch.tensor(added, device=ids.device)]))
    return out


def ablate_at(positions: str):
    """Return an intervention that zeroes L2 N676+ at ``positions``: all, last or before.

    Args:
        positions: Where to ablate: ``all``, ``last`` or ``before``.
    """
    _, neuron, pole = POLE

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Zero the selected positions of L2 N676+ in ``act``.

        Args:
            act: Layer 2 MLP activations tensor.
        """
        act = act.clone()
        part = act[..., neuron]
        # Clamp only the target pole's direction so the opposite pole stays intact.
        kept = part.clamp(max=0) if pole == "positive" else part.clamp(min=0)
        if positions == "all":
            act[..., neuron] = kept
        elif positions == "last":
            act[..., -1, neuron] = kept[..., -1]
        else:
            act[..., :-1, neuron] = kept[..., :-1]
        return act

    return intervene


def record(cache: dict, key: tuple):
    """Return a hook that stores its input in ``cache[key]`` and changes nothing.

    Args:
        cache: Dictionary to store the recorded activation tensor.
        key: Key under which to store the activation tensor.
    """

    def hook(act: torch.Tensor) -> None:
        """Store a detached copy of ``act`` in ``cache``.

        Args:
            act: Component output tensor from the forward pass.
        """
        cache[key] = act.detach().clone()

    return hook


def components(runner) -> list[tuple[str, int, int | None]]:
    """Return every head and MLP after the pole, as (kind, layer, head).

    Args:
        runner: The model runner.
    """
    first = POLE[0]
    heads = [
        ("head", layer, h) for layer in range(first, runner.n_layers) for h in range(runner.n_heads)
    ]
    mlps = [("mlp", layer, None) for layer in range(first + 1, runner.n_layers)]
    return [*heads, *mlps]


def run_cached(runner, ids: torch.Tensor, ablated: bool) -> dict:
    """Return every head and MLP output of one run, with the pole ablated or not.

    Args:
        runner: The model runner.
        ids: Input token id tensor for one prompt.
        ablated: If true, ablate L2 N676+ at every position.
    """
    cache: dict = {}
    heads = {layer: record(cache, ("head", layer)) for layer in range(runner.n_layers)}
    mlps = {layer: record(cache, ("mlp", layer)) for layer in range(runner.n_layers)}
    hooks = {"head_interventions": heads, "output_interventions": mlps}
    if ablated:
        hooks["interventions"] = {POLE[0]: ablate_at("all")}
    runner.run_with_interventions(ids.unsqueeze(0), **hooks)
    return cache


def patch(source: dict, kind: str, layer: int, head: int | None, width: int) -> dict:
    """Return the hooks that put one component's output from ``source`` into a run.

    Args:
        source: Cached component activations from a prior run.
        kind: Component type, either ``head`` or ``mlp``.
        layer: Layer index of the component to patch.
        head: Attention head index, or None for an MLP.
        width: Width in dimensions of one attention head.
    """
    stored = source[(kind, layer)]
    if kind == "mlp":
        return {"output_interventions": {layer: lambda act: stored.to(act.dtype)}}

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Replace the target head slice in ``act`` with ``stored``.

        Args:
            act: Layer attention head-concatenated tensor.
        """
        act = act.clone()
        cut = slice(head * width, (head + 1) * width)
        act[..., cut] = stored[..., cut].to(act.dtype)
        return act

    return {"head_interventions": {layer: intervene}}


def mean_log_odds(runner, found, hooks_per_item) -> float:
    """Return the mean log-odds over ``found``, each item run with its own hooks.

    Args:
        runner: The model runner.
        found: Prompt token id tensors to evaluate.
        hooks_per_item: Per-prompt intervention dicts matching ``found``.
    """
    values = [
        log_odds(runner, ids, **hooks) for ids, hooks in zip(found, hooks_per_item, strict=True)
    ]
    return sum(values) / len(values)


def noise_reader(runner, found, ablated_runs, held_per_item=None) -> float:
    """Return the mean log-odds with L3H5 noised, and other components held as given.

    ``held_per_item`` gives, for each item, extra hooks (by hook kind, then layer) that
    hold a later component at its clean value. They join the hooks that noise L3H5.

    Args:
        runner: The model runner.
        found: Prompt token id tensors for one depth.
        ablated_runs: Cached ablated component outputs per prompt.
        held_per_item: Optional per-prompt hooks holding later components clean.
    """
    width = runner.head_dim(0)
    _, layer, head = READER
    hooks_per_item = []
    for k, a in enumerate(ablated_runs):
        hooks = patch(a, "head", layer, head, width)
        for name, by_layer in (held_per_item[k] if held_per_item else {}).items():
            hooks[name] = {**hooks.get(name, {}), **by_layer}
        hooks_per_item.append(hooks)
    return mean_log_odds(runner, found, hooks_per_item)


def scale_pole(pole, factor: float):
    """Return an intervention that multiplies one pole's strength by ``factor``.

    Args:
        pole: Pole tuple ``(layer, neuron, sign)`` to scale.
        factor: Multiplier applied to the pole's strength.
    """
    _, neuron, sign = pole

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Scale the target pole's activations in ``act`` by ``factor``.

        Args:
            act: Layer MLP activations tensor.
        """
        act = act.clone()
        part = act[..., neuron]
        kept = part.clamp(max=0) if sign == "positive" else part.clamp(min=0)
        act[..., neuron] = kept + (part - kept) * factor
        return act

    return intervene


def hold_neuron(clean_act: torch.Tensor, neuron: int) -> dict:
    """Return the hooks that hold one L8 neuron at its clean activation.

    Args:
        clean_act: Clean layer 8 activations for one prompt.
        neuron: Neuron index to restore to its clean value.
    """

    def restore(act: torch.Tensor) -> torch.Tensor:
        """Replace ``neuron`` activations in ``act`` with ``clean_act``.

        Args:
            act: Layer 8 MLP activations tensor.
        """
        act = act.clone()
        act[0, :, neuron] = clean_act[:, neuron].to(act.dtype).to(act.device)
        return act

    return {"interventions": {TARGET_LAYER: restore}}
