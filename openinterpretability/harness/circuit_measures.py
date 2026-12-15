"""Measure a circuit on a task: neurons and heads, ablated together (issue #4284, part B).

A circuit's members are neurons and attention heads (``docs/circuits-and-hubs.md``). A
task is a set of clean and corrupted prompt pairs with a metric (:class:`PairTask`). Each
member is ablated to its mean over the task's clean and corrupted prompts, at each
position, as in ``scripts/sva_circuit.py``. Every measure is relative to ablating all
neurons and heads: (m − m(none)) / (m(all) − m(none)).

* :func:`measures` gives *faithfulness* (the share that the members keep alone) and
  *necessity* (the share lost when they are ablated).
* :func:`null_necessity` gives the necessity of random member sets with the same layers
  and kinds, the null that the pilot (#4283) proposed as the gate.
* :func:`attribution` ranks every neuron and head by attribution patching: the clean
  minus corrupted activation, times the metric's gradient on the corrupted prompts. A
  task hypothesis grows its members from a wiring cluster with :func:`grow`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from dataclasses import dataclass

import torch

MEMBER = re.compile(r"L(\d+)/([NH])(\d+)")


@dataclass(frozen=True, order=True)
class Member:
    """One neuron (``N``) or attention head (``H``) of a circuit."""

    kind: str
    layer: int
    index: int

    @classmethod
    def parse(cls, text: str) -> Member:
        """From ``L4/N2999``, ``L7/H2`` or a unit page such as ``models/m/L4/N2999.html``.

        Args:
            text: Unit label or page path containing ``L<layer>/<kind><index>``.

        Returns:
            Parsed circuit member with kind, layer, and index.

        Raises:
            ValueError: When ``text`` contains no neuron or head label.

        Examples:
            >>> Member.parse("models/m/L4/N2999.html")
            Member(kind='N', layer=4, index=2999)
        """
        found = MEMBER.search(text)
        if found is None:
            raise ValueError(f"not a neuron or head: {text}")
        return cls(found.group(2), int(found.group(1)), int(found.group(3)))

    def __str__(self) -> str:
        return f"L{self.layer}/{self.kind}{self.index}"


class PairTask:
    """Clean and corrupted prompts of equal length, and the target each one predicts.

    The metric is logit(the clean prompt's target) − logit(the corrupted prompt's) at
    the last position.

    Args:
        clean: Token ID sequences for the clean prompts.
        corrupted: Token ID sequences for the paired corrupted prompts.
        good: Target token ID predicted by each clean prompt.
        bad: Competing target token ID predicted by each corrupted prompt.
    """

    def __init__(self, clean, corrupted, good, bad):
        self.clean, self.corrupted = torch.tensor(clean), torch.tensor(corrupted)
        self.good, self.bad = torch.tensor(good), torch.tensor(bad)
        if self.clean.shape != self.corrupted.shape:
            raise ValueError("a clean prompt and its pair have different token counts")

    def metric(self, logits: torch.Tensor) -> torch.Tensor:
        """The metric of each prompt.

        Args:
            logits: Model output logits of shape ``[batch, seq, vocab]``.

        Returns:
            Float tensor of clean-minus-corrupted target logit differences per prompt.

        Examples:
            >>> task = PairTask([[1, 2]], [[1, 3]], [0], [1])
            >>> task.metric(torch.tensor([[[0.0, 0.0], [3.0, 1.0]]])).tolist()
            [2.0]
        """
        last = logits[:, -1].float()
        rows = torch.arange(last.shape[0], device=last.device)
        return last[rows, self.good.to(last.device)] - last[rows, self.bad.to(last.device)]


def _by_layer(members: Iterable[Member], kind: str) -> dict[int, list[int]]:
    """Group member indices by layer for one member ``kind``.

    Args:
        members: Circuit members to filter and group.
        kind: Member kind to keep (``"N"`` for neurons or ``"H"`` for heads).
    """
    out: dict[int, list[int]] = {}
    for m in members:
        if m.kind == kind:
            out.setdefault(m.layer, []).append(m.index)
    return out


def _encode(runner, ids: torch.Tensor) -> dict:
    """Wrap token IDs in an input mapping on ``runner``'s device.

    Args:
        runner: Hook runner supplying the target device.
        ids: Token ID tensor of shape ``[batch, seq]``.
    """
    return {"input_ids": ids.to(runner.device)}


@torch.no_grad()
def task_means(runner, task: PairTask) -> tuple[dict, dict]:
    """``(neurons, heads)``: each layer's mean activation over the task's prompts, by position.

    Args:
        runner: Hook runner wrapping the model under test.
        task: Prompt pairs whose activations are averaged.

    Returns:
        Tuple ``(neurons, heads)`` mapping each layer index to its position-wise mean tensor.
    """
    neurons: dict[int, torch.Tensor] = {}
    heads: dict[int, torch.Tensor] = {}
    both = torch.cat([task.clean, task.corrupted])
    layers = range(runner.n_layers)

    def keep(store, layer):
        """Build a forward hook that saves the mean activation for ``layer``.

        Args:
            store: Dictionary mapping layer index to its mean activation tensor.
            layer: Layer index to record into ``store``.
        """

        def record(act):
            """Store the batch-mean activation for the bound layer.

            Args:
                act: Layer activation tensor from the combined clean and corrupted pass.
            """
            store[layer] = act.float().mean(0)

        return record

    with runner.hooks({n: keep(neurons, n) for n in layers}, None,
                      {n: keep(heads, n) for n in layers}):  # fmt: skip
        runner.forward(_encode(runner, both))
    return neurons, heads


def _masks(runner, members, kind: str, keep: bool, layer: int) -> torch.Tensor | None:
    """The positions to replace with the mean in one layer, or None for none.

    Args:
        runner: Hook runner providing layer widths and head dimensions.
        members: Circuit members that are either ablated or kept.
        kind: Member kind (``"N"`` for neurons or ``"H"`` for heads).
        keep: Whether to ablate every unit except ``members``.
        layer: Layer index for which to build the mask.
    """
    head_dim = runner.head_dim(layer) if kind == "H" else 1
    width = runner.n_heads * head_dim if kind == "H" else runner.mlp_width(layer)
    chosen = _by_layer(members, kind).get(layer, [])
    mask = torch.full((width,), keep)  # True: replace
    for index in chosen:
        mask[index * head_dim : (index + 1) * head_dim] = not keep
    return mask if mask.any() else None


@torch.no_grad()
def ablated(runner, task: PairTask, means, members=(), keep: bool = False) -> float:
    """The mean metric on the clean prompts with members ablated.

    With ``keep``, every neuron and head *but* ``members`` is ablated; otherwise only
    ``members`` are. ``keep`` with no members ablates everything.

    Args:
        runner: Hook runner wrapping the model under test.
        task: Prompt pairs scored on their clean prompts.
        means: ``(neuron_means, head_means)`` tuple from :func:`task_means`.
        members: Circuit members to ablate, or to keep when ``keep`` is true.
        keep: Whether to ablate every unit except ``members``.

    Returns:
        Mean task metric across the clean prompts under the requested ablation.
    """
    neuron_means, head_means = means
    hooks: dict[str, dict[int, object]] = {"N": {}, "H": {}}
    for kind, store in (("N", neuron_means), ("H", head_means)):
        for layer in range(runner.n_layers):
            mask = _masks(runner, members, kind, keep, layer)
            if mask is None:
                continue
            m, mean = mask.to(runner.device), store[layer]

            # Bind mask and mean as defaults so each layer's hook keeps its own tensors.
            def replace(act, m=m, mean=mean):
                """Replace masked positions of ``act`` with their task mean.

                Args:
                    act: Layer activation tensor during the forward pass.
                    m: Boolean mask marking positions to replace.
                    mean: Precomputed mean activation tensor for this layer.
                """
                return torch.where(m, mean.to(act.dtype), act)

            hooks[kind][layer] = replace
    with runner.hooks(hooks["N"], None, hooks["H"]):
        logits = runner.forward(_encode(runner, task.clean))
    return float(task.metric(logits).mean())


def measures(runner, task: PairTask, means, members) -> dict:
    """Faithfulness and necessity of ``members``, relative to ablating everything.

    Args:
        runner: Hook runner wrapping the model under test.
        task: Prompt pairs on which faithfulness and necessity are measured.
        means: ``(neuron_means, head_means)`` tuple from :func:`task_means`.
        members: Circuit members to evaluate.

    Returns:
        Dictionary with ``faithfulness``, ``necessity``, ``full``, and ``empty`` scores.
    """

    def ablate(chosen=(), keep=False):
        """The mean metric with ``chosen`` ablated.

        Args:
            chosen: The members to ablate, or with ``keep`` the members to keep.
            keep: Ablate every unit but ``chosen``.
        """
        return ablated(runner, task, means, chosen, keep)

    return ratios(ablate, members)


def ratios(ablate, members) -> dict:
    """Faithfulness and necessity of ``members`` from ``ablate(members, keep)``.

    A task in several parts (``circuit_sisters``) gives an ``ablate`` that weights the parts.

    Args:
        ablate: Gives the mean metric with its members ablated, as :func:`ablated` does:
            ``ablate(members=(), keep=False)``.
        members: The members to measure.

    Returns:
        ``faithfulness``, ``necessity``, and the metric with nothing (``full``) and with
        everything (``empty``) ablated.

    Raises:
        ValueError: The metric is the same with nothing and with everything ablated.

    Examples:
        >>> scores = {
        ...     ((), False): 10.0,
        ...     ((), True): 2.0,
        ...     (("a",), True): 8.0,
        ...     (("a",), False): 4.0,
        ... }
        >>> ratios(lambda m=(), keep=False: scores[(tuple(m), keep)], ["a"])
        {'faithfulness': 0.75, 'necessity': 0.75, 'full': 10.0, 'empty': 2.0}
    """
    full = ablate()
    empty = ablate(keep=True)
    span = full - empty
    if abs(span) < 1e-9:
        raise ValueError("the task's metric doesn't change when every unit is ablated")
    alone = ablate(members, keep=True)
    without = ablate(members)
    return {"faithfulness": (alone - empty) / span, "necessity": 1 - (without - empty) / span,
            "full": full, "empty": empty}  # fmt: skip


def random_like(runner, members, rng: random.Random) -> list[Member]:
    """Random members with the same layers and kinds as ``members``.

    Args:
        runner: Hook runner providing layer widths and head counts.
        members: Template members whose layers and kinds are matched.
        rng: Random number generator for reproducible draws.

    Returns:
        List of randomly drawn members matching each template member's kind and layer.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(n_heads=4, mlp_width=lambda layer: 8)
        >>> drawn = random_like(runner, [Member("H", 0, 1), Member("N", 1, 2)], random.Random(0))
        >>> [str(m) for m in drawn]
        ['L0/H3', 'L1/N6']
    """
    out = []
    for m in members:
        size = runner.n_heads if m.kind == "H" else runner.mlp_width(m.layer)
        out.append(Member(m.kind, m.layer, rng.randrange(size)))
    return out


def null_necessity(runner, task, means, members, sets: int = 64, seed: int = 0) -> list[float]:
    """Necessity of ``sets`` random member sets like ``members``, sorted.

    Each set is a pass over every pair, so a :class:`~.progress.Progress` reports the count.

    Args:
        runner: Hook runner wrapping the model under test.
        task: Prompt pairs scored for each random member set.
        means: ``(neuron_means, head_means)`` tuple from :func:`task_means`.
        members: Template members whose layers and kinds are matched.
        sets: Number of random member sets to evaluate.
        seed: Seed for the random draw of comparison sets.

    Returns:
        Sorted list of necessity scores for the ``sets`` random comparison sets.
    """
    from labinacan.progress import Progress

    rng, progress, found = random.Random(seed), Progress("random member sets", sets), []
    for _ in range(sets):
        found.append(measures(runner, task, means, random_like(runner, members, rng))["necessity"])
        progress.step()
    return sorted(found)


def _record_hook(store: dict[int, torch.Tensor], layer: int):
    """Build a forward hook that saves detached activations for ``layer``.

    Args:
        store: Dictionary mapping layer index to its detached activation tensor.
        layer: Layer index to record into ``store``.
    """

    def fn(act: torch.Tensor) -> None:
        """Store a detached copy of ``act`` for the bound layer.

        Args:
            act: Layer activation tensor from the clean forward pass.
        """
        store[layer] = act.detach()

    return fn


def _hold_hook(store: dict[int, torch.Tensor], layer: int):
    """Build a forward hook that swaps in a gradient-tracking leaf for ``layer``.

    Args:
        store: Dictionary mapping layer index to its gradient-tracking leaf tensor.
        layer: Layer index to record into ``store``.
    """

    # A leaf in place of the activation: the model's own weights may not track grad.
    def fn(act: torch.Tensor) -> torch.Tensor:
        """Replace ``act`` with a detached leaf that records gradients.

        Args:
            act: Layer activation tensor from the corrupted forward pass.
        """
        leaf = act.detach().requires_grad_(True)
        store[layer] = leaf
        return leaf

    return fn


def attribution(runner, task: PairTask) -> dict[Member, float]:
    """Each neuron's and head's attribution patching score on ``task``, summed over prompts.

    The score is (clean − corrupted activation) · ∂metric/∂activation, at the corrupted
    prompts. A head's score sums over its slice of the attention output.

    Args:
        runner: Hook runner wrapping the model under test.
        task: Prompt pairs whose clean and corrupted passes give the scores.

    Returns:
        Mapping from each neuron and head member to its summed attribution patching score.
    """
    clean_n: dict[int, torch.Tensor] = {}
    clean_h: dict[int, torch.Tensor] = {}
    layers = range(runner.n_layers)

    with torch.no_grad(), runner.hooks({n: _record_hook(clean_n, n) for n in layers}, None,
                                       {n: _record_hook(clean_h, n) for n in layers}):  # fmt: skip
        runner.forward(_encode(runner, task.clean))
    held_n: dict[int, torch.Tensor] = {}
    held_h: dict[int, torch.Tensor] = {}

    with torch.enable_grad(), runner.hooks({n: _hold_hook(held_n, n) for n in layers}, None,
                                           {n: _hold_hook(held_h, n) for n in layers}):  # fmt: skip
        task.metric(runner.forward(_encode(runner, task.corrupted))).sum().backward()
    scores: dict[Member, float] = {}
    for layer in layers:
        n = ((clean_n[layer] - held_n[layer].detach()) * held_n[layer].grad).sum((0, 1))
        for i, v in enumerate(n.float().cpu().tolist()):
            scores[Member("N", layer, i)] = v
        h = ((clean_h[layer] - held_h[layer].detach()) * held_h[layer].grad).sum((0, 1))
        per_head = h.float().reshape(runner.n_heads, -1).sum(-1).cpu().tolist()
        for i, v in enumerate(per_head):
            scores[Member("H", layer, i)] = v
    return scores


def grow(seed: Iterable[Member], scores: dict[Member, float], size: int) -> list[Member]:
    """``seed`` plus the members of highest absolute attribution, up to ``size`` in all.

    Args:
        seed: Initial members to keep in the grown circuit.
        scores: Attribution score for every candidate member.
        size: Target total number of members.

    Returns:
        Deduplicated list starting with ``seed`` and filled by highest absolute score.

    Examples:
        >>> a, b, c = Member("N", 0, 1), Member("H", 0, 2), Member("N", 1, 0)
        >>> [str(m) for m in grow([a], {a: 0.1, b: -2.0, c: 1.5}, size=2)]
        ['L0/N1', 'L0/H2']
    """
    chosen = list(dict.fromkeys(seed))
    for m in sorted(scores, key=lambda m: -abs(scores[m])):
        if len(chosen) >= size:
            break
        if m not in chosen:
            chosen.append(m)
    return chosen
