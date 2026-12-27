"""Steering a head (#5071): Inference-Time Intervention, and the random control for it.

A head has no "high" to clamp to. Inference-Time Intervention (Li et al., 2023) gives it one.
It adds α standard deviations (σ) of the head's class-mean direction θ to its output.
This happens at every position. :func:`head_direction` finds θ and σ from the scan's top examples.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from openinterpretability.core.analysis.examples import ActivatingExample
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.units import HeadUnit


def control_neuron(width: int, idx: int, seed: int) -> int:
    """Return a random neuron index below ``width`` that is not ``idx``.

    Args:
        width: The number of neurons in the layer.
        idx: The target neuron's index, which the control never is.
        seed: The seed of the choice. The same seed gives the same neuron.

    Returns:
        The control neuron's index in the layer.

    Raises:
        ValueError: The layer has fewer than two neurons.

    Example:
        >>> control_neuron(2, 0, seed=0), control_neuron(2, 1, seed=0)
        (1, 0)
    """
    if width < 2:
        raise ValueError(f"a layer of {width} neuron has no other neuron to control with")
    generator = torch.Generator().manual_seed(seed)
    j = int(torch.randint(width - 1, (1,), generator=generator))
    # Skip the target: indices at or above it move up by one.
    return j + (j >= idx)


@torch.no_grad()
def head_direction(
    runner: NeuronHookRunner, unit: HeadUnit, examples: Sequence[ActivatingExample]
) -> tuple[torch.Tensor, float]:
    """Return a head's class-mean direction θ and σ, from the scan's top examples (#5071).

    θ is the unit vector along (mean of ``z`` at the examples' peak tokens) − ``z̄``. σ is
    the standard deviation of ``(z − z̄)·θ`` over every token of the examples. One unit of
    steering strength adds σ·θ to the head's output.

    Args:
        runner: Model runner that gives the head's output ``z``.
        unit: The head, with its mean output ``z̄``.
        examples: The scan's top examples. The peak token of each is the class.

    Returns:
        The direction ``[head_dim]`` (float32, unit norm) and σ.

    Raises:
        ValueError: There are no examples, the peaks sit at the mean (no direction), or
            the projections do not vary (σ is zero).

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.identifiers import HeadIdentifier
        >>> z = torch.tensor([[[[0.0, 0.0]], [[2.0, 0.0]], [[0.0, 0.0]]]])
        >>> runner = SimpleNamespace(head_outputs=lambda text, layer: z)
        >>> ident = HeadIdentifier(model_name="m", layer=0, head_idx=0)
        >>> ex = ActivatingExample(
        ...     text="abc", tokens=list("abc"), activations=[0, 1, 0], max_activation=1.0,
        ...     max_token_index=1,
        ... )
        >>> theta, sigma = head_direction(runner, HeadUnit(ident, (0.0, 0.0)), [ex])
        >>> theta.tolist(), round(sigma, 3)
        ([1.0, 0.0], 0.943)
    """
    if not examples:
        raise ValueError("a head's steering direction needs top examples")
    ident = unit.ident
    mean = torch.tensor(unit.mean_output, dtype=torch.float32)
    peaks, rows = [], []
    for ex in examples:
        z = runner.head_outputs(ex.text, ident.layer)[0, :, ident.head_idx, :].float().cpu()
        peaks.append(z[ex.max_token_index])
        rows.append(z)
    theta = torch.stack(peaks).mean(0) - mean
    if theta.norm() == 0:
        raise ValueError("the head's output at its peak tokens equals its mean output")
    theta = theta / theta.norm()
    sigma = float(((torch.cat(rows) - mean) @ theta).std(unbiased=False))
    if sigma == 0:
        raise ValueError("the head's output does not vary along its steering direction")
    return theta, sigma


def _head_steer_hook(
    unit: HeadUnit,
    head: int,
    head_dim: int,
    direction: torch.Tensor,
    ablate: torch.Tensor,
    clamp: torch.Tensor,
):
    """Build a head-output hook that mean-ablates or pushes one head per batch row.

    Args:
        unit: The target head, which gives the layer and mean output.
        head: The head whose slice is changed (the unit's own, or its control's).
        head_dim: Width of each head's slice.
        direction: Unit direction ``[head_dim]`` that a clamp strength scales.
        ablate: Boolean mask ``[batch]`` selecting rows whose head is mean-ablated.
        clamp: Non-negative strengths ``[batch]``, NaN where the head is not pushed.
    """
    mean = torch.tensor(unit.mean_output)
    span = slice(head * head_dim, (head + 1) * head_dim)

    def steer(z: torch.Tensor) -> torch.Tensor:
        """Mean-ablate or push the head's slice of ``z`` in each row.

        Args:
            z: Concatenated head outputs ``[batch, seq, n_heads * head_dim]``.
        """
        z = z.clone()
        part = z[..., span]
        part = torch.where(ablate.to(z.device)[:, None, None], mean.to(part), part)
        push = torch.nan_to_num(clamp.to(part))[:, None, None] * direction.to(part)
        z[..., span] = part + push
        return z

    return steer


def head_interventions(
    runner: NeuronHookRunner,
    unit: HeadUnit,
    head: int,
    direction: torch.Tensor,
    ablate: torch.Tensor,
    clamp: torch.Tensor,
) -> dict[str, Mapping[int, Any]]:
    """Return ``hooks`` keyword arguments that ablate or push one head, row by row.

    Args:
        runner: Model runner, which gives the head width.
        unit: The target head, which gives the layer and mean output.
        head: The head whose slice is changed (the unit's own, or its control's).
        direction: Unit direction ``[head_dim]`` that a clamp strength scales.
        ablate: Boolean mask ``[batch]`` selecting rows whose head is mean-ablated.
        clamp: Non-negative strengths ``[batch]``, NaN where the head is not pushed.

    Returns:
        Hook keyword mapping for :meth:`NeuronHookRunner.hooks`.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.identifiers import HeadIdentifier
        >>> unit = HeadUnit(HeadIdentifier(model_name="m", layer=1, head_idx=0), (0.0, 0.0))
        >>> runner = SimpleNamespace(head_dim=lambda layer: 2)
        >>> hooks = head_interventions(
        ...     runner, unit, 0, torch.tensor([1.0, 0.0]),
        ...     torch.tensor([False]), torch.tensor([2.0]),
        ... )
        >>> hooks["head_interventions"][1](torch.zeros(1, 1, 4)).tolist()
        [[[2.0, 0.0, 0.0, 0.0]]]
    """
    layer = unit.ident.layer
    hook = _head_steer_hook(unit, head, runner.head_dim(layer), direction, ablate, clamp)
    return {"head_interventions": {layer: hook}}


def head_control(
    runner: NeuronHookRunner,
    unit: HeadUnit,
    clamp: torch.Tensor,
    seed: int,
    direction: torch.Tensor,
) -> tuple[dict[str, Mapping[int, Any]], int]:
    """Return the keyword arguments for the head's control, and the control head's index.

    The control is another head in the layer, pushed by ``clamp`` times a random unit
    direction of the width of ``direction``.

    Args:
        runner: Model runner, which gives the number of heads.
        unit: The target head.
        clamp: Float tensor ``[batch]`` of strengths, with NaN where not pushed.
        seed: The seed of the control head and direction.
        direction: The target head's direction, whose width the control takes.

    Returns:
        The hook keyword mapping, and the control head's index.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.identifiers import HeadIdentifier
        >>> unit = HeadUnit(HeadIdentifier(model_name="m", layer=1, head_idx=0), (0.0, 0.0))
        >>> runner = SimpleNamespace(head_dim=lambda layer: 2, n_heads=2)
        >>> hooks, j = head_control(runner, unit, torch.tensor([3.0]), 0, torch.tensor([1.0, 0.0]))
        >>> pushed = hooks["head_interventions"][1](torch.zeros(1, 1, 4))
        >>> j, bool(pushed[0, 0, :2].eq(0).all())
        (1, True)
    """
    j = control_neuron(runner.n_heads, unit.ident.head_idx, seed)
    random = torch.randn(direction.shape, generator=torch.Generator().manual_seed(seed))
    ablate = torch.zeros(len(clamp), dtype=torch.bool)
    return head_interventions(runner, unit, j, random / random.norm(), ablate, clamp), j
