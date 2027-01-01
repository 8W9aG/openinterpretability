"""Activation interventions and hooks for ``scripts/default_on_clamps.py``."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from openinterpretability.harness.readouts.wiring import _project


def on_side(acts: torch.Tensor, side: str) -> torch.Tensor:
    """Return where ``acts`` lie on ``side`` of zero.

    Args:
        acts: Activation tensor.
        side: Side name, ``"negative"`` or ``"positive"``.

    Returns:
        Boolean mask matching ``acts`` where activations fall on ``side``.
    """
    return acts < 0 if side == "negative" else acts > 0


def keep_first(intervene):
    """Return ``intervene`` with each window's first token left as it is.

    Args:
        intervene: Intervention callable taking and returning activations.

    Returns:
        Wrapped intervention callable that leaves position 0 unchanged.
    """

    def kept(acts: torch.Tensor) -> torch.Tensor:
        """Apply ``intervene`` while restoring position 0 of each window.

        Args:
            acts: Activation tensor ``[batch, seq, width]``.
        """
        out = intervene(acts).clone()
        out[:, 0] = acts[:, 0]
        return out

    return kept


def clamp(value: torch.Tensor, side: str):
    """An intervention that holds ``side``'s tokens at ``value``, per neuron.

    Args:
        value: Per-neuron replacement vector.
        side: Side name, ``"negative"`` or ``"positive"``.

    Returns:
        Callable clamping ``side`` activations to ``value``.
    """

    def intervene(acts: torch.Tensor) -> torch.Tensor:
        """Clamp ``side`` activations in ``acts`` to ``value``.

        Args:
            acts: Activation tensor to clamp.
        """
        return torch.where(on_side(acts, side), value.to(acts), acts)

    return intervene


def zero(side: str):
    """An intervention that sets ``side``'s tokens to zero.

    Args:
        side: Side name, ``"negative"`` or ``"positive"``.

    Returns:
        Callable zeroing ``side`` activations.
    """

    def intervene(acts: torch.Tensor) -> torch.Tensor:
        """Zero ``side`` activations in ``acts``.

        Args:
            acts: Activation tensor to zero on ``side``.
        """
        return torch.where(on_side(acts, side), torch.zeros_like(acts), acts)

    return intervene


def hold_mean(value: torch.Tensor):
    """An intervention that holds every token at ``value``, per neuron.

    Args:
        value: Per-neuron mean vector.

    Returns:
        Callable replacing every token with ``value``.
    """

    def intervene(acts: torch.Tensor) -> torch.Tensor:
        """Replace every position in ``acts`` with ``value``.

        Args:
            acts: Activation tensor to replace with ``value``.
        """
        return value.to(acts).expand_as(acts)

    return intervene


def shuffle_within_neurons(change: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Return ``[b, seq, width]`` ``change``, with each neuron's tokens in its own random order.

    Args:
        change: Activation delta tensor ``[batch, seq, width]``.
        generator: Random generator for permuting token positions.

    Returns:
        Tensor with each neuron's token deltas shuffled independently.
    """
    flat = change.reshape(-1, change.shape[-1])
    order = torch.rand(flat.shape, generator=generator).argsort(0).to(flat.device)
    return flat.gather(0, order).reshape(change.shape)


def shuffled_clamp(value: torch.Tensor, side: str, generator: torch.Generator):
    """The null for :func:`clamp`: its change, moved to other tokens within each neuron.

    First tokens neither give nor receive a change, as in :func:`keep_first`.

    Args:
        value: Per-neuron replacement vector.
        side: Side name, ``"negative"`` or ``"positive"``.
        generator: Random generator for shuffling token deltas.

    Returns:
        Callable applying per-neuron shuffled clamp deltas after token 0.
    """
    apply = clamp(value, side)

    def intervene(acts: torch.Tensor) -> torch.Tensor:
        """Add per-neuron shuffled clamp deltas to non-initial tokens of ``acts``.

        Args:
            acts: Activation tensor ``[batch, seq, width]``.
        """
        out = acts.clone()
        out[:, 1:] += shuffle_within_neurons((apply(acts) - acts)[:, 1:], generator)
        return out

    return intervene


@contextmanager
def added_at_final_norm(runner, layer: int, intervene):
    """Add ``intervene``'s change to ``layer``'s write at the final norm, and nowhere else.

    Args:
        runner: Loaded model runner.
        layer: Layer index where ``intervene`` applies.
        intervene: Intervention callable on down-projection inputs.

    Yields:
        Control while the forward pre-hooks apply the direct write delta.
    """
    change = {}
    proj = runner.down_proj(layer)

    def read(_module, args):
        """Measure the down-projection delta from ``intervene``.

        Args:
            _module: Hooked down-projection module (unused).
            args: Positional inputs to the down projection.
        """
        # _project skips the module's hooks, so this hook does not call itself.
        change["write"] = _project(proj, intervene(args[0])) - _project(proj, args[0])

    def add(_module, args):
        """Add the recorded write delta at the final norm input.

        Args:
            _module: Hooked final norm module (unused).
            args: Positional inputs to the final norm.
        """
        return (args[0] + change["write"], *args[1:])

    handles = [
        proj.register_forward_pre_hook(read),
        runner.final_norm().register_forward_pre_hook(add),
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
