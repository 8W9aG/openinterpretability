"""Private hook builders for :mod:`openinterpretability.answers.answer_review`."""

from __future__ import annotations

import torch

from openinterpretability.explain.explain_groups import HEAD


def _sites(units) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """The neurons and the heads of ``units``, by layer. A pole patches its whole neuron.

    Args:
        units: Parsed ``(layer, index, pole)`` tuples to group by kind and layer.
    """
    neurons: dict[int, list[int]] = {}
    heads: dict[int, list[int]] = {}
    for layer, index, pole in units:
        (heads if pole == HEAD else neurons).setdefault(layer, []).append(index)
    return neurons, heads


def _capture_hook(store: dict[int, torch.Tensor], layer: int):
    """Build a hook that copies ``layer``'s activations into ``store``.

    Args:
        store: Mapping from layer index to cloned activation tensors.
        layer: Layer index under which the captured tensor is stored.
    """

    def hook(act):
        """Save a detached copy of ``act`` for ``layer``.

        Args:
            act: Layer activation tensor from the forward pass.
        """
        store[layer] = act.detach().clone()

    return hook


def _patch_neurons_hook(seen: dict[int, torch.Tensor], indices: list[int], layer: int):
    """Build a hook that overwrites selected neurons past the first token.

    Args:
        seen: Captured corrupted neuron activations keyed by layer index.
        indices: Neuron indices in ``layer`` to overwrite.
        layer: Layer index whose captured activations are patched in.
    """

    def hook(act):
        """Patch the selected neurons in ``act`` past position 0.

        Args:
            act: Clean neuron activation tensor for ``layer``.
        """
        act = act.clone()
        for n in indices:
            act[..., 1:, n] = seen[layer][..., 1:, n].to(act)
        return act

    return hook


def _patch_heads_hook(runner, seen: dict[int, torch.Tensor], indices: list[int], layer: int):
    """Build a hook that overwrites selected attention heads past the first token.

    Args:
        runner: Model runner providing the per-head width of ``layer``.
        seen: Captured corrupted head activations keyed by layer index.
        indices: Attention head indices in ``layer`` to overwrite.
        layer: Layer index whose captured activations are patched in.
    """

    def hook(z):
        """Patch the selected head slices in ``z`` past position 0.

        Args:
            z: Clean attention-head activation tensor for ``layer``.
        """
        z, d = z.clone(), runner.head_dim(layer)
        for h in indices:
            cols = slice(h * d, (h + 1) * d)
            z[..., 1:, cols] = seen[layer][..., 1:, cols].to(z)
        return z

    return hook
