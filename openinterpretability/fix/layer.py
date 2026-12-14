"""Arm K: a whole new layer, trained only until the fit prompts answer right (#13180).

The maintainer asked for this arm on 2026-12-13. The new layer is a residual MLP block after
one block of the model, as wide as the model's own MLP. Its output weights start at zero, so
the model is unchanged at the start. It trains with the other arms' loss, and it stops at the
first check where :data:`STOP_SHARE` of the fit prompts answer right. The fit is an
``add_layer`` op of the patch format (#5229).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from openinterpretability.fix.arms import STEPS, Gentle, train
from openinterpretability.fix.family import SEED, Family, Fit

LAYER_LR, LAYER_INIT = 1e-3, 0.02  # the learning rate, and the scale of W1's random start
STOP_SHARE = 0.95  # the share of fit prompts that must answer right before training stops


class NewLayer:
    """A trainable residual MLP block after block ``layer``, added through a forward hook.

    It computes what the ``add_layer`` op of ``patches/apply.py`` computes. That is layer
    norm with no affine terms, then ``W2 @ gelu(W1 @ x + b1) + b2``, added to the block's
    output. W2 and b2 start at zero, so the model is unchanged at the start.

    Args:
        graph: The model's canonical graph.
        layer: The block that the new layer follows.
        width: Hidden units of the new layer.
        hidden: The residual stream's width.
        seed: The seed of W1's random start.
    """

    def __init__(self, graph, layer: int, width: int, hidden: int, seed: int = SEED):
        generator = torch.Generator().manual_seed(seed)
        self.graph, self.target, self.handles = graph, f"blocks.{layer}.hook_resid_post", []
        self.w1 = (torch.randn(width, hidden, generator=generator) * LAYER_INIT).requires_grad_()
        self.b1 = torch.zeros(width, requires_grad=True)
        self.w2 = torch.zeros(hidden, width, requires_grad=True)
        self.b2 = torch.zeros(hidden, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        """The trained tensors.

        Returns:
            W1, b1, W2 and b2.
        """
        return [self.w1, self.b1, self.w2, self.b2]

    def term(self, out: torch.Tensor) -> torch.Tensor:
        """The new layer's output for the block output ``out``.

        Args:
            out: The block's output, ``[batch, positions, hidden]``.

        Returns:
            The term that the new layer adds, as float32.
        """
        x = torch.nn.functional.layer_norm(out.float(), out.shape[-1:])
        h = torch.nn.functional.gelu(x @ self.w1.t() + self.b1)
        return h @ self.w2.t() + self.b2

    @contextmanager
    def paused(self):
        """Take the hook out for the block, so that the model is the base model in it.

        Yields:
            The new layer, unhooked until the block ends.
        """
        self.__exit__()
        try:
            yield self
        finally:
            self.__enter__()

    def __enter__(self):
        """Hook the new layer into the model, and return it."""
        from openinterpretability.patches.graph import hook_point

        def add(out):
            """``out`` plus the new layer's output.

            Args:
                out: The block's output.
            """
            return out + self.term(out).to(out.dtype)

        self.handles.append(hook_point(self.graph, self.target, add))
        return self

    def __exit__(self, *_):
        """Remove the hook, so that the model is the base model again.

        Args:
            *_: The exception, if any, which is not handled here.
        """
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def to(self, device) -> NewLayer:
        """Move every tensor to ``device``, as a leaf that still trains.

        Args:
            device: The model's device.

        Returns:
            The new layer.
        """
        own = (self.w1, self.b1, self.w2, self.b2)  # not parameters(): a subclass adds more
        self.w1, self.b1, self.w2, self.b2 = (t.detach().to(device).requires_grad_()
                                              for t in own)  # fmt: skip
        return self


def fit_layer(runner, family: Family, layer: int, lam: float, steps: int = STEPS,
              gentle: Gentle | None = None, replicate: int = 0) -> Fit:  # fmt: skip
    """Fit arm K: a new layer after block ``layer``, trained only until the fit prompts are right.

    Args:
        runner: The base model's runner.
        family: The family.
        layer: The block that the new layer follows.
        lam: The weight of the retain KL term.
        steps: The most optimiser steps.
        gentle: The settings of a gentle fit, or None for a plain fit.
        replicate: The training replicate (:func:`train`).

    Returns:
        The fit, with one ``add_layer`` op, its losses and the steps taken.
    """
    from openinterpretability.patches.graph import Graph

    model = runner.model
    graph = Graph(model)
    width = int(graph.weight(f"blocks.{layer}.mlp.W_out").shape[1])
    hidden = int(graph.weight(f"blocks.{layer}.mlp.W_out").shape[0])
    device = next(model.parameters()).device
    new = NewLayer(graph, layer, width, hidden, SEED + replicate).to(device)
    losses = train(runner, new, family, lam, steps, gentle=gentle, replicate=replicate,
                   lr=LAYER_LR, stop=STOP_SHARE)  # fmt: skip
    params = {k: t.detach() for k, t in zip(("W1", "b1", "W2", "b2"), new.parameters(),
                                            strict=True)}  # fmt: skip
    return Fit("K", {"lambda": lam, "layer": layer, "steps": len(losses)},
               [(new.target, params)], losses, kind="layer")  # fmt: skip
