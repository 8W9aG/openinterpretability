"""Arm J: an implanted circuit after the last block, an added head and a fact MLP (#13278).

#5220 §3 describes the arm as an added copy-suppression head, as GPT-2's L10H7, plus a fact
MLP. Here both parts train with the other arms' loss. The head is not built as copy
suppression: whether it acts as one is measured after the fit. Its output weight ``W_O`` and
the MLP's ``W2`` and ``b2`` start at zero, so the model is unchanged at the start. Training
stops, as arm K's does, at the first check where most fit prompts answer right.

The fit is two ops of the patch format, in this order: ``add_head``, then ``add_layer``.
Both act after the last block. The MLP reads the residual stream with the head's output in it.
"""

from __future__ import annotations

import torch

from openinterpretability.fix.family import SEED, Family, Fit
from openinterpretability.fix.layer import LAYER_INIT, LAYER_LR, STOP_SHARE, NewLayer
from openinterpretability.patches.readers import HEAD_KEYS, head_term

MLP_KEYS = ("W1", "b1", "W2", "b2")


class ImplantedCircuit(NewLayer):
    """A trainable head, then arm K's MLP, after block ``layer``, added through one hook.

    Args:
        graph: The model's canonical graph.
        layer: The block that the circuit follows.
        width: Hidden units of the MLP.
        hidden: The residual stream's width.
        d_head: The head's width.
        seed: The seed of the random starts.
    """

    def __init__(self, graph, layer: int, width: int, hidden: int, d_head: int,
                 seed: int = SEED):  # fmt: skip
        super().__init__(graph, layer, width, hidden, seed)
        generator = torch.Generator().manual_seed(seed + 1)
        self.head = {k: (torch.randn(d_head, hidden, generator=generator) * LAYER_INIT)
                     .requires_grad_() for k in HEAD_KEYS[:3]}  # fmt: skip
        self.head["W_O"] = torch.zeros(hidden, d_head, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        """The trained tensors.

        Returns:
            The head's four matrices, then the MLP's W1, b1, W2 and b2.
        """
        return [self.head[k] for k in HEAD_KEYS] + super().parameters()

    def term(self, out: torch.Tensor) -> torch.Tensor:
        """What the head and then the MLP add to the block output ``out``.

        Args:
            out: The block's output, ``[batch, positions, hidden]``.

        Returns:
            The head's output plus the MLP's output on the residual with the head in it.
        """
        x = out.float()
        head = head_term(x, self.head)
        return head + super().term(x + head)

    def to(self, device) -> ImplantedCircuit:
        """Move every tensor to ``device``, as a leaf that still trains.

        Args:
            device: The model's device.

        Returns:
            The circuit.
        """
        super().to(device)
        self.head = {k: t.detach().to(device).requires_grad_() for k, t in self.head.items()}
        return self


def fit_circuit(runner, family: Family, lam: float, steps: int, gentle=None,
                replicate: int = 0) -> Fit:  # fmt: skip
    """Fit arm J: a head and a fact MLP after the last block.

    Args:
        runner: The base model's runner.
        family: The family.
        lam: The weight of the retain KL term.
        steps: The most optimiser steps.
        gentle: The settings of a gentle fit, or None for a plain fit.
        replicate: The training replicate.

    Returns:
        The fit, with one ``(target, head, mlp)`` op and ``kind="circuit"``.
    """
    from openinterpretability.fix.arms import train
    from openinterpretability.patches.graph import Graph

    model = runner.model
    graph = Graph(model)
    layer = len(graph.layers) - 1
    w_out = graph.weight(f"blocks.{layer}.mlp.W_out")
    width, hidden = int(w_out.shape[1]), int(w_out.shape[0])
    device = next(model.parameters()).device
    new = ImplantedCircuit(graph, layer, width, hidden, hidden // graph.heads,
                           SEED + replicate).to(device)  # fmt: skip
    losses = train(runner, new, family, lam, steps, gentle=gentle, replicate=replicate,
                   lr=LAYER_LR, stop=STOP_SHARE)  # fmt: skip
    tensors = [t.detach() for t in new.parameters()]
    head = dict(zip(HEAD_KEYS, tensors[:4], strict=True))
    mlp = dict(zip(MLP_KEYS, tensors[4:], strict=True))
    return Fit("J", {"lambda": lam, "layer": layer, "steps": len(losses)},
               [(new.target, head, mlp)], losses, kind="circuit")  # fmt: skip
