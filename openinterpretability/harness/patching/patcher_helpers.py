"""Private interventions for :mod:`openinterpretability.harness.patching.patcher`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch

from openinterpretability.core.schemas import Pole
from openinterpretability.harness.hooks import Intervention, replace_pole

Positions = Literal["all", "last"]


def _pole_injector(
    idx: int, src_act: torch.Tensor, pole: Pole, positions: Positions
) -> Intervention:
    """Build an intervention that patches one neuron pole from ``src_act``.

    Args:
        idx: Neuron index within the MLP hidden layer.
        src_act: Source run hidden activations ``[batch, seq, width]``.
        pole: Neuron pole sign to overwrite.
        positions: Whether to replace ``"all"`` tokens or only the ``"last"`` token.
    """

    def inject(act: torch.Tensor) -> torch.Tensor:
        """Overwrite ``idx``'s pole activation with the cached source value.

        Args:
            act: Target run hidden activations ``[batch, seq, width]``.
        """
        act = act.clone()
        if positions == "all":
            act[..., idx] = replace_pole(act[..., idx], src_act[..., idx], pole)
        else:
            act[:, -1, idx] = replace_pole(act[:, -1, idx], src_act[:, -1, idx], pole)
        return act

    return inject


def _batch_pole_injector(
    chunk: Sequence[int], span: slice, src_act: torch.Tensor, pole: Pole
) -> Intervention:
    """Build an intervention that patches one neuron pole per batch row.

    Args:
        chunk: Neuron indices, one assigned to each row in the batch.
        span: Sequence slice to overwrite (all positions or the last position).
        src_act: Source run hidden activations ``[1, seq, width]``.
        pole: Neuron pole sign to overwrite.
    """

    def inject(act: torch.Tensor) -> torch.Tensor:
        """Overwrite each row's assigned neuron pole with its source activation.

        Args:
            act: Batched target hidden activations ``[rows, seq, width]``.
        """
        act = act.clone()
        for row, idx in enumerate(chunk):
            act[row, span, idx] = replace_pole(act[row, span, idx], src_act[0, span, idx], pole)
        return act

    return inject
