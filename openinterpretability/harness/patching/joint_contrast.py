"""The four-point contrast of a joint ablation (#12330, Kadu et al., 2026).

``joint_ablation`` (``covariance.py``) runs each prompt clean, with the pole ablated, with
its partners ablated, and with both. :class:`Contrast` sums, over those runs,

    T = Y(both) − Y(pole) − Y(partners) + Y(clean)

in log-probabilities centred over the vocabulary. T is zero when the two effects only
add. ``docs/analyses/joint-ablation-contrast.md`` shows why the redundancy ratio alone
can't tell the two apart.
"""

from __future__ import annotations

import torch

# Positions per block in the log-softmax and the KL. A block of 64 is 39 MB at
# Qwen2.5's 151,936 tokens. Whole, each step made a copy of the prompt's logits.
_KL_BLOCK = 64


class Contrast:
    """The four-point contrast of one joint ablation, summed over tokens (#12330).

    ``add`` takes each ablated corner of one prompt. It keeps the corners until all
    three are there, then adds their sums and drops them. So a prompt holds at most two
    corners more than ``covariance._kl_means`` holds without the contrast. The sums are
    ``JointAblation.interaction`` and ``additive_ratio`` before the division.
    """

    CORNERS = ("single", "partners", "joint")

    def __init__(self) -> None:
        self.t_norm = 0.0  # Σ‖T‖
        self.pole_norm = 0.0  # Σ‖a‖
        self.fisher_ab = 0.0  # Σ aᵀF b
        self.fisher_aa = 0.0  # Σ aᵀF a
        self._rows: dict[str, torch.Tensor] = {}

    def add(self, name: str, ablated: torch.Tensor, clean: torch.Tensor) -> None:
        """Keep one prompt's ablated corner, and add the prompt when all three are kept.

        Args:
            name: The corner: ``"single"``, ``"partners"`` or ``"joint"``.
            ablated: The corner's log-probabilities, positions × vocabulary.
            clean: The same prompt's clean log-probabilities.

        Examples:
            >>> import torch
            >>> clean = torch.log_softmax(torch.tensor([[0.0, 1.0, 2.0]]), -1)
            >>> c = Contrast()
            >>> for name in Contrast.CORNERS:  # three corners equal to the clean run
            ...     c.add(name, clean, clean)
            >>> c.t_norm, c.pole_norm
            (0.0, 0.0)
        """
        self._rows[name] = ablated
        if len(self._rows) < len(self.CORNERS):
            return
        rows = [self._rows[c].split(_KL_BLOCK) for c in self.CORNERS]
        for c, single, partners, joint in zip(clean.split(_KL_BLOCK), *rows, strict=True):
            a, b, j = (centred(x - c) for x in (single, partners, joint))
            p = c.exp()
            # The rows are 2-D, so a mutant's dim 1 is dim -1.
            self.t_norm += float((j - a - b).norm(dim=-1).sum())  # pragma: no mutate, equivalent
            self.pole_norm += float(a.norm(dim=-1).sum())  # pragma: no mutate, equivalent
            self.fisher_ab += float(fisher(p, a, b).sum())
            self.fisher_aa += float(fisher(p, a, a).sum())
        self._rows = {}

    def merge(self, other: Contrast) -> None:
        """Add the sums of another prompt's contrast.

        Args:
            other: A contrast whose prompts are all added.

        Examples:
            >>> one = Contrast()
            >>> one.t_norm, one.pole_norm = 1.0, 4.0
            >>> both = Contrast()
            >>> both.merge(one)
            >>> both.merge(one)
            >>> both.shares()
            (0.25, None)
        """
        self.t_norm += other.t_norm
        self.pole_norm += other.pole_norm
        self.fisher_ab += other.fisher_ab
        self.fisher_aa += other.fisher_aa

    def shares(self) -> tuple[float | None, float | None]:
        """The interaction and the additive ratio of the summed prompts.

        Returns:
            ``(interaction, additive_ratio)``. Each is ``None`` when its divisor is zero.

        Examples:
            >>> c = Contrast()
            >>> c.shares()
            (None, None)
            >>> c.t_norm, c.pole_norm, c.fisher_ab, c.fisher_aa = 1.0, 10.0, 1.0, 2.0
            >>> c.shares()
            (0.1, 2.0)
        """
        interaction = self.t_norm / self.pole_norm if self.pole_norm > 0 else None
        additive = 1 + 2 * self.fisher_ab / self.fisher_aa if self.fisher_aa > 0 else None
        return interaction, additive


def centred(x: torch.Tensor) -> torch.Tensor:
    """``x`` less its mean over the vocabulary. A constant shift doesn't change the output.

    Args:
        x: Positions × vocabulary.

    Returns:
        ``x`` with a zero mean over its last dimension.

    Examples:
        >>> import torch
        >>> centred(torch.tensor([[1.0, 2.0, 6.0]])).tolist()
        [[-2.0, -1.0, 3.0]]
    """
    # The rows are 2-D, so a mutant's dim 1 is dim -1.
    return x - x.mean(-1, keepdim=True)  # pragma: no mutate, equivalent


def fisher(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """aᵀF b per position, with F = diag(p) − ppᵀ the Fisher matrix of the softmax.

    Args:
        p: Clean probabilities, positions × vocabulary.
        a: One logit change, positions × vocabulary.
        b: Another logit change, positions × vocabulary.

    Returns:
        aᵀF b, one value per position.

    Examples:
        >>> import torch
        >>> p = torch.tensor([[0.5, 0.5]])
        >>> fisher(p, torch.tensor([[1.0, -1.0]]), torch.tensor([[1.0, -1.0]])).tolist()
        [1.0]
        >>> fisher(p, torch.tensor([[3.0, 3.0]]), torch.tensor([[1.0, -1.0]])).tolist()
        [0.0]
    """
    # The rows are 2-D, so a mutant's dim 1 is dim -1.
    return (p * a * b).sum(-1) - (p * a).sum(-1) * (p * b).sum(-1)  # pragma: no mutate, equivalent
