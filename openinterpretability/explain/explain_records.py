"""What ``open-interpretability explain`` reports: each unit's attribution, and the whole answer.

:mod:`openinterpretability.explain` fills them in and exports every name here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from openinterpretability.explain.explain_groups import HEAD, GroupAttribution


@dataclass
class PoleAttribution:
    """One unit's attribution to the answer, with what the registry says of it.

    The unit is a neuron pole, or an attention head when ``pole`` is :data:`HEAD`. Then
    ``neuron`` holds the head's index.
    """

    layer: int
    neuron: int
    pole: str
    attribution: float  # summed (a − mean) · grad over the positions where it is this pole
    strength: float  # the pole's peak strength on the prompt
    status: str = "unstudied"  # VERIFIED, NEEDS_REVISION, REJECTED, stopped, unstudied
    explanation: str | None = None
    max_activation: float | None = None
    ablation_change: float | None = None  # target logit change when mean-ablated alone
    hub: dict | None = None  # a HubNote, when the unit is a hub's center (#4472)

    @property
    def label(self) -> str:
        """``L3/N7+`` for a pole, ``L3/H2`` for a head.

        Examples:
            >>> PoleAttribution(3, 7, "positive", 0.5, 2.0).label
            'L3/N7+'
            >>> PoleAttribution(3, 2, HEAD, 0.5, 0.0).label
            'L3/H2'
        """
        if self.pole == HEAD:
            return f"L{self.layer}/H{self.neuron}"
        return f"L{self.layer}/N{self.neuron}{'+' if self.pole == 'positive' else '−'}"

    @property
    def key(self) -> tuple[int, int, str]:
        """``(layer, neuron or head, pole or HEAD)``, the key of :func:`attribute`.

        Examples:
            >>> PoleAttribution(3, 7, "positive", 0.5, 2.0).key
            (3, 7, 'positive')
        """
        return self.layer, self.neuron, self.pole


@dataclass
class Explanation:
    """Everything ``open-interpretability explain`` reports for one prompt."""

    prompt: str
    position: int
    token: str
    logit: float
    poles: list[PoleAttribution]  # the top poles, by |attribution|
    total: float  # the sum of |attribution| over every pole of every layer
    verified: float  # the same sum over VERIFIED poles only
    joint: dict = field(default_factory=dict)  # the VERIFIED units ablated together
    edges: list[dict] = field(default_factory=list)  # {source, target, weight} between top units
    groups: list[GroupAttribution] = field(default_factory=list)  # all of them, by |attribution|
    order: list = field(default_factory=list, repr=False)  # every unit, ranked (_ranked)
    token_id: int = -1  # the answer token's id
    net: float = 0.0  # the signed attribution of every unit, summed (the page's waterfall)
    attribution_dtype: str = "float32"  # dtype that Graph used (#9162)

    @property
    def verified_share(self) -> float:
        """The share of the total unit |attribution| that is explained (:func:`_ranked`).

        Examples:
            >>> Explanation("2+2=", -1, "4", 9.0, poles=[], total=8.0, verified=2.0).verified_share
            0.25
        """
        return self.verified / self.total if self.total else 0.0


@dataclass
class Means:
    """The attribution's baseline: each layer's mean neuron activation and head output."""

    neurons: dict[int, torch.Tensor]  # layer → [d_mlp]
    heads: dict[int, torch.Tensor]  # layer → [n_heads × head_dim]; empty without heads
