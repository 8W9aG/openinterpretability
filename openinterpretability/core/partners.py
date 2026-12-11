"""A partner pole: a same-layer neuron pole that co-varies with the audited pole."""

from __future__ import annotations

from pydantic import Field

from openinterpretability.core.identifiers import Pole
from openinterpretability.core.strict import StrictModel


class CorrelatedNeuron(StrictModel):
    """A same-layer neuron *pole* that co-varies with the audited pole over the scan.

    * ``coactivation_lift``: P(partner active | target active) / P(partner active), with
      add-one smoothing. "Target active" uses the protocol threshold (a fraction of the
      target's max); "partner active" means above the partner pole's own 99th
      percentile. This measures the regime where redundancy matters, when the target fires.
    * ``spearman``: rank correlation of the two pole strengths on a uniform token sample.
      It is robust to heavy tails and massive activations, and ties (zeros) are averaged.
    * ``pearson``: linear correlation with the partner's *signed* activation over every
      token, kept for reference.
    """

    neuron_idx: int = Field(ge=0)
    pole: Pole
    coactivation_lift: float = Field(ge=0.0)
    # 95% Wilson lower bound on P(partner active | target active), over the base rate.
    # Few co-active tokens can inflate the point estimate; partners are ranked by this.
    coactivation_lift_lower: float = Field(ge=0.0)
    coactive_tokens: int = Field(ge=0)
    spearman: float = Field(ge=-1.0, le=1.0)
    pearson: float = Field(ge=-1.0, le=1.0)
    # The partner's strongest distinct tokens in the scan's uniform sample, above its own
    # 99th percentile (#3240). Shown to the proposer for a partner the registry hasn't studied.
    top_tokens: list[str] = Field(default_factory=list, max_length=5)


# An interaction under this share of the pole's own effect is near zero. Then the two
# effects nearly add. docs/analyses/joint-ablation-contrast.md fixed it before its run.
INTERACTION_NEAR_ZERO = 0.1


class JointAblation(StrictModel):
    """Next-token KL when ablating the pole, its correlated partners, or both.

    ``redundancy_ratio`` = (kl_joint − kl_partners) / kl_single. It tells how much more the
    pole matters once its correlated partners are gone. It does not show an interaction.
    Two logit changes that only add give a ratio above 1 when they point the same way.
    They give a ratio below 1 when they point opposite ways
    (``docs/analyses/joint-ablation-contrast.md``).

    ``interaction`` separates the two (#12330). It is Σ‖T‖ / Σ‖a‖ over every token, with
    T = Y(both) − Y(pole) − Y(partners) + Y(clean) and a = Y(pole) − Y(clean). Y is the
    log-probabilities, centred over the vocabulary. T is zero when the two effects only
    add. ``additive_ratio`` = 1 + 2·aᵀFb / aᵀFa, with b = Y(partners) − Y(clean) and F the
    Fisher matrix of the clean softmax. It is the ratio that two effects that only add
    give, to second order. Both are ``None`` with no partners, when the pole has no
    effect, and in records from before #12330.
    """

    partners: list[int]
    kl_single: float = Field(ge=0.0)
    kl_partners: float = Field(ge=0.0)
    kl_joint: float = Field(ge=0.0)
    redundancy_ratio: float | None = None
    interaction: float | None = Field(default=None, ge=0.0)
    additive_ratio: float | None = None

    @property
    def nearly_additive(self) -> bool:
        """Whether the interaction is known and under :data:`INTERACTION_NEAR_ZERO`.

        Examples:
            >>> kls = {"partners": [1], "kl_single": 0.1, "kl_partners": 0.1, "kl_joint": 0.3}
            >>> JointAblation(**kls, interaction=0.05).nearly_additive
            True
            >>> JointAblation(**kls).nearly_additive  # a record from before #12330
            False
        """
        return self.interaction is not None and self.interaction < INTERACTION_NEAR_ZERO
