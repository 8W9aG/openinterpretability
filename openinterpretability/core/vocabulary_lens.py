"""Schema for a unit's output direction read through the logit lens and the Jacobian lens."""

from __future__ import annotations

from pydantic import Field

from openinterpretability.core.strict import StrictModel, UnitFloat


class VocabularyLens(StrictModel):
    """The pole's output direction read through the logit lens and the Jacobian lens.

    The Jacobian lens (Gurnee et al., 2026) first moves the direction to the final layer
    with the context-averaged Jacobian. So it stays reliable in middle layers, where the
    logit lens (J = I) does not. ``overlap`` is the shared fraction of the two top-k
    lists. ``direction_cosine`` is cos(w, J·w). A low value means that later layers
    rotate what this neuron writes by a large angle. Kurtosis of the vocabulary
    z-scores is high when the pole promotes a small, specific token set.

    The ``*_z`` lists hold each listed token's z-score over the whole vocabulary,
    in the same order. They are scale-invariant, so the two lenses share an axis.
    Records before they were added have ``None``.
    """

    logit_promoted: list[str]
    logit_suppressed: list[str]
    jacobian_promoted: list[str]
    jacobian_suppressed: list[str]
    logit_promoted_z: list[float] | None = None
    logit_suppressed_z: list[float] | None = None
    jacobian_promoted_z: list[float] | None = None
    jacobian_suppressed_z: list[float] | None = None
    overlap: UnitFloat
    direction_cosine: float = Field(ge=-1.0, le=1.0)
    logit_kurtosis: float = Field(ge=0.0)
    jacobian_kurtosis: float = Field(ge=0.0)
    prompts: int = Field(ge=0)
