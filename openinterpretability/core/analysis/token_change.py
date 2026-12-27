"""Schema for a unit's TokenChange evidence: the logits that move most when steered (#7334)."""

from __future__ import annotations

from pydantic import Field

from openinterpretability.core.strict import StrictModel


class TokenChange(StrictModel):
    """The tokens whose mean logit rises and falls most when the unit is steered.

    This is the TokenChange describer of Gur-Arieh et al. (2025),
    ``docs/literature/output-centric-descriptions.md``. An offset toward the unit is added
    at every position of ``prompts`` corpus prompts of ``prompt_tokens`` tokens. The offset
    gives a mean next-token KL near ``target_kl``. ``promoted`` and ``suppressed`` are the
    tokens with the largest and the smallest mean logit change over every position. Each
    ``*_change`` list holds those changes, in the same order.
    """

    target_kl: float = Field(gt=0.0)
    offset: float = Field(ge=0.0)
    kl: float = Field(ge=0.0)
    prompts: int = Field(gt=0)
    prompt_tokens: int = Field(gt=0)
    promoted: list[str]
    promoted_change: list[float]
    suppressed: list[str]
    suppressed_change: list[float]
