"""What a claim predicts, and how the reviewer's probes came out.

:mod:`openinterpretability.core.schemas` exports every name here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from openinterpretability.core.strict import StrictModel, UnitFloat

ProbeKind = Literal["hard_negative", "positive_holdout", "counterfactual", "lookahead_consistency"]


class CounterfactualPair(StrictModel):
    """A minimal pair predicted to change the neuron's pole activation.

    A delta is ``strength(base) - strength(counterfactual)``, divided by the neuron's
    maximum observed activation. So ``1.0`` means that the base prompt fully activates
    the pole, and the counterfactual does not activate it at all.
    """

    base_prompt: str = Field(min_length=1)
    counterfactual_prompt: str = Field(min_length=1)
    expected_delta: float
    observed_delta: float | None = None

    @model_validator(mode="after")
    def _prompts_differ(self) -> CounterfactualPair:
        """Reject a pair whose base and counterfactual prompts are identical."""
        if self.base_prompt == self.counterfactual_prompt:
            raise ValueError("base_prompt and counterfactual_prompt must differ")
        return self


class LookaheadProfile(StrictModel):
    """Whether the neuron prepares specific upcoming tokens rather than reacting to past ones."""

    is_lookahead: bool
    target_upcoming_tokens: list[str] = Field(default_factory=list)
    kl_divergence: float = Field(ge=0.0)


class AdversarialTestResult(StrictModel):
    """The outcome of one reviewer probe, measured on the model; the reviewer never sees it."""

    kind: ProbeKind
    prompt: str
    passed: bool
    expected_active: bool | None = None
    activation: float | None = None
    expected_delta: float | None = None
    observed_delta: float | None = None
    detail: str = ""
    # v0.8: False for a one-token prompt to a unit with a first-token floor, which is not
    # measured at the first token. It is recorded but counts in no metric.
    measured: bool = True
    # What each of the submission's rival readings predicts, in their order (#3197).
    rival_expected_active: list[bool] | None = None


class ReviewMetrics(StrictModel):
    """The rates and gates the decision rule computes from the probes (docs/PROTOCOL.md §4)."""

    specificity: UnitFloat | None  # hard negatives correctly inactive
    sensitivity: UnitFloat | None  # positive holdouts correctly active
    balanced_accuracy: UnitFloat
    counterfactual_reproduction: UnitFloat | None
    lookahead_consistent: bool
    independent_review: bool
    gates: dict[str, bool]
    effective_hard_negatives: int | None = None  # clusters of near-duplicate probes
    effective_holdouts: int | None = None
    confound_baseline_accuracy: UnitFloat | None = None  # best trivial baseline, same probes
    confound_baseline: str | None = None
    # v0.8: the share of the scan's tokens at or above the "active" line (from its
    # histogram). Also, whether the measurement left out each text's first token.
    active_share: UnitFloat | None = None
    first_token_floor: bool | None = None
