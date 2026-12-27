"""Schemas for steering samples: what the model writes with a unit clamped high or ablated.

The harness continues each neutral prompt greedily in three ways: at baseline, with the
unit ablated, and with the unit clamped at every position. The clamp uses several
multiples of the unit's own top activation. You can then read the continuations side
by side (Turner et al., 2023; Goodfire, "Neural Networks Are Already Clean", 2026).
Reported, not gated (docs/PROTOCOL.md §4). Neither the proposer nor the reviewer sees
them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from pydantic import Field, model_validator

from openinterpretability.core.strict import StrictModel

if TYPE_CHECKING:
    from openinterpretability.core.identifiers import ComponentIdentifier

OUTPUT_EFFECT_KINDS = ("mlp_neuron_pole", "dictionary_feature")
"""The unit kinds whose new hypotheses must state an output effect (#3211).

A head or a superposition has no single "high" setting to clamp to, so it needs none.
"""

OUTPUT_EFFECT_HELP = (
    "Required for a neuron pole or a dictionary latent; null for a head. One or two "
    "sentences: what the model writes when this unit is clamped high on neutral text, such "
    "as the tokens, topic or style that it pushes the continuation toward. Base it on the "
    "promoted tokens of the lens and on what follows the peaks. If you expect no visible "
    "effect on the text, say so. It is scored by steering (reported, not gated)."
)
"""The proposer's instruction for ``HypothesisDraft.output_effect``."""

NO_CONCEPT_RATE = "No concept rate"
"""The start of the line that ``steering-effect --skip-if-none`` prints when it judges nothing.

The experiment loop's steps quote it (``draw_review``), so the driver knows to skip the judge.
"""

OutputEffect = Annotated[
    str | None,
    Field(
        description="What the model writes when the unit is clamped high on neutral text, as "
        "the proposer predicts it. A new neuron-pole or latent hypothesis states it; older "
        "records and heads have none (#3211, reported, not gated).",
    ),
]
"""The submission's claimed output effect. ``None`` on older records and on heads."""


def require_output_effect(identifier: ComponentIdentifier, effect: str | None) -> None:
    """Raise ``ValueError`` if a neuron-pole or latent hypothesis has no output effect.

    Args:
        identifier: The unit, a
            :data:`~openinterpretability.core.identifiers.ComponentIdentifier`. Only its
            ``kind`` is read.
        effect: The hypothesis's output effect. ``None``, empty or blank text counts as
            no effect.

    Raises:
        ValueError: The unit is a neuron pole or a latent, and it has no output effect.

    Example:
        >>> from openinterpretability.core.identifiers import HeadIdentifier as H
        >>> from openinterpretability.core.identifiers import NeuronIdentifier as N
        >>> require_output_effect(H(model_name="m", layer=0, head_idx=1), None)
        >>> pole = N(model_name="m", layer=0, neuron_idx=1, pole="positive")
        >>> require_output_effect(pole, "Writes French.")
        >>> require_output_effect(pole, " ")
        Traceback (most recent call last):
        ...
        ValueError: The hypothesis for m L0/N1+ has no output_effect. ...
    """
    if identifier.kind in OUTPUT_EFFECT_KINDS and not (effect or "").strip():
        raise ValueError(
            f"The hypothesis for {identifier} has no output_effect. A neuron pole or a "
            "dictionary latent must say what the model writes when it is clamped high "
            "(#3211)."
        )


class SteeringSample(StrictModel):
    """One prompt's greedy continuations under each intervention."""

    prompt: str = Field(min_length=1)
    baseline: str = Field(description="The continuation with no intervention.")
    ablated: str = Field(description="The same with the unit ablated at every position.")
    clamped: list[str] = Field(
        description="The same with the unit clamped at every position, one per `multiples`."
    )
    control: list[str] | None = Field(
        default=None,
        description="The same with the matched random control clamped instead, one per "
        "`multiples` (#5069). None on older records.",
    )
    prompted: str | None = Field(
        default=None,
        description="The prompting baseline: the continuation with no intervention, after a "
        "prefix that asks for the claimed output effect (#5070). None when the hypothesis "
        "states no output effect, and on older records.",
    )


class SteeringControl(StrictModel):
    """A matched random control for the clamp, and the next-token KL of each (#5069).

    A neuron pole's control is a random other neuron in its layer, clamped to the same
    signed value. A head's control is a random other head, pushed the same distance (σ units)
    along a random direction. A latent's control is a random direction with the norm of its decoder
    row, added at its site times the same value. Each KL is KL(baseline ‖ clamped) of the
    next token after the last prompt token, averaged over the prompts. So a reader can
    tell the unit's drift from what any clamp of that size does. Reported, not gated.
    """

    seed: int = Field(description="The seed that chose the control neuron or direction.")
    control_neuron: int | None = Field(
        default=None,
        ge=0,
        description="The control neuron's index in the unit's layer. None for a latent, "
        "whose control is a random direction.",
    )
    control_head: int | None = Field(
        default=None,
        ge=0,
        description="The control head's index in the unit's layer. Set only for a head, "
        "whose control is a random other head pushed along a random direction (#5071).",
    )
    unit_kl: list[float] = Field(
        description="The mean next-token KL with the unit clamped, one per `multiples`."
    )
    control_kl: list[float] = Field(
        description="The mean next-token KL with the control clamped, one per `multiples`."
    )

    @model_validator(mode="after")
    def _non_negative(self) -> SteeringControl:
        """Require every KL to be zero or more."""
        if any(kl < 0 for kl in [*self.unit_kl, *self.control_kl]):
            raise ValueError("a KL is never negative")
        return self


class SteeringFluency(StrictModel):
    """How fluent each condition's continuations are, under the unsteered model (#5070).

    A continuation's score is its mean log-probability per token under the unsteered
    model, given the neutral prompt alone, in nats. Each value here is the mean of those
    scores over the prompts. A continuation with no tokens has no score. A value is
    ``None`` when no prompt's continuation has a score. Higher is more fluent, and every
    value is at most 0. Reported, not gated.
    """

    baseline: float | None = Field(description="The mean score of the baseline texts.")
    ablated: float | None = Field(description="The mean score of the ablated texts.")
    clamped: list[float | None] = Field(
        description="The mean score of the clamped texts, one per `multiples`."
    )
    control: list[float | None] = Field(
        description="The mean score of the control's texts, one per `multiples`."
    )
    prompted: float | None = Field(
        default=None,
        description="The mean score of the prompting baseline's texts. None when there is "
        "no prompting baseline.",
    )

    @model_validator(mode="after")
    def _not_positive(self) -> SteeringFluency:
        """Require every score to be at most 0, as a log-probability is."""
        scores = [self.baseline, self.ablated, *self.clamped, *self.control, self.prompted]
        if any(s is not None and s > 0 for s in scores):
            raise ValueError("a mean log-probability is never positive")
        return self


class SteeringConceptRate(StrictModel):
    """How often each condition's continuations show the claimed output effect (#10513).

    A judge reads the claimed ``output_effect`` and every distinct continuation, each
    after its neutral prompt, in one shuffled list. The judge does not see which condition
    wrote which text. It names the texts that show the effect. Each value here is the
    fraction of prompts whose continuation the judge named. A value is ``None`` when the
    condition has no texts. Reported, not gated.
    """

    judge_model: str = Field(min_length=1, description="The model that judged the texts.")
    seed: int = Field(description="The seed that shuffled the texts for the judge.")
    texts: int = Field(ge=0, description="The number of distinct texts that the judge read.")
    baseline: float | None = Field(description="The rate of the baseline texts.")
    ablated: float | None = Field(description="The rate of the ablated texts.")
    clamped: list[float | None] = Field(
        description="The rate of the clamped texts, one per `multiples`."
    )
    control: list[float | None] = Field(
        description="The rate of the control's texts, one per `multiples`."
    )
    prompted: float | None = Field(
        default=None,
        description="The rate of the prompting baseline's texts. None when there is no "
        "prompting baseline.",
    )

    @model_validator(mode="after")
    def _fractions(self) -> SteeringConceptRate:
        """Require every rate to be from 0 to 1."""
        rates = [self.baseline, self.ablated, *self.clamped, *self.control, self.prompted]
        if any(r is not None and not 0 <= r <= 1 for r in rates):
            raise ValueError("a concept rate is a fraction from 0 to 1")
        return self


class KLSteeredSet(StrictModel):
    """The continuations of every output prompt at one target next-token KL."""

    target_kl: float = Field(
        description="The signed target. The sign is the direction of the offset: + toward "
        "the pole, − away from it. The size is the KL that the search aimed for."
    )
    offset: float = Field(
        ge=0.0,
        description="The size of the offset that the search found, in activation units. It "
        "is added to the unit's activation at every position, with the sign of `target_kl`.",
    )
    kl: float = Field(
        ge=0.0,
        description="The mean next-token KL(baseline ‖ steered) at that offset, over the "
        "prompts. It is below the target when the search reached its cap first.",
    )
    texts: list[str] = Field(description="One greedy continuation per prompt.")


class KLSteeredTexts(StrictModel):
    """Texts steered to fixed next-token KLs, for the output score (#3211).

    The design follows Gur-Arieh et al. (2025): two KL sizes in both signs on three short
    prompts give 12 texts. Reported, not gated.
    """

    prompts: list[str] = Field(min_length=1)
    max_new_tokens: int = Field(gt=0)
    baseline: list[str] = Field(description="One unsteered continuation per prompt.")
    sets: list[KLSteeredSet] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_text_per_prompt(self) -> KLSteeredTexts:
        """Require baseline and every steered set to hold one text per prompt."""
        for texts in [self.baseline, *(s.texts for s in self.sets)]:
            if len(texts) != len(self.prompts):
                raise ValueError(f"{len(texts)} texts for {len(self.prompts)} prompts")
        return self


class SteeringSamples(StrictModel):
    """Every prompt's continuations, with the unit clamped high or ablated."""

    clamp_unit: float = Field(
        gt=0.0,
        description="The strength one multiple stands for: the unit's top activation in the "
        "scan (`max_activation`). A neuron pole is clamped to that signed value. "
        "For a head it is σ, the std of the head's output along its class-mean direction (#5071).",
    )
    multiples: list[float] = Field(min_length=1)
    max_new_tokens: int = Field(gt=0)
    samples: list[SteeringSample]
    kl_calibrated: KLSteeredTexts | None = Field(
        default=None,
        description="Texts steered to fixed next-token KLs (#3211). None on older records.",
    )
    control: SteeringControl | None = Field(
        default=None,
        description="The matched random control and the KLs (#5069). None on older records.",
    )
    prompting_template: str | None = Field(
        default=None,
        description="The prompt of the prompting baseline, with `{effect}` for the output "
        "effect and `{prompt}` for the neutral prompt (#5070). None when there is no "
        "prompting baseline.",
    )
    fluency: SteeringFluency | None = Field(
        default=None,
        description="The fluency of each condition's continuations (#5070). None on older records.",
    )
    concept_rate: SteeringConceptRate | None = Field(
        default=None,
        description="How often each condition's continuations show the claimed output effect, "
        "as a judge reads them (#10513). None when no judge has read them.",
    )

    @model_validator(mode="after")
    def _one_text_per_multiple(self) -> SteeringSamples:
        """Require one clamped text, control text, KL, fluency and concept rate per multiple."""
        n = len(self.multiples)
        for s in self.samples:
            for name, texts in (("clamped", s.clamped), ("control", s.control)):
                if texts is not None and len(texts) != n:
                    raise ValueError(
                        f"{s.prompt!r} has {len(texts)} {name} texts for {n} multiples"
                    )
        if self.control is not None:
            for name, kls in (("unit", self.control.unit_kl), ("control", self.control.control_kl)):
                if len(kls) != n:
                    raise ValueError(f"{len(kls)} {name} KLs for {n} multiples")
        if self.fluency is not None:
            for name, scores in (
                ("clamped", self.fluency.clamped),
                ("control", self.fluency.control),
            ):
                if len(scores) != n:
                    raise ValueError(f"{len(scores)} {name} fluencies for {n} multiples")
        # The fluency and the concept rate give one value per multiple, as the texts do.
        if self.concept_rate is not None:
            for name, rates in (
                ("clamped", self.concept_rate.clamped),
                ("control", self.concept_rate.control),
            ):
                if len(rates) != n:
                    raise ValueError(f"{len(rates)} {name} concept rates for {n} multiples")
        return self
