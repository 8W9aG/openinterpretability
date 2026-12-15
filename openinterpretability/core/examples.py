"""What a scan shows of a unit.

A scan shows a unit's top-activating examples and the histogram of its strengths. For a
neuron, it shows the same for the other pole.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import Field, model_validator

from openinterpretability.core.identifiers import Pole
from openinterpretability.core.strict import StrictModel, UnitFloat

WEAK_BAND_TOP = 0.4
"""The top of the weak band, as a fraction of the unit's max (#8946). It is a display
bound, not a gate: the band starts at the review policy's activation line."""

WEAK_SAMPLE = 5
"""How many windows the scan samples from the weak band, across the corpus (#9072)."""


class Histogram(StrictModel):
    """Counts of strengths in bins; ``bin_edges`` has one more entry than ``counts``."""

    bin_edges: list[float] = Field(min_length=2)
    counts: list[int]

    @model_validator(mode="after")
    def _shape(self) -> Histogram:
        """Require ``counts`` to have one fewer entry than ``bin_edges``."""
        if len(self.counts) != len(self.bin_edges) - 1:
            raise ValueError("counts must have exactly len(bin_edges) - 1 entries")
        return self

    def share_at_least(self, line: float) -> float:
        """Return the share of values at or above ``line``.

        Only bins wholly above ``line`` count, so the result is a lower bound, within one
        bin of the exact share.

        Args:
            line: Lower strength bound whose active share to estimate.

        Returns:
            Fraction of counted values in bins starting at or above ``line``, or ``0.0``
            when the histogram has no counts.

        Examples:
            >>> Histogram(bin_edges=[0.0, 1.0, 2.0], counts=[3, 1]).share_at_least(1.0)
            0.25
        """
        total = sum(self.counts)
        # strict=False is zip's default; written explicitly only to satisfy ruff B905.
        pairs = zip(self.bin_edges, self.counts, strict=False)  # pragma: no mutate, equivalent
        above = sum(n for lo, n in pairs if lo >= line)
        return above / total if total else 0.0


class ActivatingExample(StrictModel):
    """A text snippet with per-token strengths (non-negative magnitudes).

    For an attention head, ``attends_to`` lists the tokens the peak token attends to
    most, strongest first, with their attention weights in ``attention_weights``.
    ``peak_labels`` gives the peak token's label in each of the scan's label sets. A
    document label, such as language, is the label of the token's document. It is
    ``None`` when the scan had no label sets, or the peak token has no label in any.
    """

    text: str
    tokens: list[str]
    activations: list[float]
    max_activation: float = Field(ge=0.0)
    max_token_index: int = Field(ge=0)
    attends_to: list[int] = Field(default_factory=list)
    attention_weights: list[UnitFloat] = Field(default_factory=list)
    peak_labels: dict[str, str] | None = None

    @model_validator(mode="after")
    def _aligned(self) -> ActivatingExample:
        """Check that tokens, activations, peak index and attention lists agree."""
        if len(self.tokens) != len(self.activations):
            raise ValueError("tokens and activations must be the same length")
        if self.tokens and self.max_token_index >= len(self.tokens):
            raise ValueError("max_token_index out of range")
        if len(self.attends_to) != len(self.attention_weights):
            raise ValueError("attends_to and attention_weights must be the same length")
        if any(not 0 <= i <= self.max_token_index for i in self.attends_to):
            raise ValueError("attends_to must index tokens up to the peak (attention is causal)")
        return self


class NearMiss(StrictModel):
    """A corpus window that is like a top example, measured on its own (#9208).

    ``similarity`` is the cosine of the window with its nearest top example.
    """

    example: ActivatingExample
    similarity: float


class NearMisses(StrictModel):
    """Windows near the top examples on which the unit is not strong, most similar first.

    ``inactive`` windows peak below the activation line. ``weak`` windows peak in the weak
    band, from the line to :data:`WEAK_BAND_TOP` × the unit's max.
    """

    inactive: list[NearMiss] = Field(default_factory=list)
    weak: list[NearMiss] = Field(default_factory=list)


class OppositePole(StrictModel):
    """A neuron's other pole, read from the same scan as the audited pole.

    The neuron's page shows it beside the audited pole. It is reported, not gated, and
    neither agent sees it.
    """

    pole: Pole
    top_examples: list[ActivatingExample]
    activation_histogram: Histogram | None = None


class _PoleOf(Protocol):
    """An identifier: ``pole`` is ``None`` for a unit with no sign."""

    @property
    def pole(self) -> Pole | None:
        """The audited neuron pole, or None for units without a sign."""


class _WithOppositePole(Protocol):
    """A model with an identifier and an optional opposite pole."""

    @property
    def identifier(self) -> _PoleOf:
        """The identifier of the audited unit."""

    @property
    def opposite_pole(self) -> OppositePole | None:
        """The scan summary of the neuron's other pole, or None."""


def check_opposite_pole(model: _WithOppositePole) -> None:
    """Reject an ``opposite_pole`` that the unit cannot have.

    Only a neuron pole has an opposite pole, and it must not be the audited pole.

    Args:
        model: Schema instance carrying an identifier and optional opposite pole.

    Raises:
        ValueError: When ``model`` is not a neuron pole, or ``opposite_pole`` has the same
            sign as the audited pole.

    Examples:
        >>> from types import SimpleNamespace
        >>> opp = OppositePole(pole="negative", top_examples=[])
        >>> obj = SimpleNamespace(identifier=SimpleNamespace(pole="positive"), opposite_pole=opp)
        >>> check_opposite_pole(obj) is None
        True
    """
    if model.opposite_pole is None:
        return
    pole = model.identifier.pole
    if pole is None:
        raise ValueError("opposite_pole is only for neuron poles")
    if model.opposite_pole.pole == pole:
        raise ValueError("opposite_pole must be the pole the identifier does not name")
