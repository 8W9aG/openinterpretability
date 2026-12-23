"""The parts of an answer record that are reported, never gated (#4917, #4934, #15122).

:class:`RouteReading`, :class:`LayerView` and :class:`RouteSpace` hold the route on each
prompt, for the page's figures. :class:`SeparatingPrompt` is the reviewer's corrupted prompt
that tells the claim from a rival route, and :class:`SeparatingReading` is what the patch did
there. :mod:`openinterpretability.core.answer_records` exports every name here.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from openinterpretability.core.strict import StrictModel


class SeparatingPrompt(StrictModel):
    """A corrupted prompt on which the claim and a rival predict different answers (#15122)."""

    prompt: str = Field(min_length=1, description="One of the reviewer's corrupted prompts.")
    rival: str = Field(min_length=1, description="The strongest other route, in one sentence.")
    claim_answer: str = Field(min_length=1, description="The claim's answer there, one token.")
    rival_answer: str = Field(min_length=1, description="The rival's answer there, one token.")
    why: str = Field(default="", description="Why each route predicts its answer.")


class SeparatingReading(StrictModel):
    """The route patched from one separating prompt: where both predicted answers go (#15122).

    Reported, never gated. Each answer's log-probability is keyed by run. ``clean`` is the
    claim's prompt. ``patched`` is the same prompt with the route's values from the separating
    prompt. ``corrupted`` is the separating prompt itself.
    """

    top: str  # the model's top token on the separating prompt
    given: bool  # that token is the claim's predicted answer. If not, the prompt shows nothing
    patched_top: str  # the top token of the patched run
    claim_answer: dict[str, float]
    rival_answer: dict[str, float]

    @property
    def moved(self) -> float:
        """How far the patch raises the claim's predicted answer, in nats.

        Examples:
            >>> runs = {"clean": -5.0, "patched": -2.0, "corrupted": -1.0}
            >>> SeparatingReading.model_construct(claim_answer=runs).moved
            3.0
        """
        return self.claim_answer["patched"] - self.claim_answer["clean"]


class LayerView(StrictModel):
    """The last token through the layers: a lens row and a spectrum row per layer (#4917)."""

    lens: list[dict[str, float]] = Field(default_factory=list)
    spectrum: list[list[list[float]]] = Field(default_factory=list)  # [layer][token][direction]
    space: list[list[list[float]]] = Field(default_factory=list)  # [layer][token][x, y, z]
    route_place: list[list[list[float]]] = Field(default_factory=list)  # in the route's axes


class RouteSpace(StrictModel):
    """The 3D space in which an answer's route writes (#4934): its corpus cloud and units.

    The axes are the 3 directions of most variance within the span of the route units'
    write directions (``embedding_space.route_directions``), at each layer.
    """

    cloud: list[list[list[float]]]  # [layer][corpus point][x, y, z]
    arrows: dict[str, list[list[float]]]  # unit → its write direction in 3D at each layer


class RouteReading(StrictModel):
    """The route on one prompt: what each unit does there, for the page's figures (#4917).

    Reported, never gated: the maintainer decided on 2026-11-18 that these don't change a
    verdict. Each unit is keyed by its label in the claim's route.
    """

    tokens: list[str]
    top: str  # the model's top token after the prompt
    answer_log_prob: float  # the claim's answer, at the prompt's last position
    route_share: float | None  # the route's cut over the cut from ablating every unit
    strength: dict[str, list[float]]  # unit → its strength at each token, 0 at the first
    attribution: dict[str, float]  # unit → its first-order attribution to the answer's logit
    edges: list[dict[str, Any]] = Field(default_factory=list)  # {source, target, weight}
    # The answer's log-probability with the original prompt's route values patched in. A
    # share of the gap would divide by almost 0 where the answer stays the same.
    patched_log_prob: float | None = None
    # Through the layers, the embedding first (answer_lens): the logit lens over the shared
    # candidate tokens, and the residual stream on the shared principal directions.
    lens: list[dict[str, float]] = Field(default_factory=list)
    spectrum: list[list[list[float]]] = Field(default_factory=list)  # [layer][token][direction]
    # Each token in the model's 3D embedding space, at each layer (embedding_space, #4929).
    space: list[list[list[float]]] = Field(default_factory=list)  # [layer][token][x, y, z]
    # The same in the route's axes: where the route's units write (#4934).
    route_place: list[list[list[float]]] = Field(default_factory=list)
    # The same with units switched off (mean-ablated). Every prompt has the whole route off.
    # The original prompt also has each route unit off on its own, keyed by its label.
    route_off: LayerView | None = None
    unit_off: dict[str, LayerView] = Field(default_factory=dict)
