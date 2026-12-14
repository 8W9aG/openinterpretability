"""The registry's taxonomy: what each kind of thing is, and how the kinds nest (#3703).

This module is the one definition of each concept. The About page reads it, and
``scripts/taxonomy_table.py`` writes it into ``docs/PROTOCOL.md`` §1 as a table. A test
fails when the table and this module differ. The precise definitions of the audited units
(the activations, the strength, the identifiers' fields) stay in the unit table of §1.

The identifier forms are examples. A test builds each one from its identifier class.
"""

from __future__ import annotations

from dataclasses import dataclass

from openinterpretability.core.record_kinds import RECORD_KINDS

#: Values of :attr:`Concept.own_verdict`.
OWN_VERDICT = "yes"
NO_VERDICT = "no"


@dataclass(frozen=True)
class Concept:
    """One kind of thing in the registry."""

    term: str
    definition: str
    part_of: str  # what it belongs to, or "" for a model
    contains: str  # what it holds, or ""
    own_verdict: str  # OWN_VERDICT when it has its own experiments, verdicts and page
    identifier: str  # an example of its identifier form
    sister: str  # what its sister in another model is, and whether the registry has one
    record: str = ""  # the record kind that holds its result (core.record_kinds), or ""

    @property
    def reproduced(self) -> str:
        """How CI checks the record that holds its result, from ``core.record_kinds`` (#4794).

        A concept with no record of its own gives "—".

        Examples:
            >>> TAXONOMY[0].reproduced
            '—'
        """
        checks = {k.name: k.check for k in RECORD_KINDS}
        return checks[self.record] if self.record else "—"

    @property
    def anchor(self) -> str:
        """The id of the concept's row on the About page.

        Examples:
            >>> TAXONOMY[0].anchor
            'taxonomy-model'
        """
        return "taxonomy-" + self.term.lower().replace(" ", "-")


TAXONOMY: tuple[Concept, ...] = (
    Concept(
        "Model",
        "An open-weight language model at a pinned revision.",
        "",
        "layers",
        NO_VERDICT,
        "openai-community/gpt2",
        "Through their layers, by relative depth: sisters sit at the same relative depth "
        "(`docs/analyses/layer-depth.md`).",
    ),
    Concept(
        "Layer",
        "One transformer block: an attention sublayer, then an MLP sublayer.",
        "a model",
        "neurons, heads, superpositions and dictionary features",
        NO_VERDICT,
        "L3",
        "The layer at the same relative depth in another model. Sisters agree with it "
        "far better than chance (`docs/analyses/layer-depth.md`).",
    ),
    Concept(
        "Neuron",
        "One coordinate of a layer's MLP hidden activation. Its page shows both of its poles.",
        "a layer",
        "two poles",
        "through its poles",
        "L3/N7",
        "Through its poles.",
    ),
    Concept(
        "Pole",
        "The positive or the negative half of a neuron's activation. "
        "Most experiments audit one neuron pole.",
        "a neuron",
        "",
        OWN_VERDICT,
        "L3/N7+",
        "In the registry: a mutual best match by activation over a shared corpus "
        "(`open-interpretability sisters`).",
        record="experiment",
    ),
    Concept(
        "Head",
        "One attention head of a layer. A head has no sign, so it has no poles.",
        "a layer",
        "",
        OWN_VERDICT,
        "L5/H1",
        "In the registry: a mutual best match by strength over a shared corpus "
        "(`open-interpretability head-sisters`).",
        record="experiment",
    ),
    Concept(
        "Superposition",
        "A feature that one layer spreads over several of its neurons. "
        "It is a direction within one layer, never across layers.",
        "a layer",
        "member neurons, each with a weight",
        OWN_VERDICT,
        "L2/S0123456789ab",
        "In the registry: the poles of another model that track it over a shared corpus "
        "(`open-interpretability superposition-sisters`). A superposition in another model "
        "is planned.",
        record="experiment",
    ),
    Concept(
        "Dictionary feature",
        "A latent of a published sparse dictionary (an SAE or a transcoder) on one layer. "
        "It is a learned direction, the baseline for native neurons, and never counted with them.",
        "a layer",
        "",
        OWN_VERDICT,
        "L4/F12",
        "None planned: it is a baseline.",
        record="experiment",
    ),
    Concept(
        "Circuit",
        "Units in several layers that work together: a cluster of the wiring graph between "
        "studied units. A task circuit traced by attribution is an analysis, not a registry "
        "circuit.",
        "a model",
        "neurons and heads from several layers",
        OWN_VERDICT,
        "C3",
        "In the registry: the units of another model that carry the circuit's task, found by "
        "attribution (`open-interpretability circuit-sisters`).",
        record="circuit",
    ),
    Concept(
        "Hub",
        "A neuron or head that the wiring joins to many studied units. "
        "Circuits leave hubs out, and a hub has no experiments of its own.",
        "a model",
        "its center, a neuron or a head",
        NO_VERDICT,
        "L3/N7/HUB",
        "Through its center.",
    ),
    Concept(
        "Explanation",
        "Why a model gives one answer to one prompt. It is written from the registry's evidence "
        "at three levels: a short form, a long form and the mechanism. A prompt is a page, and "
        "each explanation of it is an experiment.",
        "a sub-unit of a model",
        "the units it cites and its three levels",
        NO_VERDICT,
        "3f9a0c21b7e4",
        "",
        record="explanation",
    ),
    Concept(
        "Experiment",
        "One test of one hypothesis about one audited unit, with a verdict.",
        "an audited unit",
        "a hypothesis, probes and a verdict",
        NO_VERDICT,
        "20261019T050928Z",
        "A sister study tests a pole's explanation on its sister.",
        record="experiment",
    ),
    Concept(
        "Record",
        "The signed, write-once file of one experiment, in the wiki.",
        "an experiment",
        "the submission, the review and the provenance",
        NO_VERDICT,
        "wiki/experiments/<unit>/<time>.json",
        "",
        record="experiment",
    ),
)


def protocol_table() -> str:
    """The taxonomy as the Markdown table of ``docs/PROTOCOL.md`` §1.

    Returns:
        Markdown table with one row per concept in :data:`TAXONOMY`.

    Examples:
        >>> protocol_table().splitlines()[0]
        '| Term | Definition | Part of | Own verdict | Reproduced | Identifier | Sister |'
    """
    head = "| Term | Definition | Part of | Own verdict | Reproduced | Identifier | Sister |\n"
    rule = "| --- | --- | --- | --- | --- | --- | --- |\n"
    rows = "".join(
        f"| {c.term} | {c.definition} | {c.part_of or '—'} | {c.own_verdict} | {c.reproduced} | "
        f"`{c.identifier}` | {c.sister or '—'} |\n"
        for c in TAXONOMY
    )
    return head + rule + rows
