"""Superpositions on the site: their members, and the links from each member neuron.

A superposition is a sparse direction over one layer's MLP neurons
(:class:`~openinterpretability.core.profiles.SuperpositionProfile`). Its page lists its members.
Each member neuron's page lists the superpositions that it is a member of. A member neuron
with no experiment of its own gets a short page that lists them. Such a neuron counts
as studied, apart from the coverage numbers (:attr:`.tree.LayerNode.member_only`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from openinterpretability.builder.registry.tree import (
    SIDES,
    LayerNode,
    ModelNode,
    UnitNode,
    neuron_href,
)

(SIDE,) = SIDES["superposition"]  # what a superposition's page groups its experiments under


@dataclass
class Member:
    """One member neuron of a superposition, as the superposition's page shows it."""

    neuron_idx: int
    weight: float
    relative: float  # the weight over the largest |weight| of the superposition
    href: str  # the member neuron's page, or "" for a coordinate of the MLP's input


@dataclass
class Membership:
    """One superposition that a neuron is a member of, as the neuron's page shows it."""

    superposition: UnitNode
    relative: float  # this neuron's weight over the largest |weight| of the superposition

    @property
    def standing(self):
        """The superposition's standing.

        Examples:
            >>> from types import SimpleNamespace
            >>> unit = SimpleNamespace(standings={"superposition": "VERIFIED"})
            >>> Membership(superposition=unit, relative=1.0).standing
            'VERIFIED'
        """
        return self.superposition.standings.get(SIDE)


def members_of(model: ModelNode, unit: UnitNode) -> list[Member]:
    """The members of the superposition ``unit``, from its newest record, by |weight|.

    It also keeps that record's profile on ``unit``, for its method and source.

    Args:
        model: The model node whose slug builds each member neuron's href.
        unit: The superposition unit whose newest experiment holds the profile.

    Returns:
        Member neurons sorted by descending absolute weight and then neuron index.

    Examples:
        >>> from types import SimpleNamespace
        >>> prof = SimpleNamespace(reads_input=False,
        ...                        members=[SimpleNamespace(neuron_idx=2, weight=-0.5),
        ...                                 SimpleNamespace(neuron_idx=5, weight=1.0)])
        >>> exp = SimpleNamespace(
        ...     id="e1",
        ...     record=SimpleNamespace(verdict=SimpleNamespace(timestamp="2026-11-01"),
        ...                            submission=SimpleNamespace(superposition_profile=prof)),
        ... )
        >>> model = ModelNode("gpt2", "gpt2", 1, "models/gpt2/index.html")
        >>> unit = UnitNode("gpt2", 0, "S1", "models/gpt2/L0/S1.html", kind="superposition",
        ...                 experiments=[exp])
        >>> [(m.neuron_idx, m.relative) for m in members_of(model, unit)]
        [(5, 1.0), (2, -0.5)]
    """
    newest = max(unit.experiments, key=lambda e: (e.record.verdict.timestamp, e.id))
    profile = unit.profile = newest.record.submission.superposition_profile
    if profile is None:
        return []
    scale = max(abs(m.weight) for m in profile.members)
    members = [
        Member(
            m.neuron_idx,
            m.weight,
            m.weight / scale,
            "" if profile.reads_input else neuron_href(model.slug, unit.layer, m.neuron_idx),
        )
        for m in profile.members
    ]
    return sorted(members, key=lambda m: (-abs(m.weight), m.neuron_idx))


# The members of a superposition that get a page and a link back, by |weight|. The sparse
# superpositions have at most 16 members. A rank-one LoRA direction (#7025) weighs every
# neuron of its layer. A page for each would add thousands of pages that say nothing
# (#7107). Its record and the registry export keep every member.
MEMBER_PAGES = 32


def add_members(models: Sequence[ModelNode]) -> None:
    """Give each superposition its members, and link each member neuron back to it.

    Only the :data:`MEMBER_PAGES` largest members by |weight| are kept, and
    ``member_count`` says how many there are in all. A kept member neuron with no
    experiment of its own gets a unit with no experiments in its layer's ``members``. The
    site renders that unit as a short page. A member that is a coordinate of the MLP's
    input is not a neuron, so it gets no page and no link.

    Args:
        models: The model tree nodes whose superpositions and member neurons to link.

    Examples:
        >>> from types import SimpleNamespace
        >>> prof = SimpleNamespace(reads_input=False,
        ...                        members=[SimpleNamespace(neuron_idx=3, weight=2.0)])
        >>> exp = SimpleNamespace(
        ...     id="e1",
        ...     record=SimpleNamespace(verdict=SimpleNamespace(timestamp="2026-11-01"),
        ...                            submission=SimpleNamespace(superposition_profile=prof)),
        ... )
        >>> sup = UnitNode("gpt2", 0, "S1", "models/gpt2/L0/S1.html", kind="superposition",
        ...                experiments=[exp])
        >>> layer = LayerNode("gpt2", 0, "models/gpt2/L0/index.html", units=[sup])
        >>> model = ModelNode("gpt2", "gpt2", 1, "models/gpt2/index.html", layers=[layer])
        >>> add_members([model])
        >>> sup.member_count, [n.idx for n in layer.members]
        (1, [3])
    """
    for model in models:
        for layer in model.layers:
            for unit in layer.superpositions:
                found = members_of(model, unit)
                unit.member_count, unit.members = len(found), found[:MEMBER_PAGES]
                for m in (m for m in unit.members if m.href):
                    neuron = _neuron(model, layer, m)
                    neuron.part_of.append(Membership(unit, m.relative))
            for neuron in [*layer.neurons, *layer.members]:
                neuron.part_of.sort(key=lambda x: (-abs(x.relative), x.superposition.label))


def _neuron(model: ModelNode, layer: LayerNode, member: Member) -> UnitNode:
    """The member's neuron unit: its studied unit, else its page with no experiment.

    Args:
        model: The model node that owns ``layer``.
        layer: The layer node searched for an existing neuron or updated with a new one.
        member: The superposition member specifying neuron index and href.
    """
    for neuron in [*layer.neurons, *layer.members]:
        if neuron.idx == member.neuron_idx:
            return neuron
    neuron = UnitNode(model.name, layer.layer, member.neuron_idx, member.href)
    layer.members.append(neuron)
    layer.members.sort(key=lambda n: n.idx)
    return neuron


def count_pageless_neurons(totals: dict, models: Sequence[ModelNode]) -> None:
    """Add the studied neurons with no experiment to the home page's ``totals``.

    The registry query counts only neurons with an experiment. This adds the neurons whose
    scans all stopped, and the superposition members with no experiment or stopped scan.
    ``totals["member_only"]`` is the number of those members.

    Args:
        totals: The home-page totals mapping updated in place with ``member_only`` and ``neurons``.
        models: The model tree nodes whose layers supply stopped and member-only counts.

    Examples:
        >>> from types import SimpleNamespace
        >>> layer = SimpleNamespace(member_only=2, stopped=["s1"])
        >>> totals = {"neurons": 5}
        >>> count_pageless_neurons(totals, [SimpleNamespace(layers=[layer])])
        >>> totals
        {'neurons': 8, 'member_only': 2}
    """
    layers = [layer for m in models for layer in m.layers]
    totals["member_only"] = sum(layer.member_only for layer in layers)
    totals["neurons"] += totals["member_only"] + sum(len(layer.stopped) for layer in layers)
