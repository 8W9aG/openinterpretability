"""Exact tests for openinterpretability/builder/registry/superpositions.py (#6491).

They kill the mutants that the other superposition tests let survive.
"""

from types import SimpleNamespace as NS

from openinterpretability.builder.registry.superpositions import (
    Member,
    add_members,
    count_pageless_neurons,
    members_of,
)
from openinterpretability.builder.registry.tree import LayerNode, ModelNode, UnitNode, neuron_href


def _experiment(exp_id: str, timestamp: str, weights: dict[int, float]):
    """An experiment whose record holds a profile with ``weights`` by neuron index."""
    members = [NS(neuron_idx=i, weight=w) for i, w in weights.items()]
    profile = NS(members=members, tag=exp_id, reads_input=False)
    record = NS(verdict=NS(timestamp=timestamp), submission=NS(superposition_profile=profile))
    return NS(id=exp_id, record=record)


def _unit(*experiments):
    """A superposition unit on layer 7 with ``experiments``."""
    return NS(experiments=list(experiments), layer=7, profile="unset")


def test_members_are_exact_and_sorted_by_magnitude_then_index():
    unit = _unit(_experiment("a", "2026-01-01", {3: 2.0, 5: -4.0, 9: 1.0, 11: -2.0}))
    model = NS(slug="org--net")
    assert members_of(model, unit) == [
        Member(5, -4.0, -1.0, neuron_href("org--net", 7, 5)),
        Member(3, 2.0, 0.5, neuron_href("org--net", 7, 3)),
        Member(11, -2.0, -0.5, neuron_href("org--net", 7, 11)),
        Member(9, 1.0, 0.25, neuron_href("org--net", 7, 9)),
    ]
    assert unit.profile.tag == "a"


def test_the_newest_record_is_the_latest_timestamp_not_the_largest_id():
    older = _experiment("z", "2026-01-01", {1: 1.0, 2: 2.0})
    newer = _experiment("a", "2026-02-01", {1: 3.0, 2: 1.0})
    unit = _unit(older, newer)
    assert [m.neuron_idx for m in members_of(NS(slug="s"), unit)] == [1, 2]
    assert unit.profile.tag == "a"


def test_equal_timestamps_are_broken_by_the_largest_id():
    first = _experiment("b", "2026-01-01", {1: 3.0, 2: 1.0})
    second = _experiment("a", "2026-01-01", {1: 1.0, 2: 3.0})
    unit = _unit(second, first)
    assert [m.neuron_idx for m in members_of(NS(slug="s"), unit)] == [1, 2]
    assert unit.profile.tag == "b"


def _superposition(sid: str, weights: dict[int, float]) -> UnitNode:
    """A superposition unit on layer 7 whose one record has ``weights``."""
    unit = UnitNode("org/net", 7, 0, f"{sid}.html", kind="superposition", superposition_id=sid)
    unit.experiments = [_experiment(sid, "t", weights)]
    return unit


def test_add_members_links_each_member_and_orders_its_memberships():
    a = _superposition("aaaa", {2: 1.0, 5: 4.0})
    b = _superposition("bbbb", {2: -2.0, 5: 2.0})
    studied = UnitNode("org/net", 7, 2, "n2.html")
    layer = LayerNode("org/net", 7, "l.html", units=[b, studied, a])
    model = ModelNode("org/net", "org--net", 8, "m.html", layers=[layer])
    add_members([model])
    assert [m.neuron_idx for m in a.members] == [5, 2] and b.member_count == 2
    assert [(x.superposition.label, x.relative) for x in studied.part_of] == [
        (b.label, -1.0),
        (a.label, 0.25),
    ]
    (page,) = layer.members
    assert (page.model, page.layer, page.idx) == ("org/net", 7, 5)
    assert page.href == neuron_href("org--net", 7, 5) and not page.experiments
    assert [(x.superposition.label, x.relative) for x in page.part_of] == [
        (a.label, 1.0),
        (b.label, 1.0),
    ]


def _layer(members: list[int], stopped: list[int]) -> LayerNode:
    """A layer with member-only pages at ``members`` and stopped scans at ``stopped``."""
    node = LayerNode("org/net", 0, "l.html")
    node.members = [UnitNode("org/net", 0, i, f"n{i}.html") for i in members]
    node.stopped = [NS(idx=i) for i in stopped]
    return node


def test_count_pageless_neurons_adds_members_and_stopped_scans():
    first = ModelNode("a", "a", 2, "a.html", layers=[_layer([1, 2, 3], [3, 4])])
    second = ModelNode("b", "b", 2, "b.html", layers=[_layer([5, 6, 7, 8], [])])
    totals = {"neurons": 100}
    count_pageless_neurons(totals, [first, second])
    assert totals == {"neurons": 100 + 6 + 2, "member_only": 6}
