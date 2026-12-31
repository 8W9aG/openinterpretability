"""Exact positions and sizes from the circuit layout (#6491)."""

from openinterpretability.builder.registry import circuits
from openinterpretability.builder.registry.circuits import CircuitEdge
from openinterpretability.builder.registry.tree import UnitNode


def _unit(layer, idx, href, kind="mlp_neuron_pole"):
    return UnitNode(model="m", layer=layer, idx=idx, href=href, kind=kind)


def test_the_layout_puts_heads_first_and_columns_by_layer_order():
    head = _unit(2, 9, "h.html", kind="attn_head")
    n1 = _unit(2, 1, "b.html")
    n1_twin = _unit(2, 1, "a.html")
    n5 = _unit(2, 5, "c.html")
    late = _unit(7, 0, "z.html")
    edges = [
        CircuitEdge(n5, late),
        CircuitEdge(n1, late),
        CircuitEdge(head, late),
        CircuitEdge(n1_twin, late),
    ]
    c = circuits._layout(edges)
    assert [u.href for u in c.units] == ["h.html", "a.html", "b.html", "c.html", "z.html"]
    assert c.edges is edges
    assert c.positions == {
        "h.html": (40, 40),
        "a.html": (40, 84),
        "b.html": (40, 128),
        "c.html": (40, 172),
        "z.html": (160, 40),
    }
    assert (c.width, c.height) == (200, 212)


def test_a_one_column_layout_is_its_padding_wide():
    a, b = _unit(3, 0, "a.html"), _unit(3, 1, "b.html")
    c = circuits._layout([CircuitEdge(a, b)])
    assert c.positions == {"a.html": (40, 40), "b.html": (40, 84)}
    assert (c.width, c.height) == (80, 124)
