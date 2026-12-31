"""The registry and hub pages that circuit_pages renders, with fake views (#6491)."""

from types import SimpleNamespace as NS

import pytest

from openinterpretability.builder.pages import circuit_pages
from openinterpretability.crossmodel import hubs as hubs_module


class Render:
    """A renderer that keeps each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, href, template, **context):
        self.calls.append((href, template, context))


def _hub(neighbour):
    return NS(neighbours=[NS(href=neighbour)])


def test_a_registry_experiment_page_uses_its_template_and_member_links():
    e = NS(href="e.html")
    t = NS(experiments=[e])
    rc = NS(href="rc.html", members=[NS(label="N1", href="n1.html")], tasks=[t])
    render = Render()
    circuit_pages._render_registry(render, "model", [rc])
    assert render.calls == [
        ("rc.html", "circuits/circuit_unit.html", {"model": "model", "rc": rc}),
        ("e.html", "circuits/circuit_experiment.html",
         {"model": "model", "rc": rc, "t": t, "e": e, "units": {"N1": "n1.html"}}),
    ]  # fmt: skip


def test_a_hub_page_joins_only_the_circuits_that_share_a_neighbour(monkeypatch):
    monkeypatch.setattr(hubs_module, "hub_entities", lambda found, norms: ["entity"])
    near = NS(members=[NS(href="a.html"), NS(href=None)])
    far = NS(members=[NS(href="b.html")])
    hub = _hub("a.html")
    render = Render()
    circuit_pages._render_hubs(render, "model", [(hub, "h.html")], [near, far], {})
    context = {"model": "model", "hub": hub, "entity": "entity", "joins": [near]}
    assert render.calls == [("h.html", "circuits/hub.html", context)]


def test_hubs_without_an_entity_each_are_an_error(monkeypatch):
    monkeypatch.setattr(hubs_module, "hub_entities", lambda found, norms: ["entity"])
    found = [(_hub("a.html"), "h1.html"), (_hub("b.html"), "h2.html")]
    with pytest.raises(ValueError):
        circuit_pages._render_hubs(Render(), "model", found, [], {})
