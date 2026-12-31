"""A model's circuit pages: the index, a page per circuit and per hub, and the redirects.

:mod:`openinterpretability.builder.registry.circuits` says how circuits are named. Each unit
with a page gets a URL under ``circuits/`` and under ``hubs/``. One of the two may be a real
page. Every other one redirects to the page the unit appears on now. A unit in no circuit and no
hub redirects to its own page. So a URL from any earlier build keeps working.
"""

from __future__ import annotations

from openinterpretability.builder.hrefs import circuit_href, circuits_href, hub_href
from openinterpretability.builder.registry.circuit_units import CircuitData, circuit_views, page_ids
from openinterpretability.builder.registry.circuits import (
    HUB_RULE,
    Circuit,
    Hub,
    unit_key,
    unit_pages,
)


def render_circuits(
    render, model, found: list[Circuit], found_hubs: list[Hub], studied=frozenset()
) -> dict[str, str]:
    """Render ``model``'s circuit pages, and return each unit's circuit or hub page by href.

    The registry circuits (:mod:`openinterpretability.builder.registry.circuit_units`) come from the
    site context's ``circuit_data``, keyed by model slug. A circuit's sister rows link only
    to studied units and only to the circuits of models with such pages.

    Args:
        render: The site renderer callable.
        model: The model node whose circuit and hub pages to render.
        found: Wiring circuits found for ``model``.
        found_hubs: Hub units found for ``model``.
        studied: Unit page hrefs that the build writes.

    Returns:
        Mapping from each unit's page href to the circuit or hub page href that covers it.

    Examples:
        >>> from types import SimpleNamespace
        >>> render = lambda *args, **kwargs: None
        >>> render.common = {}
        >>> model = SimpleNamespace(slug="gpt2", layers=[])
        >>> render_circuits(render, model, [], [])
        {}
    """
    slug = model.slug
    pages = unit_pages(slug, found, found_hubs)
    every = render.common.get("circuit_data", {})
    data = every.get(slug, CircuitData())
    built = {href.split("/")[1] for href in studied}  # the models whose pages the build writes
    others = {s: page_ids(d) for s, d in every.items() if s in built}
    edges = [e for c in found for e in c.edges]
    registry = circuit_views(model, data, edges, studied, others)
    if not (found or found_hubs or registry):
        return pages
    circuits = [(c, circuit_href(slug, unit_key(c.root))) for c in found]
    hubs = [(hub, hub_href(slug, unit_key(hub.unit))) for hub in found_hubs]
    n_units = sum(len(c.units) for c in found)
    view = {"model": model, "found": circuits, "hubs": hubs, "n_units": n_units, **HUB_RULE}
    render(circuits_href(slug), "circuits/circuits.html", registry=registry, **view)
    for c, href in circuits:
        render(href, "circuits/circuit.html", model=model, c=c)
    _render_registry(render, model, registry)
    _render_hubs(render, model, hubs, registry, data.norms)
    real = {href for _, href in circuits + hubs}
    for layer in model.layers:
        for unit in layer.units:
            key = unit_key(unit)
            for href in (circuit_href(slug, key), hub_href(slug, key)):
                if href not in real:
                    render(href, "redirect.html", target=pages.get(unit.href, unit.href))
    return pages


def _render_registry(render, model, registry) -> None:
    """Each registry circuit's page, and a page for each of its experiments (#6638).

    Args:
        render: The site's renderer.
        model: The model's view.
        registry: The model's registry circuits (``circuit_units.CircuitView``).
    """
    for rc in registry:
        render(rc.href, "circuits/circuit_unit.html", model=model, rc=rc)
        units = {m.label: m.href for m in rc.members}
        for t in rc.tasks:
            for e in t.experiments:
                render(e.href, "circuits/circuit_experiment.html", model=model, rc=rc, t=t, e=e,
                       units=units)  # fmt: skip


def _render_hubs(render, model, hubs, registry, norms) -> None:
    """Each hub's page: its center's standing, its artefact facts and its circuits.

    Args:
        render: The site renderer callable.
        model: The model node that owns the hubs.
        hubs: ``(hub, href)`` pairs for the hub pages to render.
        registry: The model's registry circuits (``circuit_units.CircuitView``).
        norms: Weight-norm measurements for the model's units, keyed by unit label.
    """
    from openinterpretability.crossmodel.hubs import hub_entities

    entities = hub_entities([hub for hub, _ in hubs], norms)
    for (hub, href), entity in zip(hubs, entities, strict=True):
        near = {u.href for u in hub.neighbours}
        joins = [rc for rc in registry if near & {m.href for m in rc.members if m.href}]
        render(href, "circuits/hub.html", model=model, hub=hub, entity=entity, joins=joins)
