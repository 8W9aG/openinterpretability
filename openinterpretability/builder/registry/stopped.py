"""Neurons that only stopped scans cover: studied, but with no experiment.

A scan stops on a neuron pole that is dead or default-on
(:mod:`openinterpretability.core.analysis.draws`).
The neuron still counts as studied, in the site's counts and maps. When the weights prove
the pole dead, it also counts as verified (:func:`explore_focus`). It has a page, which
lists its stops as its experiments list theirs (#3297).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from openinterpretability.builder.registry.tree import (
    LayerNode,
    ModelNode,
    UnitNode,
    layer_href,
    neuron_href,
)


@dataclass
class StoppedNeuron:
    """A neuron whose scans all stopped, so that neither pole has an experiment.

    ``outcomes`` gives each stopped pole and why, for example ``negative default-on``.
    """

    layer: int
    idx: int
    outcomes: list[str] = field(default_factory=list)
    href: str | None = None  # the neuron's page

    @property
    def label(self) -> str:
        """The neuron within its layer, for example ``N7``.

        Examples:
            >>> StoppedNeuron(layer=2, idx=7).label
            'N7'
        """
        return f"N{self.idx}"


STOP_OUTCOMES = {"dead": "dead", "default_on": "default-on"}


def add_stopped(models: Sequence[ModelNode], stops: Sequence) -> None:
    """File each neuron that only stopped scans cover under its model and layer.

    ``stops`` are the random draws and the stops of chosen units
    (:mod:`openinterpretability.core.analysis.draws`). A neuron with an experiment on either
    pole is already
    a unit, so it is left out. So is a model with no experiment: its width is unknown.

    Args:
        models: The model nodes whose layers receive stopped neurons in place.
        stops: Random draws and chosen-unit stops to group under each model and layer.

    Examples:
        >>> from types import SimpleNamespace
        >>> model = ModelNode("gpt2", "gpt2", 1, "models/gpt2/index.html")
        >>> ident = SimpleNamespace(kind="mlp_neuron_pole", model_name="gpt2",
        ...                         layer=0, neuron_idx=3, pole="positive")
        >>> stop = SimpleNamespace(identifier=ident, proven_dead=True, outcome="dead")
        >>> add_stopped([model], [stop])
        >>> [(n.label, n.outcomes) for n in model.layers[0].stopped]
        [('N3', ['positive proven dead'])]
    """
    by_name = {m.name: m for m in models}
    found: dict[tuple[str, int, int], set[str]] = {}
    for stop in stops:
        ident = stop.identifier
        # Skip non-neuron stops and models with no experiment, because their layer width is unknown.
        if ident.kind != "mlp_neuron_pole" or ident.model_name not in by_name:
            continue
        why = "proven dead" if stop.proven_dead else STOP_OUTCOMES[stop.outcome]
        key = (ident.model_name, ident.layer, ident.neuron_idx)
        found.setdefault(key, set()).add(f"{ident.pole} {why}")
    for (name, layer_idx, idx), outcomes in sorted(found.items()):
        model = by_name[name]
        layer = next((lay for lay in model.layers if lay.layer == layer_idx), None)
        if layer is not None and any(n.idx == idx for n in layer.neurons):
            continue
        if layer is None:
            layer = LayerNode(name, layer_idx, layer_href(model.slug, layer_idx))
            model.layers.append(layer)
            model.layers.sort(key=lambda lay: lay.layer)
            model.n_layers = max(model.n_layers, layer_idx + 1)
        href = neuron_href(model.slug, layer_idx, idx)
        layer.stopped.append(StoppedNeuron(layer_idx, idx, sorted(outcomes), href))


def stopped_unit(model: ModelNode, neuron: StoppedNeuron) -> UnitNode:
    """The unit that the page of ``neuron`` shows: a neuron with no experiment.

    Args:
        model: The model node that owns ``neuron``.
        neuron: The stopped neuron to wrap as a pageless unit node.

    Returns:
        A :class:`UnitNode` with no experiments representing ``neuron``.

    Examples:
        >>> model = ModelNode("gpt2", "gpt2", 1, "models/gpt2/index.html")
        >>> unit = stopped_unit(model, StoppedNeuron(layer=0, idx=4, href="models/gpt2/L0/N4.html"))
        >>> unit.model, unit.layer, unit.idx
        ('gpt2', 0, 4)
    """
    return UnitNode(model.name, neuron.layer, neuron.idx, neuron.href or "")


def explore_focus(models: Sequence[ModelNode], draws: Sequence = ()) -> dict:
    """The coverage target, the explore focus, and each model's verified neurons.

    A neuron counts as verified when a pole stands VERIFIED or is proven dead in
    ``draws``. Give it the random draws and the stops of chosen units together, as the
    planner reads both (:func:`openinterpretability.planning.planner.dead`). The site reads a
    standing and the planner reads the latest record. So the two can name a different focus for a
    time.

    Args:
        models: The built model tree nodes to measure coverage across.
        draws: Random draws and chosen-unit stops that supply proven-dead counts.

    Returns:
        Dictionary with ``target``, the focused ``model`` name or None, and per-model
        ``verified`` and ``dead`` neuron counts under ``models``.

    Examples:
        >>> result = explore_focus([], [])
        >>> result["model"], result["models"]
        (None, {})
    """
    from openinterpretability.planning.planner import coverage_target  # it reads pyproject.toml
    from openinterpretability.planning.planner_models import ModelCoverage, focus_model

    dead = {
        (d.identifier.model_name, d.identifier.layer, d.identifier.neuron_idx)
        for d in draws
        if d.proven_dead
    }
    counts = {}
    for m in models:
        verified = {(lay.layer, n.idx) for lay in m.layers for n in lay.neurons if n.verified}
        proven = {(layer, idx) for name, layer, idx in dead if name == m.name}
        counts[m.name] = {"verified": len(verified | proven), "dead": len(proven)}
    target = coverage_target()
    covered = (
        ModelCoverage(m.name, m.neurons, m.total_neurons, counts[m.name]["verified"])
        for m in models
    )
    return {"target": target, "model": focus_model(covered, target), "models": counts}


def focus_model_node(models: Sequence[ModelNode], focus: str | None) -> ModelNode | None:
    """Return the model node named by ``focus``, or None when none matches.

    Args:
        models: The built model tree nodes.
        focus: The explore focus model name from :func:`explore_focus`, or None.

    Returns:
        The matching :class:`ModelNode`, or None when ``focus`` is None or absent.

    Examples:
        >>> model = ModelNode("gpt2", "gpt2", 12, "models/gpt2/index.html")
        >>> focus_model_node([model], "gpt2").name
        'gpt2'
        >>> focus_model_node([model], None) is None
        True
    """
    return next((m for m in models if m.name == focus), None)
