"""Hubs as entities: identity, derived standing and artefact facts (issue #4285).

A hub is a neuron or head that the wiring joins to many studied units
(:func:`openinterpretability.builder.registry.circuits.hubs`). It has no experiments of its own. So
its standing is its center's: the same ``Standing`` per pole, or for the head, that the
center's page shows. Nothing is stored.

A hub can be an artefact, so its facts are reported, not gated (``docs/circuits-and-hubs.md``):

- *Default-on.* The share of scan tokens that the center is active on, from its lead
  experiment, and whether that reaches the protocol's ``max_active_share``.
- *Output norm against its layer.* The center's output-weight norm, the median of its layer,
  and its percentile there (``neuron-family-triage``). For a neuron, the norm is |W_out
  column| over the layer's neurons. For a head, it is |W_O,h| over its heads. These come
  from weights, so ``open-interpretability circuits
  hubs`` records them in ``data/hubs/<model>.jsonl``, and the build reads the newest row.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.core.identifiers import HubIdentifier, model_slug
from openinterpretability.core.strict import StrictModel

HUBS_DIR = Path("data/hubs")


class NormRow(StrictModel):
    """One hub center's output-weight norm against its layer, on one day."""

    hub: str  # the HubIdentifier slug
    date: str
    norm: float
    layer_median: float
    percentile: float  # the share of the layer's neurons or heads with a smaller norm


@dataclass
class HubEntity:
    """A hub with its identity, derived standing and artefact facts."""

    identifier: HubIdentifier
    neighbours: int  # the studied units wired to it
    standings: dict = field(default_factory=dict)  # pole (or "head") → the center's Standing
    active_share: dict[str, float | None] = field(default_factory=dict)  # per side
    default_on: dict[str, bool] = field(default_factory=dict)  # per side
    norm: NormRow | None = None


def identifier(unit) -> HubIdentifier:
    """The hub identifier of a :class:`~openinterpretability.builder.registry.tree.UnitNode` center.

    Args:
        unit: The unit node at the hub's center.

    Returns:
        :class:`HubIdentifier` naming the model, layer, center kind, and index.

    Examples:
        >>> from types import SimpleNamespace
        >>> identifier(SimpleNamespace(model="gpt2", layer=3, idx=7, is_head=False)).slug
        'gpt2/L3/N7/HUB'
    """
    center = "head" if unit.is_head else "neuron"
    return HubIdentifier(model_name=unit.model, layer=unit.layer, center=center, index=unit.idx)


def _facts(standing) -> tuple[float | None, bool]:
    """The active share and the default-on flag from a standing's lead experiment.

    Args:
        standing: The unit standing whose lead record supplies the facts.
    """
    return record_facts(standing.lead.record)


def record_facts(record) -> tuple[float | None, bool]:
    """The active share and the default-on flag that one experiment shows.

    Args:
        record: The experiment record to inspect.

    Returns:
        Pair ``(active_share, default_on)`` for ``record``.

    Examples:
        >>> from types import SimpleNamespace
        >>> metrics = SimpleNamespace(active_share=0.1, gates={"not_default_on": True})
        >>> sub = SimpleNamespace(activation_histogram=None, max_activation=None)
        >>> record_facts(SimpleNamespace(verdict=SimpleNamespace(metrics=metrics), submission=sub))
        (0.1, False)
    """
    from openinterpretability.core.schemas import ReviewPolicy, scan_active_share
    from openinterpretability.planning.planner import _default_on

    metrics = record.verdict.metrics
    share = metrics.active_share if metrics and metrics.active_share is not None else None
    if share is None:
        share = scan_active_share(record.submission, ReviewPolicy())
    return share, _default_on(record)


def hub_entities(found_hubs: Iterable, norms: dict[str, NormRow] | None = None) -> list[HubEntity]:
    """A :class:`HubEntity` for each hub that the site finds, in the same order.

    Args:
        found_hubs: The hub objects to convert into entities.
        norms: Optional map from hub slug to its newest norm row.

    Returns:
        List of :class:`HubEntity` instances matching the order of ``found_hubs``.

    Examples:
        >>> from types import SimpleNamespace
        >>> u = SimpleNamespace(model="gpt2", layer=1, idx=2, is_head=True, standings={})
        >>> entities = hub_entities([SimpleNamespace(unit=u, neighbours=["a", "b"])])
        >>> entities[0].identifier.slug, entities[0].neighbours
        ('gpt2/L1/H2/HUB', 2)
    """
    out = []
    for hub in found_hubs:
        ident = identifier(hub.unit)
        entity = HubEntity(ident, len(hub.neighbours), dict(hub.unit.standings))
        for side, standing in hub.unit.standings.items():
            entity.active_share[side], entity.default_on[side] = _facts(standing)
        entity.norm = (norms or {}).get(ident.slug)
        out.append(entity)
    return out


def path_for(model: str, folder: Path = HUBS_DIR) -> Path:
    """``data/hubs/<model slug>.jsonl``.

    Args:
        model: The model name to map to a file path.
        folder: The directory that holds hub norm files.

    Returns:
        Path to ``<folder>/<model slug>.jsonl``.

    Examples:
        >>> str(path_for("Qwen/Qwen2.5-0.5B", Path("hubs")))
        'hubs/Qwen--Qwen2.5-0.5B.jsonl'
    """
    return folder / f"{model_slug(model)}.jsonl"


def load_norms(path: Path) -> dict[str, NormRow]:
    """The newest row per hub, or none when the file is missing.

    Args:
        path: The JSONL file that holds recorded norm rows.

    Returns:
        Map from hub slug to its newest :class:`NormRow`, or empty when ``path`` is absent.

    Examples:
        >>> load_norms(getfixture("tmp_path") / "missing.jsonl")
        {}
    """
    if not path.exists():
        return {}
    newest: dict[str, NormRow] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = NormRow.model_validate_json(line)
            if row.hub not in newest or row.date >= newest[row.hub].date:
                newest[row.hub] = row
    return newest


def layer_norms(runner, layer: int, center: str):
    """Every neuron's |W_out column|, or every head's |W_O,h|, in ``layer``.

    Args:
        runner: The model runner that exposes layer weights.
        layer: The layer index to measure.
        center: The center kind, ``"head"`` or ``"neuron"``.

    Returns:
        1D float tensor of output-weight norms on CPU for every unit in ``layer``.
    """
    import torch

    if center == "head":
        heads = range(runner.n_heads)
        return torch.stack([runner.head_output_weights(layer, h).float().norm() for h in heads])
    from openinterpretability.harness.memory import loaded

    proj = runner.down_proj(layer)
    with loaded(proj):  # streamed: the weights are real only inside this block
        w = proj.weight.detach().float()
        return (w.norm(dim=0) if hasattr(proj, "in_features") else w.norm(dim=1)).cpu()


def norm_row(runner, ident: HubIdentifier, date: str) -> NormRow:
    """The center's norm, its layer's median and its percentile, from the weights.

    Args:
        runner: The model runner that exposes layer weights.
        ident: The hub identifier of the target center.
        date: The ISO date string to stamp on the row.

    Returns:
        :class:`NormRow` with rounded norm, layer median, and percentile.
    """
    norms = layer_norms(runner, ident.layer, ident.center)
    own = float(norms[ident.index])
    return NormRow(
        hub=ident.slug, date=date, norm=round(own, 6), layer_median=round(float(norms.median()), 6),
        percentile=round(float((norms < own).float().mean()), 6),
    )  # fmt: skip


def explain_notes(model: str, states: dict, folder: Path = HUBS_DIR) -> dict:
    r"""A :class:`~openinterpretability.core.records.explanation_records.HubNote` per hub center.

    It is keyed by the center's slug (``<model>/L5/H1``, or ``<model>/L3/N7`` for both
    poles). The hubs are those in ``data/hubs/<model>.jsonl``, which ``open-interpretability
    circuits hubs`` writes. ``states`` (:func:`openinterpretability.planning.planner.load_states`)
    give each pole's or head's newest experiment, for its active share (#4472).

    Args:
        model: The model name whose hubs to load.
        states: Map from unit key to its newest experiment state.
        folder: The directory that holds hub norm files.

    Returns:
        Map from center or pole slug to its
        :class:`~openinterpretability.core.records.explanation_records.HubNote`.

    Examples:
        >>> tmp = getfixture("tmp_path")
        >>> row = NormRow(
        ...     hub="gpt2/L1/H2/HUB", date="2026-11-16",
        ...     norm=1.5, layer_median=1.0, percentile=0.9,
        ... )
        >>> _ = (tmp / "gpt2.jsonl").write_text(row.model_dump_json() + "\n", encoding="utf-8")
        >>> sorted(explain_notes("gpt2", {}, folder=tmp))
        ['gpt2/L1/H2']
    """
    from openinterpretability.builder.hrefs import hub_href
    from openinterpretability.core.records.explanation_records import HubNote

    notes = {}
    for slug, row in load_norms(path_for(model, folder)).items():
        center = slug.removesuffix("/HUB")
        key = center.split("/", 1)[1].replace("/", "-")  # L5-H1, as the site names it
        note = HubNote(hub=slug, href=hub_href(model_slug(model), key), norm=row.norm,
                       layer_median=row.layer_median, percentile=row.percentile)  # fmt: skip
        for unit in (center, f"{center}-positive", f"{center}-negative"):
            state = states.get(unit)
            if state is not None:
                share, default_on = record_facts(state.record)
                facts = {"active_share": share, "default_on": default_on}
                notes[unit] = note.model_copy(update=facts)
            elif unit == center:
                notes[unit] = note
    return notes


def mark_hubs(result, model: str, states: dict) -> None:
    """Set ``hub`` on each top unit that is a hub's center (#4472).

    Args:
        result: The explain result whose top units to annotate.
        model: The model name for the explained units.
        states: Map from unit key to its newest experiment state.

    Examples:
        >>> from types import SimpleNamespace
        >>> unit = SimpleNamespace(key=(0, 1, "positive"), hub="old")
        >>> mark_hubs(SimpleNamespace(poles=[unit]), "example/no-hubs", {})
        >>> unit.hub is None
        True
    """
    from openinterpretability.explain import _slug

    notes = explain_notes(model, states)
    for unit in result.poles:
        note = notes.get(_slug(model, unit.key))
        unit.hub = note.model_dump() if note is not None else None


def hub_line(hub: dict) -> str:
    """One line on a unit that is a hub's center: its id, page and artefact facts.

    Args:
        hub: The serialized hub note dictionary to format.

    Returns:
        One-line summary naming the hub id, page URL, and recorded artefact facts.

    Examples:
        >>> line = hub_line({"hub": "gpt2/L1/H2/HUB", "href": "models/gpt2/L1-H2.html"})
        >>> line.startswith("hub gpt2/L1/H2/HUB (") and "no facts recorded" in line
        True
    """
    facts = []
    if hub.get("active_share") is not None:
        on = "default-on" if hub.get("default_on") else "not default-on"
        facts.append(f"{on}, active on {hub['active_share']:.0%} of its scan")
    if hub.get("norm") is not None:
        facts.append(f"output norm {hub['norm']:.3g} against its layer's median "
                     f"{hub['layer_median']:.3g} (p{100 * hub['percentile']:.0f})")  # fmt: skip
    from openinterpretability.core.project import project_links

    told = "; ".join(facts) or "no facts recorded"
    url = project_links()["site_url"] + hub["href"]
    return f"hub {hub['hub']} ({url}): {told}. A hub can be an artefact."
