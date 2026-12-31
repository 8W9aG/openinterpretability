"""Registry circuits as unit pages, and the facts on hub pages (#4287).

This is step 5 of ``docs/circuits-and-hubs.md``.

A registry circuit has an id that survives as the registry grows (``C3``,
:mod:`openinterpretability.circuit_ids`). Its page shows its members, where it sits, its
lineage, its tasks with their standing and experiments, and its sub-circuits.

An experiment is **stale** when the circuit's members now differ from the members it
recorded (``cluster_members``). Its row names the units that joined or left since.

A task's standing follows §3 step 9 of the protocol, as ``docs/circuits-and-hubs.md`` gives
it. A record that a later one names in ``supersedes`` doesn't count. Independent reviews,
where the reviewer is not the proposer, outweigh self-reviews. The majority decides, and an
even split is :data:`CONTESTED`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

from openinterpretability.builder.registry.circuit_tasks import (  # noqa: F401  (re-exported)
    _MEMBER,
    CONTESTED,
    CircuitData,
    ExperimentView,
    TaskView,
    label,
    link_revisions,
    load_circuit_data,
    task_standing,
    tasks_of,
)
from openinterpretability.circuit_ids import jaccard


@dataclass
class LineageStep:
    """One event of a circuit's lineage, with the units that joined or left at it."""

    date: str
    event: str
    joined: list[str] = field(default_factory=list)
    left: list[str] = field(default_factory=list)
    others: list[str] = field(default_factory=list)  # a split's parts, a merge's sources


def lineage_of(cid: str, events: list[dict]) -> tuple[list[LineageStep], float | None]:
    """The circuit's lineage, and the overlap of its first members with its current ones.

    Args:
        cid: The registry circuit identifier (for example, ``C3``).
        events: Chronological lineage event rows for the model's circuits.

    Returns:
        The steps in the events' order, and the overlap, or ``None`` with no members.

    Examples:
        >>> events = [
        ...     {"id": "C1", "date": "2026-10-01", "event": "new", "members": ["L0/N1", "L0/N2"]},
        ...     {"id": "C1", "date": "2026-10-02", "event": "grow", "members": ["L0/N1", "L0/N3"]},
        ... ]
        >>> steps, stability = lineage_of("C1", events)
        >>> steps[1].joined, steps[1].left, round(stability, 2)
        (['L0/N3'], ['L0/N2'], 0.33)
    """
    steps, first, before = [], None, frozenset()
    for e in events:
        if e["id"] != cid:
            continue
        members = frozenset(e.get("members", before))
        first = members if first is None and "members" in e else first
        joined = sorted(label(m) for m in members - before) if e["event"] == "grow" else []
        left = sorted(label(m) for m in before - members) if e["event"] == "grow" else []
        others = list(e.get("into", e.get("from", [])))
        steps.append(LineageStep(e["date"], e["event"], joined, left, others))
        before = members
    stability = jaccard(first, before) if first is not None else None
    return steps, stability


def family(cid: str, events: list[dict]) -> tuple[list[str], list[str]]:
    """The circuit's sub-circuits (merged into it), and the larger circuits it merged into.

    Args:
        cid: The registry circuit identifier (for example, ``C3``).
        events: Chronological lineage event rows for the model's circuits.

    Returns:
        The ids of the sub-circuits, and of the larger circuits.

    Examples:
        >>> events = [{"id": "C1", "event": "merge", "from": ["C1", "C2"]}]
        >>> family("C1", events), family("C2", events)
        ((['C2'], []), ([], ['C1']))
    """
    subs = sorted({s for e in events if e["event"] == "merge" and e["id"] == cid
                   for s in e.get("from", []) if s != cid})  # fmt: skip
    parents = sorted({e["id"] for e in events if e["event"] == "merge" and e["id"] != cid
                      and cid in e.get("from", [])})  # fmt: skip
    return subs, parents


@dataclass
class MemberView:
    """One member of a circuit: its label, and its page and status when it has a page."""

    label: str
    href: str | None
    status: str | None


@dataclass
class CircuitView:
    """One registry circuit's page."""

    id: str
    href: str
    members: list[MemberView]
    depth: float | None  # mean relative depth of the members, 0 (first layer) to 1 (last)
    position: float | None  # mean neuron index over the MLP width, of the neuron members
    lineage: list[LineageStep]
    stability: float | None  # Jaccard overlap of the first members and the current ones
    tasks: list[TaskView]
    subs: list[str]  # circuits merged into this one
    parents: list[str]  # larger circuits this one merged into
    wiring: object | None  # builder.registry.circuits.Circuit of the edges between members
    pages: frozenset[str]  # the ids of the circuits that have a page; a gone circuit has none
    sisters: list[SisterCircuitView] = field(default_factory=list)  # its task in other models

    @property
    def layers(self) -> tuple[int, int] | None:
        """The first and last layer of the members.

        Examples:
            >>> from types import SimpleNamespace
            >>> members = [MemberView("L3/N7", None, None), MemberView("L5/H1", None, None)]
            >>> CircuitView.layers.fget(SimpleNamespace(members=members))
            (3, 5)
        """
        found = [int(m[1]) for m in (_MEMBER.search(x.label) for x in self.members) if m]
        return (min(found), max(found)) if found else None

    @property
    def stale(self) -> int:
        """How many of its experiments ran on members that have changed since.

        Examples:
            >>> from types import SimpleNamespace
            >>> experiments = [ExperimentView(None, "e1.json", joined=["L0/N1"])]
            >>> task = TaskView("plurals", "", None, experiments)
            >>> CircuitView.stale.fget(SimpleNamespace(tasks=[task]))
            1
        """
        return sum(e.stale for t in self.tasks for e in t.experiments)


def _member(href: str, units: dict) -> MemberView:
    """Build a :class:`MemberView` with its page link and status when studied.

    Args:
        href: The unit's page href from the circuit membership list.
        units: Studied unit nodes keyed by page href.
    """
    from openinterpretability.builder.figures.charts import best_status

    unit = units.get(href)
    status = best_status(unit) if unit is not None and unit.standings else None
    return MemberView(label(href), href if unit is not None else None, status)


def _location(model, members: list[str]) -> tuple[float | None, float | None]:
    """The mean relative depth of ``members``, and the mean position of the neurons.

    Args:
        model: The model node that supplies layer count and MLP width.
        members: Member hrefs or labels in the circuit.
    """
    found = [m for m in (_MEMBER.search(x) for x in members) if m]
    if not found:
        return None, None
    depth = sum(int(m[1]) for m in found) / len(found) / max(1, model.n_layers - 1)
    neurons = [int(m[3]) for m in found if m[2] == "N"]
    width = getattr(model, "mlp_width", None)
    position = sum(neurons) / len(neurons) / width if neurons and width else None
    return depth, position


def circuit_views(
    model, data: CircuitData, edges: list, studied=frozenset(), others=None
) -> list[CircuitView]:
    """The model's registry circuits, by id, with ``edges`` (``circuit_edges``) among members.

    Args:
        model: The model node whose registry circuits to build.
        data: Loaded lineage, records, norms and sister rows for ``model``.
        edges: Wiring edges (``circuit_edges``) between studied units of ``model``.
        studied: Unit page hrefs that the build writes, passed to :func:`sister_views`.
        others: Circuit ids with pages in other models, keyed by model slug.

    Returns:
        A view per circuit, the merged ones included.

    Examples:
        >>> from types import SimpleNamespace
        >>> events = [
        ...     {"id": "C1", "date": "2026-10-01", "event": "new", "members": ["L0/N1", "L0/N2"]},
        ... ]
        >>> model = SimpleNamespace(slug="m", layers=[], n_layers=4)
        >>> [view] = circuit_views(model, CircuitData(lineage=events), edges=[])
        >>> view.id, [member.label for member in view.members], view.depth
        ('C1', ['L0/N1', 'L0/N2'], 0.0)
    """
    from labinacan.site.pii import scrub

    from openinterpretability.builder.hrefs import circuit_experiment_href, circuit_href
    from openinterpretability.builder.registry.circuits import _layout
    from openinterpretability.circuit_ids import load_events

    circuits = _kept(data.lineage, load_events(data.lineage))
    pages = frozenset(circuits)
    units = {u.href: u for layer in model.layers for u in layer.units}
    out = []
    for cid, members in sorted(circuits.items(), key=lambda kv: int(kv[0][1:])):
        inside = [e for e in edges if e.source.href in members and e.target.href in members]
        # The pages show the records' text, so personal data is removed as on unit pages.
        records = [(s, scrub(r)) for s, r in data.records if r.hypothesis.circuit_id == cid]
        page = partial(circuit_experiment_href, model.slug, cid)
        steps, stability = lineage_of(cid, data.lineage)
        subs, parents = family(cid, data.lineage)
        ordered = sorted(members, key=lambda h: (_sort_key(label(h)), h))
        out.append(CircuitView(
            cid, circuit_href(model.slug, cid), [_member(h, units) for h in ordered],
            *_location(model, ordered), steps, stability, tasks_of(records, members, page),
            subs, parents, _layout(inside) if inside else None, pages,
            sister_views(data.sisters, f"{model.slug}/{cid}", studied, others or {}),
        ))  # fmt: skip
    return out


@dataclass
class SisterPair:
    """A source member and its sister in the other model, each with its page or None."""

    source: str
    source_href: str | None
    sister: str
    sister_href: str | None


@dataclass
class SisterCircuitView:
    """One circuit's task, run on one other model (``circuit_sisters.SisterCircuitRow``)."""

    row: object  # circuit_sisters.SisterCircuitRow
    other_slug: str
    pairs: list[SisterPair]  # the sister-mapped members
    task_passes: bool  # the other model's task members carry the task
    sister: str | None  # the other model's sister circuit, when one passes
    sister_href: str | None  # its page, when the site has one


def sister_views(rows, source: str, studied, others: dict) -> list[SisterCircuitView]:
    """The rows of circuit ``source`` in other models, for its page (#8561).

    Args:
        rows: The source model's rows (``circuit_sisters.SisterCircuitRow``).
        source: The circuit, as ``<model slug>/<circuit id>``.
        studied: The unit pages that the build writes. A unit links only to one of these.
        others: The circuit ids that have a page, by model slug.

    Returns:
        One view per row of ``source``, in the rows' order.

    >>> sister_views([], "m/C1", set(), {}) is not None
    True
    """
    from openinterpretability.builder.hrefs import circuit_href
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.core.records.circuit_records import CircuitPolicy

    slug = source.split("/")[0]
    policy = CircuitPolicy()
    out = []
    for row in (r for r in rows if r.source == source):
        other = model_slug(row.other)
        mapped = sorted(row.mapped.items(), key=lambda st: _sort_key(st[0]))
        pairs = [SisterPair(s, _page(slug, s, studied), t, _page(other, t, studied))
                 for s, t in mapped]  # fmt: skip
        sister = row.sister_circuit(policy)
        href = circuit_href(other, sister) if sister in others.get(other, ()) else None
        out.append(SisterCircuitView(row, other, pairs, row.task_members.passes(policy),
                                     sister, href))  # fmt: skip
    return out


def _page(slug: str, unit: str, studied) -> str | None:
    """The page of ``unit`` (``L3/N7`` or ``L5/H1``) of model ``slug``, if the build writes it.

    Args:
        slug: The model's slug.
        unit: The unit's label.
        studied: The unit pages that the build writes.

    Returns:
        The page's path from the site's root, or None.

    >>> _page("m", "L5/H1", {"models/m/L5/H1.html"})
    'models/m/L5/H1.html'
    >>> _page("m", "L3/N7", set()) is None
    True
    """
    from openinterpretability.builder.hrefs import head_href, neuron_href

    found = _MEMBER.fullmatch(unit)
    if not found:
        return None
    href = (head_href if found[2] == "H" else neuron_href)(slug, int(found[1]), int(found[3]))
    return href if href in studied else None


def _sort_key(text: str) -> tuple:
    """Sort key for unit labels: layer ascending, heads before neurons, index ascending.

    Args:
        text: A unit label or href containing ``L<layer>/<N|H><index>``.
    """
    found = _MEMBER.search(text)
    return (int(found[1]), found[2] == "N", int(found[3])) if found else (0, True, 0)


def page_ids(data: CircuitData) -> frozenset[str]:
    """The ids of the model's circuits that have a page: the current and the merged ones.

    Args:
        data: The model's circuit data.

    Returns:
        The circuit ids.

    Examples:
        >>> events = [{"id": "C1", "event": "new", "members": ["L0/N1", "L0/N2"]}]
        >>> page_ids(CircuitData(lineage=events))
        frozenset({'C1'})
    """
    from openinterpretability.circuit_ids import load_events

    return frozenset(_kept(data.lineage, load_events(data.lineage)))


def _kept(events: list[dict], current: dict[str, frozenset]) -> dict[str, frozenset]:
    """The current circuits, and those merged into another, which keep their pages.

    A circuit merged into another keeps its last members. A sub-circuit keeps its own
    id, tasks and experiments (``docs/circuits-and-hubs.md``, *Sub-circuits*).

    Args:
        events: Chronological lineage event rows for the model's circuits.
        current: Active circuit memberships keyed by circuit id.
    """
    last = {e["id"]: frozenset(e["members"]) for e in events if "members" in e}
    merged = {s for e in events if e["event"] == "merge" for s in e.get("from", [])}
    return current | {cid: last[cid] for cid in merged - set(current) if cid in last}
