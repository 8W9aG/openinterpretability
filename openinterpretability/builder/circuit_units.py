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

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from openinterpretability.circuit_ids import CIRCUITS_DIR, jaccard
from openinterpretability.core.circuit_records import CIRCUITS_WIKI, CircuitRecord, null_threshold

CONTESTED = "CONTESTED"  # an even split between statuses
_MEMBER = re.compile(r"L(\d+)/([NH])(\d+)")


@dataclass
class CircuitData:
    """What the build reads for one model's registry circuits and hubs."""

    lineage: list[dict] = field(default_factory=list)  # data/circuits/<model>.jsonl
    records: list[tuple[str, CircuitRecord]] = field(default_factory=list)  # (source, record)
    norms: dict = field(default_factory=dict)  # hubs.load_norms
    sisters: list = field(default_factory=list)  # circuit_sisters.SisterCircuitRow, by source


def load_circuit_data(
    wiki_dir: Path, circuits_dir: Path = CIRCUITS_DIR, hubs_dir=None, sisters_path=None
) -> dict:
    """Each model's :class:`CircuitData`, keyed by model slug. Missing files give nothing.

    Args:
        wiki_dir: The wiki directory that holds circuit experiment records.
        circuits_dir: The directory with per-model circuit lineage JSONL files.
        hubs_dir: The directory with hub norm JSONL files, or None for ``HUBS_DIR``.
        sisters_path: Path to the ``circuit-sisters`` JSONL file (#8561), or None to skip it.
    """
    import json

    from openinterpretability.circuit_sisters import load_rows
    from openinterpretability.hubs import HUBS_DIR, load_norms

    out: dict[str, CircuitData] = {}
    for path in sorted(Path(circuits_dir).glob("*.jsonl")):
        lines = path.read_bytes().splitlines()  # json reads UTF-8 bytes
        out.setdefault(path.stem, CircuitData()).lineage = [json.loads(x) for x in lines if x]
    for path in sorted((Path(wiki_dir) / CIRCUITS_WIKI).glob("*/*/*.json")):
        record = CircuitRecord.model_validate_json(path.read_bytes())
        source = path.relative_to(Path(wiki_dir).parent).as_posix()
        out.setdefault(path.parts[-3], CircuitData()).records.append((source, record))
    for path in sorted(Path(hubs_dir or HUBS_DIR).glob("*.jsonl")):
        out.setdefault(path.stem, CircuitData()).norms = load_norms(path)
    for row in load_rows(sisters_path):
        out.setdefault(row.source.split("/")[0], CircuitData()).sisters.append(row)
    return out


@dataclass
class ExperimentView:
    """One circuit experiment, and how it stands against the circuit's members now."""

    record: CircuitRecord
    source: str  # the record's path in the repository
    joined: list[str] = field(default_factory=list)  # members since it ran
    left: list[str] = field(default_factory=list)
    href: str = ""  # its page (hrefs.circuit_experiment_href), set with the circuit's slug
    superseded_by: list[ExperimentView] = field(default_factory=list)  # later revisions
    supersedes: ExperimentView | None = None  # the record it revises, when on this site

    @property
    def id(self) -> str:
        """The record's name: its UTC timestamp."""
        return Path(self.source).stem

    @property
    def stale(self) -> bool:
        """True when the circuit's members changed since the experiment ran."""
        return bool(self.joined or self.left)

    @property
    def independent(self) -> bool:
        """True when the reviewer is not the proposer."""
        r = self.record
        return r.verdict.reviewer_agent_model != r.hypothesis.submitting_agent_model

    @property
    def null(self) -> float:
        """The necessity that random sets like the members reach, at the policy's quantile."""
        v = self.record.verdict
        return null_threshold(v.measures.null_necessities, v.policy.null_quantile)

    @property
    def specificity(self) -> float | None:
        """The share of negative tasks that the members don't carry."""
        v = self.record.verdict
        negatives = list(v.measures.negative_necessities.values())
        passing = sum(abs(n) < v.policy.max_negative_necessity for n in negatives)
        return passing / len(negatives) if negatives else None


def task_standing(experiments: list[ExperimentView]) -> str | None:
    """A task's standing from its experiments (module docstring), or None with none.

    Args:
        experiments: Circuit experiment views for one task hypothesis.
    """
    replaced = {e.record.hypothesis.supersedes for e in experiments} - {None}
    live = [e for e in experiments if e.id not in replaced and e.source not in replaced]
    counted = [e for e in live if e.independent] or live
    tally = Counter(e.record.verdict.status for e in counted).most_common()
    if not tally:
        return None
    if len(tally) > 1 and tally[0][1] == tally[1][1]:
        return CONTESTED
    return tally[0][0]


@dataclass
class TaskView:
    """One task hypothesis of a circuit, with its standing and experiments, newest first."""

    name: str
    description: str
    standing: str | None
    experiments: list[ExperimentView]


def label(href: str) -> str:
    """A member's label from its page or its name: ``L3/N7`` or ``L5/H1``.

    Args:
        href: A unit page href or identifier string to extract the label from.
    """
    found = _MEMBER.search(href)
    return f"L{found[1]}/{found[2]}{found[3]}" if found else href


def tasks_of(records, members: frozenset[str], page=None) -> list[TaskView]:
    """The circuit's tasks, each with its experiments against the ``members`` now.

    Args:
        records: ``(source, record)`` pairs of the circuit's experiments.
        members: The circuit's members now.
        page: Gives an experiment's page from its record's name, or None for no pages.

    Returns:
        The tasks, each with its experiments, newest first.
    """
    by_task: dict[str, list[ExperimentView]] = {}
    for source, record in sorted(records, key=lambda sr: sr[1].verdict.timestamp, reverse=True):
        then = frozenset(record.hypothesis.cluster_members)
        joined = sorted(label(m) for m in members - then) if then else []
        left = sorted(label(m) for m in then - members)
        view = ExperimentView(record, source, joined, left)
        view.href = page(view.id) if page else ""
        by_task.setdefault(record.hypothesis.task.name, []).append(view)
    link_revisions([e for views in by_task.values() for e in views])
    out = []
    for name, views in by_task.items():
        description = views[0].record.hypothesis.task.description
        out.append(TaskView(name, description, task_standing(views), views))
    return out


def link_revisions(views: list[ExperimentView]) -> None:
    """Link each experiment to the one it supersedes, and to those that supersede it.

    A record names the one it revises by its name or by its path (``task_standing``).

    Args:
        views: The circuit's experiments. Each is changed in place.
    """
    by_name = {key: v for v in views for key in (v.id, v.source)}
    for view in views:
        named = view.record.hypothesis.supersedes
        older = by_name.get(named)  # no key is None: each is a record's path or name
        if older is not None and older is not view:
            view.supersedes = older
            older.superseded_by.append(view)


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
    wiring: object | None  # builder.circuits.Circuit of the edges between members
    pages: frozenset[str]  # the ids of the circuits that have a page; a gone circuit has none
    sisters: list[SisterCircuitView] = field(default_factory=list)  # its task in other models

    @property
    def layers(self) -> tuple[int, int] | None:
        """The first and last layer of the members."""
        found = [int(m[1]) for m in (_MEMBER.search(x.label) for x in self.members) if m]
        return (min(found), max(found)) if found else None

    @property
    def stale(self) -> int:
        """How many of its experiments ran on members that have changed since."""
        return sum(e.stale for t in self.tasks for e in t.experiments)


def _member(href: str, units: dict) -> MemberView:
    """Build a :class:`MemberView` with its page link and status when studied.

    Args:
        href: The unit's page href from the circuit membership list.
        units: Studied unit nodes keyed by page href.
    """
    from openinterpretability.builder.charts import best_status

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
    """
    from labinacan.site.pii import scrub

    from openinterpretability.builder.circuits import _layout
    from openinterpretability.builder.hrefs import circuit_experiment_href, circuit_href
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
    from openinterpretability.core.circuit_records import CircuitPolicy
    from openinterpretability.core.identifiers import model_slug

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
