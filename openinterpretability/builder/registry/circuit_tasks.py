"""A registry circuit's experiments, its tasks and their standing, and the files they come from.

:mod:`openinterpretability.builder.registry.circuit_units` builds the circuit's page from them
and exports every name here. Its docstring gives the rule of a task's standing.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.circuit_ids import CIRCUITS_DIR
from openinterpretability.core.records.circuit_records import (
    CIRCUITS_WIKI,
    CircuitRecord,
    null_threshold,
)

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
    r"""Each model's :class:`CircuitData`, keyed by model slug. Missing files give nothing.

    Args:
        wiki_dir: The wiki directory that holds circuit experiment records.
        circuits_dir: The directory with per-model circuit lineage JSONL files.
        hubs_dir: The directory with hub norm JSONL files, or None for ``HUBS_DIR``.
        sisters_path: Path to the ``circuit-sisters`` JSONL file (#8561), or None to skip it.

    Returns:
        The data of each model that has a file.

    Examples:
        >>> tmp_path = getfixture("tmp_path")
        >>> _ = (tmp_path / "m.jsonl").write_text('{"id": "C1", "event": "new"}\n')
        >>> data = load_circuit_data(tmp_path / "records", tmp_path, hubs_dir=tmp_path / "hubs")
        >>> data["m"].lineage
        [{'id': 'C1', 'event': 'new'}]
    """
    import json

    from openinterpretability.crossmodel.circuit_sisters import load_rows
    from openinterpretability.crossmodel.hubs import HUBS_DIR, load_norms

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
        """The record's name: its UTC timestamp.

        Examples:
            >>> ExperimentView(None, "circuits/m/C1/20261105T093000Z.json").id
            '20261105T093000Z'
        """
        return Path(self.source).stem

    @property
    def stale(self) -> bool:
        """True when the circuit's members changed since the experiment ran.

        Examples:
            >>> ExperimentView(None, "e1.json").stale
            False
            >>> ExperimentView(None, "e1.json", joined=["L0/N1"]).stale
            True
        """
        return bool(self.joined or self.left)

    @property
    def independent(self) -> bool:
        """True when the reviewer is not the proposer.

        Examples:
            >>> from types import SimpleNamespace
            >>> def view(id, status, supersedes=None, reviewer="b"):
            ...     hypothesis = SimpleNamespace(submitting_agent_model="a", supersedes=supersedes)
            ...     verdict = SimpleNamespace(status=status, reviewer_agent_model=reviewer)
            ...     record = SimpleNamespace(hypothesis=hypothesis, verdict=verdict)
            ...     return ExperimentView(record, f"{id}.json")
            >>> view("e1", "VERIFIED").independent, view("e1", "VERIFIED", reviewer="a").independent
            (True, False)
        """
        r = self.record
        return r.verdict.reviewer_agent_model != r.hypothesis.submitting_agent_model

    @property
    def null(self) -> float:
        """The necessity that random sets like the members reach, at the policy's quantile.

        Examples:
            >>> from types import SimpleNamespace
            >>> measures = SimpleNamespace(null_necessities=[0.4, 0.1, 0.3, 0.2])
            >>> policy = SimpleNamespace(null_quantile=0.75)
            >>> verdict = SimpleNamespace(measures=measures, policy=policy)
            >>> ExperimentView(SimpleNamespace(verdict=verdict), "e1.json").null
            0.3
        """
        v = self.record.verdict
        return null_threshold(v.measures.null_necessities, v.policy.null_quantile)

    @property
    def specificity(self) -> float | None:
        """The share of negative tasks that the members don't carry.

        Examples:
            >>> from types import SimpleNamespace
            >>> measures = SimpleNamespace(negative_necessities={"plurals": 0.01, "dates": 0.9})
            >>> policy = SimpleNamespace(max_negative_necessity=0.2)
            >>> verdict = SimpleNamespace(measures=measures, policy=policy)
            >>> ExperimentView(SimpleNamespace(verdict=verdict), "e1.json").specificity
            0.5
        """
        v = self.record.verdict
        negatives = list(v.measures.negative_necessities.values())
        passing = sum(abs(n) < v.policy.max_negative_necessity for n in negatives)
        return passing / len(negatives) if negatives else None


def task_standing(experiments: list[ExperimentView]) -> str | None:
    """A task's standing from its experiments (module docstring), or None with none.

    Args:
        experiments: Circuit experiment views for one task hypothesis.

    Returns:
        The status, :data:`CONTESTED` for an even split, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> def view(id, status, supersedes=None, reviewer="b"):
        ...     hypothesis = SimpleNamespace(submitting_agent_model="a", supersedes=supersedes)
        ...     verdict = SimpleNamespace(status=status, reviewer_agent_model=reviewer)
        ...     record = SimpleNamespace(hypothesis=hypothesis, verdict=verdict)
        ...     return ExperimentView(record, f"{id}.json")
        >>> task_standing([view("e1", "VERIFIED"), view("e2", "REJECTED")])
        'CONTESTED'
        >>> task_standing([view("e1", "VERIFIED"), view("e2", "REJECTED", supersedes="e1")])
        'REJECTED'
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

    Returns:
        The label, or ``href`` as it is when it names no unit.

    Examples:
        >>> label("models/m/L3/N7.html")
        'L3/N7'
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

    Examples:
        >>> tasks_of([], frozenset({"L0/N1"}))
        []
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

    Examples:
        >>> from types import SimpleNamespace
        >>> def view(id, status, supersedes=None, reviewer="b"):
        ...     hypothesis = SimpleNamespace(submitting_agent_model="a", supersedes=supersedes)
        ...     verdict = SimpleNamespace(status=status, reviewer_agent_model=reviewer)
        ...     record = SimpleNamespace(hypothesis=hypothesis, verdict=verdict)
        ...     return ExperimentView(record, f"{id}.json")
        >>> newer, older = view("e2", "REJECTED", supersedes="e1"), view("e1", "VERIFIED")
        >>> link_revisions([newer, older])
        >>> newer.supersedes is older, [e.id for e in older.superseded_by]
        (True, ['e2'])
    """
    by_name = {key: v for v in views for key in (v.id, v.source)}
    for view in views:
        named = view.record.hypothesis.supersedes
        older = by_name.get(named)  # no key is None: each is a record's path or name
        if older is not None and older is not view:
            view.supersedes = older
            older.superseded_by.append(view)
