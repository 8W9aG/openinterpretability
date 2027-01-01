"""Sister circuits across models (`open-interpretability circuit-sisters`, #4440).

A circuit experiment's task is a set of prompt pairs (:mod:`.core.circuit_records`). The
pairs are text, so they can run on another model. This module runs the task of each
circuit experiment on each other model, and asks which of that model's units carry it:

* **The task members.** Every neuron and head of the other model is ranked by attribution
  patching on the task. The top units, as many as the source circuit has, are the task
  members. Their necessity is compared with random sets like them.
* **The sister-mapped members.** A source member maps to its pole or head sister in the
  other model, if it has one. The sister rows are in ``docs/analyses``.
* **The registry's circuits.** Each current circuit of the other model
  (``data/circuits``) is measured on the task. The *sister circuit* is the one with the
  highest necessity that passes the floor of :class:`.CircuitPolicy` and beats its null.

The other model's tokenizer can cut a pair's two prompts into different counts, or cut
two pairs into different lengths. A pair whose prompts differ in length, or whose two
targets begin with one token, is dropped. The rest are grouped by length, and each
measure is the mean over all pairs, taken before the ratio (:class:`Groups`).

Rows go to ``docs/analyses/sister-circuits.jsonl``, one per experiment and other model.
They are observational evidence: reported, not gated.
"""

from __future__ import annotations

import gc
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.records.circuit_records import (
    CIRCUITS_WIKI,
    CircuitPolicy,
    CircuitRecord,
    PromptPair,
    null_threshold,
)
from openinterpretability.core.strict import StrictModel

DEFAULT_PATH = Path("docs/analyses/sister-circuits.jsonl")


class UnitSet(StrictModel):
    """A set of the other model's units, measured on the source circuit's task.

    ``null`` is the :data:`CircuitPolicy.null_quantile` of the necessity of random sets
    with the same layers and kinds. ``overlap`` counts the members that are also task
    members.
    """

    members: list[str]
    necessity: float
    faithfulness: float
    null: float
    overlap: int

    def passes(self, policy: CircuitPolicy) -> bool:
        """Whether the set carries the task: necessity over the floor and over the null.

        Args:
            policy: The gates' values.

        Returns:
            True when it passes both gates.

        >>> UnitSet(members=[], necessity=0.5, faithfulness=0, null=0.1, overlap=0).passes(
        ...     CircuitPolicy())
        True
        """
        return self.necessity >= policy.min_necessity and self.necessity > self.null


class SisterCircuitRow(StrictModel):
    """One circuit experiment's task, run on one other model.

    ``clean_metric`` is the other model's mean logit difference on the clean prompts, and
    ``positive_share`` the share of pairs where it is above 0. ``mapped`` names, for each
    source member with a sister there, its sister.
    """

    source: str  # <model slug>/<circuit id>
    experiment: str  # the record's file name, without .json
    status: str  # the source experiment's verdict
    task: str
    other: str
    other_revision: str | None
    pairs: int
    pairs_kept: int
    clean_metric: float
    positive_share: float
    task_members: UnitSet
    mapped: dict[str, str]
    sister_mapped: UnitSet | None
    circuits: dict[str, UnitSet]

    def sister_circuit(self, policy: CircuitPolicy | None = None) -> str | None:
        """The other model's circuit with the highest necessity that passes, or None.

        Args:
            policy: The gates' values. Default: :class:`CircuitPolicy`'s.

        Returns:
            The circuit's id.

        >>> SisterCircuitRow.model_construct(circuits={}).sister_circuit() is None
        True
        """
        policy = policy or CircuitPolicy()
        passing = [(s.necessity, c) for c, s in self.circuits.items() if s.passes(policy)]
        return max(passing)[1] if passing else None


def load_rows(path: Path | None = DEFAULT_PATH) -> list[SisterCircuitRow]:
    """The rows in ``path``, or none if it doesn't exist.

    Args:
        path: The JSONL of rows.

    Returns:
        Every row, in the file's order.

    >>> load_rows(getfixture("tmp_path") / "missing.jsonl")
    []
    """
    if path is None or not Path(path).exists():
        return []
    lines = Path(path).read_text().splitlines()
    return [SisterCircuitRow.model_validate_json(line) for line in lines if line.strip()]


def latest_records(wiki_dir: Path) -> list[tuple[str, CircuitRecord]]:
    """``(experiment, record)`` for the newest experiment of each circuit in ``wiki_dir``.

    Records live at ``wiki/circuits/<model slug>/<circuit id>/<experiment>.json``, and an
    experiment's name is its UTC time, so the newest sorts last.

    Args:
        wiki_dir: The registry.

    Returns:
        One pair per circuit, by model and circuit.

    >>> latest_records(getfixture("tmp_path"))
    []
    """
    newest: dict[Path, Path] = {}
    for path in sorted((Path(wiki_dir) / CIRCUITS_WIKI).glob("*/*/*.json")):
        newest[path.parent] = path
    return [(p.stem, CircuitRecord.model_validate_json(p.read_bytes()))
            for _, p in sorted(newest.items())]  # fmt: skip


def fit_pairs(tokenizer, pairs: Sequence[PromptPair]) -> dict[int, list[PromptPair]]:
    """The pairs that the tokenizer keeps, by token count.

    A pair is kept when its two prompts have one token count, and its two targets begin
    with different tokens.

    Args:
        tokenizer: The other model's tokenizer.
        pairs: The task's pairs.

    Returns:
        The kept pairs, by token count, shortest first.

    >>> from types import SimpleNamespace as NS
    >>> p = PromptPair(clean="ab", corrupted="cd", good="e", bad="f")
    >>> list(fit_pairs(NS(encode=list), [p]))
    [2]
    """
    out: dict[int, list[PromptPair]] = {}
    for p in pairs:
        clean, corrupted = tokenizer.encode(p.clean), tokenizer.encode(p.corrupted)
        if len(clean) != len(corrupted):
            continue
        if tokenizer.encode(p.good)[:1] == tokenizer.encode(p.bad)[:1]:
            continue
        out.setdefault(len(clean), []).append(p)
    return dict(sorted(out.items()))


@dataclass
class Groups:
    """A task cut into parts of one token length, each with its pair count and means."""

    tasks: list
    sizes: list[int]
    means: list

    @classmethod
    def of(cls, runner, fitted: dict[int, list[PromptPair]]) -> Groups:
        """The groups of :func:`fit_pairs`, as tasks for ``runner``.

        Args:
            runner: The model.
            fitted: The pairs by token count (:func:`fit_pairs`).

        Returns:
            The groups, with each group's means taken.
        """
        from openinterpretability.circuit_review import pair_task
        from openinterpretability.harness.patching import circuit_measures as cm

        tasks = [pair_task(runner, group) for group in fitted.values()]
        return cls(tasks, [len(g) for g in fitted.values()],
                   [cm.task_means(runner, t) for t in tasks])  # fmt: skip

    def ablated(self, runner, members=(), keep: bool = False) -> float:
        """:func:`.circuit_measures.ablated` over every pair: each group by its size.

        Args:
            runner: The model.
            members: The members to ablate, or with ``keep`` the members to keep.
            keep: Ablate every unit but ``members``.

        Returns:
            The mean metric over every pair.
        """
        from openinterpretability.harness.patching import circuit_measures as cm

        total = sum(
            n * cm.ablated(runner, task, means, members, keep)
            for task, n, means in zip(self.tasks, self.sizes, self.means, strict=True)
        )
        return total / sum(self.sizes)

    def clean_metrics(self, runner) -> list[float]:
        """The metric of each clean prompt, with nothing ablated.

        Args:
            runner: The model.

        Returns:
            One metric per pair, group by group.
        """
        import torch

        from openinterpretability.harness.patching.circuit_measures import _encode

        out: list[float] = []
        with torch.no_grad():
            for task in self.tasks:
                out += task.metric(runner.forward(_encode(runner, task.clean))).tolist()
        return out

    def attribution(self, runner) -> dict:
        """Each unit's attribution score, summed over the groups.

        Args:
            runner: The model.

        Returns:
            ``{member: score}`` for every neuron and head.
        """
        from openinterpretability.harness.patching import circuit_measures as cm

        total: Counter = Counter()
        for task in self.tasks:
            for unit, score in cm.attribution(runner, task).items():
                total[unit] += score
        return dict(total)


def unit_set(runner, groups: Groups, members, task_members, null_sets: int, seed: int) -> UnitSet:
    """Measure ``members`` on ``groups``, with their null and their overlap.

    Args:
        runner: The other model.
        groups: The task, in groups (:class:`Groups`).
        members: The units to measure (:class:`.circuit_measures.Member`).
        task_members: The task members, for the overlap.
        null_sets: How many random sets give the null.
        seed: The random sets' seed.

    Returns:
        The :class:`UnitSet`.
    """
    from openinterpretability.harness.patching import circuit_measures as cm

    def ablate(chosen=(), keep=False):
        """The mean metric over every pair with ``chosen`` ablated.

        Args:
            chosen: The members to ablate, or with ``keep`` the members to keep.
            keep: Ablate every unit but ``chosen``.
        """
        return groups.ablated(runner, chosen, keep)

    found = cm.ratios(ablate, members)
    empty, span = found["empty"], found["full"] - found["empty"]
    rng = random.Random(seed)
    nulls = [1 - (ablate(cm.random_like(runner, members, rng)) - empty) / span
             for _ in range(null_sets)]  # fmt: skip
    return UnitSet(
        members=[str(m) for m in members],
        necessity=round(found["necessity"], 4),
        faithfulness=round(found["faithfulness"], 4),
        null=round(null_threshold(nulls, CircuitPolicy().null_quantile), 4),
        overlap=len(set(members) & set(task_members)),
    )


def sister_map(source: str, members: Sequence[str], other: str, neuron_rows: dict,
               head_rows: Sequence) -> dict[str, str]:  # fmt: skip
    """``{source member: its sister in other}`` for each member that has a sister there.

    A neuron maps through either of its poles' rows. When both poles have a sister, the
    positive pole's wins.

    Args:
        source: The source model's slug.
        members: The source circuit's members, such as ``L4/N2999`` or ``L7/H2``.
        other: The other model's name.
        neuron_rows: Pole sister rows by slug (:func:`.sisters.load_rows`).
        head_rows: Head sister rows (:func:`.head_sisters.load_rows`).

    Returns:
        The mapped members, as ``L<layer>/N<index>`` or ``L<layer>/H<index>``.

    >>> sister_map("src", ["L0/N1", "L1/H0"], "other", {}, [])
    {}
    """
    heads = {r.slug: r for r in head_rows if r.other == other}
    out: dict[str, str] = {}
    for member in members:
        if "/H" in member:
            row = heads.get(f"{source}/{member}")
            match = row.sister if row else None
            if match:
                out[member] = f"L{match.layer}/H{match.head_idx}"
            continue
        for pole in ("negative", "positive"):  # the positive pole is written last, so it wins
            for row in neuron_rows.get(f"{source}/{member}-{pole}", ()):
                if row.other == other and row.sister:
                    out[member] = f"L{row.sister.layer}/N{row.sister.neuron_idx}"
    return out


def registry_circuits(other: str, circuits_dir: Path) -> dict[str, list]:
    """The other model's current circuits, as :class:`.circuit_measures.Member` lists.

    Args:
        other: The other model's name.
        circuits_dir: Where each model's circuits are (``data/circuits``).

    Returns:
        ``{circuit id: its members}``, by id. A unit page that is not a neuron or a head is
        left out.

    >>> registry_circuits("m/x", getfixture("tmp_path"))
    {}
    """
    from openinterpretability import circuit_ids
    from openinterpretability.harness.patching import circuit_measures as cm

    current, _ = circuit_ids.load(circuit_ids.path_for(model_slug(other), circuits_dir))
    return {c: sorted(cm.Member.parse(u) for u in units if cm.MEMBER.search(u))
            for c, units in sorted(current.items())}  # fmt: skip


def sister_row(runner, experiment: str, record: CircuitRecord, other: str, *,
               mapped: dict[str, str], circuits: dict[str, list], null_sets: int,
               revision: str | None, seed: int = 0) -> SisterCircuitRow:  # fmt: skip
    """Run one circuit experiment's task on the other model, and measure its unit sets.

    Args:
        runner: The other model.
        experiment: The source record's name.
        record: The source circuit experiment.
        other: The other model's name.
        mapped: The source members' sisters (:func:`sister_map`).
        circuits: The other model's circuits (:func:`registry_circuits`).
        null_sets: Random sets for each null.
        revision: The other model's revision, for the row.
        seed: The seed of the random sets.

    Returns:
        The row.

    Raises:
        ValueError: The other model's tokenizer keeps none of the pairs.
    """
    from openinterpretability.harness.patching import circuit_measures as cm

    h = record.hypothesis
    fitted = fit_pairs(runner.tokenizer, h.task.pairs)
    if not fitted:
        raise ValueError(f"{other} keeps none of the pairs of {h.task.name}")
    groups = Groups.of(runner, fitted)
    metrics = groups.clean_metrics(runner)
    task_members = cm.grow([], groups.attribution(runner), len(h.members))

    def measured(members) -> UnitSet:
        """:func:`unit_set` of ``members`` on this task.

        Args:
            members: The units to measure.
        """
        return unit_set(runner, groups, members, task_members, null_sets, seed)

    sister_members = sorted({cm.Member.parse(m) for m in mapped.values()})
    return SisterCircuitRow(
        source=f"{model_slug(h.model_name)}/{h.circuit_id}", experiment=experiment,
        status=record.verdict.status, task=h.task.name, other=other, other_revision=revision,
        pairs=len(h.task.pairs), pairs_kept=len(metrics),
        clean_metric=round(sum(metrics) / len(metrics), 4),
        positive_share=round(sum(m > 0 for m in metrics) / len(metrics), 4),
        task_members=measured(task_members), mapped=mapped,
        sister_mapped=measured(sister_members) if sister_members else None,
        circuits={c: measured(members) for c, members in circuits.items() if members},
    )  # fmt: skip


def circuit_sisters(records: Sequence[tuple[str, CircuitRecord]], load_runner: Callable,
                    out: Path, others: Sequence[str], *, neuron_rows: dict,
                    head_rows: Sequence, circuits_dir: Path, null_sets: int = 64,
                    echo: Callable[[str], None] = print) -> int:  # fmt: skip
    """Append a row to ``out`` for each circuit experiment and other model without one.

    Each other model is loaded once, at the revision that its sister rows name most often.

    Args:
        records: ``(experiment, record)`` pairs (:func:`latest_records`).
        load_runner: Loads a model: ``load_runner(name, revision)``.
        out: The JSONL of rows. A pair with a row there is skipped, so a rerun resumes.
        others: The models to run the tasks on. A record never runs on its own model.
        neuron_rows: Pole sister rows (:func:`.sisters.load_rows`).
        head_rows: Head sister rows (:func:`.head_sisters.load_rows`).
        circuits_dir: Where each model's circuits are (``data/circuits``).
        null_sets: Random sets for each null.
        echo: Where progress goes.

    Returns:
        How many rows it wrote.
    """
    from openinterpretability.head_sisters import pinned

    done = {(r.source, r.experiment, r.other) for r in load_rows(out)}
    wrote = 0
    for other in others:
        todo = [(e, r) for e, r in records if r.hypothesis.model_name != other
                and (f"{model_slug(r.hypothesis.model_name)}/{r.hypothesis.circuit_id}",
                     e, other) not in done]  # fmt: skip
        if not todo:
            continue
        revisions = Counter(row.other_revision for rows in neuron_rows.values() for row in rows
                            if row.other == other)  # fmt: skip
        revisions.update(row.other_revision for row in head_rows if row.other == other)
        revision = pinned(revisions)
        runner = load_runner(other, revision)
        circuits = registry_circuits(other, circuits_dir)
        for experiment, record in todo:
            h = record.hypothesis
            echo(f"{h.model_name} {h.circuit_id} ({h.task.name}) on {other}")
            mapped = sister_map(model_slug(h.model_name), h.members, other, neuron_rows,
                                head_rows)  # fmt: skip
            row = sister_row(runner, experiment, record, other, mapped=mapped,
                             circuits=circuits, null_sets=null_sets, revision=revision)  # fmt: skip
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a") as f:
                f.write(row.model_dump_json() + "\n")
            wrote += 1
        del runner
        gc.collect()
    return wrote
