"""What the planner knows of each studied unit: its latest counted record and its history.

:func:`load_states` reads the archive with the errata of each record applied
(:mod:`openinterpretability.core.errata`, issue #3271). So the planner sees the standings of the
site.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.schemas import AuditRecord

# A unit is exhausted when its last EXHAUST_AFTER experiments are all not VERIFIED. Then the
# planner draws no new hypothesis on it (#8947). The value comes from 2,128 records since
# 2026-11-20. Attempt 2 on a unit was VERIFIED in 33% of cases. Attempt 4 was VERIFIED in
# 18%, and attempt 5 or later in 16%.
EXHAUST_AFTER = 3


def exhaustion(statuses: Sequence[str]) -> str | None:
    """Why a unit with these verdicts is exhausted, or None when it is not.

    Args:
        statuses: The verdict status of each counted experiment on the unit, oldest first.

    Returns:
        The reason. None when the unit has fewer than ``EXHAUST_AFTER`` experiments, or when
        one of the last ``EXHAUST_AFTER`` is VERIFIED.

    >>> exhaustion(["VERIFIED", "REJECTED", "NEEDS_REVISION", "REJECTED"])[:9]
    'exhausted'
    >>> exhaustion(["REJECTED", "VERIFIED", "REJECTED"]), exhaustion(["REJECTED"] * 2)
    (None, None)
    """
    last = list(statuses)[-EXHAUST_AFTER:]
    if len(last) < EXHAUST_AFTER or "VERIFIED" in last:
        return None
    return f"exhausted: its last {EXHAUST_AFTER} experiments were not VERIFIED (#8947)"


@dataclass
class NeuronState:
    """What the registry holds on one unit: its latest record and how much it has been studied."""

    slug: str
    record: AuditRecord
    record_path: Path
    experiments: int = 0
    reviewers: set[str] = field(default_factory=set)
    independent_reviews: int = 0  # experiments reviewed by a model other than the proposer's
    last: datetime | None = None
    contested: bool = False  # its standing is CONTESTED (#3212, #4654)
    # A newer hypothesis failed after an earlier VERIFIED one, so a new hypothesis settles
    # it, not one more review (#4654).
    contested_hypothesis: bool = False
    # The standing (``builder.registry.standing``): its status and the record it rests on. These can
    # differ from ``record``, the newest: a newer NEEDS_REVISION leaves a VERIFIED
    # hypothesis standing (#4900). ``explain`` reads these, the follow-ups read ``record``.
    status: str = ""
    standing_record: AuditRecord | None = None
    # Each counted experiment's verdict and balanced accuracy, oldest first: the history
    # that ``verify_odds`` estimates the next attempt's chance from (#7393).
    history: list[tuple[str, float | None]] = field(default_factory=list)

    @property
    def standing(self) -> tuple[str, AuditRecord]:
        """The standing's status and record, or the newest record's when none is derived.

        Examples:
            >>> from types import SimpleNamespace
            >>> rec = SimpleNamespace(verdict=SimpleNamespace(status="VERIFIED"))
            >>> NeuronState("toy--m/L0/N1-positive", rec, Path("a.json")).standing[0]
            'VERIFIED'
        """
        return (self.status or self.record.verdict.status), (self.standing_record or self.record)

    @property
    def exhausted(self) -> str | None:
        """Why the unit is exhausted (:func:`exhaustion` of its history), or None.

        Examples:
            >>> from types import SimpleNamespace
            >>> rec = SimpleNamespace()
            >>> st = NeuronState("s", rec, Path("a.json"), history=[("REJECTED", 0.5)] * 3)
            >>> st.exhausted.startswith("exhausted")
            True
        """
        return exhaustion([status for status, _ in self.history])


@dataclass
class _Read:
    """One wiki directory's parsed records, and the states that the last read built."""

    records: dict = field(default_factory=dict)  # path → (file stamp, slim record)
    key: tuple | None = None  # the record and errata stamps that ``states`` was built from
    claims: dict = field(default_factory=dict)  # (path, file stamp) → its record's claim
    archive: object = None  # the SlimArchive of the errata below (#7537)
    errata: object = None  # the errata file's stamp that ``records`` were slimmed under
    states: dict[str, NeuronState] = field(default_factory=dict)


# One per wiki directory, for the life of the process (#7391). A run of ``explain --run``
# reads the registry twice before each draw, and the parse of every record took minutes.
_READS: dict[Path, _Read] = {}
_MODEL_READS: dict[tuple[Path, str], _Read] = {}


def forget_reads(wiki_dir: Path) -> None:
    """Drop the reads of ``wiki_dir`` that :func:`load_states` keeps, to free their memory.

    Use it for a registry that is read once, such as a copy at an old commit (#13678).

    Args:
        wiki_dir: Registry directory whose reads to drop.

    Examples:
        >>> forget_reads(getfixture("tmp_path"))
    """
    resolved = Path(wiki_dir).resolve()
    _READS.pop(resolved, None)
    for key in [k for k in _MODEL_READS if k[0] == resolved]:
        del _MODEL_READS[key]


def load_states(wiki_dir: Path, model: str | None = None) -> dict[str, NeuronState]:
    """One state per neuron pole, derived from all of its archived experiments.

    Each record has the edits of its errata applied (:mod:`openinterpretability.core.errata`).
    Follow-ups are planned from the most recent experiment that counts toward the status.
    An experiment that an erratum sets aside doesn't count. The exception is a pole whose
    experiments are all set aside, as in the standing rule. The count, reviewers and recency
    cover every experiment on the neuron.

    A read parses only the records that are new or changed since the last read of the same
    directory. When no record file and no errata file changed, it returns the states that
    the last read built. Callers must not change them (#7391).

    Each record is held slim, as the site build holds it (``builder.archive.slim.SlimArchive``).
    In full, the records of 4,619 experiments took 6.8 GB, and the draw was killed (#7537).
    No state's reader uses the evidence that a slim record lacks. When ``model`` is given,
    only that model's experiment directory is read (#7005).

    Args:
        wiki_dir: Registry directory that holds archived experiment records and errata.
        model: Optional model identifier to restrict loading to one model directory.

    Returns:
        Mapping from unit slug to its derived :class:`NeuronState`.

    Examples:
        >>> load_states(getfixture("tmp_path"))
        {}
    """
    from openinterpretability.builder.archive.slim import SlimArchive
    from openinterpretability.builder.archive.wiki import (
        file_stamp,
        load_archive_paths,  # Jinja: keep the CLI start light
    )
    from openinterpretability.core.errata import errata_path, load_errata

    resolved = Path(wiki_dir).resolve()
    read = (
        _READS.setdefault(resolved, _Read())
        if model is None
        else _MODEL_READS.setdefault((resolved, model), _Read())
    )
    errata = file_stamp(errata_path(wiki_dir))
    if read.archive is None or read.errata != errata:  # the errata decide which stay full
        read.records.clear()
        read.archive, read.errata = SlimArchive(load_errata(wiki_dir)), errata
    extra = {"model": model} if model is not None else {}
    pairs = load_archive_paths(
        Path(wiki_dir), skip_missing=True, keep=read.archive, cache=read.records, **extra
    )
    key = (tuple((p, read.records[p][0]) for p, _ in pairs), errata)
    if key != read.key:
        from openinterpretability.builder.registry.tree import claim_of

        # A claim is kept by its file's path and stamp, never by id(). A record parsed again
        # can take the id() of the object that it replaced, and so its stale claim (#7519).
        # A slim record's claim is its full submission's. The archive hashed it as it loaded
        # the record in this read. Only a new record that stayed full is hashed here.
        stamped = {(p, read.records[p][0]): record for p, record in pairs}
        fresh = read.archive.claims  # by id() of the records that this read loaded
        read.claims = {k: read.claims.get(k) or fresh.get(id(r)) or claim_of(r)
                       for k, r in stamped.items()}  # fmt: skip
        by_id = {id(r): read.claims[k] for k, r in stamped.items()}  # for this call only
        read.archive.claims.clear()
        read.archive.paths.clear()
        read.key, read.states = key, states_of(pairs, read.archive.errata, by_id)
    return read.states


def studied(states: dict, wiki_dir: Path) -> set[str]:
    """The slugs of the units with an experiment, and of every unit that a scan stopped on.

    A follow-up such as ``opposite_pole`` is offered only for a unit outside this set. A
    stopped unit has no experiment, so ``states`` alone would offer it again (#7454).

    Args:
        states: The registry's states, by slug (:func:`load_states`).
        wiki_dir: The registry, whose stop and draw records count too (``planner.stopped``).

    Returns:
        The slugs.

    Examples:
        >>> sorted(studied({"toy--m/L0/N1-positive": object()}, getfixture("tmp_path")))
        ['toy--m/L0/N1-positive']
    """
    from openinterpretability.core.analysis.draws import load_draws, load_stops

    stops = (*load_draws(Path(wiki_dir)), *load_stops(Path(wiki_dir)))
    return set(states) | {stop.identifier.slug for stop in stops}


def states_of(pairs, errata, claims=None, facts=None) -> dict[str, NeuronState]:
    """The states of :func:`load_states`, from records that are already loaded.

    ``pairs`` are ``(path, record)`` tuples, oldest first, as ``load_archive_paths`` returns
    them. The site build uses this function, so that it does not load the archive again. A
    second copy of every record made the deploy runner run out of memory. ``claims`` gives
    each record's claim by ``id()``, when the caller knows them (``build_tree``). A slim
    record of a site build holds no probe results. ``facts`` then gives, by ``id()``, what
    they gave as the record loaded (``builder/registry/probe_facts.py``).

    Args:
        pairs: Sequence of ``(path, record)`` tuples ordered from oldest to newest.
        errata: Loaded errata mapping applied to each archived record.
        claims: Optional mapping from ``id(record)`` to its precomputed claim key.
        facts: Optional mapping from ``id(record)`` to its ``ProbeFacts``.

    Returns:
        Mapping from unit slug to its derived :class:`NeuronState`.

    Examples:
        >>> states_of([], {})
        {}
    """
    from openinterpretability.core.errata import corrected

    states: dict[str, NeuronState] = {}
    records = []
    counted: set[str] = set()  # poles with an experiment that isn't set aside
    for path, raw in pairs:
        record, aside = corrected(raw, errata)
        records.append(raw)
        slug = record.submission.identifier.slug
        # A unit's first record always passes the test below, so the record and path given
        # here are always set again. A mutant of them changes nothing that a caller can see.
        first = NeuronState(slug, record, path)  # pragma: no mutate, equivalent: see above
        state = states.setdefault(slug, first)
        if not aside or slug not in counted:
            state.record, state.record_path = record, path
        if not aside:
            counted.add(slug)
            metrics = record.verdict.metrics
            state.history.append((record.verdict.status, metrics and metrics.balanced_accuracy))
        state.experiments += 1
        state.reviewers.add(canonical_agent(record.verdict.reviewer_agent_model))
        state.independent_reviews += not record.self_reviewed
        state.last = record.verdict.timestamp
    for slug, standing in standings(records, errata, claims, facts).items():
        # Every standing's lead is a record that the loop above already added, so this always
        # holds. It guards against a change to how standings are built.
        if slug in states:  # pragma: no branch
            state = states[slug]
            state.status, state.standing_record = standing.status, standing.lead.record
            state.contested = standing.contested
            state.contested_hypothesis = standing.contested_by_hypothesis
    return states


def standings(records, errata, claims=None, facts=None) -> dict:
    """Map the slug of each native pole and head to its standing (``builder.registry.standing``).

    ``claims`` gives each record's claim by ``id()``, when the caller knows them. ``facts``
    is as in :func:`states_of`.

    Args:
        records: Archived audit records from which to build standings.
        errata: Loaded errata mapping applied when building the experiment tree.
        claims: Optional mapping from ``id(record)`` to its precomputed claim key.
        facts: Optional mapping from ``id(record)`` to its ``ProbeFacts``.

    Returns:
        Mapping from native unit slug to its derived standing object.

    Examples:
        >>> standings([], {})
        {}
    """
    from openinterpretability.builder.registry.standing import native_standings
    from openinterpretability.builder.registry.tree import build_tree

    return {
        standing.lead.record.submission.identifier.slug: standing
        for _, _, standing in native_standings(
            build_tree(records, errata, claims=claims, facts=facts)
        )
    }


def stopped(wiki_dir: Path) -> list:
    """Every unit that a scan stopped on (dead or default-on), chosen or drawn at random.

    Such a unit has no experiment, but it counts as studied.

    Args:
        wiki_dir: The registry.

    Returns:
        The identifiers of the stopped units.

    Examples:
        >>> stopped(getfixture("tmp_path"))
        []
    """
    from openinterpretability.core.analysis.draws import load_draws, load_stops

    wiki_dir = Path(wiki_dir)
    return [d.identifier for d in (*load_draws(wiki_dir), *load_stops(wiki_dir))]


def dead(wiki_dir: Path) -> list:
    """Every neuron pole that a scan found dead and the weights proved dead.

    The proof does not depend on how the unit was selected. So this reads the stops of
    chosen units (:func:`load_stops`) as well as random draws. Random-selection
    statistics still read the draws only.

    Args:
        wiki_dir: The registry.

    Returns:
        The identifiers of the dead poles.

    Examples:
        >>> dead(getfixture("tmp_path"))
        []
    """
    from openinterpretability.core.analysis.draws import load_draws, load_stops

    wiki_dir = Path(wiki_dir)
    return [d.identifier for d in (*load_draws(wiki_dir), *load_stops(wiki_dir)) if d.proven_dead]
