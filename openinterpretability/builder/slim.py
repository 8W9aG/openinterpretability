"""Hold each experiment's record slim during a site build, and load it in full on demand.

A loaded record averages about 1 MB (issue #4652). Most of it is evidence that only its
unit's pages and the Parquet export read:

- the top examples, with each token's activation;
- the other pole's top examples;
- the confound profile;
- the held-out windows that the explanation was scored on.

The ``SlimArchive`` class empties those fields as each record loads. It keeps the record's
file and claim. Then ``hand_over`` gives each experiment its file. While a block runs,
``full_records`` gives some experiments their full records, then puts the slim ones back. A
full record is made in the same steps as the build made it. It is read from the file, and
its errata's edits are applied. If the build has scrubbed it of personal data
(``pii.scrub_experiments``), it is scrubbed again.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.core.errata import apply_errata, covering
from openinterpretability.core.schemas import AuditRecord

if TYPE_CHECKING:
    from openinterpretability.builder.tree import Experiment
    from openinterpretability.core.errata import Erratum


# The submission's fields that only a unit's pages and the Parquet export read, emptied.
UNIT_PAGE_ONLY = {
    "top_examples": [],
    "opposite_pole": None,
    "confounds": None,
    "input_attribution": None,
    "correlated_neurons": [],
    "patchscope": None,
    "steering": None,
    "wordnet_specificity": None,
    "vocabulary_lens": None,
}


def slim(record: AuditRecord) -> AuditRecord:
    """Return a copy of ``record`` without the evidence that only its unit's pages read.

    Args:
        record: The full audit record to strip down for in-memory holding.

    Returns:
        Copy of ``record`` with unit-page-only evidence and scoring windows emptied.

    Examples:
        >>> class _Box:
        ...     def __init__(self, **kw):
        ...         self.__dict__.update(kw)
        ...     def model_copy(self, *, update):
        ...         return _Box(**(self.__dict__ | update))
        >>> rec = _Box(submission=_Box(top_examples=["ex"]), verdict=None)
        >>> slim(rec).submission.top_examples
        []
    """
    sub = record.submission.model_copy(update=UNIT_PAGE_ONLY)
    verdict = record.verdict
    scores = verdict.explanation_scores if verdict else None
    if scores is not None:
        scores = scores.model_copy(update={"detection_windows": [], "fuzzing_windows": []})
        verdict = verdict.model_copy(update={"explanation_scores": scores})
    return record.model_copy(update={"submission": sub, "verdict": verdict})


class SlimArchive:
    """Slim each record as it loads (``wiki.load_archive_paths(keep=...)``).

    It keeps, by ``id()`` of each slim record, the record's file and its claim: the hash
    of its full submission (:func:`.tree.claim_of`). A record that an erratum edits stays
    in full, since an edit may name a field that a slim record lacks.

    Args:
        errata: The loaded errata used to check whether a record must stay in full.
    """

    def __init__(self, errata: Sequence[Erratum]):
        self.errata = errata
        self.paths: dict[int, Path] = {}
        self.claims: dict[int, str] = {}

    def __call__(self, path: Path, record: AuditRecord) -> AuditRecord:
        """Return what to hold of ``record``, loaded from ``path``: a slim copy, if it can.

        Args:
            path: The archive JSON path that ``record`` came from.
            record: The loaded audit record to hold in full or in slim form.
        """
        from openinterpretability.builder.tree import claim_of

        if record.verdict is None or any(e.edits for e in covering(self.errata, record)):
            return record
        held = slim(record)
        self.paths[id(held)], self.claims[id(held)] = path, claim_of(record)
        return held


def hand_over(records: list, experiments: Sequence[Experiment], paths: dict | None) -> None:
    """Give each experiment of a slim record its file, so it can be loaded in full again.

    The caller hands over ``records``, and the list is emptied. Without ``paths`` (tests),
    nothing changes.

    Args:
        records: The caller's loaded record list, cleared after handing over paths.
        experiments: The built experiments whose ``source`` field receives each path.
        paths: Mapping from loaded record ``id()`` to archive file path, or None.

    Examples:
        >>> from types import SimpleNamespace
        >>> recs = ["r1"]
        >>> exp = SimpleNamespace(loaded=10, source=None)
        >>> hand_over(recs, [exp], {10: Path("a.json")})
        >>> recs, exp.source.name
        ([], 'a.json')
    """
    if not paths:
        return
    for e in experiments:
        e.source = paths.get(e.loaded)
    records.clear()


def full_record(e: Experiment) -> AuditRecord:
    """Return ``e``'s record in full, as the build holds it, or the record itself if not slim.

    Args:
        e: The experiment whose full audit record to load.

    Returns:
        Full :class:`AuditRecord`, reloaded from ``e.source`` when ``e`` holds a slim copy.

    Examples:
        >>> from types import SimpleNamespace
        >>> full_record(SimpleNamespace(source=None, record="full-record"))
        'full-record'
    """
    if e.source is None:
        return e.record
    from openinterpretability.builder.registry_pii import scrub_record

    from openinterpretability.builder.compiler import _mark, _PROBE
    mark = _mark if _PROBE["pid"] else lambda step: None
    data = e.source.read_bytes()
    mark("read")
    record = AuditRecord.model_validate_json(data)
    mark("validate")
    record, _ = apply_errata(record, e.errata)
    mark("errata")
    result = scrub_record(record) if e.scrubbed else record
    mark("scrub")
    return result


@contextmanager
def full_records(experiments: Sequence[Experiment]) -> Iterator[None]:
    """Give ``experiments`` their full records while the block runs, then the slim ones.

    Args:
        experiments: The experiments whose records to load in full for the context block.

    Yields:
        None while ``experiments`` temporarily hold their full records.

    Examples:
        >>> from types import SimpleNamespace
        >>> exp = SimpleNamespace(source=None, record="kept")
        >>> with full_records([exp]):
        ...     inside = exp.record
        >>> inside, exp.record
        ('kept', 'kept')
    """
    held = [(e, e.record) for e in experiments if e.source is not None]
    for e, _ in held:
        e.record = full_record(e)
    try:
        yield
    finally:
        for e, record in held:
            e.record = record
