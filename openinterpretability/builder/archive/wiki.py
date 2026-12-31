"""Experiment registry and wiki: one record and one Markdown page per experiment.

Layout under ``wiki/``::

    README.md                                   home: every experiment, newest first
    experiments/<model>/L<l>/N<n>-<pole>/README.md      neuron page: its experiment history
    experiments/<model>/L<l>/<dictionary>/F<f>/README.md   dictionary feature page
    experiments/<model>/L<l>/H<h>/...                   the same for an attention head
    experiments/<model>/L<l>/N<n>-<pole>/<id>.md        one experiment (write-once)
    experiments/<model>/L<l>/N<n>-<pole>/<id>.json      its full audit record (write-once)

The experiment, not the neuron, is the unit of storage. The ``<id>.json`` archive is
the registry's only source of truth. A neuron can have any number of experiments. Each
adds new files, and none edits another's, so parallel experiments on one neuron never
conflict. A neuron's standing (latest or most conclusive verdict) is always derived from
its experiments, never stored. Each page's "Discussion" section is left for people and
agents to edit.

Indexes (the ``README.md`` files) are regenerated from the pages' front matter. They are
gitignored, never committed. Otherwise every experiment would edit the same index rows,
and parallel PRs would conflict.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Literal

from jinja2 import Environment, PackageLoader, StrictUndefined

from openinterpretability.builder.archive.wiki_render import (  # noqa: F401  (re-exported)
    _cell,
    _context,
    _front_matter,
    _neuron_index,
    _page_body,
    _page_meta,
    _read_front_matter,
    _stop_meta,
    _unindexed_stops,
    _unit_meta,
)
from openinterpretability.builder.archive.wiki_text import (  # noqa: F401  (re-exported)
    WikiEntry,
    front_matter,
    home_link,
    neuron_dir,
    unit_label,
)
from openinterpretability.builder.pages.gate_advice import GATE_ADVICE  # noqa: F401  (re-exported)
from openinterpretability.core.analysis.draws import ChosenStop, UnauditableDraw, stop_path
from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.schemas import AuditRecord, ReviewPolicy

ExperimentKind = Literal["review", "reevaluation", "backfill"]


def experiment_id(record: AuditRecord) -> str:
    """The experiment's id: its verdict's UTC timestamp.

    Args:
        record: Reviewed audit record whose verdict timestamp forms the id.

    Returns:
        The id, such as ``20261105T093000Z``.

    Examples:
        >>> from types import SimpleNamespace
        >>> from datetime import UTC, datetime
        >>> when = datetime(2026, 11, 5, 9, 30, tzinfo=UTC)
        >>> record = SimpleNamespace(
        ...     verdict=SimpleNamespace(timestamp=when),
        ...     submission=SimpleNamespace(identifier=SimpleNamespace(slug="m/L3/N7-positive")),
        ... )
        >>> experiment_id(record)
        '20261105T093000Z'
    """
    assert record.verdict is not None  # noqa: S101  (for the type checker)
    return record.verdict.timestamp.strftime("%Y%m%dT%H%M%SZ")


@cache
def _environment() -> Environment:
    """Return the cached Jinja2 environment for wiki Markdown templates."""
    # The wiki is Markdown, so HTML escaping would corrupt it. _cell makes values safe in
    # tables. The site's HTML templates escape (compiler._environment).
    env = Environment(  # noqa: S701
        loader=PackageLoader("openinterpretability.builder", "templates/wiki"),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        auto_reload=False,
    )
    env.filters["cell"] = _cell
    env.filters["num"] = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"
    env.filters["pct"] = lambda v: "—" if v is None else f"{100 * v:.0f}%"
    return env


def write_experiment_page(
    record: AuditRecord,
    wiki_dir: Path,
    *,
    kind: ExperimentKind = "review",
    previous_status: str | None = None,
) -> Path | None:
    """Write the page for a completed experiment and refresh the indexes.

    Returns the page path, or ``None`` if the page already exists (pages are
    write-once) or the record has no verdict yet.

    Args:
        record: Audit record to archive and render.
        wiki_dir: Registry root where the record, page, and indexes live.
        kind: How the experiment came about, such as ``review`` or ``backfill``.
        previous_status: The unit's verdict before this experiment, or None.

    Returns:
        The new page's path, or ``None`` when it wrote none.

    Examples:
        >>> from types import SimpleNamespace
        >>> unreviewed = SimpleNamespace(verdict=None)
        >>> write_experiment_page(unreviewed, getfixture("tmp_path")) is None
        True
    """
    if record.verdict is None:
        return None
    page = neuron_dir(wiki_dir, record) / f"{experiment_id(record)}.md"
    archive_record(record, wiki_dir)
    if page.exists():
        return None

    page.write_bytes(experiment_page_text(record, wiki_dir, kind, previous_status).encode())
    rebuild_indexes(wiki_dir)
    return page


def experiment_page_text(
    record: AuditRecord,
    wiki_dir: Path,
    kind: ExperimentKind = "review",
    previous_status: str | None = None,
) -> str:
    """The text of a reviewed record's page: its front matter and its body.

    Args:
        record: A record with a verdict.
        wiki_dir: The registry root. The page links the record by its path under it.
        kind: How the experiment came about.
        previous_status: The unit's verdict before this experiment, if any.

    Returns:
        The page's text.
    """
    meta = _page_meta(record, kind)
    return _front_matter(meta) + "\n" + _page_body(record, wiki_dir, meta, kind, previous_status)


def newest_record(wiki_dir: Path, ident) -> str | None:
    """The id of the unit's newest experiment; ``None`` if the unit has no experiment.

    Args:
        wiki_dir: Registry root containing ``experiments/``.
        ident: Unit identifier whose directory is scanned for archived records.

    Returns:
        The id, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> newest_record(getfixture("tmp_path"), SimpleNamespace(slug="m/L3/N7-positive")) is None
        True
    """
    records = sorted((experiments_dir(wiki_dir) / ident.slug).glob("*.json"))
    return records[-1].stem if records else None


def write_stop_page(draw: UnauditableDraw, wiki_dir: Path) -> Path:
    """Keep a scan's stop on a chosen unit as a record and a page, and refresh the indexes.

    Returns the page path. Records and pages are write-once, so a stop in the same second
    as an earlier one leaves that one as it is.

    Args:
        draw: Unauditable draw recorded when a scan stopped on the chosen unit.
        wiki_dir: Registry root where the stop record, page, and indexes live.

    Returns:
        The page's path.
    """
    stop = ChosenStop(**dict(draw), latest_record=newest_record(wiki_dir, draw.identifier))
    path = stop_path(wiki_dir, stop)
    page = path.with_suffix(".md")
    if not page.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((stop.model_dump_json() + "\n").encode())
        page.write_bytes(stop_page_text(stop).encode())
    rebuild_indexes(wiki_dir)
    return page


def stop_page_text(stop: ChosenStop) -> str:
    """The text of a stop's page: its front matter and its body.

    Args:
        stop: The stop of a scan on a chosen unit.

    Returns:
        The page's text.
    """
    meta = _stop_meta(stop)
    body = (
        _environment()
        .get_template("stop.md")
        .render(
            stop=stop,
            meta=meta,
            label=unit_label(meta),
            policy=ReviewPolicy(),
            root=home_link(stop.identifier.slug).removesuffix("README.md"),
        )
    )
    return _front_matter(meta) + "\n" + body


def stop_page(wiki_dir: Path | str, stop: ChosenStop) -> Path:
    """The page next to ``stop``'s record.

    Args:
        wiki_dir: Registry root containing the stop record.
        stop: Recorded stop on a chosen unit.

    Returns:
        The page's path.
    """
    return stop_path(Path(wiki_dir), stop).with_suffix(".md")


def stop_label(stop: ChosenStop) -> str:
    """The stopped unit within its layer, for example ``L3/N7+``.

    Args:
        stop: Recorded stop on a chosen unit.

    Returns:
        The label.
    """
    return unit_label(_stop_meta(stop))


def archive_path(wiki_dir: Path, record: AuditRecord) -> Path:
    """Where the record's archived JSON goes.

    Args:
        wiki_dir: Registry root containing ``experiments/``.
        record: Reviewed audit record to locate.

    Returns:
        The file's path.

    Examples:
        >>> from types import SimpleNamespace
        >>> from datetime import UTC, datetime
        >>> when = datetime(2026, 11, 5, 9, 30, tzinfo=UTC)
        >>> record = SimpleNamespace(
        ...     verdict=SimpleNamespace(timestamp=when),
        ...     submission=SimpleNamespace(identifier=SimpleNamespace(slug="m/L3/N7-positive")),
        ... )
        >>> archive_path(Path("w"), record).name
        '20261105T093000Z.json'
    """
    return neuron_dir(wiki_dir, record) / f"{experiment_id(record)}.json"


def archive_record(record: AuditRecord, wiki_dir: Path) -> Path:
    r"""Store the record of a completed experiment next to its page (write-once).

    The record is slim unless ``OPENINTERPRETABILITY_OFFLOAD_EVIDENCE=0``: its bulky evidence goes
    to the evidence store, and the file holds references
    (:mod:`openinterpretability.core.records.evidence`).

    Args:
        record: Completed audit record to write if not already present.
        wiki_dir: Registry root where the archived JSON file is written.

    Returns:
        The file's path.

    Examples:
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_OFFLOAD_EVIDENCE", "0")
        >>> from types import SimpleNamespace
        >>> from datetime import UTC, datetime
        >>> when = datetime(2026, 11, 5, 9, 30, tzinfo=UTC)
        >>> record = SimpleNamespace(
        ...     verdict=SimpleNamespace(timestamp=when),
        ...     submission=SimpleNamespace(identifier=SimpleNamespace(slug="m/L3/N7-positive")),
        ... )
        >>> record.model_dump_json = lambda: "{}"
        >>> archive_record(record, getfixture("tmp_path")).read_text()
        '{}\n'
    """
    from openinterpretability.core.records import evidence

    path = archive_path(wiki_dir, record)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        text = record.model_dump_json()
        if evidence.offload_enabled():
            text = json.dumps(evidence.split(json.loads(text)))
        path.write_bytes((text + "\n").encode())
    return path


def file_stamp(path: Path) -> tuple[int, int, int] | None:
    """The file's change time, size and inode, or None if there is no file.

    A file with the same stamp has the same contents, so a parse of it still holds.

    Args:
        path: The file.

    Returns:
        ``(mtime_ns, size, inode)``, or None when the file doesn't exist.

    Examples:
        >>> tmp_path = getfixture("tmp_path")
        >>> _ = (tmp_path / "a.json").write_text("{}")
        >>> file_stamp(tmp_path / "a.json")[1], file_stamp(tmp_path / "b.json")
        (2, None)
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


def load_archive_paths(
    wiki_dir: Path,
    skip_missing: bool = False,
    keep=None,
    cache: dict | None = None,
    model: str | None = None,
) -> list[tuple[Path, AuditRecord]]:
    """Every archived experiment record with its path, oldest first.

    With ``skip_missing``, a record whose evidence can't be had is left out with a warning
    (#4530). The planner and ``explain`` use it, so one record merged before its evidence
    reached the dataset can't stop them. The site build and the checks keep the default and
    fail on it. Records are write-once, so a long run that reads the archive before each
    draw parses only new records (#7391). With
    :class:`~openinterpretability.builder.archive.slim.SlimArchive`, unchanged files load from
    :class:`~openinterpretability.builder.archive.slim_cache.SlimDiskCache` instead of full JSON.

    Args:
        wiki_dir: Registry root whose archived experiment records are loaded.
        skip_missing: When True, warn and skip records whose offloaded evidence is missing.
        keep: Optional callable ``(path, record) -> held`` reducing what stays in memory (#4652).
        cache: Optional mapping from path to ``(file_stamp, held)`` reused across calls.
        model: Optional model name restricting the scan to that model's directory.

    Returns:
        Each record's path, with the record or what ``keep`` made of it.

    Examples:
        >>> load_archive_paths(getfixture("tmp_path"))  # a registry with no record
        []
    """
    import sys

    from openinterpretability.builder.archive.slim_cache import SlimDiskCache
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.core.records.evidence import EvidenceMissing

    root = experiments_dir(wiki_dir)
    if model is not None:
        root = root / model_slug(model)
    pairs, seen = [], set()
    with SlimDiskCache.for_keep(keep) as disk:
        rows = disk.preload(root)
        for p in sorted(root.rglob("*.json")):
            seen.add(p)
            stamp = file_stamp(p) if (cache is not None or disk.active) else None
            hit = cache.get(p) if cache is not None else None
            try:
                if hit is not None and hit[0] == stamp:  # the same file: its parse still holds
                    held = hit[1]
                else:
                    held = disk.read_record(p, stamp, keep, rows)
                    if cache is not None:
                        cache[p] = (stamp, held)  # what keep held: a slim record (#7537)
                pairs.append((p, held))
            except EvidenceMissing as error:
                if not skip_missing:
                    raise
                print(f"warning: skipping {p}: {error}", file=sys.stderr)
    for gone in set(cache or ()) - seen:  # a pending record that the run took away again
        del cache[gone]
    return sorted(pairs, key=lambda pr: (pr[1].verdict.timestamp, pr[1].submission.identifier.slug))


def load_archive(wiki_dir: Path) -> list[AuditRecord]:
    """Every archived experiment record, oldest first.

    Args:
        wiki_dir: Registry root whose archived experiment records are loaded.

    Returns:
        The records.

    Examples:
        >>> load_archive(getfixture("tmp_path"))  # a registry with no record
        []
    """
    return [record for _, record in load_archive_paths(wiki_dir)]


def load_entries(wiki_dir: Path) -> list[WikiEntry]:
    r"""Every experiment page with front matter, newest first.

    Args:
        wiki_dir: Registry root containing experiment Markdown pages.

    Returns:
        The pages' paths, each with its front matter.

    Examples:
        >>> tmp_path = getfixture("tmp_path")
        >>> page = experiments_dir(tmp_path) / "m" / "e1.md"
        >>> page.parent.mkdir(parents=True)
        >>> _ = page.write_text('---\ntimestamp: "2026-11-05"\n---\n# Title')
        >>> [entry.meta for entry in load_entries(tmp_path)]
        [{'timestamp': '2026-11-05'}]
    """
    root = experiments_dir(wiki_dir)
    entries = [
        WikiEntry(path, _read_front_matter(path))
        for path in root.rglob("*.md")
        if path.name != "README.md"
    ]
    return sorted((e for e in entries if e.meta), key=lambda e: e.meta["timestamp"], reverse=True)


def rebuild_indexes(wiki_dir: Path) -> None:
    """Regenerate the gitignored README indexes from the pages' front matter.

    Args:
        wiki_dir: Registry root where ``README.md`` indexes are written.

    Examples:
        >>> tmp_path = getfixture("tmp_path")
        >>> rebuild_indexes(tmp_path)
        >>> (tmp_path / "README.md").exists()
        True
    """
    wiki_dir = Path(wiki_dir)
    wiki_dir.mkdir(parents=True, exist_ok=True)
    from openinterpretability.builder.archive.wiki_indexes import index_texts

    for path, text in index_texts(wiki_dir, load_entries(wiki_dir)).items():
        path.write_bytes(text.encode())


def backfill(records: Sequence[AuditRecord], wiki_dir: Path) -> list[Path]:
    """Import reviewed records as experiments (record + page) if not yet present (idempotent).

    Args:
        records: Reviewed audit records to write into the wiki.
        wiki_dir: Registry root where missing records, pages, and indexes are written.

    Returns:
        The new pages' paths.

    Examples:
        >>> backfill([], getfixture("tmp_path"))
        []
    """
    written = [write_experiment_page(record, wiki_dir, kind="backfill") for record in records]
    rebuild_indexes(wiki_dir)
    return [p for p in written if p is not None]
