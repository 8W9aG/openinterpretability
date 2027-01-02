"""Private helpers for registry record, draw, ledger, stop, and page checks."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from openinterpretability.builder.archive.wiki import _read_front_matter, archive_path
from openinterpretability.checking.page_checks import front_matter_problems
from openinterpretability.core.paths import PRIORITIES_DIR, experiments_dir
from openinterpretability.core.records.evidence import EvidenceMissing, EvidenceRateLimited
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.reproduction.verdict_regression import verdict_drift

if TYPE_CHECKING:
    from openinterpretability.checking.checks import CheckReport


def _scope(changes: list[tuple[str, Path]], wiki_dir: Path) -> set[Path] | None:
    """Return the wiki files to check, or ``None`` for all of them.

    All of them means a change outside the wiki, which can change how any old record reads.
    No record reads the priority list beside the wiki, and the list has its own check. So a
    change to the list alone keeps the scope small (#12767).
    A changed page brings in its record, because their front matter and values must agree.

    Args:
        changes: ``(status, path)`` pairs from the current branch.
        wiki_dir: Registry root directory.
    """
    priorities = wiki_dir.parent / PRIORITIES_DIR
    changes = [(status, path) for status, path in changes if not path.is_relative_to(priorities)]
    if not all(path.is_relative_to(wiki_dir) for _, path in changes):
        return None
    scope = set()
    for status, path in changes:
        if status != "D":
            scope.add(path)
            if path.suffix == ".md":
                scope.add(path.with_suffix(".json"))
    return scope


def _chosen(paths: Iterable[Path], scope: set[Path] | None) -> Iterator[Path]:
    """Yield the ``paths`` in ``scope``, or every path if ``scope`` is ``None``.

    Args:
        paths: Candidate paths to filter.
        scope: Allowed paths to check, or None to yield every path.
    """
    return (path for path in paths if scope is None or path in scope)


def _check_no_links(wiki_dir: Path, report: CheckReport, scope: set[Path] | None) -> None:
    """Fail each symbolic link in ``wiki_dir``.

    The checks and the site builder read a link's target. A link can then change what an
    archived file says, and git does not show the change as an edit of the file.

    Args:
        wiki_dir: Registry root directory.
        report: Report that collects failed checks.
        scope: Paths to check, or None to check every file.
    """
    if wiki_dir.is_dir():
        for path in _chosen(sorted(wiki_dir.rglob("*")), scope):
            if path.is_symlink():
                report.add(path, "wiki files must be regular files, not symbolic links")


def _check_legacy(audits_dir: Path, report: CheckReport) -> None:
    """Fail if any JSON record remains in the retired ``audits/`` directory.

    Args:
        audits_dir: Retired directory that must contain no JSON records.
        report: Report that collects failed checks.
    """
    if audits_dir.is_dir():
        for path in sorted(audits_dir.rglob("*.json")):
            report.add(
                path,
                "audits/ is retired; experiments live in wiki/experiments/. Run "
                "`open-interpretability wiki --import-dir audits`, then delete audits/",
            )


def _check_records(wiki_dir: Path, report: CheckReport, scope: set[Path] | None = None) -> None:
    """Validate archived experiment records and their matching wiki pages.

    Args:
        wiki_dir: Registry root directory.
        report: Report that collects failed checks.
        scope: Paths to check, or None to check every record.
    """
    root = experiments_dir(wiki_dir)
    if not root.is_dir():
        return
    for path in _chosen(sorted(root.rglob("*.json")), scope):
        report.records += 1
        record = _load(path, report)
        if record is None:
            continue
        if record.verdict is None:
            report.add(
                path, "experiment record has no verdict; run `open-interpretability verify` first"
            )
            continue
        # Stop here for invalid or unverified records; archive_path expects a complete record.
        expected = archive_path(wiki_dir, record)
        if path != expected:
            report.add(path, f"experiment record belongs at {expected}")
        _check_supersedes(path, record, report)
        drift = verdict_drift(record)
        if drift:
            report.add(path, drift)
        page = path.with_suffix(".md")
        if not page.exists():
            report.add(path, "experiment record has no page; run `open-interpretability wiki`")
            continue
        for problem in front_matter_problems(_read_front_matter(page), record):
            report.add(page, problem)


def _check_draws(wiki_dir: Path, report: CheckReport, scope: set[Path] | None = None) -> None:
    """Recorded unauditable draws (wiki/draws/) parse and sit where they belong.

    Args:
        wiki_dir: Registry root directory.
        report: Report that collects failed checks.
        scope: Paths to check, or None to check every draw file.
    """
    from openinterpretability.core.analysis.draws import UnauditableDraw, draw_files, draw_path

    for path in _chosen(draw_files(wiki_dir), scope):
        report.draws += 1
        try:
            draw = UnauditableDraw.model_validate_json(path.read_bytes())
        except ValidationError:
            report.add(path, "invalid draw record")
            continue
        if draw.provenance.selection != "random":
            report.add(path, "only random draws are recorded")
        if path != draw_path(wiki_dir, draw):
            report.add(path, f"draw record belongs at {draw_path(wiki_dir, draw)}")


def _check_ledger(wiki_dir: Path, report: CheckReport, scope: set[Path] | None = None) -> None:
    """Draw-ledger entries (wiki/ledger/) parse and sit where they belong.

    Args:
        wiki_dir: Registry root directory.
        report: Report that collects failed checks.
        scope: Paths to check, or None to check every ledger file.
    """
    from openinterpretability.core.records.ledger import DrawEntry, ledger_files, ledger_path

    for path in _chosen(ledger_files(wiki_dir), scope):
        report.ledger += 1
        try:
            entry = DrawEntry.model_validate_json(path.read_bytes())
        except ValidationError:
            report.add(path, "invalid ledger entry")
            continue
        if path != ledger_path(wiki_dir, entry):
            report.add(path, f"ledger entry belongs at {ledger_path(wiki_dir, entry)}")


def _check_stops(wiki_dir: Path, report: CheckReport, scope: set[Path] | None = None) -> None:
    """Recorded stops of chosen units (wiki/stops/) parse, sit where they belong and have a page.

    Args:
        wiki_dir: Registry root directory.
        report: Report that collects failed checks.
        scope: Paths to check, or None to check every stop file.
    """
    from openinterpretability.core.analysis.draws import ChosenStop, stop_files, stop_path

    for path in _chosen(stop_files(wiki_dir), scope):
        report.stops += 1
        try:
            stop = ChosenStop.model_validate_json(path.read_bytes())
        except ValidationError:
            report.add(path, "invalid stop record")
            continue
        if stop.provenance.selection == "random":
            report.add(path, "a random draw belongs in wiki/draws/")
        if path != stop_path(wiki_dir, stop):
            report.add(path, f"stop record belongs at {stop_path(wiki_dir, stop)}")
        if not path.with_suffix(".md").exists():
            report.add(path, "stop record has no page")


def _check_supersedes(path: Path, record: AuditRecord, report: CheckReport) -> None:
    """Check that a ``supersedes`` link names an earlier experiment on the same unit.

    Args:
        path: Path to the experiment record under check.
        record: Parsed experiment record.
        report: Report that collects failed checks.
    """
    revises = record.submission.supersedes
    if revises is None:
        return
    if revises >= path.stem:  # ids are UTC timestamps, so they sort chronologically
        report.add(path, f"supersedes {revises}, which is not an earlier experiment")
    elif not path.with_name(f"{revises}.json").exists():
        report.add(path, f"supersedes {revises}, but this unit has no such experiment")


def _check_pages(wiki_dir: Path, report: CheckReport, scope: set[Path] | None = None) -> None:
    """Check that experiment pages have valid front matter, records, and no stray files.

    Args:
        wiki_dir: Registry root directory.
        report: Report that collects failed checks.
        scope: Paths to check, or None to check every file in ``wiki/experiments/``.
    """
    from openinterpretability.core.record_kinds import EXPERIMENT_SUFFIXES

    root = experiments_dir(wiki_dir)
    if not root.is_dir():
        return
    # Reject files that are not experiment records, pages, or detached signatures.
    for path in _chosen(sorted(p for p in root.rglob("*") if p.is_file()), scope):
        if not path.name.endswith(EXPERIMENT_SUFFIXES):
            report.add(path, "unexpected file in wiki/experiments/")
    for page in _chosen(sorted(root.rglob("*.md")), scope):
        if page.name == "README.md":
            continue
        report.pages += 1
        try:
            ok = bool(_read_front_matter(page))
        except ValueError:
            ok = False
        if ok is False:
            report.add(page, "experiment page has no valid front matter")
        if not page.with_suffix(".json").exists():
            report.add(page, f"missing experiment record {page.with_suffix('.json').name}")
    for sig in _chosen(sorted(root.rglob("*.json.sig")), scope):
        if not sig.with_suffix("").exists():
            report.add(sig, f"signature for a missing record {sig.with_suffix('').name}")


def _load(path: Path, report: CheckReport | None = None) -> AuditRecord | None:
    """Load and validate an ``AuditRecord`` from ``path``, or return None if it can't be read.

    Args:
        path: Path to the JSON experiment record.
        report: Report that gets the reason for a None, or None to leave it out.

    Returns:
        The record, or None when it is invalid or its evidence is missing.

    Raises:
        EvidenceRateLimited: The dataset refuses downloads. That says nothing about the
            record, and the next record would get the same answer.
    """
    try:
        return AuditRecord.model_validate_json(path.read_bytes())
    except ValidationError:
        problem = "invalid experiment record"
    except EvidenceRateLimited:
        raise
    except EvidenceMissing as error:
        problem = str(error)
    if report is not None:
        report.add(path, problem)
    return None
