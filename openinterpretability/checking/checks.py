"""Registry consistency checks, run in CI on every pull request (`open-interpretability check`).

An experiment is posted as an archived record ``<id>.json`` plus its page ``<id>.md``
in ``wiki/experiments/<slug>/``. A neuron may have any number of experiments. The
checks enforce that:

1. Every archived record validates, has a verdict, and sits at the path that its
   neuron slug and experiment id give.
2. Every record has its page, and every page has its record. The page's front matter
   matches the record. A record that ``supersedes`` another names an earlier experiment
   on the same unit.
3. No file in the wiki is a symbolic link. The retired ``audits/`` directory holds no
   records. Import them with ``open-interpretability wiki --import-dir audits``.
4. With ``base_ref``: existing experiment pages were not deleted, or edited outside
   their Discussion section, except to remove what a takedown covers. Archived records
   were not touched (write-once). A type change, such as a file that becomes a symbolic
   link, counts as an edit. No generated index (``README.md``) was committed. Records
   added since then name their agents in canonical spelling
   (``openinterpretability.core.agent_names``) and have one shape of model fields
   (``_check_model_fields``).
5. The errata file (``wiki/errata.jsonl``) and the takedown file (``wiki/takedowns.jsonl``)
   are valid and signed (:mod:`openinterpretability.checking.errata_checks`,
   :mod:`openinterpretability.checking.takedown_checks`).
6. The current code recomputes each record's verdict, gates and balanced accuracy from
   its stored results (:mod:`openinterpretability.reproduction.verdict_regression`). For each record
   judged under the current protocol, they must match. So a refactor of the gates can't silently
   change what the registry claims.
7. Each file of the priority list (``priorities/``, next to the wiki) parses and sits at its
   unit's path (:func:`openinterpretability.planning.priorities.check_priorities`). The write-once
   rule doesn't cover the list: a result deletes its unit's file (#8491).

With ``base_ref``, checks 1 and 2 read only the files that the branch adds or changes,
committed or not. So their cost doesn't grow with the registry. If the branch also
changes a tracked file outside the wiki, the code can read old records differently, so
they read every file. Without ``base_ref``, as on ``main``, they always read every file.

The indexes are rebuilt from the records when they are needed, and are gitignored.
Every experiment PR used to edit the same index rows, so parallel PRs conflicted.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.checking.capability_checks import check_capability
from openinterpretability.checking.checks_helpers import (
    _check_draws as _check_draws,
)
from openinterpretability.checking.checks_helpers import (
    _check_ledger as _check_ledger,
)
from openinterpretability.checking.checks_helpers import (
    _check_legacy as _check_legacy,
)
from openinterpretability.checking.checks_helpers import (
    _check_no_links as _check_no_links,
)
from openinterpretability.checking.checks_helpers import (
    _check_pages as _check_pages,
)
from openinterpretability.checking.checks_helpers import (
    _check_records as _check_records,
)
from openinterpretability.checking.checks_helpers import (
    _check_stops as _check_stops,
)
from openinterpretability.checking.checks_helpers import (
    _check_supersedes as _check_supersedes,
)
from openinterpretability.checking.checks_helpers import (
    _chosen as _chosen,
)
from openinterpretability.checking.checks_helpers import (
    _load as _load,
)
from openinterpretability.checking.checks_helpers import (
    _scope as _scope,
)
from openinterpretability.checking.circuit_checks import check_circuits
from openinterpretability.checking.errata_checks import check_errata
from openinterpretability.checking.fix_checks import check_fixes
from openinterpretability.checking.patch_unit_checks import check_patch_units
from openinterpretability.checking.signing import (
    ALLOWED_SIGNERS,
    SignatureError,
    SignatureOutsideWindow,
    allowed_signers_text,
    verify_record,
)
from openinterpretability.checking.takedown_checks import check_takedowns, page_redaction_ok
from openinterpretability.core.agent_names import spelling_problem
from openinterpretability.core.paths import DEFAULT_WIKI_DIR, experiments_dir
from openinterpretability.core.records.answer_records import check_answers
from openinterpretability.core.records.explanation_records import check_explanations
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.planning.priorities import check_priorities

DISCUSSION_HEADING = "## Discussion"
LEGACY_AUDITS_DIR = Path("audits")


@dataclass
class Problem:
    """One failed check: the file and what is wrong with it."""

    path: Path
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


@dataclass
class CheckReport:
    """What ``open-interpretability check`` found: the problems and how many files it read."""

    problems: list[Problem] = field(default_factory=list)
    records: int = 0
    pages: int = 0
    draws: int = 0
    stops: int = 0
    ledger: int = 0
    changed_only: bool = False  # the record and page checks read only the branch's changes

    @property
    def extra_counts(self) -> dict[str, int]:
        """How many records of each optional kind the check read.

        Returns:
            The count of each kind, keyed by its name.

        Examples:
            >>> CheckReport(draws=2).extra_counts
            {'draw': 2, 'stop': 0, 'ledger entry': 0}
        """
        return {"draw": self.draws, "stop": self.stops, "ledger entry": self.ledger}

    @property
    def ok(self) -> bool:
        """True when no check failed.

        Returns:
            Whether there is no problem.

        Examples:
            >>> CheckReport().ok
            True
        """
        return not self.problems

    def add(self, path: Path, message: str) -> None:
        """Record a problem with ``path``.

        Args:
            path: File that failed a check.
            message: Description of the check failure.

        Examples:
            >>> report = CheckReport()
            >>> report.add(Path("a.json"), "no page")
            >>> str(report.problems[0]), report.ok
            ('a.json: no page', False)
        """
        self.problems.append(Problem(Path(path), message))


def check_registry(
    wiki_dir: Path = DEFAULT_WIKI_DIR,
    *,
    base_ref: str | None = None,
    legacy_audits_dir: Path = LEGACY_AUDITS_DIR,
    allowed_signers: Path = ALLOWED_SIGNERS,
) -> CheckReport:
    """Run every registry check on ``wiki_dir`` (see the module docstring).

    Args:
        wiki_dir: Registry root directory to check.
        base_ref: Base git reference for branch-only checks, or None to check all files.
        legacy_audits_dir: Retired audits directory that must contain no JSON records.
        allowed_signers: File of SSH public keys allowed to sign records.

    Returns:
        The report: the problems and how many files were read.

    Examples:
        >>> tmp = getfixture("tmp_path")
        >>> report = check_registry(tmp, legacy_audits_dir=tmp / "audits")
        >>> report.ok, report.records
        (True, 0)
    """
    report = CheckReport()
    wiki_dir = Path(wiki_dir)
    _check_legacy(Path(legacy_audits_dir), report)
    changes = _branch_changes(wiki_dir, base_ref) if base_ref else []
    scope = _scope(changes, wiki_dir) if base_ref else None
    report.changed_only = scope is not None
    _check_no_links(wiki_dir, report, scope)
    _check_records(wiki_dir, report, scope)
    _check_pages(wiki_dir, report, scope)
    _check_draws(wiki_dir, report, scope)
    _check_stops(wiki_dir, report, scope)
    _check_ledger(wiki_dir, report, scope)
    check_priorities(wiki_dir, report)
    check_circuits(wiki_dir, report, scope)
    check_answers(wiki_dir, report, scope)
    check_explanations(wiki_dir, report, scope)
    check_fixes(wiki_dir, report, scope)
    check_patch_units(wiki_dir, report, scope)
    check_capability(wiki_dir, report, scope)
    check_errata(wiki_dir, report, base_ref, changes, allowed_signers)
    check_takedowns(wiki_dir, report, base_ref, changes, allowed_signers)
    if base_ref:
        _check_write_once(wiki_dir, base_ref, changes, report)
        _check_new_signatures(changes, allowed_signers_text(allowed_signers, base_ref), report)
        root = experiments_dir(wiki_dir)
        changed = [
            path
            for status, path in changes
            if status != "D" and path.suffix == ".json" and path.is_relative_to(root)
        ]
        _check_agent_names(changed, report)
        _check_model_fields(changed, report)
    return report


def _branch_changes(wiki_dir: Path, base_ref: str) -> list[tuple[str, Path]]:
    """Return the status and path of each file changed since the branch left ``base_ref``.

    The list includes uncommitted changes and untracked wiki files, because agents run the
    check before they commit. Untracked files elsewhere are scratch files, so it omits them.

    Args:
        wiki_dir: Registry root directory whose untracked files count as additions.
        base_ref: Base git reference to compare ``HEAD`` against.
    """
    base = _git("merge-base", base_ref, "HEAD").strip()
    changes = []
    for line in _git("diff", "--name-status", "--no-renames", base).splitlines():
        status, _, name = line.partition("\t")
        changes.append((status, Path(name)))
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", str(wiki_dir))
    return changes + [("A", Path(name)) for name in untracked.splitlines()]


def _agent_names(record: AuditRecord) -> dict[str, str | None]:
    """The agent model names in ``record``, by the name of their field.

    Args:
        record: Parsed experiment record.
    """
    scores = record.verdict.explanation_scores if record.verdict else None
    return {
        "submitting_agent_model": record.submission.submitting_agent_model,
        "reviewer_agent_model": record.verdict.reviewer_agent_model if record.verdict else None,
        "judge_model": scores.judge_model if scores else None,
    }


def _check_agent_names(paths: list[Path], report: CheckReport) -> None:
    """Require new records to spell their agents one way.

    Then the site shows one model as one agent. Older records keep their spellings,
    because they are signed. The build maps them. A follow-up such as ``reevaluate`` copies
    names from an older record of its unit, so a name that the unit already has passes.

    Args:
        paths: Changed experiment JSON files to check.
        report: Report that collects failed checks.
    """
    new = set(paths)
    for path in paths:
        record = _load(path)
        if record is None or record.verdict is None:
            continue  # _check_records reports it
        older = [
            _agent_names(loaded)
            for other in path.parent.glob("*.json")
            if other not in new and (loaded := _load(other))
        ]
        for field_name, model in _agent_names(record).items():
            inherited = any(names[field_name] == model for names in older)
            if model and not inherited and (problem := spelling_problem(model)):
                report.add(path, f"{field_name}={model!r}: {problem}")


def _check_model_fields(paths: list[Path], report: CheckReport) -> None:
    """Require new records to have one shape of model fields.

    Each field must be in the file. Layers and width must have a value. Heads per layer
    must have a value on a head record and be null on other records.

    Older records keep their shape, because they are signed. The build fills in their
    widths. A re-review copies the submission of an older record, so a null value that
    the unit already has passes.

    Args:
        paths: Changed experiment JSON files to check.
        report: Report that collects failed checks.
    """
    new = set(paths)
    for path in paths:
        record = _load(path)
        if record is None or record.verdict is None:
            continue  # _check_records reports it
        written = json.loads(path.read_bytes())["submission"]
        older = [
            loaded.submission
            for other in path.parent.glob("*.json")
            if other not in new and (loaded := _load(other))
        ]
        is_head = record.submission.identifier.kind == "attn_head"
        for name, required in (
            ("model_num_layers", True),
            ("model_mlp_width", True),
            ("model_n_heads", is_head),
        ):
            if name not in written:
                report.add(path, f"{name} is missing; record it with `open-interpretability audit`")
            elif not required and written[name] is not None:
                report.add(path, f"{name} must be null on a {record.submission.identifier.kind}")
            elif (
                required
                and written[name] is None
                and not any(getattr(sub, name) is None for sub in older)
            ):
                report.add(path, f"{name} is null; record it with `open-interpretability audit`")


def _git(*args: str) -> str:
    """Run ``git`` with ``args`` and return its decoded standard output.

    Args:
        *args: Arguments passed after ``git``.
    """
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout.decode()


def _check_write_once(
    wiki_dir: Path, base_ref: str, changes: list[tuple[str, Path]], report: CheckReport
) -> None:
    """Check that archived records, signatures, and non-Discussion sections stay unchanged.

    Args:
        wiki_dir: Registry root directory.
        base_ref: Base git reference used to read the prior page text.
        changes: ``(status, path)`` pairs from the current branch.
        report: Report that collects failed checks.
    """
    for status, path in changes:
        if not path.is_relative_to(wiki_dir):
            continue
        if status not in {"A", "D"}:
            status = "M"  # a type change (T) or any other status also edits the file
        if path.suffix == ".json" and status in {"D", "M"}:
            message = "archived experiment records are write-once"
            report.add(path, _restore_hint(message, status, base_ref, path))
            continue
        if path.name.endswith(".json.sig") and status in {"D", "M"}:
            message = "record signatures are write-once"
            report.add(path, _restore_hint(message, status, base_ref, path))
            continue
        if path.name == "README.md":
            if status == "A":
                report.add(path, "generated wiki indexes are not committed; `git rm --cached` it")
            continue
        if path.suffix != ".md":
            continue
        if status == "D":
            message = "experiment pages are write-once and must not be deleted"
            report.add(path, _restore_hint(message, status, base_ref, path))
        elif status == "M":
            before = _git("show", f"{base_ref}:{path.as_posix()}")
            after = path.read_bytes().decode()
            head, new_head = before.split(DISCUSSION_HEADING)[0], after.split(DISCUSSION_HEADING)[0]
            if head != new_head and not page_redaction_ok(head, new_head, wiki_dir):
                report.add(
                    path,
                    "experiment pages are write-once; only the Discussion section may be edited",
                )


def _restore_hint(message: str, status: str, base_ref: str, path: Path) -> str:
    """Return ``message``, plus how to restore the file when the branch deletes it.

    A branch can delete files by accident. An example is a commit from an old index on
    a newer parent (#10543). The hint tells the author that the branch, not the base,
    removed the file.

    Args:
        message: The write-once failure message.
        status: The git status of ``path`` on the branch (``D`` for a deletion).
        base_ref: Base git reference that still has the file.
        path: The file that failed the check.
    """
    if status != "D":
        return message
    return (
        f"{message}; this branch deletes a file that {base_ref} has. If the deletion is "
        f"not intended, restore the file: `git checkout {base_ref} -- {path.as_posix()}`"
    )


def _check_new_signatures(
    changes: list[tuple[str, Path]], allowed_signers: str, report: CheckReport
) -> None:
    """Fail each added ``.json.sig`` that no signer of the base branch made over its record.

    A signature outside its key's validity window is not a failure here: ``reproduce``
    then runs the record, as for an unsigned one.

    Args:
        changes: ``(status, path)`` pairs from the current branch.
        allowed_signers: Contents of the allowed-signers file from the base branch.
        report: Report that collects failed checks.
    """
    for status, path in changes:
        if (
            status != "A"
            or not path.name.endswith(".json.sig")
            or not path.with_suffix("").exists()
        ):
            continue
        try:
            verify_record(path.with_suffix(""), allowed_signers)
        except SignatureOutsideWindow:
            continue
        except SignatureError as exc:
            report.add(path, str(exc))


def changed_records(wiki_dir: Path, base_ref: str) -> list[Path]:
    """Reproducible records added, modified or changed in type since ``base_ref``.

    The reproducible kinds are ``core.record_kinds.REPRODUCIBLE``, the list that CI's
    *Record changes* job and ``auto-merge.yml`` read too (#4792).

    Args:
        wiki_dir: Registry root directory.
        base_ref: Base git reference to compare ``HEAD`` against.

    Returns:
        The paths of the records.
    """
    from openinterpretability.core.record_kinds import REPRODUCIBLE

    dirs = [str(Path(wiki_dir) / p.removeprefix("wiki/")) for p in REPRODUCIBLE]
    diff = _git(
        "diff", "--name-only", "--no-renames", "--diff-filter=AMT", f"{base_ref}...HEAD",
        "--", *dirs,
    )  # fmt: skip
    return [Path(name) for name in diff.splitlines() if name.endswith(".json")]
