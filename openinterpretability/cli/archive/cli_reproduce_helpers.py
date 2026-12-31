"""Private helpers for ``openinterpretability.cli.archive.cli_reproduce``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import click

from openinterpretability.core.paths import experiments_dir

_DICTIONARIES = "openinterpretability/harness/dictionaries.py"


def _summary(passed: int, checked: int, signed: int) -> str:
    """The result line, which never counts a skipped signed record as reproduced (#4669).

    Args:
        passed: Number of records that reproduced within tolerance.
        checked: Total number of records that reproduction checked.
        signed: Number of signed records that skipped reproduction.
    """
    line = f"{passed}/{checked} record(s) reproduced."
    return f"{signed} signed (reproduction skipped). {line}" if signed else line


def _check_all(reproducer, paths, in_actions: bool, time_budget: float | None):
    """Check each record. Return the results, the records not started, and the signed ones.

    No record starts once ``time_budget`` minutes have passed.

    Args:
        reproducer: Configured ``_Reproducer`` instance.
        paths: Record paths to check in order.
        in_actions: Emit GitHub Actions annotation lines.
        time_budget: Minute limit after which remaining records stay unstarted.
    """
    import time

    start = time.monotonic()
    results: list[tuple[Path, list[str], list[str]]] = []
    signed: list[Path] = []
    for n, path in enumerate(paths):
        if time_budget is not None and time.monotonic() - start >= time_budget * 60:
            for later in paths[n:]:
                click.echo(f"NOT REACHED: {later}")
            return results, paths[n:], signed
        status, problems, warnings = reproducer.check(path)
        if status.startswith("SIGNED"):
            signed.append(path)
        else:
            results.append((path, problems, warnings))
        _report(path, status, problems, warnings, in_actions)
    return results, [], signed


def _shard(value: str | None) -> tuple[int, int] | None:
    """``--shard I/N`` as ``(i, n)``, or ``None`` when it is not given.

    Args:
        value: The option's text, such as ``"2/5"``.

    Raises:
        click.BadParameter: The text is not ``I/N`` with ``1 <= I <= N``.

    Examples:
        >>> _shard("2/5"), _shard(None)
        ((2, 5), None)
    """
    if value is None:
        return None
    first, _, second = value.partition("/")
    if not (first.isdigit() and second.isdigit()) or not 1 <= int(first) <= int(second):
        raise click.BadParameter(f"{value!r} is not I/N with 1 <= I <= N", param_hint="--shard")
    return int(first), int(second)


def shard_of(paths: list[Path], i: int, n: int) -> list[Path]:
    """Shard ``i`` of ``n`` of ``paths``: every ``n``-th path in sorted order, from the ``i``-th.

    The shards of one list are disjoint and together hold every path, whatever order the
    paths come in (#13618).

    Args:
        paths: The chosen records.
        i: The shard, from 1.
        n: The number of shards.

    Returns:
        The shard's paths, in sorted order.

    Examples:
        >>> shard_of([Path(c) for c in "edcba"], 2, 2)
        [PosixPath('b'), PosixPath('d')]
    """
    return sorted(paths)[i - 1 :: n]


def _chosen_records(
    records, base_ref, sample, sample_date, wiki_dir, model_slugs: tuple[str, ...] = ()
) -> list[Path]:
    """Return the named records, then the branch's changes, then the day's sample.

    Args:
        records: Explicit record paths from the command line.
        base_ref: Git ref whose changed records to include.
        sample: Number of rotating sample records to include.
        sample_date: Date that selects the rotating sample, or ``None`` for today.
        wiki_dir: Registry wiki directory.
        model_slugs: Optional model-slug directories to filter the selected records by.
    """
    from datetime import UTC, datetime

    from openinterpretability.checking.checks import changed_records
    from openinterpretability.core.record_kinds import record_model_slug
    from openinterpretability.reproduction.reproduce import rotating_sample

    paths = list(records)
    if base_ref:
        paths += [p for p in changed_records(wiki_dir, base_ref) if p not in paths]
    if sample:
        day = (sample_date or datetime.now(UTC)).date()
        registry = sorted(experiments_dir(wiki_dir).rglob("*.json"))
        paths += [p for p in rotating_sample(registry, sample, day) if p not in paths]
    if model_slugs:
        wanted = set(model_slugs)
        paths = [p for p in paths if record_model_slug(p) in wanted]
    return paths


@dataclass
class _Reproducer:
    """Checks one record at a time, loading each pinned model once."""

    signers: object
    landed: dict  # record path -> when its signature landed (signing.landing_times)
    tolerance: object
    scan_corpora: dict[str, list[str]]  # documents by the SHA-256 of their corpus file
    allowed_models: tuple[str, ...]
    device: str
    corpus_given: bool = False  # --corpus given: warn for records it doesn't cover
    include_signed: bool = False
    measurements_only: bool = False  # for records from another protocol version
    errata: list = field(default_factory=list)  # wiki/errata.jsonl (core/errata.py)
    new: set = field(default_factory=set)  # resolved paths of records added since --base-ref
    base_ref: str = "HEAD"  # --base-ref: a new explanation record's pin must be in its history
    runners: dict[tuple, object] = field(default_factory=dict)

    def check(self, path: Path) -> tuple[str, list[str], list[str]]:  # long-function: imports
        """(status, mismatches, warnings) for the record at ``path``.

        Args:
            path: Path to the experiment, explanation, fix or circuit record JSON file.
        """
        from pydantic import ValidationError

        from openinterpretability.checking import signing
        from openinterpretability.core.schemas import AuditRecord
        from openinterpretability.reproduction import reproduce_policy as policy
        from openinterpretability.reproduction.reproduce import reproduce_record
        from openinterpretability.reproduction.reproduce_circuit import check_path as check_circuit
        from openinterpretability.reproduction.reproduce_circuit import is_circuit
        from openinterpretability.reproduction.reproduce_explanation import (
            check_path,
            is_explanation,
        )
        from openinterpretability.reproduction.reproduce_fix import check_path as check_fix
        from openinterpretability.reproduction.reproduce_fix import is_fix

        notes = []
        try:
            signer = signing.verify_record(path, self.signers, self.landed.get(path.resolve()))
        except signing.SignatureOutsideWindow as exc:
            signer, notes = None, [f"{exc}, so it is reproduced"]
        except signing.SignatureError as exc:
            return "FAILED", [str(exc)], []
        if signer and not self.include_signed:
            return f"SIGNED by {signer} (reproduction skipped)", [], []
        if is_explanation(path):  # #4793; a signed one skips like an experiment (#13618)
            status, problems, warnings = check_path(self, path)
            return status, problems, notes + warnings
        if is_fix(path):  # #13621; a signed one skips too, unless --include-signed
            status, problems, warnings = check_fix(self, path)
            return status, problems, notes + warnings
        if is_circuit(path):  # #4314
            status, problems, warnings = check_circuit(self, path)
            return status, problems, notes + warnings
        try:
            text = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: codec case
            record = AuditRecord.model_validate_json(text)
        except ValidationError:
            return "FAILED", ["invalid experiment record"], []
        record, aside = self.corrected(record, notes)
        if aside:
            return self.set_aside(path, aside, notes)
        if signer and (missing := policy.missing_local_weights_note(record)):
            return f"SIGNED by {signer} (reproduction skipped)", [], [*notes, missing]
        reason = self.refusal(record)
        if reason:
            return "FAILED", [reason], notes
        report = reproduce_record(
            record, self.runner(record), self.tolerance, path,
            self.scan_corpus(record, path, notes),
            measurements_only=self.measurements_only, scan_runner=self.runner(record, scan=True),
        )  # fmt: skip
        status = "FAILED" if report.mismatches else "REPRODUCED"
        return status, report.mismatches, notes + report.warnings

    def model_refusal(self, model: str, revision: str | None) -> str | None:
        """Why CI may not run ``model`` at ``revision``, or ``None``.

        Args:
            model: Hugging Face model identifier.
            revision: Pinned model revision hash or branch, or ``None``.
        """
        from openinterpretability.planning.planner import signed_models
        from openinterpretability.reproduction.model_revisions import unapproved_revision

        allowed = self.allowed_models
        if not allowed:
            return None
        if model in signed_models():
            why = "because CI doesn't run it ([tool.openinterpretability] signed_models)"
            return f"records of {model} must be signed (open-interpretability sign), {why}"
        if model not in allowed:
            return f"model {model} is not on the allow-list ({', '.join(allowed)})"
        return unapproved_revision(model, revision)  # not, say, a Hub pull request's weights

    def load(self, model: str, revision, dtype: str, attn):
        """The runner for ``model`` at ``revision`` in ``dtype``, loaded once.

        Drops cached runners for other models before loading a new one (#13472). That keeps
        multi-model runs from holding every model in memory at once.

        Args:
            model: Hugging Face model identifier.
            revision: Pinned model revision hash, or ``None``.
            dtype: Torch dtype string for model weights.
            attn: Attention implementation name, or ``None``.
        """
        import gc

        import torch

        from openinterpretability.cli import _load_runner

        key = (model, revision, dtype, attn)
        if key not in self.runners:
            stale = [other for other in self.runners if other[0] != model]
            if stale:
                for other in stale:
                    del self.runners[other]
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self.runners[key] = _load_runner(model, self.device, dtype, revision, attn)
        return self.runners[key]

    def scan_corpus(self, record, path: Path, notes: list[str]):
        """(documents, SHA-256) of the corpus that ``record`` scanned, if it is known here.

        Args:
            record: Experiment audit record to inspect.
            path: Record file path for rebuild hints.
            notes: Warning list to append to when no given corpus matches.
        """
        prov = record.submission.provenance
        if prov is None or prov.corpus_sample is None:
            return None
        if prov.corpus_sha256 in self.scan_corpora:
            return self.scan_corpora[prov.corpus_sha256], prov.corpus_sha256
        if self.corpus_given:
            notes.append(
                "no corpus given is the scan's, so its sample was not checked. "
                + _rebuild_hint(record, path)
            )
        return None

    def set_aside(self, path: Path, erratum: str, notes: list[str]):
        """The result for a record that ``erratum`` sets aside: skipped, unless it is new.

        An erratum describes records that landed before it. A new record that one covers
        copied its fields, and would skip the protocol and allow-list checks.

        Args:
            path: Path to the record file.
            erratum: Identifier of the erratum that sets the record aside.
            notes: Warning list to pass through in the result tuple.
        """
        if path.resolve() in self.new:
            return "FAILED", [f"a new record can't be set aside (erratum {erratum})"], notes
        return f"SET ASIDE by erratum {erratum} (reproduction skipped)", [], notes

    def corrected(self, record, notes: list[str]):
        """``record`` with its errata's edits, and the id of an erratum that sets it aside.

        A harness fix can change what a record reproduces to. Its erratum's edits give the
        corrected values, so those are the values to check.

        Args:
            record: Experiment audit record before errata edits.
            notes: Warning list to append applied erratum IDs to.
        """
        from openinterpretability.core.errata import apply_errata, covering

        found = covering(self.errata, record)
        aside = next((x.id for x in found if x.set_aside), None)
        if aside or not found:
            return record, aside
        notes.append(f"checked with the edits of erratum {', '.join(x.id for x in found)}")
        return apply_errata(record, found)[0], None

    def refusal(self, record) -> str | None:
        """Why ``record`` can't be reproduced here, or ``None``.

        Args:
            record: Experiment audit record to check against policy.
        """
        from openinterpretability.reproduction import reproduce_policy as policy
        from openinterpretability.reproduction.reproduce import check_protocol, pinned_environment

        model = record.submission.identifier.model_name
        reason = self.model_refusal(model, pinned_environment(record)[0])
        if reason is None and self.allowed_models and not policy.preset_dictionary(record):
            reason = f"its dictionary is not a preset's ({_DICTIONARIES})"
        if reason is None:
            reason = policy.missing_local_weights_note(record)
        if reason is None and not self.measurements_only:
            reason = check_protocol(record)
        return reason

    def runner(self, record, *, scan: bool = False):
        """The model to reproduce ``record``'s review with, or with ``scan``, its scan evidence.

        The scan evidence is reproduced in the dtype the scan pins (#3801). A 16-bit review
        is reproduced in float32 (``half_precision.reproduction_dtype``).

        Args:
            record: Experiment audit record naming the model and environment.
            scan: Load the runner in the scan's pinned dtype instead of float32.
        """
        from openinterpretability.harness.units import attn_implementation
        from openinterpretability.reproduction.half_precision import reproduction_dtype
        from openinterpretability.reproduction.reproduce import pinned_environment, scan_dtype

        model = record.submission.identifier.model_name
        revision, pinned = pinned_environment(record)
        dtype = scan_dtype(record) if scan else reproduction_dtype(pinned)
        if dtype == "auto":
            dtype = reproduction_dtype(pinned)
        return self.load(model, revision, dtype, attn_implementation(record.submission.identifier))


def _report(path: Path, status: str, problems, warnings, in_actions: bool) -> None:
    """One record's result, as GitHub Actions annotations when running there.

    Args:
        path: Path to the checked record.
        status: Reproduction outcome label.
        problems: Mismatch or error messages.
        warnings: Non-fatal warning messages.
        in_actions: Emit GitHub Actions annotation lines.
    """
    click.echo(f"{status}: {path}")
    for message in problems:
        click.echo(f"::error file={path}::{message}" if in_actions else f"  mismatch: {message}")
    for message in warnings:
        click.echo(f"::warning file={path}::{message}" if in_actions else f"  warning: {message}")


def _step_summary(path: str, summary: str, results, unreached=(), signed=()) -> None:
    """Append a Markdown reproduction summary to ``path``.

    Args:
        path: GitHub Actions step summary file path.
        summary: Headline summary text.
        results: List of ``(record_path, problems, warnings)`` tuples.
        unreached: Records skipped because the time budget ran out.
        signed: Signed records that skipped reproduction.
    """
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"### Reproduction\n\n{summary}\n\n")
        for record, problems, _ in results:
            fh.write(f"- {'❌' if problems else '✅'} `{record}`\n")
            fh.writelines(f"  - {message}\n" for message in problems)
        fh.writelines(f"- ✍️ `{record}` (signed, reproduction skipped)\n" for record in signed)
        fh.writelines(f"- ⏭️ `{record}` (not reached)\n" for record in unreached)


def _rebuild_hint(record, path: Path) -> str:
    """How to get the corpus that ``record`` scanned, from its source or the committed table.

    Args:
        record: Experiment audit record whose scan corpus failed to match.
        path: Record file path for the ``--same-as`` command hint.
    """
    from openinterpretability.corpora.corpus_rebuild import scanned_source

    try:
        scanned_source(record.submission)
    except ValueError as error:
        return f"Its corpus can't be rebuilt: {error}."
    return f"Rebuild it with `open-interpretability corpus --same-as {path} --out <file>`."
