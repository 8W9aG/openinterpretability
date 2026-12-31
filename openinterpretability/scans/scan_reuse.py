"""Reuse an earlier record's scan when a new audit would scan the same thing (issue #7392).

A revise draw scans the unit of the record that it revises, often on the same corpus. If
the unit, the model revision, the corpus and the scan options are all the same, the scan
gives the same evidence. Then ``audit --reuse-scan <record>`` doesn't scan again. It
rebuilds the :class:`~openinterpretability.core.schemas.ScanEvidence` from the record's
submission, with the record's provenance. The provenance drops the record's costs:
they are what the earlier experiment spent, and this one spends no scan.

The reused evidence becomes the input of a new experiment, and records come from any
contributor. So only evidence that the registry has verified is reused (#7729): a record
that an allowed signer signed, as ``origin/main`` lists them (:mod:`.signing`). The record
must also name its corpus sample. Any other record is scanned again.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.scans.evidence import ScanRequest


def reuse_scan(reuse_file: Path, request: ScanRequest, runner):
    """Return the scan evidence of the record at ``reuse_file``, if it is ``request``'s scan.

    Prints whether it reused the scan, or what differs.

    Args:
        reuse_file: The archived record (``wiki/experiments/<slug>/<id>.json``).
        request: The scan that the audit would run.
        runner: The loaded model, which gives the model revision.

    Returns:
        The record's ``ScanEvidence``, or None when the audit must scan.

    Raises:
        click.BadParameter: ``reuse_file`` is not an audit record.
    """
    from openinterpretability.core.schemas import AuditRecord, ScanEvidence

    try:
        record = AuditRecord.model_validate_json(reuse_file.read_text())
    except ValueError as exc:
        raise click.BadParameter(f"not an audit record: {exc}", param_hint="--reuse-scan") from exc
    submission = record.submission
    reason = _difference(submission, request, runner) or _unverified(reuse_file)
    if reason is not None:
        click.echo(f"Scanning again: {reason}.", err=True)
        return None
    # A submission does not keep every evidence field: the weak-band sample stays empty. The
    # near misses are mined again after this (``near_misses.with_near_misses``).
    fields = {
        name: getattr(submission, name)
        for name in ScanEvidence.model_fields
        if name in type(submission).model_fields
    }
    fields["provenance"] = submission.provenance.model_copy(update={"costs": None})
    click.echo(f"Reused the scan of {reuse_file}.", err=True)
    return ScanEvidence(**fields)


def _difference(submission, request: ScanRequest, runner) -> str | None:
    """The first way in which ``submission``'s scan differs from ``request``, or None.

    Args:
        submission: The record's submission, with the scan's evidence and provenance.
        request: The scan that the audit would run.
        runner: The loaded model.
    """
    prov = submission.provenance
    if prov is None:
        return "the record has no provenance"
    unit = _unit(request, runner)
    if unit != submission.identifier.slug:
        return f"the record is on {submission.identifier.slug}, not {unit}"
    checks = (
        ("model revision", prov.model_revision, _revision(runner)),
        ("corpus", prov.corpus_sha256, _corpus_sha(request)),
        ("corpus sample", _sample(prov.corpus_sample), _wanted_sample(request)),
        ("windows", (prov.snippet_tokens, prov.snippet_stride), _windows(request)),
        ("dtype", prov.dtype, request.dtype),
        ("claim", submission.claim, "inverse" if request.inverse else "detector"),
        ("harness version", prov.harness_version, _harness_version()),
    )
    for name, recorded, wanted in checks:
        if recorded != wanted:
            return f"the {name} differs (record {recorded!r}, this scan {wanted!r})"
    if not _same_top_k(len(submission.top_examples), request.top_k):
        return f"the record has {len(submission.top_examples)} top examples, not {request.top_k}"
    if prov.corpus_sample is None:  # nothing names the documents that the scan read (#7729)
        return "the record has no corpus sample"
    if prov.model_revision is None:  # an unpinned model can change under the same name
        return "the record does not pin the model revision"
    return None


def _unverified(record_path: Path) -> str | None:
    """Why the record's evidence isn't verified, or None when an allowed signer signed it.

    Args:
        record_path: The archived record. Its signature is ``<record>.sig`` beside it.
    """
    from openinterpretability.checking import signing

    try:
        if signing.verify_record(record_path, _trusted_signers()):
            return None
    except signing.SignatureError as exc:  # a bad signature, or a key outside its window
        return f"its signature does not verify: {exc}"
    return "the record is not signed by an allowed signer"


def _trusted_signers() -> str:
    """The allowed signers as ``origin/main`` lists them, so a branch can't add its own key."""
    from openinterpretability.checking import signing

    return signing.allowed_signers_text(base_ref="origin/main")


def _same_top_k(kept: int, top_k: int) -> bool:
    """Whether a scan that kept ``kept`` top examples could have run with ``top_k``.

    A scan keeps ``top_k`` examples, or fewer when the corpus has fewer distinct ones. The
    record does not store ``top_k``. So a record with fewer examples matches only the
    default, which every drawn audit uses.

    Args:
        kept: The record's number of top examples.
        top_k: The audit's ``--top-k``.
    """
    from openinterpretability.scans.audit_options import DEFAULT_TOP_K

    return kept == top_k or (kept < top_k == DEFAULT_TOP_K)


def _unit(request: ScanRequest, runner) -> str:
    """The slug of the unit that ``request`` scans.

    Args:
        request: A scan of a chosen unit.
        runner: The loaded model.
    """
    from openinterpretability.harness.dictionaries import dictionary_spec
    from openinterpretability.scans.evidence import pick_unit

    spec = dictionary_spec(request.dictionary) if request.unit == "feature" else None
    return pick_unit(runner, request, spec)[0].slug


def _revision(runner) -> str | None:
    """The revision of the loaded model, as a scan's provenance records it.

    Args:
        runner: The loaded model.
    """
    from openinterpretability.harness.environment import run_environment

    return run_environment(runner).model_revision


def _corpus_sha(request: ScanRequest) -> str:
    """The SHA-256 of the corpus that ``request`` scans.

    Args:
        request: The scan.
    """
    from openinterpretability.scans.evidence import read_corpus

    return read_corpus(request.corpus)[2]


def _sample(sample) -> tuple[int, int] | str:
    """A recorded corpus sample as (budget, seed); ``"whole"`` for the whole corpus.

    Args:
        sample: The provenance's ``corpus_sample``, or None.
    """
    return "whole" if sample is None else (sample.max_tokens, sample.seed)


def _wanted_sample(request: ScanRequest) -> tuple[int, int] | str:
    """The corpus sample of ``request``, in the form of :func:`_sample`.

    Args:
        request: The scan.
    """
    return (request.max_tokens, request.sample_seed) if request.max_tokens else "whole"


def _windows(request: ScanRequest) -> tuple[int | None, int | None]:
    """(window, stride) as a scan of ``request`` records them; (None, None) when whole.

    Args:
        request: The scan.
    """
    from openinterpretability.harness.scan import default_stride

    window = request.window_tokens
    if window is None:
        return None, None
    return window, request.stride or default_stride(window)


def _harness_version() -> str:
    """The version of this harness, as a scan's provenance records it."""
    from openinterpretability import __version__

    return __version__
