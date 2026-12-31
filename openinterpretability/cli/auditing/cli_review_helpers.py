"""Private helpers for :mod:`openinterpretability.cli.auditing.cli_review`."""

from __future__ import annotations

from pathlib import Path

import click


def _load_review_target(
    audit_file: Path | None,
    evidence_file: Path | None,
    hypothesis_file: Path | None,
    emit_prompt: Path | None,
):
    """Load the submission from ``audit_file``, or from ``evidence_file`` and ``hypothesis_file``.

    Draft inputs are allowed only with ``--emit-prompt``, for a pre-submission mock review
    (#9212).

    Args:
        audit_file: Submission or archived record path, or ``None``.
        evidence_file: Scan evidence path for a mock review prompt, or ``None``.
        hypothesis_file: Hypothesis draft path for a mock review prompt, or ``None``.
        emit_prompt: Prompt output path, or ``None``.

    Returns:
        A :class:`~openinterpretability.core.schemas.NeuronAuditSubmission`.

    Raises:
        click.UsageError: When input options are missing, mixed or used without ``--emit-prompt``.
    """
    from openinterpretability.cli.auditing.cli_review import load_submission
    from openinterpretability.sessions.mock_review import load_draft_submission

    has_draft = evidence_file is not None or hypothesis_file is not None
    if audit_file is not None and has_draft:
        raise click.UsageError("Use --audit-file alone, or --evidence with --hypothesis, not both.")
    if audit_file is not None:
        return load_submission(audit_file)
    if evidence_file is None or hypothesis_file is None:
        raise click.UsageError(
            "Give --audit-file, or give --evidence and --hypothesis with --emit-prompt."
        )
    if emit_prompt is None:
        raise click.UsageError("--evidence and --hypothesis are only for --emit-prompt.")
    return load_draft_submission(evidence_file, hypothesis_file)
