"""Remove personal data and taken-down text from the registry's records, for the site.

Records keep their text unchanged, because experiments study this text, and records are
signed. Only the build's output changes. :mod:`labinacan.site.pii` does the redaction.
This module applies it to the registry's records, their attribution and their errata.

It also tells the redaction core this project's settings. The matches of each text are
kept on disk, in ``$XDG_CACHE_HOME/openinterpretability/pii``
(``$OPENINTERPRETABILITY_PII_CACHE`` moves it, and ``off`` turns it off).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace as dc_replace
from typing import Any

from labinacan.site import pii
from labinacan.site.pii import REMOVED_TOKEN, redact_text, scrub, scrub_field
from pydantic import ValidationError

from openinterpretability.builder.archive.packed_record import PackedRecord
from openinterpretability.core.analysis.confounds import PII_DETECTOR
from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.core.schemas import AuditRecord

CACHE_ENV = "OPENINTERPRETABILITY_PII_CACHE"
pii.configure(lambda: cache_root(CACHE_ENV, "pii"), PII_DETECTOR)  # #6628


def _scrub_attribution(submission):
    """Remove attribution tokens that a match touched in the top example they come from.

    Attribution stores loose tokens, so the search cannot read them as one text.

    Args:
        submission: A scrubbed submission whose ``input_attribution`` tokens are aligned with
            its already-scrubbed ``top_examples``.
    """
    attribution = submission.input_attribution
    if attribution is None:
        return submission

    def at(context, offset: int, token: str) -> str:
        """Replace ``token`` with :data:`REMOVED_TOKEN` if that position was scrubbed.

        Args:
            context: One attribution context naming its source top example.
            offset: Signed token offset from ``max_token_index`` in that example.
            token: The original attribution token at ``offset``.
        """
        if context.example >= len(submission.top_examples):
            return token
        example = submission.top_examples[context.example]
        # Mirror redaction from top_examples: loose attribution tokens lack text context for PII.
        position = example.max_token_index + offset
        removed = 0 <= position < len(example.tokens) and example.tokens[position] == REMOVED_TOKEN
        return REMOVED_TOKEN if removed else token

    examples = [
        context.model_copy(
            update={
                "peak_token": at(context, 0, context.peak_token),
                "top": [
                    t.model_copy(update={"token": at(context, t.offset, t.token)})
                    for t in context.top
                ],
            }
        )
        for context in attribution.examples
    ]
    return submission.model_copy(
        update={"input_attribution": attribution.model_copy(update={"examples": examples})}
    )


def scrub_errata(errata: Sequence[Any], edits: Sequence[Any]) -> tuple[list, list]:
    """Return what a page shows of its errata, with personal data and taken-down text removed.

    An edit to a token list (a path that ends in ``.tokens``) gets the joined search of
    :func:`redact_tokens`.

    Args:
        errata: :class:`openinterpretability.core.errata.Erratum` notes whose title and bug text
            are redacted.
        edits: :class:`openinterpretability.core.errata.AppliedEdit` items whose ``before`` and
            ``after`` text fields are scrubbed.

    Returns:
        Tuple ``(notes, changes)`` holding redacted copies of ``errata`` and ``edits``.
    """
    notes = [
        e.model_copy(update={"title": redact_text(e.title), "bug": redact_text(e.bug)})
        for e in errata
    ]
    changes = [
        dc_replace(
            d,
            before=scrub_field(d.path.rpartition(".")[2], d.before),
            after=scrub_field(d.path.rpartition(".")[2], d.after),
        )
        for d in edits
    ]
    return notes, changes


def scrub_experiments(experiments: Sequence[Any]) -> None:
    """Scrub, in place, what each experiment's page shows: its record and its errata notes.

    Args:
        experiments: :class:`openinterpretability.builder.registry.tree.Experiment` nodes to
            scrub in place.
    """
    for e in experiments:
        e.record = scrub_record(e.record)
        e.scrubbed = True  # a full record loaded later is scrubbed too (builder/archive/slim.py)
        e.errata, e.edits = scrub_errata(e.errata, e.edits)


def scrub_record(record: AuditRecord) -> AuditRecord:
    """Return a copy of ``record`` to publish, with personal data removed from all its text.

    The copy reaches every page and the Parquet export, including fields added later. Call
    this after computing anything from probe text. The record on disk does not change.

    Args:
        record: The audit record to copy and redact for site output.

    Returns:
        Redacted copy of ``record`` with personal data removed from text and attribution tokens.
    """
    if isinstance(record, PackedRecord):
        original = record.unpack()
        clean = scrub_record(original)
        if clean == original:
            return record
        packed = PackedRecord.pack(clean)
        try:
            packed.unpack()
        except ValidationError:
            # A valid display can fail submission checks, for example when redaction
            # makes two distinct counterfactual prompts equal. Keep that view as is.
            return clean
        return packed
    scrubbed = scrub(record)
    return scrubbed.model_copy(update={"submission": _scrub_attribution(scrubbed.submission)})
