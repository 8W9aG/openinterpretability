"""Labelled character spans of a document, and the label that each token takes from them.

:mod:`openinterpretability.harness.scanning.annotations` reads them and exports every name here.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Protocol

from openinterpretability.core.analysis.confounds import NO_MATCH


@dataclass(frozen=True)
class Span:
    """Characters [start, end) of a document carry ``label``."""

    start: int
    end: int
    label: str


class Tagger(Protocol):
    """Anything that labels character spans of a document, under one label set's name."""

    name: str  # the label set's name in the record (``"language"``)

    def spans(self, doc: int, text: str) -> list[Span]:
        """The labelled spans of document ``doc``, whose text is ``text``.

        Args:
            doc: Document index in the scan corpus.
            text: Full text of the document.
        """
        ...


@dataclass(frozen=True)
class DocumentLabels:
    """One label per document, known in advance (a corpus field such as ``lang``)."""

    name: str
    labels: Sequence[str | None]

    def spans(self, doc: int, text: str) -> list[Span]:
        """One span over the whole text, or none when the document has no label.

        Args:
            doc: Document index in the scan corpus.
            text: Full text of the document.

        Returns:
            The span, in a list.

        Examples:
            >>> DocumentLabels("language", ["fr", None]).spans(0, "Bonjour")
            [Span(start=0, end=7, label='fr')]
            >>> DocumentLabels("language", ["fr", None]).spans(1, "???")
            []
        """
        label = self.labels[doc]
        return [] if label is None else [Span(0, len(text), label)]


@dataclass(frozen=True)
class MatchTagger:
    """Label what ``find`` matches in a document, and every other character ``NO_MATCH``."""

    name: str
    find: Callable[[str], Sequence[tuple[int, int, str]]]

    def spans(self, doc: int, text: str) -> list[Span]:  # noqa: ARG002
        # ``doc`` is in every tagger's signature: the document taggers read it.
        """The matches, then the gaps, so a token half in a match takes the match's label.

        Args:
            doc: Document index in the scan corpus (unused by pattern taggers).
            text: Full text of the document to scan for matches.

        Returns:
            The spans.

        Examples:
            >>> tagger = MatchTagger("number", lambda text: [(2, 4, "year")])
            >>> [(s.start, s.end, s.label == NO_MATCH) for s in tagger.spans(0, "in 99 AD")]
            [(2, 4, False), (0, 2, True), (4, 8, True)]
        """
        matches = self.find(text)
        spans = [Span(start, end, label) for start, end, label in matches]
        position = 0
        for start, end, _ in matches:
            if start > position:
                spans.append(Span(position, start, NO_MATCH))
            position = max(position, end)
        if position < len(text):
            spans.append(Span(position, len(text), NO_MATCH))
        return spans


def align(offsets: Sequence[tuple[int, int]], spans: Sequence[Span]) -> list[str | None]:
    """Return each token's label: that of the span that covers most of its characters.

    The first span wins a tie. ``None`` when no span covers the token. Tokens with no
    characters (special tokens) are unlabelled.

    Args:
        offsets: ``(start, end)`` character offsets for each token in the document.
        spans: Labelled character spans of the document.

    Returns:
        One label or ``None`` for each token.

    Examples:
        >>> align([(0, 0), (0, 3), (3, 8)], [Span(0, 4, "a"), Span(4, 8, "b")])
        [None, 'a', 'b']
    """
    # A document has about as many syntax spans as tokens, so reading every span for every
    # token is too slow. The spans are sorted by start. A walk back from the token's end
    # stops when no earlier span reaches past the token's start.
    order = sorted(range(len(spans)), key=lambda i: spans[i].start)
    starts = [spans[i].start for i in order]
    ends = (spans[i].end for i in order)
    reach = list(accumulate(ends, max))  # pragma: no mutate, equivalent: pruning only
    n = len(spans)
    out: list[str | None] = []
    for start, end in offsets:
        best, most = None, 0
        for i in range(bisect_left(starts, end) - 1, -1, -1):
            if reach[i] <= start:  # pragma: no mutate, equivalent: pruning only
                break  # pragma: no mutate, equivalent: pruning only
            span = spans[order[i]]
            overlap = min(end, span.end) - max(start, span.start)
            key = overlap * n - order[i]
            if key > most:
                best, most = span.label, key
        out.append(best)
    return out
