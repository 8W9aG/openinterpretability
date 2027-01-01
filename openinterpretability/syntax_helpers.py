"""Private offset, encoding, and span helpers for :mod:`openinterpretability.syntax`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import accumulate, groupby

from openinterpretability.harness.scanning.annotations import Span

DEFAULT_INDENT = 4  # the columns of one level, in a document whose lines don't show it


def _char_offsets(text: str) -> list[int]:
    """Return the map from each UTF-8 byte offset of ``text`` to its character offset.

    Args:
        text: Input string to map UTF-8 byte offsets for.
    """
    if text.isascii():
        return list(range(len(text) + 1))
    widths = (1 if c < "\x80" else 2 if c < "ࠀ" else 3 if c < "\U00010000" else 4 for c in text)
    out = []
    for i, width in enumerate(widths):
        out += [i] * width
    return [*out, len(text)]


def _encode(text: str) -> bytes:
    """UTF-8 of ``text``. A corpus's JSON can hold a lone surrogate, so this keeps it.

    Args:
        text: Input string to encode as UTF-8 bytes.
    """
    return text.encode(errors="surrogatepass")


def _indent_unit(widths: Sequence[int]) -> int:
    """Return the columns of one level: the most frequent step between indented lines.

    Lines' first indents can mislead. A `` * `` comment line has one space, and is not a
    level. So this takes the step that the lines repeat most. ``DEFAULT_INDENT`` if there
    is no step.

    Args:
        widths: Leading space counts of non-blank, space-indented lines.
    """
    steps = Counter(
        widths[i + 1] - widths[i] for i in range(len(widths) - 1) if widths[i + 1] > widths[i]
    )
    return steps.most_common()[0][0] if steps else DEFAULT_INDENT


def _runs(labels: Sequence[str]) -> list[Span]:
    """Join neighbouring characters of one label into spans.

    Args:
        labels: Sequence of per-character labels to group.
    """
    lengths = [(label, len(list(run))) for label, run in groupby(labels)]
    ends = list(accumulate(n for _, n in lengths))
    return [Span(ends[i] - n, ends[i], label) for i, (label, n) in enumerate(lengths)]
