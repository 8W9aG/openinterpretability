"""The null of the mutual test of sister heads (`open-interpretability head-sisters`, #7745).

pythia-70m has only 48 heads, so a mutual best match between two models can come by
chance. The null shifts the other model's rows inside each text
(:func:`.harness.head_sisters.shift_rows`), and takes the mutual test again. Each pair gets
a fixed number of seeded shifts, and the same shifts serve every head of the pair.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openinterpretability.crossmodel.head_sisters import HeadSisterRow, Measured


def source_of(row: HeadSisterRow) -> str:
    """The slug of the source model of ``row``: its slug without the layer and head.

    Args:
        row: A row.

    Returns:
        The model's slug, as in ``model_slug``.

    >>> from types import SimpleNamespace
    >>> source_of(SimpleNamespace(slug="EleutherAI--pythia-70m/L5/H5"))
    'EleutherAI--pythia-70m'
    """
    # A model slug has no "/", so split and rsplit, with any count, agree here.
    return row.slug.rsplit("/", 2)[0]  # pragma: no mutate, equivalent: see above


def null_seed(source: str, other: str) -> int:
    """The seed of a pair's shifts, so that a rerun draws the same ones.

    Args:
        source: The source model.
        other: The other model.

    Returns:
        A 64-bit seed.

    >>> null_seed("a", "b") == null_seed("a", "b") != null_seed("b", "a")
    True
    """
    digest = hashlib.sha256(f"open-interpretability head-sisters null {source} {other}".encode())
    return int.from_bytes(digest.digest()[:8])


def null_hits(a: Measured, b: Measured, shifts: int) -> list[list[int]]:
    """For each head of ``a``, the shifts in which it has a mutual best match in ``b``.

    Each shift turns ``b``'s rows inside each text (:func:`.shift_rows`). The same shifts
    serve every head of the pair, so the count of mutual heads in one shift is exact.

    Args:
        a: The source model's reading.
        b: The other model's reading.
        shifts: How many shifts.

    Returns:
        One list of shift indices per strength column of ``a``.

    >>> import torch
    >>> from openinterpretability.harness.sisters import Tokens
    >>> from openinterpretability.crossmodel.head_sisters import Measured
    >>> # One text of two rows. Each shift swaps them.
    >>> one =Measured("a", None, [Tokens([0, 1, 2], [1, 2, 3])], torch.eye(2), None, 1, 2)
    >>> null_hits(one, one, 2)
    [[0, 1], [0, 1]]
    """
    import torch

    from openinterpretability.harness import head_sisters as hs

    rows_a, rows_b = hs.paired_rows(a.tokens, b.tokens)
    s_a, s_b = a.strengths[rows_a], b.strengths[rows_b]
    sizes = hs.paired_sizes(a.tokens, b.tokens)
    generator = torch.Generator().manual_seed(null_seed(a.name, b.name))
    hits: list[list[int]] = [[] for _ in range(s_a.shape[1])]
    for shift in range(shifts):
        found = hs.mutual_heads(s_a, s_b[hs.shift_rows(sizes, generator)])
        for column in found.nonzero().flatten().tolist():
            hits[column].append(shift)
    return hits


@dataclass(frozen=True)
class PairNull:
    """One pair's mutual best matches, against the null of the mutual test.

    ``expected`` is the mean count of mutual heads over the shifts. ``p`` is the share of
    the shifts, with the observation counted as one more, whose count is at least
    ``mutual``.
    """

    source: str
    other: str
    heads: int
    mutual: int
    sisters: int
    expected: float
    p: float


def pair_null(rows: Sequence[HeadSisterRow]) -> list[PairNull]:
    """Each pair's count of mutual best matches, against its count in each shift.

    Only rows with a null count. A pair whose rows have different numbers of shifts uses
    the shifts that every row has.

    Args:
        rows: The rows (:func:`load_rows`).

    Returns:
        One :class:`PairNull` per pair, in the order of the rows.

    >>> pair_null([])
    []
    """
    groups: dict[tuple[str, str], list[HeadSisterRow]] = defaultdict(list)
    for row in rows:
        if row.null_shifts:
            groups[(source_of(row), row.other)].append(row)
    out = []
    for (source, other), group in groups.items():
        shifts = min(row.null_shifts for row in group)
        count = Counter(hit for row in group for hit in row.null_hits if hit < shifts)
        mutual = sum(row.mutual for row in group)
        above = sum(count[shift] >= mutual for shift in range(shifts))
        out.append(PairNull(
            source, other, len(group), mutual, sum(row.sister is not None for row in group),
            round(sum(count.values()) / shifts, 2), round((1 + above) / (1 + shifts), 4),
        ))  # fmt: skip
    return out
