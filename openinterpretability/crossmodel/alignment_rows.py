"""The rows of ``docs/analyses/dictionary-alignment.jsonl``: neuron poles against dictionaries.

:mod:`openinterpretability.crossmodel.crossref` measures and describes them.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from openinterpretability.core.strict import StrictModel

DEFAULT_PATH = Path("docs/analyses/dictionary-alignment.jsonl")


class LatentMatch(StrictModel):
    """One latent of a dictionary, and how well it aligns with the pole."""

    feature_idx: int
    cosine: float
    channel: str | None = None  # the neuron's read channel (gate, up, in), for a read


class AlignmentSide(StrictModel):
    """One side's best matches, by |cosine|.

    ``chance`` is what a random direction reaches. Also the share of the layer's neurons
    whose best match is weaker.
    """

    matches: list[LatentMatch]
    chance: float
    percentile: float


class AlignmentRow(StrictModel):
    """One pole against one dictionary.

    ``writes`` compares each latent's decoder row with the pole's write. + means that the
    latent writes what the pole writes. ``reads`` compares each latent's encoder with the
    neuron's reads. + means that the latent reads what raises the neuron's
    pre-activation. ``reads`` is ``None`` for a dictionary that doesn't read the MLP's
    input.
    """

    slug: str
    dictionary: str
    repo: str
    revision: str
    path: str
    model_revision: str | None
    writes: AlignmentSide
    reads: AlignmentSide | None = None


def load_rows(path: Path | None = DEFAULT_PATH) -> dict[str, list[AlignmentRow]]:
    """The rows in ``path`` by pole slug; empty if it doesn't exist.

    Args:
        path: JSONL file of :class:`AlignmentRow` records, or ``None`` for an empty result.

    Returns:
        Each pole's rows, keyed by its slug.

    Examples:
        >>> dict(load_rows(None))
        {}
    """
    out: dict[str, list[AlignmentRow]] = defaultdict(list)
    if path is None or not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = AlignmentRow.model_validate_json(line)
            out[row.slug].append(row)
    return out


def sort_rows(path: Path) -> None:
    """Rewrite ``path`` in a stable order, so reruns that append don't churn the diff.

    Args:
        path: JSONL file of alignment rows to sort by ``(slug, dictionary)``.

    Examples:
        >>> path = getfixture("tmp_path") / "rows.jsonl"
        >>> match = LatentMatch(feature_idx=5, cosine=0.5)
        >>> side = AlignmentSide(matches=[match], chance=0.1, percentile=0.9)
        >>> row = AlignmentRow(slug="m/L3/N7-positive", dictionary="d", repo="r", revision="v",
        ...                    path="p", model_revision=None, writes=side)
        >>> other = row.model_copy(update={"dictionary": "a"})
        >>> _ = path.write_text(row.model_dump_json() + "\\n" + other.model_dump_json())
        >>> sort_rows(path)
        >>> [r.dictionary for r in load_rows(path)[row.slug]]
        ['a', 'd']
    """
    rows = sorted(
        (r for rows in load_rows(path).values() for r in rows), key=lambda r: (r.slug, r.dictionary)
    )
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))


def layer_of(row: AlignmentRow) -> int:
    """The layer of the pole that ``row`` is about, read from its slug.

    Args:
        row: Alignment row whose pole slug contains the layer index.

    Returns:
        The layer's index.

    Examples:
        >>> from types import SimpleNamespace
        >>> layer_of(SimpleNamespace(slug="m/L3/N7-positive"))
        3
    """
    return int(row.slug.split("/L")[1].split("/")[0])
