"""The rows of the sister-neuron search, and the file that holds them.

:mod:`openinterpretability.crossmodel.sisters` writes the rows and exports every name here.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Literal

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.schemas import Pole
from openinterpretability.core.strict import StrictModel

DEFAULT_PATH = Path("docs/analyses/sister-neurons.jsonl")


class SisterMatch(StrictModel):
    """A pole of the other model, and how its activity correlates with the source pole's.

    ``back`` is its best partner among all of the source model's poles.
    """

    layer: int
    neuron_idx: int
    pole: Pole
    pearson: float
    back_slug: str
    back_pearson: float

    def slug(self, other: str) -> str:
        """This pole's slug in model ``other``.

        Args:
            other: Name of the matched model.

        Returns:
            The slug.

        Examples:
            >>> match = SisterMatch.model_construct(layer=2, neuron_idx=5, pole="positive")
            >>> match.slug("org/n")
            'org--n/L2/N5-positive'
        """
        return f"{model_slug(other)}/L{self.layer}/N{self.neuron_idx}-{self.pole}"


class SisterRow(StrictModel):
    """One VERIFIED pole against one other model.

    ``matches`` are its best-correlated poles there, strongest first. ``rotated`` is the
    best correlation that it reaches with a unit of a random rotation of the first
    match's layer. Rows since #8284 store ``rotated_estimate`` instead: the formula's
    estimate of that value (``harness/sister_reference.py``), which runs a little low.
    :attr:`reference` gives whichever the row has. ``tokens`` positions were paired.
    They are the share ``coverage`` of the source model's positions, with each text's
    first token left out.
    ``layers`` and ``other_layers`` are the two models' depths, so a pole's relative depth
    is known for a model the registry has no page for.
    ``rotation_seed`` is ``legacy`` on rows measured before #3699, else null (#9040).
    """

    slug: str
    other: str
    model_revision: str | None
    other_revision: str | None
    corpus: str
    corpus_sha256: str
    tokens: int
    coverage: float
    matches: list[SisterMatch]
    rotated: float | None = None
    rotated_estimate: float | None = None
    layers: int | None = None
    other_layers: int | None = None
    rotation_seed: Literal["legacy"] | None = None

    @property
    def reference(self) -> float:
        """The reference a sister must beat: the measured value, else the estimate.

        Examples:
            >>> SisterRow.model_construct(rotated=None, rotated_estimate=0.4).reference
            0.4
        """
        return self.rotated if self.rotated is not None else (self.rotated_estimate or 0.0)

    @property
    def estimated(self) -> bool:
        """Whether :attr:`reference` is the formula's estimate, not a measured rotation.

        Examples:
            >>> SisterRow.model_construct(rotated=None, rotated_estimate=0.4).estimated
            True
        """
        return self.rotated is None

    @property
    def top(self) -> SisterMatch | None:
        """The best match, or ``None`` when there are no matches.

        Examples:
            >>> SisterRow.model_construct(matches=[]).top is None
            True
        """
        return self.matches[0] if self.matches else None

    @property
    def mutual(self) -> bool:
        """The best match's own best partner is this pole.

        Examples:
            >>> match = SisterMatch.model_construct(back_slug="m/L0/N7-positive")
            >>> SisterRow.model_construct(slug="m/L0/N7-positive", matches=[match]).mutual
            True
        """
        return self.top is not None and self.top.back_slug == self.slug

    @property
    def sister(self) -> SisterMatch | None:
        """The best match, if it is mutual and beats the rotated reference.

        Examples:
            >>> match = SisterMatch.model_construct(back_slug="m/L0/N7-positive", pearson=0.9)
            >>> row = SisterRow.model_construct(slug=match.back_slug, matches=[match], rotated=0.4)
            >>> row.sister is match
            True
        """
        top = self.top
        return top if self.mutual and top.pearson > self.reference else None


def load_rows(path: Path | None = DEFAULT_PATH) -> dict[str, list[SisterRow]]:
    """Return rows in ``path`` grouped by pole slug, or an empty mapping if missing.

    Args:
        path: Path to the JSONL file, or ``None``.

    Returns:
        The rows by slug.

    Examples:
        >>> dict(load_rows(None))
        {}
    """
    out: dict[str, list[SisterRow]] = defaultdict(list)
    if path is None or not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = SisterRow.model_validate_json(line)
            out[row.slug].append(row)
    return out


def sort_rows(path: Path) -> None:
    """Rewrite ``path`` in a stable order, so reruns that append don't churn the diff.

    Args:
        path: Path to the JSONL file to sort in place.

    Examples:
        >>> path = getfixture("tmp_path") / "rows.jsonl"
        >>> path.touch()
        >>> sort_rows(path)
        >>> path.read_text()
        ''
    """
    rows = sorted(
        (r for rows in load_rows(path).values() for r in rows), key=lambda r: (r.slug, r.other)
    )
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
