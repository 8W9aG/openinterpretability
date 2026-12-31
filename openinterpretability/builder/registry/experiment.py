"""The kinds of unit the site shows, and one experiment as the site places it.

:mod:`openinterpretability.builder.registry.tree` groups these experiments into models, layers
and units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.builder.hrefs import experiment_href
from openinterpretability.builder.registry.significance import Significance
from openinterpretability.core.errata import AppliedEdit, Erratum
from openinterpretability.core.schemas import AuditRecord

if TYPE_CHECKING:
    from openinterpretability.builder.registry.standing import Standing

# What a unit page groups experiments under, per kind, and the prefix of a unit's label.
SIDES = {
    "mlp_neuron_pole": ("positive", "negative"),
    "attn_head": ("head",),
    "dictionary_feature": ("feature",),
    "superposition": ("superposition",),
}
LABEL_PREFIX = {
    "mlp_neuron_pole": "N",
    "attn_head": "H",
    "dictionary_feature": "F",
    "superposition": "S",
}
NOUNS = {
    "mlp_neuron_pole": "neuron",
    "attn_head": "head",
    "dictionary_feature": "feature",
    "superposition": "superposition",
}
NATIVE_KINDS = ("mlp_neuron_pole", "attn_head")  # the model's own units: claims, not baselines


def unit_side(ident) -> str:
    """What a unit page groups ``ident`` under: a neuron's pole, else the kind's one side.

    Args:
        ident: Unit identifier with ``kind`` and optional ``pole`` attributes.

    Returns:
        The neuron pole name when present, else the single side name for ``ident.kind``.

    Examples:
        >>> from types import SimpleNamespace
        >>> unit_side(SimpleNamespace(kind="mlp_neuron_pole", pole="positive"))
        'positive'
        >>> unit_side(SimpleNamespace(kind="attn_head", pole=None))
        'head'
    """
    return ident.pole or SIDES[ident.kind][0]


@dataclass
class Experiment:
    """One experiment, with what the site needs to place it."""

    record: AuditRecord
    sig: Significance
    id: str
    is_latest: bool  # newest experiment for this neuron pole
    reuses: str | None = None  # id of an earlier experiment with the same probe set
    # A SHA-256 of the submission without its provenance: equal for re-reviews of one
    # hypothesis. A hash, not the JSON itself, which held about 1 GiB in a build (#4652).
    claim: str = ""
    role: str = "current"  # what it counts for in the pole's standing (standing.ROLES)
    # Revision links (``supersedes``) point both ways, so keep them out of repr and ==.
    revises: Experiment | None = field(default=None, repr=False, compare=False)
    revised_by: list[Experiment] = field(default_factory=list, repr=False, compare=False)
    standing: Standing | None = field(default=None, repr=False, compare=False)  # its pole's
    errata: list[Erratum] = field(default_factory=list, repr=False, compare=False)  # covering it
    edits: list[AppliedEdit] = field(default_factory=list, repr=False, compare=False)  # theirs
    user: str | None = None  # who made it: its contributor, else its PR's author (users.py)
    # While a build holds the record slim (builder/archive/slim.py): its file, and whether the build
    # has scrubbed it. ``loaded`` is ``id()`` of the record as loaded, before its errata.
    source: Path | None = field(default=None, repr=False, compare=False)
    scrubbed: bool = field(default=False, repr=False, compare=False)
    loaded: int = field(default=0, repr=False, compare=False)
    # Trimmed readings for circuit pages only. Unit pages reload both fields in full.
    circuit_wiring: tuple[str, ...] = field(default=(), repr=False, compare=False)
    # For a slim record with no probe results (probe_facts.py, #4805): what the build read
    # from them as the record loaded. ``None`` when the record holds its probe results.
    reuse_key: str | None = field(default=None, repr=False, compare=False)
    tests: tuple[int, int] | None = field(default=None, repr=False, compare=False)

    @property
    def set_aside(self) -> bool:
        """Whether an erratum sets this experiment aside, so it counts toward no standing.

        Examples:
            >>> from types import SimpleNamespace
            >>> exp = Experiment(record=None, sig=None, id="e1", is_latest=True)
            >>> exp.set_aside
            False
            >>> exp.errata = [SimpleNamespace(set_aside=True)]
            >>> exp.set_aside
            True
        """
        return any(erratum.set_aside for erratum in self.errata)

    @property
    def independent(self) -> bool:
        """False when this re-measures an earlier experiment's probes.

        An example is a re-evaluation. The two are not independent evidence, and must not
        be counted twice.

        Examples:
            >>> Experiment(record=None, sig=None, id="e1", is_latest=True).independent
            True
            >>> Experiment(record=None, sig=None, id="e2", is_latest=True, reuses="e1").independent
            False
        """
        return self.reuses is None

    @property
    def side(self) -> str:
        """What the unit page groups the experiment under.

        That is a neuron experiment's pole, else ``head`` or ``feature``.

        Examples:
            >>> from types import SimpleNamespace
            >>> ident = SimpleNamespace(kind="mlp_neuron_pole", pole="negative")
            >>> rec = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
            >>> Experiment(record=rec, sig=None, id="e1", is_latest=True).side
            'negative'
        """
        return unit_side(self.record.submission.identifier)

    @property
    def anchor(self) -> str:
        """The experiment's old anchor on its unit's page, which now redirects to its page.

        Examples:
            >>> from types import SimpleNamespace
            >>> ident = SimpleNamespace(kind="mlp_neuron_pole", pole="positive")
            >>> rec = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
            >>> Experiment(record=rec, sig=None, id="e1", is_latest=True).anchor
            'positive-e1'
        """
        return f"{self.side}-{self.id}"

    @property
    def href(self) -> str:
        """The experiment's own page.

        Examples:
            >>> from types import SimpleNamespace
            >>> ident = SimpleNamespace(slug="gpt2/L0/N1-positive")
            >>> rec = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
            >>> Experiment(record=rec, sig=None, id="e1", is_latest=True).href
            'models/gpt2/L0/N1-positive/e1.html'
        """
        return experiment_href(self.record.submission.identifier.slug, self.id)

    @property
    def probe_set(self) -> str:
        """The experiment whose probes this one measured: re-measurements share it.

        Examples:
            >>> Experiment(record=None, sig=None, id="e1", is_latest=True).probe_set
            'e1'
            >>> Experiment(record=None, sig=None, id="e2", is_latest=True, reuses="e1").probe_set
            'e1'
        """
        return self.reuses or self.id

    @property
    def counts(self) -> bool:
        """Whether the pole's current status rests on this experiment.

        Examples:
            >>> Experiment(record=None, sig=None, id="e1", is_latest=True, role="current").counts
            True
            >>> Experiment(record=None, sig=None, id="e2", is_latest=False, role="earlier").counts
            False
        """
        return self.role in ("current", "standing_hypothesis")  # #4900: an earlier VERIFIED one
