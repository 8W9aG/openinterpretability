"""The units and the layers of the registry tree, which the site's pages read.

:mod:`openinterpretability.builder.registry.tree` builds them from the records and exports both
names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from openinterpretability.builder.registry.experiment import (
    LABEL_PREFIX,
    NATIVE_KINDS,
    NOUNS,
    SIDES,
    Experiment,
)

if TYPE_CHECKING:
    from openinterpretability.builder.registry.standing import Standing
    from openinterpretability.builder.registry.stopped import StoppedNeuron
    from openinterpretability.core.profiles import SuperpositionProfile


@dataclass
class UnitNode:
    """One unit with all of its experiments.

    The unit is a neuron (both poles), an attention head, a dictionary feature or a
    superposition. A neuron's ``part_of`` lists the superpositions that it is a member of
    (:mod:`openinterpretability.builder.registry.superpositions`).
    """

    model: str
    layer: int
    idx: int
    href: str
    kind: str = "mlp_neuron_pole"
    experiments: list[Experiment] = field(default_factory=list)
    dictionary: str | None = None  # a feature's dictionary
    standings: dict[str, Standing] = field(default_factory=dict)  # per pole (or head, feature)
    superposition_id: str | None = None  # a superposition's id
    members: list = field(default_factory=list)  # a superposition's members, by |weight|
    member_count: int = 0  # all of its members; ``members`` holds at most MEMBER_PAGES of them
    profile: SuperpositionProfile | None = None  # a superposition's, from its newest record
    part_of: list = field(default_factory=list, repr=False, compare=False)  # a neuron's

    @property
    def is_head(self) -> bool:
        """True for an attention head.

        Examples:
            >>> UnitNode("m", 5, 1, "", "attn_head").is_head
            True
        """
        return self.kind == "attn_head"

    @property
    def is_neuron(self) -> bool:
        """True for an MLP neuron.

        Examples:
            >>> UnitNode("m", 3, 7, "").is_neuron
            True
        """
        return self.kind == "mlp_neuron_pole"

    @property
    def is_feature(self) -> bool:
        """True for a dictionary feature.

        Examples:
            >>> UnitNode("m", 8, 40, "", "dictionary_feature").is_feature
            True
        """
        return self.kind == "dictionary_feature"

    @property
    def is_superposition(self) -> bool:
        """True for a superposition: a sparse direction over one layer's neurons.

        Examples:
            >>> UnitNode("m", 2, 0, "", "superposition").is_superposition
            True
        """
        return self.kind == "superposition"

    @property
    def is_native(self) -> bool:
        """True for a neuron or a head: a claim about the model's own units.

        Examples:
            >>> UnitNode("m", 5, 1, "", "attn_head").is_native
            True
            >>> UnitNode("m", 8, 40, "", "dictionary_feature").is_native
            False
        """
        return self.kind in NATIVE_KINDS

    @property
    def neuronpedia(self) -> str | None:
        """The feature's Neuronpedia page, where Neuronpedia hosts it; ``None`` otherwise.

        Examples:
            >>> UnitNode("m", 3, 7, "").neuronpedia is None
            True
        """
        from openinterpretability.crossmodel.crossref import latent_url

        if not self.is_feature or self.dictionary is None:
            return None
        return latent_url(self.dictionary, self.layer, self.idx)

    @property
    def sides(self) -> tuple[str, ...]:
        """The sides that the unit page groups experiments under.

        Examples:
            >>> UnitNode("m", 3, 7, "").sides
            ('positive', 'negative')
        """
        return SIDES[self.kind]

    @property
    def noun(self) -> str:
        """The unit's kind as a noun, for page text.

        Examples:
            >>> UnitNode("m", 5, 1, "", "attn_head").noun
            'head'
        """
        return NOUNS[self.kind]

    @property
    def label(self) -> str:
        """The unit within its layer, for example ``N7``, ``H3`` or ``S0123456789ab``.

        Examples:
            >>> UnitNode("m", 3, 7, "").label, UnitNode("m", 5, 1, "", "attn_head").label
            ('N7', 'H1')
        """
        return f"{LABEL_PREFIX[self.kind]}{self.superposition_id or self.idx}"

    @property
    def verified(self) -> bool:
        """True when any side of the unit stands VERIFIED.

        Examples:
            >>> from types import SimpleNamespace
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> UnitNode("m", 3, 7, "", standings=verified).verified
            True
            >>> UnitNode("m", 3, 7, "").verified
            False
        """
        return any(s.verified for s in self.standings.values())

    @property
    def top(self) -> Experiment:
        """The most conclusive experiment.

        Examples:
            >>> UnitNode("m", 3, 7, "", experiments=["strong", "weak"]).top
            'strong'
        """
        return self.experiments[0]


@dataclass
class LayerNode:
    """One layer of a model, with its studied units."""

    model: str
    layer: int
    href: str
    units: list[UnitNode] = field(default_factory=list)  # neurons, heads, features, superpositions
    stopped: list[StoppedNeuron] = field(default_factory=list)  # by index
    members: list[UnitNode] = field(default_factory=list)  # member neurons with no experiment

    @property
    def studied(self) -> int:
        """Studied neurons: those with an experiment, and those whose scans all stopped.

        Examples:
            >>> layer = LayerNode("m", 3, "", units=[UnitNode("m", 3, 7, "")], stopped=["N9"])
            >>> layer.studied
            2
        """
        return len(self.neurons) + len(self.stopped)

    @property
    def neurons(self) -> list[UnitNode]:
        """The layer's studied neurons.

        Examples:
            >>> layer = LayerNode("m", 3, "", units=[UnitNode("m", 3, 7, "")])
            >>> [unit.label for unit in layer.neurons]
            ['N7']
        """
        return [u for u in self.units if u.is_neuron]

    @property
    def heads(self) -> list[UnitNode]:
        """The layer's studied heads.

        Examples:
            >>> layer = LayerNode("m", 3, "", [UnitNode("m", 3, 1, "", "attn_head")])
            >>> [unit.label for unit in layer.heads]
            ['H1']
        """
        return [u for u in self.units if u.is_head]

    @property
    def features(self) -> list[UnitNode]:
        """The layer's studied dictionary features.

        Examples:
            >>> layer = LayerNode("m", 3, "", [UnitNode("m", 3, 4, "", "dictionary_feature")])
            >>> [unit.label for unit in layer.features]
            ['F4']
        """
        return [u for u in self.units if u.is_feature]

    @property
    def pages(self) -> list[UnitNode]:
        """The layer's units with a page: its units, then its member neurons with no experiment.

        Examples:
            >>> layer = LayerNode("m", 3, "", units=[UnitNode("m", 3, 7, "")],
            ...                   members=[UnitNode("m", 3, 9, "")])
            >>> [unit.label for unit in layer.pages]
            ['N7', 'N9']
        """
        return [*self.units, *self.members]

    @property
    def superpositions(self) -> list[UnitNode]:
        """The layer's studied superpositions.

        Examples:
            >>> layer = LayerNode("m", 3, "", [UnitNode("m", 3, 0, "", "superposition")])
            >>> len(layer.superpositions)
            1
        """
        return [u for u in self.units if u.is_superposition]

    @property
    def member_only(self) -> int:
        """Neurons studied only as members of a superposition: no experiment, no stopped scan.

        Examples:
            >>> layer = LayerNode("m", 3, "", members=[UnitNode("m", 3, 9, "")])
            >>> layer.member_only
            1
        """
        stopped = {s.idx for s in self.stopped}
        return sum(n.idx not in stopped for n in self.members)

    @property
    def neurons_studied(self) -> int:
        """Studied neurons, with those studied only as members of a superposition.

        Examples:
            >>> layer = LayerNode("m", 3, "", units=[UnitNode("m", 3, 7, "")],
            ...                   members=[UnitNode("m", 3, 9, "")])
            >>> layer.neurons_studied
            2
        """
        return self.studied + self.member_only

    @property
    def experiments(self) -> int:
        """Experiments on the layer's units.

        Examples:
            >>> layer = LayerNode("m", 3, "", [UnitNode("m", 3, 7, "", experiments=["e1", "e2"])])
            >>> layer.experiments
            2
        """
        return sum(len(n.experiments) for n in self.units)

    @property
    def verified(self) -> int:
        """Neurons with a verified pole.

        Examples:
            >>> from types import SimpleNamespace
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", standings=verified)
            >>> LayerNode("m", 3, "", units=[unit]).verified
            1
        """
        return sum(n.verified for n in self.neurons)

    @property
    def verified_heads(self) -> int:
        """Heads with a VERIFIED standing.

        Examples:
            >>> from types import SimpleNamespace
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", "attn_head", standings=verified)
            >>> LayerNode("m", 3, "", units=[unit]).verified_heads
            1
        """
        return sum(n.verified for n in self.heads)

    @property
    def verified_features(self) -> int:
        """Dictionary features with a VERIFIED standing.

        Examples:
            >>> from types import SimpleNamespace
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", "dictionary_feature", standings=verified)
            >>> LayerNode("m", 3, "", units=[unit]).verified_features
            1
        """
        return sum(n.verified for n in self.features)

    @property
    def verified_superpositions(self) -> int:
        """Superpositions with a VERIFIED standing.

        Examples:
            >>> from types import SimpleNamespace
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", "superposition", standings=verified)
            >>> LayerNode("m", 3, "", units=[unit]).verified_superpositions
            1
        """
        return sum(n.verified for n in self.superpositions)
