"""One model of the registry tree, with its counts over every layer.

:mod:`openinterpretability.builder.registry.tree` builds it from the records and exports it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openinterpretability.builder.registry.unit_nodes import LayerNode


@dataclass
class ModelNode:
    """One model, with its studied layers."""

    name: str
    slug: str
    n_layers: int
    href: str
    mlp_width: int | None = None  # neurons per layer; None when no record says
    layers: list[LayerNode] = field(default_factory=list)

    @property
    def neurons(self) -> int:
        """Studied neurons over every layer, including those whose scans all stopped.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> unit = UnitNode("m", 3, 7, "")
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).neurons
            1
        """
        return sum(layer.studied for layer in self.layers)

    @property
    def heads(self) -> int:
        """Studied heads over every layer.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> unit = UnitNode("m", 3, 7, "", "attn_head")
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).heads
            1
        """
        return sum(len(layer.heads) for layer in self.layers)

    @property
    def verified_heads(self) -> int:
        """VERIFIED heads over every layer.

        Examples:
            >>> from types import SimpleNamespace
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", "attn_head", standings=verified)
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).verified_heads
            1
        """
        return sum(layer.verified_heads for layer in self.layers)

    @property
    def features(self) -> int:
        """Studied dictionary features over every layer.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> unit = UnitNode("m", 3, 7, "", "dictionary_feature")
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).features
            1
        """
        return sum(len(layer.features) for layer in self.layers)

    @property
    def verified_features(self) -> int:
        """VERIFIED dictionary features over every layer.

        Examples:
            >>> from types import SimpleNamespace
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", "dictionary_feature", standings=verified)
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).verified_features
            1
        """
        return sum(layer.verified_features for layer in self.layers)

    @property
    def superpositions(self) -> int:
        """Studied superpositions over every layer.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> unit = UnitNode("m", 3, 7, "", "superposition")
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).superpositions
            1
        """
        return sum(len(layer.superpositions) for layer in self.layers)

    @property
    def verified_superpositions(self) -> int:
        """VERIFIED superpositions over every layer.

        Examples:
            >>> from types import SimpleNamespace
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", "superposition", standings=verified)
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).verified_superpositions
            1
        """
        return sum(layer.verified_superpositions for layer in self.layers)

    @property
    def member_only(self) -> int:
        """Neurons studied only as members of a superposition, over every layer.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> layer = LayerNode("m", 3, "", members=[UnitNode("m", 3, 9, "")])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).member_only
            1
        """
        return sum(layer.member_only for layer in self.layers)

    @property
    def neurons_studied(self) -> int:
        """Studied neurons, with those studied only as members of a superposition.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> studied, member = UnitNode("m", 3, 7, ""), UnitNode("m", 3, 9, "")
            >>> layer = LayerNode("m", 3, "", units=[studied], members=[member])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).neurons_studied
            2
        """
        return self.neurons + self.member_only

    @property
    def experiments(self) -> int:
        """Experiments over every layer.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> unit = UnitNode("m", 3, 7, "", experiments=["e1", "e2"])
            >>> ModelNode("m", "m", 12, "", layers=[LayerNode("m", 3, "", [unit])]).experiments
            2
        """
        return sum(layer.experiments for layer in self.layers)

    @property
    def verified(self) -> int:
        """Neurons with a VERIFIED pole, over every layer.

        Examples:
            >>> from types import SimpleNamespace
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> verified = {"positive": SimpleNamespace(verified=True)}
            >>> unit = UnitNode("m", 3, 7, "", standings=verified)
            >>> layer = LayerNode("m", 3, "", [unit])
            >>> ModelNode("m", "m", 12, "", layers=[layer]).verified
            1
        """
        return sum(layer.verified for layer in self.layers)

    @property
    def total_neurons(self) -> int | None:
        """Every MLP neuron in the model, or ``None`` when no record gives the width.

        Examples:
            >>> ModelNode("m", "m", 12, "", mlp_width=100).total_neurons
            1200
            >>> ModelNode("m", "m", 12, "").total_neurons is None
            True
        """
        return self.n_layers * self.mlp_width if self.mlp_width else None

    @property
    def coverage(self) -> float | None:
        """Share of the model's neurons that are studied (see :attr:`neurons`).

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> layer = LayerNode("m", 3, "", [UnitNode("m", 3, 7, "")])
            >>> ModelNode("m", "m", 5, "", mlp_width=10, layers=[layer]).coverage
            0.02
        """
        return self.neurons / self.total_neurons if self.total_neurons else None

    @property
    def verified_share(self) -> float | None:
        """Share of the model's neurons with a verified pole.

        Examples:
            >>> ModelNode("m", "m", 5, "", mlp_width=10).verified_share
            0.0
        """
        return self.verified / self.total_neurons if self.total_neurons else None

    def layer_counts(self) -> list[int]:
        """Studied neurons per layer index, including unstudied layers (0).

        Returns:
            The count of each layer, from layer 0.

        Examples:
            >>> from openinterpretability.builder.registry.unit_nodes import UnitNode
            >>> layer = LayerNode("m", 1, "", [UnitNode("m", 1, 7, "")])
            >>> ModelNode("m", "m", 3, "", layers=[layer]).layer_counts()
            [0, 1, 0]
        """
        counts = {layer.layer: layer.studied for layer in self.layers}
        return [counts.get(i, 0) for i in range(self.n_layers)]
