"""What defines the strength of a unit that is not a neuron pole.

For an attention head it is the head's mean output. For a dictionary feature it is the
dictionary. For a superposition it is its members and their weights. Stored in the
record, so every later measurement of the experiment uses the same definition.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Protocol, TypeVar

from pydantic import Field, model_validator

from openinterpretability.core.strict import StrictModel, UnitFloat


class OVMapping(StrictModel):
    """One input token, and the tokens that the head's OV write of it raises most."""

    token: str
    top: list[str] = Field(min_length=1)


class OVLens(StrictModel):
    """A head's OV circuit read through the vocabulary, from its weights alone (#5062).

    The circuit is ``W_U · W_O · W_V · W_Eᵀ``: a token's embedding, through the head's
    value and output weights, to the logits. The norm before attention is folded into
    ``W_V``, and the final norm's gain into ``W_U``. The token embedding is the raw one,
    not one that has passed through the first MLP.

    - ``copying_score``: ``Σλ / Σ|λ|`` over the circuit's eigenvalues (Olsson et al.,
      2022). Near +1 the head copies the tokens that it attends to; near −1 it
      suppresses them.
    - ``copy_share``, ``suppression_share``: ``tokens`` vocabulary tokens are drawn with
      ``seed``. These are the shares whose own logit is in the top ``k``, or the bottom
      ``k``, of their OV write (McDougall et al., 2023).
    - ``median_rank``: the median rank of each token's own logit, 1 for the highest.
    - ``mappings``: the top examples' attended tokens, each with the tokens that its OV
      write raises most (Geva et al., 2023, appendix G).

    Reported, not gated.
    """

    copying_score: float = Field(ge=-1.0, le=1.0)
    copy_share: UnitFloat
    suppression_share: UnitFloat
    median_rank: int = Field(ge=1)
    tokens: int = Field(gt=0)
    seed: int
    k: int = Field(gt=0)
    mappings: list[OVMapping] = Field(default_factory=list)


ClusterSet = Literal["q", "k", "o"]


class ClusterPair(StrictModel):
    """One (query, key) pair of a head's top examples, as the proposer reads it."""

    query: str = Field(description="The query token: the peak token of its example.")
    key: str = Field(description="The key token that the query attends to.")
    context: str = Field(description="The example's text up to and with the query token.")


class HeadCluster(StrictModel):
    """One k-means cluster of a head's top pairs, with up to 3 of its pairs."""

    size: int = Field(gt=0)
    examples: list[ClusterPair] = Field(min_length=1, max_length=3)


class ClusterScore(StrictModel):
    """How strongly one set of vectors (Q, K or O) splits into clusters.

    ``score`` is the best k-means silhouette, over k from 2 to 4, in the set's top
    principal components. A k counts only when each of its clusters holds at least 10% of
    the points, and at least 3. ``null`` is the 95th percentile of the same score on
    draws of one elliptical cloud, with the covariance and the tails of the set. ``k`` is
    the k with the best silhouette.
    """

    vectors: ClusterSet
    score: float = Field(ge=-1.0, le=1.0)
    null: float = Field(ge=-1.0, le=1.0)
    k: int = Field(ge=2)

    @property
    def above_null(self) -> bool:
        """True when the score is higher than the null's 95th percentile.

        Examples:
            >>> ClusterScore(vectors="q", score=0.4, null=0.2, k=2).above_null
            True
        """
        return self.score > self.null


class HeadClusters(StrictModel):
    """Whether a head's top (query, key) pairs fall into separate clusters (#8936).

    From HeadVis (Luger, Kamath et al., 2026). Each of the top examples gives its peak
    token as the query, and the ``keys_per_example`` keys with the highest
    ``attention × |W_O v|`` as its keys. At each pair the head's Q (at the query), K (at
    the key) and O (``attention · W_O v``) are collected. Q is taken once for each query,
    since a query's pairs share it, and K and O once for each pair. Each set gets a PCA to
    ``components`` components and a cluster score (:class:`ClusterScore`). The clusters
    are those of the set with the highest score above its null, and are empty when no
    set is above its null. Q and K are read before rotary position embeddings.

    A hint for the proposer that the examples may hold several behaviours. Reported, not
    gated.
    """

    pairs: int = Field(gt=0)
    keys_per_example: int = Field(gt=0)
    components: int = Field(gt=0)
    null_draws: int = Field(gt=0)
    seed: int
    scores: list[ClusterScore] = Field(min_length=1)
    clustered: ClusterSet | None = None
    clusters: list[HeadCluster] = Field(default_factory=list)


class HeadProfile(StrictModel):
    """What defines an attention head's activity, and its standard attention-pattern scores.

    A head's strength at token t is ``|W_O (z_t − mean_output)|``. This is the distance
    from its write to the residual stream to its mean write over the scan. It is also how
    far mean-ablating the head would move the residual stream at t. The scan measures
    ``mean_output`` (z̄, one value per head dimension) once. Every later measurement of
    the experiment uses this stored value, so a record reproduces without the corpus.

    The pattern scores are mean attention weights on ``pattern_sequences`` sequences.
    Each sequence is ``pattern_length`` uniformly random tokens, repeated twice (Olsson et
    al., 2022). The scores are:

    - ``previous_token``: attention to the token before.
    - ``duplicate_token``: attention from the second copy to the same token in the first.
    - ``induction``: attention from the second copy to the token *after* the same token
      in the first.

    Each score is between 0 and 1. Reported, not gated.

    ``strength_floor`` is the median of ``|W_O (z_t − mean_output)|`` over the scan's
    counted tokens (protocol 0.10, #4523). The norm never goes near zero, so a head's
    strength is measured above it: ``max(0, |W_O (z_t − mean_output)| − strength_floor)``.
    The active line then sits above the floor. A record without it (protocol 0.9 or
    earlier) keeps the plain norm.
    """

    mean_output: list[float] = Field(min_length=1)
    strength_floor: float | None = Field(default=None, ge=0.0)
    mean_tokens: int = Field(gt=0, description="Tokens z̄ was averaged over.")
    previous_token_score: UnitFloat
    duplicate_token_score: UnitFloat
    induction_score: UnitFloat
    pattern_sequences: int = Field(gt=0)
    pattern_length: int = Field(gt=1)
    pattern_seed: int
    ov_lens: OVLens | None = Field(
        default=None, description="The OV circuit read through the vocabulary (#5062)."
    )
    clusters: HeadClusters | None = Field(
        default=None, description="Clusters of the top pairs' Q, K and O (#8936)."
    )


DictionarySite = Literal[
    "resid_mid", "mlp_in", "mlp_in_normalized", "mlp_out", "resid_post", "mlp_hidden"
]
DictionaryOutputSite = Literal["mlp_out", "resid_post"]


def output_site_of(input_site: DictionarySite) -> DictionaryOutputSite:
    """Return where a dictionary that reads ``input_site`` writes.

    A residual-stream SAE reconstructs the residual stream it reads. Every other
    dictionary reconstructs the MLP's output.

    Args:
        input_site: Activation site where the dictionary reads its input tensor.

    Returns:
        ``"resid_post"`` for residual-stream SAEs, else ``"mlp_out"``.

    Examples:
        >>> output_site_of("resid_post")
        'resid_post'
        >>> output_site_of("mlp_in")
        'mlp_out'
    """
    return "resid_post" if input_site == "resid_post" else "mlp_out"


class DictionaryProfile(StrictModel):
    """The dictionary a feature belongs to, pinned, and how well it fits the scan corpus.

    A latent's strength is its activation ``act(W_enc[:, f] · x + b_enc[f])``. The
    harness reads x at ``input_site`` of the feature's layer:

    - ``resid_mid``: the residual stream that the MLP reads, before its norm.
    - ``mlp_in``: the MLP's input.
    - ``mlp_in_normalized``: the norm's input, normalised without its gain and bias. This
      is the TransformerLens ``ln2.hook_normalized`` convention, which most public
      transcoders were trained on.
    - ``mlp_out``: the MLP's output, for an SAE.
    - ``resid_post``: the residual stream after the feature's layer, for a residual-stream
      SAE (TransformerLens's ``hook_resid_post``).
    - ``mlp_hidden``: the MLP's hidden activations, for a ``basis``. These are the down
      projection's input, where native neurons live.

    With ``subtract_decoder_bias``, the harness first subtracts ``b_dec`` from x, as SAEs
    often do. The MLP's output is what the MLP adds to the residual stream. In Gemma 2
    this is after the norm that follows the MLP (TransformerLens's ``hook_mlp_out``).

    Each latent of a ``basis`` is the positive part of one direction in the hidden
    activations, and writes through the down projection. With the identity basis, the
    latents are the native positive poles. With a random orthogonal basis, they are
    rotated units (``docs/analyses/null-calibration.md``).

    An ``spd`` dictionary holds the rank-1 subcomponents of a Stochastic Parameter
    Decomposition of the down projection (``scripts/train_spd.py``). It reads
    ``mlp_hidden``, and its activation is ``causal_importance``. Each subcomponent is
    two latents: the positive and the negative part of ``g · (W_enc[:, f] · x)``. Here
    ``g`` in [0, 1] is the subcomponent's causal importance on that token.

    The latent writes ``a_f · W_dec[f]`` to ``output_site``. That is the MLP's output, or
    for a residual-stream SAE, the residual stream that it reads. Ablating the latent
    removes that write. A skip transcoder's linear skip term is part of its
    reconstruction, not of a latent's write. Every measurement reads the weights at
    ``repo``/``revision``/``path``. So a record reproduces even if its preset changes.

    The harness measures two fits on the scan's tokens. ``explained_variance`` is the
    fraction of ``output_site``'s variance that the whole dictionary reconstructs.
    ``mean_l0`` is the number of active latents per token. Reported, not gated.

    A dictionary that fits poorly makes a weak baseline. So does a dictionary with a
    high ``dead_share``, because a random draw cannot audit a dead latent. ``density`` is
    the share of scanned tokens on which this latent is non-zero.
    """

    kind: Literal["transcoder", "sae", "basis", "spd"]
    repo: str = Field(min_length=1, description="Hugging Face repository of the weights.")
    revision: str | None = Field(default=None, description="Commit hash of ``repo``.")
    path: str = Field(min_length=1, description="Safetensors file within ``repo``.")
    input_site: DictionarySite
    output_site: DictionaryOutputSite = "mlp_out"
    activation: Literal["relu", "jumprelu", "causal_importance"]
    subtract_decoder_bias: bool = False
    n_features: int = Field(gt=0)
    density: UnitFloat
    explained_variance: float | None = Field(default=None, le=1.0)
    mean_l0: float | None = Field(default=None, ge=0.0)
    dead_share: UnitFloat | None = Field(
        default=None, description="Share of the latents inactive on every scanned token."
    )
    tokens: int = Field(
        gt=0, description="Scanned tokens; the fit statistics leave out each piece's first."
    )

    @model_validator(mode="after")
    def _sites_agree(self) -> DictionaryProfile:
        """Require ``output_site`` to match the write site of ``input_site``."""
        if self.output_site != output_site_of(self.input_site):
            raise ValueError(
                f"a dictionary reading {self.input_site} writes to "
                f"{output_site_of(self.input_site)}, not {self.output_site}"
            )
        return self


SuperpositionSite = Literal["mlp_hidden", "mlp_in_normalized"]


class SuperpositionMember(StrictModel):
    """One neuron of a superposition, and its weight in the direction.

    At the site ``mlp_in_normalized``, ``neuron_idx`` is a coordinate of the MLP's
    normalised input, not a neuron (:class:`SuperpositionProfile`).
    """

    neuron_idx: int = Field(ge=0)
    weight: float

    @model_validator(mode="after")
    def _nonzero(self) -> SuperpositionMember:
        """Reject a zero weight because a zero-weight neuron is not part of the direction."""
        if self.weight == 0:
            raise ValueError("a member's weight must not be zero")
        return self


class SuperpositionProfile(StrictModel):
    """What defines a superposition (issue #3215, ``docs/PROTOCOL.md`` §1).

    A superposition is the sparse direction w that ``members`` give. It is over one
    layer's MLP hidden activations a, the down projection's input, where neurons live. Its strength
    at a token is ``max(0, ŵ · a)``, with ŵ the unit vector of w. So it is the positive
    part of one direction in ``mlp_hidden``, as a ``basis`` latent is. Its ablation
    removes that part: ``a ← a − max(0, ŵ · a) ŵ``.

    With the ``site`` ``mlp_in_normalized``, w is over the MLP's input x instead, normalised
    without the norm's gain and bias (issue #7022). A member is then one coordinate of x,
    not a neuron. Strength and ablation read x in the place of a. The MLP runs again on the
    ablated x, so the unit has no fixed output direction.

    ``method`` says how the direction was found, for example ``circuit`` or
    ``sparse-probe``. ``source`` points to where: an analysis, a script or a record.
    """

    members: list[SuperpositionMember] = Field(min_length=2)
    method: str = Field(min_length=1, pattern=r"^[a-z0-9-]+$")
    source: str = Field(min_length=1)
    site: SuperpositionSite = Field(
        default="mlp_hidden", description="Where the direction reads, and what a member is."
    )

    @model_validator(mode="after")
    def _sorted_and_distinct(self) -> SuperpositionProfile:
        """Require member neurons to be distinct and sorted by ``neuron_idx``."""
        indices = [m.neuron_idx for m in self.members]
        if indices != sorted(set(indices)):
            raise ValueError("members must be distinct neurons, sorted by neuron_idx")
        return self

    @property
    def input_site(self) -> str:
        """Where the direction reads, under the name that the dictionary code uses.

        Examples:
            >>> m = [SuperpositionMember(neuron_idx=1, weight=1.0),
            ...      SuperpositionMember(neuron_idx=2, weight=-0.5)]
            >>> SuperpositionProfile(members=m, method="circuit", source="s").input_site
            'mlp_hidden'
        """
        return self.site

    @property
    def reads_input(self) -> bool:
        """Whether the direction is over the MLP's input, so that no member is a neuron.

        Examples:
            >>> m = [SuperpositionMember(neuron_idx=1, weight=1.0),
            ...      SuperpositionMember(neuron_idx=2, weight=-0.5)]
            >>> SuperpositionProfile(
            ...     members=m, method="lora", source="s", site="mlp_in_normalized"
            ... ).reads_input
            True
        """
        return self.site == "mlp_in_normalized"

    @property
    def neurons(self) -> list[int]:
        """The member neurons, in order.

        Examples:
            >>> m = [SuperpositionMember(neuron_idx=1, weight=1.0),
            ...      SuperpositionMember(neuron_idx=2, weight=-0.5)]
            >>> SuperpositionProfile(members=m, method="circuit", source="s").neurons
            [1, 2]
        """
        return [m.neuron_idx for m in self.members]


def superposition_id(
    members: list[SuperpositionMember], site: SuperpositionSite = "mlp_hidden"
) -> str:
    """The id of the direction that ``members`` give: 12 hex digits of a SHA-256.

    The members are read in neuron order, and each weight is scaled by the largest
    magnitude and rounded to 6 digits. So the same direction always gets the same id,
    whatever the order or scale of its weights. The same members at ``mlp_in_normalized``
    are another direction, so that site is hashed too. ``mlp_hidden`` is not, because its
    ids came before the site did.

    Args:
        members: Member neurons and their weights defining the superposition direction.
        site: Where the direction reads.

    Returns:
        Twelve-character lowercase hex digest that identifies the direction.

    Examples:
        >>> superposition_id([
        ...     SuperpositionMember(neuron_idx=1, weight=2.0),
        ...     SuperpositionMember(neuron_idx=3, weight=-1.0),
        ... ])
        'cf5edf097732'
        >>> superposition_id([
        ...     SuperpositionMember(neuron_idx=1, weight=2.0),
        ...     SuperpositionMember(neuron_idx=3, weight=-1.0),
        ... ], "mlp_in_normalized") == 'cf5edf097732'
        False
    """
    ordered = sorted(members, key=lambda m: m.neuron_idx)
    top = max(abs(m.weight) for m in ordered)
    canon: list[object] = [[m.neuron_idx, round(m.weight / top, 6)] for m in ordered]
    if site != "mlp_hidden":
        canon = [site, canon]
    return hashlib.sha256(json.dumps(canon).encode()).hexdigest()[:12]


class _KindOf(Protocol):
    """An identifier, which names the kind of its unit."""

    @property
    def kind(self) -> str:
        """Unit kind string, such as ``attn_head`` or ``dictionary_feature``."""


class _Identified(Protocol):
    """A model with an identifier. Its profile fields are read by name."""

    @property
    def identifier(self) -> _KindOf:
        """Unit identifier whose ``kind`` selects the required profile field."""


_Model = TypeVar("_Model", bound=_Identified)


def require_unit_profile(model: _Model) -> _Model:
    """Require the profile that defines a non-neuron unit's strength.

    A head's strength is undefined without its mean output. A dictionary feature's is
    undefined without its dictionary's weights, and a superposition's without its members.
    A neuron needs none of them.

    Args:
        model: Scan evidence or submission whose unit kind must match its profile fields.

    Returns:
        ``model`` unchanged once its profile fields match its unit kind.

    Raises:
        ValueError: When a required profile is missing or an unrelated profile is set.

    Examples:
        >>> from types import SimpleNamespace
        >>> ns = SimpleNamespace(
        ...     identifier=SimpleNamespace(kind="mlp_neuron_pole"),
        ...     head_profile=None, dictionary_profile=None, superposition_profile=None,
        ... )
        >>> require_unit_profile(ns) is ns
        True
    """
    kind = model.identifier.kind
    for field, owner, unit, why in (
        ("head_profile", "attn_head", "an attention head", "its mean output"),
        ("dictionary_profile", "dictionary_feature", "a dictionary feature", "its dictionary"),
        ("superposition_profile", "superposition", "a superposition", "its members"),
    ):
        present = getattr(model, field) is not None
        units = unit.split(maxsplit=1)[1] + "s"
        if kind == owner and not present:
            raise ValueError(f"{unit} needs a {field}: {why} defines strength")
        if kind != owner and present:
            raise ValueError(f"{field} is only for {units}")
    return model
