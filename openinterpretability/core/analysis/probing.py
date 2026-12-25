"""Schemas for comparing a neuron pole with linear probes for its concept.

A pole verified for a concept can be the model's whole representation of it, or only
part of one. Probes trained on labelled tokens show which. There are two kinds of probe.

- Logistic and mass-mean probes (Marks & Tegmark, 2023), on the layer's MLP hidden
  activations and on the residual stream after the layer.
- k-sparse probes over the hidden layer's neurons (Gurnee et al., 2023).

A rule over the text gives the labels, and the rule never looks at the model. Accuracy
is measured on held-out documents, ideally from another source. Reported, not gated
(docs/PROTOCOL.md §4).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from openinterpretability.core.strict import StrictModel, UnitFloat

ProbeSite = Literal["mlp_hidden", "residual"]

LOW_FPR = 0.01
"""The false-positive rate at which recall is read.

It is the metric of docs/literature/activation-probes-few-positives.md.
"""

THIN_POSITIVES = 50
"""Below this many held-out positive tokens, a comparison's scores are too thin to read."""

BOOTSTRAP_LEVEL = 0.95
"""The coverage of each bootstrap interval."""

BOOTSTRAP_RESAMPLES = 1000
"""The default number of bootstrap resamples of the held-out documents."""


class Interval(StrictModel):
    """A percentile bootstrap interval over the held-out documents."""

    low: UnitFloat
    high: UnitFloat


class ProbeScore(StrictModel):
    """How well a score separates the held-out tokens' labels.

    The intervals and the recall are ``None`` in reports written before #3537.
    """

    balanced_accuracy: UnitFloat = Field(
        description="At the threshold that maximises balanced accuracy on the training tokens."
    )
    auroc: UnitFloat
    recall_at_low_fpr: UnitFloat | None = Field(
        default=None,
        description="The share of held-out positives that score above the cut that at most "
        "LOW_FPR (1%) of the held-out negatives pass. Nothing is fitted.",
    )
    balanced_accuracy_interval: Interval | None = None
    auroc_interval: Interval | None = None
    recall_at_low_fpr_interval: Interval | None = None


class NeuronScore(ProbeScore):
    """The pole's strength alone, read as a one-feature probe."""

    line: float = Field(
        gt=0.0, description="The protocol's line: activation_threshold × the record's scale."
    )
    balanced_accuracy_at_line: UnitFloat = Field(
        description="Counting a token as the concept when the pole is active at the line, "
        "as a review reads a probe: nothing is fitted."
    )
    recall_at_line: UnitFloat | None = Field(
        default=None, description="The share of held-out positives active at the line."
    )
    false_positive_rate_at_line: UnitFloat | None = Field(
        default=None, description="The share of held-out negatives active at the line."
    )
    balanced_accuracy_at_line_interval: Interval | None = None
    recall_at_line_interval: Interval | None = None
    rank: int = Field(
        ge=1,
        description="The neuron's rank among the layer's by standardised class-mean "
        "difference on the training tokens (1 = the most separating).",
    )


class SiteProbes(StrictModel):
    """Dense probes on every coordinate of one site."""

    site: ProbeSite
    width: int = Field(gt=0)
    logistic: ProbeScore
    mass_mean: ProbeScore
    logistic_cosine: float = Field(
        ge=-1.0,
        le=1.0,
        description="Cosine between the logistic probe's direction and the pole's: its "
        "signed basis vector on the hidden layer, its signed output weights on the residual.",
    )
    mass_mean_cosine: float = Field(ge=-1.0, le=1.0)


class SparsePoint(StrictModel):
    """A logistic probe on the k neurons that best separate the training tokens."""

    k: int = Field(ge=1)
    score: ProbeScore
    includes_neuron: bool = Field(description="The audited neuron is among the k.")


SteeredDirection = Literal[
    "mass_mean",
    "logistic",
    "pole",
    "gradient",
    "gradient_readout",
    "gradient_reversed",
    "gradient_half",
    "random",
    "random_cov",
]

RANDOM_DIRECTIONS = 10
"""How many random directions of each kind ``probe-compare --intervene`` steers by default.

The two kinds are the control: uniform on the sphere, and drawn from the covariance of the
clean activations at the layer (#9231).
"""

SMALL_STEP_SHARE = 0.1
"""The small steering size, as a share of the main size (#10008).

At the main size, the norm of the class-mean difference, an edit can be too large for a
first-order prediction to hold. Each direction that is not random is also raised and
lowered at this share of that size.
"""


class NextTokenShift(StrictModel):
    """The mean change in the log-probability of the text's own next token under one edit.

    Only held-out positions with a next token in their window count. A change that
    is much larger on the positive tokens than on the negatives is specific to the concept.
    """

    positive: float = Field(description="Mean change, in nats, on the positive tokens.")
    negative: float = Field(description="Mean change, in nats, on the negative tokens.")


class FirstOrder(StrictModel):
    """The first-order prediction of the raise and lower edits at the main size (#10008).

    Each value is ``s·⟨u, g⟩``: the steering size, times the inner product of the unit
    direction with the gradient of the measure. The gradients are taken on the training
    tokens. The measures that they predict are on the held-out tokens. At the small size,
    the prediction is this value times ``SMALL_STEP_SHARE``.
    """

    raise_shift: float = Field(
        description="Predicted raise shift: the negatives' readout gradient, as a share of "
        "the clean held-out gap."
    )
    lower_shift: float = Field(
        description="Predicted lower shift: the positives' readout gradient, as a share of "
        "the clean held-out gap."
    )
    raise_next: NextTokenShift = Field(description="Predicted next-token change when raised.")
    lower_next: NextTokenShift = Field(description="Predicted next-token change when lowered.")


class SmallStep(StrictModel):
    """The raise and lower edits of one direction at the small size (``CausalTests.small_size``)."""

    raise_shift: float = Field(description="As DirectionEffect.raise_shift, at the small size.")
    lower_shift: float = Field(description="As DirectionEffect.lower_shift, at the small size.")
    raise_kl: float = Field(ge=0.0)
    lower_kl: float = Field(ge=0.0)
    raise_next: NextTokenShift | None = Field(default=None)
    lower_next: NextTokenShift | None = Field(default=None)


class DirectionEffect(StrictModel):
    """What one residual-stream direction at the pole's layer does to the downstream readout.

    Every share is of the clean gap: the readout's positive mean minus its negative mean
    on the held-out tokens. These are the manipulation and termination tests of
    Representation Engineering (Zou et al., 2023, section 3.1.2).
    """

    direction: SteeredDirection = Field(
        description="mass_mean and logistic: the residual probes fitted at the layer; "
        "pole: the pole's signed output weights; gradient: the gradient of the next token's "
        "log-probability on the positive training tokens, the best local edit (#10008); "
        "gradient_readout: the gradient of the last block's readout, its two class means "
        "weighted equally; gradient_reversed: minus gradient, a control; gradient_half: the "
        "gradient on the even training documents minus that on the odd ones, a control; "
        "random: a random unit direction, the control; "
        "random_cov: a random direction drawn from the clean activations' covariance at the "
        "layer, the stronger control."
    )
    seed: int | None = Field(
        default=None,
        description="The seed of a random or random_cov direction; None for the others.",
    )
    cosine_to_mass_mean: float = Field(ge=-1.0, le=1.0)
    termination_gap: float = Field(
        description="The readout's gap with the direction projected out at every position, "
        "as a share of the clean gap (1: no effect, 0: gap erased)."
    )
    termination_auroc: UnitFloat = Field(description="The readout's AUROC after projection.")
    raise_shift: float = Field(
        description="How far adding the direction moves the negative tokens' mean readout "
        "towards the positives, as a share of the clean gap."
    )
    lower_shift: float = Field(
        description="How far subtracting the direction moves the positive tokens' mean "
        "readout towards the negatives, as a share of the clean gap."
    )
    termination_kl: float = Field(ge=0.0, description="Mean next-token KL from the clean run.")
    raise_kl: float = Field(ge=0.0)
    lower_kl: float = Field(ge=0.0)
    termination_next: NextTokenShift | None = Field(
        default=None, description="What projecting the direction out does to the next token."
    )
    raise_next: NextTokenShift | None = Field(default=None)
    lower_next: NextTokenShift | None = Field(default=None)
    cosine_to_gradient: float | None = Field(
        default=None, ge=-1.0, le=1.0, description="None in reports written before #10008."
    )
    cosine_to_gradient_readout: float | None = Field(default=None, ge=-1.0, le=1.0)
    predicted: FirstOrder | None = Field(
        default=None, description="The first-order prediction of the edits; None before #10008."
    )
    small: SmallStep | None = Field(
        default=None,
        description="The edits at the small size; None for the random directions and "
        "before #10008.",
    )


class CausalTests(StrictModel):
    """Steering and projection of each direction, measured by a downstream readout."""

    readout_layer: int = Field(
        ge=0, description="The block whose output the readout reads: the model's last block."
    )
    readout_auroc: UnitFloat = Field(
        description="The clean readout's AUROC on the held-out tokens: a mass-mean probe "
        "fitted on the clean training tokens."
    )
    size: float = Field(
        gt=0.0,
        description="The norm added or subtracted for every direction: the norm of the "
        "clean class-mean difference at the pole's layer.",
    )
    small_size: float | None = Field(
        default=None,
        gt=0.0,
        description="The small steering size: SMALL_STEP_SHARE times size. None before #10008.",
    )
    directions: list[DirectionEffect]


class ProbeComparison(StrictModel):
    """One pole against probes for its concept, on the same held-out tokens."""

    slug: str
    explanation: str
    concept: str = Field(description="What the labels mark, as their rule states it.")
    labels: str = Field(description="The labelled file(s) the tokens came from.")
    split: Literal["source", "document"] = Field(
        description="source: trained on one source, tested on another; document: held-out "
        "documents of the same source."
    )
    train_source: str
    test_source: str
    window_tokens: int = Field(gt=0)
    random_init_seed: int | None = Field(
        default=None,
        description="None: the model's trained weights. Otherwise the seed of the fresh "
        "weights (from_config) that every probe and the pole index read: the random-init floor.",
    )
    random_init_keep_embedding: bool = Field(
        default=False,
        description="With random_init_seed: the fresh copy keeps the trained embedding (token "
        "table, learned position table and output head), and only its blocks are fresh (#9025).",
    )
    seed: int
    l2: float = Field(ge=0.0, description="Logistic penalty on standardised features.")
    train_positive: int = Field(ge=0)
    train_negative: int = Field(ge=0)
    test_positive: int = Field(ge=0)
    test_negative: int = Field(ge=0)
    bootstrap_resamples: int | None = Field(
        default=None,
        ge=1,
        description="Resamples of the held-out documents behind each interval; None in "
        "reports written before #3537.",
    )
    neuron: NeuronScore
    sites: list[SiteProbes]
    sparse: list[SparsePoint]
    neurons_needed: int | None = Field(
        default=None,
        description="Smallest k whose sparse probe comes within 0.02 balanced accuracy of "
        "the better dense hidden-layer probe; None if no k tried does.",
    )
    causal: CausalTests | None = Field(
        default=None, description="The steering and projection tests; None if not run."
    )

    @property
    def thin(self) -> bool:
        """True when the held-out set has fewer than THIN_POSITIVES positive tokens.

        >>> row = ProbeComparison.model_construct(test_positive=15)
        >>> row.thin
        True
        """
        return self.test_positive < THIN_POSITIVES


class ConceptSource(StrictModel):
    """Where a labelled concept set came from.

    ``open-interpretability concepts`` writes it next to the set. It holds enough to rebuild the
    same file. It records the dataset at an exact commit, the split's files, the label
    column and label, the seed and the sizes. ``license`` comes from the dataset card, or for a
    Universal Dependencies treebank, from the treebank.
    """

    preset: str = Field(examples=["conll2003-ner"])
    dataset: str = Field(min_length=1, examples=["eriktks/conll2003"])
    revision: str = Field(description="Dataset commit hash.")
    files: str = Field(description="Glob of the split's Parquet files, within the dataset.")
    column: str = Field(description="The column labels were read from.", examples=["ner_tags"])
    label: str = Field(
        description="The label marked: tags equal to it, or to it with a BIO prefix or a "
        "subtype (B-PER, nmod:poss), or the documents of that class.",
        examples=["PER"],
    )
    level: Literal["token", "document"] = Field(
        description="token: spans over tagged words; document: a span over the whole text "
        "of each document of the class, half the documents being of it."
    )
    documents: int = Field(ge=0)
    positive_documents: int = Field(ge=0, description="Documents with at least one span.")
    spans: int = Field(ge=0)
    skipped_sentences: int = Field(
        default=0,
        ge=0,
        description="Sentences left out because their words weren't found in their text.",
    )
    seed: int
    max_chars: int = Field(gt=0)
    license: str | None = None
    sha256: str = Field(description="SHA-256 of the concept set file this describes.")

    def __str__(self) -> str:
        return (
            f"{self.dataset}@{self.revision[:8]} ({self.files}, {self.column} = {self.label}: "
            f"{self.spans} spans in {self.positive_documents} of {self.documents} docs)"
        )
