"""Strict Pydantic v2 schemas for audits, hypotheses and evidence.

Every model is strict (no implicit type coercion) and forbids unknown fields. So a
record that validates here is safe to compile into the public registry. Records on disk
are JSON. Load them with ``Model.model_validate_json``: strict mode then accepts
ISO-8601 strings for datetimes.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, Field, model_validator

from openinterpretability.core.agent_names import same_agent
from openinterpretability.core.analysis.attribution import InputAttribution
from openinterpretability.core.analysis.causal import (  # noqa: F401  (re-exported)
    CausalMetrics,
    CausalPairEffect,
    CausalTarget,
    PatchEffect,
)
from openinterpretability.core.analysis.claim_tests import (  # noqa: F401  (re-exported)
    AdversarialTestResult,
    CounterfactualPair,
    LookaheadProfile,
    ProbeKind,
    ReviewMetrics,
)
from openinterpretability.core.analysis.confounds import (  # noqa: F401  (re-exported)
    ConfoundProfile,
    LabelConfound,
    LabelStat,
    TokenStat,
)
from openinterpretability.core.analysis.examples import (  # noqa: F401  (re-exported)
    ActivatingExample,
    Histogram,
    NearMisses,
    OppositePole,
    check_opposite_pole,
)
from openinterpretability.core.analysis.explanation import ExplanationScores
from openinterpretability.core.analysis.manifold import ManifoldCheck
from openinterpretability.core.analysis.patchscope import PatchscopeReadout
from openinterpretability.core.analysis.rivals import MAX_RIVALS, RivalComparison
from openinterpretability.core.analysis.specificity import WordnetSpecificity, WordStrength  # noqa: F401
from openinterpretability.core.analysis.steering import OutputEffect, SteeringSamples
from openinterpretability.core.analysis.token_change import TokenChange
from openinterpretability.core.analysis.vocabulary_lens import VocabularyLens
from openinterpretability.core.contributors import CONTRIBUTOR_PATTERN
from openinterpretability.core.corpora import CorpusSample, CorpusSource  # noqa: F401  (re-exported)
from openinterpretability.core.costs import ExperimentCosts
from openinterpretability.core.identifiers import (  # noqa: F401  (re-exported)
    ComponentIdentifier,
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    Pole,
    SuperpositionIdentifier,
)
from openinterpretability.core.partners import (  # noqa: F401  (re-exported)
    CorrelatedNeuron,
    JointAblation,
)
from openinterpretability.core.prior_art import PriorArtField
from openinterpretability.core.profiles import (  # noqa: F401  (re-exported)
    DictionaryProfile,
    DictionarySite,
    HeadProfile,
    SuperpositionProfile,
    require_unit_profile,
)
from openinterpretability.core.records import evidence
from openinterpretability.core.runtime.run_environment import RunEnvironment  # noqa: F401  (re-exported)
from openinterpretability.core.runtime.self_check import (  # noqa: F401  (re-exported)
    SelfCheck,
    SelfCheckField,
    SelfCheckReading,
)
from openinterpretability.core.strict import StrictModel, UnitFloat
from openinterpretability.core.wiring import Wiring, WiringEdge  # noqa: F401  (re-exported)

VerdictStatus = Literal["VERIFIED", "REJECTED", "NEEDS_REVISION"]
SelectionMethod = Literal["random", "attribution", "steered", "manual"]
ClaimKind = Literal["detector", "inverse"]  # inverse: when a default-on pole goes quiet (#4951)

PROTOCOL_VERSION = "0.13"
# From this protocol on, a hypothesis needs a confirmation review: a second probe set that
# also passes (PROTOCOL.md §4, issue #10730). A probe set first measured under an earlier
# protocol keeps its verdict, read as "passed one probe set".
CONFIRMATION_PROTOCOL = "0.12"
# A unit's standing when one probe set passed and it waits for its confirmation review.
UNCONFIRMED = "UNCONFIRMED"
# Probes a review asks for (PROTOCOL.md §2, step 5): 20 hard negatives, 10 holdouts.
MAX_PROBES = 30
# Share of max activation counted as "active" (PROTOCOL.md §1); ReviewPolicy's default.
ACTIVATION_THRESHOLD = 0.25
# An experiment is named by its verdict timestamp: ``%Y%m%dT%H%M%SZ``.
EXPERIMENT_ID_PATTERN = r"^\d{8}T\d{6}Z$"
# An experiment on a neuron pole anywhere in the registry: its pole's slug, then its id.
SISTER_OF_PATTERN = r"^[A-Za-z0-9._-]+/L\d+/N\d+-(positive|negative)/\d{8}T\d{6}Z$"
# ``provenance.corpus`` of a scan without ``--corpus``: the 552-token built-in sample.
BUILTIN_CORPUS = "builtin:sample_corpus"
# Sources of corpora that records scanned without recording one. They match by SHA-256.
# The first is the default scan corpus's sidecar (README, "A scan corpus"). The second is
# a table of the others.
COMMITTED_SOURCES = ("corpus.source.json", "corpus-sources.json")
Contributor = Annotated[
    str,
    Field(
        pattern=CONTRIBUTOR_PATTERN,
        description="The human behind this step: a public handle (e.g. a GitHub username), "
        "never an email. None: not recorded.",
    ),
]


class ExperimentProvenance(StrictModel):
    """Everything needed to re-run the scan that produced a submission."""

    model_revision: str | None = Field(default=None, description="Hugging Face commit hash.")
    dtype: str
    corpus: str = Field(min_length=1, description="Human-readable corpus description.")
    corpus_sha256: str | None = None
    n_snippets: int = Field(ge=0)
    tokens_scanned: int = Field(ge=0)
    snippet_tokens: int | None = Field(
        default=None,
        gt=0,
        description="Window length when documents were scanned as overlapping windows; "
        "None when each was scanned whole.",
    )
    snippet_stride: int | None = Field(
        default=None, gt=0, description="Tokens between the starts of consecutive windows."
    )
    selection: SelectionMethod = Field(
        description="How the neuron was chosen; only 'random' gives unbiased registry statistics."
    )
    seed: int | None = None
    pole_forced: bool | None = Field(
        default=None,
        description="For a random draw: True when --pole fixed the pole, False when the seed "
        "drew it. None for a chosen unit, and for records before issue #3205.",
    )
    harness_version: str
    environment: RunEnvironment | None = None
    corpus_source: CorpusSource | None = None
    corpus_week: str | None = Field(
        default=None, description="ISO week (YYYY-Www) of the shared weekly corpus, or None."
    )
    label_detector: str | None = Field(
        default=None,
        description="What fixes the scan's match labels (labinacan.sensitive.detector, "
        "openinterpretability.corpora.names.DETECTOR, "
        "openinterpretability.corpora.toxicity.DETECTOR). None: the "
        "scan predates those labels.",
    )
    corpus_sample: CorpusSample | None = Field(
        default=None,
        description="The sample of the corpus scanned; None when the whole corpus was "
        "(every record before protocol 0.7).",
    )
    costs: ExperimentCosts | None = Field(
        default=None,
        description="Wall time per stage and LLM usage of the run that produced this record "
        "(reported, never gated).",
    )


class ScanEvidence(StrictModel):
    """What ``open-interpretability audit --evidence-out`` measured, for a proposer working offline.

    It holds everything a submission needs except the hypothesis, so ``open-interpretability audit
    --evidence <file> --hypothesis <file>`` can build the submission without rescanning.
    """

    identifier: ComponentIdentifier
    top_examples: list[ActivatingExample]
    # Windows whose peak is in the weak band, sampled across the corpus (#9072). Only the
    # proposer prompt reads them, so a submission does not keep them.
    weak_band_examples: list[ActivatingExample] = Field(default_factory=list)
    near_misses: NearMisses | None = None  # near the top examples (#9208), for the prompt too
    token_change: TokenChange | None = None  # --token-change (#7334), for the prompt only
    activation_histogram: Histogram | None = None
    first_token_floor: bool | None = None  # v0.8, see NeuronAuditSubmission
    provenance: ExperimentProvenance | None = None
    confounds: ConfoundProfile | None = None
    correlated_neurons: list[CorrelatedNeuron] = Field(default_factory=list)
    vocabulary_lens: VocabularyLens | None = None
    input_attribution: InputAttribution | None = None
    head_profile: HeadProfile | None = None
    model_n_heads: int | None = Field(default=None, gt=0)
    dictionary_profile: DictionaryProfile | None = None
    superposition_profile: SuperpositionProfile | None = None
    opposite_pole: OppositePole | None = None
    manifold: ManifoldCheck | None = None  # see NeuronAuditSubmission
    claim: ClaimKind = "detector"  # see NeuronAuditSubmission

    @model_validator(mode="after")
    def _head_profile(self) -> ScanEvidence:
        """Check the opposite pole and the required profile for the unit kind."""
        check_opposite_pole(self)
        return require_unit_profile(self)


class NeuronAuditSubmission(StrictModel):
    """A hypothesis about one unit, frozen once submitted.

    The unit is a neuron pole, an attention head (since protocol 0.6) or a dictionary
    feature. The name predates heads and is kept for compatibility.
    """

    identifier: ComponentIdentifier
    natural_language_explanation: str = Field(min_length=1)
    activating_tokens: list[str]
    counterfactuals: list[CounterfactualPair] = Field(min_length=1)
    lookahead: LookaheadProfile
    claim: ClaimKind = "detector"  # an inverse claim swaps the review's sides (inverse_claims.py)
    # Other readings that fit the top examples, scored beside it (core/analysis/rivals.py, #3197).
    rival_explanations: list[str] = Field(default_factory=list, max_length=MAX_RIVALS)
    output_effect: OutputEffect = None
    submitting_agent_model: str = Field(min_length=1)
    contributor: Contributor | None = None
    # Evidence gathered by the harness. Optional so hand-written submissions validate.
    max_activation: float | None = Field(default=None, gt=0.0)
    top_examples: list[ActivatingExample] = Field(default_factory=list)
    near_misses: NearMisses | None = Field(
        default=None,
        description="Mined near misses shown to the proposer (#9208), excluded from held-out "
        "scoring windows (#15369). Reported, not gated.",
    )
    activation_histogram: Histogram | None = None
    first_token_floor: bool | None = Field(
        default=None,
        description="Protocol 0.8: the unit is active at the first position on at least half "
        "the vocabulary, so it is not measured at a text's first token. None: not judged (a "
        "record from before 0.8), and a review judges it.",
    )
    model_num_layers: int | None = Field(default=None, gt=0)
    model_mlp_width: int | None = Field(default=None, gt=0, description="Neurons per MLP layer.")
    provenance: ExperimentProvenance | None = None
    correlated_neurons: list[CorrelatedNeuron] = Field(default_factory=list)
    confounds: ConfoundProfile | None = None
    vocabulary_lens: VocabularyLens | None = None
    input_attribution: InputAttribution | None = None
    head_profile: HeadProfile | None = None
    model_n_heads: int | None = Field(default=None, gt=0, description="Heads per layer.")
    dictionary_profile: DictionaryProfile | None = None
    superposition_profile: SuperpositionProfile | None = None
    patchscope: PatchscopeReadout | None = Field(
        default=None,
        description="The model's own description of the unit's output direction, read after "
        "the proposer answered and shown to neither agent (reported, not gated).",
    )
    prior_art: PriorArtField = None
    steering: SteeringSamples | None = Field(
        default=None,
        description="Neutral prompts continued with the unit clamped high, at baseline and "
        "ablated, taken after the proposer answered and shown to neither agent (reported, "
        "not gated).",
    )
    wordnet_specificity: WordnetSpecificity | None = Field(
        default=None,
        description="The unit on held-out words of a WordNet category against words of its "
        "sibling categories, measured after the proposer answered and shown to neither "
        "agent (reported, not gated).",
    )
    supersedes: str | None = Field(
        default=None,
        pattern=EXPERIMENT_ID_PATTERN,
        description="Experiment id of the earlier experiment on the same unit that this "
        "submission revises (reported, not gated).",
    )
    sister_of: str | None = Field(
        default=None,
        pattern=SISTER_OF_PATTERN,
        description="A sister-neuron study: the experiment (``<pole slug>/<experiment id>``) "
        "on a VERIFIED pole of another model whose explanation this submission tests on its "
        "sister, unchanged (reported, not gated).",
    )
    opposite_pole: OppositePole | None = Field(
        default=None,
        description="A neuron's other pole, from the same scan: its top examples and "
        "histogram, shown beside this pole on the neuron page (reported, not gated).",
    )
    wiring: Wiring | None = Field(
        default=None,
        description="A neuron pole's top connections by virtual weight, read after the "
        "proposer answered and shown to neither agent (reported, not gated).",
    )
    manifold: ManifoldCheck | None = Field(
        default=None,
        description="A neuron pole and its partner poles on the activating set and on "
        "ordered word families, and whether they trace a circle or a line (reported, not "
        "gated).",
    )
    self_check: SelfCheckField = None

    @model_validator(mode="after")
    def _head_profile(self) -> NeuronAuditSubmission:
        """Check the opposite pole and the required profile for the unit kind."""
        check_opposite_pole(self)
        return require_unit_profile(self)


class ReviewPolicy(StrictModel):
    """The decision rule a verdict was computed under; docs/PROTOCOL.md quotes its defaults."""

    protocol_version: str = PROTOCOL_VERSION
    activation_threshold: UnitFloat = ACTIVATION_THRESHOLD
    delta_abs_tolerance: float = Field(default=0.10, ge=0.0)
    delta_rel_tolerance: float = Field(default=0.50, ge=0.0)
    min_hard_negatives: int = Field(default=6, ge=0)
    min_holdouts: int = Field(default=3, ge=0)
    min_specificity: UnitFloat = 0.80
    min_sensitivity: UnitFloat = 0.60
    min_counterfactual_reproduction: UnitFloat = 0.75
    reject_below_balanced_accuracy: UnitFloat = 0.60
    # v0.4: proposer/reviewer independence is recorded but no longer gated by default.
    require_independent_review: bool = False
    freeze_downstream: bool = True
    # Also hold later attention outputs and the final norm's scale: direct effects (#5654).
    direct_effect: bool = False
    # v0.5: causal effects are ranked against this many same-layer neurons whose strength
    # changes as much between each minimal pair.
    causal_null_neurons: int = Field(default=32, ge=1)
    # v0.3: near-duplicate probes (word-set Jaccard >= this) count as one observation.
    probe_cluster_threshold: UnitFloat = 0.5
    # v0.3: the hypothesis must match or beat trivial token/position baselines.
    require_confound_control: bool = True
    joint_ablation_partners: int = Field(default=3, ge=0)
    # Partners for joint ablation: lower-bound co-activation lift >= min_partner_lift on
    # at least min_partner_coactive tokens, or |Spearman| >= min_partner_correlation.
    min_partner_correlation: UnitFloat = 0.2
    min_partner_lift: float = Field(default=2.0, ge=1.0)
    min_partner_coactive: int = Field(default=5, ge=1)
    # v0.8: a unit active on at least this share of its scan's tokens is default-on. It
    # is not audited as a detector, because no hard negative of a few words can stay
    # inactive. A unit active at the first position on this share of the vocabulary has
    # a first-token floor.
    max_active_share: UnitFloat = 0.5


def scan_active_share(submission: NeuronAuditSubmission, policy: ReviewPolicy) -> float | None:
    """Return the share of the scan's tokens that the unit is active on.

    It comes from the submission's histogram. ``None`` without one.

    Args:
        submission: Submission holding the scan's activation histogram and max activation.
        policy: Review policy supplying the activation threshold fraction.

    Returns:
        The share, from 0 to 1, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> histogram = Histogram(bin_edges=[0.0, 1.0, 2.0], counts=[3, 1])
        >>> scan = SimpleNamespace(activation_histogram=histogram, max_activation=4.0)
        >>> scan_active_share(scan, ReviewPolicy())
        0.25
    """
    histogram, scale = submission.activation_histogram, submission.max_activation
    if histogram is None or not scale:
        return None
    return histogram.share_at_least(policy.activation_threshold * scale)


class VerificationVerdict(StrictModel):
    """The reviewer's verdict on one submission, with the evidence and the policy it used."""

    status: VerdictStatus
    confidence_score: UnitFloat
    adversarial_test_results: list[AdversarialTestResult]
    reviewer_agent_model: str = Field(min_length=1)
    contributor: Contributor | None = None
    timestamp: AwareDatetime
    causal_metrics: CausalMetrics | None = None
    metrics: ReviewMetrics | None = None
    policy: ReviewPolicy | None = None
    joint_ablation: JointAblation | None = None
    environment: RunEnvironment | None = None
    explanation_scores: ExplanationScores | None = None
    wiring: Wiring | None = Field(
        default=None,
        description="A neuron pole's top connections by attribution on the review's prompts "
        "where it fired (reported, not gated).",
    )
    rivals: RivalComparison | None = None  # reported, not gated (core/analysis/rivals.py, #3197)
    inverse_rule_version: str | None = None  # an inverse claim's rule (inverse_claims.py)
    notes: str = ""


class AuditRecord(StrictModel):
    """The unit stored in the registry: a submission plus its review verdict.

    Loading resolves a slim record's evidence references (:mod:`.evidence`, issue #3254).
    """

    submission: NeuronAuditSubmission
    verdict: VerificationVerdict | None = None

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> AuditRecord:
        """Validate a JSON audit record after resolving slim evidence references.

        Args:
            json_data: Raw JSON bytes or text for an audit record.
            **kwargs: Extra keyword arguments forwarded to Pydantic validation.

        Returns:
            The record.

        Examples:
            >>> unit = NeuronIdentifier(model_name="m", layer=0, neuron_idx=7, pole="positive")
            >>> pair = CounterfactualPair(
            ...     base_prompt="a cat", counterfactual_prompt="a", expected_delta=1.0
            ... )
            >>> submission = NeuronAuditSubmission(
            ...     identifier=unit,
            ...     natural_language_explanation="Fires on cats.",
            ...     activating_tokens=["cat"],
            ...     counterfactuals=[pair],
            ...     lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
            ...     submitting_agent_model="opus",
            ... )
            >>> text = AuditRecord(submission=submission).model_dump_json()
            >>> AuditRecord.model_validate_json(text).submission == submission
            True
        """
        return super().model_validate_json(evidence.resolved_text(json_data), **kwargs)

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> AuditRecord:
        """Validate a Python audit record after resolving slim evidence references.

        Args:
            obj: Mapping or model instance representing an audit record.
            **kwargs: Extra keyword arguments forwarded to Pydantic validation.

        Returns:
            The record.

        Examples:
            >>> record = AuditRecord.model_construct(verdict=None)
            >>> AuditRecord.model_validate(record) is record  # a record is returned as it is
            True
        """
        text = evidence.resolved_dict_text(obj)
        if text is None:
            return super().model_validate(obj, **kwargs)
        return super().model_validate_json(text, **kwargs)

    @property
    def is_verified(self) -> bool:
        """True when a verdict exists and its status is VERIFIED.

        Examples:
            >>> verdict = VerificationVerdict.model_construct(status="VERIFIED")
            >>> AuditRecord.model_construct(verdict=verdict).is_verified
            True
        """
        return self.verdict is not None and self.verdict.status == "VERIFIED"

    @property
    def scanned_on_builtin_sample(self) -> bool:
        """Return whether the scan read only the 552-token built-in sample.

        That sample is too small for a meaningful max activation, so follow-ups rescan
        the unit instead of reusing the scan.

        Examples:
            >>> scan = ExperimentProvenance.model_construct(corpus=BUILTIN_CORPUS)
            >>> submission = NeuronAuditSubmission.model_construct(provenance=scan)
            >>> AuditRecord.model_construct(submission=submission).scanned_on_builtin_sample
            True
        """
        provenance = self.submission.provenance
        return provenance is not None and provenance.corpus == BUILTIN_CORPUS

    @property
    def self_reviewed(self) -> bool:
        """Return whether the proposer's model also reviewed the submission.

        Self-review is recorded and badged, not gated (§2). It is also true when the
        record calls the review independent but spells one model two ways (``[1m]``).

        Examples:
            >>> submission = NeuronAuditSubmission.model_construct(submitting_agent_model="opus")
            >>> verdict = VerificationVerdict.model_construct(reviewer_agent_model="opus")
            >>> AuditRecord.model_construct(submission=submission, verdict=verdict).self_reviewed
            True
        """
        if self.verdict is None:
            return False
        if self.verdict.metrics is not None and not self.verdict.metrics.independent_review:
            return True
        return same_agent(self.verdict.reviewer_agent_model, self.submission.submitting_agent_model)
