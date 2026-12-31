"""Fix records: a fix of one failure family, with its plan, its patch and its evidence (#13182).

A fix is a record kind of its own, as an explanation is. ``open-interpretability fix record``
writes one at the end of a fix plan (#13180). The record holds these parts:

- the problem: the model, the failure family (its file and hash) and one failure;
- the plan: each setting with its generality and interference, the frontier, the knee and
  the chosen setting;
- the chosen fix: its sealed patch in ``wiki/patches/`` (#5229) and the summary of its
  interference report (#5230);
- the evidence of #5220 §9.6: each prompt that the fix trained on. Each has its answers
  before and after the fix, and its best explanation record with its coverage. For a seeded
  sample of the prompts, it also has the patched model's coverage and top units (#13533);
- a status: ``draft`` until the fix meets #5220 §9.1, then ``fixed``. ``fix promote`` writes
  the ``fixed`` version, with links to the maintainer's decisions and the footprint units
  that count as stopped (#13532).

Records are write-once, so each version of a fix is a new file:
``wiki/fixes/<model slug>/<fix id>/<UTC stamp>.json``. The newest file is the fix's current
state. The fix id comes from the model and the family's hash. So a new plan of the same
problem is a new version of the same fix.

``chosen.reproduction`` holds the chosen patch's own measures, which ``reproduce`` measures
again (:class:`FixReproduction`, #13621).
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from openinterpretability.core.corpora import CorpusSource
from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.records.explanation_records import MODEL_NAME, STAMP, UNIT_SLUG
from openinterpretability.core.schemas import SISTER_OF_PATTERN
from openinterpretability.core.strict import StrictModel, UnitFloat

FIXES_WIKI = "fixes"  # records live in wiki/fixes/
SHA256 = r"^[0-9a-f]{64}$"
FixStatus = Literal["draft", "fixed"]
EXPLAINED_COVERAGE = 0.8  # a prompt is explained at this prompt coverage (#13533)


def fix_id(model_name: str, family_sha256: str) -> str:
    """A fix's id: the start of the SHA-256 of the model name and the family's hash.

    Args:
        model_name: The base model's name.
        family_sha256: The SHA-256 of the failure family's file.

    Returns:
        Twelve hex characters.

    Examples:
        >>> fix_id("m", "0" * 64) == fix_id("m", "0" * 64) != fix_id("n", "0" * 64)
        True
        >>> len(fix_id("m", "0" * 64))
        12
    """
    return hashlib.sha256(f"{model_name}\n{family_sha256}".encode()).hexdigest()[:12]


class Failure(StrictModel):
    """One failure of the family: the prompt, the right unit and the unit the model copies."""

    prompt: str = Field(min_length=1)
    right: str = Field(min_length=1)
    copied: str = Field(min_length=1)


class FixProblem(StrictModel):
    """What the fix repairs: the model and the failure family."""

    model_name: str = Field(pattern=MODEL_NAME)
    model_revision: str = Field(min_length=1)
    family: str = Field(min_length=1, description="The family file's repository path.")
    family_sha256: str = Field(pattern=SHA256)
    example: Failure


class PlanPoint(StrictModel):
    """One setting of the plan, with its measures averaged over the folds and replicates."""

    name: str = Field(min_length=1)
    generality: UnitFloat
    interference: float = Field(ge=0.0)
    control: bool = False


class FixPlan(StrictModel):
    """The plan of #13180: every setting, the frontier, the knee and the choice."""

    points: list[PlanPoint] = Field(min_length=1)
    frontier: list[str]
    knee: str | None
    floor: UnitFloat
    chosen: str | None


class PatchedOutput(StrictModel):
    """One failure prompt before and after the chosen fix (#13268)."""

    prompt: str = Field(min_length=1)
    before: str = Field(min_length=1)
    after: str = Field(min_length=1)
    target: str = Field(min_length=1)
    heldout: bool = False


class KeepReading(StrictModel):
    """One VERIFIED pole of the keep sample, and whether it keeps with the patch (#13621)."""

    experiment: str = Field(pattern=SISTER_OF_PATTERN, description="<pole slug>/<experiment id>.")
    passes: bool


class FixReproduction(StrictModel):
    """The chosen patch's own measures, on inputs that CI can read again (#13621).

    ``plan.points`` averages each setting over its folds and replicates, so no point is the
    chosen patch's own number. ``fix reproducible`` measures this block on the chosen patch
    alone, and ``reproduce`` measures it again and compares
    (:mod:`openinterpretability.reproduction.reproduce_fix`).

    - Generality: the right answers on the held-out failures of the original wording, and
      on the failures of the other fold. These are counts, so they compare exactly.
    - Token KL: KL(base ‖ patched) on the first ``tokens`` tokens of the corpus.
    - Keeps: the keep test of each pole in a seeded sample of the VERIFIED poles. The
      sample also holds each pole that the interference report flipped. The registry
      changes after the record is written, so the check does not draw the sample again.
      It checks the seed, the size and that no drawn pole is missing (``keep_pool``).
    """

    wordings: str = Field(min_length=1, description="The wordings file's repository path.")
    wordings_sha256: str = Field(pattern=SHA256)
    fold: int = Field(ge=0, le=1, description="The fold that the patch trained on.")
    heldout_right: int = Field(ge=0)
    heldout: int = Field(ge=0)
    unseen_right: int = Field(ge=0)
    unseen: int = Field(ge=0)
    corpus_sha256: str = Field(pattern=SHA256)
    corpus_source: CorpusSource | None = None  # how to build that corpus again
    tokens: int = Field(gt=0)
    token_kl: float = Field(ge=0.0)
    keep_seed: int
    keep_size: int = Field(ge=0)
    keep_pool: int = Field(ge=0, description="The VERIFIED poles that the sample was drawn from.")
    keeps: list[KeepReading]

    @property
    def generality(self) -> float:
        """The share of all unseen failures that the patch fixes.

        Examples:
            >>> FixReproduction.model_construct(heldout_right=1, heldout=2, unseen_right=2,
            ...                                 unseen=2).generality
            0.75
            >>> FixReproduction.model_construct(heldout_right=0, heldout=0, unseen_right=0,
            ...                                 unseen=0).generality
            0.0
        """
        total = self.heldout + self.unseen
        return (self.heldout_right + self.unseen_right) / total if total else 0.0


class ChosenFix(StrictModel):
    """The chosen setting, its sealed patch, its interference summary and its outputs."""

    setting: str = Field(min_length=1)
    patch_id: str | None = Field(
        default=None, pattern=SHA256, description="None for a setting with no patch, such as E."
    )
    interference: dict[str, Any] | None = None
    outputs: list[PatchedOutput] = Field(default_factory=list)
    reproduction: FixReproduction | None = Field(
        default=None, description="None in a record written before #13621."
    )


class PromptEvidence(StrictModel):
    """One prompt that the fix trained on, with its answers and its best explanation.

    ``before`` is the top token of the base model, and ``after`` is the top token of the
    model with the chosen fix. ``target`` is the right unit (#13533). They are None in a
    record that was written before #13533 or that has no chosen fix. The explanation is
    that of #5220 §9.6: the base model's answer.

    ``patched_coverage`` is the prompt coverage of the patched model's answer.
    ``patched_units`` are the units with the largest attribution to that answer. Both are
    as ``explain --patch`` gives them (#13533). ``explain --patch`` writes nothing to the
    registry, so the fix record keeps them. They are None and empty for a prompt outside
    the explained sample (``fix.record.explained_sample``).
    """

    prompt: str = Field(min_length=1)
    target: str | None = None
    before: str | None = None
    after: str | None = None
    explanation: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{12}/" + STAMP.removeprefix("^"),
        description="<prompt id>/<record id>, or None when no explanation exists.",
    )
    coverage: float | None = None
    patched_coverage: float | None = None
    patched_units: list[str] = Field(default_factory=list)


class FixRecord(StrictModel):
    """One version of one fix (module docstring)."""

    problem: FixProblem
    plan: FixPlan
    chosen: ChosenFix | None
    evidence: list[PromptEvidence]
    status: FixStatus = "draft"
    decisions: list[Annotated[str, Field(pattern=r"^https://")]] = Field(
        default_factory=list,
        description="Links to the maintainer's decisions that make the fix fixed (#13532).",
    )
    stopped_footprint: list[Annotated[str, Field(pattern=UNIT_SLUG)]] = Field(
        default_factory=list,
        description="Footprint units counted as stopped, so with no keep test (#13532).",
    )
    package_version: str
    written: datetime

    @property
    def id(self) -> str:
        """The fix's id (:func:`fix_id`).

        Examples:
            >>> p = FixProblem.model_construct(model_name="m", family_sha256="0" * 64)
            >>> FixRecord.model_construct(problem=p).id == fix_id("m", "0" * 64)
            True
        """
        return fix_id(self.problem.model_name, self.problem.family_sha256)

    @property
    def stamp(self) -> str:
        """The version's id: its UTC stamp, as in its file name.

        Examples:
            >>> FixRecord.model_construct(written=datetime(2026, 12, 1, tzinfo=UTC)).stamp
            '20261201T000000Z'
        """
        return f"{self.written.astimezone(UTC):%Y%m%dT%H%M%SZ}"

    @property
    def right_shares(self) -> tuple[float, float] | None:
        """The share of the answered evidence prompts whose answer is the right unit.

        Returns:
            The share before the fix and the share after it, or None when no evidence
            prompt has both answers.

        Examples:
            >>> ev = [PromptEvidence(prompt="p", target=" a", before=" b", after=" a"),
            ...       PromptEvidence(prompt="q", target=" a", before=" a", after=" a"),
            ...       PromptEvidence(prompt="r")]
            >>> FixRecord.model_construct(evidence=ev).right_shares
            (0.5, 1.0)
            >>> FixRecord.model_construct(evidence=ev[2:]).right_shares
        """
        answered = [e for e in self.evidence if e.before is not None and e.after is not None]
        if not answered:
            return None
        before = sum(e.before == e.target for e in answered) / len(answered)
        return before, sum(e.after == e.target for e in answered) / len(answered)

    @property
    def explained_shares(self) -> tuple[float, float] | None:
        """The share of the explained sample at ``EXPLAINED_COVERAGE``, before and after.

        The sample is the evidence prompts with a patched coverage. Before is the base
        model's explanation record, and after is the patched model's coverage.

        Returns:
            The share before the fix and the share after it, or None when no prompt has a
            patched coverage.

        Examples:
            >>> e = f"{'0' * 12}/20261201T000000Z"
            >>> ev = [PromptEvidence(prompt="p", explanation=e, coverage=0.9,
            ...                      patched_coverage=0.7),
            ...       PromptEvidence(prompt="q", patched_coverage=0.8),
            ...       PromptEvidence(prompt="r", explanation=e, coverage=0.95)]
            >>> FixRecord.model_construct(evidence=ev).explained_shares
            (0.5, 0.5)
            >>> FixRecord.model_construct(evidence=ev[2:]).explained_shares
        """
        pairs = [(e.coverage or 0.0, e.patched_coverage) for e in self.evidence
                 if e.patched_coverage is not None]  # fmt: skip
        if not pairs:
            return None
        before = sum(b >= EXPLAINED_COVERAGE for b, _ in pairs) / len(pairs)
        return before, sum(a >= EXPLAINED_COVERAGE for _, a in pairs) / len(pairs)

    @property
    def explained_share(self) -> float:
        """The share of the evidence prompts that have an explanation record.

        Examples:
            >>> ev = [PromptEvidence(prompt="p"),
            ...       PromptEvidence(prompt="q", explanation=f"{'0' * 12}/20261201T000000Z")]
            >>> FixRecord.model_construct(evidence=ev).explained_share
            0.5
            >>> FixRecord.model_construct(evidence=[]).explained_share
            0.0
        """
        if not self.evidence:
            return 0.0
        return sum(e.explanation is not None for e in self.evidence) / len(self.evidence)


def record_path(wiki_dir: Path, record: FixRecord) -> Path:
    """``wiki/fixes/<model slug>/<fix id>/<UTC stamp>.json``.

    Args:
        wiki_dir: Root wiki directory that holds fix records.
        record: The fix record whose path to build.

    Returns:
        The record's path.

    Examples:
        >>> p = FixProblem.model_construct(model_name="org/m", family_sha256="0" * 64)
        >>> r = FixRecord.model_construct(problem=p, written=datetime(2026, 12, 1, tzinfo=UTC))
        >>> record_path(Path("w"), r).relative_to(f"w/fixes/org--m/{r.id}").as_posix()
        '20261201T000000Z.json'
    """
    folder = wiki_dir / FIXES_WIKI / model_slug(record.problem.model_name) / record.id
    return folder / f"{record.stamp}.json"


def now() -> datetime:
    """The current UTC time, to the second, as a record's ``written`` stamp.

    Returns:
        The time.

    Examples:
        >>> now().microsecond, now().tzinfo
        (0, datetime.timezone.utc)
    """
    return datetime.now(UTC).replace(microsecond=0)
