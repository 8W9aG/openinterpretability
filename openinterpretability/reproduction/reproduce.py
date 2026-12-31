"""Reproduce an experiment record from its JSON before it merges.

The command is `open-interpretability reproduce`.

`open-interpretability check` only validates a record's shape. This runs again every
measurement that the verdict rests on. It uses the model revision and dtype that the record pins:

1. The scan evidence: each top example's per-token strengths. Also the scale
   (``max_activation``) that every "active" threshold is a fraction of.
2. Each counterfactual pair's observed Δ.
3. The review itself, with the record's stored probes and its own ``ReviewPolicy`` (no
   LLM calls). That is every probe's activation and pass/fail, every gate and the status.

Given the scan's corpus, it also draws the record's corpus sample again (protocol 0.7),
from its seed and token budget. It checks that the sample hashes the same and holds
every top example.

Numbers must agree within ``atol × scale + rtol × |recorded|``. Anything the decision
rule reads (pass/fail, gates, status) must agree exactly. Causal metrics, joint
ablation and explanation scores are reported but not gated, so a difference there is
only a warning. Explanation scores are re-derived from re-measured windows and the
judge's stored answers; the judge and embedding model are not re-run.

The scan and the review can pin different dtypes. The scan evidence is reproduced in
the dtype that the scan pins (``provenance.dtype``), as #3801 asks. A review in a 16-bit
dtype (bfloat16 or float16) is reproduced in float32. On a CPU, float32 is about 10
times faster than bfloat16. Numbers measured in a 16-bit dtype are compared within
:data:`HALF_TOLERANCE`. 16-bit rounding moves a number by a few percent from one device
to another (issue #2995). ``half_precision.py`` has the other rules.

A record judged under another protocol version can't be reproduced by this harness:
its decision rule was different. Re-evaluate it instead (`open-interpretability reevaluate`). A
library upgrade can still shift its activations. So ``measurements_only`` compares its
scan evidence and counterfactuals, and leaves out the review.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from openinterpretability.core.schemas import PROTOCOL_VERSION, AuditRecord, RunEnvironment
from openinterpretability.harness.ane.backend import NAME as ANE_BACKEND
from openinterpretability.harness.environment import run_environment
from openinterpretability.harness.float32_floor import unit_floors
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.layer_major import map_layer_major, prompt_tokens
from openinterpretability.reproduction.half_precision import HALF, compare_dtype
from openinterpretability.reproduction.reproduce_helpers import (  # noqa: F401  (re-exported)
    _check_example,
    _check_examples,
    _check_sample,
    _check_scale,
    _compare_decision,
    _compare_explanation_scores,
    _compare_result,
    _compare_verdicts,
    _review_again,
)
from openinterpretability.reproduction.reproduce_policy import policy_problem


@dataclass(frozen=True)
class Tolerance:
    """Allowed |reproduced − recorded| = atol × scale + rtol × |recorded| + floor.

    The defaults absorb float32 differences between devices and library versions
    (records round activations to 5–6 decimals) but not an edited number.
    """

    atol: float = 1e-3  # fraction of the neuron's max activation
    rtol: float = 1e-2
    floor: float = 0.0  # in activation units: the model's float32 move (for_unit)

    def close(self, recorded: float | None, reproduced: float | None, scale: float) -> bool:
        """True when ``reproduced`` is within tolerance of ``recorded``, or both are ``None``.

        Args:
            recorded: Value stored in the record, or ``None``.
            reproduced: Newly measured value, or ``None``.
            scale: Reference scale for the absolute tolerance term.

        Returns:
            Whether the two values agree.

        Examples:
            >>> Tolerance().close(2.0, 2.01, scale=1.0), Tolerance().close(2.0, 2.2, scale=1.0)
            (True, False)
            >>> Tolerance().close(None, 2.0, scale=1.0)
            False
        """
        if recorded is None or reproduced is None:
            return recorded is None and reproduced is None
        allowed = self.atol * scale + self.rtol * abs(recorded) + self.floor
        return abs(reproduced - recorded) <= allowed

    def for_dtype(self, dtype: str) -> Tolerance:
        """This tolerance, widened to :data:`HALF_TOLERANCE` for a record in a 16-bit dtype.

        Args:
            dtype: Data type string pinned by the record.

        Returns:
            The tolerance to compare with.

        Examples:
            >>> Tolerance().for_dtype("bfloat16") == HALF_TOLERANCE
            True
        """
        return self.widened(HALF_TOLERANCE) if dtype in HALF else self

    def for_unit(self, ident, floors: Sequence[float] = ()) -> Tolerance:
        """Widened to :data:`HEAD_TOLERANCE` for a head, or by a neuron's ``floors[layer]``.

        Args:
            ident: Identifier of the neuron or attention head.
            floors: Per-layer float32 noise floors for the model.

        Returns:
            The tolerance to compare with.

        Examples:
            The floor of the neuron's own layer counts:

            >>> from openinterpretability.core.schemas import NeuronIdentifier
            >>> neuron = NeuronIdentifier(model_name="m", layer=1, neuron_idx=7, pole="positive")
            >>> Tolerance().for_unit(neuron, floors=[0.0, 0.25]).floor
            0.25
        """
        from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier

        if isinstance(ident, HeadIdentifier):
            return self.widened(HEAD_TOLERANCE)
        floor = floors[ident.layer] if isinstance(ident, NeuronIdentifier) and floors else 0.0
        return self.widened(Tolerance(atol=0.0, rtol=0.0, floor=floor)) if floor else self

    def widened(self, other: Tolerance) -> Tolerance:
        """The larger of this tolerance and ``other``, term by term.

        Args:
            other: Tolerance to take the elementwise maximum with.

        Returns:
            A new tolerance.

        Examples:
            >>> Tolerance(atol=0.1, rtol=0.2).widened(Tolerance(atol=0.3, rtol=0.1))
            Tolerance(atol=0.3, rtol=0.2, floor=0.0)
        """
        return Tolerance(
            atol=max(self.atol, other.atol),
            rtol=max(self.rtol, other.rtol),
            floor=max(self.floor, other.floor),
        )


DEFAULT_TOLERANCE = Tolerance()
# Set from cross-device re-measurements (docs/analyses/half-precision-reproduce.md).
# At a peak it allows 7%, so a 10% edit of a peak still fails.
HALF_TOLERANCE = Tolerance(atol=0.05, rtol=0.02)
# Tokens of one top example that a 16-bit record may have outside HALF_TOLERANCE. Deep
# layers on unusual text can move a few tokens by up to 22% of the peak; 3 was the most.
HALF_STRAY_TOKENS = 4
# A head's strength |W_O (z − z̄)| moves with float32 rounding more than a neuron's does.
# Over every head record, the largest move was 0.7% of the scale, on Pythia-70m L4/H4
# (docs/analyses/head-reproduce-tolerance.md). This allows twice that. At a peak it allows
# 2.5%, so a 10% edit of a peak still fails.
HEAD_TOLERANCE = Tolerance(atol=0.015, rtol=0.01)
# First harness version whose ANE rescore restricts top() to rescored candidates (#13360).
ANE_RESCORE_FIXED = (0, 7, 2)


@dataclass
class ReproductionReport:
    """The result of reproducing one record: the mismatches, the warnings and what was compared."""

    path: Path | None
    record: AuditRecord
    mismatches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    compared: int = 0

    @property
    def ok(self) -> bool:
        """True when nothing that the decision rule reads differed.

        Returns:
            Whether the report has no mismatch.

        Examples:
            >>> report = ReproductionReport(path=None, record=None)
            >>> report.ok
            True
        """
        return not self.mismatches

    def fail(self, message: str) -> None:
        """Record a mismatch.

        Args:
            message: Description of the failed comparison.

        Examples:
            >>> report = ReproductionReport(path=None, record=None)
            >>> report.fail("status differs")
            >>> report.ok, report.mismatches
            (False, ['status differs'])
        """
        self.mismatches.append(message)


def pinned_environment(record: AuditRecord) -> tuple[str | None, str]:
    """(model revision, dtype) to load the model with, from the record's own pins.

    Args:
        record: Audit record holding verdict and provenance pins.

    Returns:
        The revision, or ``None`` when nothing pins it, and the dtype.

    Examples:
        >>> from types import SimpleNamespace
        >>> pins = SimpleNamespace(model_revision="abc", dtype="float32")
        >>> scan = SimpleNamespace(model_revision=None, dtype="bfloat16")
        >>> record = SimpleNamespace(verdict=SimpleNamespace(environment=pins),
        ...     submission=SimpleNamespace(provenance=scan))
        >>> pinned_environment(record)
        ('abc', 'float32')
    """
    env = record.verdict.environment if record.verdict else None
    prov = record.submission.provenance
    revision = (env and env.model_revision) or (prov and prov.model_revision)
    dtype = (env and env.dtype) or (prov and prov.dtype) or "float32"
    return revision, dtype


def scan_dtype(record: AuditRecord) -> str:
    """The dtype that the scan evidence was measured in: the scan's own pin, else the review's.

    A scan can pin another dtype than its review. For example, a bfloat16 scan of a model
    that does not fit a GPU in float32, followed by a float32 review (#3801).

    Args:
        record: Audit record holding scan provenance and verdict environment.

    Returns:
        The dtype's name.

    Examples:
        >>> from types import SimpleNamespace
        >>> pins = SimpleNamespace(model_revision="abc", dtype="float32")
        >>> scan = SimpleNamespace(model_revision=None, dtype="bfloat16")
        >>> record = SimpleNamespace(verdict=SimpleNamespace(environment=pins),
        ...     submission=SimpleNamespace(provenance=scan))
        >>> scan_dtype(record)
        'bfloat16'
    """
    prov = record.submission.provenance
    return (prov and prov.dtype) or pinned_environment(record)[1]


def check_protocol(record: AuditRecord) -> str | None:
    """Why this harness can't reproduce ``record``'s verdict, or ``None`` if it can.

    Args:
        record: Audit record to check for protocol version and policy.

    Returns:
        The reason, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> check_protocol(SimpleNamespace(verdict=None))
        'record has no verdict'
    """
    if record.verdict is None:
        return "record has no verdict"
    policy = record.verdict.policy
    version = policy.protocol_version if policy else "< 0.2"
    if version != PROTOCOL_VERSION:
        return (
            f"judged under protocol {version}, but this harness implements "
            f"{PROTOCOL_VERSION}; reproduce it with that openinterpretability version, or "
            "re-evaluate it"
        )
    return policy_problem(policy)


def rotating_sample(paths: Sequence[Path], size: int, day: date) -> list[Path]:
    """Return the ``size`` records of ``paths`` that ``day`` selects.

    The order comes from a hash of each path, so one day's records are spread over models
    and layers. A new record doesn't move the others in the order. Consecutive days take
    consecutive windows, so a registry of N records is covered in N / ``size`` days.

    Args:
        paths: Candidate record file paths to sample from.
        size: Maximum number of records to select for the day.
        day: Calendar date used to pick the rotating window.

    Returns:
        The day's paths.

    Examples:
        >>> paths = [Path(name) for name in "abcd"]
        >>> first = rotating_sample(paths, 2, date(2026, 1, 1))
        >>> second = rotating_sample(paths, 2, date(2026, 1, 2))
        >>> sorted(first + second) == paths
        True
    """
    order = sorted(paths, key=lambda p: hashlib.sha256(Path(p).as_posix().encode()).hexdigest())
    if size >= len(order):
        return order
    start = day.toordinal() * size % len(order)
    return (order + order)[start : start + size]


def reproduce_record(
    record: AuditRecord,
    runner: NeuronHookRunner,
    tolerance: Tolerance = DEFAULT_TOLERANCE,
    path: Path | None = None,
    corpus: tuple[list[str], str] | None = None,
    *,
    measurements_only: bool = False,
    scan_runner: NeuronHookRunner | None = None,
) -> ReproductionReport:
    """Reproduce ``record`` with ``runner``.

    ``scan_runner`` measures the scan evidence. Give it when the scan pins another dtype
    than the review (:func:`scan_dtype`). If it is not given, ``runner`` is used.
    ``corpus`` is (documents, SHA-256 of the corpus file), to draw the scan's sample from.
    With ``measurements_only``, a record from another protocol version gets its scan
    evidence and counterfactuals compared, and a warning that the review was left out.

    Args:
        record: Audit record to reproduce.
        runner: Hook runner loaded for the review dtype.
        tolerance: Base numeric tolerance for comparing measurements.
        path: Path to the record file, or ``None``.
        corpus: Tuple of ``(documents, SHA-256)`` for the scan corpus, or ``None``.
        measurements_only: If true, skip the review when the protocol differs.
        scan_runner: Optional hook runner loaded for the scan dtype.

    Returns:
        The report: the mismatches, the warnings and how many values were compared.
    """
    report = ReproductionReport(path=path, record=record)
    reason = check_protocol(record)
    if reason and (record.verdict is None or not measurements_only):
        report.fail(reason)
        return report
    from openinterpretability.harness.units import submission_unit

    sub, verdict = record.submission, record.verdict
    unit = submission_unit(sub)
    review_dtype = pinned_environment(record)[1]
    half = review_dtype in HALF
    tolerance = tolerance.for_unit(sub.identifier, unit_floors(sub.identifier, runner))
    _compare_environment(record, run_environment(runner), report)
    scale = sub.max_activation or 0.0

    # Scan evidence, in the dtype the scan pins. The first-token floor reads every
    # token of the vocabulary. In bfloat16 on a CPU, that took more than an hour (#3801).
    # So the review's runner checks it.
    _check_scale(sub, unit, runner, scale, report)
    _check_scan(record, unit, scan_runner or runner, tolerance, corpus, report)

    # Counterfactuals as submitted, measured in the scan's session and dtype (#5417).
    _check_counterfactuals(record, unit, scan_runner or runner, tolerance, scale, report)
    tolerance = tolerance.for_dtype(review_dtype)
    if reason:
        report.warnings.append(f"measurements only, because the record was {reason}")
        return report

    # The review, under the record's own policy and reviewer.
    _compare_verdicts(verdict, _review_again(record, runner), tolerance, scale, report, half=half)

    # Explanation scores (reported, not gated): re-measure the windows, keep the answers.
    if verdict.explanation_scores is not None:
        _compare_explanation_scores(
            verdict.explanation_scores, runner, unit, tolerance, scale, report
        )
    return report


def _check_scan(record: AuditRecord, unit, runner, tolerance: Tolerance, corpus, report):
    """Compare the scan evidence, measured by ``runner`` in the dtype that the scan pins.

    The scan evidence is the corpus sample and the top examples. A 16-bit scan is compared
    within the 16-bit tolerance, with :data:`HALF_STRAY_TOKENS` stray tokens.

    Args:
        record: Audit record holding scan evidence and provenance.
        unit: Target unit extracted from the submission.
        runner: Hook runner for measuring scan activations.
        tolerance: Base numeric tolerance before dtype widening.
        corpus: Tuple of ``(documents, SHA-256)``, or ``None``.
        report: Report collecting mismatches and warnings.
    """
    sub, scanned_in = record.submission, scan_dtype(record)
    if scanned_in != pinned_environment(record)[1]:
        compare_dtype("scan", scanned_in, run_environment(runner).dtype, report)
    scale = sub.max_activation or 0.0
    if corpus is not None:
        _check_sample(sub.provenance, sub.top_examples, runner, *corpus, report)
    stray = HALF_STRAY_TOKENS if scanned_in in HALF else 0
    tolerance = tolerance.for_dtype(scanned_in)
    if scanned_in not in HALF and _unrescored_ane_scan(record):
        tolerance = tolerance.widened(HALF_TOLERANCE)
        report.warnings.append(
            "scan ran on coreml-ane before the rescore fix (#13360), so top examples "
            "are compared within the 16-bit tolerance"
        )
    _check_examples(sub.top_examples, unit, runner, tolerance, scale, report, stray)


def _unrescored_ane_scan(record: AuditRecord) -> bool:
    """Return whether ``record`` used a pre-fix ANE scan that could keep fp16 top examples.

    Args:
        record: Audit record holding scan provenance and environment metadata.
    """
    prov = record.submission.provenance
    env = prov.environment if prov else None
    if env is None or env.scan_backend != ANE_BACKEND:
        return False
    try:
        version = tuple(int(part) for part in prov.harness_version.split("."))
    except ValueError:
        return False
    return version < ANE_RESCORE_FIXED


def _check_counterfactuals(record, unit, runner, tolerance: Tolerance, scale: float, report):
    """Each counterfactual's Δ, measured by ``runner`` within the scan dtype's tolerance.

    Args:
        record: Audit record holding counterfactual pairs.
        unit: Target unit extracted from the submission.
        runner: Hook runner for measuring counterfactual activations.
        tolerance: Base numeric tolerance before dtype widening.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
    """
    from openinterpretability.agents.proposer import observed_delta

    sub, tolerance = record.submission, tolerance.for_dtype(scan_dtype(record))
    pairs = [(n, p) for n, p in enumerate(sub.counterfactuals, 1) if p.observed_delta is not None]
    if not scale:  # no scale, so no Δ to compare
        return
    texts = [t for _, p in pairs for t in (p.base_prompt, p.counterfactual_prompt)]
    deltas = map_layer_major(
        runner, lambda item: observed_delta(runner, unit, item[1], scale), pairs,
        tokens=prompt_tokens(runner, texts), logits=False,
    )  # fmt: skip
    for (n, pair), delta in zip(pairs, deltas, strict=True):
        report.compared += 1
        if not tolerance.close(pair.observed_delta, delta, 1.0):
            report.fail(f"counterfactual {n}: observed_delta recorded {pair.observed_delta}, "
                        f"reproduced {delta}")  # fmt: skip


def _compare_environment(record: AuditRecord, now: RunEnvironment, report) -> None:
    """Compare pinned model revision, dtype, and runtime details against ``now``.

    Args:
        record: Audit record holding pinned environment metadata.
        now: Current runtime environment of the hook runner.
        report: Report collecting mismatches and warnings.
    """
    revision, dtype = pinned_environment(record)
    if revision and now.model_revision and revision != now.model_revision:
        report.fail(f"model revision {now.model_revision} is not the pinned {revision}")
    compare_dtype("record", dtype, now.dtype, report)
    then = record.verdict.environment
    if then is None:
        report.warnings.append("record predates environment pinning; device and versions unknown")
        return
    names = ("device", "device_name", "torch_version", "transformers_version")
    for name in (*names, "experts_implementation"):
        if name == "device_name" and then.device_name is None:  # recorded before 0.0.19
            continue
        if getattr(then, name) != getattr(now, name):
            report.warnings.append(
                f"{name}: recorded {getattr(then, name)}, now {getattr(now, name)}"
            )
