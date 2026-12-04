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
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from pathlib import Path

from openinterpretability.core.schemas import PROTOCOL_VERSION, AuditRecord, RunEnvironment
from openinterpretability.half_precision import HALF, compare_dtype, recorded_pass, rederived
from openinterpretability.harness.environment import run_environment
from openinterpretability.harness.float32_floor import unit_floors
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.layer_major import map_layer_major, prompt_tokens
from openinterpretability.reproduce_policy import policy_problem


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
        """True when ``reproduced`` is within tolerance of ``recorded``, or both are ``None``."""
        if recorded is None or reproduced is None:
            return recorded is None and reproduced is None
        allowed = self.atol * scale + self.rtol * abs(recorded) + self.floor
        return abs(reproduced - recorded) <= allowed

    def for_dtype(self, dtype: str) -> Tolerance:
        """This tolerance, widened to :data:`HALF_TOLERANCE` for a record in a 16-bit dtype."""
        return self.widened(HALF_TOLERANCE) if dtype in HALF else self

    def for_unit(self, ident, floors: Sequence[float] = ()) -> Tolerance:
        """Widened to :data:`HEAD_TOLERANCE` for a head, or by a neuron's ``floors[layer]``."""
        from openinterpretability.core.schemas import HeadIdentifier, NeuronIdentifier

        if isinstance(ident, HeadIdentifier):
            return self.widened(HEAD_TOLERANCE)
        floor = floors[ident.layer] if isinstance(ident, NeuronIdentifier) and floors else 0.0
        return self.widened(Tolerance(atol=0.0, rtol=0.0, floor=floor)) if floor else self

    def widened(self, other: Tolerance) -> Tolerance:
        """The larger of this tolerance and ``other``, term by term."""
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
        """True when nothing that the decision rule reads differed."""
        return not self.mismatches

    def fail(self, message: str) -> None:
        """Record a mismatch."""
        self.mismatches.append(message)


def pinned_environment(record: AuditRecord) -> tuple[str | None, str]:
    """(model revision, dtype) to load the model with, from the record's own pins."""
    env = record.verdict.environment if record.verdict else None
    prov = record.submission.provenance
    revision = (env and env.model_revision) or (prov and prov.model_revision)
    dtype = (env and env.dtype) or (prov and prov.dtype) or "float32"
    return revision, dtype


def scan_dtype(record: AuditRecord) -> str:
    """The dtype that the scan evidence was measured in: the scan's own pin, else the review's.

    A scan can pin another dtype than its review. For example, a bfloat16 scan of a model
    that does not fit a GPU in float32, followed by a float32 review (#3801).
    """
    prov = record.submission.provenance
    return (prov and prov.dtype) or pinned_environment(record)[1]


def check_protocol(record: AuditRecord) -> str | None:
    """Why this harness can't reproduce ``record``'s verdict, or ``None`` if it can."""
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
    """
    sub, scanned_in = record.submission, scan_dtype(record)
    if scanned_in != pinned_environment(record)[1]:
        compare_dtype("scan", scanned_in, run_environment(runner).dtype, report)
    scale = sub.max_activation or 0.0
    if corpus is not None:
        _check_sample(sub.provenance, sub.top_examples, runner, *corpus, report)
    stray = HALF_STRAY_TOKENS if scanned_in in HALF else 0
    tolerance = tolerance.for_dtype(scanned_in)
    _check_examples(sub.top_examples, unit, runner, tolerance, scale, report, stray)


def _review_again(record: AuditRecord, runner):
    """The record's probes and pairs measured again, under its own policy and reviewer."""
    from openinterpretability.agents.reviewer import evaluate_submission, probes_from_verdict

    verdict = record.verdict
    return evaluate_submission(
        record.submission,
        runner,
        probes_from_verdict(verdict),
        verdict.reviewer_agent_model,
        verdict.policy,
        wire=False,  # reported, not gated: nothing to compare
    )


def _check_scale(sub, unit, runner, scale: float, report) -> None:
    """``max_activation`` is the top example's peak, and the first-token floor reproduces."""
    peak = max((e.max_activation for e in sub.top_examples), default=None)
    if peak is not None and not math.isclose(scale, peak, rel_tol=1e-9, abs_tol=1e-12):
        report.fail(f"max_activation {scale} is not the top example's peak {peak}")
    if sub.first_token_floor is not None:  # judged against the scan's scale (protocol 0.8)
        from functools import partial

        from openinterpretability.core.schemas import ReviewPolicy
        from openinterpretability.harness.scan import has_first_token_floor

        read = partial(unit.strengths, runner)
        if has_first_token_floor(runner, read, scale, ReviewPolicy()) != sub.first_token_floor:
            report.fail(f"first_token_floor {sub.first_token_floor} does not reproduce")


def _check_counterfactuals(record, unit, runner, tolerance: Tolerance, scale: float, report):
    """Each counterfactual's Δ, measured by ``runner`` within the scan dtype's tolerance."""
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


def _check_examples(
    examples, unit, runner, tolerance: Tolerance, scale: float, report, stray: int = 0
) -> None:
    """Each top example's tokens and activations, measured layer-major when streamed.

    Up to ``stray`` tokens of each example may differ beyond ``tolerance``, as a warning.
    """
    texts = [ex.text for ex in examples]
    measured = map_layer_major(
        runner, partial(unit.strengths, runner), texts,
        tokens=prompt_tokens(runner, texts), logits=False,
    )  # fmt: skip
    for n, (ex, strengths) in enumerate(zip(examples, measured, strict=True), 1):
        _check_example(n, ex, unit, runner, tolerance, scale, report, strengths, stray)


def _check_example(
    n: int, ex, unit, runner, tolerance: Tolerance, scale: float, report, strengths, stray=0
) -> None:
    """Top example ``n``'s tokens and per-token activations (``strengths``), and its peak."""
    tokens = runner.encode(ex.text)["input_ids"][0].tolist()
    words = [runner.tokenizer.decode([i]) for i in tokens] if runner.tokenizer else None
    if words is not None and words != ex.tokens:
        report.fail(f"top example {n}: tokens differ from the record")
        return
    values = strengths[0].tolist()
    report.compared += len(values)
    bad = [
        i
        for i, (a, b) in enumerate(zip(ex.activations, values, strict=False))
        if not tolerance.close(a, b, scale)
    ]
    if bad and len(bad) <= stray and len(values) == len(ex.activations):
        report.warnings.append(
            f"top example {n}: {len(bad)} token(s) differ beyond the 16-bit tolerance, "
            f"e.g. token {bad[0]} (recorded {ex.activations[bad[0]]}, "
            f"reproduced {round(values[bad[0]], 6)})"
        )
        bad = []
    if len(values) != len(ex.activations) or bad:
        where = f"token {bad[0]}" if bad else "length"
        report.fail(
            f"top example {n}: activations differ at {where} "
            f"(recorded {ex.activations[bad[0]] if bad else len(ex.activations)}, "
            f"reproduced {round(values[bad[0]], 6) if bad else len(values)})"
        )
    measured = values[int(unit.skip_first) :]
    if not tolerance.close(ex.max_activation, max(measured, default=0.0), scale):
        report.fail(f"top example {n}: max_activation differs")


def _check_sample(prov, examples, runner, texts, corpus_sha, report) -> None:
    """Re-draw the record's corpus sample: the same documents, holding every top example."""
    from openinterpretability.corpus import sample_tokens

    sample = prov and prov.corpus_sample
    if sample is None:
        return
    if corpus_sha != prov.corpus_sha256:
        report.warnings.append("the corpus given is not the scan's; its sample was not checked")
        return
    drawn, redrawn = sample_tokens(runner.tokenizer, texts, sample.max_tokens, sample.seed)
    if redrawn != sample:
        report.fail(f"corpus sample recorded {sample}, re-drawn {redrawn}")
        return
    for n, ex in enumerate(examples, 1):
        if not any(ex.text in doc for doc in drawn):
            report.fail(f"top example {n} is not in the corpus sample")


def _compare_explanation_scores(
    old, runner, unit, tolerance: Tolerance, scale: float, report
) -> None:
    from openinterpretability.harness.explanation_scores import remeasure

    new = remeasure(old, runner, unit)
    for kind in ("detection", "fuzzing"):
        pairs = zip(getattr(old, f"{kind}_windows"), getattr(new, f"{kind}_windows"), strict=True)
        for n, (a, b) in enumerate(pairs, 1):
            report.compared += 1
            same = len(a.activations) == len(b.activations) and all(
                tolerance.close(x, y, scale)
                for x, y in zip(a.activations, b.activations, strict=True)
            )
            if not same or a.label != b.label:
                report.warnings.append(
                    f"explanation scores: {kind} window {n} re-measures differently "
                    f"(label {a.label} -> {b.label})"
                )
    for name in ("detection", "fuzzing", "embedding_auroc"):
        if getattr(old, name) != getattr(new, name):
            report.warnings.append(f"explanation scores: {name} differs (recorded, not gated)")


def _compare_environment(record: AuditRecord, now: RunEnvironment, report) -> None:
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


def _compare_verdicts(
    old, new, tolerance: Tolerance, scale: float, report, *, half: bool = False
) -> None:
    """Each test's numbers and result, then the decision.

    For a 16-bit record (``half``), a result may flip where 16-bit rounding moves a number
    across its threshold. The flip is only a warning when the numbers agree within
    ``tolerance`` and the recorded result follows from the recorded number. The recorded
    decision must then follow exactly from the recorded results.
    """
    if len(old.adversarial_test_results) != len(new.adversarial_test_results):
        report.fail("the record's test results don't match the probes and pairs it stores")
        return
    flips = 0
    for n, (a, b) in enumerate(
        zip(old.adversarial_test_results, new.adversarial_test_results, strict=True), 1
    ):
        flips += _compare_result(n, a, b, old.policy, tolerance, scale, report, half)

    if flips and old.metrics is None:
        report.fail("a result flipped, and the record has no metrics to re-derive")
    elif flips:
        _compare_decision(old, rederived(old), report)
        if (old.metrics and old.metrics.gates) != new.metrics.gates or old.status != new.status:
            report.warnings.append(
                f"reproduced decision {new.status} with gates {new.metrics.gates}; the "
                "recorded decision follows from the recorded results"
            )
    else:
        _compare_decision(old, new, report)


def _compare_result(n, a, b, policy, tolerance, scale: float, report, half: bool) -> int:
    """Compare recorded test ``a`` with reproduced test ``b``. Return 1 for a 16-bit flip."""
    label = f"test {n} ({a.kind}: {a.prompt[:40]!r})"
    if (a.kind, a.prompt) != (b.kind, b.prompt):
        report.fail(f"{label}: does not match the stored probe")
        return 0
    report.compared += 1
    close = tolerance.close(a.activation, b.activation, scale)
    if not close:
        report.fail(f"{label}: activation recorded {a.activation}, reproduced {b.activation}")
    if not tolerance.close(a.observed_delta, b.observed_delta, 1.0):
        close = False
        report.fail(f"{label}: Δ recorded {a.observed_delta}, reproduced {b.observed_delta}")
    follows = recorded_pass(a, policy, scale)
    if half and follows not in {None, a.passed}:
        report.fail(f"{label}: recorded passed={a.passed} does not follow from its number")
    elif a.passed != b.passed:
        if half and close and follows is not None:
            report.warnings.append(
                f"{label}: passed={a.passed} recorded, {b.passed} reproduced, at its "
                "threshold within 16-bit rounding"
            )
            return 1
        report.fail(f"{label}: recorded passed={a.passed}, reproduced passed={b.passed}")
    return 0


def _compare_decision(old, new, report) -> None:
    """Gates, balanced accuracy and status must match; causal metrics only warn."""
    if old.metrics is None or old.metrics.gates != new.metrics.gates:
        report.fail(
            f"gates recorded {old.metrics.gates if old.metrics else None}, "
            f"reproduced {new.metrics.gates}"
        )
    if not math.isclose(old.confidence_score, new.confidence_score, abs_tol=1e-6):
        report.fail(
            f"balanced accuracy recorded {old.confidence_score}, reproduced {new.confidence_score}"
        )
    if old.status != new.status:
        report.fail(f"status recorded {old.status}, reproduced {new.status}")

    oc, nc = old.causal_metrics, new.causal_metrics
    if (oc is None) != (nc is None) or (
        oc
        and nc
        and (
            abs(oc.sufficiency_score - nc.sufficiency_score) > 0.1
            or abs(oc.necessity_score - nc.necessity_score) > 0.1
        )
    ):
        report.warnings.append("causal metrics differ (recorded, not gated)")
