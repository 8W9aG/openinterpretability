"""Private measurement and comparison helpers for :mod:`openinterpretability.reproduce`."""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

from openinterpretability.core.schemas import AuditRecord
from openinterpretability.half_precision import recorded_pass, rederived
from openinterpretability.harness.runtime.layer_major import map_layer_major, prompt_tokens

if TYPE_CHECKING:
    from openinterpretability.reproduce import Tolerance


def _review_again(record: AuditRecord, runner):
    """The record's probes and pairs measured again, under its own policy and reviewer.

    Args:
        record: Audit record holding the submission, probes, and policy.
        runner: Hook runner for re-measuring probes and pairs.
    """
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
    """``max_activation`` is the top example's peak, and the first-token floor reproduces.

    Args:
        sub: Submission holding top examples and first-token floor flag.
        unit: Target unit extracted from the submission.
        runner: Hook runner for checking the first-token floor.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
    """
    peak = max((e.max_activation for e in sub.top_examples), default=None)
    if peak is not None and not math.isclose(scale, peak, rel_tol=1e-9, abs_tol=1e-12):
        report.fail(f"max_activation {scale} is not the top example's peak {peak}")
    if sub.first_token_floor is not None:  # judged against the scan's scale (protocol 0.8)
        from openinterpretability.core.schemas import ReviewPolicy
        from openinterpretability.harness.scanning.scan import has_first_token_floor

        read = partial(unit.strengths, runner)
        if has_first_token_floor(runner, read, scale, ReviewPolicy()) != sub.first_token_floor:
            report.fail(f"first_token_floor {sub.first_token_floor} does not reproduce")


def _check_examples(
    examples, unit, runner, tolerance: Tolerance, scale: float, report, stray: int = 0
) -> None:
    """Each top example's tokens and activations, measured layer-major when streamed.

    Up to ``stray`` tokens of each example may differ beyond ``tolerance``, as a warning.

    Args:
        examples: Recorded top examples to re-measure.
        unit: Target unit extracted from the submission.
        runner: Hook runner for measuring token activations.
        tolerance: Numeric tolerance for per-token comparisons.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
        stray: Maximum differing tokens allowed as a warning.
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
    """Top example ``n``'s tokens and per-token activations (``strengths``), and its peak.

    Args:
        n: One-based index of the top example.
        ex: Recorded top example holding tokens and activations.
        unit: Target unit extracted from the submission.
        runner: Hook runner used to encode and decode tokens.
        tolerance: Numeric tolerance for per-token comparisons.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
        strengths: Newly measured per-token strengths tensor.
        stray: Maximum differing tokens allowed as a warning.
    """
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
    """Re-draw the record's corpus sample: the same documents, holding every top example.

    Args:
        prov: Submission provenance holding corpus sample metadata.
        examples: Recorded top examples that must appear in the sample.
        runner: Hook runner supplying the tokenizer.
        texts: Documents of the scan corpus.
        corpus_sha: SHA-256 hex digest of the provided corpus.
        report: Report collecting mismatches and warnings.
    """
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
    """Re-measure explanation score windows and warn if scores or labels differ.

    Args:
        old: Recorded explanation scores from the verdict.
        runner: Hook runner for re-measuring window activations.
        unit: Target unit extracted from the submission.
        tolerance: Numeric tolerance for window activation comparisons.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
    """
    from openinterpretability.harness.scoring.explanation_scores import remeasure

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


def _compare_verdicts(
    old, new, tolerance: Tolerance, scale: float, report, *, half: bool = False
) -> None:
    """Each test's numbers and result, then the decision.

    For a 16-bit record (``half``), a result may flip where 16-bit rounding moves a number
    across its threshold. The flip is only a warning when the numbers agree within
    ``tolerance`` and the recorded result follows from the recorded number. The recorded
    decision must then follow exactly from the recorded results.

    Args:
        old: Recorded verdict from the audit record.
        new: Newly evaluated verdict.
        tolerance: Numeric tolerance for test activations and deltas.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
        half: If true, allow 16-bit threshold flips as warnings.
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
    """Compare recorded test ``a`` with reproduced test ``b``.

    Return 1 for a 16-bit flip, or 0 otherwise.

    Args:
        n: One-based index of the test result.
        a: Recorded test result.
        b: Newly measured test result.
        policy: Review policy used to re-derive pass status.
        tolerance: Numeric tolerance for activation and delta comparisons.
        scale: Recorded ``max_activation`` scale.
        report: Report collecting mismatches and warnings.
        half: If true, allow a 16-bit threshold flip as a warning.
    """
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
    """Compare verdict gates, balanced accuracy, status, and causal metrics.

    Gates, balanced accuracy and status must match. Causal metrics only warn.

    Args:
        old: Recorded verdict from the audit record.
        new: Newly evaluated verdict.
        report: Report collecting mismatches and warnings.
    """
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
