"""Compact summaries of records, submissions, scan evidence and a unit's history.

``open-interpretability show`` prints these, so agents need not open a big file to learn a little.
A record can be 300 KB, an ``ev.json`` 500 KB and an experiment page 25 KB. An agent
often needs only a verdict, the failed gates and probes, or what a scan found. The files
stay the source of truth, and this only reads them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import (
    ACTIVATION_THRESHOLD,
    AuditRecord,
    NeuronAuditSubmission,
    ScanEvidence,
)

PROMPT_CHARS = 160  # probes and examples are cut to this unless full=True
TOP_EXAMPLES = 5
CONTEXT_TOKENS = 8  # tokens shown before an example's peak


def show(path: Path, full: bool = False) -> str:
    """Summarise ``path``: a record, a submission, a draft, evidence or a unit's directory.

    A draft that doesn't match ``HypothesisDraft`` raises the validation error. So a
    proposer can check its answer with ``show`` where ``uv run python`` is denied (#3258).

    For a directory, it lists every experiment on the unit, oldest first, with each
    page's Discussion.

    Args:
        path: File or unit directory to summarise.
        full: Show full prompts, notes and examples without clipping.

    Returns:
        The summary.

    Raises:
        ValueError: ``path`` is a file of another kind.

    Examples:
        >>> path = getfixture("tmp_path") / "notes.json"
        >>> _ = path.write_text("{}")
        >>> show(path)
        Traceback (most recent call last):
        ValueError: ...notes.json is not a record, submission, hypothesis draft or scan evidence
    """
    if path.is_dir():
        return show_unit(path, full)
    text = path.read_bytes().decode()
    data = json.loads(text)  # to tell the kinds apart; strict models validate the text
    if "submission" in data:
        return show_record(AuditRecord.model_validate_json(text), path, full)
    if "natural_language_explanation" in data:
        return show_submission(NeuronAuditSubmission.model_validate_json(text))
    if "top_examples" in data:
        return show_evidence(ScanEvidence.model_validate_json(text), full)
    if "counterfactuals" in data:  # a proposer's answer, before `audit --hypothesis`
        from openinterpretability.agents.proposer import HypothesisDraft

        return show_draft(HypothesisDraft.model_validate_json(text))
    raise ValueError(f"{path} is not a record, submission, hypothesis draft or scan evidence")


def show_unit(unit_dir: Path, full: bool = False) -> str:
    """Every experiment on the unit in ``unit_dir``, oldest first, with each page's Discussion.

    Args:
        unit_dir: Directory containing experiment JSON records for one unit.
        full: Show full prompts, notes and examples without clipping.

    Returns:
        The summary of each experiment.

    Raises:
        ValueError: The directory holds no record.

    Examples:
        >>> show_unit(getfixture("tmp_path"))
        Traceback (most recent call last):
        ValueError: no experiment records in ...
    """
    records = sorted(
        ((AuditRecord.model_validate_json(p.read_bytes()), p) for p in unit_dir.glob("*.json")),
        key=lambda rp: rp[0].verdict.timestamp.timestamp() if rp[0].verdict else 0,
    )
    if not records:
        raise ValueError(f"no experiment records in {unit_dir}")
    parts = [f"{len(records)} experiment(s) in {unit_dir}, oldest first"]
    parts += [show_record(record, path, full) for record, path in records]
    return "\n\n".join(parts)


def show_record(record: AuditRecord, path: Path | None = None, full: bool = False) -> str:
    """A record's verdict, failed gates and probes, scores and hypothesis.

    Args:
        record: Audit record to summarise.
        path: Record JSON path, used to label the record and locate its Discussion page.
        full: Show full probes, notes and Discussion text without clipping.

    Returns:
        The summary.

    Examples:
        >>> from types import SimpleNamespace
        >>> sub = SimpleNamespace(
        ...     identifier=SimpleNamespace(slug="m/L0/N1-positive"),
        ...     submitting_agent_model="model-a", provenance=None,
        ...     natural_language_explanation="Fires on months.",
        ...     activating_tokens=[" May"], lookahead=SimpleNamespace(is_lookahead=False),
        ...     max_activation=None, counterfactuals=[])
        >>> show_record(SimpleNamespace(submission=sub, verdict=None)).splitlines()[0]
        'm/L0/N1-positive · not reviewed'
    """
    sub, verdict = record.submission, record.verdict
    name = f"{sub.identifier.slug}" + (f" · {path.stem}" if path else "")
    if verdict is None:
        return f"{name} · not reviewed\n{show_submission(sub)}"
    status = f"{verdict.status} {verdict.confidence_score:.2f}"
    protocol = verdict.policy.protocol_version if verdict.policy else "< 0.2"
    lines = [
        f"== {name} · {status} (protocol {protocol})"
        + (" · self-reviewed" if record.self_reviewed else "")
    ]
    lines.append(
        f"Proposer {sub.submitting_agent_model} · reviewer {verdict.reviewer_agent_model}"
        + _selection(sub)
        + (f" · supersedes {sub.supersedes}" if sub.supersedes else "")
    )
    lines += _hypothesis(sub)
    lines += _metrics(verdict)
    lines += _failed_probes(record, full)
    # Notes and the page's Discussion are text anyone's PR could write: fence them as data.
    if verdict.notes:
        lines.append(f"Notes:\n{fence(_clip(verdict.notes, full, 400))}")
    if path is not None and (discussion := _discussion(path.with_suffix(".md"))):
        lines.append(f"Discussion:\n{fence(_clip(discussion, full, 1200))}")
    return "\n".join(lines)


def _metrics(verdict) -> list[str]:
    """Failed gates, the review's rates, and the scores recorded beside them.

    Args:
        verdict: Verdict object whose metrics and scores to format.
    """
    lines, m = [], verdict.metrics
    if m is not None:
        failed = [g for g, ok in m.gates.items() if not ok]
        lines.append("Failed gates: " + (", ".join(failed) if failed else "none"))
        rates = [
            ("specificity", m.specificity),
            ("sensitivity", m.sensitivity),
            ("balanced accuracy", m.balanced_accuracy),
            ("counterfactuals", m.counterfactual_reproduction),
        ]
        line = " · ".join(f"{k} {v:.2f}" for k, v in rates if v is not None)
        if m.confound_baseline_accuracy is not None:
            line += f" · best baseline ({m.confound_baseline}) {m.confound_baseline_accuracy:.2f}"
        lines.append(line)
    if (s := verdict.explanation_scores) is not None:
        scores = [("detection", s.detection), ("fuzzing", s.fuzzing)]
        lines.append(
            "Explanation scores: "
            + " · ".join(f"{k} {v.balanced_accuracy:.2f}" for k, v in scores if v is not None)
        )
    if (c := verdict.causal_metrics) is not None:
        lines.append(
            f"Causal: sufficiency {c.sufficiency_score:.2f} · necessity {c.necessity_score:.2f}"
        )
    return lines


def show_submission(sub: NeuronAuditSubmission) -> str:
    """A submission's unit, proposer, selection and hypothesis.

    Args:
        sub: Neuron audit submission to summarise.

    Returns:
        The summary.

    Examples:
        >>> from types import SimpleNamespace
        >>> sub = SimpleNamespace(
        ...     identifier=SimpleNamespace(slug="m/L0/N1-positive"),
        ...     submitting_agent_model="model-a", provenance=None,
        ...     natural_language_explanation="Fires on months.",
        ...     activating_tokens=[" May"], lookahead=SimpleNamespace(is_lookahead=False),
        ...     max_activation=None, counterfactuals=[])
        >>> show_submission(sub).splitlines()[-2:]
        ["Tokens: ' May' · mechanism retrospective", 'Counterfactuals: 0']
    """
    lines = [
        f"== {sub.identifier.slug} · submission by {sub.submitting_agent_model}{_selection(sub)}"
    ]
    lines += _hypothesis(sub)
    lines.append(f"Counterfactuals: {len(sub.counterfactuals)}")
    return "\n".join(lines)


def show_draft(draft) -> str:
    """A proposer's hypothesis draft: its explanation, mechanism and counterfactual pairs.

    Args:
        draft: A valid ``HypothesisDraft``.

    Returns:
        The summary.

    Examples:
        >>> from types import SimpleNamespace
        >>> draft = SimpleNamespace(explanation="Fires on months.", activating_tokens=[" May"],
        ...     mechanism="retrospective", target_upcoming_tokens=[], counterfactuals=[], rivals=[],
        ...     output_effect=None)
        >>> show_draft(draft).splitlines()[-1]
        '0 counterfactual pair(s), 0 rival(s), no output effect'
    """
    lines = [
        f"Hypothesis draft:\n{fence(draft.explanation)}",
        f"Tokens: {_tokens(draft.activating_tokens)} · mechanism {draft.mechanism}"
        + (f" → {_tokens(draft.target_upcoming_tokens)}" if draft.target_upcoming_tokens else ""),
        f"{len(draft.counterfactuals)} counterfactual pair(s), {len(draft.rivals)} rival(s), "
        + ("an output effect" if draft.output_effect else "no output effect"),
    ]
    return "\n".join(lines)


def show_evidence(ev: ScanEvidence, full: bool = False) -> str:
    """What a scan found: its corpus, peak and top examples.

    Args:
        ev: Scan evidence to summarise.
        full: Show all top examples without clipping tokens.

    Returns:
        The summary.

    Examples:
        >>> from types import SimpleNamespace
        >>> peak = SimpleNamespace(tokens=["in", " May"], max_token_index=1, max_activation=2.5)
        >>> scan = SimpleNamespace(identifier=SimpleNamespace(slug="m/L0/N1-positive"),
        ...     provenance=None, top_examples=[peak], activation_histogram=None,
        ...     first_token_floor=None, vocabulary_lens=None, correlated_neurons=[],
        ...     opposite_pole=None)
        >>> show_evidence(scan).splitlines()[-1]
        '    2.500  in[ May]'
    """
    lines = [f"== {ev.identifier.slug} · scan evidence"]
    if (p := ev.provenance) is not None:
        window = f", {p.snippet_tokens}-token windows" if p.snippet_tokens else ""
        lines.append(
            f"Corpus {p.corpus}: {p.n_snippets} snippets, {p.tokens_scanned:,} tokens{window}"
            + (f" · selection {p.selection} (seed {p.seed})" if p.seed is not None else "")
        )
    top = ev.top_examples[0].max_activation if ev.top_examples else 0.0
    line = f"Max activation {top:.3f}"
    if ev.activation_histogram is not None and top > 0:
        share = ev.activation_histogram.share_at_least(ACTIVATION_THRESHOLD * top)
        line += f" · ≥ {ACTIVATION_THRESHOLD:g}×max on at least {share:.1%} of tokens"
    if ev.first_token_floor:
        line += " · first-token floor"
    lines.append(line)
    shown = ev.top_examples if full else ev.top_examples[:TOP_EXAMPLES]
    lines.append(
        f"Top examples ({len(shown)} of {len(ev.top_examples)}), peak token in [brackets]:"
    )
    lines += [f"  {ex.max_activation:7.3f}  {_peak(ex, full)}" for ex in shown]
    if (lens := ev.vocabulary_lens) is not None:
        lines.append(f"Logit lens promotes: {_tokens(lens.logit_promoted)}")
        lines.append(f"Logit lens suppresses: {_tokens(lens.logit_suppressed)}")
    if ev.correlated_neurons:
        sign = {"positive": "+", "negative": "−"}
        lines.append(
            "Co-activating poles: "
            + ", ".join(
                f"N{n.neuron_idx}{sign[n.pole]} (lift ≥ {n.coactivation_lift_lower:.1f})"
                for n in ev.correlated_neurons[:5]
            )
        )
    if (op := ev.opposite_pole) is not None and op.top_examples:
        ex = op.top_examples[0]
        lines.append(f"Opposite pole ({op.pole}) peak {ex.max_activation:.3f}: {_peak(ex, full)}")
    return "\n".join(lines)


def _selection(sub) -> str:
    """Format the submission's selection method and seed, or an empty string.

    Args:
        sub: Submission holding provenance fields.
    """
    p = sub.provenance
    if p is None:
        return ""
    return f" · selection {p.selection}" + (f" (seed {p.seed})" if p.seed is not None else "")


def _hypothesis(sub) -> list[str]:
    """Format the fenced explanation, activating tokens and mechanism lines.

    Args:
        sub: Submission holding the hypothesis fields.
    """
    return [
        f"Hypothesis:\n{fence(sub.natural_language_explanation)}",
        f"Tokens: {_tokens(sub.activating_tokens)} · mechanism "
        + ("lookahead" if sub.lookahead.is_lookahead else "retrospective")
        + (f" · max activation {sub.max_activation:.3f}" if sub.max_activation else ""),
    ]


def _failed_probes(record: AuditRecord, full: bool) -> list[str]:
    """Format failed adversarial test counts and per-probe details.

    Args:
        record: Audit record containing verdict probe results.
        full: Show full probe prompts without clipping.
    """
    verdict = record.verdict
    results = verdict.adversarial_test_results
    failed = [r for r in results if r.measured and not r.passed]
    if not results:
        return []
    line = f"Failed probes: {len(failed)} of {len(results)}"
    peak = record.submission.max_activation
    if verdict.policy is not None and peak:
        line += f" (active line {verdict.policy.activation_threshold * peak:.3f})"
    lines = [line + (":" if failed else "")]
    for r in failed:
        if r.kind == "counterfactual":
            got = f"Δ {_num(r.observed_delta)} vs expected {_num(r.expected_delta)}"
        else:
            expected = "active" if r.expected_active else "inactive"
            got = f"{_num(r.activation)}, expected {expected}"
        lines.append(f"  ✗ {r.kind.replace('_', ' ')}: {got}: {_clip(r.prompt, full)}")
    return lines


def _discussion(page: Path) -> str:
    """The page's Discussion section without the template comment, or ''.

    Args:
        page: Markdown page path beside the record JSON.
    """
    if not page.exists():
        return ""
    text = page.read_bytes().decode().split("\n## Discussion", 1)
    if len(text) < 2:
        return ""
    body = re.sub(r"<!--.*?-->", "", text[1], flags=re.S)
    return " ".join(body.split())


def _peak(ex, full: bool) -> str:
    """Format an example's tokens around its peak activation token.

    Args:
        ex: Example object with ``tokens`` and ``max_token_index``.
        full: Show every token instead of a window around the peak.
    """
    i = ex.max_token_index
    start = 0 if full else max(0, i - CONTEXT_TOKENS)
    end = len(ex.tokens) if full else i + 3
    before, after = ex.tokens[start:i], ex.tokens[i + 1 : end]
    text = "".join(before) + "[" + ex.tokens[i] + "]" + "".join(after)
    return ("…" if start else "") + text.replace("\n", "⏎")


def _tokens(tokens: list[str], n: int = 10) -> str:
    """Format up to ``n`` token representations with a count of any remaining tokens.

    Args:
        tokens: Token strings to format.
        n: Maximum number of tokens to display.
    """
    shown = ", ".join(repr(t) for t in tokens[:n])
    return shown + (f" (+{len(tokens) - n})" if len(tokens) > n else "")


def _num(x: float | None) -> str:
    """Format a float to three decimal places, or ``"n/a"`` for ``None``.

    Args:
        x: Number to format, or ``None``.
    """
    return "n/a" if x is None else f"{x:.3f}"


def _clip(text: str, full: bool, chars: int = PROMPT_CHARS) -> str:
    """Normalize whitespace in ``text`` and clip it to ``chars`` unless ``full`` is true.

    Args:
        text: Input string to normalize and clip.
        full: Skip length clipping when true.
        chars: Maximum character length before adding an ellipsis.
    """
    text = " ".join(text.split())
    return text if full or len(text) <= chars else text[: chars - 1] + "…"
