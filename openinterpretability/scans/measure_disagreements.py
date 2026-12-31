"""Rank the texts and pairs where a draft's claim and the unit disagree (#9221).

A proposer improves a draft only where it sees the draft fail. This module collects the
candidate texts for one draft. They are the mined near misses (#9208), the draft's own texts
(#8945) and the mock reviewer's probes (#9212). It measures each one, and asks Jev if the claim
predicts that the unit fires on it. The report shows only the most confident disagreements.

Jev's answers only rank. They never enter a gate, a verdict or a record. Its cutoffs come
from stored reviews (``docs/analyses/disagreement-ranking.md``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from openinterpretability.agents import jev
from openinterpretability.core.fence import fence

if TYPE_CHECKING:
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.agents.reviewer import AdversarialProbe
    from openinterpretability.core.schemas import ReviewPolicy, ScanEvidence

LISTED = 8
"""The most texts in each list, so that the proposer's context stays small."""

Transport = Callable[[dict[str, Any], str], dict[str, Any]]


def candidate_texts(
    evidence: ScanEvidence,
    draft: HypothesisDraft,
    probes: Iterable[AdversarialProbe] = (),
    texts: Iterable[str] = (),
) -> dict[str, str]:
    """Return each candidate text once, with the source that gave it first.

    Args:
        evidence: Scan evidence, with its mined near misses when it has them.
        draft: The draft, with its ``self_checks``.
        probes: The mock reviewer's probes.
        texts: Other texts that the proposer wrote.

    Returns:
        The source of each text: ``near miss``, ``self-check``, ``mock probe`` or ``text``.

    Examples:
        >>> from types import SimpleNamespace as NS
        >>> draft = NS(self_checks=[NS(text="a b")])
        >>> candidate_texts(NS(near_misses=None), draft, [NS(text="a b")], ["c d"])
        {'a b': 'self-check', 'c d': 'text'}
    """
    mined = evidence.near_misses
    near = [*mined.inactive, *mined.weak] if mined else []
    sources = (
        ("near miss", [m.example.text for m in near]),
        ("self-check", [c.text for c in draft.self_checks]),
        ("mock probe", [p.text for p in probes]),
        ("text", list(texts)),
    )
    found: dict[str, str] = {}
    for source, group in sources:
        for text in group:
            found.setdefault(text, source)
    return found


def rank_disagreements(
    rows: Sequence[dict[str, Any]], threshold: float = jev.CLAIM_THRESHOLD
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the measured texts where the claim and the unit disagree, the surest first.

    Args:
        rows: One row for each text, with ``active`` (measured) and ``claim_p``, Jev's
            probability that the claim predicts activity.
        threshold: The claim predicts activity at this probability or above.

    Returns:
        ``(too_narrow, too_broad)``. In the first list the unit fires and the claim says
        inactive, which costs specificity. In the second the unit is quiet and the claim
        says active, which costs sensitivity.

    Examples:
        >>> rows = [{"active": True, "claim_p": 0.2}, {"active": True, "claim_p": 0.1},
        ...         {"active": False, "claim_p": 0.9}, {"active": False, "claim_p": 0.1}]
        >>> narrow, broad = rank_disagreements(rows, 0.5)
        >>> [r["claim_p"] for r in narrow], [r["claim_p"] for r in broad]
        ([0.1, 0.2], [0.9])
    """
    narrow = [r for r in rows if r["active"] and r["claim_p"] < threshold]
    broad = [r for r in rows if not r["active"] and r["claim_p"] >= threshold]
    return (
        sorted(narrow, key=lambda r: r["claim_p"]),
        sorted(broad, key=lambda r: -r["claim_p"]),
    )


def claimed_change(p_base: float, p_counterfactual: float) -> int:
    """Return the sign of the change that the claim predicts for a pair, or 0 for none.

    Args:
        p_base: Jev's probability that the claim predicts activity on the base prompt.
        p_counterfactual: The same for the counterfactual prompt.

    Returns:
        1 when the base is the stronger side, -1 when the counterfactual is, 0 when the two
        probabilities are closer than ``jev.CHANGE_THRESHOLD``.

    Examples:
        >>> claimed_change(1.0, 0.0), claimed_change(0.0, 1.0), claimed_change(0.5, 0.5)
        (1, -1, 0)
    """
    difference = p_base - p_counterfactual
    if abs(difference) < jev.CHANGE_THRESHOLD:
        return 0
    return 1 if difference > 0 else -1  # pragma: no mutate, equivalent: 0 returned above


def measured_change(delta: float, policy: ReviewPolicy) -> int:
    """Return the sign of a pair's measured change, or 0 within the absolute tolerance.

    Args:
        delta: The observed delta, (base - counterfactual) / max activation.
        policy: The review policy. Its ``delta_abs_tolerance`` is the size of a control.

    Returns:
        1 when the base is the stronger side, -1 when the counterfactual is, 0 for no change.

    Examples:
        >>> from openinterpretability.core.schemas import ReviewPolicy
        >>> [measured_change(d, ReviewPolicy()) for d in (0.5, -0.5, 0.0)]
        [1, -1, 0]
    """
    if abs(delta) <= policy.delta_abs_tolerance:
        return 0
    return 1 if delta > 0 else -1  # pragma: no mutate, equivalent: 0 returned above


def _judge_pairs(
    rows: Sequence[dict[str, Any]], probabilities: Sequence[float], policy: ReviewPolicy
) -> list[dict[str, Any]]:
    """Add the claimed and the measured change to each measured pair, and if it is kept.

    Args:
        rows: The measured pairs of :func:`~openinterpretability.scans.measure_pairs.measure_pairs`.
        probabilities: Jev's answer for each pair's base and counterfactual, in turn.
        policy: The review policy.

    Returns:
        The pairs. ``keep`` is true when the claimed change is the measured one, and the
        pair also passes the review's delta check (#9210).
    """
    judged = []
    for row, p_base, p_cf in zip(rows, probabilities[::2], probabilities[1::2], strict=True):
        claimed = claimed_change(p_base, p_cf)
        measured = measured_change(row["observed_delta"], policy)
        judged.append(
            row | {"claimed_change": claimed, "measured_change": measured,
                   "keep": claimed == measured and row["agrees"]}
        )  # fmt: skip
    return judged


def disagreements_report(
    runner: Any,
    evidence: ScanEvidence,
    draft: HypothesisDraft,
    policy: ReviewPolicy,
    *,
    probes: Iterable[AdversarialProbe] = (),
    texts: Iterable[str] = (),
    pairs: Iterable[tuple[str, str, float]] = (),
    transport: Transport | None = None,
) -> dict[str, Any]:
    """Measure a draft's candidate texts and pairs, and rank where the claim is wrong.

    Args:
        runner: Loaded model hook runner with a tokenizer.
        evidence: Scan evidence that names the unit and holds its top examples.
        draft: The draft whose ``explanation`` is the claim.
        policy: The review policy, for the active line and the delta check.
        probes: The mock reviewer's probes.
        texts: Other candidate texts.
        pairs: Candidate pairs besides the draft's own, as ``(base, counterfactual, delta)``.
        transport: Optional callable ``(payload, key) -> response`` for testing.

    Returns:
        The unit, the number of measured texts, the two ranked lists with their full
        lengths, and the measured pairs.

    Raises:
        click.ClickException: The claim is inverse, or the evidence has no positive max.

    Examples:
        >>> from types import SimpleNamespace
        >>> disagreements_report(None, SimpleNamespace(claim="inverse"), None, None)
        Traceback (most recent call last):
        ...
        click.exceptions.ClickException: --disagreements reads detector claims only.
    """
    from openinterpretability.cli.auditing.cli_measure import measure_texts
    from openinterpretability.scans.measure_pairs import measure_pairs

    if evidence.claim == "inverse":
        raise click.ClickException("--disagreements reads detector claims only.")
    sources = candidate_texts(evidence, draft, probes, texts)
    readings = measure_texts(runner, evidence, list(sources), policy)
    rows = [r | {"source": sources[r["text"]]} for r in readings["texts"] if r["measured"]]
    own = [(c.base_prompt, c.counterfactual_prompt, c.expected_delta)
           for c in draft.counterfactuals]  # fmt: skip
    measured = measure_pairs(runner, evidence, [*own, *pairs], policy)["pairs"]
    measured = [row for row in measured if row["measured"]]
    sides = [row[side] for row in measured for side in ("base_prompt", "counterfactual_prompt")]

    def ask(asked: list[str]) -> list[float]:
        """Return Jev's reading of the claim on each text, in one call.

        Args:
            asked: The texts.
        """
        return jev.predict_labels(
            draft.explanation, asked, noun=evidence.identifier.noun, agent="proposer",
            transport=transport,
        )  # fmt: skip

    # The calibration asked about texts and pairs in separate calls, so this does too.
    answers = ask([row["text"] for row in rows])
    rows = [row | {"claim_p": round(p, 4)} for row, p in zip(rows, answers, strict=True)]
    narrow, broad = rank_disagreements(rows)
    return {
        "unit": readings["unit"],
        "activation_threshold": readings["activation_threshold"],
        "measured_texts": len(rows),
        "too_narrow_total": len(narrow),
        "too_broad_total": len(broad),
        "too_narrow": narrow[:LISTED],
        "too_broad": broad[:LISTED],
        "pairs": _judge_pairs(measured, ask(sides), policy),
    }


CHANGE_WORDS = {1: "base stronger", 0: "no change", -1: "counterfactual stronger"}


def _list_lines(title: str, rows: Sequence[dict[str, Any]], total: int) -> list[str]:
    """Return one ranked list as lines, with its texts fenced.

    Args:
        title: What the list shows.
        rows: The listed texts, the surest first.
        total: How many texts disagree this way, with the ones that are not listed.

    Returns:
        The title, and the fenced texts when there are any.
    """
    lines = [f"{title}: {total}" + (f", the surest {len(rows)} shown" if len(rows) < total else "")]
    if rows:
        # A near miss is corpus text and a probe is another agent's, so both stay in a fence.
        shown = [
            f"{n}. {r['fraction']:.3f} × max at {r['peak_token']!r}, claim {r['claim_p']:.2f}, "
            f"{r['source']}: {r['text']!r}"
            for n, r in enumerate(rows, 1)
        ]
        lines.append(fence("\n".join(shown)))
    return lines


def format_disagreements(report: dict[str, Any]) -> str:
    """Return the report of :func:`disagreements_report` as text for the proposer.

    Args:
        report: The report.

    Returns:
        The two ranked lists, then one line for each pair.

    Examples:
        >>> print(format_disagreements({
        ...     "unit": "m L1/N2+", "activation_threshold": 0.25, "measured_texts": 4,
        ...     "too_narrow_total": 0, "too_broad_total": 0, "too_narrow": [], "too_broad": [],
        ...     "pairs": []}))
        m L1/N2+: 4 texts measured; active at or above 0.25 × max. Jev read the claim.
        Unit fires, claim says inactive (too narrow, costs specificity): 0
        Unit quiet, claim says active (too broad, costs sensitivity): 0
    """
    lines = [
        f"{report['unit']}: {report['measured_texts']} texts measured; active at or above "
        f"{report['activation_threshold']:g} × max. Jev read the claim."
    ]
    lines += _list_lines(
        "Unit fires, claim says inactive (too narrow, costs specificity)",
        report["too_narrow"], report["too_narrow_total"],
    )  # fmt: skip
    lines += _list_lines(
        "Unit quiet, claim says active (too broad, costs sensitivity)",
        report["too_broad"], report["too_broad_total"],
    )  # fmt: skip
    for row in report["pairs"]:
        lines.append(
            f"{'keep ' if row['keep'] else 'check'}  claim: {CHANGE_WORDS[row['claimed_change']]}; "
            f"unit: {CHANGE_WORDS[row['measured_change']]} ({row['observed_delta']:+.3f}, expected "
            f"{row['expected_delta']:+.3f})  {row['base_prompt']!r} -> "
            f"{row['counterfactual_prompt']!r}"
        )
    return "\n".join(lines)


def _run_disagreements_mode(
    evidence_file: Path,
    hypothesis_file: Path,
    probes_file: Path | None,
    texts: Sequence[str],
    pairs: Sequence[tuple[str, str, float]],
    policy: ReviewPolicy,
    as_json: bool,
    device: str,
    dtype: str,
) -> None:
    """Read the draft and the probes, rank the disagreements, and print the report.

    Args:
        evidence_file: Path to the scan evidence JSON file.
        hypothesis_file: Path to the draft JSON file.
        probes_file: Path to the mock reviewer's probes, or ``None``.
        texts: Other candidate texts.
        pairs: Other candidate pairs.
        policy: The review policy.
        as_json: Print JSON, not lines of text.
        device: The device to run the model on.
        dtype: The dtype to load the model in.

    Raises:
        click.UsageError: A pair's expected delta is not finite.
        click.ClickException: Jev has no key or its call failed, or the report can't be made.
    """
    from openinterpretability.agents.proposer import HypothesisDraft
    from openinterpretability.cli.auditing.cli_measure import _echo_json, _load_evidence_runner
    from openinterpretability.core.exceptions import AgentError
    from openinterpretability.scans.measure_pairs import check_finite_deltas
    from openinterpretability.sessions.mock_review import load_mock_probes

    check_finite_deltas(pairs)
    draft = HypothesisDraft.model_validate_json(hypothesis_file.read_bytes())
    probes = load_mock_probes(probes_file) if probes_file else []
    try:
        jev.api_key()  # before the model loads, so a missing key fails at once
        evidence, runner = _load_evidence_runner(evidence_file, device, dtype)
        report = disagreements_report(
            runner, evidence, draft, policy, probes=probes, texts=texts, pairs=pairs
        )
    except AgentError as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_json(report) if as_json else click.echo(format_disagreements(report))
