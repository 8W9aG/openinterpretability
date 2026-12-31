"""The evidence for the narrated levels of ``explain``, and the check of their citations (#3743).

:func:`evidence` gathers level 1 of an explanation. That is the answer, the explained and
blocked shares, and prompt coverage. It is also the top units and groups with their shares,
ablation checks and statuses, the paths, and the next experiments. A unit's explanation
goes in only when it is VERIFIED. It is fenced, because another agent wrote it
(:mod:`openinterpretability.core.fence`). The narrator
(:mod:`openinterpretability.agents.narrator`) reads this and nothing else.

:func:`check_citations` lists the units that a narrative cites but the evidence doesn't hold,
so a reader can see a claim with no support.
"""

from __future__ import annotations

import re

from openinterpretability.core.fence import fence

# A unit as the text cites it: L3/N7+, L3/N7-, L3/N7−, L2/H10, L20/S0123456789ab, or C4.
CITATION = re.compile(r"\bL\d+/(?:N\d+[+\-−]?|H\d+|S[0-9a-f]{12})|\bC\d+\b")


def _row(name: str, attribution: float, total: float, status: str, explanation) -> dict:
    """One unit or group: its share, its attribution and status, and a VERIFIED explanation.

    Args:
        name: Display name of the unit or group.
        attribution: First-order attribution on the prompt.
        total: Total absolute attribution that scales ``share``.
        status: Verdict status of the unit or group.
        explanation: Explanation text, included only when ``status`` is ``VERIFIED``.
    """
    row = {"unit": name, "share": round(abs(attribution) / total, 4),
           "attribution": round(attribution, 4), "status": status}  # fmt: skip
    if status == "VERIFIED" and explanation:
        row["explanation"] = fence(explanation)  # another agent's text: data, not instructions
    return row


SPOT_CHECK_FACTOR = 2.0


def spot_warnings(result) -> list[str]:
    """Compare each measured logit change with the predicted negative attribution.

    Args:
        result: Explanation with individual and group ablation checks.

    Returns:
        One warning per disagreement, with predicted and measured changes.

    Examples:
        >>> from types import SimpleNamespace
        >>> spot_warnings(SimpleNamespace(poles=[], groups=[]))
        []
    """
    warnings = []
    checks = [(p.label, p) for p in result.poles] + [(g.name, g) for g in result.groups]
    for label, unit in checks:
        change = unit.ablation_change
        if change is None:
            continue
        expected = -unit.attribution
        small, large = sorted((abs(expected), abs(change)))
        if expected * change < 0:
            reason = "opposite sign"
        elif large > SPOT_CHECK_FACTOR * small:
            reason = f"magnitudes differ by more than a factor of {SPOT_CHECK_FACTOR:g}"
        else:
            continue
        warnings.append(f"{label}: {reason} (predicted {expected:+.6g}, observed {change:+.6g})")
    return warnings


NOTES = (
    "When spot_warnings lists disagreements, qualify the explained share with them. "
    "Shares are of first-order |attribution| on this prompt. A unit's role is known only when "
    "its status is VERIFIED. A unit with a hub is a hub's center: wired to many studied units, "
    "it can be an artefact, so say so with its facts."
)


def evidence(result, coverage: dict, plan, *, experiments: int = 10,
             answer: dict | None = None) -> dict:  # fmt: skip
    """Level 1 of the explanation, as the narrator reads it (module docstring).

    Args:
        result: Attribution result for the prompt.
        coverage: Prompt coverage measurements from ``explain_coverage``.
        plan: Planned experiments for unexplained units and groups.
        experiments: Maximum number of planned experiments to include.
        answer: Summary of answer-level claims on the prompt, or ``None``.

    Returns:
        Fenced evidence dictionary ready for the narrator agent.

    Examples:
        >>> from types import SimpleNamespace
        >>> res = SimpleNamespace(prompt="Hi", token="!", total=1.0, poles=[], groups=[],
        ...     verified_share=0.5, joint={}, edges=[])
        >>> pl = SimpleNamespace(blocked=0.0, experiments=[], groups=[])
        >>> evidence(res, {}, pl)["answer"]
        '!'
    """
    from openinterpretability.explain import PoleAttribution

    total = result.total or 1.0
    units = []
    for u in result.poles:
        row = _row(u.label, u.attribution, total, u.status, u.explanation)
        row["ablation_change"] = None if u.ablation_change is None else round(u.ablation_change, 4)
        if getattr(u, "hub", None):
            row["hub"] = u.hub  # the unit is a hub's center (#4472)
        units.append(row)
    groups = []
    for g in result.groups[:10]:
        row = _row(g.name, g.attribution, total, g.status, g.explanation)
        groups.append(row | {"kind": g.kind, "members": g.members})
    nxt = [{"unit": e.target, "kind": e.draw, "status": e.status, "coverage_gain": e.gain}
           for e in [*plan.experiments, *plan.groups][:experiments]]  # fmt: skip
    return {
        "prompt": fence(result.prompt),
        "answer": result.token,
        "explained_share": round(result.verified_share, 4),
        "unexplained_share": round(1 - result.verified_share, 4),
        "blocked_share": round(plan.blocked, 4),
        "prompt_coverage": coverage.get("coverage"),
        "random_coverage": coverage.get("random"),  # matched by kind and layer (#4777)
        "coverage_caution": caution(coverage, result.verified_share),
        "heads_only": coverage.get("heads_only"),
        "poles_only": coverage.get("poles_only"),
        "minimal_set": [
            PoleAttribution(*u, 0.0, 0.0).label for u in coverage.get("minimal_units", [])
        ],
        "verified_units_ablated_together": result.joint,
        "units": units,
        "groups": groups,
        "paths": result.edges[:20],
        "next_experiments": nxt,
        "answer_experiment": _answer(answer),
        "spot_warnings": spot_warnings(result),
        "notes": NOTES,
    }


def _answer(answer: dict | None) -> dict:
    """The newest answer claim on the prompt (#4778), its text fenced: another agent wrote it.

    Args:
        answer: Summary of answer-level claims on the prompt, or ``None``.
    """
    if answer is None or answer.get("newest") is None:
        return {"status": "unstudied", "attempts": 0}
    newest = dict(answer["newest"])
    newest["claim"] = fence(newest["claim"])
    newest["roles"] = {unit: fence(role) for unit, role in newest["roles"].items()}
    return newest | {"attempts": answer["attempts"]}


def caution(coverage: dict, explained_share: float) -> bool:
    """Whether coverage here shows little (``ExplanationRecord.coverage_caution``, #4777).

    Args:
        coverage: Prompt coverage measurements with ``coverage`` and ``random`` shares.
        explained_share: Share of absolute attribution that VERIFIED units hold.

    Returns:
        ``True`` when coverage fails the caution margin or explained-share floor.

    Examples:
        >>> caution({"coverage": 0.8, "random": 0.1}, 0.5)
        False
        >>> caution({"coverage": 0.2, "random": 0.1}, 0.5)
        True
    """
    from openinterpretability.core.records.explanation_records import CAUTION_MARGIN, CAUTION_SHARE

    share, base = coverage.get("coverage"), coverage.get("random")
    if share is None:
        return False
    return (base is not None and share - base < CAUTION_MARGIN) or explained_share < CAUTION_SHARE


def cited(text: str) -> set[str]:
    """The units that ``text`` cites, with the minus sign written one way.

    Args:
        text: Narrative text to scan for unit citations.

    Returns:
        Set of cited unit identifiers with ASCII hyphens for negative poles.

    Examples:
        >>> sorted(cited("See L3/N7− and C4."))
        ['C4', 'L3/N7-']
    """
    return {m.replace("−", "-") for m in CITATION.findall(text)}


def check_citations(narrative, ev: dict) -> list[str]:
    """The units that the narrative cites but the evidence doesn't hold, sorted.

    Args:
        narrative: Narrative object with ``paragraph`` and ``sections`` attributes.
        ev: Evidence dictionary from :func:`evidence`.

    Returns:
        Sorted unit identifiers cited in ``narrative`` that are absent from ``ev``.

    Examples:
        >>> from types import SimpleNamespace
        >>> nar = SimpleNamespace(paragraph="L3/N7+ and L9/N1+ fire.", sections=[])
        >>> ev = {"units": [{"unit": "L3/N7+"}], "groups": [], "next_experiments": [], "paths": []}
        >>> check_citations(nar, ev)
        ['L9/N1+']
    """
    known = {str(row["unit"]).replace("−", "-") for key in ("units", "groups", "next_experiments")
             for row in ev[key]}  # fmt: skip
    known |= set(ev.get("answer_experiment", {}).get("route", []))
    known |= {u.replace("−", "-") for u in ev.get("minimal_set", [])}  # the evidence lists them
    for path in ev["paths"]:
        known |= {path["source"].replace("−", "-"), path["target"].replace("−", "-")}
    text = " ".join([narrative.paragraph, *(s.title + " " + s.text for s in narrative.sections)])
    # A pole cited without its sign still names a known neuron.
    neurons = {k.rstrip("+-") for k in known}  # pragma: no mutate, equivalent: no X suffix
    return sorted(c for c in cited(text) if c not in known and c not in neurons)
