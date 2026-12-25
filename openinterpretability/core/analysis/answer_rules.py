"""Decision rules and gate margins for answer experiments (#4778, #4892, #6034, #15476).

:func:`decide` judges :class:`~openinterpretability.core.records.answer_records.AnswerMeasures`
against :class:`~openinterpretability.core.records.answer_records.AnswerPolicy`.
:func:`baseline_rule` picks the ``"all_unit"`` or ``"route_cut"`` baseline under rule 1.2.
:func:`gated_prompts` and :func:`separation` apply rule 1.3 to the separating prompts.
:func:`margins` computes each gate's distance from its threshold for the site page.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from openinterpretability.core.records.answer_records import AnswerMeasures, AnswerPolicy

AnswerStatus = Literal["VERIFIED", "REJECTED", "NEEDS_REVISION"]
AnswerBaseline = Literal["all_unit", "route_cut"]
CAUSAL_GATES = ("necessity", "beats_null", "sufficiency", "patching", "patching_null")
FALLBACK_CAUSAL_GATES = ("route_cut", "beats_null", "patching", "patching_null")
BEFORE_SEPARATION = ("1.0", "1.1", "1.2")  # the rules with no `separation` gate (#15476)


def _rate(results: dict[str, bool]) -> float:
    """Share of prompt outcomes in ``results`` that came out as predicted.

    Args:
        results: Mapping of prompt text to whether the prediction matched.

    Returns:
        Fraction of True entries, or 0.0 when ``results`` is empty.
    """
    return sum(results.values()) / len(results) if results else 0.0


def baseline_rule(measures: AnswerMeasures, policy: AnswerPolicy) -> AnswerBaseline:
    """Return the gate baseline that ``policy`` selects for ``measures`` (#6034).

    Rules 1.0 and 1.1 always use ``"all_unit"``. From rule 1.2, when ``all_cut`` is
    below ``policy.min_all_cut``, the units' effects cancel and ``"route_cut"`` applies.

    Args:
        measures: Causal and prompt measurements for one answer claim.
        policy: Gate thresholds and rule version.

    Returns:
        ``"route_cut"`` under the rule 1.2 fallback, or ``"all_unit"`` otherwise.

    Examples:
        >>> from openinterpretability.core.records.answer_records import AnswerMeasures
        >>> from openinterpretability.core.records.answer_records import AnswerPolicy
        >>> m = AnswerMeasures(
        ...     clean=-1.0, all_cut=-0.1, route_cut=1.5, null_cuts=[0.0],
        ...     sufficiency=-2.0, corrupted_gap=2.0, patching=0.8, null_patching=[0.0],
        ...     controls={"a": True}, probes={"b": True},
        ... )
        >>> baseline_rule(m, AnswerPolicy())
        'route_cut'
    """
    if policy.protocol_version in ("1.0", "1.1"):
        return "all_unit"
    return "all_unit" if measures.all_cut >= policy.min_all_cut else "route_cut"


def gated_prompts(measures: AnswerMeasures, policy: AnswerPolicy) -> list[str]:
    """Return the reviewer's corrupted prompts that the patching gates read.

    From rule 1.3, a separating prompt on which the model does not give the claim's answer
    is left out. Such a prompt says little about the route, and its share can divide by a
    gap near 0 (#15476).

    Args:
        measures: Measurements holding the reviewer's patching shares and the readings.
        policy: Answer policy whose rule version decides if a prompt can be left out.

    Returns:
        The prompts, in the order of ``measures.reviewer_patching``.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> m = N(reviewer_patching={"a": 0.7, "b": 0.2}, separating={"b": N(given=False)})
        >>> gated_prompts(m, N(protocol_version="1.3"))
        ['a']
        >>> gated_prompts(m, N(protocol_version="1.2"))
        ['a', 'b']
    """
    prompts = list(measures.reviewer_patching)
    if policy.protocol_version in BEFORE_SEPARATION:
        return prompts
    left_out = {c for c, reading in measures.separating.items() if not reading.given}
    return [c for c in prompts if c not in left_out]


def separation(measures: AnswerMeasures) -> float | None:
    """Return how clearly the patched route follows the claim and not its rival, in nats.

    Only a separating prompt on which the model gives the claim's answer counts. The value
    is the best :attr:`SeparatingReading.lead` over those prompts (#15476).

    Args:
        measures: Measurements holding the reading of each separating prompt.

    Returns:
        The best lead, or None when the model follows no separating prompt.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> separation(N(separating={"a": N(given=True, lead=1.5), "b": N(given=False, lead=4.0)}))
        1.5
        >>> separation(N(separating={})) is None
        True
    """
    return max((r.lead for r in measures.separating.values() if r.given), default=None)


def decide(measures: AnswerMeasures, policy: AnswerPolicy) -> tuple[AnswerStatus, dict[str, bool]]:
    """Return the verdict status and per-gate booleans under ``policy``.

    VERIFIED when every gate passes. NEEDS_REVISION when the causal gates pass and
    ``separation`` (rule 1.3) or a prompt gate fails. REJECTED otherwise.

    Args:
        measures: Causal and prompt measurements for one answer claim.
        policy: Gate thresholds and rule version that judge ``measures``.

    Returns:
        Pair of ``(status, gates)``.

    Examples:
        >>> from openinterpretability.core.records.answer_records import (
        ...     AnswerMeasures, AnswerPolicy, SeparatingReading)
        >>> followed = SeparatingReading(
        ...     top="7", given=True, patched_top="7",
        ...     claim_answer={"clean": -5.0, "patched": -2.0},
        ...     rival_answer={"clean": -4.0, "patched": -4.5},
        ... )
        >>> m = AnswerMeasures(
        ...     clean=-1.0, all_cut=4.0, route_cut=3.0, null_cuts=[0.1],
        ...     sufficiency=0.7, corrupted_gap=2.0, patching=0.8, null_patching=[0.0],
        ...     reviewer_patching={"a": 0.7, "b": 0.6},
        ...     reviewer_null_patching={"a": [0.0], "b": [0.0]},
        ...     separating={"b": followed}, controls={"c": True}, probes={"p": True},
        ... )
        >>> decide(m, AnswerPolicy())[0]
        'VERIFIED'
    """
    m, p = measures, policy
    null_cut = sum(m.null_cuts) / len(m.null_cuts) if m.null_cuts else 0.0
    beats_null = m.route_cut > 0 and m.route_cut >= p.null_factor * max(null_cut, 0.0)
    patching, patching_null = _patching_gates(m, p)
    if baseline_rule(m, p) == "route_cut":  # rule 1.2: drop the all-unit denominator (#6034)
        gates = {"route_cut": m.route_cut >= p.min_route_cut, "beats_null": beats_null}
        causal: tuple[str, ...] = FALLBACK_CAUSAL_GATES
    else:
        gates = {
            "necessity": m.necessity >= p.min_necessity,
            "beats_null": beats_null,
            "sufficiency": m.sufficiency is not None and m.sufficiency >= p.min_sufficiency,
        }
        causal = CAUSAL_GATES
    gates |= {"patching": patching, "patching_null": patching_null}
    if p.protocol_version not in BEFORE_SEPARATION:  # rule 1.3: the rival must lose (#15476)
        lead = separation(m)
        gates["separation"] = lead is not None and lead > p.min_separation
    gates |= {
        "controls": _rate(m.controls) >= p.min_controls,
        "probes": _rate(m.probes) >= p.min_probes,
    }
    if all(gates.values()):
        return "VERIFIED", gates
    if all(gates[g] for g in causal):
        return "NEEDS_REVISION", gates
    return "REJECTED", gates


def quantile(values: list[float], q: float) -> float:
    """Return the ``q`` quantile of ``values``, interpolated linearly between ranks.

    Args:
        values: Non-empty list of numbers to rank.
        q: Fraction in [0, 1] giving the target quantile.

    Returns:
        Linearly interpolated ``q`` quantile.

    Examples:
        >>> quantile([0.0, 0.2, 0.4, 0.6], 0.5)
        0.30000000000000004
    """
    ranked = sorted(values)
    at = q * (len(ranked) - 1)
    low = int(at)
    high = min(low + 1, len(ranked) - 1)
    return ranked[low] + (ranked[high] - ranked[low]) * (at - low)


def null_level(shares: list[float | None], policy: AnswerPolicy) -> float | None:
    """Return how far one corrupted prompt's random sets move the answer.

    Rule 1.0 reads the mean share. Rule 1.1 and later read the ``null_quantile`` of
    |share|, so large sets can't hide behind negative ones (#4892).

    Args:
        shares: Patching shares from matched random unit sets, with None for unmeasured.
        policy: Answer policy whose rule version selects mean or quantile aggregation.

    Returns:
        Aggregated null patching share, or None when ``shares`` holds no numbers.

    Examples:
        >>> from openinterpretability.core.records.answer_records import AnswerPolicy
        >>> null_level([-0.2, 0.0, 0.2], AnswerPolicy())
        0.2
    """
    found = [s for s in shares if s is not None]
    if not found:
        return None
    if policy.protocol_version == "1.0":
        return sum(found) / len(found)
    return quantile([abs(s) for s in found], policy.null_quantile)


def _patching_gates(m: AnswerMeasures, p: AnswerPolicy) -> tuple[bool, bool]:
    """Return the ``patching`` and ``patching_null`` gate outcomes.

    Args:
        m: Measurements holding proposer and reviewer patching shares.
        p: Policy thresholds and rule version for the patching gates.

    Returns:
        Pair of ``(patching_ok, patching_null_ok)``.
    """
    route = [m.patching]
    nulls = [m.null_patching]
    if p.protocol_version != "1.0":  # rule 1.1: the reviewer's corrupted prompts too
        if len(m.reviewer_patching) < p.min_reviewer_corrupted:
            return False, False
        gated = gated_prompts(m, p)
        route += [m.reviewer_patching[c] for c in gated]
        nulls += [m.reviewer_null_patching.get(c, []) for c in gated]
    levels = [null_level(n, p) for n in nulls]
    patching = all(s is not None and s >= p.min_patching for s in route)
    patching_null = all(v is not None and v <= p.max_null_patching for v in levels)
    return patching, patching_null


def _extreme(values: list[float | None], pick: Callable[[list[float]], float]) -> float | None:
    """Return ``pick`` (min or max) of ``values``, or None when any is unmeasured.

    Args:
        values: Measured numbers, with None marking a missing measurement.
        pick: Reducer such as ``min`` or ``max`` applied when every entry is present.

    Returns:
        Reduced float when every entry is present, or None otherwise.
    """
    found = [v for v in values if v is not None]
    return pick(found) if found and len(found) == len(values) else None


def margins(measures: AnswerMeasures, policy: AnswerPolicy) -> dict[str, dict[str, Any]]:
    """Return each gate's value, threshold line and margin for the page (#4892).

    The margin is positive on the passing side. It is reported, and changes no verdict.
    For ``patching`` the value is the smallest share over the corrupted prompts that the
    gate reads (:func:`gated_prompts`). For ``patching_null`` it is the largest null level
    over them. For ``separation`` it is :func:`separation`.

    Args:
        measures: Causal and prompt measurements of an answer experiment.
        policy: Policy thresholds against which each gate margin is computed.

    Returns:
        Mapping from gate name to ``{value, line, above, margin}``.

    Examples:
        >>> from openinterpretability.core.records.answer_records import AnswerMeasures
        >>> from openinterpretability.core.records.answer_records import AnswerPolicy
        >>> m = AnswerMeasures(
        ...     clean=-1.0, all_cut=-0.1, route_cut=1.5, null_cuts=[0.1],
        ...     sufficiency=-2.0, corrupted_gap=2.0, patching=0.8, null_patching=[0.0],
        ...     reviewer_patching={"a": 0.7, "b": 0.6},
        ...     reviewer_null_patching={"a": [0.0], "b": [0.0]},
        ...     controls={"c": True}, probes={"p": True},
        ... )
        >>> margins(m, AnswerPolicy())["route_cut"]["margin"]
        1.0
    """
    m, p = measures, policy
    null_cut = sum(m.null_cuts) / len(m.null_cuts) if m.null_cuts else 0.0
    gated = gated_prompts(m, p)
    shares = [m.patching, *(m.reviewer_patching[c] for c in gated)]
    nulls = [m.null_patching, *(m.reviewer_null_patching.get(c, []) for c in gated)]
    levels = [null_level(n, p) for n in nulls]
    beats = (m.route_cut / null_cut if null_cut > 0 else None, p.null_factor, True)
    if baseline_rule(m, p) == "route_cut":  # rule 1.2: route_cut replaces necessity/sufficiency
        rows: dict[str, tuple[float | None, float, bool]] = {
            "route_cut": (m.route_cut, p.min_route_cut, True),
            "beats_null": beats,
        }
    else:
        rows = {
            "necessity": (m.necessity, p.min_necessity, True),
            "beats_null": beats,
            "sufficiency": (m.sufficiency, p.min_sufficiency, True),
        }
    rows |= {
        "patching": (_extreme(shares, min), p.min_patching, True),
        "patching_null": (_extreme(levels, max), p.max_null_patching, False),
    }
    if p.protocol_version not in BEFORE_SEPARATION:
        rows["separation"] = (separation(m), p.min_separation, True)
    rows |= {
        "controls": (_rate(m.controls), p.min_controls, True),
        "probes": (_rate(m.probes), p.min_probes, True),
    }
    out = {}
    for gate, (value, line, above) in rows.items():
        margin = None if value is None else (value - line if above else line - value)
        out[gate] = {"value": value, "line": line, "above": above, "margin": margin}
    return out
