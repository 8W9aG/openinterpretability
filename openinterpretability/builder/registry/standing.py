"""A unit's standing: what all of its experiments say now (``docs/PROTOCOL.md`` §3 step 9).

The newest hypothesis counts, one reading per probe set, independent reviews outweigh
self-reviews, and a majority of those readings decides. Only VERIFIED against REJECTED is a
disagreement: NEEDS_REVISION never contests a VERIFIED claim (issue #4900). An even split
between VERIFIED and REJECTED readings goes to the side with the higher detection score.
When the scores are close, the unit is CONTESTED (#3212). A newer REJECTED hypothesis after a
VERIFIED one is settled by the scores the same way (#4654). From protocol 0.12, a hypothesis
needs a confirmation review: two probe sets that pass, and more that pass than fail. One
passing set alone leaves it UNCONFIRMED (#10730). An erratum
can set experiments aside (:mod:`openinterpretability.core.errata`). Also the
registry-wide reviewer agreement those readings give. Derived, never stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from openinterpretability.builder.registry.standing_types import (  # noqa: F401  (re-exported)
    ROLES,
    SCORE_MARGIN,
    Standing,
    _newest_first,
    _readings,
)
from openinterpretability.core.agent_names import same_agent
from openinterpretability.core.schemas import CONFIRMATION_PROTOCOL, UNCONFIRMED

if TYPE_CHECKING:
    from openinterpretability.builder.registry.tree import Experiment, ModelNode


def score(e: Experiment) -> float | None:
    """The reading's detection score on held-out windows, else its probe balanced accuracy.

    The maintainer chose the held-out score on 2026-11-18 (#4900): neither agent chose its
    text, so it compares two hypotheses fairly.

    Args:
        e: The experiment whose comparison score to read.

    Returns:
        The score, or ``None`` when the verdict holds neither.

    Examples:
        >>> from types import SimpleNamespace
        >>> metrics = SimpleNamespace(balanced_accuracy=0.9)
        >>> verdict = SimpleNamespace(explanation_scores=None, metrics=metrics)
        >>> score(SimpleNamespace(record=SimpleNamespace(verdict=verdict)))
        0.9
    """
    verdict = e.record.verdict
    scores = verdict.explanation_scores
    if scores is not None and scores.detection is not None:
        return scores.detection.balanced_accuracy
    return verdict.metrics.balanced_accuracy if verdict.metrics is not None else None


def by_score(verified: Experiment, rejected: Experiment) -> str:
    """The side that scores higher by :data:`SCORE_MARGIN`; CONTESTED when neither does.

    Args:
        verified: The VERIFIED experiment on one side of the dispute.
        rejected: The REJECTED experiment on the other side of the dispute.

    Returns:
        ``VERIFIED``, ``REJECTED`` or ``CONTESTED``.

    Examples:
        >>> from types import SimpleNamespace
        >>> def reading(accuracy):
        ...     metrics = SimpleNamespace(balanced_accuracy=accuracy)
        ...     verdict = SimpleNamespace(explanation_scores=None, metrics=metrics)
        ...     return SimpleNamespace(record=SimpleNamespace(verdict=verdict))
        >>> by_score(verified=reading(0.9), rejected=reading(0.7))
        'VERIFIED'
        >>> by_score(verified=reading(0.9), rejected=reading(0.88))
        'CONTESTED'
    """
    a, b = score(verified), score(rejected)
    if a is None or b is None or abs(a - b) < SCORE_MARGIN:
        return "CONTESTED"
    # a equals b only within the margin, which returned CONTESTED above.
    return "VERIFIED" if a > b else "REJECTED"  # pragma: no mutate, equivalent: see above


def _majority(readings: list[Experiment]) -> Standing:
    """The standing that ``readings`` (newest first) give (#3212, #4900).

    NEEDS_REVISION never contests VERIFIED. Between VERIFIED and REJECTED readings the
    majority decides, and an even split goes to :func:`by_score`.

    Args:
        readings: The counted probe-set readings for one claim, ordered newest first.
    """

    def of(status: str) -> list[Experiment]:
        """Return the readings whose verdict status equals ``status``.

        Args:
            status: The verdict status string to match.
        """
        return [e for e in readings if e.record.verdict.status == status]

    verified, rejected = of("VERIFIED"), of("REJECTED")
    rest = [e for e in readings if e not in verified]
    if not verified:
        return Standing(readings[0].record.verdict.status, readings)
    if len(verified) > len(rejected):
        return Standing("VERIFIED", verified + rest)
    if len(rejected) > len(verified):
        return Standing("REJECTED", rejected + [e for e in readings if e not in rejected])
    # An even split between VERIFIED and REJECTED breaks by the newest reading on each side (#4900).
    status = by_score(verified[0], rejected[0])
    if status == "REJECTED":
        return Standing(status, rejected + [e for e in readings if e not in rejected])
    return Standing(status, verified + rest if status == "VERIFIED" else readings)


def _version(record) -> tuple[int, ...]:
    """The protocol version that ``record`` was judged under, as numbers; (0,) when unknown.

    Args:
        record: The audit record whose verdict policy to read.
    """
    policy = record.verdict.policy
    return tuple(map(int, policy.protocol_version.split("."))) if policy else (0,)


def _needs_confirmation(readings: list[Experiment], newest: list[Experiment]) -> bool:
    """True when a probe set in ``readings`` was first measured under the confirmation rule.

    A probe set first measured under an earlier protocol keeps that protocol's rule. This
    holds after ``reevaluate`` too. The maintainer chose to keep those verdicts (#10730).

    Args:
        readings: The counted probe-set readings for one claim.
        newest: All kept experiments for the pole, where each probe set's first experiment is.
    """
    first = {e.id: e for e in newest}
    since = tuple(map(int, CONFIRMATION_PROTOCOL.split(".")))
    return any(_version(first.get(e.probe_set, e).record) >= since for e in readings)


def _confirmed(standing: Standing) -> Standing:
    """``standing``, under the confirmation rule of protocol 0.12 (#10730).

    VERIFIED needs at least two VERIFIED probe sets, and more VERIFIED readings than all
    others. So a failed confirmation stops it, NEEDS_REVISION included. One VERIFIED reading
    alone is UNCONFIRMED. Otherwise the newest reading that is not VERIFIED gives the status.

    Args:
        standing: The standing that :func:`_majority` gives for one claim.
    """
    if not standing.verified:
        return standing
    verified = [e for e in standing.readings if e.record.verdict.status == "VERIFIED"]
    others = [e for e in standing.readings if e not in verified]
    if len(verified) >= 2 and len(verified) > len(others):
        return standing
    if not others:
        return Standing(UNCONFIRMED, standing.readings)
    others = _newest_first(others)
    return Standing(others[0].record.verdict.status, others + verified)


def _decide(readings: list[Experiment], newest: list[Experiment]) -> Standing:
    """Step 4 of :func:`pole_standing`: the majority, then the confirmation rule if it applies.

    Args:
        readings: The counted probe-set readings for one claim, ordered newest first.
        newest: All kept experiments for the pole, ordered newest first.
    """
    standing = _majority(readings)
    return _confirmed(standing) if _needs_confirmation(readings, newest) else standing


def _claim_readings(newest: list[Experiment], claim: str) -> tuple[list, list]:
    """Return ``(latest, counted)`` for one claim: steps 2 and 3 of :func:`pole_standing`.

    ``latest`` is the newest reading per probe set. ``counted`` is those left after
    independent reviews outweigh self-reviews.

    Args:
        newest: All kept experiments for a pole, ordered newest first.
        claim: The claim hash to filter and count.
    """
    latest = _readings([e for e in newest if e.claim == claim])
    return latest, [e for e in latest if not e.record.self_reviewed] or latest


def _verified_prior(newest: list[Experiment], earlier: list[Experiment]) -> list | None:
    """Return the counted readings of the newest earlier claim that is VERIFIED, or None.

    ``earlier`` holds the first experiment of each claim before the current one. Each
    earlier claim is scored by steps 2–4 on its own experiments. That is the status that
    it had while it was the newest, because a later claim never adds readings to it.

    Args:
        newest: All kept experiments for a pole, ordered newest first.
        earlier: The first experiment of each claim introduced before the current claim.
    """
    for first in _newest_first(earlier):
        _, counted = _claim_readings(newest, first.claim)
        if _decide(counted, newest).verified:
            return counted
    return None


def _key(e: Experiment) -> tuple:
    """Return the chronological sort key ``(timestamp, id)`` for ``e``.

    Args:
        e: The experiment whose sort key to build.
    """
    return e.record.verdict.timestamp, e.id


def _against_prior(standing: Standing, prior: list[Experiment], newest: list) -> Standing:
    """Step 5 of :func:`pole_standing`: failed newer hypotheses against a VERIFIED one.

    Only a REJECTED reading of a newer hypothesis disagrees with it. The newest such reading
    goes to :func:`by_score`, whichever hypothesis is newest now.

    Args:
        standing: The current claim's non-VERIFIED standing from step 4.
        prior: The counted readings of the newest earlier VERIFIED claim.
        newest: All kept experiments for the pole, ordered newest first.
    """
    since = min(_key(e) for e in prior)
    # A key holds the experiment's id. So the one experiment whose key is ``since`` is of
    # the prior claim, and ``>=`` would select the same experiments as ``>``.
    later = [e for e in newest if _key(e) > since]  # pragma: no mutate, equivalent: see above
    rejected = [
        e for e in later if e.claim != prior[0].claim and e.record.verdict.status == "REJECTED"
    ]
    status = by_score(prior[0], rejected[0]) if rejected else "VERIFIED"
    if status == "REJECTED":
        return standing  # the newer hypothesis outscores it: its own status stands
    role = "standing_hypothesis" if status == "VERIFIED" else "contested_hypothesis"
    for e in prior:
        e.role = role
    if status == "VERIFIED":  # it rests on the earlier hypothesis's readings (#4900)
        rival = "unconfirmed_rival" if standing.status == UNCONFIRMED else "failed_rival"
        for e in standing.readings:  # the newer claim's counted readings, all "current"
            e.role = rival
        return Standing("VERIFIED", prior, prior=prior[0])
    return Standing("CONTESTED", standing.readings, prior=prior[0])


def pole_standing(experiments: Sequence[Experiment]) -> Standing:
    """Derive one pole's standing from all of its experiments, and set each one's ``role``.

    1. Only the newest hypothesis counts: a new submission replaces older ones, whose
       verdicts were about a different claim.
    2. Each probe set counts once, read by its newest experiment.
    3. If any reading is an independent review, self-reviews are outweighed.
    4. The readings left decide (:func:`_majority`). NEEDS_REVISION never counts against
       VERIFIED. Between VERIFIED and REJECTED readings, the majority decides. An even
       split goes to :func:`by_score`, and is CONTESTED when the scores are close (#3212,
       #4900). A claim with a probe set first measured under protocol 0.12 or later then
       needs a confirmation review (:func:`_confirmed`, #10730).
    5. Suppose step 4 gives a status other than VERIFIED, and an earlier hypothesis was
       VERIFIED by steps 2–4. Then a failed rival does not simply overturn it (#4654,
       #4900). A newer NEEDS_REVISION never contests it: the earlier hypothesis keeps the
       standing. A newer REJECTED goes to :func:`by_score`. The result is VERIFIED on the
       earlier hypothesis, REJECTED on the newer one, or CONTESTED when the scores are close.
       A newer hypothesis that reaches VERIFIED settles it.

    Before step 1, experiments that an erratum sets aside are left out, unless that leaves
    none. Then the standing rests on them, and :attr:`Standing.errata` names the errata.
    :attr:`Standing.exhausted` reads the experiments that count, oldest first, as the
    planner reads them (``planner_states.exhaustion``).

    Args:
        experiments: Every experiment recorded for one unit pole or head.

    Returns:
        The standing, which each experiment also holds as ``standing``.

    Examples:
        >>> from types import SimpleNamespace
        >>> def experiment(id, status, day):
        ...     verdict = SimpleNamespace(status=status, timestamp=day, policy=None)
        ...     record = SimpleNamespace(verdict=verdict, self_reviewed=False)
        ...     return SimpleNamespace(
        ...         id=id, claim="c", probe_set=id, set_aside=False, record=record
        ...     )
        >>> found = [experiment("a", "VERIFIED", 1), experiment("b", "NEEDS_REVISION", 2)]
        >>> pole_standing(found).status  # NEEDS_REVISION never contests VERIFIED
        'VERIFIED'
        >>> [e.role for e in found]
        ['current', 'current']
    """
    from openinterpretability.planning.planner_states import exhaustion

    kept = [e for e in experiments if not e.set_aside]
    for e in experiments:  # when none is kept, the loop below sets every role again
        if e.set_aside:
            e.role = "set_aside"
    newest = _newest_first(kept or experiments)
    introduced = {e.claim: e for e in reversed(newest)}  # each claim's first experiment
    current = max(introduced.values(), key=lambda e: (e.record.verdict.timestamp, e.id)).claim
    latest, readings = _claim_readings(newest, current)
    counted, read = {e.id for e in readings}, {e.id for e in latest}
    for e in newest:
        if e.claim != current:
            e.role = "earlier_hypothesis"
        elif e.id in counted:
            e.role = "current"
        elif e.id in read:
            e.role = "outweighed"
        else:
            e.role = "remeasured"
    standing = _decide(readings, newest)
    earlier = [e for claim, e in introduced.items() if claim != current]
    prior = None if standing.verified else _verified_prior(newest, earlier)
    if prior:
        standing = _against_prior(standing, prior, newest)
    counted = reversed(_newest_first(kept))  # oldest first, none set aside
    standing.exhausted = exhaustion([e.record.verdict.status for e in counted])
    for e in experiments:
        e.standing = standing
    return standing


def native_standings(models: Sequence[ModelNode]):
    """Return ``(unit, side, standing)`` for every native neuron pole and head.

    Dictionary features and superpositions are left out. They are not claims about one
    of the model's own units.

    Args:
        models: The model tree nodes to traverse.

    Yields:
        The unit, its side and the side's standing.

    Examples:
        >>> from types import SimpleNamespace
        >>> unit = SimpleNamespace(is_native=True, standings={"positive": "a standing"})
        >>> models = [SimpleNamespace(layers=[SimpleNamespace(units=[unit])])]
        >>> [(side, standing) for _, side, standing in native_standings(models)]
        [('positive', 'a standing')]
    """
    for m in models:
        for layer in m.layers:
            for n in layer.units:
                if n.is_native:
                    for side, standing in n.standings.items():
                        yield n, side, standing


def contested_units(models: Sequence[ModelNode]) -> list[dict]:
    """Every CONTESTED native pole or head, as rows for the index page.

    Args:
        models: The model tree nodes to scan for contested standings.

    Returns:
        A row of the model, the unit, the side and the standing for each one.

    Examples:
        >>> from types import SimpleNamespace
        >>> standings = {"positive": Standing("CONTESTED", [])}
        >>> unit = SimpleNamespace(model="m", is_native=True, standings=standings)
        >>> models = [SimpleNamespace(layers=[SimpleNamespace(units=[unit])])]
        >>> [(row["model"], row["side"]) for row in contested_units(models)]
        [('m', 'positive')]
    """
    return [
        {"model": n.model, "unit": n, "side": side, "standing": st}
        for n, side, st in native_standings(models)
        if st.contested
    ]


def reviewer_agreement(models: Sequence[ModelNode]) -> dict:
    """How often reviews of the same hypothesis agree on VERIFIED versus not.

    Counts every hypothesis about a native unit with more than one probe set (re-reviews,
    replications, independent re-reviews). Each probe set is read by its newest
    experiment. Self-reviews are included, because this measures the reviews, not the
    standing rule.

    Args:
        models: The model tree nodes whose repeated claims to aggregate.

    Returns:
        The counts and the two agreement shares. A share is ``None`` with no pair.

    Examples:
        >>> from types import SimpleNamespace
        >>> def experiment(id, verified, reviewer):
        ...     verdict = SimpleNamespace(timestamp=id, reviewer_agent_model=reviewer)
        ...     record = SimpleNamespace(verdict=verdict, is_verified=verified)
        ...     return SimpleNamespace(
        ...         id=id, side="positive", claim="c", probe_set=id, record=record
        ...     )
        >>> found = [experiment(i, v, "a") for i, v in (("1", True), ("2", True), ("3", False))]
        >>> unit = SimpleNamespace(is_native=True, experiments=found)
        >>> models = [SimpleNamespace(layers=[SimpleNamespace(units=[unit])])]
        >>> agreement = reviewer_agreement(models)
        >>> agreement["claims"], agreement["pairs"], agreement["pair_agreement"]
        (1, 3, 0.3333)
    """
    claims = unanimous = pairs = agreeing = cross_pairs = cross_agreeing = 0
    for readings in _repeated_claims(models):
        claims += 1
        unanimous += len({e.record.is_verified for e in readings}) == 1
        counts = _pair_counts(readings)
        pairs, agreeing = pairs + counts[0], agreeing + counts[1]
        cross_pairs, cross_agreeing = cross_pairs + counts[2], cross_agreeing + counts[3]
    return {
        "claims": claims,
        "unanimous": unanimous,
        "pairs": pairs,
        "pair_agreement": round(agreeing / pairs, 4) if pairs else None,
        "cross_model_pairs": cross_pairs,
        "cross_model_agreement": round(cross_agreeing / cross_pairs, 4) if cross_pairs else None,
    }


def _repeated_claims(models):
    """Each native unit's claim with at least two probe sets: the experiment that reads each.

    Args:
        models: The model tree nodes to scan for claims with multiple probe sets.
    """
    native = (n for m in models for layer in m.layers for n in layer.units if n.is_native)
    for n in native:
        by_claim: dict[tuple[str, str], list[Experiment]] = {}
        for e in n.experiments:
            by_claim.setdefault((e.side, e.claim), []).append(e)
        yield from (r for r in map(_readings, by_claim.values()) if len(r) >= 2)


def _pair_counts(readings) -> tuple[int, int, int, int]:
    """``(pairs, agreeing, cross-model pairs, cross-model agreeing)`` among ``readings``.

    Args:
        readings: The distinct probe-set readings for a single claim.
    """
    pairs = agreeing = cross_pairs = cross_agreeing = 0
    for i, a in enumerate(readings):
        for b in readings[i + 1 :]:
            agree = a.record.is_verified == b.record.is_verified
            pairs += 1
            agreeing += agree
            ra, rb = a.record.verdict, b.record.verdict
            if not same_agent(ra.reviewer_agent_model, rb.reviewer_agent_model):
                cross_pairs += 1
                cross_agreeing += agree
    return pairs, agreeing, cross_pairs, cross_agreeing
