"""Private helper functions for :mod:`openinterpretability.planning.explanation_targets`."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from openinterpretability.loops.experiment_loop import Finished

if TYPE_CHECKING:
    from openinterpretability.planning.explanation_targets import Target


def _group_status(g, labels: dict, circuits: dict) -> str:
    """Return the registry status string for group ``g``.

    Args:
        g: Superposition or circuit group definition.
        labels: Registry labels keyed by slug.
        circuits: Circuit labels keyed by slug.
    """
    if g.kind == "superposition":
        return labels.get(g.slug, ("unstudied",))[0]
    return circuits.get(g.slug, ("unstudied",))[0]


def _rejoin_targets(standby: list, targets_list: list, done: dict[str, str], states) -> None:
    """Make a target again of each unit that lost VERIFIED since the run began (#7773).

    Args:
        standby: Units that started VERIFIED and were held in reserve.
        targets_list: Active target list to insert rejoined targets into.
        done: Mapping of completed target slugs to completion reasons.
        states: The registry's states (``load_states``).
    """
    from openinterpretability.loops.experiment_loop import say

    def verified(slug: str) -> bool:
        """Whether the unit ``slug`` stands VERIFIED now.

        Args:
            slug: The unit.
        """
        state = states.get(slug)
        return state is not None and state.standing[0] == "VERIFIED"

    # A unit VERIFIED at the start joins by gain, before the first target that adds less.
    for t in [t for t in standby if not verified(t.slug)]:
        standby.remove(t)
        later = [i for i, u in enumerate(targets_list) if (u.gain or 0) < (t.gain or 0)]
        targets_list.insert(later[0] if later else len(targets_list), t)
        say(f"{t.label} lost VERIFIED: a target again")
    # A target that left as VERIFIED keeps its place. Other reasons to leave still hold.
    for t in targets_list:
        if done.get(t.slug) == "VERIFIED" and not verified(t.slug):
            del done[t.slug]
            say(f"{t.label} lost VERIFIED: a target again")


def expected_gain(odds, t: Target, state) -> float:
    """The sort key that puts the target with the largest expected gain first.

    The expected gain is the target's gain times the chance that its next experiment ends
    VERIFIED. A target with no measured gain gets infinity, so it sorts after every one with
    a gain. A stable sort keeps the plan's order among ties.

    Args:
        odds: The registry's :class:`~openinterpretability.planning.verify_odds.VerifyOdds`.
        t: The target.
        state: Its planner state, or None for an unstudied unit.

    Returns:
        Minus the expected gain, or infinity for a target with no gain.

    Examples:
        >>> from openinterpretability.planning.explanation_targets import Target
        >>> from openinterpretability.planning.verify_odds import VerifyOdds
        >>> gained = Target("m/L1/H2", "m", 1, "", "L1/H2", gain=0.2)  # A chance of 0.5.
        >>> unmeasured = Target("m/L1/H3", "m", 1, "", "L1/H3")  # No gain.
        >>> expected_gain(VerifyOdds(), gained, None), expected_gain(VerifyOdds(), unmeasured, None)
        (-0.1, inf)
    """
    if t.gain is None:
        return math.inf
    return -t.gain * odds.chance(t.slug, state)


def _pick_target(draws, states, stops, claimed, claims, now, held):
    """Return the next target that needs an experiment and its candidate choice.

    Args:
        draws: ``TargetedDraws`` instance providing state and helpers.
        states: The registry's states (``load_states``).
        stops: The slugs of stopped units.
        claimed: What open PRs claim.
        claims: The same claims, for the follow-ups' choice.
        now: The time of the draw.
        held: The targets that another slot of a parallel run holds now.

    Returns:
        ``(target, choice)``, or None when no target needs one now.
    """
    from openinterpretability.planning.planner import claim_key
    from openinterpretability.planning.verify_odds import VerifyOdds

    open_ = []
    for t in draws.targets:
        if t.slug in draws.done or t.slug in held:
            continue
        state = states.get(t.slug)
        if why := draws._finished(t, state, stops):
            draws.done[t.slug] = why
            continue
        if any(claim_key(t.slug) in c for c in claimed):
            draws.claimed.add(t.slug)
            continue  # an open PR studies it now: wait for it to land
        open_.append((t, state))
    if draws.rank == "expected":
        odds = VerifyOdds.from_states(states)
        open_.sort(key=lambda pair: expected_gain(odds, *pair))
    for t, state in open_:
        choice = draws._choice(t, state, set(states) | stops, claims, now)  # #7454
        if choice is not None:
            return t, choice
        draws.done[t.slug] = "no follow-up the reviewer can run"
    return None


def _stop_if_done(draws) -> None:
    """Say the explained share, and end ``draws`` at the target or limit (#4473, #6060).

    Args:
        draws: ``TargetedDraws`` instance to evaluate and update.
    """
    from openinterpretability.loops.experiment_loop import say

    if draws.shared is not None and (reason := draws.shared.check_stop(draws.limit, draws.target)):
        raise Finished(f"{reason} {draws.summary()}")
    if draws.meter is not None:
        begun = time.monotonic()
        share = draws.meter()
        took = time.monotonic() - begun  # each draw's stages, in the log (#7519)
        draws.shares.append(round(share, 4))
        note = getattr(draws.meter, "note", "")
        say(f"measured {share:.1%}{note}, target {draws.target:.0%}, in {took:.0f} s")
        if share >= draws.target:
            if draws.shared is not None:
                draws.shared.mark_reached()
            raise Finished(
                f"the measure {share:.1%} reached the target {draws.target:.0%}. {draws.summary()}"
            )
    if draws.limit and draws.started >= draws.limit:
        raise Finished(f"ran {draws.started} experiments. {draws.summary()}")


def _target_finished(
    t,
    state,
    stops: set[str],
    attempts: dict[str, int],
    max_attempts: int,
    max_total_attempts: int,
) -> str | None:
    """Why a target needs no more runs, or None.

    Args:
        t: Target to check.
        state: Registry planner state for ``t``, or None if unstudied.
        stops: Slugs of units stopped as dead or default-on.
        attempts: Attempt counts per slug for the current run.
        max_attempts: Per-run attempt limit for one unit.
        max_total_attempts: Prior registry attempt cap, or 0 for none.
    """
    from openinterpretability.circuit_draws.targets import no_record

    if state is not None and state.standing[0] == "VERIFIED":  # the standing (#4900)
        return "VERIFIED"
    if t.prompt is not None and no_record(attempts.get(t.slug, 0), state):
        return "no record from an attempt"  # its task or probes could not be written (#4488)
    if t.slug in stops:
        return "stopped (dead or default-on)"
    if attempts.get(t.slug, 0) >= max_attempts:
        return f"not VERIFIED after {max_attempts} runs"
    if max_total_attempts and state is not None and len(state.history) >= max_total_attempts:
        return f"not VERIFIED after {len(state.history)} total runs"
    return None


def _choose_candidate(t, state, slugs: set[str], claims, now, window: int | None, reviewer: str):
    """Pick an audit for an unstudied unit, else its heaviest non-self-review follow-up.

    Args:
        t: Target to pick an experiment for.
        state: Registry planner state for ``t``, or None if unstudied.
        slugs: Slugs of all studied or stopped units in the registry.
        claims: Open PR claims to pass to ``candidates_for``.
        now: Timestamp of the current draw.
        window: Scan window length for superposition candidate generation.
        reviewer: Reviewer model name to avoid self-review.
    """
    from openinterpretability.circuit_draws.targets import candidate
    from openinterpretability.loops.draw_steps import REVIEW_KINDS
    from openinterpretability.loops.experiment_loop import proposer_of
    from openinterpretability.planning.planner import (
        SKILLS,
        Candidate,
        _audit_options,
        candidates_for,
    )

    if t.prompt is not None:
        return candidate(t, state)
    if state is None and t.definition is not None:
        from openinterpretability.planning import planner_superpositions as ps

        ident = ps.definition_identifier(t.definition)
        return ps._candidate(ident, t.definition, ps.default_definitions(t.model), window)
    if state is None:
        why = "a unit that the answer chose, unstudied: its audit records selection attribution"
        return Candidate(kind="explore", model=t.model, weight=0.0, rationale=why,
                         commands=[t.audit], slug=t.slug, skills=SKILLS["explore"],
                         layer=t.layer, audit=_audit_options([t.audit]))  # fmt: skip
    found = sorted(candidates_for(state, slugs, claims, now), key=lambda c: -c.weight)
    for c in found:
        if c.kind == "opposite_pole":
            continue  # targeted runs audit the planned unit, not its opposite pole
        if c.kind in REVIEW_KINDS and proposer_of(c.record) == reviewer:
            continue  # the reviewer can't review its own record independently
        return c
    return None
