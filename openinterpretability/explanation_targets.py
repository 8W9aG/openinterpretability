"""Draws that run one answer's planned experiments until each unit is VERIFIED (issue #3744).

``open-interpretability explain --run`` takes the experiments of its plan, units and
superpositions together, by coverage gain (:mod:`openinterpretability.explain_plan`). It runs
until the explained share reaches the target (:class:`ShareMeter`, #4473), or no target is
left. ``--run N`` stops after N experiments too. It runs them through the
experiment loop (:class:`openinterpretability.experiment_loop.Loop`), with
:class:`TargetedDraws` in place of the planner's draw. So each run is a normal experiment:
claimed, audited, reviewed, verified, opened as a PR and landed.

Each draw reloads the registry and takes the first target, in the plan's order, that still
needs work. With ``rank="expected"`` it takes the one with the largest expected gain instead:
its coverage gain times the chance that its next experiment ends VERIFIED
(:mod:`openinterpretability.verify_odds`, #7393). Ties, and targets with no measured gain,
keep the plan's order. The plan's order is the default. A replay of the #7005 pilot found
it faster than expected gain with the registry's odds (``docs/analyses/expected-gain-replay.md``).
The experiment that the target gets is:

- an unstudied unit gets an audit chosen by attribution, as the plan gives it;
- an unstudied superposition gets the planner's superposition draw;
- a studied unit that isn't VERIFIED gets the planner's heaviest follow-up on its record
  (``planner.candidates_for``). A review of the reviewer's own record is passed over.

A unit that loses VERIFIED during the run is a target again (#7773). Another loop's record
can make a unit CONTESTED. So each draw moves back any target that left the list as VERIFIED
and isn't VERIFIED now. It also adds any unit that was VERIFIED at the start
(:func:`standby_targets`) and isn't now, by gain. Its attempts still count.

A unit stays a target until it stands VERIFIED. So one unit can take several runs:
revise, a new hypothesis, an independent review and so on. A unit is dropped when it is
VERIFIED, when a scan stops on it (dead or default-on), or when it has used
``max_attempts`` runs. One that an open PR claims waits. When no target is left,
:class:`~openinterpretability.experiment_loop.Finished` ends the loop.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.experiment_loop import Finished

MAX_ATTEMPTS = 5  # runs per unit before the loop gives up on it
WAIT_SECONDS = 60  # a slot waits this long while the other slots hold every target left


@dataclass(frozen=True)
class Target:
    """One unit to explain, and the audit that a first experiment on it runs."""

    slug: str  # NeuronIdentifier, HeadIdentifier or SuperpositionIdentifier slug
    model: str
    layer: int
    audit: str  # the full `open-interpretability audit …` command; empty for a superposition
    label: str  # L3/N7+, L2/H4 or L20/S0123456789ab, for the summary
    definition: dict | None = None  # a superposition's members, for its first draw
    gain: float | None = None  # the prompt coverage it would add, as the plan measured it


def by_gain(planned) -> list:
    """Planned experiments by the prompt coverage each would add, highest first.

    Those with no measured gain keep their plan order, after the others.
    """
    return sorted(planned, key=lambda e: (e.gain is None, -(e.gain or 0.0)))


def targets(planned, model: str, groups=()) -> list[Target]:
    """The plan's unit and superposition experiments, in their order, as targets.

    ``groups`` are the model's :class:`~openinterpretability.explain_groups.GroupDef`, for each
    superposition's definition. A circuit is not a target (:func:`circuit_notes`).
    """
    from openinterpretability.explain import _slug
    from openinterpretability.explain_plan import audit_command

    definitions = {g.name: g for g in groups if g.kind == "superposition"}
    out = []
    for e in planned:
        if e.entity == "superposition" and e.target in definitions:
            g = definitions[e.target]
            layer = int(e.target.split("/")[0][1:])
            out.append(Target(g.slug, model, layer, "", e.target, g.definition, e.gain))
        elif e.entity in ("pole", "head"):
            (unit,) = e.units
            audit = next((c for c in e.commands if c.startswith("open-interpretability audit ")),
                         audit_command(model, unit, None))  # fmt: skip
            out.append(Target(_slug(model, unit), model, unit[0], audit, e.target, gain=e.gain))
    return out


def standby_targets(
    order: list, chosen: list, model: str, wiki_dir: Path, labels: dict | None = None
) -> list[Target]:
    """A target for each unit of ``order`` that is VERIFIED now and not in ``chosen`` (#7773).

    Args:
        order: explain's ``(unit, |attribution|, status, explained)``, in rank order.
        chosen: The run's targets.
        model: The model.
        wiki_dir: The registry.
        labels: Preloaded ``registry_labels(wiki_dir, model)``, if already read.

    Returns:
        The targets, in the order's order. Each one's gain is its share of |attribution|.
    """
    from openinterpretability.explain import _slug, registry_labels
    from openinterpretability.explain_plan import _label, audit_command

    labels = registry_labels(wiki_dir, model) if labels is None else labels
    taken = {t.slug for t in chosen}
    total = sum(a for _, a, _, _ in order) or 1.0
    out = []
    for unit, share, _, _ in order:
        slug = _slug(model, unit)
        if slug not in taken and labels.get(slug, ("",))[0] == "VERIFIED":
            out.append(Target(slug, model, unit[0], audit_command(model, unit, None),
                              _label(unit), gain=share / total))  # fmt: skip
    return out


def circuit_notes(planned) -> list[str]:
    """Why each planned circuit experiment can't run in the loop, with what would run it."""
    out = []
    for e in planned:
        if e.entity == "circuit":
            why = f"{e.target} ({e.share:.1%}): its task needs a corrupted twin of this prompt"
            out.append(f"{why}, which an agent writes. Run: " + " && ".join(e.commands))
    return out


def explained_now(
    model: str, order: list, groups: list, wiki_dir: Path,
    labels: dict | None = None, circuits: dict | None = None,
) -> set:  # fmt: skip
    """The units of ``order`` that are explained in the registry now."""
    from openinterpretability.explain import _slug, registry_labels
    from openinterpretability.explain_groups import circuit_labels

    labels = registry_labels(wiki_dir, model) if labels is None else labels
    circuits = circuit_labels(wiki_dir, model) if circuits is None else circuits
    covered = {u for g in groups if _group_status(g, labels, circuits) == "VERIFIED"
               for u in g.units}  # fmt: skip
    verified = {u for u, *_ in order
                if (lbl := labels.get(_slug(model, u))) and lbl[0] == "VERIFIED"}  # fmt: skip
    return covered | verified


class _Keyed:
    """A prompt's meter, whose ``key`` says which of its units are explained now (#7873)."""

    _cache: tuple[dict, dict] | None = None

    def _done(self) -> set:
        args = (self.model, self.order, self.groups, self.wiki_dir)
        return explained_now(*args) if self._cache is None else explained_now(*args, *self._cache)

    def key(self) -> list[str]:
        """The prompt's explained units now, so a measure can be reused until they change."""
        return sorted(map(str, self._done()))


@dataclass
class ShareMeter(_Keyed):
    """The prompt's explained share of |attribution|, measured again from the registry."""

    model: str
    order: list  # explain's (unit key, |attribution|, status, explained), in rank order
    groups: list  # the GroupDefs that carry the answer
    wiki_dir: Path
    note: str = ""

    def __call__(self) -> float:
        """The share of the total |attribution| that is explained now."""
        done = self._done()
        total = sum(a for _, a, _, _ in self.order)
        return sum(a for unit, a, _, _ in self.order if unit in done) / total if total else 0.0


@dataclass
class CoverageMeter(_Keyed):
    """The prompt's causal coverage, measured again after each landed experiment (#4476).

    Counts only when the kept units beat every random draw; :attr:`note` says both numbers.
    """

    runner: object
    means: object
    prompt: str
    token: int
    position: int
    model: str
    order: list
    groups: list
    wiki_dir: Path
    draws: int = 4
    note: str = ""

    def __call__(self) -> float:
        """The coverage, when it beats every random set, else 0."""
        from openinterpretability.explain_coverage import prompt_coverage

        done = self._done()
        order = [(u, a, s, u in done) for u, a, s, _ in self.order]
        found = prompt_coverage(self.runner, self.prompt, self.means, self.token, self.position,
                                order, draws=self.draws, minimal=False)  # fmt: skip
        coverage = found["coverage"] if found["coverage"] is not None else 0.0
        best = max(found["random_draws"], default=0.0)
        self.note = f" (coverage {coverage:.1%}, best random set {best:.1%})"
        return coverage if coverage > best else 0.0


def _group_status(g, labels: dict, circuits: dict) -> str:
    if g.kind == "superposition":
        return labels.get(g.slug, ("unstudied",))[0]
    return circuits.get(g.slug, ("unstudied",))[0]


def expected_gain(odds, t: Target, state) -> float:
    """The sort key that puts the target with the largest expected gain first.

    The expected gain is the target's gain times the chance that its next experiment ends
    VERIFIED. A target with no measured gain gets infinity, so it sorts after every one with
    a gain. A stable sort keeps the plan's order among ties.

    Args:
        odds: The registry's :class:`~openinterpretability.verify_odds.VerifyOdds`.
        t: The target.
        state: Its planner state, or None for an unstudied unit.

    Returns:
        Minus the expected gain, or infinity for a target with no gain.

    >>> from openinterpretability.verify_odds import VerifyOdds
    >>> gained = Target("m/L1/H2", "m", 1, "", "L1/H2", gain=0.2)  # A chance of 0.5.
    >>> unmeasured = Target("m/L1/H3", "m", 1, "", "L1/H3")  # No gain.
    >>> expected_gain(VerifyOdds(), gained, None), expected_gain(VerifyOdds(), unmeasured, None)
    (-0.1, inf)
    """
    if t.gain is None:
        return math.inf
    return -t.gain * odds.chance(t.slug, state)


@dataclass
class TargetedDraws:
    """A ``plan_next`` for the loop that draws only for ``targets`` (module docstring)."""

    targets: list[Target]
    reviewer: str
    max_attempts: int = MAX_ATTEMPTS
    attempts: dict[str, int] = field(default_factory=dict)
    done: dict[str, str] = field(default_factory=dict)  # slug → why it left the list
    claimed: set[str] = field(default_factory=set)  # targets skipped for an open PR's claim
    meter: ShareMeter | None = None  # with it, the run stops at ``target``
    target: float = 1.0
    limit: int = 0  # experiments to start at most; 0 for no limit
    window: int | None = None  # the model's scan window, for a superposition's draw
    started: int = 0
    shares: list = field(default_factory=list)  # each measured share, for the page (#4479)
    shared: object = None  # the run's explain_slots.SharedDraws, in a parallel run (#7389)
    wait: object = None  # sleeps, while the slots of a parallel run hold every target left
    rank: str = "first"  # "first": the plan's order; "expected": by expected gain (#7393)
    standby: list = field(default_factory=list)  # units VERIFIED at the start (#7773)
    max_total_attempts: int = 0  # skip units with >= this many prior registry attempts (#7005)

    # The keywords of planner.plan_next, so the loop calls either one the same way. Nothing
    # here reads epsilon, so a mutant of its default changes nothing.
    def __call__(self, wiki_dir: Path, *,
                 epsilon: float = 0.0,  # noqa: ARG002  # pragma: no mutate, equivalent: see above
                 claims=()):  # fmt: skip
        """The next experiment for the first target that needs one, as a planner ``Plan``."""
        from openinterpretability.experiment_loop import say
        from openinterpretability.planner import load_states, stopped

        self._stop_if_done()
        begun = time.monotonic()
        models = {t.model for t in (*self.targets, *self.standby)}
        model = next(iter(models)) if len(models) == 1 and self.rank != "expected" else None
        states = load_states(wiki_dir) if model is None else load_states(wiki_dir, model=model)
        now = datetime.now(UTC)
        stops = {ident.slug for ident in stopped(wiki_dir)}
        say(f"read the registry in {time.monotonic() - begun:.0f} s")  # #7519
        claimed = {claim for claim in claims}
        self._rejoin(states)
        while self.shared is not None:  # a slot of a parallel run (#7389, #6060)
            with self.shared.locked() as state:
                self.attempts, self.started = dict(state["attempts"]), state["started"]
                if reason := self.shared.stop_reason(state, self.limit, self.target):
                    raise Finished(f"{reason} {self.summary()}")
                held = self.shared.others(state)
                found = self._pick(states, stops, claimed, claims, now, held)
                if found is not None:
                    self.shared.take(state, found[0].slug)
                else:
                    self.shared.release(state)
            if found is not None:
                return self._start(*found)
            if not held - set(self.done):
                raise Finished(self.summary())
            self.wait(WAIT_SECONDS)  # another slot runs each target left: it may still fail
        found = self._pick(states, stops, claimed, claims, now, set())
        if found is None:
            raise Finished(self.summary())
        return self._start(*found)

    def _rejoin(self, states) -> None:
        """Make a target again of each unit that lost VERIFIED since the run began (#7773).

        Args:
            states: The registry's states (``load_states``).
        """
        from openinterpretability.experiment_loop import say

        def verified(slug: str) -> bool:
            """Whether the unit ``slug`` stands VERIFIED now.

            Args:
                slug: The unit.
            """
            state = states.get(slug)
            return state is not None and state.standing[0] == "VERIFIED"

        # A unit VERIFIED at the start joins by gain, before the first target that adds less.
        for t in [t for t in self.standby if not verified(t.slug)]:
            self.standby.remove(t)
            later = [i for i, u in enumerate(self.targets) if (u.gain or 0) < (t.gain or 0)]
            self.targets.insert(later[0] if later else len(self.targets), t)
            say(f"{t.label} lost VERIFIED: a target again")
        # A target that left as VERIFIED keeps its place. Other reasons to leave still hold.
        for t in self.targets:
            if self.done.get(t.slug) == "VERIFIED" and not verified(t.slug):
                del self.done[t.slug]
                say(f"{t.label} lost VERIFIED: a target again")

    def _pick(self, states, stops, claimed, claims, now, held):
        """The next target that needs an experiment, by :attr:`rank`, and its choice.

        Args:
            states: The registry's states (``load_states``).
            stops: The slugs of stopped units.
            claimed: What open PRs claim.
            claims: The same claims, for the follow-ups' choice.
            now: The time of the draw.
            held: The targets that another slot of a parallel run holds now.

        Returns:
            ``(target, choice)``, or None when no target needs one now.
        """
        from openinterpretability.planner import claim_key
        from openinterpretability.verify_odds import VerifyOdds

        open_ = []
        for t in self.targets:
            if t.slug in self.done or t.slug in held:
                continue
            state = states.get(t.slug)
            if why := self._finished(t, state, stops):
                self.done[t.slug] = why
                continue
            if any(claim_key(t.slug) in c for c in claimed):
                self.claimed.add(t.slug)
                continue  # an open PR studies it now: wait for it to land
            open_.append((t, state))
        if self.rank == "expected":
            odds = VerifyOdds.from_states(states)
            open_.sort(key=lambda pair: expected_gain(odds, *pair))
        for t, state in open_:
            choice = self._choice(t, state, set(states) | stops, claims, now)  # #7454
            if choice is not None:
                return t, choice
            self.done[t.slug] = "no follow-up the reviewer can run"
        return None

    def _start(self, t: Target, choice):
        """Count the experiment's attempt, say that it starts, and return its ``Plan``.

        Args:
            t: The target.
            choice: The planner's candidate for it.

        Returns:
            The plan that the loop runs.
        """
        from openinterpretability.planner import Plan

        self.attempts[t.slug] = self.attempts.get(t.slug, 0) + 1
        self.started += 1
        self._say_start(t)
        return Plan(seed=0, choice=choice, explored=False, candidates=[choice])

    def _say_start(self, t: Target) -> None:
        """Say which experiment starts: its count of the run's, its unit and its attempt (#5830).

        Args:
            t: The target that the experiment is for.
        """
        from openinterpretability.experiment_loop import say

        of = self.limit or len(self.targets)
        say(f"experiment {self.started}/{of}: {t.label}, attempt {self.attempts[t.slug]}")

    def _stop_if_done(self) -> None:
        """Say the explained share, and end the run at the target or the limit (#4473, #6060).

        A draw comes after the previous experiment landed, so the share is measured here.
        """
        from openinterpretability.experiment_loop import say

        if self.shared is not None and (reason := self.shared.check_stop(self.limit, self.target)):
            raise Finished(f"{reason} {self.summary()}")
        if self.meter is not None:
            begun = time.monotonic()
            share = self.meter()
            took = time.monotonic() - begun  # each draw's stages, in the log (#7519)
            self.shares.append(round(share, 4))
            note = getattr(self.meter, "note", "")
            say(f"measured {share:.1%}{note}, target {self.target:.0%}, in {took:.0f} s")
            if share >= self.target:
                if self.shared is not None:
                    self.shared.mark_reached()
                raise Finished(f"the measure {share:.1%} reached the target "
                               f"{self.target:.0%}. {self.summary()}")  # fmt: skip
        if self.limit and self.started >= self.limit:
            raise Finished(f"ran {self.started} experiments. {self.summary()}")

    def _finished(self, t: Target, state, stops: set[str]) -> str | None:
        """Why a target needs no more runs, or None."""
        if state is not None and state.standing[0] == "VERIFIED":  # the standing (#4900)
            return "VERIFIED"
        if t.slug in stops:
            return "stopped (dead or default-on)"
        if self.attempts.get(t.slug, 0) >= self.max_attempts:
            return f"not VERIFIED after {self.max_attempts} runs"
        cap = self.max_total_attempts
        if cap and state is not None and len(state.history) >= cap:
            return f"not VERIFIED after {len(state.history)} total runs"
        return None

    def _choice(self, t: Target, state, slugs: set[str], claims, now):
        """An audit for an unstudied unit, else its heaviest follow-up that isn't self-review."""
        from openinterpretability.draw_steps import REVIEW_KINDS
        from openinterpretability.experiment_loop import proposer_of
        from openinterpretability.planner import SKILLS, Candidate, _audit_options, candidates_for

        if state is None and t.definition is not None:
            from openinterpretability import planner_superpositions as ps

            ident = ps.definition_identifier(t.definition)
            return ps._candidate(ident, t.definition, ps.default_definitions(t.model), self.window)
        if state is None:
            why = "a unit that the answer chose, unstudied: its audit records selection attribution"
            return Candidate(kind="explore", model=t.model, weight=0.0, rationale=why,
                             commands=[t.audit], slug=t.slug, skills=SKILLS["explore"],
                             layer=t.layer, audit=_audit_options([t.audit]))  # fmt: skip
        found = sorted(candidates_for(state, slugs, claims, now), key=lambda c: -c.weight)
        for c in found:
            if c.kind == "opposite_pole":
                continue  # targeted runs audit the planned unit, not its opposite pole
            if c.kind in REVIEW_KINDS and proposer_of(c.record) == self.reviewer:
                continue  # the reviewer can't review its own record independently
            return c
        return None

    def unstart(self, slug: str) -> None:
        """Give back the attempt and the run's count of a draw whose session ran nothing (#6066).

        Args:
            slug: The drawn target's slug.
        """
        if self.shared is not None:
            self.shared.give_back(slug)
        if self.attempts.get(slug, 0) > 0:
            self.attempts[slug] -= 1
            self.started = max(0, self.started - 1)

    def summary(self) -> str:
        """Each target's outcome, for the loop's last line.

        A target that an open PR claims, or that this run attempted, waits on that PR. Any
        other target that hasn't left the list was not reached.
        """
        parts = [f"{t.label} {self.done.get(t.slug, self._open(t.slug))}" for t in self.targets]
        return "; ".join(parts)

    def _open(self, slug: str) -> str:
        """Why a target that hasn't left the list is still on it.

        Args:
            slug: The target's slug.

        Returns:
            The reason, for the summary.
        """
        waiting = self.attempts.get(slug) or slug in self.claimed
        return "waiting on an open PR" if waiting else "not reached"
