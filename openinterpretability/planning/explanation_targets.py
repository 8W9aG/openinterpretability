"""Draws that run one answer's planned experiments until each unit is VERIFIED (issue #3744).

``open-interpretability explain --run`` takes the experiments of its plan, units and
superpositions together, by coverage gain (:mod:`openinterpretability.explain.explain_plan`). It
runs until the explained share reaches the target (:class:`ShareMeter`, #4473), or no target is
left. ``--run N`` stops after N experiments too. It runs them through the
experiment loop (:class:`openinterpretability.loops.experiment_loop.Loop`), with
:class:`TargetedDraws` in place of the planner's draw. So each run is a normal experiment:
claimed, audited, reviewed, verified, opened as a PR and landed.

Each draw reloads the registry and takes the first target, in the plan's order, that still
needs work. With ``rank="expected"`` it takes the one with the largest expected gain instead:
its coverage gain times the chance that its next experiment ends VERIFIED
(:mod:`openinterpretability.planning.verify_odds`, #7393). Ties, and targets with no measured gain,
keep the plan's order. The plan's order is the default. A replay of the #7005 pilot found
it faster than expected gain with the registry's odds (``docs/analyses/expected-gain-replay.md``).
The experiment that the target gets is:

- an unstudied unit gets an audit chosen by attribution, as the plan gives it;
- an unstudied superposition gets the planner's superposition draw;
- a circuit gets a circuit draw, whose task starts from the explained prompt (#4488);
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
:class:`~openinterpretability.loops.experiment_loop.Finished` ends the loop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.loops.experiment_loop import Finished
from openinterpretability.planning.explanation_targets_helpers import (
    _choose_candidate,
    _group_status,
    _pick_target,
    _rejoin_targets,
    _stop_if_done,
    _target_finished,
    expected_gain,  # noqa: F401  (re-exported)
)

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
    reserve_gain: float | None = None  # a reserve's joint gain on top of the plan (#12924)
    prompt: str | None = None  # a circuit's clean prompt, for its task (#4488); else None


def by_gain(planned) -> list:
    """Planned experiments by the prompt coverage each would add, highest first.

    Those with no measured gain keep their plan order, after the others.

    Args:
        planned: Planned experiment entries with optional ``gain`` values.

    Returns:
        The experiments, as a new list.

    Examples:
        >>> from types import SimpleNamespace
        >>> gains = [None, 0.1, 0.3]
        >>> [e.gain for e in by_gain([SimpleNamespace(gain=g) for g in gains])]
        [0.3, 0.1, None]
    """
    return sorted(planned, key=lambda e: (e.gain is None, -(e.gain or 0.0)))


def targets(planned, model: str, groups=(), prompts: dict | None = None) -> list[Target]:
    """The plan's experiments, in their order, as targets.

    ``groups`` are the model's :class:`~openinterpretability.explain.explain_groups.GroupDef`, for
    each superposition's definition. A circuit needs its task's clean prompt, in ``prompts``.

    Args:
        planned: Planned experiments.
        model: Model name for building unit slugs and audit commands.
        groups: Model :class:`~openinterpretability.explain.explain_groups.GroupDef` items for
            superposition definitions.
        prompts: Each circuit's clean prompt, by its id (``circuit_draws.circuit_prompts``).
            A circuit without one is left out.

    Returns:
        The targets.

    Examples:
        >>> from types import SimpleNamespace
        >>> head = SimpleNamespace(entity="head", target="L2/H4", units=[(2, 4, "head")], gain=0.3,
        ...                        commands=["open-interpretability audit m --head 4"])
        >>> [(t.slug, t.audit) for t in targets([head], "m")]
        [('m/L2/H4', 'open-interpretability audit m --head 4')]
    """
    from openinterpretability.circuit_draws.targets import slug_of
    from openinterpretability.explain import _slug
    from openinterpretability.explain.explain_plan import audit_command

    definitions = {g.name: g for g in groups if g.kind == "superposition"}
    out = []
    for e in planned:
        if e.entity == "superposition" and e.target in definitions:
            g = definitions[e.target]
            layer = int(e.target.split("/")[0][1:])
            out.append(Target(g.slug, model, layer, "", e.target, g.definition, e.gain))
        elif e.entity == "circuit" and e.target in (prompts or {}):
            out.append(Target(slug_of(model, e.target), model, -1, "", e.target, gain=e.gain,
                              prompt=prompts[e.target]))  # fmt: skip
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

    Examples:
        >>> order = [((2, 4, "head"), 0.3, "VERIFIED", True), ((2, 5, "head"), 0.3, None, False)]
        >>> found = standby_targets(order, [], "m", Path(), labels={"m/L2/H4": ("VERIFIED",)})
        >>> [(t.label, t.gain) for t in found]
        [('L2/H4', 0.5)]
    """
    from openinterpretability.explain import _slug, registry_labels
    from openinterpretability.explain.explain_plan import _label, audit_command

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


def explained_now(
    model: str, order: list, groups: list, wiki_dir: Path,
    labels: dict | None = None, circuits: dict | None = None,
) -> set:  # fmt: skip
    """The units of ``order`` that are explained in the registry now.

    Args:
        model: Model name for looking up unit and circuit labels.
        order: Ranked ``(unit, |attribution|, status, explained)`` tuples from ``explain``.
        groups: Superposition and circuit definitions that carry the answer.
        wiki_dir: Registry directory to load labels from when not cached.
        labels: Preloaded registry labels, or None to load them.
        circuits: Preloaded circuit labels, or None to load them.

    Returns:
        The units that are VERIFIED, or in a group that is.

    Examples:
        >>> order = [((2, 4, "head"), 0.3, None, False), ((2, 5, "head"), 0.1, None, False)]
        >>> explained_now("m", order, [], Path(), labels={"m/L2/H4": ("VERIFIED",)}, circuits={})
        {(2, 4, 'head')}
    """
    from openinterpretability.explain import _slug, registry_labels
    from openinterpretability.explain.explain_groups import circuit_labels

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
        """Return the units of this prompt that stand explained now."""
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
        from openinterpretability.explain.explain_coverage import prompt_coverage

        done = self._done()
        order = [(u, a, s, u in done) for u, a, s, _ in self.order]
        found = prompt_coverage(self.runner, self.prompt, self.means, self.token, self.position,
                                order, draws=self.draws, minimal=False)  # fmt: skip
        coverage = found["coverage"] if found["coverage"] is not None else 0.0
        best = max(found["random_draws"], default=0.0)
        self.note = f" (coverage {coverage:.1%}, best random set {best:.1%})"
        return coverage if coverage > best else 0.0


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
    # here reads epsilon, lock or runnable, so a mutant of their defaults changes nothing.
    def __call__(self, wiki_dir: Path, *,
                 epsilon: float = 0.0,  # noqa: ARG002  # pragma: no mutate, equivalent: see above
                 claims=(),
                 lock=None,  # noqa: ARG002  # pragma: no mutate, equivalent: see above
                 runnable=None):  # noqa: ARG002  # pragma: no mutate, equivalent: see above  # fmt: skip
        """The next experiment for the first target that needs one, as a planner ``Plan``.

        Args:
            wiki_dir: Registry directory to read states and stops from.
            epsilon: Unused keyword matching ``planner.plan_next``.
            claims: Open PR claims to skip or pass to follow-up selection.
            lock: Unused keyword matching ``planner.plan_next``. The loop's draw passes it
                (#8703). The targets are not the planner's priority list, so no lock is taken.
            runnable: Unused keyword matching ``planner.plan_next``. The targets skip the
                reviewer's own records themselves.
        """
        from openinterpretability.circuit_draws.targets import states as circuit_states
        from openinterpretability.loops.experiment_loop import say
        from openinterpretability.planning.planner import load_states, stopped

        self._stop_if_done()
        begun = time.monotonic()
        models = {t.model for t in (*self.targets, *self.standby)}
        model = next(iter(models)) if len(models) == 1 and self.rank != "expected" else None
        states = load_states(wiki_dir) if model is None else load_states(wiki_dir, model=model)
        states = {**states, **circuit_states(self.targets, wiki_dir)}  # (#4488)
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
        _rejoin_targets(self.standby, self.targets, self.done, states)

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
        return _pick_target(self, states, stops, claimed, claims, now, held)

    def _start(self, t: Target, choice):
        """Count the experiment's attempt, say that it starts, and return its ``Plan``.

        Args:
            t: The target.
            choice: The planner's candidate for it.

        Returns:
            The plan that the loop runs.
        """
        from openinterpretability.planning.planner import Plan

        self.attempts[t.slug] = self.attempts.get(t.slug, 0) + 1
        self.started += 1
        self._say_start(t)
        return Plan(seed=0, choice=choice, explored=False, candidates=[choice])

    def _say_start(self, t: Target) -> None:
        """Say which experiment starts: its count of the run's, its unit and its attempt (#5830).

        Args:
            t: The target that the experiment is for.
        """
        from openinterpretability.loops.experiment_loop import say

        of = self.limit or len(self.targets)
        say(f"experiment {self.started}/{of}: {t.label}, attempt {self.attempts[t.slug]}")

    def _stop_if_done(self) -> None:
        """Say the explained share, and end the run at the target or the limit (#4473, #6060).

        A draw comes after the previous experiment landed, so the share is measured here.
        """
        _stop_if_done(self)

    def _finished(self, t: Target, state, stops: set[str]) -> str | None:
        """Why a target needs no more runs, or None.

        Args:
            t: Target to check.
            state: Registry planner state for ``t``, or None if unstudied.
            stops: Slugs of units stopped as dead or default-on.
        """
        return _target_finished(
            t, state, stops, self.attempts, self.max_attempts, self.max_total_attempts
        )

    def _choice(self, t: Target, state, slugs: set[str], claims, now):
        """An audit for an unstudied unit, else its heaviest follow-up that isn't self-review.

        Args:
            t: Target to pick an experiment for.
            state: Registry planner state for ``t``, or None if unstudied.
            slugs: Slugs of all studied or stopped units in the registry.
            claims: Open PR claims to pass to ``candidates_for``.
            now: Timestamp of the current draw.
        """
        return _choose_candidate(t, state, slugs, claims, now, self.window, self.reviewer)

    def unstart(self, slug: str) -> None:
        """Give back the attempt and the run's count of a draw whose session ran nothing (#6066).

        Args:
            slug: The drawn target's slug.

        Examples:
            >>> t = Target("m/L1/H2", "m", 1, "", "L1/H2")
            >>> draws = TargetedDraws([t], "model-a", attempts={t.slug: 2}, started=2)
            >>> draws.unstart(t.slug)
            >>> draws.attempts[t.slug], draws.started
            (1, 1)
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

        Returns:
            The outcomes, as one line.

        Examples:
            >>> t = Target("m/L1/H2", "m", 1, "", "L1/H2")
            >>> TargetedDraws([t], "model-a", done={t.slug: "VERIFIED"}).summary()
            'L1/H2 VERIFIED'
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
