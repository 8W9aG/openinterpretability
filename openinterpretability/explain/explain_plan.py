"""The experiments that a complete explanation of one answer needs (issue #3742).

``open-interpretability explain`` ranks every unit by |attribution| and lists the
superpositions and circuits that carry the answer (:mod:`openinterpretability.explain`).
:func:`plan` lists an experiment for each of them that is not VERIFIED:

- *Poles and heads*, in rank order, until the explained share plus the planned share
  reaches ``target``. An unstudied unit gets an audit with ``--selection attribution``,
  because the answer chose it, so its result stays out of the random-selection
  statistics. A studied unit gets the planner's heaviest follow-up on its own record
  (``planner.candidates_for``). A stopped unit (dead or default-on), or a studied unit with
  no follow-up, can't be planned, and its share goes to ``blocked``.
- *Superpositions*: an unstudied one gets the planner's superposition draw, and a
  studied one its heaviest follow-up.
- *Circuits*: a task hypothesis on this prompt (``circuits propose`` and ``circuits
  review``). One prompt has no corrupted twin, so the task file must be written first.
  With ``explain --run``, the run's agents write it (#4488).

A share is of this prompt's first-order attribution. A VERIFIED explanation describes its
unit on the scan corpus, so it may not cover this prompt.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from datetime import UTC, datetime

from openinterpretability.explain.explain_groups import HEAD

TARGET = 1.0  # a complete explanation; --target lowers it
CAVEAT = (
    "Shares are of this prompt's first-order attribution. A VERIFIED explanation describes "
    "its unit on the scan corpus, so it may not cover this prompt."
)


@dataclass
class PlannedExperiment:
    """One experiment that would raise the explained share."""

    target: str  # L3/N7+, L3/H2, L20/S0123456789ab or C4
    entity: str  # pole, head, superposition or circuit
    share: float  # of the total |attribution|; a group's overlaps its members'
    status: str
    draw: str  # explore, revise, new_hypothesis, superposition, circuit, …
    rationale: str
    commands: list[str]
    covered_by: list[str] = field(default_factory=list)  # planned groups that hold the unit
    units: list = field(default_factory=list, repr=False)  # the unit keys it would explain
    gain: float | None = None  # the prompt coverage it would add (explain_coverage.add_gains)


@dataclass
class Plan:
    """The experiments, and what they reach."""

    target: float
    explained: float  # the share explained now
    planned_share: float  # the share the planned unit experiments would add
    blocked: float  # the share that no experiment can raise
    experiments: list[PlannedExperiment]  # poles and heads, in rank order
    groups: list[PlannedExperiment]  # superpositions and circuits, by |attribution|
    blocked_units: list[dict]  # {target, share, reason}

    @property
    def reaches(self) -> float:
        """The explained share once every planned unit experiment is VERIFIED.

        Examples:
            >>> Plan(1.0, 0.3, 0.4, 0.0, [], [], []).reaches
            0.7
        """
        return self.explained + self.planned_share


def audit_command(
    model: str, unit: tuple[int, int, str], window: int | None, selection: str = "attribution"
) -> str:
    """The audit of an unstudied pole or head.

    Args:
        model: HuggingFace model name or local path.
        unit: Tuple of ``(layer, index, pole)`` identifying the pole or head.
        window: Context window length in tokens, or ``None`` for the default.
        selection: Selection provenance recorded on the audit (default ``"attribution"``).

    Returns:
        Shell command string that runs ``open-interpretability audit`` for ``unit``.

    Raises:
        ValueError: When ``unit``'s pole is not ``head``, ``positive``, or ``negative``.

    Examples:
        >>> audit_command("m", (2, 5, "head"), None)
        'open-interpretability audit --model m --layer 2 --head 5 --selection attribution'
    """
    layer, index, pole = unit
    which = f"--head {int(index)}" if pole == HEAD else f"--neuron {int(index)} --pole {pole}"
    if pole not in (HEAD, "positive", "negative"):
        raise ValueError(f"not a pole: {pole!r}")
    command = (
        f"open-interpretability audit --model {shlex.quote(model)} --layer {int(layer)} {which} "
        f"--selection {selection}"
    )
    return command + (f" --window-tokens {window}" if window else "")


def _follow_up(state, slugs: set[str], now: datetime):
    """The planner's heaviest follow-up on a studied unit, or None.

    Args:
        state: Recorded experiment state for the unit.
        slugs: Existing record slugs in the wiki directory.
        now: Reference timestamp for follow-up scheduling.
    """
    from openinterpretability.planning.planner import candidates_for

    found = list(candidates_for(state, slugs, (), now))
    return max(found, key=lambda c: c.weight) if found else None


def _unit(model, unit, status, states, window, slugs, now):
    """``(draw, rationale, commands)`` for one unexplained unit, or the reason it is blocked.

    Args:
        model: HuggingFace model name or local path.
        unit: Tuple of ``(layer, index, pole)`` identifying the pole or head.
        status: Current explanation status of the unit.
        states: Mapping from unit slug to recorded experiment state.
        window: Context window length in tokens, or ``None`` for the default.
        slugs: Existing record slugs in the wiki directory.
        now: Reference timestamp for follow-up scheduling.
    """
    from openinterpretability.explain import _slug

    if status == "stopped":
        return "a scan stopped on it (dead or default-on)"
    if status == "unstudied":
        why = "unstudied; the answer chose it, so the audit records selection attribution"
        return "explore", why, [audit_command(model, unit, window)]
    state = states.get(_slug(model, unit))
    # An exhausted unit keeps small follow-ups, such as a re-evaluation, but `next` never draws
    # it for a plan (#8947). So it is blocked, and the plan chooses other units (#9920).
    if state is not None and state.exhausted:
        return f"{status}, and {state.exhausted}"
    best = _follow_up(state, slugs, now) if state is not None else None
    if best is None:
        return f"{status}, and the planner has no follow-up for it"
    return best.kind, best.rationale, best.commands


def _label(unit) -> str:
    """Format a ``(layer, index, pole)`` key as a unit label.

    Args:
        unit: Tuple of ``(layer, index, pole)`` identifying the pole or head.
    """
    from openinterpretability.explain import PoleAttribution

    return PoleAttribution(*unit, 0.0, 0.0).label


def plan(result, states: dict, model: str, *, target: float = TARGET, window=None,
         groups=(), now: datetime | None = None) -> Plan:  # fmt: skip
    """The experiments that raise ``result``'s explained share to ``target`` (module docstring).

    Args:
        result: Attribution result for the prompt.
        states: Mapping from unit slug to recorded experiment state.
        model: HuggingFace model name or local path.
        target: Target share of attribution for the plan.
        window: Context window length in tokens, or ``None`` for the default.
        groups: Superposition and circuit definitions active on the prompt.
        now: Reference timestamp for follow-up scheduling, or ``None``.

    Returns:
        :class:`Plan` listing unit experiments, group experiments, and blocked units.

    Examples:
        >>> from types import SimpleNamespace
        >>> res = SimpleNamespace(order=[((0, 1, "positive"), 1.0, "unstudied", False)],
        ...     verified_share=0.0, groups=[], total=1.0)
        >>> [e.target for e in plan(res, {}, "demo/m").experiments]
        ['L0/N1+']
    """
    now = now or datetime.now(UTC)
    total = sum(share for _, share, _, _ in result.order) or 1.0
    explained = result.verified_share
    slugs = set(states)
    planned_groups = plan_groups(result, groups, states, model, window, slugs, now)
    holders = {u: [g.target for g in planned_groups if g.target in names]
               for u, names in _membership(groups).items()}  # fmt: skip
    experiments, blocked_units, planned, blocked = [], [], 0.0, 0.0
    for unit, raw, status, done in result.order:
        if explained + planned >= target - 1e-12:
            break
        if done or not raw:
            continue
        share, found = raw / total, _unit(model, unit, status, states, window, slugs, now)
        if isinstance(found, str):
            blocked += share
            blocked_units.append({"target": _label(unit), "share": share, "reason": found})
            continue
        planned += share
        entity = "head" if unit[2] == HEAD else "pole"
        held = holders.get(unit, [])
        experiments.append(
            PlannedExperiment(_label(unit), entity, share, status, *found, held, [unit])
        )
    return Plan(target, explained, planned, blocked, experiments, planned_groups, blocked_units)


def _membership(groups) -> dict:
    """Each unit key → the names of the groups that hold it.

    Args:
        groups: Superposition and circuit definitions with ``units`` and ``name`` fields.
    """
    out: dict = {}
    for g in groups:
        for unit in g.units:
            out.setdefault(unit, set()).add(g.name)
    return out


def plan_groups(result, groups, states, model, window, slugs, now) -> list[PlannedExperiment]:
    """An experiment for each superposition and circuit that carries the answer, unverified.

    Args:
        result: Attribution result for the prompt.
        groups: Superposition and circuit definitions active on the prompt.
        states: Mapping from unit slug to recorded experiment state.
        model: HuggingFace model name or local path.
        window: Context window length in tokens, or ``None`` for the default.
        slugs: Existing record slugs in the wiki directory.
        now: Reference timestamp for follow-up scheduling.

    Returns:
        Planned :class:`PlannedExperiment` entries for unverified groups.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.explain.explain_groups import GroupAttribution, GroupDef
        >>> g = GroupDef("circuit", "C0", "C0", ((0, 1, 1.0),))
        >>> res = SimpleNamespace(groups=[GroupAttribution("circuit", "C0", 1, 0.5)], total=1.0)
        >>> t = datetime(2026, 1, 1, tzinfo=UTC)
        >>> [e.target for e in plan_groups(res, [g], {}, "m", None, set(), t)]
        ['C0']
    """
    by_name = {(g.kind, g.name): g for g in groups}
    total = result.total or 1.0
    out = []
    for found in result.groups:
        if found.status == "VERIFIED" or not found.attribution:
            continue
        g = by_name[(found.kind, found.name)]
        make = _superposition if g.kind == "superposition" else _circuit
        draw, why, commands = make(g, found.status, states, model, window, slugs, now)
        share = abs(found.attribution) / total
        out.append(PlannedExperiment(g.name, g.kind, share, found.status, draw, why, commands,
                                     units=list(g.units)))  # fmt: skip
    return out


def _superposition(g, status, states, model, window, slugs, now):  # noqa: ARG001
    """Build the next experiment tuple for an unverified superposition.

    Args:
        g: Superposition definition from :func:`plan_groups`.
        status: Current explanation status of the superposition.
        states: Mapping from slug to recorded experiment state.
        model: HuggingFace model name or local path.
        window: Context window length in tokens, or ``None`` for the default.
        slugs: Existing record slugs in the wiki directory.
        now: Reference timestamp for follow-up scheduling.
    """
    # The same arguments as _circuit: plan_groups calls either one through ``make``.
    from openinterpretability.planning.planner_superpositions import (
        _candidate,
        default_definitions,
        definition_identifier,
    )

    state = states.get(g.slug)
    best = _follow_up(state, slugs, now) if state is not None else None
    if best is None:
        ident = definition_identifier(g.definition)
        best = _candidate(ident, g.definition, default_definitions(model), window)
    return best.kind, best.rationale, best.commands


def _circuit(g, status, states, model, window, slugs, now):  # noqa: ARG001
    """Build the task-hypothesis experiment tuple for an unverified circuit.

    Args:
        g: Circuit definition from :func:`plan_groups`.
        status: Current explanation status of the circuit.
        states: Mapping from slug to recorded experiment state.
        model: HuggingFace model name or local path.
        window: Context window length in tokens, or ``None`` for the default.
        slugs: Existing record slugs in the wiki directory.
        now: Reference timestamp for follow-up scheduling.
    """
    # The same arguments as _superposition: plan_groups calls either one through ``make``.
    from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR

    files = f"{DEFAULT_EXCHANGE_DIR}/circuit-{g.name}"  # a working folder, not a cited input
    why = (
        f"{status}: a task hypothesis on this prompt. One prompt has no corrupted twin, so "
        f"write {files}/task.json first: this prompt as a clean prompt, with a corrupted "
        "prompt of the same token length. `explain --run` has its agents write it"
    )
    commands = [
        f"open-interpretability circuits propose --model {model} --circuit {g.name} "
        f"--task {files}/task.json --explanation '<what the members compute>' "
        f"--agent-model <model> --out {files}/hypothesis.json",
        f"open-interpretability circuits review --hypothesis {files}/hypothesis.json "
        f"--probes {files}/probes.json",
    ]
    return "circuit", why, commands


def answer_step(wiki_dir, model: str, prompt: str, position: int, answer: str,
                coverage: dict, dependence: dict | None = None) -> dict:  # fmt: skip
    """The answer experiment that the plan lists last (#4778, ``core/records/answer_records.py``).

    Units say what each part of the model does. An answer claim says how they make this
    answer. So it is planned once some units are explained, which gives a minimal set. The
    attempts go on until one claim is VERIFIED, or ``MAX_ATTEMPTS`` claims are on record.

    ``dependence`` is :func:`~openinterpretability.answers.answer_review.dependence`. Under rule 1.2
    (#6034), when ``all_cut`` is below ``AnswerPolicy().min_all_cut``, the plan still runs
    an attempt and notes that the ``route_cut`` fallback baseline applies.

    Args:
        wiki_dir: Path to the wiki directory storing explanation records.
        model: HuggingFace model name or local path.
        prompt: Input prompt text under study.
        position: Token index in ``prompt`` where the answer occurs.
        answer: Target answer token string.
        coverage: Prompt coverage measurements with ``minimal_units``.
        dependence: Output of :func:`~openinterpretability.answers.answer_review.dependence`, or
            ``None``.

    Returns:
        Dictionary with ``prompt_id``, ``status``, ``attempts``, ``commands``, ``newest``,
        ``dependence``, and ``reason``.

    Examples:
        >>> step = answer_step(getfixture("tmp_path"), "m", "Hi", 0, "!", {})
        >>> step["status"], step["commands"]
        ('unstudied', [])
    """
    from openinterpretability.core.records.answer_records import (
        MAX_ATTEMPTS,
        AnswerPolicy,
        load,
        next_attempt,
        summary,
        working_dir,
    )
    from openinterpretability.core.records.explanation_records import prompt_id

    pid = prompt_id(model, position, prompt)
    records = load(wiki_dir, model, pid)
    newest = records[-1].verdict.status if records else "unstudied"
    out = {"prompt_id": pid, "status": newest, "attempts": len(records), "commands": [],
           "newest": summary(records[-1]) if records else None,
           "dependence": dependence}  # fmt: skip
    attempt = next_attempt(records)
    if newest == "VERIFIED":
        return out | {"reason": "a claim is VERIFIED"}
    if attempt is None:
        return out | {"reason": f"blocked: {MAX_ATTEMPTS} claims, none VERIFIED"}
    if not coverage.get("minimal_units"):
        return out | {"reason": "no explained units yet: explain the units first"}
    folder = working_dir(pid).as_posix()
    out["commands"] = [
        f"open-interpretability answers propose-prompt {shlex.quote(prompt)} --model {model} "
        f"--position {position} --answer {shlex.quote(answer)}",
        f"open-interpretability answers review-prompt --claim {folder}/claim-{attempt}.json",
        f"open-interpretability answers review --claim {folder}/claim-{attempt}.json "
        f"--probes {folder}/answer-{attempt}.probes.json",
    ]
    why = (f"attempt {attempt} of at most {MAX_ATTEMPTS}: the answer-proposer and "
           "answer-reviewer agents write the claim and the probes")  # fmt: skip
    min_all_cut = AnswerPolicy().min_all_cut
    if dependence is not None and dependence["all_cut"] < min_all_cut:
        why += _fallback_note(dependence, min_all_cut)
    return out | {"reason": why}


def _fallback_note(dependence: dict, min_all_cut: float) -> str:
    """Note that the route-cut fallback baseline applies when effects cancel (#6034).

    Args:
        dependence: Output of :func:`~openinterpretability.answers.answer_review.dependence`.
        min_all_cut: Minimum all-unit cut (nats) for the all-unit baseline.

    Returns:
        Parenthetical note naming the all-unit cut and the fallback threshold.
    """
    return f" (route-cut fallback: all-unit cut {dependence['all_cut']:.3f} < {min_all_cut:g} nat)"


def answer_lines(step: dict) -> list[str]:
    """How the plan prints :func:`answer_step`.

    Args:
        step: Answer experiment dictionary from :func:`answer_step`.

    Returns:
        Formatted lines summarizing the answer experiment and its commands.

    Examples:
        >>> answer_lines({"status": "unstudied", "attempts": 0, "reason": "wait", "commands": []})
        ['Answer experiment: unstudied, 0 claims; wait.']
    """
    lines = [f"Answer experiment: {step['status']}, {step['attempts']} claims; {step['reason']}."]
    return lines + [f"    $ {command}" for command in step["commands"]]
