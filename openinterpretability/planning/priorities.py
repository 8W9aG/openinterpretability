"""The priority list: units that ``next`` draws before any random draw (#8491).

Each unit has its own file, ``priorities/<unit slug>.json``. For example,
``priorities/EleutherAI--pythia-70m/L4/H7.json``. One file for each unit means that adding
or removing a unit changes only that file, so two pull requests do not conflict.

- ``explain-family --write-priorities`` writes the joint plan's units. It adds new units and
  gives the units it plans a new rank. It never deletes a file.
- ``next`` draws the unit with the lowest draw rank that no open pull request claims
  (:func:`openinterpretability.planning.planner.plan_next`). The draw rank is the rank, moved back
  for each attempt after the first (:func:`draw_rank`). So the draw moves on from a unit
  that attempts keep failing to verify. The draw locks the unit until its pull
  request claims it (:func:`openinterpretability.planning.planner_claims.lock_unclaimed`, #8703).
- :func:`prune` deletes the file of each unit that is VERIFIED, stopped or exhausted
  (#8947). A worker runs it in the pull request that lands the unit's record, so that pull
  request also removes the unit.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

from pydantic import Field

from openinterpretability.core.paths import PRIORITIES_DIR  # noqa: F401 - re-exported
from openinterpretability.core.strict import StrictModel

RANK_STEP = 10  # the gap between ranks, so that a person can put a unit between two others
FREE_ATTEMPTS = 1  # the experiments on a unit that don't move it back
ATTEMPT_PENALTY = 3 * RANK_STEP  # each attempt after those moves a unit back three places


class PriorityUnit(StrictModel):
    """One unit entry on the priority list."""

    model: str = Field(min_length=1, description="The model, for example EleutherAI/pythia-70m.")
    slug: str = Field(min_length=1, description="The unit's slug, as its records use it.")
    layer: int = Field(ge=0)
    index: int = Field(ge=0, description="The neuron's or the head's index in its layer.")
    pole: str = Field(description="'positive' or 'negative' for a neuron pole, 'head' for a head.")
    rank: int = Field(ge=0, description="Lower ranks are drawn first.")
    gain: float | None = Field(default=None, description="The coverage that the plan expects.")
    issue: int | None = Field(default=None, description="The issue that the unit serves.")
    note: str = Field(default="", description="Where the unit comes from.")
    selection: Literal["attribution", "random"] = Field(
        default="attribution",
        description="Selection method recorded on the unit's audit.",
    )


def priority_path(root: Path, slug: str) -> Path:
    """The file of the unit ``slug`` under ``root``.

    Args:
        root: The priority list's folder.
        slug: The unit's slug.

    Returns:
        ``<root>/<slug>.json``.

    >>> priority_path(Path("priorities"), "EleutherAI--pythia-70m/L4/H7").as_posix()
    'priorities/EleutherAI--pythia-70m/L4/H7.json'
    """
    return root / f"{slug}.json"


def priority_files(root: Path) -> list[Path]:
    """Every unit file under ``root``.

    Args:
        root: The priority list's folder.

    Returns:
        The files in path order, or an empty list when ``root`` is missing.

    >>> priority_files(Path("no-such-folder"))
    []
    """
    return sorted(root.rglob("*.json")) if root.is_dir() else []


def load(root: Path) -> list[PriorityUnit]:
    """Every unit under ``root``.

    Args:
        root: The priority list's folder.

    Returns:
        The units by rank, then by slug.

    >>> load(Path("no-such-folder"))
    []
    """
    units = [PriorityUnit.model_validate_json(p.read_bytes()) for p in priority_files(root)]
    return sorted(units, key=lambda u: (u.rank, u.slug))


def write(root: Path, units: Sequence[PriorityUnit], start: int = RANK_STEP) -> list[Path]:
    """Write ``units`` in their order, with the ranks ``start``, ``start + RANK_STEP``, ….

    A unit that has a file already gets the new rank and values. A file of a unit that is not
    in ``units`` stays as it is.

    Args:
        root: The priority list's folder.
        units: The units, in the order that they are drawn.
        start: The first unit's rank.

    Returns:
        The paths that were written.

    >>> write(Path("unused"), [])
    []
    """
    paths = []
    for i, unit in enumerate(units):
        ranked = unit.model_copy(update={"rank": start + i * RANK_STEP})
        path = priority_path(root, unit.slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ranked.model_dump_json(indent=2) + "\n")
        paths.append(path)
    return paths


def finished(slug: str, states: dict, stops: Iterable[str]) -> str | None:
    """Why the unit ``slug`` is finished, or None while it needs work.

    A unit is finished when its standing is VERIFIED, or when a scan stopped on it (dead or
    default-on). It is finished too when it is exhausted (``NeuronState.exhausted``). The
    planner draws no new hypothesis on an exhausted unit. So the joint plan can choose a
    replacement (#8947).

    Args:
        slug: The unit's slug.
        states: ``load_states(wiki_dir)``, by slug.
        stops: The slugs of the units that a scan stopped on.

    Returns:
        ``"VERIFIED"``, ``"stopped (dead or default-on)"``, the exhaustion reason, or None.

    >>> finished("m/L0/N1-positive", {}, ["m/L0/N1-positive"])
    'stopped (dead or default-on)'
    >>> finished("m/L0/N1-positive", {}, []) is None
    True
    """
    if slug in set(stops):
        return "stopped (dead or default-on)"
    state = states.get(slug)
    if state is None:
        return None
    if state.standing[0] == "VERIFIED":
        return "VERIFIED"
    return state.exhausted


def prune(root: Path, wiki_dir: Path) -> list[tuple[Path, str]]:
    """Delete the file of each unit that is finished (:func:`finished`).

    Args:
        root: The priority list's folder.
        wiki_dir: The registry that says which units are finished.

    Returns:
        Each deleted path, with the reason.

    >>> prune(Path("no-such-folder"), Path("no-such-registry"))
    []
    """
    from openinterpretability.planning.planner import load_states, stopped

    files = priority_files(root)
    if not files:
        return []
    states = load_states(wiki_dir)
    stops = {ident.slug for ident in stopped(wiki_dir)}
    out = []
    for path in files:
        unit = PriorityUnit.model_validate_json(path.read_bytes())
        if why := finished(unit.slug, states, stops):
            path.unlink()
            out.append((path, why))
    return out


def attempts(state) -> int:
    """The experiments on a unit: every record of it, whatever its verdict.

    Args:
        state: The unit's state (``load_states``), or None when it has no record.

    Returns:
        The count.

    >>> from types import SimpleNamespace as S
    >>> attempts(None), attempts(S(experiments=4))
    (0, 4)
    """
    return 0 if state is None else state.experiments


def draw_rank(unit: PriorityUnit, state) -> int:
    """The rank that the draw orders ``unit`` by: its rank, moved back for each extra attempt.

    A unit leaves the list when it is VERIFIED, stopped or exhausted (:func:`finished`).
    Until then, without this, a unit that attempts keep failing to verify stays first, and
    every draw goes to it.

    Args:
        unit: The priority unit.
        state: The unit's state (``load_states``), or None when it has no record.

    Returns:
        The rank plus ``ATTEMPT_PENALTY`` for each attempt after ``FREE_ATTEMPTS``.

    >>> from types import SimpleNamespace as S
    >>> u = PriorityUnit.model_construct(rank=10)
    >>> [draw_rank(u, S(experiments=n)) for n in (0, 1, 3)]
    [10, 10, 70]
    """
    return unit.rank + ATTEMPT_PENALTY * max(0, attempts(state) - FREE_ATTEMPTS)


def draw_order(units: Sequence[PriorityUnit], states) -> list[PriorityUnit]:
    """``units`` in the order that the draw tries them: by draw rank, then by slug.

    Args:
        units: The priority units.
        states: ``load_states(wiki_dir)``.

    Returns:
        The units, sorted.

    >>> u = PriorityUnit.model_construct
    >>> [x.slug for x in draw_order([u(slug="b", rank=10), u(slug="a", rank=10)], {})]
    ['a', 'b']
    """
    return sorted(units, key=lambda u: (draw_rank(u, states.get(u.slug)), u.slug))


def priority_choice(units, states, slugs, stops, claims, now, windows, models=(), lock=None,
                    runnable=None):  # fmt: skip
    """The draw for the first unit, by draw rank, that needs work and that no one claims.

    A unit with no record gets an ``explore`` audit chosen by attribution. A studied unit gets
    the planner's heaviest follow-up, such as ``revise`` for NEEDS_REVISION. Units that are
    finished (:func:`finished`), claimed, outside ``models`` or with no follow-up are skipped.
    With ``lock``, the draw also takes the unit's lock, and a unit whose lock another draw
    holds is skipped too (#8703). With ``runnable``, a follow-up that the caller can't run is
    passed over before the lock. The unit stays free for a caller that can run it (#16315).

    Args:
        units: The priority units (:func:`load`). The draw tries them by :func:`draw_rank`.
        states: ``load_states(wiki_dir)``.
        slugs: The studied slugs, ``planner_states.studied``.
        stops: The slugs of the units that a scan stopped on.
        claims: The claims of open pull requests.
        now: The time of the draw.
        windows: The configured window of each model.
        models: When not empty, only these models' units are drawn.
        lock: ``planner_claims.lock_unclaimed``, or None to take no lock.
        runnable: Callable telling if the caller can run a candidate, or None when it can
            run each one (#16315).

    Returns:
        A :class:`~openinterpretability.planning.planner.Candidate`, or None when no unit can be
        drawn.

    >>> priority_choice([], {}, set(), set(), [], None, {}) is None
    True
    """
    from openinterpretability.planning.planner import claim_key
    from openinterpretability.planning.planner_claims import claimed

    for unit in draw_order(units, states):
        if models and unit.model not in models:
            continue
        if finished(unit.slug, states, stops):
            continue
        key = claim_key(unit.slug)
        if claimed(key, claims) or claimed(unit.slug, claims):
            continue
        choice = _unit_draw(unit, states.get(unit.slug), slugs, now, windows, runnable)
        if choice is None:
            continue
        if lock is None:
            return choice
        if lock(key):
            return replace(choice, locked=True)
    return None


def _unit_draw(unit: PriorityUnit, state, slugs, now, windows, runnable=None):
    """The draw for ``unit``: an audit when it has no ``state``, else its heaviest follow-up.

    Args:
        unit: The priority unit.
        state: The unit's state (``load_states``), or None when it has no record.
        slugs: The studied slugs.
        now: The time of the draw.
        windows: The configured window of each model.
        runnable: Callable telling if the caller can run a candidate, or None when it can
            run each one (#16315).

    Returns:
        A :class:`~openinterpretability.planning.planner.Candidate`, or None when the unit has no
        follow-up that can run.
    """
    from openinterpretability.explain.explain_plan import audit_command
    from openinterpretability.planning.planner import (
        SKILLS,
        Candidate,
        _audit_options,
        candidates_for,
    )

    why = f"priority rank {unit.rank}" + (f" (#{unit.issue})" if unit.issue else "")
    if (rank := draw_rank(unit, state)) != unit.rank:
        why += f", drawn at {rank} after {attempts(state)} attempts"
    if state is None:
        audit = audit_command(
            unit.model, (unit.layer, unit.index, unit.pole), windows.get(unit.model),
            selection=unit.selection,
        )  # fmt: skip
        return Candidate(
            kind="explore", model=unit.model, weight=1.0,
            rationale=f"{why}: unstudied, so an audit chosen by {unit.selection}",
            commands=[audit], slug=unit.slug, skills=SKILLS["explore"], layer=unit.layer,
            audit=_audit_options([audit]),
        )  # fmt: skip
    found = [c for c in candidates_for(state, slugs, (), now) if c.slug == unit.slug]
    if runnable is not None:
        found = [c for c in found if runnable(c)]
    if not found:  # its follow-ups are all on its opposite pole, or none can run
        return None
    best = max(found, key=lambda c: c.weight)
    return replace(best, rationale=f"{why}: {best.rationale}")


def from_plan(chosen, model: str, issue: int | None, note: str = "", reserve: int = 0,
              skip=frozenset()) -> list[PriorityUnit]:  # fmt: skip
    """The poles and heads that a joint plan picked, in the plan's order, then ``reserve`` more.

    The plan gives a gain to each target that it picked. The targets after them, with no gain,
    are reserves. A reserve's ``reserve_gain`` is its joint gain on top of the plan. Only a
    reserve with a measured gain that is not negative is written (#12924). A unit that pushes
    against the answer lowers the coverage when the loops verify it. The ``reserve`` reserves
    with the best gain that are not in ``skip`` come after the plan's units (#12288). Each one
    keeps its gain as its ``gain``.
    Then the loops have units to draw while the next plan runs. Superpositions are
    left out: ``next`` draws neither them nor circuits from a unit's state. Each unit's rank is
    its place in the list; :func:`write` sets the final ranks.

    Args:
        chosen: The plan's targets, in its order (``prepare_family(...).chosen``,
            :class:`~openinterpretability.planning.explanation_targets.Target`).
        model: The model.
        issue: The issue that the units serve, or None.
        note: Where the units come from.
        reserve: How many reserves to add after the plan's units.
        skip: The slugs of reserves to leave out, such as finished units.

    Returns:
        One unit for each pole and head target that the plan picked, then the reserves.

    >>> from types import SimpleNamespace as T
    >>> [u.slug for u in from_plan([T(slug="a--b/L4/H7", gain=0.2),
    ...                             T(slug="a--b/L4/S0123456789ab", gain=0.1),
    ...                             T(slug="a--b/L4/H8", gain=None)], "a/b", 1)]
    ['a--b/L4/H7']
    """
    from openinterpretability.builder.pages.explanation_pages import UNIT_PAGE
    from openinterpretability.explain.explain_joint import EPSILON

    out: list[PriorityUnit] = []
    reserves: list[tuple[float, PriorityUnit]] = []
    for t in chosen:
        found = UNIT_PAGE.match(t.slug)
        if found is None:  # a superposition
            continue
        if t.gain is None:  # a reserve that the plan left
            gain = t.reserve_gain if reserve else None
            if gain is not None and gain > -EPSILON and t.slug not in skip:
                pole = found["pole"] or "head"
                reserves.append((gain, PriorityUnit(
                    model=model, slug=t.slug, layer=int(found["layer"]),
                    index=int(found["unit"][1:]), pole=pole, gain=gain, issue=issue,
                    rank=0,  # pragma: no mutate, equivalent: the return line sets the rank
                    note=f"{note}, reserve")))  # fmt: skip
            continue
        pole = found["pole"] or "head"
        out.append(PriorityUnit(model=model, slug=t.slug, layer=int(found["layer"]),
                                index=int(found["unit"][1:]), pole=pole, rank=len(out),
                                gain=t.gain, issue=issue, note=note))  # fmt: skip
    best = sorted(reserves, key=lambda r: -r[0])[:reserve]  # stable: plan order on ties
    return out + [r.model_copy(update={"rank": len(out) + i}) for i, (_, r) in enumerate(best)]


def first_unit(wiki_dir: Path, states, slugs, claims, now, models=(), lock=None, runnable=None):
    """The draw from the priority list next to the registry ``wiki_dir``, or None.

    Args:
        wiki_dir: The registry. ``priorities/`` and ``pyproject.toml`` sit beside it.
        states: ``load_states(wiki_dir)``.
        slugs: The studied slugs.
        claims: The claims of open pull requests.
        now: The time of the draw.
        models: When not empty, only these models' units are drawn.
        lock: ``planner_claims.lock_unclaimed``, or None to take no lock.
        runnable: Callable telling if the caller can run a candidate, or None when it can
            run each one (#16315).

    Returns:
        :func:`priority_choice`'s draw, or None when the list has no unit to draw.

    >>> first_unit(Path("no-such-root/wiki"), {}, set(), [], None) is None
    True
    """
    from openinterpretability.core.paths import DEFAULT_PYPROJECT
    from openinterpretability.planning.planner import configured_windows, stopped

    root = Path(wiki_dir).parent
    units = load(root / PRIORITIES_DIR)
    if not units:
        return None
    stops = {ident.slug for ident in stopped(wiki_dir)}
    windows = configured_windows(root / DEFAULT_PYPROJECT)
    return priority_choice(units, states, slugs, stops, claims, now, windows, models, lock,
                           runnable)  # fmt: skip


def check_priorities(wiki_dir: Path, report) -> None:
    """Each file of the priority list (priorities/, #8491) parses and sits at its unit's path.

    The list sits next to ``wiki_dir``. It is small, so every file is read on every check.

    Args:
        wiki_dir: The registry.
        report: The ``checks.CheckReport`` that gets each problem.

    >>> from openinterpretability.checking.checks import CheckReport
    >>> report = CheckReport()
    >>> check_priorities(Path("no-such-root/wiki"), report)
    >>> report.ok
    True
    """
    from pydantic import ValidationError

    from openinterpretability.core.identifiers import model_slug

    root = wiki_dir.parent / PRIORITIES_DIR
    # A unit that is not its model's, or that sits at another path, would draw the wrong unit.
    for path in priority_files(root):
        try:
            unit = PriorityUnit.model_validate_json(path.read_bytes())
        except ValidationError:
            report.add(path, "invalid priority unit")
            continue
        if not unit.slug.startswith(f"{model_slug(unit.model)}/"):
            report.add(path, f"the slug {unit.slug!r} is not a unit of {unit.model}")
        if path != priority_path(root, unit.slug):
            report.add(path, f"priority unit belongs at {priority_path(root, unit.slug)}")
