"""``explain --run``: run an answer's plan through the experiment loop (#4473, #4474).

The run takes the plan's unit, superposition and circuit experiments by coverage gain, and runs
them until the explained share reaches the target. When the loop ends, its worktree is
reset to ``origin/main``. :func:`run_plan` returns what the run did, so the command can
explain the answer again, as the registry stands after the run, and record that.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import click

from openinterpretability.explain.running import explain_slots
from openinterpretability.loops.loop_pending import PendingRecords


def run_plan(found, ask, agents: tuple[str, str, str], max_attempts: int, limit: int,
         wiki_dir: Path, measure=(None, None), local: bool = False, prepared=None,
         judge: str = "", batch=None, *, rank: str = "first",
         max_total_attempts: int = 0, worktree: Path | None = None):  # fmt: skip
    """Run the plan through the experiment loop, and return what it did.

    It returns the run's summary, its exit code and the records of its open PRs
    (:class:`~openinterpretability.loops.loop_pending.PendingRecords`).

    Units, superpositions and circuits run by coverage gain until the causal coverage reaches
    the target (#4473, #4476, #4488). When the loop ends, its worktree resets to
    ``origin/main``. Its PRs land without waiting for CI, so the caller measures with the
    pending records in place (#5826).

    Args:
        found: Result, plan and groups from ``explain``.
        ask: Prompt request holding the model, prompt and position.
        agents: ``(proposer, reviewer, provider)`` names for the loop.
        max_attempts: Maximum runs per unit before giving up on it.
        limit: Maximum experiments to start, or 0 for no limit.
        wiki_dir: Registry directory to read states from.
        measure: ``(runner, means)`` for causal coverage, or ``(None, None)`` to count
            the share of |attribution|.
        local: Work in the user's checkout with no PR and no reset (#5827).
        prepared: :class:`Prepared` plan from ``explain-family`` (#7819), or None for
            ``found``'s plan.
        judge: Optional override judge model (e.g., ``typesafe/jev-latest``, #8212).
        batch: Optional :class:`~openinterpretability.loops.loop_batch.Batch` to land many
            experiments in one PR (#8213).
        rank: Target order: ``first`` (plan order) or ``expected`` (gain × verify odds,
            #7393).
        max_total_attempts: Skip units with at least this many prior registry attempts
            (#7005).
        worktree: The loop's worktree, or None for this slot's (``explain --worktree``,
            #14996).

    Returns:
        Tuple ``(ran, exit_code, pending)`` summarizing the run, exit status, and open PRs.
    """
    from openinterpretability.cli.runs.cli_loop import _api_model, run_loop
    from openinterpretability.planning.explanation_targets import TargetedDraws
    from openinterpretability.planning.planner import configured_windows

    for model_name in (*agents[:2], judge):
        if model_name:
            _api_model(None, None, model_name)  # an external model has nobody to answer it
    proposer, reviewer, sessions = _agents(agents, local)
    _check_run_options(local, sessions, judge, batch)
    plan = prepared or prepare(found, ask, measure, wiki_dir)
    shared = explain_slots.from_env()  # a slot of `--parallel N` shares its draws (#7389)
    chosen = order_by_layer(plan.chosen) if shared is not None else plan.chosen
    labels = ", ".join(t.label for t in chosen)
    click.echo(f"Running {len(chosen)} experiments, by coverage gain, until the coverage "
               f"reaches {plan.target:.0%}: {labels}")  # fmt: skip
    window = configured_windows().get(ask.model)
    if hasattr(plan.meter, "shared"):  # a family's meter shares its last measure (#7873)
        plan.meter.shared = shared
    draws = TargetedDraws(chosen, reviewer, max_attempts, meter=plan.meter,
                          target=plan.target, limit=limit, window=window, shared=shared,
                          wait=time.sleep, rank=rank, standby=plan.standby,
                          max_total_attempts=max_total_attempts)  # fmt: skip
    out: dict = {}
    extra = {k: v for k, v in (("judge", judge or None), ("batch", batch)) if v is not None}
    code = run_loop(proposer, reviewer, draws, out=out, local=local, sessions=sessions,
                    worktree=worktree or explain_slots.slot_worktree(), **extra)  # fmt: skip
    loop = out.get("loop")
    ran = _ran(loop, plan.before, code, local)
    pending = loop.options.pending if loop is not None else PendingRecords()
    if code == 0 and not local:  # the answer experiment comes after the unit experiments (#4891)
        from openinterpretability.explain.running.explain_answers import run_answers

        ran = run_answers(ran, pending, sessions, measure, ask, wiki_dir)
    return ran.model_copy(update={"shares": draws.shares}), code, pending


def order_by_layer(items: list) -> list:
    """Group ``items`` by ``(model, layer)``, keeping each group's first appearance (#9224).

    Units on the same layer run consecutively so later units reuse the cached layer scan.

    Args:
        items: Targets with ``model`` and ``layer`` attributes.

    Returns:
        The same targets, grouped by ``(model, layer)``.

    Examples:
        >>> from types import SimpleNamespace
        >>> a = [SimpleNamespace(model="m", layer=2, label="a"),
        ...      SimpleNamespace(model="m", layer=5, label="b"),
        ...      SimpleNamespace(model="m", layer=2, label="c")]
        >>> [x.label for x in order_by_layer(a)]
        ['a', 'c', 'b']
    """
    groups: dict[tuple[str, int], list] = {}
    for item in items:
        groups.setdefault((item.model, item.layer), []).append(item)
    return [item for group in groups.values() for item in group]


@dataclass(frozen=True)
class Prepared:
    """What a run draws for, and when it stops.

    ``chosen`` holds the targets, in the order that the run draws them. The run ends when
    ``meter`` gives ``target`` or more, and the meter measures again before each draw.
    ``standby`` holds the units that were VERIFIED at the start. Each one is a target again
    if it loses VERIFIED (#7773). ``before`` is the coverage at the start, for the record.
    """

    chosen: list
    target: float
    meter: object
    standby: list
    before: float


def prepare(found, ask, measure, wiki_dir: Path) -> Prepared:
    """One prompt's run: its plan's targets, by coverage gain, and its meter.

    Args:
        found: explain's result, plan and groups.
        ask: The question: the model, the prompt and the position.
        measure: ``(runner, means)`` for the causal coverage, or ``(None, None)`` to count
            the share of |attribution|.
        wiki_dir: The registry.

    Returns:
        The prepared run.

    Examples:
        >>> import contextlib, io
        >>> from types import SimpleNamespace
        >>> res = SimpleNamespace(order=[], groups=[])
        >>> pl = SimpleNamespace(experiments=[], groups=[], blocked=0.0)
        >>> found = SimpleNamespace(result=res, planned=pl, groups=[],
        ...     reach={"now": 0.0, "reach": 0.5, "target": 0.5, "experiments": 1},
        ...     coverage={"coverage": 0.1})
        >>> ask = SimpleNamespace(model="m", prompt="a", position=-1)
        >>> with contextlib.redirect_stdout(io.StringIO()):
        ...     prep = prepare(found, ask, (None, None), getfixture("tmp_path"))
        >>> prep.target
        0.5
    """
    from openinterpretability.circuit_draws.targets import circuit_prompts, clean_prompt
    from openinterpretability.planning.explanation_targets import (
        by_gain,
        standby_targets,
        targets,
    )

    result, planned, model = found.result, found.planned, ask.model
    ordered = _merge_groups(planned.experiments, by_gain(planned.groups))
    prompt = clean_prompt(getattr(measure[0], "tokenizer", None), ask.prompt, ask.position)
    chosen = targets(ordered, model, found.groups, circuit_prompts(ordered, prompt))
    left_out = [e.target for e in ordered if e.entity == "circuit"] if prompt is None else []
    target = _reachable(found.reach, planned, left_out)
    standby = standby_targets(result.order, chosen, model, wiki_dir)  # if one loses VERIFIED
    before = found.coverage.get("coverage") or 0.0
    return Prepared(chosen, target, _meter(found, ask, measure, wiki_dir), standby, before)


def _merge_groups(experiments: list, groups: list) -> list:
    """Merge ``groups`` into ``experiments`` by gain while keeping ``experiments`` in order.

    Each group with a measured gain is placed before the first unit experiment with a lower
    or unmeasured gain. Groups without a measured gain go at the end.

    Args:
        experiments: Unit experiments in greedy order.
        groups: Superposition and circuit experiments, highest gain first.

    Returns:
        The merged list.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> exps = [N(target="u1", gain=0.2), N(target="u2", gain=0.05), N(target="u3", gain=None)]
        >>> grps = [N(target="C1", gain=0.1), N(target="C2", gain=None)]
        >>> [e.target for e in _merge_groups(exps, grps)]
        ['u1', 'C1', 'u2', 'u3', 'C2']
    """
    out = list(experiments)
    for g in groups:
        if g.gain is None:
            out.append(g)
            continue
        pos = next((i for i, e in enumerate(out) if e.gain is None or e.gain < g.gain), len(out))
        out.insert(pos, g)
    return out


def _meter(found, ask, measure, wiki_dir: Path):
    """The run's meter of the prompt's explained share, which ends it at the target (#4473).

    Args:
        found: explain's result, plan and groups.
        ask: The question: the model, the prompt and the position.
        measure: ``(runner, means)`` for the causal coverage, or ``(None, None)`` to count
            the share of |attribution|.
        wiki_dir: The registry.

    Returns:
        A ``CoverageMeter``, or a ``ShareMeter`` with no runner.
    """
    from openinterpretability.planning.explanation_targets import CoverageMeter, ShareMeter

    result, model = found.result, ask.model
    carrying = {(g.kind, g.name) for g in result.groups}  # the groups that carry the answer
    groups = [g for g in found.groups if (g.kind, g.name) in carrying]
    runner, means = measure
    if runner is None:
        return ShareMeter(model, result.order, groups, wiki_dir)
    return CoverageMeter(runner, means, ask.prompt, result.token_id, ask.position, model,
                         result.order, groups, wiki_dir)  # fmt: skip


def _check_run_options(local: bool, sessions, judge: str, batch) -> None:
    """Refuse incompatible ``--local``, ``--batch``, ``--judge-model`` and session combinations.

    Args:
        local: ``--local``, which opens no PR.
        sessions: Claude Code session runner, or None for LiteLLM.
        judge: Optional ``--judge-model`` override.
        batch: Optional :class:`~openinterpretability.loops.loop_batch.Batch`.

    Raises:
        click.UsageError: The chosen options cannot run together.
    """
    if local and batch is not None:
        raise click.UsageError("--local and --batch can't go together: --local opens no PR.")
    if sessions is not None and batch is not None:
        raise click.UsageError("--batch needs a LiteLLM model or a --provider: Claude Code "
                               "sessions land one PR each.")  # fmt: skip
    if sessions is not None and judge:
        raise click.UsageError("--judge-model needs a LiteLLM model or a --provider: Claude Code "
                               "sessions use subagent judges.")  # fmt: skip


def _agents(agents: tuple[str, str, str], local: bool):
    """The proposer, the reviewer and the sessions that run the draws (#5831).

    With a LiteLLM model or a provider, the loop calls them, and there are no sessions.
    With none, and ``claude`` on ``PATH``, a headless Claude Code session runs each draw,
    and its subagents propose and review. Otherwise the reason is a usage error.

    Args:
        agents: ``--proposer``, ``--reviewer`` and ``--provider``.
        local: ``--local``, which runs no session: it calls no GitHub at all.

    Returns:
        ``(proposer, reviewer, sessions)``; ``sessions`` is None for LiteLLM.

    Raises:
        click.UsageError: No backend can run the experiments.
    """
    from openinterpretability.cli.runs.cli_loop import _models, loop_worktree
    from openinterpretability.explain.running.explain_backend import SESSIONS, backend
    from openinterpretability.loops.loop_sessions import SUBAGENTS, Session, SessionRun

    chosen = backend(*agents)
    if chosen.kind is None:
        raise click.UsageError(chosen.why)
    if chosen.kind != SESSIONS:
        return (*_models(*agents), None)
    if local:
        raise click.UsageError("--local needs a LiteLLM model or a --provider: Claude Code "
                               "sessions land through PRs.")  # fmt: skip
    click.echo(f"The run's experiments: {chosen.why}.")
    logs = loop_worktree()[0] / "logs" / "explain"
    return SUBAGENTS, SUBAGENTS, SessionRun(Session(), logs)


def _ran(loop, before: float, code: int, local: bool = False):
    """Return the run's summary for the record (#4474).

    The caller sets ``share_after`` once it measures the registry again. A local run lists
    its experiments under ``local`` (#5827) and keeps its checkout unchanged.

    Args:
        loop: Finished loop object, or None if the loop failed early.
        before: Explained share at the start of the run.
        code: Exit code from ``run_loop``.
        local: ``--local`` flag that keeps the checkout without resetting.
    """
    from openinterpretability.core.records.explanation_records import ExplainRun
    from openinterpretability.loops.experiment_loop import reset

    if loop is not None and not local:
        reset()  # the loop's worktree, at origin/main: the merged records are there
    results = loop.results if loop is not None else []
    stopped = (loop.finished if loop is not None else None) or (
        f"the loop stopped with exit code {code}: failures or a rate limit" if code else "done"
    )
    return ExplainRun(
        share_before=before, share_after=before, stopped=stopped,
        landed=[f"{r.slug} {r.verdict} {r.url}" for r in results if r.merged],
        left_open=[r.url for r in results if r.url and not r.merged],
        pending=[f"{r.slug} {r.verdict} {r.url}" for r in results if r.url and not r.merged],
        local=[f"{r.slug} {r.verdict} {r.record}" for r in results if r.record],
    )  # fmt: skip


def _reachable(reach: dict, planned, circuits: list[str]) -> float:
    """The coverage the run aims at, said with what blocks the rest (#4473, #4476).

    ``reach`` is :func:`~openinterpretability.explain.explain_coverage.coverage_plan`'s estimate.
    The run reaches at most the coverage with every planned unit kept. Blocked units can't
    rise.

    Args:
        reach: Coverage estimate from
            :func:`~openinterpretability.explain.explain_coverage.coverage_plan`.
        planned: Experiment plan with the blocked attribution share.
        circuits: Planned circuits that can't run, because no text ends at the position.
    """
    click.echo(f"Coverage now: {reach['now']:.1%}. With every planned unit explained: "
               f"{reach['reach']:.1%}. Blocked: {planned.blocked:.1%} of the attribution "
               f"(stopped units, or no follow-up).")  # fmt: skip
    for name in circuits:
        click.echo(f"Not run: circuit {name}. No prompt text ends at the explained position.")
    if reach["experiments"] is not None:
        return reach["target"]
    click.echo(f"The target {reach['target']:.0%} is out of reach, so the run stops at "
               f"{reach['reach']:.1%}, the most it can explain.")  # fmt: skip
    return reach["reach"]
