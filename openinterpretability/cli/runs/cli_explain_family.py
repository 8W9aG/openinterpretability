"""``open-interpretability explain-family``: explain a family of prompts with one joint run (#7819).

The plan and the run are :mod:`openinterpretability.explain.explain_family`'s. Each prompt's
analysis, record and spend prompt are ``explain``'s own.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options
from openinterpretability.explain import explain_plan
from openinterpretability.explain.running import explain_slots


@cli.command(name="explain-family")
@click.option("--prompts", "prompts_file", required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="A text file with one prompt of the family on each line.")  # fmt: skip
@click.option("--model", "model_name", default="Qwen/Qwen2.5-0.5B", show_default=True)
@click.option("--position", default=-1, show_default=True, help="The position to explain.")
@click.option(
    "--target",
    default=None,
    type=click.FloatRange(0, 1),
    help="The causal coverage that each prompt must reach (#4476). Default: 1.",
)
@click.option(
    "--run", "run", default=None, type=click.IntRange(0), is_flag=False, flag_value=0,
    help="Run the joint plan's experiments through the experiment loop until every prompt "
    "reaches --target or no work is left. --run N stops after N experiments too. Without "
    "it, only report the joint plan.",
)  # fmt: skip
@click.option("--proposer", default="", help="--run: the LiteLLM proposer model.")
@click.option("--reviewer", default="", help="--run: the LiteLLM reviewer model.")
@click.option("--provider", default="", help="--run: a provider profile (docs/providers.md).")
@click.option(
    "--judge-model",
    default="",
    help="--run: optional judge model override (e.g., typesafe/jev-latest, #8212).",
)
@click.option(
    "--batch",
    "batch_size",
    default=0,
    type=click.IntRange(0),
    help="--run: land this many experiments in one PR (#8213). Default: 0, one PR each.",
)
@click.option(
    "--batch-minutes",
    default=0.0,
    type=click.FloatRange(0),
    help="--batch: also open the PR this many minutes after the batch's first run.",
)
@click.option("--max-attempts", default=5, show_default=True, type=click.IntRange(1),
              help="--run: runs per unit before giving up on it.")  # fmt: skip
@click.option(
    "--max-total-attempts",
    default=0,
    show_default=True,
    type=click.IntRange(0),
    help="--run: skip units with at least this many prior registry attempts (0: no cap, #7005).",
)
@click.option(
    "--rank",
    default="first",
    show_default=True,
    type=click.Choice(["first", "expected"]),
    help="--run: draw in plan order (first) or by gain x verify odds (expected, #7393).",
)
@click.option(
    "--parallel", default=1, show_default=True, type=click.IntRange(1), is_flag=False,
    flag_value=explain_slots.DEFAULT_PARALLEL,
    help="--run: experiments at once (bare --parallel: "
    f"{explain_slots.DEFAULT_PARALLEL}); --run N counts across all slots (#6060, #7389, #9224).",
)  # fmt: skip
@click.option(
    "--record", "write_record", is_flag=True,
    help="Write each prompt's own explanation record, as `explain --record` does "
    "(#5220 §9.6). Run it after --run's PRs have landed.",
)  # fmt: skip
@click.option(
    "--write-priorities", "priorities_issue", default=None, type=click.IntRange(1),
    metavar="ISSUE",
    help="Write the joint plan's poles and heads to priorities/, in the plan's order, for "
    "`next` to draw first (#8491). ISSUE is the issue that they serve. Not with --run.",
)  # fmt: skip
@click.option("--reserve", default=0, show_default=True, type=click.IntRange(0),
              help="--write-priorities: also write this many unfinished reserves after the "
              "plan's units, so loops keep drawing while the next plan runs (#12288).")  # fmt: skip
@click.option("--land/--no-land", "land", default=True, show_default=True,
              help="--record: land each record as its own PR (#4475).")  # fmt: skip
@click.option("--corpus", default=None, type=click.Path(path_type=Path),
              help="The corpus of each unit's mean. Default: explain's.")  # fmt: skip
@click.option("--mean-tokens", default=20_000, show_default=True,
              help="Tokens of the corpus for each unit's mean.")  # fmt: skip
@click.option("-y", "--yes", is_flag=True, help="Don't ask before the run calls LLMs (#5830).")
@wiki_dir_option()
@with_model_options
def explain_family_command(prompts_file, model_name, position, target, run, proposer, reviewer,
                           provider, judge_model, batch_size, batch_minutes, max_attempts,
                           max_total_attempts, rank, parallel, write_record, priorities_issue,
                           reserve, land, corpus, mean_tokens, yes, wiki_dir, device,
                           dtype):  # fmt: skip
    """Plan the experiments of every prompt in --prompts jointly, and run them with --run.

    A unit that helps several prompts counts for each of them, so the joint plan needs
    fewer experiments than one plan for each prompt (#7061). --record then writes each
    prompt's own explanation record.

    \f
    Args:
        prompts_file: ``--prompts``, one prompt on each line.
        model_name: ``--model``.
        position: ``--position``.
        target: ``--target``, or None for explain's default.
        run: ``--run``: None for no run, 0 for no cap, else the cap.
        proposer: ``--proposer``, the LiteLLM proposer model.
        reviewer: ``--reviewer``, the LiteLLM reviewer model.
        provider: ``--provider``, a provider profile.
        judge_model: ``--judge-model``, optional judge model override.
        batch_size: ``--batch``, experiments per batch PR (0 disables batching).
        batch_minutes: ``--batch-minutes``, max minutes before flushing a batch PR.
        max_attempts: ``--max-attempts``.
        max_total_attempts: ``--max-total-attempts``, cap on prior registry attempts (0: none).
        rank: ``--rank``, ``first`` or ``expected``.
        parallel: ``--parallel``.
        write_record: ``--record``.
        priorities_issue: ``--write-priorities``, or None.
        reserve: ``--reserve``.
        land: ``--land``.
        corpus: ``--corpus``, or None for explain's.
        mean_tokens: ``--mean-tokens``.
        yes: ``--yes``.
        wiki_dir: The registry.
        device: The device.
        dtype: The dtype.

    Raises:
        click.UsageError: The file holds no prompt, or the options can't go together.
    """
    try:
        prompts = _prompts(prompts_file)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    _check_steps(run, write_record, priorities_issue, reserve)
    if parallel > 1:  # each slot runs this command again, with --parallel left out (#6060, #7389)
        explain_slots.start(parallel, run, write_record)
    target = explain_plan.TARGET if target is None else target
    if write_record:
        _record_each(prompts, model_name, position, target, corpus, mean_tokens, land, wiki_dir,
                     device, dtype)  # fmt: skip
        return
    batch = None
    if batch_size:
        from openinterpretability.loops.loop_batch import Batch

        batch = Batch(batch_size, batch_minutes)
    _plan_and_run(
        prompts,
        model_name,
        position,
        target,
        run,
        (proposer, reviewer, provider),
        judge_model,
        batch,
        max_attempts,
        max_total_attempts,
        rank,
        corpus,
        mean_tokens,
        yes,
        Path(wiki_dir),
        device,
        dtype,
        priorities_issue,
        reserve,
    )


def _check_steps(run, write_record: bool, priorities_issue, reserve: int = 0) -> None:
    """Refuse options that belong to separate steps.

    Args:
        run: ``--run``: None for no run.
        write_record: ``--record``.
        priorities_issue: ``--write-priorities``, or None.
        reserve: ``--reserve``.

    Raises:
        click.UsageError: The options can't go together.

    >>> _check_steps(None, False, 7005)
    """
    if run is not None and write_record:
        raise click.UsageError("--run and --record are separate steps: run first, then "
                               "--record once the run's PRs have landed")  # fmt: skip
    if priorities_issue is not None and (run is not None or write_record):
        raise click.UsageError(
            "--write-priorities only writes the plan: not with --run or --record"
        )
    if reserve and priorities_issue is None:
        raise click.UsageError("--reserve needs --write-priorities")


def _prompts(path: Path) -> list[str]:
    """The family's prompts (:func:`~openinterpretability.explain.explain_family.read_prompts`).

    Args:
        path: ``--prompts``.

    Returns:
        The prompts.
    """
    from openinterpretability.explain.explain_family import read_prompts

    return read_prompts(path)


def _plan_and_run(
    prompts,
    model_name,
    position,
    target,
    run,
    agents,
    judge_model,
    batch,
    max_attempts,
    max_total_attempts,
    rank,
    corpus,  # fmt: skip
    mean_tokens,
    yes,
    wiki_dir: Path,
    device,
    dtype,
    priorities_issue: int | None,
    reserve: int,
) -> None:
    """Analyse each prompt, plan them jointly, and run the plan when ``run`` is given.

    Args:
        prompts: The family's prompts.
        model_name: ``--model``.
        position: ``--position``.
        target: The coverage that each prompt must reach.
        run: ``--run``: None for no run, 0 for no cap, else the cap.
        agents: ``(proposer, reviewer, provider)`` options.
        judge_model: Optional ``--judge-model`` override.
        batch: Optional :class:`~openinterpretability.loops.loop_batch.Batch` for ``--batch``.
        max_attempts: ``--max-attempts``.
        max_total_attempts: ``--max-total-attempts``, cap on prior registry attempts.
        rank: ``--rank``, ``first`` or ``expected``.
        corpus: ``--corpus``, or None for explain's.
        mean_tokens: ``--mean-tokens``.
        yes: ``--yes``.
        wiki_dir: The registry.
        device: The device.
        dtype: The dtype.
        priorities_issue: ``--write-priorities``: write the plan's units to priorities/ for
            this issue. None writes nothing.
        reserve: ``--reserve``: how many reserves to write after the plan's units.

    Raises:
        SystemExit: The run's loop ended with a failure code.
    """
    from labinacan.progress import Stages

    from openinterpretability.cli.runs.cli_explain import Ask, _default_corpus
    from openinterpretability.explain import unit_means
    from openinterpretability.explain.explain_family import analyse_family, prepare_family
    from openinterpretability.explain.running.explain_confirm import confirm, estimate, warning
    from openinterpretability.explain.running.explain_run import run_plan
    from openinterpretability.scans.evidence import read_corpus

    runner = _load_runner(model_name, device, dtype)
    stages = Stages(2 + len(prompts) + 1 + (run is not None))
    stages.next("Reading the corpus")
    texts = read_corpus(corpus or _default_corpus())[0]
    stages.next("Measuring each unit's mean on the corpus, the attribution's baseline")
    means = unit_means(runner, model_name, texts, mean_tokens)
    asks = [Ask(model_name, p, None, position, 20, 8, target, 10) for p in prompts]
    # Fast family analysis skips per-prompt passes that prepare_family discards (#7005).
    founds, scorers = analyse_family(runner, means, asks, wiki_dir, stages, (texts, mean_tokens))
    for ask, found in zip(asks, founds, strict=True):  # pragma: no mutate, equivalent: one per ask
        click.echo(f"{(found.coverage.get('coverage') or 0.0):.1%}  {ask.prompt}")
    stages.next("Planning the family's experiments jointly")
    plan = prepare_family(founds, asks, (runner, means), wiki_dir, target, scorers=scorers,
                          reserves=bool(reserve))  # fmt: skip
    if run is None:
        click.echo("\n".join(f"  {t.label}  ({t.gain or 0.0:+.3f})" for t in plan.chosen[:20]))
        if priorities_issue is not None:
            _write_priorities(plan.chosen, model_name, priorities_issue, len(prompts), wiki_dir,
                              reserve)  # fmt: skip
        return
    experiments = min(len(plan.chosen), run) if run else len(plan.chosen)
    confirm(warning(experiments, max_attempts, False, estimate(wiki_dir, model_name)), yes)
    stages.next("Running the joint plan's experiments")
    ran, code, _ = run_plan(founds[0], asks[0], agents, max_attempts, run, wiki_dir,
                            measure=(runner, means), prepared=plan,
                            judge=judge_model, batch=batch, rank=rank,
                            max_total_attempts=max_total_attempts)  # fmt: skip
    click.echo(f"The run stopped: {ran.stopped}")
    if code:
        raise SystemExit(code)


def _write_priorities(chosen, model: str, issue: int, prompts: int, wiki_dir: Path,
                      reserve: int = 0) -> None:  # fmt: skip
    """Write the plan's poles and heads to the priority list next to ``wiki_dir`` (#8491).

    With ``reserve``, the first unfinished reserves follow the plan's units (#12288).

    Args:
        chosen: The joint plan's experiments, in its order.
        model: The model.
        issue: The issue that the units serve.
        prompts: How many prompts the plan covers, for each unit's note.
        wiki_dir: The registry.
        reserve: How many reserves to write after the plan's units.
    """
    from openinterpretability.planning import priorities

    note = f"explain-family joint plan of {prompts} prompts"
    done: set[str] = set()
    if reserve:
        from openinterpretability.planning.planner import load_states, stopped

        states, stops = load_states(wiki_dir), {s.slug for s in stopped(wiki_dir)}
        done = {t.slug for t in chosen if priorities.finished(t.slug, states, stops)}
    units = priorities.from_plan(chosen, model, issue, note, reserve, done)
    root = Path(wiki_dir).parent / priorities.PRIORITIES_DIR
    priorities.write(root, units)
    click.echo(f"Wrote {len(units)} units to {root}/, ranks {priorities.RANK_STEP} and up.")


def _record_each(
    prompts,
    model_name,
    position,
    target,
    corpus,
    mean_tokens,
    land,  # fmt: skip
    wiki_dir,
    device,
    dtype,
) -> None:
    """Write each prompt's own explanation record, through ``explain --record``.

    Args:
        prompts: The family's prompts.
        model_name: ``--model``.
        position: ``--position``.
        target: The coverage that each prompt must reach.
        corpus: ``--corpus``, or None for explain's.
        mean_tokens: ``--mean-tokens``.
        land: ``--land``.
        wiki_dir: The registry.
        device: The device.
        dtype: The dtype.
    """
    from openinterpretability.cli.runs.cli_explain import _explain

    for k, prompt in enumerate(prompts, start=1):
        click.echo(f"Recording prompt {k} of {len(prompts)}: {prompt}")
        _explain(prompt, model_name, None, position, 20, 8, corpus, mean_tokens, target, 10,
                 "mechanism", None, None, "", "", "", 5, True, land, False, True, wiki_dir,
                 device, dtype)  # fmt: skip
