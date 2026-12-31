"""Attribute one answer of a model to its labelled neuron poles and attention heads.

The command is ``open-interpretability explain``.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import click
from labinacan.progress import Stages

from openinterpretability import runner_cache
from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options
from openinterpretability.cli.runs.cli_explain_helpers import (
    _answer,
    _ask_to_spend,
    _default_corpus,
    _explained_units,  # noqa: F401  (re-exported)
    _keep,
    _narrate,
    _quiet,
    _record,
    answer_group,
    answer_steps,
)
from openinterpretability.cli.runs.cli_patch import patch_options, patch_target
from openinterpretability.crossmodel.hubs import mark_hubs
from openinterpretability.explain import explain_plan
from openinterpretability.explain.explain_output import (
    _as_json,
    _print_coverage,
    _print_narrative,
    _print_plan,
    reached,
)
from openinterpretability.explain.explain_print import print_result
from openinterpretability.explain.explain_stopped import lines as stopped_lines
from openinterpretability.explain.running import explain_slots
from openinterpretability.explain.running.explain_backend import narrator
from openinterpretability.explain.running.explain_reuse import look_first
from openinterpretability.explain.running.explain_run import run_plan
from openinterpretability.patches.session import patched


@cli.command(name="explain")
@click.argument("prompt")
@click.option("--model", "model_name", default="Qwen/Qwen2.5-0.5B", show_default=True)
@click.option("--token", help="The answer token to explain. Default: the model's top token.")
@click.option(
    "--answer", "answer", default=None,
    help="A multi-token answer: one explanation per answer token, each with the earlier "
    "answer tokens in the prompt, linked as one group. Not with --token or --position (#4597).",
)  # fmt: skip
@click.option("--position", default=-1, show_default=True, help="The position to explain.")
@click.option("--top", default=20, show_default=True, help="Units to list.")
@click.option(
    "--edges", default=8, show_default=True, help="Top units whose incoming paths are traced."
)
@click.option(
    "--corpus", default=None, type=click.Path(path_type=Path),
    help="The corpus of each unit's mean. Default: the registry's pile-10k corpus "
    "(explain_corpus.EXPLAIN_CORPUS), ./corpus.jsonl if it holds it, else built once into "
    "the cache (#5829).",
)  # fmt: skip
@click.option(
    "--mean-tokens",
    default=20_000,
    show_default=True,
    help="Tokens of the corpus for each neuron's mean, the attribution's baseline (cached).",
)
@click.option(
    "--target", default=None, type=click.FloatRange(0, 1),
    help="The causal coverage to aim at: the share of the answer's log-probability that the "
    "explained units bring back, the rest mean-ablated (#4476). Default: 1.",
)  # fmt: skip
@click.option(
    "--experiments", "show", default=10, show_default=True, help="Planned experiments to list."
)
@click.option(
    "--level", type=click.Choice(["mechanism", "long", "paragraph"]), default="mechanism",
    show_default=True, help="mechanism: the evidence. long and paragraph: an LLM narrates it.",
)  # fmt: skip
@click.option("--narrator-model", default=None, help="The narrator's model (agents' default).")
@click.option(
    "--run", "run", default=None, type=click.IntRange(0), is_flag=False, flag_value=0,
    help="Run the planned unit, superposition and circuit experiments through the experiment "
    "loop, by coverage gain, until the explained share reaches --target or no work is left "
    "(#4473). --run N stops after N experiments too. Without it, only list them.",
)  # fmt: skip
@click.option("--proposer", default="", help="--run: the LiteLLM proposer model.")
@click.option("--reviewer", default="", help="--run: the LiteLLM reviewer model.")
@click.option("--provider", default="", help="--run: a provider profile (docs/providers.md).")
@click.option(
    "--max-attempts", default=5, show_default=True, type=click.IntRange(1),
    help="--run: runs per unit before giving up on it.",
)  # fmt: skip
@click.option(
    "--parallel", default=1, show_default=True, type=click.IntRange(1), is_flag=False,
    flag_value=explain_slots.DEFAULT_PARALLEL,
    help="--run: experiments at once (bare --parallel: "
    f"{explain_slots.DEFAULT_PARALLEL}); --run N counts across all slots (#6060, #7389, #9224).",
)  # fmt: skip
@click.option(
    "--worktree", default=None, type=click.Path(path_type=Path),
    help="--run: the worktree that the experiments run in. Default: ../<repo>-loop. Give "
    "another one when a loop already runs there (#14996). Not with --parallel.",
)  # fmt: skip
@click.option(
    "--record", "write_record", is_flag=True,
    help="Write the explanation to wiki/explanations/, for its page on the site (#3744).",
)  # fmt: skip
@click.option(
    "--local", is_flag=True,
    help="--run, --complete: run in this checkout with no PR and no GitHub call. The records "
    "stay in --wiki-dir, and the record is written there too. Share them later in one PR with "
    "`open-interpretability explain-share` (#5827).",
)  # fmt: skip
@click.option(
    "--land/--no-land", "land", default=True, show_default=True,
    help="--record: land the record as its own PR, which auto-merge.yml merges on green "
    "(#4475, #5826). --no-land writes it to --wiki-dir only.",
)  # fmt: skip
@click.option(
    "--complete", is_flag=True,
    help="From the prompt to a published explanation in one command (#4476): --run to "
    "--target, --level long and --record, landed as a PR.",
)  # fmt: skip
@click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")
@click.option(
    "-y", "--yes", is_flag=True,
    help="Don't ask before calling LLMs (--run, --complete, a narrated --level). With no "
    "terminal to ask on, it is needed (#5830).",
)  # fmt: skip
@click.option(
    "--quiet", is_flag=True,
    help="No stage lines or progress bars (#5830). --json implies it. Warnings still print.",
)  # fmt: skip
@patch_options
@wiki_dir_option()
@with_model_options
def explain_command(  # long-function: one argument per option, then one line per step
    prompt, model_name, token, answer, position, top, edges, corpus, mean_tokens, target, show,
    level, narrator_model, run, proposer, reviewer, provider, max_attempts, parallel, write_record,
    local, land, complete, as_json, yes, quiet, patch_ref, evidence_out,
    wiki_dir, device, dtype, worktree=None,
):  # fmt: skip
    """Explain the model's answer to PROMPT as fully as the registry allows.

    It attributes the answer's logit to every MLP neuron pole and attention head, against
    each unit's mean on the corpus. It labels the top units from the registry. It reports
    the share of the attribution that VERIFIED units hold, and checks it by mean-ablating
    them. It lists the superpositions and circuits that carry the most attribution, and
    traces the paths between the top units. Then it lists the experiments that would
    explain the rest: for each pole, head, superposition and circuit that isn't VERIFIED.

    With ``--patch``, it explains the patched model's answer as a fix's evidence, written to
    ``--evidence-out``. Nothing goes to the registry, so ``--run``, ``--record`` and
    ``--complete`` are refused (#5229).

    \f
    Args:
        prompt: Input prompt whose model answer to explain.
        model_name: Hugging Face model repository name.
        token: Target answer token text or id, or ``None`` for the model's top token.
        answer: A multi-token answer to explain one token at a time, or ``None``.
        position: Token position in ``prompt`` to explain.
        top: Number of top attributed units to list.
        edges: Number of top units whose incoming paths to trace.
        corpus: Path to the corpus used to measure unit mean baselines.
        mean_tokens: Number of corpus tokens used to compute unit means.
        target: Target causal coverage share in ``[0, 1]``, or ``None`` for default.
        show: Maximum number of planned experiments to list.
        level: Output detail level (``mechanism``, ``long``, or ``paragraph``).
        narrator_model: Model string for the narrator agent.
        run: Maximum experiments to run, ``0`` for uncapped, or ``None`` to plan only.
        proposer: LiteLLM proposer model for ``--run``.
        reviewer: LiteLLM reviewer model for ``--run``.
        provider: Provider profile name for ``--run``.
        max_attempts: Maximum experiment attempts per unit under ``--run``.
        parallel: Number of parallel worker slots for ``--run``.
        worktree: The worktree for ``--run``, or None for the loop's default (#14996).
        write_record: Write the explanation record to ``wiki/explanations/``.
        local: Keep ``--run`` and record outputs local without opening PRs.
        land: Land the written explanation record as its own PR.
        complete: Run to target, narrate at ``long`` level, and land the record.
        as_json: Print the explanation output as JSON.
        yes: Skip interactive confirmation before calling LLMs.
        quiet: Suppress stage lines and progress bars.
        patch_ref: Optional patch reference whose fixed model answer to explain.
        evidence_out: Output JSON path when explaining a patched model.
        wiki_dir: Registry root directory.
        device: Torch device for loading and running the model.
        dtype: Torch dtype name for model weights.

    Raises:
        click.UsageError: ``patch_ref`` comes with an option that writes to the registry.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["The sky is", "--model", "gpt2", "--parallel", "2"]
        >>> CliRunner().invoke(explain_command, args).output.splitlines()[-1]
        'Error: --parallel takes --run alone: no --complete, --record, --local or --patch'
    """
    if answer is not None:
        _explain_steps(answer, locals())
        return
    if parallel > 1 and worktree is not None:  # each slot has its own worktree (#9224)
        raise click.UsageError("--worktree can't go with --parallel")
    if parallel > 1:  # each slot runs this command again, with --parallel left out (#6060, #7389)
        explain_slots.start(parallel, run, complete or write_record or local or patch_ref)
    fix = patch_target(patch_ref, evidence_out, wiki_dir, model_name)
    if fix is not None and (complete or write_record or run is not None):
        raise click.UsageError("--patch writes evidence only: drop --run, --record and --complete")
    # _explain loads the model again. With a patch, the cache gives it the patched model (#13533).
    with runner_cache.kept() if fix else contextlib.nullcontext():
        runner = _load_runner(model_name, device, dtype) if fix else None
        with patched(runner.model if runner else None, fix), _quiet(quiet or as_json):
            _explain(
                prompt, model_name, token, position, top, edges, corpus, mean_tokens, target,
                show, level, narrator_model, run, proposer, reviewer, provider, max_attempts,
                write_record, land and not local, complete, as_json or fix is not None,
                wiki_dir, device, dtype, fix, evidence_out, local, yes, worktree,
            )  # fmt: skip


def _explain(  # long-function: the body of explain_command, one line per step
    prompt, model_name, token, position, top, edges, corpus, mean_tokens, target, show, level,
    narrator_model, run, proposer, reviewer, provider, max_attempts, write_record, land, complete,
    as_json, wiki_dir, device, dtype, fix=None, evidence_out=None, local=False, yes=True,
    worktree=None,
):  # fmt: skip
    """Run ``explain`` once, on the model as it stands (patched or not).

    Args:
        prompt: Input prompt whose model answer to explain.
        model_name: Hugging Face model repository name.
        token: Target answer token text, or ``None`` for the model's top token.
        position: Token position in ``prompt`` to explain.
        top: Number of top attributed units to list.
        edges: Number of top units whose incoming paths to trace.
        corpus: Path to the corpus used to measure unit mean baselines.
        mean_tokens: Number of corpus tokens used to compute unit means.
        target: Target causal coverage share in ``[0, 1]``, or ``None`` for default.
        show: Maximum number of planned experiments to list.
        level: Output detail level (``mechanism``, ``long``, or ``paragraph``).
        narrator_model: Model string for the narrator agent.
        run: Maximum experiments to run, ``0`` for uncapped, or ``None`` to plan only.
        proposer: LiteLLM proposer model for ``--run``.
        reviewer: LiteLLM reviewer model for ``--run``.
        provider: Provider profile name for ``--run``.
        max_attempts: Maximum experiment attempts per unit under ``--run``.
        write_record: Write the explanation record to ``wiki/explanations/``.
        land: Land the written explanation record as its own PR.
        complete: Run to target, narrate at ``long`` level, and land the record.
        as_json: Print the explanation output as JSON.
        wiki_dir: Registry root directory.
        device: Torch device for loading and running the model.
        dtype: Torch dtype name for model weights.
        fix: Optional patch object applied to the model, or ``None``.
        evidence_out: Output JSON path when explaining a patched model.
        local: Keep ``--run`` and record outputs local without opening PRs.
        yes: Skip interactive confirmation before calling LLMs.
        worktree: The worktree for ``--run``, or None for the loop's default (#14996).
    """
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    if complete:  # run to the target, narrate in full, and land the record (#4476)
        run, level, write_record, land = 0 if run is None else run, "long", True, not local
    reuse = look_first(Path(wiki_dir), model_name, prompt, position, target, level,
                       write_record or run is not None)  # fmt: skip
    if reuse.action == "done" and fix is None:
        return
    if reuse.action == "level":
        run = None  # an earlier explanation already reaches the target: only narrate (#4503)
    runner = _load_runner(model_name, device, dtype)
    stages = Stages(7 + 2 * (run is not None) + (level != "mechanism") + bool(write_record))
    stages.next("Reading the corpus")
    texts, _, corpus_sha, corpus_source = read_corpus(corpus or _default_corpus())
    stages.next("Measuring each unit's mean on the corpus, the attribution's baseline")
    means = unit_means(runner, model_name + (fix.key if fix else ""), texts, mean_tokens)
    ask = Ask(model_name, prompt, _answer(runner, token), position, top, edges, target, show)
    found = _analyse(runner, means, ask, Path(wiki_dir), stages)
    if run is not None or level != "mechanism":  # an LLM is about to be called (#5830)
        _ask_to_spend(found, run, max_attempts, level, Path(wiki_dir), model_name, yes)
    home = Path(wiki_dir).resolve()  # the record goes here, though --run moves to its worktree
    ran, code = None, 0
    if run is not None:  # run, then explain the answer as the registry stands after it (#4474)
        agents = (proposer, reviewer, provider)
        stages.next("Running the plan's experiments")
        ran, code, pending = run_plan(found, ask, agents, max_attempts, run, Path(wiki_dir),
                                      measure=(runner, means), local=local,
                                      worktree=worktree)  # fmt: skip
        stages.next("Explaining the answer again, as the registry stands after the run")
        with pending.applied():  # its open PRs' records count, marked pending (#5826)
            found = _analyse(runner, means, ask, Path(wiki_dir))
        ran = ran.model_copy(update={"share_after": found.coverage.get("coverage") or 0.0})
    result, planned, coverage = found.result, found.planned, found.coverage
    told = {}
    if level != "mechanism":
        stages.next("Narrating the explanation")
        narrator_model = narrator(narrator_model, lambda line: click.echo(line, err=True))
        told = _narrate(result, coverage, planned, narrator_model, found.answer)
    if as_json:
        out = _as_json(result, planned, show) | {
            "coverage": coverage,
            "coverage_plan": found.reach,
            "answer_experiment": found.answer,
            "stopped": [{k: v for k, v in r.items() if k != "unit"} for r in found.stopped],
        }
        text = json.dumps(out | told | {"run": ran and ran.model_dump()}, indent=1, default=str)
        click.echo(text)
        if evidence_out is not None:  # a fix's evidence (#5229)
            Path(evidence_out).parent.mkdir(parents=True, exist_ok=True)
            Path(evidence_out).write_text(text + "\n", encoding="utf-8")
    elif level != "paragraph":
        print_result(result)
        _print_coverage(coverage)
        _print_plan(planned, show, found.reach)
        click.echo("\n".join(stopped_lines(found.stopped, ask.model)))
        click.echo("\n".join(explain_plan.answer_lines(found.answer)))
    if not as_json:
        _print_narrative(told, level)
    if write_record:
        from openinterpretability.explain.explain_figure_data import figure_data

        stages.next("Writing the record")
        from openinterpretability.reproduction.reproduce_explanation import inputs_of

        figures = figure_data(runner, means, result, coverage, planned, found.groups)
        record = _record(model_name, result, coverage, planned, told, ran, figures,
                         found.reach["target"])  # fmt: skip
        inputs = inputs_of(runner, ask, result, planned, (corpus_sha, corpus_source), mean_tokens)
        record = record.model_copy(update=reuse.fields | {"inputs": inputs})
        _keep(record, home, land)
    if not as_json:
        click.echo(reached(result.verified_share, found.reach["target"], coverage, ran))
    if code:
        raise SystemExit(code)


def _explain_steps(answer: str, args: dict) -> None:
    """Explain a multi-token answer: one ordinary explanation per answer token (#4597).

    Args:
        answer: The answer text.
        args: The arguments of ``explain_command``, which each step calls again with its
            own prompt, token and group.
    """
    from openinterpretability.core.records.explanation_records import AnswerGroup

    if args["token"] is not None or args["position"] != -1:
        raise click.UsageError("--answer can't go with --token or --position")
    if args["patch_ref"]:
        raise click.UsageError("--answer can't go with --patch")
    prompt = args["prompt"]
    ctx = click.get_current_context()
    with runner_cache.kept():  # the steps load the model once
        runner = _load_runner(args["model_name"], args["device"], args["dtype"])
        steps = answer_steps(runner.tokenizer, prompt, answer)
        for k, (step_prompt, token_id) in enumerate(steps, 1):
            if not (args["as_json"] or args["quiet"]):
                click.echo(f"Step {k} of {len(steps)}: explaining token {token_id}", err=True)
            group = AnswerGroup(prompt=prompt, answer=answer, step=k, steps=len(steps))
            step = args | {"prompt": step_prompt, "token": token_id, "answer": None}
            marker = answer_group.set(group)  # the step's record names it
            try:
                ctx.invoke(explain_command, **step)
            finally:
                answer_group.reset(marker)


@dataclass(frozen=True)
class Ask:
    """What to explain: the model, the prompt and its answer, and how much to show."""

    model: str
    prompt: str
    token: int | None  # the answer's token id, or None for the model's top token
    position: int
    top: int
    edges: int
    target: float | None
    show: int


def _analyse(  # long-function: one line per step of the analysis
    runner, means, ask: Ask, wiki_dir: Path, stages=None,
) -> SimpleNamespace:  # fmt: skip
    """Attribute, label, mark hubs, measure the coverage and plan, from the registry now.

    ``explain --run`` calls it twice: to plan the run, and after it (#4474). ``stages``
    (:class:`~labinacan.progress.Stages`) reports each stage. The second call passes none.

    Args:
        runner: Loaded model runner used for attribution and coverage checks.
        means: Precomputed corpus mean activations per unit.
        ask: ``Ask`` specification of the prompt, token, position, and display limits.
        wiki_dir: Registry root directory for labels, states, and blocked units.
        stages: Optional ``Stages`` progress tracker, or ``None`` on the post-run pass.
    """
    say = stages.next if stages is not None else (lambda _: None)
    from openinterpretability.answers.answer_review import dependence as measure_dependence
    from openinterpretability.explain import explain, explain_groups, registry_labels
    from openinterpretability.explain.explain_coverage import (
        POOL,
        add_gains,
        coverage_plan,
        prompt_coverage,
    )
    from openinterpretability.explain.explain_stopped import rank as rank_stopped
    from openinterpretability.planning.planner import configured_windows, load_states

    model = ask.model
    say("Attributing the answer to every unit, labelling and checking them")
    states = load_states(wiki_dir, model=model)  # read once: labels and the plan both use it
    labels = registry_labels(wiki_dir, model, states)
    groups = explain_groups.superpositions(model) + explain_groups.circuits(model)
    result = explain(
        runner, model, ask.prompt, means, labels, token=ask.token, position=ask.position,
        top=ask.top, edges=ask.edges, groups=groups,
        group_labels=explain_groups.circuit_labels(wiki_dir, model),
    )  # fmt: skip
    mark_hubs(result, model, states)  # a top unit that is a hub's center, and its facts
    planned = explain_plan.plan(  # every unit experiment: the coverage target picks how many
        result, states, model, target=explain_plan.TARGET,
        window=configured_windows().get(model), groups=groups,
    )  # fmt: skip
    args = (runner, ask.prompt, means, result.token_id, ask.position, result.order)
    say("Measuring the prompt coverage, against random units")
    coverage = prompt_coverage(*args)
    say("Ranking the planned experiments by the coverage each gains")
    add_gains(*args, planned, pool=max(POOL, ask.show))  # rank the experiments by coverage gained
    stopped = rank_stopped(*args, planned, wiki_dir, model)  # the blocked units, by gain (#4951)
    target = explain_plan.TARGET if ask.target is None else ask.target
    say("Planning the fewest experiments that reach the target")
    reach = coverage_plan(*args, planned, target)  # the target is causal coverage (#4476)
    dependence = None
    if coverage.get("minimal_units"):  # does the all-unit cut give the gates a baseline (#5967)
        say("Checking that ablating every unit cuts the answer more than random sets do")
        dependence = measure_dependence(
            runner, means, ask.prompt, result.token_id, ask.position, coverage
        )
    else:  # the stage is counted either way, so the count is right (#8340)
        say("Skipping the check that ablating every unit cuts the answer: no minimal set")
    answer = explain_plan.answer_step(
        wiki_dir, model, ask.prompt, ask.position, result.token, coverage, dependence
    )  # how the units make the answer (#4778)
    return SimpleNamespace(result=result, planned=planned, coverage=coverage, groups=groups,
                           reach=reach, answer=answer, stopped=stopped)  # fmt: skip


@cli.command(name="explain-share")
@click.argument("record_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def _explain_share(record_file):
    """Share an `explain --local` run: one PR with RECORD_FILE and its local experiments.

    It opens the PR ready, and leaves it for auto-merge.yml or a maintainer. It never waits
    for CI. See docs/experiments.md and #5827.

    \f
    Args:
        record_file: The explanation record that `explain --local` wrote.
    """
    from openinterpretability.explain.running.explain_share import share

    try:
        url, merged = share(record_file.resolve())
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Shared: {url} ({'merged' if merged else 'open'})")
