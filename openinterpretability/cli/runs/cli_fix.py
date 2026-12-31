"""``open-interpretability fix``: plan a fix across many techniques (#13180, #5220).

``fix plan`` runs the ladder of fix techniques on one failure family
(``openinterpretability/fix/plan.py``). At its end, it writes a draft fix record, as
``fix record`` does (``openinterpretability/fix/record.py``, #13182). ``fix answers`` adds
each train prompt's answers before and after the fix to an older record (#13533).
``fix explain`` adds the patched model's explanation of a sample of the train prompts.
``fix frontier`` reads the rows of a fix plan, one row for each setting and fold. It finds
the generality–interference frontier, its knee and the chosen fix
(``openinterpretability/fix/frontier.py``).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import click

from openinterpretability.capability.definitions import BENCHMARKS
from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options
from openinterpretability.fix.frontier import FLOOR, choose, read_rows
from openinterpretability.fix.leakage import guard_benchmark
from openinterpretability.fix.stack import MAX_ARMS


@cli.group(name="fix")
def fix_group() -> None:
    """Plan a fix of a failure family across many techniques."""


@fix_group.command(name="frontier")
@click.argument("plan", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path),
              help="Write the summary JSON to this file.")  # fmt: skip
@click.option("--floor", default=FLOOR, show_default=True,
              help="The least generality of the chosen fix.")  # fmt: skip
def frontier_command(plan: Path, out: Path | None, floor: float) -> None:
    """Print each setting of PLAN, with its frontier, knee and choice marks.

    PLAN is a JSONL file. Each row is one fit, with ``setting``, ``generality``,
    ``interference`` and, for a control, ``control: true``.

    Args:
        plan: The plan file.
        out: Where the summary JSON goes, if given.
        floor: The least generality of the chosen fix.

    Raises:
        click.ClickException: PLAN has no row with a setting.
    """
    rows = read_rows(plan)
    if not rows:
        raise click.ClickException(f"{plan} has no row with a setting")
    summary = choose(rows, floor)
    echo_summary(summary)
    if out:
        out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def echo_summary(summary: dict) -> None:
    """Print each setting of a plan summary, the most general first, with its mark.

    Args:
        summary: The summary that :func:`~openinterpretability.fix.frontier.choose` gives.

    Examples:
        >>> pts = [{"name": n, "generality": g, "interference": i, "control": False}
        ...        for n, g, i in [("a", 0.4, 0.0), ("b", 0.9, 0.1)]]
        >>> echo_summary({"points": pts, "frontier": ["a", "b"], "knee": "a", "floor": 0.8,
        ...               "chosen": "b"})
        b                            generality 0.900  interference 0.1000  CHOSEN
        a                            generality 0.400  interference 0.0000  knee
        knee: a
        chosen: b (floor 0.8)
    """
    front = set(summary["frontier"])
    for p in sorted(summary["points"], key=lambda p: -p["generality"]):
        name = p["name"]
        marks = [("CHOSEN", name == summary["chosen"]), ("knee", name == summary["knee"]),
                 ("frontier", name in front), ("control", p["control"])]  # fmt: skip
        mark = next((m for m, on in marks if on), "")
        click.echo(f"{name:<28} generality {p['generality']:.3f}  "
                   f"interference {p['interference']:.4f}  {mark}".rstrip())  # fmt: skip
    click.echo(f"knee: {summary['knee']}")
    click.echo(f"chosen: {summary['chosen']} (floor {summary['floor']})")


@fix_group.command(name="plan")
@click.option("--family", default=Path("docs/analyses/copy-family.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option(
    "--wordings",
    default=Path("docs/analyses/copy-family-wordings.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--corpus", default=Path("corpus.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option(
    "--tokens",
    default=20_000,
    show_default=True,
    help="Corpus tokens of the text change and of F's second moment.",
)
@click.option("--steps", default=200, show_default=True, help="Steps of each trained fit.")
@click.option("--ranks", default="1,4", show_default=True)
@click.option("--rungs", default=None, help="Only these rungs, such as 'B,mlp-early'.")
@click.option(
    "--replicates",
    default=3,
    show_default=True,
    help="Training replicates of each trained fit. Each moves its random streams.",
)
@click.option(
    "--report/--no-report",
    default=True,
    show_default=True,
    help="Run the interference report (#5230) on the chosen fix's fold-0 draft.",
)
@click.option("--floor", default=FLOOR, show_default=True,
              help="The least generality of the chosen fix.")  # fmt: skip
@click.option(
    "--stack/--no-stack",
    default=True,
    show_default=True,
    help="After the ladder, stack later arms on the knee's leftovers (#5220).",
)
@click.option("--max-arms", default=MAX_ARMS, show_default=True,
              help="The most arms in one stack.")  # fmt: skip
@click.option(
    "--record/--no-record",
    default=True,
    show_default=True,
    help="Seal the chosen patch and write a draft fix record in the registry (#13182).",
)
@click.option(
    "--benchmark",
    "benchmark_name",
    default=None,
    type=click.Choice(sorted(BENCHMARKS)),
    help="The capability benchmark that the fix targets (#15498). The plan stops when a "
    "prompt of the family file comes from the benchmark. The benchmark is for evaluation only.",
)
@wiki_dir_option()
def plan_command(  # long-function: a click command; one linear run, one call a step
        family, wordings, out, model_name, device, corpus, tokens, steps, ranks, rungs,
                 replicates, report, floor, stack, max_arms, record, benchmark_name,
                 wiki_dir) -> None:  # pragma: no cover  # fmt: skip
    """Fit the ladder of fix techniques on a family, and choose a fix on the frontier.

    Each fit is one line of ``OUT/fits.jsonl``, and a second run continues from that file.
    With ``--stack``, a greedy search then puts later arms on top of the knee
    (``fix/stack.py``). The fits are deterministic. The command turns on PyTorch's
    deterministic algorithms.
    Without them, the same fit on CUDA gives a different result in each run.
    The plan's points go to ``OUT/plan.jsonl``. The frontier, the knee and the chosen fix go
    to ``OUT/summary.json``.

    Args:
        family: The family file, with its train and retain splits.
        wordings: The wordings file, with the ``original`` wording.
        out: The plan's folder.
        model_name: The base model.
        device: The model's device.
        corpus: The corpus of the text change, of the gentle term and of F.
        tokens: Corpus tokens of the text change and of F.
        steps: Steps of each trained fit.
        ranks: The ranks, comma-separated.
        rungs: Only these rungs, comma-separated, or None for all.
        replicates: Training replicates of each trained fit.
        report: Run the interference report on the chosen fix.
        floor: The least generality of the chosen fix.
        stack: Stack later arms on the knee's leftovers after the ladder.
        max_arms: The most arms in one stack.
        record: Write a draft fix record, as ``fix record`` does.
        benchmark_name: The target benchmark, or None.
        wiki_dir: The registry that the report reads, and that the record goes to.

    Raises:
        click.ClickException: A prompt of the family file comes from the target benchmark.
    """
    from openinterpretability.fix import plan as fp
    from openinterpretability.fix import stack as fs

    if benchmark_name:
        from openinterpretability.capability.run import read_items

        benchmark = BENCHMARKS[benchmark_name]
        try:
            guard_benchmark(family, benchmark, [q.context for q in read_items(benchmark)], out)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
    ctx, ladder, order = plan_context(family, wordings, out, model_name, device, corpus, tokens,
                                      steps, rungs)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    fits_file = out / "fits.jsonl"
    old = (
        [json.loads(line) for line in fits_file.read_text().splitlines()]
        if fits_file.exists()
        else []
    )
    done = {fp.row_key(r): r for r in old}
    rank_list = tuple(int(r) for r in ranks.split(","))
    with open(fits_file, "a", encoding="utf-8") as f:
        fit = lambda *a: fp.fit_one(ctx, *a)  # noqa: E731
        on = lambda *a: fs.fit_stacked(ctx, *a)  # noqa: E731
        rows = fp.run_ladder(ladder, rank_list, fit, done, replicates=replicates)
        stacks = fs.run_stacks(ladder, order, rank_list, on, done, floor, max_arms) if stack else ()
        for row in itertools.chain(rows, stacks):
            f.write(json.dumps(row) + "\n")
            f.flush()
            name = f"{row['base']}+{row['rung']}" if row.get("base") else row["rung"]
            click.echo(f"FIT {name} r{row['rank']} f{row['fold']} s{row['replicate']} "
                       f"mu{row['mu']:g} | generality {row['generality']:.3f} | "
                       f"held-out {row['heldout']:.3f} | "
                       f"right kept {row['heldout_right_kept']:.3f} | "
                       f"text change {row['interference']:.4f}")  # fmt: skip
    summary = finish_plan(ctx, out, list(done.values()), report, model_name, corpus, tokens,
                          wiki_dir, device, floor)  # fmt: skip
    echo_summary(summary)
    click.echo(f"chosen draft: {summary['chosen_draft']}")
    if record:
        record_fix(out, family, model_name, wiki_dir)


@fix_group.command(name="record")
@click.argument("plan_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--family", default=Path("docs/analyses/copy-family.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option(
    "--land/--no-land", "land", default=True, show_default=True,
    help="Land the record and its patch as their own PR, from a fresh origin/main in the loop "
    "worktree, with the patch's tensors on its evidence branch (#13500). --no-land writes "
    "them to --wiki-dir only.",
)  # fmt: skip
@wiki_dir_option()
def record_command(plan_dir: Path, family: Path, model_name: str, land: bool,
                   wiki_dir: Path) -> None:  # fmt: skip
    """Seal the chosen patch of the plan in PLAN_DIR, and write its draft fix record.

    PLAN_DIR is the folder of ``fix plan``, with ``summary.json``. By default the record
    and the patch are landed as a PR, as ``explain --record`` lands an explanation.

    Args:
        plan_dir: The plan's folder.
        family: The family file that the plan used.
        model_name: The base model.
        land: Land the record and the patch as their own PR.
        wiki_dir: The registry to write to with ``--no-land``.
    """
    if land:
        land_fix_command(plan_dir, family, model_name)
    else:
        record_fix(plan_dir, family, model_name, wiki_dir)


@fix_group.command(name="answers")
@click.argument("record", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@wiki_dir_option()
@with_model_options
def answers_command(record: Path, wiki_dir: Path, device: str, dtype: str) -> None:
    """Write a new version of the fix RECORD, with each train prompt's answers (#13533).

    It runs the base model, and the model with the record's sealed patch, on the train
    prompts of the record's family. The new version goes to ``--wiki-dir``. A record
    written by ``fix plan`` has the answers already.

    Args:
        record: The fix record's file.
        wiki_dir: The registry that holds the patch, and to write to.
        device: Torch device for the model.
        dtype: Torch dtype name for the model's weights.

    Raises:
        click.ClickException: The record has no sealed patch, or its family has changed.
    """
    from openinterpretability.core.records.fix_records import FixRecord
    from openinterpretability.fix.record import add_answers

    name = FixRecord.model_validate_json(record.read_text(encoding="utf-8")).problem.model_name
    try:
        path = add_answers(record, _load_runner(name, device, dtype), wiki_dir)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"fix record: {path}")


@fix_group.command(name="explain")
@click.argument("record", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--sample", "print_sample", is_flag=True,
              help="Print the sampled prompts, one on each line, and stop. Give them to "
              "`explain-family --prompts` to record the base model's explanations.")  # fmt: skip
@click.option("--corpus", default=None, type=click.Path(path_type=Path),
              help="The corpus of each unit's mean. Default: explain's.")  # fmt: skip
@click.option("--mean-tokens", default=20_000, show_default=True,
              help="Tokens of the corpus for each unit's mean.")  # fmt: skip
@wiki_dir_option()
@with_model_options
def explain_command(record: Path, print_sample: bool, corpus: Path | None, mean_tokens: int,
                    wiki_dir: Path, device: str, dtype: str) -> None:  # fmt: skip
    """Write a new version of the fix RECORD, with explanations before and after (#13533).

    It takes a seeded sample of the train prompts. It explains each one on the model with
    the record's sealed patch, with no LLM, and keeps the coverage and the top units. It links
    each prompt's best explanation record of the base model again, so record those first:
    `explain-family --prompts <the --sample output> --record --no-land`.

    \f
    Args:
        record: The fix record's file.
        print_sample: ``--sample``: print the sample and stop.
        corpus: ``--corpus``, or None for explain's.
        mean_tokens: ``--mean-tokens``.
        wiki_dir: The registry that holds the patch and the explanations, and to write to.
        device: Torch device for the model.
        dtype: Torch dtype name for the model's weights.

    Raises:
        click.ClickException: The record has no sealed patch.
    """
    from openinterpretability.cli.runs.cli_explain import _default_corpus
    from openinterpretability.core.records.fix_records import FixRecord
    from openinterpretability.fix.record import add_explanations, explained_sample
    from openinterpretability.scans.evidence import read_corpus

    fix = FixRecord.model_validate_json(record.read_text(encoding="utf-8"))
    if print_sample:
        click.echo("\n".join(explained_sample([e.prompt for e in fix.evidence])))
        return
    texts = read_corpus(corpus or _default_corpus())[0]
    runner = _load_runner(fix.problem.model_name, device, dtype)
    try:
        path = add_explanations(record, runner, wiki_dir, texts, mean_tokens)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"fix record: {path}")


def land_fix_command(plan_dir: Path, family: Path, model_name: str) -> None:
    """Land the plan's fix as a PR, print the PR, and fail cleanly on a bad plan.

    Args:
        plan_dir: The plan's folder.
        family: The family file that the plan used.
        model_name: The base model.

    Raises:
        click.ClickException: The plan has no summary, or the fix can't be written or landed.
    """
    from pydantic import ValidationError

    from openinterpretability.fix_land import land_fix
    from openinterpretability.loops.experiment_loop import LoopError

    if not (plan_dir / "summary.json").is_file():
        raise click.ClickException(f"{plan_dir} has no summary.json: run fix plan first")
    try:
        url, merged = land_fix(plan_dir, family, model_name)
    except (ValueError, ValidationError, FileExistsError, LoopError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"fix PR: {url} ({'merged' if merged else 'open'})")


def record_fix(plan_dir: Path, family: Path, model_name: str, wiki_dir: Path) -> None:
    """Write the plan's fix record, print its path, and fail cleanly on a bad plan.

    Args:
        plan_dir: The plan's folder.
        family: The family file that the plan used.
        model_name: The base model.
        wiki_dir: The registry to write to.

    Raises:
        click.ClickException: The plan has no summary, or the record can't be written.
    """
    from pydantic import ValidationError

    from openinterpretability.fix.record import write_fix

    if not (plan_dir / "summary.json").is_file():
        raise click.ClickException(f"{plan_dir} has no summary.json: run fix plan first")
    try:
        path = write_fix(plan_dir, family, model_name, wiki_dir)
    except (ValueError, ValidationError, FileExistsError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"fix record: {path}")


def plan_context(family: Path, wordings: Path, out: Path, model_name: str, device: str,
                 corpus: Path, tokens: int, steps: int,
                 rungs: str | None):  # pragma: no cover  # fmt: skip
    """Load the model with deterministic kernels, and build the plan's context and ladder.

    Args:
        family: The family file.
        wordings: The wordings file.
        out: The plan's folder.
        model_name: The base model.
        device: The model's device.
        corpus: The corpus.
        tokens: Corpus tokens of the text change and of F.
        steps: Steps of each trained fit.
        rungs: Only these rungs, comma-separated, or None for all.

    Returns:
        The context, the ladder, and every rung's name in the full ladder's order.
    """
    import os

    import torch

    from openinterpretability.cli import _load_runner
    from openinterpretability.fix import plan as fp
    from openinterpretability.fix.family import SEED, Layout
    from openinterpretability.fix.wordings import read_wordings, train_windows
    from openinterpretability.interference.keep import sample_windows
    from openinterpretability.patches.graph import Graph

    # cuBLAS reads this before its first call. Without it, the same fit differs between runs.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    runner = _load_runner(model_name, device, "float32")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    graph, layout = Graph(runner.model), Layout()
    ladder = fp.ladder(layout, len(graph.layers), graph.heads)
    order = [r.name for r in ladder]
    if rungs:
        ladder = [r for r in ladder if r.name in set(rungs.split(","))]
    windows = sample_windows(runner.tokenizer, tokens, corpus)
    dev = next(runner.model.parameters()).device
    small = [b[i : i + fp.F_BATCH] for b in windows for i in range(0, len(b), fp.F_BATCH)]
    ctx = fp.Context(runner, model_name, read_wordings(family, wordings), layout,
                     torch.cat(windows).to(dev), train_windows(runner.tokenizer, corpus, dev),
                     small, out, steps)  # fmt: skip
    return ctx, ladder, order


def finish_plan(ctx, out: Path, fits: list[dict], report: bool, model_name: str, corpus: Path,
                tokens: int, wiki_dir: Path, device: str,
                floor: float = FLOOR) -> dict:  # fmt: skip
    """Write the plan's points and summary, and run the interference report on the choice.

    Args:
        ctx: The plan context, used to record the chosen fix's outputs.
        out: The plan's folder.
        fits: Every fit row.
        report: Run the interference report on the chosen fix's draft.
        model_name: The base model.
        corpus: The corpus of the report.
        tokens: Corpus tokens of the report.
        wiki_dir: The registry that the report reads.
        device: The model's device.
        floor: The least generality of the chosen fix.

    Returns:
        The summary.
    """
    from openinterpretability.fix import plan as fp
    from openinterpretability.fix.harness import report as interference_report
    from openinterpretability.fix.measures import (
        chosen_outputs,
        chosen_prefix,
        draft_ops,
        train_answers,
    )

    rows = fp.plan_rows(fits)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    # Python writes UTF-8 by default on every platform here (PEP 538, 540).
    (out / "plan.jsonl").write_text(text, encoding="utf-8")  # pragma: no mutate, equivalent
    summary = choose(rows, floor)
    summary["chosen_draft"] = fp.chosen_draft(rows, summary["chosen"])
    if summary["chosen"] is not None:
        draft = Path(summary["chosen_draft"]) if summary["chosen_draft"] else None
        prefix = chosen_prefix(rows, summary["chosen"])
        summary["chosen_outputs"] = chosen_outputs(ctx, draft, prefix)
        summary["train_answers"] = train_answers(ctx.runner.model, ctx.runner.tokenizer,
                                                 ctx.wordings.train, draft_ops(draft),
                                                 prefix)  # fmt: skip
    if report and summary["chosen_draft"]:
        draft = Path(summary["chosen_draft"])
        summary["chosen_interference"] = interference_report(
            model_name, draft, out / "reports" / f"{draft.stem}.jsonl", corpus, tokens, wiki_dir,
            device)  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary
