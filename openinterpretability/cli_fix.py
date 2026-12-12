"""``open-interpretability fix``: plan a fix across many techniques (#13180, #5220).

``fix plan`` runs the ladder of fix techniques on one failure family
(``openinterpretability/fix/plan.py``). ``fix frontier`` reads the rows of a fix plan, one
row for each setting and fold. It finds the generality–interference frontier and its knee
(``openinterpretability/fix/frontier.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import cli, wiki_dir_option
from openinterpretability.fix.frontier import choose, read_rows


@cli.group(name="fix")
def fix_group() -> None:
    """Plan a fix of a failure family across many techniques."""


@fix_group.command(name="frontier")
@click.argument("plan", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path),
              help="Write the summary JSON to this file.")  # fmt: skip
def frontier_command(plan: Path, out: Path | None) -> None:
    """Print each setting of PLAN, with its frontier and knee marks.

    PLAN is a JSONL file. Each row is one fit, with ``setting``, ``generality``,
    ``interference`` and, for a control, ``control: true``.

    Args:
        plan: The plan file.
        out: Where the summary JSON goes, if given.

    Raises:
        click.ClickException: PLAN has no row with a setting.
    """
    rows = read_rows(plan)
    if not rows:
        raise click.ClickException(f"{plan} has no row with a setting")
    summary = choose(rows)
    echo_summary(summary)
    if out:
        out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def echo_summary(summary: dict) -> None:
    """Print each setting of a plan summary, the most general first, with its mark.

    Args:
        summary: The summary that :func:`~openinterpretability.fix.frontier.choose` gives.

    Examples:
        >>> echo_summary({"points": [{"name": "a", "generality": 0.5, "interference": 0.0,
        ...                           "control": False}], "frontier": ["a"], "knee": "a"})
        a                            generality 0.500  interference 0.0000  KNEE
        knee: a
    """
    front = set(summary["frontier"])
    for p in sorted(summary["points"], key=lambda p: -p["generality"]):
        mark = ("KNEE" if p["name"] == summary["knee"] else "frontier" if p["name"] in front
                else "control" if p["control"] else "")  # fmt: skip
        click.echo(f"{p['name']:<28} generality {p['generality']:.3f}  "
                   f"interference {p['interference']:.4f}  {mark}".rstrip())  # fmt: skip
    click.echo(f"knee: {summary['knee']}")


@fix_group.command(name="plan")
@click.option("--family", default=Path("docs/analyses/copy-family.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--wordings", default=Path("docs/analyses/copy-family-wordings.jsonl"),
              show_default=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--corpus", default=Path("corpus.jsonl"), show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--tokens", default=20_000, show_default=True,
              help="Corpus tokens of the text change and of F's second moment.")
@click.option("--steps", default=200, show_default=True, help="Steps of each trained fit.")
@click.option("--ranks", default="1,4", show_default=True)
@click.option("--rungs", default=None, help="Only these rungs, such as 'B,mlp-early'.")
@click.option("--report/--no-report", default=True, show_default=True,
              help="Run the interference report (#5230) on the knee's fold-0 draft.")
@wiki_dir_option()
def plan_command(family, wordings, out, model_name, device, corpus, tokens, steps, ranks, rungs,
                 report, wiki_dir) -> None:  # pragma: no cover  # fmt: skip
    """Fit the ladder of fix techniques on a family, and choose the knee of the frontier.

    Each fit is one line of ``OUT/fits.jsonl``, and a second run continues from that file.
    The plan's points go to ``OUT/plan.jsonl``, and the frontier and knee to
    ``OUT/summary.json``.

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
        report: Run the interference report on the knee.
        wiki_dir: The registry that the report reads.
    """
    import torch

    from openinterpretability.cli import _load_runner
    from openinterpretability.fix import plan as fp
    from openinterpretability.fix.arms import report as interference_report
    from openinterpretability.fix.family import SEED, Layout
    from openinterpretability.interference.keep import sample_windows
    from openinterpretability.patches.graph import Graph

    torch.manual_seed(SEED)
    runner = _load_runner(model_name, device, "float32")
    for p in runner.model.parameters():
        p.requires_grad_(False)
    graph, layout = Graph(runner.model), Layout()
    ladder = fp.ladder(layout, len(graph.layers), graph.heads)
    if rungs:
        wanted = set(rungs.split(","))
        ladder = [r for r in ladder if r.name in wanted]
    windows = sample_windows(runner.tokenizer, tokens, corpus)
    dev = next(runner.model.parameters()).device
    ctx = fp.Context(runner, model_name, fp.read_wordings(family, wordings), layout,
                     torch.cat(windows).to(dev), fp.train_windows(runner.tokenizer, corpus, dev),
                     [b[i : i + fp.F_BATCH] for b in windows for i in range(0, len(b), fp.F_BATCH)],
                     out, steps)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    fits_file = out / "fits.jsonl"
    old = [json.loads(line) for line in fits_file.read_text().splitlines()] if fits_file.exists() else []
    done = {(r["rung"], r["rank"], r["fold"], r["mu"]): r for r in old}
    rank_list = tuple(int(r) for r in ranks.split(","))
    with open(fits_file, "a", encoding="utf-8") as f:
        for row in fp.run_ladder(ladder, rank_list, lambda *a: fp.fit_one(ctx, *a), done):
            f.write(json.dumps(row) + "\n")
            f.flush()
            click.echo(f"FIT {row['rung']} r{row['rank']} f{row['fold']} mu{row['mu']:g} | "
                       f"generality {row['generality']:.3f} | held-out {row['heldout']:.3f} | "
                       f"right kept {row['heldout_right_kept']:.3f} | "
                       f"text change {row['interference']:.4f}")  # fmt: skip
    rows = fp.plan_rows(list(done.values()))
    (out / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = choose(rows)
    summary["knee_draft"] = fp.knee_draft(rows, summary["knee"])
    if report and summary["knee_draft"]:
        draft = Path(summary["knee_draft"])
        summary["knee_interference"] = interference_report(
            model_name, draft, out / "reports" / f"{draft.stem}.jsonl", corpus, tokens, wiki_dir,
            device)  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    echo_summary(summary)
    click.echo(f"knee draft: {summary['knee_draft']}")
