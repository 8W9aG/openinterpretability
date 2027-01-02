"""The Patchscope readout as a blind proposer baseline.

The command is ``open-interpretability patchscope-baseline``.
See :mod:`openinterpretability.scans.baseline` for the rule and the comparison.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli, recorded_model_option, wiki_dir_option, with_model_options
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _answer as _answer,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _graph_key as _graph_key,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _graphs as _graphs,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _judged as _judged,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _n2g_report as _n2g_report,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _readouts as _readouts,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _row_fields as _row_fields,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _task as _task,
)
from openinterpretability.cli.auditing.cli_baseline_helpers import (
    _write_report as _write_report,
)
from openinterpretability.sessions.default_agents import default_external


@cli.command("patchscope-baseline")
@wiki_dir_option()
@click.option(
    "--work-dir",
    default="exchange/patchscope-baseline",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Readouts, judge prompts and their answers.",
)
@click.option(
    "--judge-model",
    default=default_external(),
    show_default=True,
    callback=recorded_model_option,
    help="Write judge prompts for the experiments this judge scored, and record their "
    "answers as its own: the pair is only fair with the same judge.",
)
@click.option(
    "--out",
    default="docs/analyses/patchscope-baseline",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Writes <out>.jsonl (one row per experiment) and <out>.md (the comparison).",
)
@with_model_options
def patchscope_baseline(wiki_dir, work_dir, judge_model, out, device, dtype):  # noqa: ARG001
    # ``dtype`` comes from with_model_options. Each unit's runner loads with its record's
    # pinned dtype, so the option has no effect here (#3165).
    """Score each unit's Patchscope readout as an explanation, against the agent's.

    A fixed rule turns the readout into an explanation. It is scored on the held-out
    windows that the agent's explanation was scored on.

    \b
    Run it once to read every unit and write judge prompts under --work-dir.
    Answer each prompt with its own explanation-judge.
    Then run it again to score the answers.
    Each run writes what can be compared so far. The embedding score uses the encoder the
    record's own scores used, so it needs no judge.

    \f
    Args:
        wiki_dir: Registry root directory to read.
        work_dir: Directory for Patchscope readouts, judge prompts, and answers.
        judge_model: Judge model name used to match and record paired scores.
        out: Output path prefix without suffix for ``.jsonl`` and ``.md`` files.
        device: Target device name or ``auto``.
        dtype: Unused option from ``with_model_options`` because each record pins its dtype.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--work-dir", str(tmp), "--out", str(tmp / "report")]
        >>> _ = CliRunner().invoke(patchscope_baseline, args)
        >>> (tmp / "report.md").read_text().splitlines()[0]
        '# Patchscope readout as a blind proposer baseline'
    """
    from openinterpretability.builder.archive.wiki import load_archive_paths

    records = [
        r
        for _, r in load_archive_paths(wiki_dir)
        if r.verdict
        and r.verdict.explanation_scores
        and r.submission.identifier.kind != "attn_head"
    ]
    click.echo(f"{len(records)} experiments have explanation scores.", err=True)
    readouts = _readouts(records, work_dir / "readouts", device)  # dtype: each record pins its own
    rows, pending = [], 0
    for record in records:
        row, waiting = _baseline_row(record, readouts, work_dir, judge_model)
        rows.append(row)
        pending += waiting
    _write_report(rows, out, pending, work_dir)


def _baseline_row(record, readouts: dict, work_dir: Path, judge_model: str):
    """Return the record's ``BaselineRow`` and a flag for pending judge answers.

    Args:
        record: Audit record with explanation scores.
        readouts: Cached Patchscope readouts keyed by unit slug.
        work_dir: Working directory for judge prompts and answers.
        judge_model: Judge model name used to match and record paired scores.
    """
    from openinterpretability.scans.baseline import DEV_SLUGS, blind_explanation, blind_reading

    readout = readouts[record.submission.identifier.slug]
    reading = (blind_reading(readout) or readout.readings[0]).text
    return paired_row(
        record,
        blind_explanation(readout),
        reading,
        work_dir,
        judge_model,
        dev=record.submission.identifier.slug in DEV_SLUGS,
    )


def paired_row(
    record, explanation: str | None, reading: str, work_dir: Path, judge_model: str, *, dev: bool
):
    """Score ``explanation`` on the record's held-out windows, paired with the agent's.

    Return (the record's BaselineRow, whether it still awaits judge answers). It writes
    the judge task under ``work_dir`` the first time. Detection and fuzzing are scored
    only when ``judge_model`` judged the agent's explanation too.

    Args:
        record: Audit record whose held-out windows are scored.
        explanation: Baseline explanation text to score, or None when unavailable.
        reading: Short summary of the baseline readout or explainer.
        work_dir: Working directory for judge prompts and answers.
        judge_model: Judge model name used to match and record paired scores.
        dev: True if the unit is in the development split.

    Returns:
        The record's ``BaselineRow``, and whether it still waits for judge answers.
    """
    from openinterpretability.builder.archive.wiki import experiment_id
    from openinterpretability.harness.explanation_scores import embedding_similarities
    from openinterpretability.scans.baseline import METRICS, BaselineRow, metric, rescored

    scores = record.verdict.explanation_scores
    eid, slug = experiment_id(record), record.submission.identifier.slug
    row = _row_fields(record, reading, explanation, dev)
    agent = row["agent"]
    if explanation is None:
        return BaselineRow(**row), False
    sims = None
    if scores.embedding_model and agent["embedding"] is not None:
        texts = [w.text for w in scores.detection_windows]
        sims = embedding_similarities(scores.embedding_model, explanation, texts)
    detection = fuzzing = None
    waiting = False
    if scores.judge_model == judge_model:
        task_path = work_dir / "judge" / slug / f"{eid}.task.json"
        judged = _judged(record, explanation, task_path)
        if judged is None:
            waiting = True
        else:
            detection, fuzzing, answers = judged
            row |= {"baseline_judge_model": judge_model, **answers}
    judge = row.get("baseline_judge_model")
    judged = {"detection": detection, "fuzzing": fuzzing, "similarities": sims}
    base = rescored(scores, explanation, judge_model=judge, **judged)
    row["baseline"] = {name: metric(base, name) for name in METRICS}
    return BaselineRow(**row), waiting


@cli.command("neuronpedia-baseline")
@wiki_dir_option()
@click.option(
    "--work-dir",
    default="exchange/neuronpedia-baseline",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Judge prompts and their answers.",
)
@click.option(
    "--judge-model",
    default=default_external(),
    show_default=True,
    callback=recorded_model_option,
    help="Write judge prompts for the experiments this judge scored, and record their "
    "answers as its own: the pair is only fair with the same judge.",
)
@click.option(
    "--out",
    default="docs/analyses/neuronpedia-baseline",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Writes <out>.jsonl (one row per experiment) and <out>.md (the comparison).",
)
def neuronpedia_baseline(wiki_dir, work_dir, judge_model, out):
    """Score Neuronpedia's explanation of each audited latent, against the agent's.

    Only dictionary latents that Neuronpedia hosts are compared. Each takes the latent's
    first machine-written explanation, word for word. It is scored on the held-out
    windows that the agent's explanation was scored on. Explanations are read from Neuronpedia's
    public API once and cached; nothing is sent to it.

    \b
    Run it once to write judge prompts under --work-dir.
    Answer each prompt with its own explanation-judge.
    Then run it again to score the answers.

    \f
    Args:
        wiki_dir: Registry root directory to read.
        work_dir: Working directory for judge prompts and answers.
        judge_model: Judge model name used to match and record paired scores.
        out: Output path prefix without suffix for ``.jsonl`` and ``.md`` files.

    Raises:
        click.ClickException: Neuronpedia's explanations of a latent could not be read.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--work-dir", str(tmp), "--out", str(tmp / "report")]
        >>> _ = CliRunner().invoke(neuronpedia_baseline, args)
        >>> (tmp / "report.md").read_text().splitlines()[0]
        '# Neuronpedia explanations as a blind proposer baseline'
    """
    from openinterpretability.benchmarks.neuronpedia_baseline import reading, report
    from openinterpretability.builder.archive.wiki import load_archive_paths
    from openinterpretability.crossmodel.crossref import (
        latent_explanations,
        latent_url,
        machine_explanation,
    )

    records = []
    for _, r in load_archive_paths(wiki_dir):
        ident = r.submission.identifier
        if not (r.verdict and r.verdict.explanation_scores):
            continue
        if ident.kind == "dictionary_feature" and latent_url(
            ident.dictionary, ident.layer, ident.feature_idx
        ):
            records.append(r)
    click.echo(f"{len(records)} experiments on latents Neuronpedia hosts.", err=True)
    rows, pending, links = [], 0, {}
    for record in records:
        ident = record.submission.identifier
        links[ident.slug] = latent_url(ident.dictionary, ident.layer, ident.feature_idx)
        found = latent_explanations(ident.dictionary, ident.layer, ident.feature_idx)
        if found is None:
            raise click.ClickException(f"could not read {links[ident.slug]}; try again later")
        theirs = machine_explanation(found)
        explanation = theirs and theirs.description
        row, waiting = paired_row(
            record,
            explanation,
            reading(theirs and theirs.explainer),
            work_dir,
            judge_model,
            dev=False,
        )
        rows.append(row)
        pending += waiting
    _write_report(rows, out, pending, work_dir, report=lambda rs: report(rs, links))


@cli.command("n2g-baseline")
@wiki_dir_option()
@click.option(
    "--work-dir",
    default="exchange/n2g-baseline",
    show_default=True,
    type=click.Path(path_type=Path),
    help="The units' graphs, one file per unit and top examples.",
)
@click.option(
    "--out",
    default="docs/analyses/n2g-baseline",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Writes <out>.jsonl (one row per experiment) and <out>.md (the comparison).",
)
@with_model_options
def n2g_baseline(wiki_dir, work_dir, out, device, dtype):  # noqa: ARG001
    # Each unit's runner loads with its record's pinned dtype, so ``dtype`` has no effect.
    """Score an N2G graph of each neuron pole, against the agent's explanation.

    Each unit's graph is built from its record's top examples with the model, and cached
    under --work-dir. It is scored on the held-out windows that the agent's explanation
    was scored on. N2G needs no judge.

    \f
    Args:
        wiki_dir: The registry to read.
        work_dir: Where the graphs are cached.
        out: The path of the report, without its suffix.
        device: The device to run the models on.
        dtype: Not used: each model loads with its record's pinned dtype.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--work-dir", str(tmp), "--out", str(tmp / "report")]
        >>> _ = CliRunner().invoke(n2g_baseline, args)
        >>> (tmp / "report.md").read_text().splitlines()[0]
        '# Neuron to Graph (N2G) as a non-LLM explainer baseline'
    """
    from openinterpretability.builder.archive.wiki import load_archive_paths

    records = [
        r
        for _, r in load_archive_paths(wiki_dir)
        if r.verdict
        and r.verdict.explanation_scores
        and r.submission.identifier.kind == "mlp_neuron_pole"
    ]
    click.echo(f"{len(records)} neuron-pole experiments have explanation scores.", err=True)
    graphs = _graphs(records, work_dir / "graphs", device)
    rows = [n2g_row(record, graphs[_graph_key(record)]) for record in records]
    patterns = sum(len(g.patterns) for g in graphs.values())
    empty = sum(not graphs[_graph_key(r)].patterns for r in records)
    _write_report(rows, out, 0, work_dir, report=lambda rs: _n2g_report(rs, patterns, empty))


def n2g_row(record, graph):
    """Score a graph on the record's own held-out windows, paired with the agent's scores.

    Args:
        record: The audit record, with explanation scores.
        graph: The unit's graph.

    Returns:
        The record's BaselineRow, with N2G's answers and scores.
    """
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.scans.baseline import METRICS, BaselineRow, metric, rescored
    from openinterpretability.scans.n2g import describe, detection_answer, fuzzing_answer

    scores = record.verdict.explanation_scores
    start = int(submission_unit(record.submission).skip_first)
    text = describe(graph)
    row = _row_fields(record, text, text, dev=False)
    p, t = graph.patterns, scores.threshold
    detection = [detection_answer(p, w.tokens, t, start) for w in scores.detection_windows]
    fuzzing = [fuzzing_answer(p, w.tokens, w.highlighted, t, start) for w in scores.fuzzing_windows]
    base = rescored(scores, text, detection=detection, fuzzing=fuzzing)
    row["baseline"] = {name: metric(base, name) for name in METRICS}
    row["detection_answer"] = [int(a) for a in detection]
    row["fuzzing_answer"] = [int(a) for a in fuzzing]
    return BaselineRow(**row)
