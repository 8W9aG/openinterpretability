"""The Patchscope readout as a blind proposer baseline.

The command is ``open-interpretability patchscope-baseline``.
See :mod:`openinterpretability.baseline` for the rule and the comparison.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli, recorded_model_option, wiki_dir_option, with_model_options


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
    default="external/claude-haiku-5-5",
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
    """
    from openinterpretability.builder.wiki import load_archive_paths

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
    """(the record's BaselineRow, whether it still awaits judge answers)."""
    from openinterpretability.baseline import DEV_SLUGS, blind_explanation, blind_reading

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
    """
    from openinterpretability.baseline import METRICS, BaselineRow, metric, rescored
    from openinterpretability.builder.wiki import experiment_id
    from openinterpretability.harness.explanation_scores import embedding_similarities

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


def _row_fields(record, reading: str, explanation: str | None, dev: bool) -> dict:
    """The row before the baseline is scored: the agent's metrics and the reading."""
    from openinterpretability.baseline import METRICS, metric
    from openinterpretability.builder.wiki import experiment_id

    sub, scores = record.submission, record.verdict.explanation_scores
    return dict(
        experiment_id=experiment_id(record),
        slug=sub.identifier.slug,
        status=record.verdict.status,
        selection=sub.provenance.selection if sub.provenance else None,
        dev=dev,
        reading=reading,
        agent_explanation=scores.explanation,
        baseline_explanation=explanation,
        judge_model=scores.judge_model,
        agent={name: metric(scores, name) for name in METRICS},
        baseline=dict.fromkeys(METRICS),
    )


def _judged(record, explanation: str, task_path: Path):
    """Return (detection, fuzzing, the raw answers) from the answers next to ``task_path``.

    Returns ``None`` while the answers are missing. It first writes the task if the task
    isn't there yet.
    """
    from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer, answered
    from openinterpretability.cli_score import _sibling, _write_task

    scores = record.verdict.explanation_scores
    det_path = _sibling(task_path, ".detection.json")
    fuz_path = _sibling(task_path, ".fuzzing.json")
    need_fuzzing = bool(scores.fuzzing_windows)  # no prompt without fuzzing windows
    if not det_path.exists() or not (fuz_path.exists() or not need_fuzzing):
        if not task_path.exists():
            _write_task(_task(record, explanation), task_path)
        return None
    det = _answer(DetectionAnswer, det_path).active
    detection = answered(det, len(scores.detection_windows), "detection")
    fuz = fuzzing = None
    if need_fuzzing:
        fuz = _answer(FuzzingAnswer, fuz_path).correct
        fuzzing = answered(fuz, len(scores.fuzzing_windows), "fuzzing")
    return detection, fuzzing, {"detection_answer": det, "fuzzing_answer": fuz}


def _write_report(rows, out: Path, pending: int, work_dir: Path, report=None) -> None:
    from openinterpretability.baseline import report as patchscope_report

    out.parent.mkdir(parents=True, exist_ok=True)
    jsonl = out.with_suffix(".jsonl")
    jsonl.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    table = (report or patchscope_report)(rows)
    out.with_suffix(".md").write_text(table)
    click.echo(table)
    if pending:
        click.echo(f"{pending} experiments await judge answers under {work_dir / 'judge'}.")
    click.echo(f"Wrote {jsonl} and {out.with_suffix('.md')}")


def _answer(model, path: Path):
    try:
        return model.model_validate_json(path.read_text())
    except ValueError as exc:
        raise click.ClickException(f"{path} is not a valid answer; judge it again: {exc}") from exc


def _readouts(records, directory: Path, device: str) -> dict:
    """Each unit's readout, read once under its record's pinned revision and cached.

    The runner loads with the record's pinned dtype, so the command's ``--dtype`` has no
    effect on the readouts (#3165).
    """
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.patchscope import PatchscopeReadout
    from openinterpretability.harness.patchscope import patchscope, write_direction
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.reproduce import pinned_environment

    runners, readouts = {}, {}
    for record in records:
        sub = record.submission
        slug = sub.identifier.slug
        path = directory / f"{slug}.json"
        if slug in readouts:
            continue
        if sub.patchscope is not None:
            readouts[slug] = sub.patchscope
            continue
        if path.exists():
            readouts[slug] = PatchscopeReadout.model_validate_json(path.read_text())
            continue
        revision, pinned = pinned_environment(record)
        key = (sub.identifier.model_name, revision, pinned)
        if key not in runners:
            runners[key] = _load_unit_runner(sub.identifier, device, pinned, revision)
        runner = runners[key]
        click.echo(f"Reading {sub.identifier} through a Patchscope…", err=True)
        readout = patchscope(
            runner, sub.identifier.layer, write_direction(runner, submission_unit(sub))
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(readout.model_dump_json(indent=2))
        readouts[slug] = readout
    return readouts


def _task(record, explanation: str):
    """A judge task on the record's own held-out windows, with ``explanation`` instead."""
    from openinterpretability.agents.judge import ScoringTask, TaskWindow

    sub, scores = record.submission, record.verdict.explanation_scores

    def windows(ws):
        return [TaskWindow(text=w.text, tokens=w.tokens, highlighted=w.highlighted) for w in ws]

    return ScoringTask(
        identifier=sub.identifier,
        head_profile=sub.head_profile,
        dictionary_profile=sub.dictionary_profile,
        superposition_profile=sub.superposition_profile,
        explanation=explanation,
        threshold=scores.threshold,
        window_tokens=scores.window_tokens,
        quantiles=scores.quantiles,
        quantile_edges=scores.quantile_edges,
        seed=scores.seed,
        corpus=scores.corpus,
        corpus_sha256=scores.corpus_sha256,
        candidate_windows=scores.candidate_windows,
        active_windows=scores.active_windows,
        detection=windows(scores.detection_windows),
        fuzzing=windows(scores.fuzzing_windows),
    )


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
    default="external/claude-haiku-5-5",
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
    """
    from openinterpretability.builder.wiki import load_archive_paths
    from openinterpretability.crossref import latent_explanations, latent_url, machine_explanation
    from openinterpretability.neuronpedia_baseline import reading, report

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
    """
    from openinterpretability.builder.wiki import load_archive_paths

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


def _n2g_report(rows, patterns: int, empty: int) -> str:
    """The N2G page (:func:`openinterpretability.n2g.report`).

    Args:
        rows: The experiments' baseline rows.
        patterns: The total pattern count over the units' graphs.
        empty: The count of experiments whose graph has no pattern.

    Returns:
        The page.
    """
    from openinterpretability.n2g import report

    return report(rows, patterns=patterns, empty=empty)


def _graph_key(record) -> tuple[str, str]:
    """The key of a record's graph.

    Args:
        record: The audit record.

    Returns:
        (the unit's slug, the hash of its top examples' texts).
    """
    from openinterpretability.harness.n2g import examples_sha256

    sub = record.submission
    return sub.identifier.slug, examples_sha256([e.text for e in sub.top_examples])


def _graphs(records, directory: Path, device: str) -> dict:
    """Each unit's graph per top examples, built once under its record's pins and cached.

    Records are taken model by model, so that one model is in memory at a time.

    Args:
        records: The audit records.
        directory: Where the graphs are cached.
        device: The device to run the models on.

    Returns:
        Each graph by :func:`_graph_key`.
    """
    import gc

    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.harness.n2g import build_graph
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.n2g import Graph
    from openinterpretability.reproduce import pinned_environment
    from openinterpretability.wiring_backfill import _release_cached_memory

    graphs, loaded, runner = {}, None, None
    order = sorted(records, key=lambda r: (r.submission.identifier.model_name,
                                           *map(str, pinned_environment(r))))  # fmt: skip
    for record in order:
        sub = record.submission
        key = _graph_key(record)
        path = directory / key[0] / f"{key[1][:16]}.json"
        if key in graphs:
            continue
        if path.exists():
            graphs[key] = Graph.model_validate_json(path.read_text())
            continue
        revision, pinned = pinned_environment(record)
        want = (sub.identifier.model_name, revision, pinned)
        if want != loaded:
            # Free the last model and the allocator's cache first. Otherwise the next load
            # plan counts that memory as used, and runs the model on the CPU.
            runner = None
            gc.collect()
            _release_cached_memory()
            runner, loaded = _load_unit_runner(sub.identifier, device, pinned, revision), want
        click.echo(f"Building the N2G graph of {sub.identifier}…", err=True)
        texts = [e.text for e in sub.top_examples]
        graph = build_graph(runner, submission_unit(sub), key[0], texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(graph.model_dump_json(indent=1))
        graphs[key] = graph
    return graphs


def n2g_row(record, graph):
    """Score a graph on the record's own held-out windows, paired with the agent's scores.

    Args:
        record: The audit record, with explanation scores.
        graph: The unit's graph.

    Returns:
        The record's BaselineRow, with N2G's answers and scores.
    """
    from openinterpretability.baseline import METRICS, BaselineRow, metric, rescored
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.n2g import describe, detection_answer, fuzzing_answer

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
