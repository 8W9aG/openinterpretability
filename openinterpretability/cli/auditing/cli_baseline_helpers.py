"""Private helpers for baseline scoring tasks, readouts, graphs, and reports."""

from __future__ import annotations

from pathlib import Path

import click


def _row_fields(record, reading: str, explanation: str | None, dev: bool) -> dict:
    """The row before the baseline is scored: the agent's metrics and the reading.

    Args:
        record: Audit record with agent explanation scores.
        reading: Short summary of the baseline readout or explainer.
        explanation: Baseline explanation text, or None when unavailable.
        dev: True if the unit is in the development split.
    """
    from openinterpretability.builder.archive.wiki import experiment_id
    from openinterpretability.scans.baseline import METRICS, metric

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

    Args:
        record: Audit record whose held-out windows are judged.
        explanation: Baseline explanation text to place in the scoring task.
        task_path: Path to the scoring task JSON file.
    """
    from openinterpretability.agents.judge import DetectionAnswer, FuzzingAnswer, answered
    from openinterpretability.cli.auditing.cli_score import _sibling, _write_task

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
    """Write the baseline JSONL rows and Markdown table, then echo the summary.

    Args:
        rows: Baseline rows to serialize and summarize.
        out: Output path prefix without suffix for ``.jsonl`` and ``.md`` files.
        pending: Count of experiments still waiting for judge answers.
        work_dir: Working directory where pending judge prompts live.
        report: Optional formatter function that builds the Markdown table from ``rows``.
    """
    from openinterpretability.scans.baseline import report as patchscope_report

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
    """Load and validate a judge answer JSON file against ``model``.

    Args:
        model: Pydantic model class to validate the JSON file against.
        path: Path to the judge answer JSON file.
    """
    try:
        return model.model_validate_json(path.read_text())
    except ValueError as exc:
        raise click.ClickException(f"{path} is not a valid answer; judge it again: {exc}") from exc


def _readouts(records, directory: Path, device: str) -> dict:
    """Each unit's readout, read once under its record's pinned revision and cached.

    The runner loads with the record's pinned dtype, so the command's ``--dtype`` has no
    effect on the readouts (#3165).

    Args:
        records: Audit records whose units need Patchscope readouts.
        directory: Cache folder for per-unit readout JSON files.
        device: Target device name or ``auto``.
    """
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.analysis.patchscope import PatchscopeReadout
    from openinterpretability.harness.patchscope import patchscope, write_direction
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.reproduction.reproduce import pinned_environment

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
        # Cache one runner per pinned environment so each unit uses its record's revision.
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
    """A judge task on the record's own held-out windows, with ``explanation`` instead.

    Args:
        record: Audit record whose held-out windows and scores are reused.
        explanation: Baseline explanation text to score.
    """
    from openinterpretability.agents.judge import ScoringTask, TaskWindow

    sub, scores = record.submission, record.verdict.explanation_scores

    def windows(ws):
        """Convert stored window records into ``TaskWindow`` instances.

        Args:
            ws: Sequence of stored detection or fuzzing window records.
        """
        return [TaskWindow(text=w.text, tokens=w.tokens, highlighted=w.highlighted) for w in ws]

    # Copy the record's stored windows and quantiles so the baseline faces the same task.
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


def _n2g_report(rows, patterns: int, empty: int) -> str:
    """The N2G page (:func:`openinterpretability.scans.n2g.report`).

    Args:
        rows: The experiments' baseline rows.
        patterns: The total pattern count over the units' graphs.
        empty: The count of experiments whose graph has no pattern.

    Returns:
        The page.
    """
    from openinterpretability.scans.n2g import report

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

    from openinterpretability.checking.wiring_backfill import _release_cached_memory
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.harness.n2g import build_graph
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.reproduction.reproduce import pinned_environment
    from openinterpretability.scans.n2g import Graph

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
