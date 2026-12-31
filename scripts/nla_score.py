"""Judge scoring of Qwen2.5-0.5B NLA readings on held-out detection and fuzzing (#8917).

Selects VERIFIED Qwen2.5-0.5B neuron poles below layer 16 from the wiki archive. For each
pole, it builds four AV readings: signed ``w_out``, matched-norm ``random_dir``,
``top_token`` residual and ``random_token`` residual. It then scores all four on stored
held-out windows and reports paired comparisons against the nulls and the agent.

    uv run python scripts/nla_score.py select --n 21 --judge-model anthropic/claude-haiku-5-5
    uv run python scripts/nla_score.py verbalize --pilot-dir <pilot-2x>
    uv run python scripts/nla_score.py score --judge-model anthropic/claude-haiku-5-5 --dry-run
    uv run python scripts/nla_score.py score --judge-model anthropic/claude-haiku-5-5 \
        --max-dollars 2
    uv run python scripts/nla_score.py report
"""

from __future__ import annotations

import gc
import json
import random
from pathlib import Path

import click
from nla_datagen import completion_kwargs, ensure_api_key
from nla_pilot_lib import (
    BASE_MODEL,
    DEFAULT_SOURCE,
    LAYER,
    ROOT,
    empty_cache,
    load_model,
    read_rows,
    residual,
    resolve_device,
)
from nla_pilot_models import load_av, verbalize
from nla_score_lib import (
    ARMS,
    PILOT_2X,
    SCORE_DIR,
    eligible_records,
    estimate_cost,
    matched_random_direction,
    measured_pair_cost,
    read_scores,
    render_report,
    score_arm_answers,
    signed_direction,
    stratified_sample,
)

from openinterpretability.agents.judge import (
    DetectionAnswer,
    ExplanationJudge,
    FuzzingAnswer,
    TaskWindow,
)
from openinterpretability.builder.archive.wiki import load_archive_paths
from openinterpretability.cli.auditing.cli_baseline_helpers import _answer, _task
from openinterpretability.cli.auditing.cli_score import _sibling, _write_task
from openinterpretability.core import costs as cost_tracker
from openinterpretability.core.schemas import AuditRecord

DEFAULT_WIKI = ROOT / "wiki"


def _load_sample(out: Path) -> list[dict]:
    """Load ``sample.json`` from ``out``.

    Args:
        out: Score working directory holding ``sample.json``.

    Raises:
        click.ClickException: When ``sample.json`` does not exist.
    """
    path = out / "sample.json"
    if not path.exists():
        raise click.ClickException(f"missing {path}; run `select` first")
    return json.loads(path.read_text())


def _load_records(sample: list[dict]) -> list[tuple[dict, AuditRecord]]:
    """Load the :class:`AuditRecord` for each sampled entry.

    Args:
        sample: Sample metadata dicts from ``sample.json``.
    """
    return [
        (e, AuditRecord.model_validate_json(Path(e["record_path"]).read_text())) for e in sample
    ]


def _pole_vectors(
    sample: list[dict], seed: int, sources: tuple[Path, ...], device: str
) -> dict[str, object]:
    """Build the four vector batches for ``sample`` on ``device``.

    Args:
        sample: Sample metadata dicts from ``sample.json``.
        seed: Random seed for null directions and random tokens.
        sources: Explained JSONL files supplying the held-out random-token corpus.
        device: Resolved PyTorch device name.
    """
    import torch

    _, base = load_model(device=device)
    wout = torch.stack(
        [
            signed_direction(
                base.model.layers[e["layer"]].mlp.down_proj.weight, e["neuron_idx"], e["pole"]
            )
            for e in sample
        ]
    )
    # Free the base model before reading residuals so memory stays bounded.
    del base
    gc.collect()
    empty_cache(device)
    rand_dir = torch.stack(
        [matched_random_direction(wout[i], e["slug"], seed) for i, e in enumerate(sample)]
    )
    corpus = [r["text"] for r in read_rows(sources)["held"]]
    rng = random.Random(seed)
    other = (
        rng.sample(corpus, len(sample))
        if len(corpus) >= len(sample)
        else rng.choices(corpus, k=len(sample))
    )
    return {
        "w_out": wout,
        "random_dir": rand_dir,
        "top_token": residual(
            [e["top_text"] for e in sample],
            layer=LAYER,
            positions=[e["top_token_index"] for e in sample],
            device=device,
        ),
        "random_token": residual(other, layer=LAYER, device=device),
    }


def _emit_or_import_tasks(
    records: list[tuple[dict, AuditRecord]],
    readings: dict[str, dict[str, str]],
    out: Path,
    judge_model: str,
    done: set[tuple[str, str]],
) -> tuple[list[dict], int]:
    """Emit external judge task prompts and import any completed answers.

    Args:
        records: ``(sample_entry, AuditRecord)`` pairs.
        readings: Map from unit slug to ``{arm: reading_text}``.
        out: Score working directory holding ``tasks/``.
        judge_model: External judge name recorded on imported rows.
        done: Already-scored ``(slug, arm)`` pairs to skip.
    """
    new_rows, pending = [], 0
    for entry, record in records:
        slug = entry["slug"]
        for arm in ARMS:
            if (slug, arm) in done:
                continue
            text = readings[slug][arm]
            task_path = out / "tasks" / slug / f"{arm}.task.json"
            det_path = _sibling(task_path, ".detection.json")
            fuz_path = _sibling(task_path, ".fuzzing.json")
            # Write prompts once and wait until both answer files exist.
            if not det_path.exists() or not fuz_path.exists():
                if not task_path.exists():
                    _write_task(_task(record, text), task_path)
                pending += 1
                continue
            det = _answer(DetectionAnswer, det_path).active
            fuz = _answer(FuzzingAnswer, fuz_path).correct
            new_rows.append(score_arm_answers(entry, record, arm, text, det, fuz, judge_model))
    return new_rows, pending


def _score_live(
    records: list[tuple[dict, AuditRecord]],
    readings: dict[str, dict[str, str]],
    judge_model: str,
    max_dollars: float,
    done: set[tuple[str, str]],
    scores_path: Path,
) -> tuple[int, float, bool]:
    """Run live LiteLLM judge calls up to ``max_dollars``, appending to ``scores_path``.

    Args:
        records: ``(sample_entry, AuditRecord)`` pairs.
        readings: Map from unit slug to ``{arm: reading_text}``.
        judge_model: LiteLLM model string.
        max_dollars: Hard USD ceiling; stops before starting a new pair once reached.
        done: Already-scored ``(slug, arm)`` pairs to skip.
        scores_path: JSONL file where each completed row is appended.
    """
    ensure_api_key(judge_model)
    effort = completion_kwargs(judge_model).get("reasoning_effort")
    judge = ExplanationJudge(model=judge_model, reasoning_effort=effort)
    spent = sum(float(r.get("cost_usd") or 0.0) for r in read_scores(scores_path))
    written = 0
    stopped = False
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("a") as handle:
        for entry, record in records:
            slug = entry["slug"]
            scores = record.verdict.explanation_scores
            det_win = [TaskWindow(text=w.text, tokens=w.tokens) for w in scores.detection_windows]
            fuz_win = [
                TaskWindow(text=w.text, tokens=w.tokens, highlighted=w.highlighted)
                for w in scores.fuzzing_windows
            ]
            for arm in ARMS:
                if (slug, arm) in done:
                    continue
                if spent >= max_dollars:
                    stopped = True
                    return written, spent, stopped
                # Reset per-pair cost tracking so each row records its own exact spend.
                cost_tracker.reset()
                text = readings[slug][arm]
                det = judge.detect(text, det_win).active
                fuz = judge.fuzz(text, fuz_win).correct
                pair_cost = measured_pair_cost(cost_tracker.measured().llm_calls, judge_model)
                spent += pair_cost
                row = score_arm_answers(
                    entry, record, arm, text, det, fuz, judge_model, cost=pair_cost
                )
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                written += 1
    return written, spent, stopped


@click.group()
def cli() -> None:
    """Score NLA readings on held-out detection and fuzzing windows (#8917)."""


@cli.command("select")
@click.option(
    "--wiki-dir", type=click.Path(path_type=Path), default=DEFAULT_WIKI, show_default=True
)
@click.option("--n", type=int, default=30, show_default=True, help="Maximum poles to sample.")
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--judge-model", type=str, default=None, help="Filter to one registry judge.")
@click.option("--out", type=click.Path(path_type=Path), default=SCORE_DIR, show_default=True)
def select_cmd(wiki_dir: Path, n: int, seed: int, judge_model: str | None, out: Path) -> None:
    """Select a stratified sample of VERIFIED Qwen2.5-0.5B poles below layer 16.

    Args:
        wiki_dir: Registry directory to scan.
        n: Maximum number of unique poles to select.
        seed: Random seed for within-layer ordering.
        judge_model: Optional judge filter for same-judge pairing.
        out: Output directory for ``sample.json``.
    """
    archive = load_archive_paths(wiki_dir, skip_missing=True, model=BASE_MODEL)
    entries, judge_counts = eligible_records(
        archive, model_name=BASE_MODEL, max_layer=LAYER, judge_model=judge_model
    )
    sample = stratified_sample(entries, n, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.json").write_text(json.dumps(sample, indent=2))
    click.echo(f"Eligible VERIFIED poles (<L{LAYER}): {sum(judge_counts.values())}")
    for name, count in judge_counts.most_common():
        click.echo(f"  {name}: {count}")
    click.echo(f"Selected {len(sample)} poles into {out / 'sample.json'}")


@cli.command("verbalize")
@click.option("--pilot-dir", type=click.Path(path_type=Path), default=PILOT_2X, show_default=True)
@click.option("--fraction", type=float, default=1.0, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--source", type=click.Path(path_type=Path), multiple=True)
@click.option("--device", type=str, default="auto", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=SCORE_DIR, show_default=True)
def verbalize_cmd(
    pilot_dir: Path,
    fraction: float,
    seed: int,
    source: tuple[Path, ...],
    device: str,
    out: Path,
) -> None:
    """Generate four AV readings per sampled pole and write ``readings.json``.

    Args:
        pilot_dir: Folder holding the trained ``av.<fraction>.pt`` checkpoint.
        fraction: Checkpoint fraction to load.
        seed: Random seed for null directions and random tokens.
        source: Explained JSONL files providing the held-out random-token corpus.
        device: PyTorch device (``auto``, ``cuda``, ``mps`` or ``cpu``).
        out: Score working directory holding ``sample.json``.
    """
    sample = _load_sample(out)
    target_device = resolve_device(device)
    sources = source or (DEFAULT_SOURCE,)
    vectors = _pole_vectors(sample, seed, sources, target_device)
    tok, av = load_av(fraction, out=pilot_dir, device=target_device)
    raw = {arm: verbalize(tok, av, vectors[arm]) for arm in ARMS}
    del av
    gc.collect()
    empty_cache(target_device)
    by_slug = {entry["slug"]: {arm: raw[arm][i] for arm in ARMS} for i, entry in enumerate(sample)}
    path = out / "readings.json"
    path.write_text(json.dumps(by_slug, indent=2))
    click.echo(f"Wrote {len(by_slug)} poles x {len(ARMS)} readings to {path}")


@cli.command("score")
@click.option("--judge-model", type=str, required=True, help="Judge model string.")
@click.option("--max-dollars", type=float, default=2.0, show_default=True)
@click.option("--dry-run", is_flag=True, help="Estimate calls and USD cost with no API call.")
@click.option("--emit-tasks", is_flag=True, help="Write external judge prompts and import answers.")
@click.option("--out", type=click.Path(path_type=Path), default=SCORE_DIR, show_default=True)
def score_cmd(
    judge_model: str, max_dollars: float, dry_run: bool, emit_tasks: bool, out: Path
) -> None:
    """Score the four AV reading arms on each sampled pole's held-out windows.

    Args:
        judge_model: LiteLLM or ``external/<name>`` judge model.
        max_dollars: Hard USD spending cap for live LiteLLM calls.
        dry_run: Print estimated calls, tokens and USD cost with no API call.
        emit_tasks: Write external judge prompts under ``out/tasks`` and import answers.
        out: Score working directory holding ``sample.json`` and ``readings.json``.

    Raises:
        click.ClickException: When ``readings.json`` is missing outside ``--dry-run``.
    """
    sample = _load_sample(out)
    records = _load_records(sample)
    scores_path = out / "scores.jsonl"
    done = {(r["slug"], r["arm"]) for r in read_scores(scores_path)}
    readings_path = out / "readings.json"
    readings = json.loads(readings_path.read_text()) if readings_path.exists() else {}
    # Allow --dry-run before verbalize so dollar estimates need no GPU pass.
    if dry_run:
        est = estimate_cost(records, readings, judge_model, done)
        click.echo(json.dumps(est, indent=2))
        return
    if not readings:
        raise click.ClickException(f"missing {readings_path}; run `verbalize` first")
    if emit_tasks:
        new_rows, pending = _emit_or_import_tasks(records, readings, out, judge_model, done)
        if new_rows:
            with scores_path.open("a") as handle:
                handle.writelines(json.dumps(r) + "\n" for r in new_rows)
        click.echo(
            f"Imported {len(new_rows)} rows; {pending} pairs await answers under {out / 'tasks'}"
        )
        return
    written, spent, stopped = _score_live(
        records, readings, judge_model, max_dollars, done, scores_path
    )
    status = " (stopped at --max-dollars cap)" if stopped else ""
    click.echo(f"Scored {written} pairs, total spend ${spent:.4f}{status}")


@cli.command("report")
@click.option("--out", type=click.Path(path_type=Path), default=SCORE_DIR, show_default=True)
def report_cmd(out: Path) -> None:
    """Write ``report.md`` from ``scores.jsonl`` and print the summary tables.

    Args:
        out: Score working directory holding ``scores.jsonl``.
    """
    rows = read_scores(out / "scores.jsonl")
    text = render_report(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text)
    click.echo(text)


if __name__ == "__main__":
    cli()
