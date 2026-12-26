"""Build the 200-unit joint test table for latent class analysis (#15706, #9057).

Reproduce end to end:

    uv run python scripts/joint_test_table.py run --work-dir WORK_DIR --device auto
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click

sys.path.insert(0, str(Path(__file__).parent))

from joint_test_judge import DEFAULT_WORKERS, run_judges  # noqa: E402
from joint_test_measure import run_measure_windows, run_steering  # noqa: E402
from joint_test_sample import build_manifest, run_sisters  # noqa: E402
from joint_test_schema import (  # noqa: E402
    CORPUS_PATH,
    JUDGE_MODEL,
    MIN_COVERAGE,
    OUT_STEM,
    SCHEMA_PATH,
    HeldOutScoreResult,
    JointTestRow,
    ProbeResult,
    SisterTransferResult,
    summarise_table,
    write_schema,
)
from joint_test_scoring import (  # noqa: E402
    compute_embeddings,
    score_simulation,
    score_steering_unit,
    score_window_set,
)

import openinterpretability.cli  # noqa: F401, E402


def _check_coverage(coverage: dict[str, dict[str, Any]]) -> None:
    """Verify every primary test covers at least :data:`MIN_COVERAGE` of the sample.

    Args:
        coverage: Per-metric coverage dictionary from :func:`summarise_table`.

    Raises:
        click.ClickException: If any primary test falls below :data:`MIN_COVERAGE`.
    """
    primary = (
        "probe_verdict",
        "simulation_window_ba",
        "own_detection_ba",
        "steering_concept_rate",
        "sister_search",
        "transfer_detection_ba",
    )
    low = [
        f"{name}={coverage[name]['fraction']:.1%}"
        for name in primary
        if coverage[name]["fraction"] < MIN_COVERAGE
    ]
    if low:
        raise click.ClickException(
            f"coverage below {MIN_COVERAGE:.0%} on primary tests: {', '.join(low)}"
        )


def _sister_result(sis_meta: dict[str, Any], tr: dict[str, Any]) -> SisterTransferResult:
    """Combine sister-search metadata and transfer scores into one model.

    Args:
        sis_meta: Sister-search metadata dictionary.
        tr: Transfer scoring dictionary from :func:`score_window_set`.

    Returns:
        Validated :class:`SisterTransferResult`.
    """
    return SisterTransferResult(
        **sis_meta,
        detection_ba=tr["detection_ba"],
        detection_tpr=tr["detection_tpr"],
        detection_specificity=tr["detection_specificity"],
        fuzzing_ba=tr["fuzzing_ba"],
        embedding_auroc=tr["embedding_auroc"],
        active_windows=tr["active_windows"],
        candidate_windows=tr["candidate_windows"],
        judge_model=JUDGE_MODEL,
    )


def _assemble_row(
    u: dict[str, Any],
    sis_meta: dict[str, Any],
    udir: Path,
    emb: dict[tuple[str, str], float | None],
) -> JointTestRow:
    """Build one validated :class:`JointTestRow` from per-unit files in ``udir``.

    Args:
        u: Manifest unit entry.
        sis_meta: Sister-search metadata dictionary for this unit.
        udir: Per-unit working folder.
        emb: Pre-computed embedding AUROC mapping.

    Returns:
        Validated :class:`JointTestRow`.
    """
    uid = u["unit_id"]
    # Combine all four independent test results into one schema-validated row per unit.
    own = json.loads((udir / "own.windows.json").read_text(encoding="utf-8"))
    sis_bundle = json.loads((udir / "sister.windows.json").read_text(encoding="utf-8"))
    own_sc = score_window_set(
        own, udir / "own.detection.json", udir / "own.fuzzing.json", emb.get((uid, "own"))
    )
    tr_sc = score_window_set(
        sis_bundle,
        udir / "transfer.detection.json",
        udir / "transfer.fuzzing.json",
        emb.get((uid, "transfer")),
    )
    fields = (
        "unit_id",
        "arm",
        "source",
        "model",
        "init_seed",
        "layer",
        "layer_half",
        "neuron",
        "pole",
        "record_path",
        "explanation",
    )
    return JointTestRow(
        **{k: u[k] for k in fields},
        max_activation=float(own["max_activation"]),
        first_token_floor=bool(own["first_token_floor"]),
        probe=ProbeResult(**u["probe"]),
        simulation=score_simulation(own, udir / "sim.json"),
        own_score=HeldOutScoreResult(**own_sc),
        steering=score_steering_unit(udir),
        sister_transfer=_sister_result(sis_meta, tr_sc),
    )


def collect_table(
    manifest: Sequence[dict[str, Any]],
    sisters: dict[str, dict[str, Any]],
    work_dir: Path,
    *,
    out_stem: Path = OUT_STEM,
    schema_path: Path = SCHEMA_PATH,
    embed_fn: Callable[[str, Sequence[str]], Any] | None = None,
    enforce_coverage: bool = True,
) -> tuple[list[JointTestRow], dict[str, Any]]:
    """Assemble, validate, and write the joint test table, summary, and JSON Schema.

    Args:
        manifest: Unit manifest list.
        sisters: Sister-search metadata keyed by ``unit_id``.
        work_dir: Working directory holding per-unit measurement and judge outputs.
        out_stem: Output path stem for ``.jsonl`` and ``.json`` files.
        schema_path: Destination JSON Schema file path.
        embed_fn: Optional embedding callable for tests.
        enforce_coverage: Raise ``ClickException`` if any primary test covers < 90% of units.

    Returns:
        Tuple ``(rows, summary_dict)``.
    """
    emb = compute_embeddings(manifest, work_dir, embed_fn=embed_fn)
    rows = [
        _assemble_row(u, sisters[u["unit_id"]], work_dir / u["unit_id"], emb)
        for u in sorted(manifest, key=lambda x: x["unit_id"])
    ]
    summary = summarise_table(rows)
    if enforce_coverage:
        _check_coverage(summary["coverage"])
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    out_stem.with_suffix(".jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8"
    )
    out_stem.with_suffix(".json").write_text(_format_summary_json(summary), encoding="utf-8")
    write_schema(schema_path)
    return rows, summary


def _format_mapping(mapping: dict[str, Any], indent: str) -> list[str]:
    """Render a one-level dictionary with compact JSON values.

    Args:
        mapping: Dictionary whose values serialize on one line each.
        indent: Leading whitespace prefix for each entry.

    Returns:
        Formatted lines without enclosing braces.
    """
    items = list(mapping.items())
    return [
        f'{indent}"{k}": {json.dumps(v)}{"," if i + 1 < len(items) else ""}'
        for i, (k, v) in enumerate(items)
    ]


def _format_summary_json(summary: dict[str, Any]) -> str:
    """Format ``summary`` cleanly with compact leaf dicts so the file stays under 500 lines.

    Args:
        summary: Summary dictionary from :func:`summarise_table`.

    Returns:
        Formatted JSON string ending with a newline.
    """
    lines = ["{"]
    # Render leaf dicts on single lines so the summary JSON stays compact and readable.
    items = list(summary.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i + 1 < len(items) else ""
        if k == "strata":
            lines.append(f'  "{k}": {{')
            s_items = list(v.items())
            for si, (sk, sv) in enumerate(s_items):
                lines.append(f'    "{sk}": {{')
                lines.extend(_format_mapping(sv, "      "))
                lines.append(f"    }}{',' if si + 1 < len(s_items) else ''}")
            lines.append(f"  }}{comma}")
        elif isinstance(v, dict):
            lines.append(f'  "{k}": {{')
            lines.extend(_format_mapping(v, "    "))
            lines.append(f"  }}{comma}")
        else:
            lines.append(f'  "{k}": {json.dumps(v)}{comma}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _load_manifest(work_dir: Path) -> list[dict[str, Any]]:
    """Read ``manifest.json`` from ``work_dir``.

    Args:
        work_dir: Study working directory.

    Returns:
        List of manifest unit entries.
    """
    return json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))


@click.group()
def cli() -> None:
    """Joint test table over 200 GPT-2 units for latent class analysis (#15706)."""


@cli.command()
@click.option("--work-dir", required=True, type=click.Path(path_type=Path))
def sample(work_dir: Path) -> None:
    """Build the 200-unit blinded sample manifest in ``work_dir/manifest.json``.

    Args:
        work_dir: Working directory for intermediate study files.
    """
    units = build_manifest(work_dir / "manifest.json")
    click.echo(f"Wrote {len(units)} units to {work_dir / 'manifest.json'}")


@cli.command()
@click.option("--work-dir", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--device", default="auto", show_default=True)
@click.option("--corpus", default=CORPUS_PATH, type=click.Path(exists=True, path_type=Path))
def sisters(work_dir: Path, device: str, corpus: Path) -> None:
    """Run sister search for both trained and untrained arms.

    Args:
        work_dir: Working directory holding ``manifest.json``.
        device: Torch device name or ``"auto"``.
        corpus: Corpus JSONL path.
    """
    res = run_sisters(
        _load_manifest(work_dir), work_dir / "sisters.json", device=device, corpus_path=corpus
    )
    click.echo(f"Recorded {len(res)} sister matches in {work_dir / 'sisters.json'}")


@cli.command()
@click.option("--work-dir", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--device", default="auto", show_default=True)
@click.option("--corpus", default=CORPUS_PATH, type=click.Path(exists=True, path_type=Path))
def measure(work_dir: Path, device: str, corpus: Path) -> None:
    """Measure held-out windows and uniform steering samples for all 200 units.

    Args:
        work_dir: Working directory holding ``manifest.json`` and ``sisters.json``.
        device: Torch device name or ``"auto"``.
        corpus: Corpus JSONL path.
    """
    manifest = _load_manifest(work_dir)
    sis = json.loads((work_dir / "sisters.json").read_text(encoding="utf-8"))
    run_measure_windows(manifest, sis, work_dir, device=device, corpus_path=corpus)
    run_steering(manifest, work_dir, device=device)


@cli.command()
@click.option("--work-dir", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--workers", default=DEFAULT_WORKERS, show_default=True, type=int)
def judge(work_dir: Path, workers: int) -> None:
    """Run blinded DeepSeek Flash judge prompts for simulation, scores, steering, and transfer.

    Args:
        work_dir: Working directory holding measured windows and steering tasks.
        workers: Maximum concurrent API calls.
    """
    done, failed = run_judges(_load_manifest(work_dir), work_dir, workers=workers)
    click.echo(f"Judge calls complete: {done} done, {failed} failed")


@cli.command()
@click.option("--work-dir", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", "out_stem", default=OUT_STEM, type=click.Path(path_type=Path))
@click.option("--schema-out", default=SCHEMA_PATH, type=click.Path(path_type=Path))
def collect(work_dir: Path, out_stem: Path, schema_out: Path) -> None:
    """Collect, validate, and write the joint test table, summary, and JSON Schema.

    Args:
        work_dir: Working directory holding all measurement and judge outputs.
        out_stem: Stem path for output ``.jsonl`` and ``.json``.
        schema_out: Destination JSON Schema file path.
    """
    manifest = _load_manifest(work_dir)
    sis = json.loads((work_dir / "sisters.json").read_text(encoding="utf-8"))
    rows, summary = collect_table(
        manifest, sis, work_dir, out_stem=out_stem, schema_path=schema_out
    )
    click.echo(f"Wrote {len(rows)} rows to {out_stem.with_suffix('.jsonl')}")
    click.echo(json.dumps(summary["coverage"], indent=2))


@cli.command()
@click.option("--out", default=SCHEMA_PATH, type=click.Path(path_type=Path))
def schema(out: Path) -> None:
    """Export the JSON Schema of :class:`JointTestRow` to ``out``.

    Args:
        out: Destination JSON Schema path.
    """
    click.echo(f"Wrote {write_schema(out)}")


@cli.command()
@click.option("--work-dir", required=True, type=click.Path(path_type=Path))
@click.option("--device", default="auto", show_default=True)
@click.option("--workers", default=DEFAULT_WORKERS, show_default=True, type=int)
@click.option("--corpus", default=CORPUS_PATH, type=click.Path(exists=True, path_type=Path))
@click.option("--out", "out_stem", default=OUT_STEM, type=click.Path(path_type=Path))
@click.option("--schema-out", default=SCHEMA_PATH, type=click.Path(path_type=Path))
def run(
    work_dir: Path,
    device: str,
    workers: int,
    corpus: Path,
    out_stem: Path,
    schema_out: Path,
) -> None:
    """Run every stage end to end: sample, sisters, measure, judge, and collect.

    Args:
        work_dir: Working directory for resumable per-unit artifacts.
        device: Torch device name or ``"auto"``.
        workers: Maximum concurrent DeepSeek API calls.
        corpus: Corpus JSONL path.
        out_stem: Output path stem for ``.jsonl`` and ``.json``.
        schema_out: Destination JSON Schema file path.
    """
    manifest_path = work_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else build_manifest(manifest_path)
    )
    sis = run_sisters(manifest, work_dir / "sisters.json", device=device, corpus_path=corpus)
    run_measure_windows(manifest, sis, work_dir, device=device, corpus_path=corpus)
    run_steering(manifest, work_dir, device=device)
    run_judges(manifest, work_dir, workers=workers)
    rows, summary = collect_table(
        manifest, sis, work_dir, out_stem=out_stem, schema_path=schema_out
    )
    click.echo(f"Wrote {len(rows)} rows to {out_stem.with_suffix('.jsonl')}")
    click.echo(json.dumps(summary["coverage"], indent=2))


if __name__ == "__main__":
    cli()
