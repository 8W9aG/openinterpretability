"""CLI for the controlled DeepSeek vs Groq comparison (#8112).

Each unit is scanned once. Both families get the same scan evidence and run one attempt.
The writing model uses direct API calls. The reviewing model gets a token check. Jev
scores the explanation. A primary pass gets one independent review by the other family.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import click
from agent_family_common import (
    BUDGET_USD,
    CLI,
    FAMILIES,
    MODELS,
    SCAN_TOKENS,
    SCORE_WINDOWS,
    SEED,
    UNITS_PER_MODEL,
    asked_model,
    normalize,
)
from agent_family_report import (
    arm_row,
    durability_row,
    mcnemar_exact,
    paired_row,
    record_cost,
    report_rows,
    role_rows,
    spend,
    summary_row,
)
from agent_family_runner import (
    review_submission,
    run_arm,
    run_scan,
    run_unit,
    unit_finished,
    unit_folder,
)
from agent_family_sample import sample_units, studied_neurons

__all__ = [
    "BUDGET_USD",
    "CLI",
    "FAMILIES",
    "MODELS",
    "SCAN_TOKENS",
    "SCORE_WINDOWS",
    "SEED",
    "UNITS_PER_MODEL",
    "arm_row",
    "asked_model",
    "cli",
    "durability_row",
    "mcnemar_exact",
    "normalize",
    "paired_row",
    "record_cost",
    "report_rows",
    "review_submission",
    "role_rows",
    "run_arm",
    "run_scan",
    "run_unit",
    "sample_units",
    "spend",
    "studied_neurons",
    "summary_row",
    "unit_finished",
    "unit_folder",
]


@click.group()
def cli() -> None:
    """Sample, run and report the controlled agent-family comparison."""


@cli.command()
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--sweeps", type=click.Path(path_type=Path), default=Path("data/sweeps"))
@click.option("--wiki", type=click.Path(path_type=Path), default=Path("wiki"))
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
def sample(out: Path, sweeps: Path, wiki: Path, corpus: Path) -> None:
    """Draw the fixed sample and write its manifest.

    Args:
        out: Manifest path.
        sweeps: Folder of sweep files.
        wiki: Registry root.
        corpus: Scan corpus name or path.
    """
    units = sample_units(sweeps, wiki)
    manifest = {
        "issue": 8112,
        "seed": SEED,
        "models": list(MODELS),
        "units_per_model": UNITS_PER_MODEL,
        "families": list(FAMILIES),
        "budget_usd": BUDGET_USD,
        "corpus": str(corpus),
        "scan_tokens": SCAN_TOKENS,
        "units": units,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    click.echo(f"Wrote {len(units)} units to {out}")


@cli.command()
@click.option("--manifest", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--root", type=click.Path(path_type=Path), required=True)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--budget", type=float, default=BUDGET_USD, show_default=True)
@click.option("--limit", type=int, default=0, show_default=True)
@click.option("--parallel", type=int, default=1, show_default=True)
@click.option("--device", default="auto", show_default=True)
def run(  # long-function: one run command with budget, process launch and reporting
    manifest: Path,
    root: Path,
    corpus: Path,
    budget: float,
    limit: int,
    parallel: int,
    device: str,
) -> None:
    """Run each unfinished unit, in sample order, until the batch or budget stops.

    Args:
        manifest: Sample manifest path.
        root: Experiment scratch root.
        corpus: Scan corpus.
        budget: Provider spend cap in USD.
        limit: Maximum unfinished units to run now; 0 runs all.
        parallel: Unfinished units to run at once.
        device: Torch device passed to scan, score and review commands.
    """
    data = json.loads(manifest.read_text())
    pending: list[dict] = []
    for unit in data["units"]:
        if limit and len(pending) >= limit:
            break
        unit_dir = unit_folder(root, unit)
        if unit_finished(unit_dir):
            continue
        pending.append(unit)
    while pending:
        if spend(root) >= budget:
            click.echo(f"budget reached (${spend(root):.2f} >= ${budget:.2f}); stopping")
            break
        batch = pending[:parallel]
        pending = pending[parallel:]
        if parallel == 1:
            for unit in batch:
                try:
                    run_unit(root, unit, corpus, device=device)
                except Exception as exc:  # keep other units running; a later run retries this one
                    click.echo(f"{unit['slug']}: failed: {exc}", err=True)
                else:
                    click.echo(f"{unit['slug']}: done (spent ${spend(root):.2f})")
            continue
        jobs = {
            unit["slug"]: subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "unit",
                    "--manifest",
                    str(manifest),
                    "--root",
                    str(root),
                    "--corpus",
                    str(corpus),
                    "--slug",
                    unit["slug"],
                    "--device",
                    device,
                ]
            )
            for unit in batch
        }
        for slug, job in jobs.items():
            code = job.wait()
            if code:
                click.echo(f"{slug}: failed (exit {code})", err=True)
            else:
                click.echo(f"{slug}: done (spent ${spend(root):.2f})")


@cli.command()
@click.option("--manifest", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--root", type=click.Path(path_type=Path), required=True)
@click.option("--corpus", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--slug", required=True)
@click.option("--device", default="auto", show_default=True)
def unit(manifest: Path, root: Path, corpus: Path, slug: str, device: str) -> None:
    """Run one unit in its own process.

    Args:
        manifest: Sample manifest path.
        root: Experiment scratch root.
        corpus: Scan corpus.
        slug: Unit slug from the manifest.
        device: Torch device passed to scan, score and review commands.
    """
    data = json.loads(manifest.read_text())
    found = next(unit for unit in data["units"] if unit["slug"] == slug)
    run_unit(root, found, corpus, device=device)


@cli.command()
@click.option("--manifest", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--root", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def report(manifest: Path, root: Path, out: Path) -> None:
    """Write the paper's results rows.

    Args:
        manifest: Sample manifest path.
        root: Experiment scratch root.
        out: ``results.jsonl`` output path.
    """
    data = json.loads(manifest.read_text())
    rows = report_rows(data, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    click.echo(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    cli()
