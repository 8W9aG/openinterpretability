"""Every transfer study of papers/explanations-across-models/ under today's protocol (#3817).

A transfer study (``audit --sister-of``) tests a source pole's VERIFIED explanation on a
pole of another model. The studies ran under protocols 0.8 to 0.12. This script measures
each record's stored probes again under today's ``ReviewPolicy()``. It uses the calls that
``open-interpretability reevaluate`` makes, so that one rule judges every study. It makes
no LLM call and writes no registry record. It writes one row per record:

    uv run python scripts/explanation_transfer_reevaluate.py --device cuda \\
        --out docs/analyses/explanation-transfer-reevaluated.jsonl

A row names its record, so a reader can find it in ``wiki/experiments/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

EXPERIMENTS = Path("wiki/experiments")
RECORDS = "*/L*/N*/*.json"  # <model>/L<layer>/N<neuron>-<pole>/<experiment>.json


def transfer_records(root: Path) -> list[tuple[Path, dict]]:
    """The records under ``root`` that name a source pole and have a verdict.

    The list is in model order, then in path order, so that each model loads once.

    Args:
        root: Directory of the registry's experiment records.
    """
    found = []
    for path in sorted(root.glob(RECORDS)):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["submission"].get("sister_of") and data.get("verdict"):
            found.append((path, data))
    return sorted(found, key=lambda item: (item[1]["submission"]["identifier"]["model_name"],
                                           str(item[0])))  # fmt: skip


def outcome_row(path: Path, root: Path, submission, before, after, dtype: str) -> dict:
    """One transfer study's verdict before and after, as one output row.

    Args:
        path: Path of the study's record.
        root: Directory of the registry's experiment records.
        submission: The record's ``NeuronAuditSubmission``.
        before: The stored ``VerificationVerdict``.
        after: The ``VerificationVerdict`` under today's policy.
        dtype: Weight precision of the re-measurement, such as ``float32``.
    """
    source, source_experiment = submission.sister_of.rsplit("/", 1)
    metrics = after.metrics
    return {
        "source": source, "source_experiment": source_experiment,
        "pole": path.parent.relative_to(root).as_posix(), "experiment": path.stem,
        "model": submission.identifier.model_name, "record": path.as_posix(),
        "protocol_before": before.policy.protocol_version, "verdict_before": before.status,
        "balanced_accuracy_before": before.metrics.balanced_accuracy,
        "protocol_after": after.policy.protocol_version, "verdict_after": after.status,
        "failed_gates_after": sorted(g for g, ok in metrics.gates.items() if not ok),
        "balanced_accuracy_after": metrics.balanced_accuracy,
        "confound_baseline_after": metrics.confound_baseline, "dtype": dtype,
    }  # fmt: skip


def reevaluate(record, runner):
    """The record's verdict, re-measured under today's policy.

    Args:
        record: The study's ``AuditRecord``.
        runner: The ``NeuronHookRunner`` of the record's model.
    """
    from openinterpretability.agents.reviewer import evaluate_submission, probes_from_verdict

    probes = probes_from_verdict(record.verdict)
    return evaluate_submission(record.submission, runner, probes,
                               record.verdict.reviewer_agent_model, wire=False)  # fmt: skip


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", default="float32", show_default=True)
def main(out: Path, device: str, dtype: str) -> None:
    """Re-measure every transfer study, and append one row per record.

    A record that ``out`` has already is skipped, so a stopped run continues. The records
    come in model order, and only one model is in memory at a time.

    Args:
        out: JSONL path to append the output rows to.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32``.
    """
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.schemas import AuditRecord

    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["record"] for line in out.read_text(encoding="utf-8").splitlines()}
    model, runner = None, None
    for path, _ in transfer_records(EXPERIMENTS):
        if path.as_posix() in done:
            continue
        record = AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
        ident = record.submission.identifier
        if ident.model_name != model:
            runner = None  # release the last model before the next one loads
            model, runner = ident.model_name, _load_unit_runner(ident, device, dtype)
        after = reevaluate(record, runner)
        result = outcome_row(path, EXPERIMENTS, record.submission, record.verdict, after,
                             dtype)  # fmt: skip
        click.echo(f"{result['pole']}: {result['verdict_before']} -> {result['verdict_after']}")
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
