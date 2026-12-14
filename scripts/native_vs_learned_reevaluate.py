"""The GPT-2 arms of papers/native-vs-learned/ under today's protocol (issue #3769, part 3).

The transcoder baseline judged its 40 live latents and 40 positive poles under protocol
0.7. This script measures each record's stored probes again under today's
``ReviewPolicy()``, with the calls that ``open-interpretability reevaluate`` makes. It
makes no LLM call and writes no registry record. It writes one row per unit:

    uv run python scripts/native_vs_learned_reevaluate.py \
        --out docs/analyses/transcoder-baseline-reevaluated.jsonl

``scripts/native_vs_learned.py`` reads the rows for the paper's re-evaluated shares.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

TRANSCODER_ROWS = Path("docs/analyses/transcoder-baseline.jsonl")
ARMS = ("latent", "positive_pole")  # the paper's two GPT-2 arms. The pilot's neuron poles aren't.


def audited(rows: list[dict]) -> list[dict]:
    """The rows of the paper's two GPT-2 arms that name a record.

    Args:
        rows: Rows loaded from ``transcoder-baseline.jsonl``.
    """
    return [r for r in rows if r["arm"] in ARMS and "record" in r]


def outcome_row(row: dict, before, after) -> dict:
    """One unit's verdict before and after, as one output row.

    Args:
        row: The unit's row from ``transcoder-baseline.jsonl``.
        before: The stored ``VerificationVerdict``.
        after: The ``VerificationVerdict`` under today's policy.
    """
    metrics = after.metrics
    return {
        "arm": row["arm"], "unit": row["unit"], "record": row["record"],
        "protocol_before": before.policy.protocol_version, "verdict_before": before.status,
        "protocol_after": after.policy.protocol_version, "verdict_after": after.status,
        "failed_gates_after": sorted(g for g, ok in metrics.gates.items() if not ok),
        "balanced_accuracy_after": metrics.balanced_accuracy,
        "confound_baseline_after": metrics.confound_baseline,
    }  # fmt: skip


def reevaluate(record_path: Path, device: str, dtype: str):
    """The stored and the re-measured verdict of one record.

    Args:
        record_path: Path of the audit record.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32``.
    """
    from openinterpretability.agents.reviewer import evaluate_submission, probes_from_verdict
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.schemas import AuditRecord

    old = AuditRecord.model_validate_json(record_path.read_text(encoding="utf-8"))
    runner = _load_unit_runner(old.submission.identifier, device, dtype)
    probes = probes_from_verdict(old.verdict)
    new = evaluate_submission(old.submission, runner, probes, old.verdict.reviewer_agent_model,
                              wire=False)  # fmt: skip
    return old.verdict, new


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", default="float32", show_default=True)
def main(out: Path, device: str, dtype: str) -> None:
    """Re-measure every record of the two arms, and append one row per unit.

    A unit that ``out`` has already is skipped, so a stopped run continues.

    Args:
        out: JSONL path to append the output rows to.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32``.
    """
    from openinterpretability import runner_cache

    runner_cache.keep()  # one GPT-2 load for every record
    rows = [json.loads(line) for line in TRANSCODER_ROWS.open(encoding="utf-8")]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["record"] for line in out.read_text(encoding="utf-8").splitlines()}
    for row in audited(rows):
        if row["record"] in done:
            continue
        before, after = reevaluate(Path(row["record"]), device, dtype)
        result = outcome_row(row, before, after)
        click.echo(f"{row['unit']}: {result['verdict_before']} -> {result['verdict_after']}")
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
