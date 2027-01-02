"""Explanation scores of the untrained-model null's units (issue #5758).

Heap et al. find that detection and fuzzing scores of SAE latents are about the same on
trained and random Pythia models (``docs/literature/random-transformers-autointerp.md``).
This script asks the same of the 40 GPT-2 poles of ``docs/analyses/untrained-null.md``:
does ``open-interpretability score`` separate the trained arm from the random arm?

The study's unit directories are not kept, so ``emit`` scans each unit again on its arm's
weights, as ``untrained_null.py scan`` did. It then builds the submission that ``score``
reads, from the scan and the row's explanation. Last, it writes the scoring task and the
two judge prompts. The judge prompts name GPT-2 only, so a judge is not told the arm.

    uv run python scripts/untrained_scores.py emit --work-dir WORK_DIR --device cuda
    # one explanation-judge answers each score.detection.prompt.md and score.fuzzing.prompt.md
    uv run python scripts/untrained_scores.py collect --work-dir WORK_DIR \\
        --judge-model external/claude-haiku-5-5 --device cuda
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent))

import untrained_null as un  # noqa: E402  (imports the CLI modules in their order)

ROWS = Path("docs/analyses/untrained-null.jsonl")
OUT = Path("docs/analyses/untrained-scores")
WINDOW_SEED = 5758  # the held-out windows of every unit
RESAMPLES = 2000  # bootstrap resamples of each AUROC interval
# The value of each score in one ExplanationScores, as a JSON path. ``None`` when absent.
SCORES = {
    "detection": ("detection", "balanced_accuracy"),
    "fuzzing": ("fuzzing", "balanced_accuracy"),
    "embedding": ("embedding_auroc",),
}


def load_rows(path: Path) -> list[dict]:
    """The study's rows, one per unit.

    Args:
        path: The JSON Lines file of the study.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def submission_from(evidence, explanation: str):
    """The submission that ``score`` reads, from a scan and an explanation.

    It holds only what the score draws on. That is the unit, the explanation and the peak.
    It is also the top examples, which the held-out windows leave out, and the first-token
    floor.

    Args:
        evidence: The unit's ``ScanEvidence``.
        explanation: The explanation to score.
    """
    from openinterpretability.core.schemas import NeuronAuditSubmission

    peak = max((e.max_activation for e in evidence.top_examples), default=0.0) or None
    return NeuronAuditSubmission.model_construct(
        identifier=evidence.identifier,
        natural_language_explanation=explanation,
        max_activation=peak,
        top_examples=list(evidence.top_examples),
        first_token_floor=evidence.first_token_floor,
        head_profile=evidence.head_profile,
        dictionary_profile=evidence.dictionary_profile,
        superposition_profile=evidence.superposition_profile,
        claim="detector",
    )


def score_value(scores: dict, name: str) -> float | None:
    """One score of an ExplanationScores JSON, or ``None`` when it has none.

    Args:
        scores: The ExplanationScores, as a dict.
        name: A key of ``SCORES``.
    """
    value = scores
    for key in SCORES[name]:
        if not isinstance(value, dict) or value.get(key) is None:
            return None
        value = value[key]
    return value


def auroc_interval(trained: list[float], untrained: list[float], seed: int = 0) -> dict:
    """AUROC of a score for trained over untrained, with a percentile bootstrap 95% interval.

    Each arm is resampled on its own, so each resample keeps both arms.

    Args:
        trained: The score of each trained unit.
        untrained: The score of each untrained unit.
        seed: Seed of the resamples.
    """
    from openinterpretability.harness.explanation_scores import auroc

    def area(t: list[float], u: list[float]) -> float:
        """The AUROC of ``t`` over ``u``.

        Args:
            t: Trained scores, labelled positive.
            u: Untrained scores, labelled negative.
        """
        return auroc(t + u, [True] * len(t) + [False] * len(u))

    rng = random.Random(seed)
    draws = sorted(
        area(rng.choices(trained, k=len(trained)), rng.choices(untrained, k=len(untrained)))
        for _ in range(RESAMPLES)
    )
    low, high = draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]
    return {"auroc": area(trained, untrained), "interval": [low, high]}


def summarise(rows: list[dict]) -> dict:
    """Per score: each arm's mean and median, and the AUROC of trained over untrained.

    Args:
        rows: One row per unit, with ``arm`` and one value per score (``None`` when absent).
    """
    from statistics import mean, median

    table: dict[str, dict] = {}
    for name in [*SCORES, "balanced_accuracy"]:
        arms = {
            arm: [r[name] for r in rows if r["arm"] == arm and r.get(name) is not None]
            for arm in un.ARMS
        }
        entry: dict = {
            arm: {"n": len(v), "mean": mean(v), "median": median(v)} if v else {"n": 0}
            for arm, v in arms.items()
        }
        if all(arms.values()):
            entry |= auroc_interval(arms["trained"], arms["untrained"])
        table[name] = entry
    return table


@click.group()
def cli() -> None:
    """Explanation scores of the untrained-model null (docs/analyses/untrained-scores.md)."""


@cli.command()
@click.option("--rows", "rows_file", default=ROWS, type=click.Path(exists=True, path_type=Path))
@click.option("--work-dir", required=True, type=click.Path(path_type=Path))
@click.option("--unit", "names", multiple=True, help="Default: every unit with no task yet.")
@click.option("--device", default="auto", show_default=True)
def emit(rows_file, work_dir, names, device):
    """Scan each unit again and write its scoring task and judge prompts.

    Args:
        rows_file: The study's rows.
        work_dir: Where each unit's directory goes.
        names: Unit names to emit, or empty for all units with no task yet.
        device: Torch device name or ``"auto"``.
    """
    from openinterpretability.cli.auditing.cli_score_helpers import _draw_task, _write_task
    from openinterpretability.scans.evidence import ScanRequest, scan_evidence

    for row in load_rows(rows_file):
        task_file = work_dir / row["name"] / "score.task.json"
        if (names and row["name"] not in names) or (not names and task_file.exists()):
            continue
        # Scan as untrained_null.py scan did, so the peak and the top examples that the
        # held-out windows leave out are the study's. Then draw the windows with the defaults
        # of `open-interpretability score`, so the scores compare with the registry's.
        run = un.runner(row["arm"], device, un.INIT_SEED)
        request = ScanRequest(
            model_name=un.MODEL,
            layer=row["layer"],
            neuron=row["neuron"],
            pole="positive",
            corpus=un.CORPUS,
            max_tokens=un.MAX_TOKENS,
            dtype="float32",
            window_tokens=un.window(),
        )
        submission = submission_from(scan_evidence(run, request), row["explanation"])
        task = _draw_task(run, submission, un.CORPUS, WINDOW_SEED, 32, 5, 5, 4000)
        _write_task(task, task_file)


@cli.command()
@click.option("--rows", "rows_file", default=ROWS, type=click.Path(exists=True, path_type=Path))
@click.option("--work-dir", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--judge-model", required=True, help="Who answered the judge prompts.")
@click.option("--out", default=OUT, type=click.Path(path_type=Path), help="Stem of the outputs.")
@click.option("--device", default="auto", show_default=True)
def collect(rows_file, work_dir, judge_model, out, device):
    """Score each answered task, and write the rows (.jsonl) and the summary (.json).

    Args:
        rows_file: The study's rows.
        work_dir: Where each unit's directory is.
        judge_model: The judges' model, as recorded.
        out: Path stem of the outputs.
        device: Torch device name or ``"auto"``.
    """
    import openinterpretability.cli as oi_cli
    from openinterpretability.cli.auditing.cli_score import _score_answers
    from openinterpretability.harness.explanation_scores import DEFAULT_EMBEDDING_MODEL

    rows = []
    for row in load_rows(rows_file):
        unit_dir = work_dir / row["name"]
        scored = unit_dir / "score.scores.json"
        if not scored.exists():
            # The score measures the windows again on the unit's model. The identifier names
            # trained GPT-2 in both arms, so give it the arm's weights instead.
            oi_cli._load_unit_runner = lambda *_, arm=row["arm"]: un.runner(
                arm, device, un.INIT_SEED
            )
            task_file = unit_dir / "score.task.json"
            scores = _score_answers(task_file, judge_model, DEFAULT_EMBEDDING_MODEL, "auto", "")
            scored.write_text(scores.model_dump_json(indent=2))
        values = json.loads(scored.read_text())
        rows.append(
            {k: row[k] for k in ("name", "arm", "layer", "neuron", "outcome", "balanced_accuracy")}
            | {name: score_value(values, name) for name in SCORES}
            | {"active_windows": values["active_windows"], "judge_model": judge_model}
        )
    out.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out.with_suffix(".json").write_text(json.dumps(summarise(rows), indent=1) + "\n")
    click.echo(json.dumps(summarise(rows), indent=1))


if __name__ == "__main__":
    cli()
