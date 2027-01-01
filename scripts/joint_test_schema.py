"""Row schema and summary statistics for the joint test table (issue #15706).

Defines :class:`JointTestRow` and writes its JSON Schema to
``schema/joint-test-table-0.1.json``. Computes per-test coverage, stratum
summaries, and trained-versus-untrained separation for ``#9057``.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MODEL = "openai-community/gpt2"
TRAINED_SISTER_MODEL = "Qwen/Qwen2.5-0.5B"
UNTRAINED_SISTER_SEED = 2
SAMPLE_SEED = 15706
WINDOW_SEED = 15706
REGISTRY_PER_HALF = 60
EARLY_LAYERS = range(0, 6)
WINDOW_TOKENS = 32
MAX_WINDOWS = 4000
QUANTILES = 5
PER_QUANTILE = 5
SIM_PER_QUANTILE = 3
ACTIVE_FRACTION = 0.25
MIN_COVERAGE = 0.90
JUDGE_PROVIDER = "deepseek"
JUDGE_MODEL = "deepseek-flash"
CORPUS_PATH = Path("corpus.jsonl")
UNTRAINED_RUN_FILES = (
    (Path("docs/analyses/untrained-null.jsonl"), 0, "untrained-null-3202"),
    (Path("docs/analyses/untrained-null-3794.jsonl"), 1, "untrained-null-3794"),
)
SCHEMA_PATH = Path("schema/joint-test-table-0.1.json")
OUT_STEM = Path("docs/analyses/joint-test-table")
TABLE_VERSION = "0.1"


class StrictRow(BaseModel):
    """Base Pydantic model that rejects unexpected fields."""

    model_config = ConfigDict(extra="forbid")


class ProbeResult(StrictRow):
    """Stored probe-review verdict and metrics for one unit."""

    verdict: Literal["VERIFIED", "NEEDS_REVISION", "REJECTED"]
    standing: str = Field(description="Canonical standing in the registry or study outcome.")
    verified: bool
    balanced_accuracy: float | None = None
    specificity: float | None = None
    sensitivity: float | None = None


class SimulationResult(StrictRow):
    """Per-token simulation score on balanced held-out windows."""

    pearson: float | None = Field(
        default=None, description="Per-token Pearson r across all non-skipped tokens."
    )
    spearman: float | None = Field(
        default=None, description="Window-peak Spearman rho across all simulation windows."
    )
    window_auroc: float | None = None
    window_balanced_accuracy: float | None = None
    n_windows: int
    n_active_windows: int
    n_predicted_tokens: int
    judge_model: str


class HeldOutScoreResult(StrictRow):
    """Held-out detection, fuzzing, and embedding scores on one pole."""

    detection_ba: float | None = None
    detection_tpr: float | None = None
    detection_specificity: float | None = None
    fuzzing_ba: float | None = None
    fuzzing_tpr: float | None = None
    fuzzing_specificity: float | None = None
    embedding_auroc: float | None = None
    active_windows: int
    candidate_windows: int
    judge_model: str


class SteeringResult(StrictRow):
    """Blinded steering concept rate, KL divergence, and fluency readings."""

    baseline_rate: float | None = None
    ablated_rate: float | None = None
    clamped_rates: list[float | None]
    control_rates: list[float | None]
    prompted_rate: float | None = None
    best_clamped_rate: float | None = None
    lift_over_baseline: float | None = None
    lift_over_control: float | None = None
    unit_kl: list[float]
    control_kl: list[float]
    fluency_baseline: float | None = None
    fluency_clamped: list[float | None]
    fluency_control: list[float | None]
    n_texts: int
    judge_model: str


class SisterTransferResult(StrictRow):
    """Sister-search match statistics and held-out explanation transfer scores."""

    sister_model: str
    sister_init_seed: int | None = None
    sister_layer: int
    sister_neuron: int
    sister_pole: Literal["positive", "negative"]
    pearson: float
    back_pearson: float
    rotated_ref: float
    above_rotated: bool
    is_mutual: bool
    is_sister: bool
    detection_ba: float | None = None
    detection_tpr: float | None = None
    detection_specificity: float | None = None
    fuzzing_ba: float | None = None
    embedding_auroc: float | None = None
    active_windows: int
    candidate_windows: int
    judge_model: str


class JointTestRow(StrictRow):
    """One unit's row in ``docs/analyses/joint-test-table.jsonl`` (#15706)."""

    schema_version: str = TABLE_VERSION
    unit_id: str = Field(description="Opaque blinded unit identifier, j000 through j199.")
    arm: Literal["trained", "untrained"]
    source: str = Field(description="Sample source: untrained-null run or gpt2-registry.")
    model: str
    init_seed: int | None = Field(
        default=None, description="Random-init weight seed for the untrained arm, else null."
    )
    layer: int
    layer_half: Literal["early", "late"]
    neuron: int
    pole: Literal["positive", "negative"]
    record_path: str | None = None
    explanation: str
    max_activation: float
    first_token_floor: bool
    probe: ProbeResult
    simulation: SimulationResult | None = None
    own_score: HeldOutScoreResult | None = None
    steering: SteeringResult | None = None
    sister_transfer: SisterTransferResult | None = None


def schema_dict() -> dict:
    """Return the JSON Schema dictionary of :class:`JointTestRow`.

    Returns:
        JSON Schema mapping generated by Pydantic.
    """
    return JointTestRow.model_json_schema()


def write_schema(path: Path = SCHEMA_PATH) -> Path:
    """Write the JSON Schema of :class:`JointTestRow` to ``path``.

    Args:
        path: Output JSON Schema file path.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_coverage(rows: list[JointTestRow]) -> dict[str, dict[str, float | int]]:
    """Return non-null counts and coverage fractions for every test in ``rows``.

    Args:
        rows: Validated joint-test table rows.

    Returns:
        Mapping from test metric name to count and fraction of rows with a value.
    """
    n = len(rows)
    # Count non-null results per metric so collect can verify the 90% coverage floor.
    checks = {
        "probe_verdict": [r.probe.verdict is not None for r in rows],
        "simulation_window_ba": [
            bool(r.simulation and r.simulation.window_balanced_accuracy is not None) for r in rows
        ],
        "simulation_pearson": [
            bool(r.simulation and r.simulation.pearson is not None) for r in rows
        ],
        "own_detection_ba": [
            bool(r.own_score and r.own_score.detection_ba is not None) for r in rows
        ],
        "own_fuzzing_ba": [bool(r.own_score and r.own_score.fuzzing_ba is not None) for r in rows],
        "own_embedding_auroc": [
            bool(r.own_score and r.own_score.embedding_auroc is not None) for r in rows
        ],
        "steering_concept_rate": [
            bool(r.steering and r.steering.best_clamped_rate is not None) for r in rows
        ],
        "sister_search": [r.sister_transfer is not None for r in rows],
        "transfer_detection_ba": [
            bool(r.sister_transfer and r.sister_transfer.detection_ba is not None) for r in rows
        ],
        "transfer_fuzzing_ba": [
            bool(r.sister_transfer and r.sister_transfer.fuzzing_ba is not None) for r in rows
        ],
        "transfer_embedding_auroc": [
            bool(r.sister_transfer and r.sister_transfer.embedding_auroc is not None) for r in rows
        ],
    }
    return {
        name: {"n": sum(flags), "total": n, "fraction": round(sum(flags) / n, 4) if n else 0.0}
        for name, flags in checks.items()
    }


def _metric_value(row: JointTestRow, name: str) -> float | None:
    """Return one scalar summary metric from ``row``, or ``None`` if missing.

    Args:
        row: One validated row of the joint test table.
        name: Metric name in :data:`SUMMARY_METRICS`.

    Returns:
        Numeric metric value, or ``None``.
    """
    mapping: dict[str, float | None] = {
        # Map each summary metric name to its scalar field across nested test results.
        "probe_verified": float(row.probe.verified),
        "probe_ba": row.probe.balanced_accuracy,
        "sim_pearson": row.simulation.pearson if row.simulation else None,
        "sim_spearman": row.simulation.spearman if row.simulation else None,
        "sim_window_auroc": row.simulation.window_auroc if row.simulation else None,
        "sim_window_ba": row.simulation.window_balanced_accuracy if row.simulation else None,
        "own_detection_ba": row.own_score.detection_ba if row.own_score else None,
        "own_fuzzing_ba": row.own_score.fuzzing_ba if row.own_score else None,
        "own_embedding_auroc": row.own_score.embedding_auroc if row.own_score else None,
        "steering_best_clamped": row.steering.best_clamped_rate if row.steering else None,
        "steering_lift_baseline": row.steering.lift_over_baseline if row.steering else None,
        "steering_lift_control": row.steering.lift_over_control if row.steering else None,
        "sister_pearson": row.sister_transfer.pearson if row.sister_transfer else None,
        "sister_is_sister": float(row.sister_transfer.is_sister) if row.sister_transfer else None,
        "transfer_detection_ba": row.sister_transfer.detection_ba if row.sister_transfer else None,
        "transfer_fuzzing_ba": row.sister_transfer.fuzzing_ba if row.sister_transfer else None,
        "transfer_embedding_auroc": (
            row.sister_transfer.embedding_auroc if row.sister_transfer else None
        ),
    }
    return mapping[name]


SUMMARY_METRICS = (
    "probe_verified",
    "probe_ba",
    "sim_pearson",
    "sim_spearman",
    "sim_window_auroc",
    "sim_window_ba",
    "own_detection_ba",
    "own_fuzzing_ba",
    "own_embedding_auroc",
    "steering_best_clamped",
    "steering_lift_baseline",
    "steering_lift_control",
    "sister_pearson",
    "sister_is_sister",
    "transfer_detection_ba",
    "transfer_fuzzing_ba",
    "transfer_embedding_auroc",
)


def _group_stats(rows: list[JointTestRow]) -> dict[str, dict[str, float | int]]:
    """Compute count, mean, and median of every metric over ``rows``.

    Args:
        rows: Subset of rows in one stratum.

    Returns:
        Per-metric dictionary with ``n``, ``mean``, and ``median``.
    """
    out: dict[str, dict[str, float | int]] = {}
    for metric in SUMMARY_METRICS:
        vals = [v for r in rows if (v := _metric_value(r, metric)) is not None]
        if vals:
            out[metric] = {
                "n": len(vals),
                "mean": round(statistics.mean(vals), 4),
                "median": round(statistics.median(vals), 4),
            }
        else:
            out[metric] = {"n": 0}
    return out


def _auroc_trained_vs_untrained(rows: list[JointTestRow]) -> dict[str, float | None]:
    """Return Mann-Whitney AUROC of trained over untrained rows for each metric.

    Args:
        rows: Full table rows spanning trained and untrained arms.

    Returns:
        Mapping from metric name to rounded AUROC, or ``None`` when one arm is empty.
    """
    from openinterpretability.harness.scoring.explanation_scores import auroc

    out: dict[str, float | None] = {}
    for metric in SUMMARY_METRICS:
        trained = [
            v for r in rows if r.arm == "trained" and (v := _metric_value(r, metric)) is not None
        ]
        untrained = [
            v for r in rows if r.arm == "untrained" and (v := _metric_value(r, metric)) is not None
        ]
        if trained and untrained:
            val = auroc(trained + untrained, [True] * len(trained) + [False] * len(untrained))
            out[metric] = None if val is None else round(val, 4)
        else:
            out[metric] = None
    return out


def summarise_table(rows: list[JointTestRow]) -> dict:
    """Summarize the joint test table by arm, layer half, verdict, and coverage.

    Args:
        rows: Validated rows of the joint test table.

    Returns:
        Summary dictionary ready for ``docs/analyses/joint-test-table.json``.
    """
    strata = {
        # Split by arm, layer half, and verdict to match the Hui and Walter LCA populations.
        "all": rows,
        "trained": [r for r in rows if r.arm == "trained"],
        "untrained": [r for r in rows if r.arm == "untrained"],
        "trained_early": [r for r in rows if r.arm == "trained" and r.layer_half == "early"],
        "trained_late": [r for r in rows if r.arm == "trained" and r.layer_half == "late"],
        "untrained_early": [r for r in rows if r.arm == "untrained" and r.layer_half == "early"],
        "untrained_late": [r for r in rows if r.arm == "untrained" and r.layer_half == "late"],
        "trained_verified": [r for r in rows if r.arm == "trained" and r.probe.verified],
        "trained_not_verified": [r for r in rows if r.arm == "trained" and not r.probe.verified],
    }
    return {
        "schema_version": TABLE_VERSION,
        "units": len(rows),
        "judge_model": JUDGE_MODEL,
        "counts": {name: len(subset) for name, subset in strata.items()},
        "coverage": test_coverage(rows),
        "strata": {name: _group_stats(subset) for name, subset in strata.items()},
        "auroc_trained_over_untrained": _auroc_trained_vs_untrained(rows),
    }
