"""A unit-level predictor of VERIFIED, as a discrete-time hazard over attempts (#7959).

#3960 found that the decision is per unit, not per attempt. A unit's failed attempts are
usually the steps to its pass. The per-attempt rows of ``verdict_dataset.py`` already give
a hazard: the chance ``h_k`` that attempt ``k`` ends VERIFIED, given none before. They
include the units that stopped before a pass, so no unit is lost to censoring.

For a unit at attempt ``k``, the model predicts ``h_k`` from its own row. It predicts each
later hazard from a copy of the row as a retry after a typical miss. The attempt number
rises, the last status is NEEDS_REVISION, and the earlier attempts' fields take the median
of the training rows at that attempt. Then, with ``K`` the attempts allowed:

- the chance of a pass within ``K`` is ``1 - prod_j (1 - h_j)``, and
- the expected attempts are ``sum_j prod_{i<j} (1 - h_i)``.

    uv run --extra predict python scripts/verdict_hazard.py check --rows verdicts.jsonl \\
        --out hazard.json
    uv run --extra predict python scripts/verdict_hazard.py chances --rows verdicts.jsonl \\
        --before 2026-11-27T14:27:00Z --out hazard-chances.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_predict import CATEGORIES, SEED, load, numeric_columns  # noqa: E402

ATTEMPTS = 5  # the runs' --max-attempts
CONCENTRATION = 20.0  # the Beta's, as #3960's calibrated chances
HISTORY = (
    "prev_balanced_accuracy",
    "prev_specificity",
    "prev_sensitivity",
    "prev_failed_gates",
    "n_prev_rejected",
)


def survival(hazards: list[float]) -> tuple[float, float]:
    """The chance of a pass within the hazards' attempts, and the attempts it takes.

    Args:
        hazards: ``h_k, h_{k+1}, ...``: each attempt's chance, given no pass before.

    Returns:
        ``(chance of a pass, expected attempts)``. An attempt counts while no pass came
        before it, so a unit that never passes uses every attempt.

    Examples:
        >>> survival([0.5, 0.5])
        (0.75, 1.5)
        >>> survival([1.0, 0.3])
        (1.0, 1.0)
    """
    alive, used = 1.0, 0.0
    for h in hazards:
        used += alive
        alive *= 1.0 - h
    return 1.0 - alive, used


def typical(frame) -> dict[int, dict]:
    """The median of each history field at each attempt number, over retries that failed before.

    Args:
        frame: The training rows, up to each unit's first pass.

    Returns:
        ``{attempt: {field: median}}`` for attempts 2 to :data:`ATTEMPTS`.
    """
    out = {}
    for k in range(2, ATTEMPTS + 1):
        rows = frame[frame.attempt == min(k, int(frame.attempt.max()))]
        out[k] = {c: float(rows[c].median()) if rows[c].notna().any() else None for c in HISTORY}
    return out


def futures(row: dict, medians: dict[int, dict], last: int) -> list[dict]:
    """Copies of ``row`` as the unit's later attempts, each a retry after a typical miss.

    Args:
        row: The unit's row at its current attempt.
        medians: :func:`typical`'s medians.
        last: The last attempt allowed.

    Returns:
        One row for each attempt after the current one, up to ``last``.

    Examples:
        >>> rows = futures({"attempt": 3, "prev_status": "none"}, {4: {"x": 1.0}, 5: {"x": 2.0}}, 5)
        >>> [(r["attempt"], r["prev_status"], r["x"]) for r in rows]
        [(4, 'NEEDS_REVISION', 1.0), (5, 'NEEDS_REVISION', 2.0)]
    """
    out = []
    for k in range(int(row["attempt"]) + 1, last + 1):
        later = dict(row) | medians.get(k, {})
        later.update(attempt=k, prev_status="NEEDS_REVISION")
        out.append(later)
    return out


def fit(frame, threads: int):
    """#3960's regularised CatBoost, fitted on every row of ``frame``.

    Args:
        frame: The training rows.
        threads: CatBoost's threads.

    Returns:
        ``(model, columns)``.
    """
    from catboost import CatBoostClassifier, Pool

    cols = numeric_columns(frame) + list(CATEGORIES)
    model = CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        random_strength=8.0,
        l2_leaf_reg=3.0,
        random_seed=SEED,
        thread_count=threads,
        verbose=False,
    )
    model.fit(Pool(frame[cols], frame.verified, cat_features=list(CATEGORIES)))
    return model, cols


def predict(model, cols: list[str], frame, rows, medians: dict[int, dict], last: int):
    """Each row's chance of a pass within ``last`` attempts, and its expected attempts.

    Args:
        model: The fitted hazard model.
        cols: Its feature columns.
        frame: The training rows, for the columns' dtypes.
        rows: The rows to predict, each at its own attempt.
        medians: :func:`typical`'s medians.
        last: The last attempt allowed.

    Returns:
        ``[(chance, expected attempts), ...]``, one per row of ``rows``.
    """
    import pandas as pd
    from catboost import Pool

    stacked, owners = [], []
    for i, row in enumerate(rows.to_dict("records")):
        for r in [row, *futures(row, medians, last)]:  # the hazards of this unit's attempts
            stacked.append(r)
            owners.append(i)
    table = pd.DataFrame(stacked)[cols].astype(frame[cols].dtypes.to_dict())
    hazards = model.predict_proba(Pool(table, cat_features=list(CATEGORIES)))[:, 1]
    by: dict[int, list[float]] = {}
    for i, h in zip(owners, hazards, strict=True):
        by.setdefault(i, []).append(float(h))
    return [survival(by[i]) for i in range(len(rows))]


@click.group()
def cli() -> None:
    """The hazard model's checks and the replays' chances."""


@cli.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--within", default=3, show_default=True, help="Attempts in the settled label.")
@click.option("--threads", default=4, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def check(rows: Path, within: int, threads: int, out: Path) -> None:
    """Score the chance of a pass within ``within`` attempts on held-out settled units.

    A unit is settled when it passed within ``within`` attempts, or used them all. The score
    is at the unit's first attempt, on 5 folds grouped by unit. Two baselines take the same
    units: the first attempt's own hazard, and a model trained on settled units' labels.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        within: The attempts in the label.
        threads: CatBoost's threads.
        out: The scores, as JSON.
    """
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold

    frame = load(rows)
    # Score each unit once, at its first attempt, so a unit with many attempts counts once.
    ends = frame.groupby("unit").agg(passed=("verified", "max"), tried=("attempt", "max"))
    first = frame[frame.attempt == 1]
    label = {
        u: int(r.passed and r.tried <= within)
        for u, r in ends.iterrows()
        if r.passed or r.tried >= within
    }
    y, hazard, unit_level, one = [], [], [], []
    for train, test in GroupKFold(n_splits=5).split(frame, groups=frame.unit):
        part = frame.iloc[train]
        model, cols = fit(part, threads)
        settled = first.iloc[[i for i in range(len(first)) if first.unit.iloc[i] in label]]
        settled = settled[settled.unit.isin(set(frame.unit.iloc[test]))]
        found = predict(model, cols, part, settled, typical(part), within)
        y += [label[u] for u in settled.unit]
        hazard += [p for p, _ in found]
        one += model.predict_proba(_pool(settled, cols))[:, 1].tolist()
        unit_level += _settled_model(part, label, cols, settled, threads)
    scores = {
        name: {"auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p)}
        for name, p in (("hazard", hazard), ("first_hazard", one), ("settled_model", unit_level))
    }
    result = {"within": within, "units": len(y), "passed": int(sum(y)), "scores": scores}
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, s in scores.items():
        click.echo(f"{name}: AUC {s['auc']:.3f}, Brier {s['brier']:.4f}")


def _pool(rows, cols: list[str]):
    """A CatBoost pool of ``rows``' features.

    Args:
        rows: The rows.
        cols: The feature columns.
    """
    from catboost import Pool

    return Pool(rows[cols], cat_features=list(CATEGORIES))


def _settled_model(part, label: dict, cols: list[str], settled, threads: int) -> list[float]:
    """#3960's unit-level baseline: a model of the settled label, at each unit's first attempt.

    Args:
        part: The fold's training rows.
        label: Each settled unit's label.
        cols: The feature columns.
        settled: The fold's settled test units, at their first attempt.
        threads: CatBoost's threads.

    Returns:
        Each test unit's chance.
    """
    train = part[(part.attempt == 1) & part.unit.isin(label)].copy()
    train["verified"] = [label[u] for u in train.unit]
    model, _ = fit(train, threads)
    return model.predict_proba(_pool(settled, cols))[:, 1].tolist()


@cli.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--before", required=True, help="Fit on verdicts before this ISO time in UTC.")
@click.option("--model", "model_name", default="EleutherAI/pythia-70m", show_default=True)
@click.option("--threads", default=4, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def chances(rows: Path, before: str, model_name: str, threads: int, out: Path) -> None:
    """Each later attempt's chance of a pass within the remaining attempts, for the replays.

    Each entry is ``[p, alpha, beta, expected attempts]``: ``replay_draws.py replay
    --chances`` reads ``p``, and ``--calibrated`` reads all four.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        before: The pilot's start.
        model_name: The pilot's model.
        threads: CatBoost's threads.
        out: ``{unit: [[p, alpha, beta, attempts], ...]}``, as JSON.
    """
    frame = load(rows)
    stamp = frame.timestamp.astype(str).str.replace(" ", "T")
    old = frame[(stamp < before.rstrip("Z")).to_numpy()]
    late = frame[((stamp >= before.rstrip("Z")) & (frame.model == model_name)).to_numpy()]
    model, cols = fit(old, threads)
    found = predict(model, cols, old, late, typical(old), ATTEMPTS)
    result: dict[str, list] = {}
    for unit, (p, used) in zip(late.unit, found, strict=True):
        p = min(max(p, 0.001), 0.999)
        result.setdefault(unit, []).append(
            [
                round(p, 4),
                round(CONCENTRATION * p, 3),
                round(CONCENTRATION * (1 - p), 3),
                round(used, 3),
            ]
        )
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    click.echo(f"fitted on {len(old)} attempts; {len(late)} later attempts on {len(result)} units")


@cli.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--run",
    "run_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="An explain run's folder, with its slot-<k>.out files.",
)
@click.option("--start", required=True, help="The run's start, as an ISO time in UTC.")
@click.option("--threads", default=4, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def joint(rows: Path, run_dir: Path, start: str, threads: int, out: Path) -> None:
    """Score the chance of a pass within the run's attempts on the units that a run settled.

    A run with ``--max-attempts 5`` pursues each of its targets, so its units' ends are not
    censored by a choice to stop. A unit is settled when it passed in the run, or failed 5
    times. The model fits on the attempts before the run began, and scores each settled
    unit at its first attempt in the run.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        run_dir: The run's folder.
        start: The run's start.
        threads: CatBoost's threads.
        out: The scores and each unit's chance, as JSON.
    """
    from sklearn.metrics import roc_auc_score

    label = settled(run_dir)
    # Fit only on attempts that ended before the run, so the run's units are unseen.
    frame = load(rows)
    stamp = frame.timestamp.astype(str).str.replace(" ", "T")
    old = frame[(stamp < start.rstrip("Z")).to_numpy()]
    late = frame[((stamp >= start.rstrip("Z")) & frame.unit.isin(label)).to_numpy()]
    first = late.sort_values("timestamp").groupby("unit").head(1)
    model, cols = fit(old, threads)
    found = predict(model, cols, old, first, typical(old), ATTEMPTS)
    y = [label[u] for u in first.unit]
    units = [
        {"unit": u, "passed": v, "chance": p, "attempts": a}
        for u, v, (p, a) in zip(first.unit, y, found, strict=True)
    ]
    result = {
        "units": len(y),
        "passed": int(sum(y)),
        "auc": roc_auc_score(y, [p for p, _ in found]),
        "each": units,
    }
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    click.echo(f"{len(y)} settled units, {sum(y)} passed: AUC {result['auc']:.3f}")


def settled(run_dir: Path) -> dict[str, int]:
    """The units that a run settled: 1 if one passed, 0 if it failed :data:`ATTEMPTS` times.

    Args:
        run_dir: The run's folder, whose ``slot-<k>.out`` lines start ``RESULT: <unit> <verdict>``.

    Returns:
        ``{unit: label}``.
    """
    seen: dict[str, list[str]] = {}
    for path in sorted(run_dir.glob("slot-*.out")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("RESULT:"):
                _, unit, verdict, *_ = line.split()
                seen.setdefault(unit, []).append(verdict)
    out = {u: 1 for u, v in seen.items() if "VERIFIED" in v}
    out |= {u: 0 for u, v in seen.items() if "VERIFIED" not in v and len(v) >= ATTEMPTS}
    return out


if __name__ == "__main__":
    sys.exit(cli())
