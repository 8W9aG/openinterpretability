"""CatBoost with features selected and hyperparameters tuned inside each fold (#3960).

At the maintainer's request, this script adds two steps to ``verdict_calibration.py``'s
model. Both run only on each fold's training rows, so the held-out scores stay honest:

1. **Feature selection.** CatBoost's ``select_features`` (``RecursiveByShapValues``) drops
   features one step at a time on an inner split by unit. The set with the lowest inner
   loss is kept.
2. **Tuning.** Optuna searches depth, learning rate, L2 regularisation, random strength,
   bagging temperature and border count, with early stopping, on the same inner split.

Each fold's training rows are split three ways. ``fit`` trains the model, ``inner`` (a
part of ``fit``, by unit) scores the selection and the trials, and ``cal`` calibrates it
with Venn–ABERS. ``cal`` is either a random 20% of the units, or the newest 20% of the
rows (``--recent``), which can follow a drift in time.

    uv run --extra predict python scripts/verdict_tuned.py --rows verdicts.jsonl --out tuned.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_calibration import ece, merged, venn_abers  # noqa: E402
from verdict_predict import CATEGORIES, SEED, load, numeric_columns, splits  # noqa: E402


def three_way(frame, train: list[int], recent: bool):
    """Split a fold's training rows into ``fit``, ``inner`` (part of ``fit``) and ``cal``.

    Args:
        frame: The rows, oldest first.
        train: The fold's training rows.
        recent: Take ``cal`` from the newest rows, else from a random 20% of the units.

    Returns:
        ``(fit, inner, cal)``, with no unit in two of ``fit`` and ``cal``.
    """
    from sklearn.model_selection import GroupShuffleSplit

    units = frame.unit.iloc[train].tolist()
    if recent:
        cut = int(len(train) * 0.8)
        late = set(units[cut:])
        cal = train[cut:]
        rest = [r for r, u in zip(train[:cut], units[:cut], strict=False) if u not in late]
    else:
        split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        keep, held = next(split.split(train, groups=units))
        rest, cal = [train[i] for i in keep], [train[i] for i in held]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + 1)
    _, inner_i = next(split.split(rest, groups=frame.unit.iloc[rest]))
    return rest, [rest[i] for i in inner_i], cal


def select(frame, rows: list[int], inner: list[int], columns: list[str], threads: int) -> list[str]:
    """The features that ``select_features`` keeps at its lowest inner loss.

    Args:
        frame: The rows.
        rows: The ``fit`` rows.
        inner: The rows of ``rows`` that score the selection.
        columns: Every feature.
        threads: CatBoost's threads.

    Returns:
        The kept feature names.
    """
    from catboost import CatBoostClassifier, EFeaturesSelectionAlgorithm, Pool
    # Select on the inner split only, so the held-out fold stays unseen.

    fit = [r for r in rows if r not in set(inner)]
    cats = [c for c in columns if c in CATEGORIES]
    train = Pool(frame[columns].iloc[fit], frame.verified.iloc[fit], cat_features=cats)
    test = Pool(frame[columns].iloc[inner], frame.verified.iloc[inner], cat_features=cats)
    model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.08,
        random_seed=SEED,
        thread_count=threads,
        verbose=False,
    )
    summary = model.select_features(
        train,
        eval_set=test,
        features_for_select=list(range(len(columns))),
        num_features_to_select=5,
        steps=8,
        train_final_model=False,
        logging_level="Silent",
        algorithm=EFeaturesSelectionAlgorithm.RecursiveByShapValues,
    )
    graph = summary["loss_graph"]
    best = min(range(len(graph["loss_values"])), key=lambda i: graph["loss_values"][i])
    dropped = set(summary["eliminated_features_names"][: graph["removed_features_count"][best]])
    return [c for c in columns if c not in dropped]


def tune(  # long-function: a search with its objective inside
    frame, rows: list[int], inner: list[int], columns: list[str], trials: int, threads: int
) -> dict:
    """The CatBoost parameters with the lowest inner log loss, from Optuna's search.

    Args:
        frame: The rows.
        rows: The ``fit`` rows.
        inner: The rows of ``rows`` that score each trial.
        columns: The features.
        trials: Optuna's trials.
        threads: CatBoost's threads.

    Returns:
        The parameters, with ``iterations`` set from the best trial's early stop.
    """
    import optuna

    # Trials score on the inner split only, so the held-out fold stays unseen.
    from catboost import CatBoostClassifier, Pool

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    held = set(inner)
    fit = [r for r in rows if r not in held]
    cats = [c for c in columns if c in CATEGORIES]
    train = Pool(frame[columns].iloc[fit], frame.verified.iloc[fit], cat_features=cats)
    test = Pool(frame[columns].iloc[inner], frame.verified.iloc[inner], cat_features=cats)

    def objective(trial) -> float:
        """One trial's inner log loss, with early stopping.

        Args:
            trial: Optuna's trial.
        """
        params = {
            "depth": trial.suggest_int("depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "border_count": trial.suggest_categorical("border_count", [32, 64, 128, 254]),
        }
        # Early stopping sets the iterations, so the search needn't.
        model = CatBoostClassifier(
            iterations=2000,
            random_seed=SEED,
            thread_count=threads,
            od_type="Iter",
            od_wait=60,
            verbose=False,
            **params,
        )
        model.fit(train, eval_set=test, use_best_model=True)
        trial.set_user_attr("iterations", max(50, model.get_best_iteration() + 1))
        return model.get_best_score()["validation"]["Logloss"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    return study.best_params | {"iterations": study.best_trial.user_attrs["iterations"]}


def fold(frame, train, test, recent: bool, trials: int, threads: int) -> tuple[list[dict], dict]:
    """Select, tune, fit, calibrate and predict one fold.

    Args:
        frame: The rows.
        train: The fold's training rows.
        test: Its test rows.
        recent: Calibrate on the newest training rows.
        trials: Optuna's trials.
        threads: CatBoost's threads.

    Returns:
        ``(rows, chosen)``: each test row's raw and Venn–ABERS probability, and the
        fold's features and parameters.
    """
    from catboost import CatBoostClassifier, Pool
    # Selection and tuning see only the fold's training rows.

    rest, inner, cal = three_way(frame, list(train), recent)
    every = numeric_columns(frame) + list(CATEGORIES)
    kept = select(frame, rest, inner, every, threads)
    params = tune(frame, rest, inner, kept, trials, threads)
    cats = [c for c in kept if c in CATEGORIES]
    model = CatBoostClassifier(random_seed=SEED, thread_count=threads, verbose=False, **params)
    model.fit(Pool(frame[kept].iloc[rest], frame.verified.iloc[rest], cat_features=cats))

    def score(rows):
        """The model's chance of a pass for each of the rows.

        Args:
            rows: The rows to pool.
        """
        return model.predict_proba(Pool(frame[kept].iloc[rows], cat_features=cats))[:, 1].tolist()

    raw = score(list(test))
    intervals = venn_abers(score(cal), frame.verified.iloc[cal].tolist(), raw)
    out = [
        {
            "row": int(r),
            "y": int(frame.verified.iloc[r]),
            "raw": p,
            "p0": a,
            "p1": b,
            "venn_abers": merged(a, b),
        }
        for r, p, (a, b) in zip(test, raw, intervals, strict=False)
    ]
    return out, {"features": kept, "params": params}


@click.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--trials", default=40, show_default=True, help="Optuna's trials in each fold.")
@click.option("--threads", default=4, show_default=True)
def main(rows: Path, out: Path, trials: int, threads: int) -> None:
    """Score the tuned model on the unit and time splits, with each calibration fold.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        out: The scores, features and parameters, as JSON.
        trials: Optuna's trials in each fold.
        threads: CatBoost's threads.
    """
    from sklearn.metrics import brier_score_loss, roc_auc_score
    # Each calibration fold is a separate run, so the two compare on the same splits.

    frame = load(rows)
    every = splits(frame)
    result: dict = {}
    for split, recent in (("unit", False), ("time", False), ("time", True)):
        held, chosen = [], []
        for train, test in every[split]:
            got, picked = fold(frame, train, test, recent, trials, threads)
            held += got
            chosen.append(picked)
        y = [r["y"] for r in held]
        scores = {
            k: {
                "auc": roc_auc_score(y, [r[k] for r in held]),
                "brier": brier_score_loss(y, [r[k] for r in held]),
                "ece": ece(y, [r[k] for r in held]),
            }
            for k in ("raw", "venn_abers")
        }
        name = f"{split}{'_recent_cal' if recent else ''}"
        result[name] = {"scores": scores, "folds": chosen, "n": len(held)}
        click.echo(
            f"{name}: "
            + "; ".join(
                f"{k} AUC {v['auc']:.3f} Brier {v['brier']:.4f} ECE {v['ece']:.3f}"
                for k, v in scores.items()
            )
        )
        click.echo(f"  features kept: {[len(c['features']) for c in chosen]}")
    out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
