"""A calibrated probability, with its uncertainty, that an experiment ends VERIFIED (#3960).

``verdict_predict.py`` found that CatBoost ranks experiments well but drifts out of
calibration over time. This script tests three fixes, at the maintainer's request:

- **Epistemic uncertainty.** CatBoost's virtual ensembles (``posterior_sampling``) give
  each experiment 10 predictions. Their knowledge uncertainty is the mutual information:
  the entropy of the mean prediction less the mean of the members' entropies. An
  independent ensemble of 10 regularised CatBoost models, with different seeds, gives the
  same measure at a higher cost (#8225).
- **Venn–ABERS calibration.** An inductive Venn–ABERS predictor fits isotonic regression
  on a held-out calibration fold twice. One fit labels the test point 0, and the other 1. The
  two fits give ``[p0, p1]``, and the merged probability is ``p1 / (1 - p0 + p1)``.
- **A Beta distribution** for each experiment. Its mean is the merged probability. Its
  variance is the Venn–ABERS interval's (its width over 4, squared) plus the ensemble's.

Each fold's training rows are split by unit: 80% fit CatBoost and 20% calibrate it. The
splits are ``verdict_predict.py``'s: 5 folds by unit, and the newest 20% by time.

    uv run --extra predict python scripts/verdict_calibration.py --rows verdicts.jsonl \\
        --out calibration.json --predictions calibrated.jsonl
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict_predict import CATEGORIES, SEED, load, numeric_columns, splits  # noqa: E402

MEMBERS = 10  # members of the virtual and independent ensembles
BINS = 10  # bins of the expected calibration error and the coverage check


def entropy(p: float) -> float:
    """The binary entropy of ``p``, in nats.

    Args:
        p: A probability.

    Returns:
        The entropy, 0 at 0 and 1.

    >>> round(entropy(0.5), 4), entropy(1.0)
    (0.6931, 0.0)
    """
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log(p) - (1 - p) * math.log(1 - p)


def ensemble_summary(members: list[float]) -> dict[str, float]:
    """The mean, spread and knowledge uncertainty of ensemble member chances.

    The spread is the population variance of the members. The knowledge uncertainty is the
    mutual information: the entropy of the mean less the mean of the members' entropies.

    Args:
        members: One predicted chance for each member.

    Returns:
        The ``mean``, ``spread`` and ``knowledge`` of the ensemble.

    >>> summary = ensemble_summary([0.2, 0.4])
    >>> round(summary["mean"], 3), round(summary["spread"], 3), round(summary["knowledge"], 4)
    (0.3, 0.01, 0.0242)
    """
    mean = sum(members) / len(members)
    spread = sum((q - mean) ** 2 for q in members) / len(members)
    knowledge = entropy(mean) - sum(map(entropy, members)) / len(members)
    return {"mean": mean, "spread": spread, "knowledge": knowledge}


def brier_by_tercile(
    rows: list[dict], uncertainty: str, probability: str = "venn_abers"
) -> list[float]:
    """The Brier score in each tercile of an uncertainty field, least to most.

    Args:
        rows: The held-out rows.
        uncertainty: The row field that orders the terciles.
        probability: The row field that gives the probability.

    Returns:
        Three Brier scores, from the lowest to the highest uncertainty tercile.

    >>> rows = [
    ...     {"u": 0.0, "p": 0.1, "y": 0},
    ...     {"u": 0.1, "p": 0.2, "y": 0},
    ...     {"u": 0.2, "p": 0.9, "y": 1},
    ...     {"u": 0.3, "p": 0.8, "y": 1},
    ...     {"u": 0.4, "p": 0.7, "y": 1},
    ...     {"u": 0.5, "p": 0.6, "y": 1},
    ... ]
    >>> [round(x, 3) for x in brier_by_tercile(rows, "u", "p")]
    [0.025, 0.025, 0.125]
    """
    by = sorted(rows, key=lambda r: r[uncertainty])
    third = len(by) // 3
    return [
        sum((r["y"] - r[probability]) ** 2 for r in part) / len(part)
        for part in (by[:third], by[third : 2 * third], by[2 * third :])
    ]


def regularised_model(seed: int, threads: int):
    """A regularised CatBoost classifier, as #3960's tuning chose.

    Args:
        seed: The model's random seed.
        threads: CatBoost's threads.

    Returns:
        The unfitted classifier.
    """
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        random_strength=8.0,
        l2_leaf_reg=3.0,
        random_seed=seed,
        thread_count=threads,
        verbose=False,
    )


def venn_abers(cal_scores, cal_labels, scores) -> list[tuple[float, float]]:
    """The inductive Venn–ABERS interval ``(p0, p1)`` of each test score.

    Caches each rank interval ``(bisect_left, bisect_right)`` against sorted unique
    calibration scores because isotonic regression depends only on ordering and ties (#8113).

    Args:
        cal_scores: The calibration fold's scores.
        cal_labels: Its labels, 0 or 1.
        scores: The test scores.

    Returns:
        One ``(p0, p1)`` for each test score.

    >>> venn_abers([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], [0.85])
    [(0.5, 1.0)]
    """
    import bisect

    from sklearn.isotonic import IsotonicRegression

    xs, ys = list(cal_scores), list(cal_labels)
    uniq = sorted(set(xs))
    cache: dict[tuple[int, int], tuple[float, float]] = {}
    out: list[tuple[float, float]] = []
    for s in scores:
        # Isotonic regression depends only on rank and exact ties, so cache by bracket (#8113).
        key = (bisect.bisect_left(uniq, s), bisect.bisect_right(uniq, s))
        pair = cache.get(key)
        if pair is None:
            fit = []
            for label in (0, 1):
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit([*xs, s], [*ys, label])
                fit.append(float(iso.predict([s])[0]))
            pair = (fit[0], fit[1])
            cache[key] = pair
        out.append(pair)
    return out


def merged(p0: float, p1: float) -> float:
    """Venn–ABERS's single probability from its interval: ``p1 / (1 - p0 + p1)``.

    Args:
        p0: The interval's low end.
        p1: Its high end.

    Returns:
        The probability.

    >>> merged(0.2, 0.4)
    0.3333333333333333
    """
    return p1 / (1 - p0 + p1)


def beta_of(mean: float, variance: float) -> tuple[float, float]:
    """The Beta distribution's ``(alpha, beta)`` with this mean and variance.

    The variance is capped below ``mean * (1 - mean)``, the most a Beta can have.

    Args:
        mean: The mean, in (0, 1).
        variance: The variance.

    Returns:
        ``(alpha, beta)``.

    >>> a, b = beta_of(0.25, 0.01)
    >>> round(a, 3), round(b, 3)
    (4.438, 13.312)
    """
    mean = min(max(mean, 1e-4), 1 - 1e-4)
    variance = min(max(variance, 1e-6), 0.99 * mean * (1 - mean))
    k = mean * (1 - mean) / variance - 1
    return mean * k, (1 - mean) * k


def ece(y, p, bins: int = BINS) -> float:
    """The expected calibration error: the mean gap of rate and prediction, in equal-count bins.

    Args:
        y: The labels.
        p: The predictions.
        bins: The bins.

    Returns:
        The error, weighted by each bin's size.

    >>> ece([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0], bins=2)
    0.0
    """
    order = sorted(range(len(p)), key=lambda i: p[i])
    total, size = 0.0, max(1, len(order) // bins)
    for start in range(0, len(order), size):
        chunk = order[start : start + size]
        total += len(chunk) * abs(
            sum(y[i] for i in chunk) / len(chunk) - sum(p[i] for i in chunk) / len(chunk)
        )
    return total / len(order)


def independent_members(fit_pool, test_pool, threads: int) -> list[list[float]]:
    """Each independent member's predicted chance for every test row.

    Args:
        fit_pool: The CatBoost pool of the fit rows.
        test_pool: The CatBoost pool of the test rows.
        threads: CatBoost's threads.

    Returns:
        One list of chances for each member, in seed order.
    """
    out = []
    for k in range(MEMBERS):
        # Different seeds make the models independent draws, unlike one model's virtual members.
        model = regularised_model(SEED + 1 + k, threads)
        model.fit(fit_pool)
        out.append(model.predict_proba(test_pool)[:, 1].tolist())
    return out


def fit_fold(frame, train, test, threads: int):  # long-function: one fold, step by step
    """Fit on 80% of ``train``'s units, calibrate on the rest, and predict ``test``.

    The virtual ensemble comes from one CatBoost model with posterior sampling. The
    independent ensemble fits 10 regularised CatBoost models with different seeds.

    Args:
        frame: The rows.
        train: The training rows.
        test: The test rows.
        threads: CatBoost's threads.

    Returns:
        ``(rows, seconds)``: one dict for each test row, with the raw score, both
        ensembles' mean, spread and knowledge uncertainty, the Venn–ABERS interval and
        probability, and the Beta. ``seconds`` gives each ensemble's fit and predict time.
    """
    import numpy as np

    # Calibrate on units the model never saw, or the Venn-ABERS interval is too narrow.
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import GroupShuffleSplit

    columns = numeric_columns(frame) + list(CATEGORIES)
    x, y = frame[columns], frame.verified
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_i, cal_i = next(inner.split(train, groups=frame.unit.iloc[train]))
    fit_rows, cal_rows = [train[i] for i in fit_i], [train[i] for i in cal_i]

    def pool(rows, labelled=True):
        """A CatBoost pool of the rows.

        Args:
            rows: The rows to pool.
            labelled: Whether the pool carries the labels.
        """
        return Pool(x.iloc[rows], y.iloc[rows] if labelled else None, cat_features=list(CATEGORIES))

    fit_pool, test_pool = pool(fit_rows), pool(test, False)
    started = time.perf_counter()
    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        random_seed=SEED,
        thread_count=threads,
        posterior_sampling=True,
        verbose=False,
    )
    model.fit(fit_pool)
    cal_scores = model.predict_proba(pool(cal_rows))[:, 1]
    raw = model.predict_proba(test_pool)[:, 1]
    logits = np.asarray(
        model.virtual_ensembles_predict(
            test_pool, prediction_type="VirtEnsembles", virtual_ensembles_count=MEMBERS
        )
    )[:, :, 0]
    members = 1 / (1 + np.exp(-logits))
    virtual_seconds = time.perf_counter() - started

    started = time.perf_counter()
    independent = independent_members(fit_pool, test_pool, threads)
    independent_seconds = time.perf_counter() - started

    intervals = venn_abers(cal_scores, y.iloc[cal_rows].tolist(), raw.tolist())
    out = []
    for k, row in enumerate(test):
        virtual = ensemble_summary(members[k].tolist())
        separate = ensemble_summary([float(chances[k]) for chances in independent])
        p0, p1 = intervals[k]
        p = merged(p0, p1)
        a, b = beta_of(p, ((p1 - p0) / 4) ** 2 + virtual["spread"])
        out.append(
            {
                "row": int(row),
                "y": int(y.iloc[row]),
                "raw": float(raw[k]),
                "ensemble": virtual["mean"],
                "spread": virtual["spread"],
                "knowledge": virtual["knowledge"],
                "independent_ensemble": separate["mean"],
                "independent_spread": separate["spread"],
                "independent_knowledge": separate["knowledge"],
                "p0": p0,
                "p1": p1,
                "venn_abers": p,
                "alpha": a,
                "beta": b,
            }
        )
    return out, {"virtual_seconds": virtual_seconds, "independent_seconds": independent_seconds}


def report(rows: list[dict]) -> dict:  # long-function: one report, a block per score
    """The scores of the raw, ensemble and Venn–ABERS probabilities, and the checks.

    Args:
        rows: ``fit_fold``'s rows.

    Returns:
        The scores of each probability, the error by each uncertainty and its terciles,
        and the Beta's coverage in bins.
    """
    from scipy.stats import beta as beta_dist
    from scipy.stats import spearmanr
    from sklearn.metrics import brier_score_loss, roc_auc_score

    y = [r["y"] for r in rows]
    out: dict = {"n": len(rows), "verified": sum(y), "scores": {}}
    for key in ("raw", "ensemble", "venn_abers"):
        p = [r[key] for r in rows]
        out["scores"][key] = {
            "auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p),
            "ece": ece(y, p),
        }
    errors = [(r["y"] - r["venn_abers"]) ** 2 for r in rows]
    out["uncertainty_vs_error"] = {
        key: spearmanr([r[key] for r in rows], errors).statistic
        for key in ("knowledge", "independent_knowledge", "spread", "independent_spread")
    } | {"width": spearmanr([r["p1"] - r["p0"] for r in rows], errors).statistic}
    out["brier_by_knowledge_tercile"] = brier_by_tercile(rows, "knowledge")
    out["brier_by_independent_knowledge_tercile"] = brier_by_tercile(rows, "independent_knowledge")
    covered = []  # does each bin's observed rate fall in its mean Beta's 80% interval?
    by = sorted(rows, key=lambda r: r["venn_abers"])
    size = max(1, len(by) // BINS)
    for start in range(0, len(by), size):
        chunk = by[start : start + size]
        a = sum(r["alpha"] for r in chunk) / len(chunk)
        b = sum(r["beta"] for r in chunk) / len(chunk)
        low, high = beta_dist.ppf([0.1, 0.9], a, b)
        rate = sum(r["y"] for r in chunk) / len(chunk)
        covered.append(
            {
                "mean": a / (a + b),
                "low": float(low),
                "high": float(high),
                "rate": rate,
                "inside": bool(low <= rate <= high),
                "n": len(chunk),
            }
        )
    out["beta_bins"] = covered
    return out


@click.command()
@click.option("--rows", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True, help="The scores, as JSON.")
@click.option("--predictions", type=click.Path(path_type=Path), help="Each held-out row, as JSONL.")
@click.option("--threads", default=4, show_default=True)
def main(  # long-function: both splits and their reports
    rows: Path,
    out: Path,
    predictions: Path | None,
    threads: int,
) -> None:
    """Score raw, ensemble and Venn–ABERS probabilities on the unit and time splits.

    \f
    Args:
        rows: ``verdict_dataset.py``'s rows.
        out: The scores.
        predictions: The held-out rows of the unit split, for ``verdict_kelly.py``.
        threads: CatBoost's threads.
    """
    frame = load(rows)
    # The unit split checks a fair fit; the time split checks the drift.
    every = splits(frame)
    result = {}
    for split in ("unit", "time"):
        held, seconds = [], []
        for train, test in every[split]:
            rows, timing = fit_fold(frame, list(train), list(test), threads)
            held += rows
            seconds.append(timing)
        result[split] = report(held)
        result[split]["fold_seconds"] = seconds
        s = result[split]["scores"]
        click.echo(
            f"{split}: "
            + "; ".join(
                f"{k} AUC {v['auc']:.3f} Brier {v['brier']:.4f} ECE {v['ece']:.3f}"
                for k, v in s.items()
            )
        )
        click.echo(
            f"  uncertainty vs squared error (Spearman): {result[split]['uncertainty_vs_error']}"
        )
        click.echo(
            f"  Brier by knowledge tercile, virtual: {result[split]['brier_by_knowledge_tercile']}"
        )
        click.echo(
            f"  Brier by knowledge tercile, independent: "
            f"{result[split]['brier_by_independent_knowledge_tercile']}"
        )
        click.echo(
            "  seconds per fold (median): "
            f"virtual {statistics.median(t['virtual_seconds'] for t in seconds):.1f}, "
            f"independent {statistics.median(t['independent_seconds'] for t in seconds):.1f}"
        )
        inside = sum(b["inside"] for b in result[split]["beta_bins"])
        bins = len(result[split]["beta_bins"])
        click.echo(f"  Beta 80% intervals that hold their bin's rate: {inside} of {bins}")
        if split == "unit" and predictions is not None:
            with predictions.open("w", encoding="utf-8") as fh:
                for r in held:
                    fh.write(
                        json.dumps(
                            r
                            | {"unit": frame.unit.iloc[r["row"]], "path": frame.path.iloc[r["row"]]}
                        )
                        + "\n"
                    )
    out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
