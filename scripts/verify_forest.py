"""Can a decision forest tell which neuron-pole attempts end VERIFIED? (#3536, analysis 1).

It reads the feature table of ``scripts/verify_features.py``. It trains a YDF random forest on
whether each attempt ended VERIFIED, and compares it with three baselines:

- ``layer``: the same forest on the model and the relative depth alone;
- ``layer_scale``: those and the max activation's rank within its model;
- ``verify_odds``: the smoothed rate of the attempt's stratum (first try, after a near miss,
  after a far one), as :mod:`openinterpretability.planning.verify_odds` counts it.

Every score is out of fold. The folds group by unit, so a unit's attempts never cross from
training to test. A second check leaves one model out at a time, with the model itself not a
feature. A bootstrap over units gives the forest's lead over ``layer_scale`` a 95% interval.
The criteria were fixed on the issue before the run. The lead must be at least 0.03 AUC in
both checks, and its interval must be above 0.

Run (``ydf`` stays out of the package):

    uv run --with ydf==0.17.0 python scripts/verify_forest.py \\
        --table papers/what-predicts-verification/results-features.jsonl \\
        --out papers/what-predicts-verification/results.jsonl
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import click
import numpy as np

SEED = 0
FOLDS = 5
TREES = 300
RESAMPLES = 1000
MARGIN = 0.03  # the lead over layer_scale that passes, fixed before the run
NEAR, PRIOR = 0.8, 5.0  # verify_odds's near-miss line and its prior's weight
EVIDENCE = [
    "active_share", "histogram_kurtosis", "peak_diversity", "token_r2", "position_r2",
    "frequency_correlation", "partners", "top_partner_lift", "logit_kurtosis",
    "jacobian_kurtosis", "lens_overlap", "lens_direction_cosine", "lookahead_kl",
    "is_lookahead", "input_norm", "output_norm", "negative_pole",
]  # fmt: skip
HISTORY = ["attempt", "best_earlier_ba", "last_earlier_ba", "earlier_verified"]
SETS = {
    "layer": ["model", "depth"],
    "layer_scale": ["model", "depth", "max_activation_rank"],
    "forest": ["model", "depth", "max_activation_rank", *EVIDENCE, *HISTORY],
}
LOOKAHEAD = ("lookahead_kl", "is_lookahead")  # the proposer's measure, which a gate reads too
# Reported, not in the criteria: how much of the lead each part of the table carries.
SETS["no_lookahead"] = [n for n in SETS["forest"] if n not in LOOKAHEAD]
SETS["no_history"] = [n for n in SETS["forest"] if n not in HISTORY]
SETS["scan_only"] = [n for n in SETS["forest"] if n not in (*LOOKAHEAD, *HISTORY)]


def auc(labels, scores) -> float:
    """The area under the ROC curve, with ties counted half.

    Args:
        labels: 0 or 1 for each row.
        scores: Each row's score.

    Returns:
        The AUC.

    >>> auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    0.75
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = scores[labels == 1], scores[labels == 0]
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def with_ranks(rows: list[dict]) -> list[dict]:
    """Add each row's max activation rank within its model, from 0 to 1.

    Args:
        rows: The feature table.

    Returns:
        The rows, each with ``max_activation_rank``. A row with no max activation gets None.

    >>> [r["max_activation_rank"] for r in with_ranks(
    ...     [{"model": "m", "log_max_activation": v} for v in (2.0, 1.0, None)])]
    [1.0, 0.0, None]
    """
    by_model = defaultdict(list)
    for r in rows:
        if r["log_max_activation"] is not None:
            by_model[r["model"]].append(r["log_max_activation"])
    for r in rows:
        values = sorted(by_model[r["model"]])
        v = r["log_max_activation"]
        r["max_activation_rank"] = (None if v is None else
                                    values.index(v) / max(len(values) - 1, 1))  # fmt: skip
    return rows


def folds(rows: list[dict], k: int = FOLDS, seed: int = SEED) -> list[int]:
    """Each row's fold, grouped by unit, so that a unit's attempts share one fold.

    Args:
        rows: The feature table.
        k: The number of folds.
        seed: The shuffle's seed.

    Returns:
        A fold number for each row.

    >>> folds([{"slug": "a"}, {"slug": "b"}, {"slug": "a"}], k=2)
    [1, 0, 1]
    """
    units = sorted({r["slug"] for r in rows})
    random.Random(seed).shuffle(units)
    fold = {u: i % k for i, u in enumerate(units)}
    return [fold[r["slug"]] for r in rows]


def _columns(rows: list[dict], names: list[str]) -> dict:
    """The rows as YDF's columns: missing numbers as NaN, the model as text.

    Args:
        rows: The feature table's rows.
        names: The columns to take.
    """
    out = {}
    for name in names:
        if name == "model":
            out[name] = np.array([r[name] for r in rows])
        else:
            out[name] = np.array([np.nan if r[name] is None else r[name] for r in rows], float)
    return out


def forest_scores(train: list[dict], test: list[dict], names: list[str]):
    """A forest trained on ``train``'s ``names``, and its chance of VERIFIED on ``test``.

    Args:
        train: The training rows.
        test: The rows to score.
        names: The features.

    Returns:
        The scores, and the trained model.
    """
    import ydf

    data = _columns(train, names) | {"verified": np.array([int(r["verified"]) for r in train])}
    # One thread, so that a rerun gives the same forest and the same importances.
    learner = ydf.RandomForestLearner(label="verified", num_trees=TREES, random_seed=SEED,
                                      compute_oob_variable_importances=True,
                                      num_threads=1)  # fmt: skip
    model = learner.train(data, verbose=0)
    return np.asarray(model.predict(_columns(test, names)), float), model


def odds_scores(train: list[dict], test: list[dict]) -> np.ndarray:
    """``verify_odds``'s chance for each test row: its stratum's smoothed rate on ``train``.

    Args:
        train: The training rows.
        test: The rows to score.

    Returns:
        The scores.
    """

    def stratum(r):
        """The attempt's stratum: a first try, or a retry after a near or a far miss.

        Args:
            r: The attempt's row.
        """
        if r["attempt"] == 1:
            return "first"
        ba = r["last_earlier_ba"]
        return "near" if ba is not None and ba >= NEAR else "far"

    overall = sum(r["verified"] for r in train) / len(train)
    counts = defaultdict(lambda: [0, 0])
    for r in train:
        counts[stratum(r)][0] += r["verified"]
        counts[stratum(r)][1] += 1
    rate = {s: (v + PRIOR * overall) / (n + PRIOR) for s, (v, n) in counts.items()}
    return np.array([rate.get(stratum(r), overall) for r in test])


def out_of_fold(rows: list[dict], groups: list) -> dict[str, np.ndarray]:
    """Each set's and ``verify_odds``'s out-of-fold scores, one test group at a time.

    Args:
        rows: The feature table.
        groups: Each row's test group: a fold, or a model for leave-one-model-out.

    Returns:
        The scores of each method, row by row.
    """
    lomo = isinstance(groups[0], str)  # a held-out model is unknown to the forest
    sets = {k: [n for n in v if not (lomo and n == "model")] for k, v in SETS.items()}
    out = {name: np.zeros(len(rows)) for name in [*sets, "verify_odds"]}
    for g in sorted(set(groups)):
        test = [i for i, x in enumerate(groups) if x == g]
        train = [rows[i] for i, x in enumerate(groups) if x != g]
        for name, names in sets.items():
            out[name][test] = forest_scores(train, [rows[i] for i in test], names)[0]
        out["verify_odds"][test] = odds_scores(train, [rows[i] for i in test])
    return out


def bootstrap(rows: list[dict], a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """A 95% interval for AUC(a) − AUC(b), resampling units with replacement.

    Args:
        rows: The feature table.
        a: One method's scores.
        b: The other's.

    Returns:
        The 2.5% and 97.5% points.
    """
    by_unit = defaultdict(list)
    for i, r in enumerate(rows):
        by_unit[r["slug"]].append(i)
    units, rng = sorted(by_unit), np.random.default_rng(SEED)
    labels = np.array([int(r["verified"]) for r in rows])
    diffs = []
    for _ in range(RESAMPLES):
        idx = np.concatenate([by_unit[units[j]] for j in rng.integers(0, len(units), len(units))])
        diffs.append(auc(labels[idx], a[idx]) - auc(labels[idx], b[idx]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def savings(labels: list[int], scores: dict, recalls=(0.9, 0.95)) -> list[dict]:
    """The share of attempts that a threshold skips while it keeps a share of the VERIFIED ones.

    This is the spend that a predictor could save after the scan and before the agents
    (#3960). Skipping draws by it would bias the registry's rates, so it is a measure only.

    Args:
        labels: 0 or 1 for each row.
        scores: Each method's out-of-fold scores.
        recalls: The shares of VERIFIED attempts to keep.

    Returns:
        One row per method and recall.

    >>> savings([1, 0, 1, 0], {"m": [0.9, 0.1, 0.8, 0.7]}, recalls=(1.0,))[0]["skipped"]
    0.25
    """
    out = []
    for name in ("layer_scale", "verify_odds", "forest"):
        s = np.asarray(scores[name], float)
        hits = np.sort(s[np.asarray(labels) == 1])[::-1]
        for recall in recalls:
            line = hits[max(int(np.ceil(recall * len(hits))) - 1, 0)]  # keeps that share
            out.append({"table": "savings", "method": name, "recall": recall,
                        "skipped": round(float((s < line).mean()), 4)})  # fmt: skip
    return out


def by_quartile(rows: list[dict], feature: str) -> list[dict]:
    """The VERIFIED share in each quartile of one feature, a reading of what the forest uses.

    Args:
        rows: The feature table.
        feature: The feature.

    Returns:
        One row per quartile, lowest first, with its range, its attempts and its share.

    >>> [r["verified"] for r in by_quartile(
    ...     [{"x": v, "verified": v > 2} for v in (1, 2, 3, 4)], "x")]
    [0, 0, 1, 1]
    """
    known = sorted((r[feature], r["verified"]) for r in rows if r[feature] is not None)
    out = []
    for q in range(4):
        part = known[q * len(known) // 4 : (q + 1) * len(known) // 4]
        out.append({"table": "quartile", "feature": feature, "quartile": q + 1,
                    "low": round(part[0][0], 4), "high": round(part[-1][0], 4),
                    "attempts": len(part), "verified": sum(v for _, v in part),
                    "share": round(sum(v for _, v in part) / len(part), 4)})  # fmt: skip
    return out


@click.command()
@click.option("--table", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(table: Path, out: Path) -> None:
    """Fit, score and write the results rows, and say whether the criteria pass.

    Args:
        table: The feature table.
        out: The results JSONL.
    """
    rows = with_ranks([json.loads(line) for line in table.read_text().splitlines()])
    labels = [int(r["verified"]) for r in rows]
    results = [{"table": "data", "rows": len(rows), "units": len({r["slug"] for r in rows}),
                "verified": sum(labels)}]  # fmt: skip
    checks = {"grouped_cv": folds(rows), "leave_one_model_out": [r["model"] for r in rows]}
    lead, low = {}, None
    for check, groups in checks.items():
        scores = out_of_fold(rows, groups)
        for name, s in scores.items():
            results.append({"table": "auc", "check": check, "method": name,
                            "auc": round(auc(labels, s), 4)})  # fmt: skip
        lead[check] = auc(labels, scores["forest"]) - auc(labels, scores["layer_scale"])
        if check == "grouped_cv":
            scores_cv = scores
            low, high = bootstrap(rows, scores["forest"], scores["layer_scale"])
            results.append({"table": "lead", "check": check, "lead": round(lead[check], 4),
                            "low": round(low, 4), "high": round(high, 4)})  # fmt: skip
            results += [{"table": "score", "id": r["id"], "forest": round(float(f), 4)}
                        for r, f in zip(rows, scores["forest"], strict=True)]  # fmt: skip
        else:
            results.append({"table": "lead", "check": check, "lead": round(lead[check], 4)})
            for model in sorted(set(groups)):  # each held-out model's own AUC
                idx = [i for i, g in enumerate(groups) if g == model]
                for name in ("layer_scale", "forest"):
                    results.append({"table": "held_out_model", "model": model, "method": name,
                                    "auc": round(auc([labels[i] for i in idx],
                                                     scores[name][idx]), 4)})  # fmt: skip
    results += savings(labels, scores_cv)
    results += [*by_quartile(rows, "lookahead_kl"), *by_quartile(rows, "max_activation_rank")]
    _, model = forest_scores(rows, rows, SETS["forest"])
    for importance, feature in model.variable_importances()["MEAN_DECREASE_IN_AUC_1_VS_OTHERS"]:
        results.append({"table": "importance", "feature": feature,
                        "mean_decrease_in_auc": round(float(importance), 5)})  # fmt: skip
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in results))
    passed = all(v >= MARGIN for v in lead.values()) and low is not None and low > 0
    click.echo(f"lead over layer_scale: {lead}; passes: {passed}")


if __name__ == "__main__":
    main()
