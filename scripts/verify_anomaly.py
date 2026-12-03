"""Analysis 3 of what-predicts-verification: a distance and an anomaly score with no label (#3536).

The poles and features are analysis 2's (``verify_neighbours``): one row per pole, with the
unit features of its latest attempt. Neither the verdict nor the kind is a feature. Two
scores, each out of fold on the same five folds by pole:

1. **Isolation forest.** YDF's isolation forest, fitted on the training poles. A held-out
   pole's score is its anomaly score.
2. **Breiman's unsupervised forest.** A random forest learns the training poles against a
   synthetic copy that permutes each column apart. ``--draws`` forests, one for each copy,
   have their distances averaged (Shi & Horvath, 2006, average at least five). A held-out
   pole's outlyingness is the mean averaged distance to its :data:`K` nearest training poles.

The criterion was posted on #3536 before the run. There are four tests at α = 0.05/4:

- each score's AUC for "the pole has a VERIFIED attempt", which passes when the 98.75%
  bootstrap interval excludes 0.5;
- each score's top tenth against the rest, by kind, which passes when Cramér's V has a
  permutation p below 0.0125.

Run:

    uv run --with ydf python scripts/verify_anomaly.py \\
        --table papers/what-predicts-verification/results-features.jsonl \\
        --codes docs/codebook/codes-v0.1.jsonl \\
        --out papers/what-predicts-verification/results-anomaly.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_forest import SEED, TREES, _columns, folds  # noqa: E402
from verify_neighbours import FEATURES, poles  # noqa: E402

K = 5  # the nearest training poles that set the outlyingness
ALPHA = 0.05 / 4  # four tests, Bonferroni
RESAMPLES = 2000
TOP = 0.10  # the top tenth by score


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """The area under the ROC curve: the chance that a positive outscores a negative.

    Ties count half.

    Args:
        scores: One score per pole.
        labels: 1 for a pole with a VERIFIED attempt, else 0.

    Returns:
        The AUC.

    Examples:
        >>> auc(np.array([3.0, 2.0, 1.0]), np.array([1, 0, 0]))
        1.0
        >>> auc(np.array([1.0, 1.0]), np.array([1, 0]))
        0.5
    """
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks over ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels.sum()
    neg = len(labels) - pos
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auc_interval(scores: np.ndarray, labels: np.ndarray, seed: int = SEED) -> tuple[float, float]:
    """The bootstrap interval of the AUC at level 1 − :data:`ALPHA`, resampling poles.

    Args:
        scores: One score per pole.
        labels: 1 for a pole with a VERIFIED attempt, else 0.
        seed: The resampling's seed.

    Returns:
        The lower and upper points.
    """
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(scores), len(scores))
        if 0 < labels[pick].sum() < len(pick):  # both classes are needed
            values.append(auc(scores[pick], labels[pick]))
    return (float(np.quantile(values, ALPHA / 2)), float(np.quantile(values, 1 - ALPHA / 2)))


def cramers_v(top: np.ndarray, kinds: list[str]) -> float:
    """Cramér's V between being in the top tenth and the kind.

    Args:
        top: True for a pole in the top tenth by score.
        kinds: Each pole's kind.

    Returns:
        V, from 0 (no association) to 1.

    Examples:
        >>> cramers_v(np.array([True, True, False, False]), ["a", "a", "b", "b"])
        1.0
    """
    names = sorted(set(kinds))
    table = np.array([[sum(1 for t, k in zip(top, kinds, strict=True) if t == side and k == name)
                       for name in names] for side in (True, False)], float)  # fmt: skip
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((table - expected) ** 2 / expected)
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def kind_test(scores: np.ndarray, kinds: list[str], seed: int = SEED) -> dict:
    """The top tenth by score against the rest, by kind: V and its permutation p.

    Args:
        scores: One score per pole.
        kinds: Each pole's kind.
        seed: The shuffles' seed.

    Returns:
        ``{"v", "p", "over"}``: V, p, and the kinds most over-represented in the top tenth.
    """
    cut = np.quantile(scores, 1 - TOP)
    top = scores >= cut
    observed = cramers_v(top, kinds)
    rng = np.random.default_rng(seed)
    beat = sum(cramers_v(rng.permutation(top), kinds) >= observed for _ in range(RESAMPLES))
    share_top = Counter(k for k, t in zip(kinds, top, strict=True) if t)
    share_all = Counter(kinds)
    lift = {k: (share_top[k] / top.sum()) / (share_all[k] / len(kinds)) for k in share_all}
    over = sorted(lift, key=lambda k: -lift[k])[:3]
    return {"v": round(observed, 4), "p": (beat + 1) / (RESAMPLES + 1),
            "over": {k: round(lift[k], 2) for k in over}}  # fmt: skip


def synthetic(data: dict, rng) -> dict:
    """Breiman's synthetic copy: each column permuted apart, so the columns are independent.

    Args:
        data: YDF's columns.
        rng: The generator.

    Returns:
        The permuted columns.
    """
    return {name: rng.permutation(column) for name, column in data.items()}


def outlyingness(draws: list[np.ndarray]) -> np.ndarray:
    """Each held-out pole's mean distance to its :data:`K` nearest training poles.

    The distances of the synthetic draws are averaged first.

    Args:
        draws: One matrix for each draw, with a row for each held-out pole and a column for
            each training pole.

    Returns:
        One outlyingness for each held-out pole.

    Examples:
        >>> outlyingness([np.array([[0.0, 2.0]]), np.array([[2.0, 2.0]])]).tolist()
        [1.0]
    """
    averaged = np.mean(draws, axis=0)
    return np.sort(averaged, axis=1)[:, :K].mean(axis=1)


def scores_out_of_fold(
    rows: list[dict], groups: list[int], draws: int = 1
) -> dict:  # long-function: two scores per fold
    """Each pole's isolation and outlyingness scores, from models that never saw it.

    Args:
        rows: The poles.
        groups: Each pole's fold.
        draws: The synthetic copies, one forest each.

    Returns:
        ``{"isolation": array, "outlyingness": array}``, one value per pole.
    """
    import ydf

    out = {"isolation": np.zeros(len(rows)), "outlyingness": np.zeros(len(rows))}
    rng = np.random.default_rng(SEED)
    for group in sorted(set(groups)):
        test = [i for i, g in enumerate(groups) if g == group]
        train = [rows[i] for i, g in enumerate(groups) if g != group]
        held = [rows[i] for i in test]
        data = _columns(train, FEATURES)
        # Step 1: the isolation forest, on the training poles alone.
        isolation = ydf.IsolationForestLearner(
            num_trees=TREES, random_seed=SEED, num_threads=1
        ).train(data, verbose=0)
        out["isolation"][test] = np.asarray(isolation.predict(_columns(held, FEATURES)))
        # Step 2: Breiman's forest, real poles against their permuted copy.
        # Each synthetic draw gets its own forest, and the distances are averaged.
        distances = []
        for _ in range(draws):
            fake = synthetic(data, rng)
            both = {n: np.concatenate([data[n], fake[n]]) for n in FEATURES}
            both["real"] = np.array([1] * len(train) + [0] * len(train))
            forest = ydf.RandomForestLearner(
                label="real", num_trees=TREES, random_seed=SEED, num_threads=1
            ).train(both, verbose=0)
            filler = {"real": np.ones(len(held), int)}
            distances.append(np.asarray(forest.distance(
                _columns(held, FEATURES) | filler, data | {"real": np.ones(len(train), int)}
            )))  # fmt: skip
        out["outlyingness"][test] = outlyingness(distances)
    return out


def summary(rows: list[dict], scored: dict) -> dict:
    """The four pre-registered tests, and each score's pass rate by quintile.

    Args:
        rows: The poles, each with ``passed`` and ``kind``.
        scored: The out-of-fold scores.

    Returns:
        One entry per score, and ``"structure"``: whether any test passed.
    """
    labels = np.array([1 if r["passed"] else 0 for r in rows])
    kinds = [r["kind"] for r in rows]
    result: dict = {"poles": len(rows), "passed": int(labels.sum()), "alpha": ALPHA}
    for name, scores in scored.items():
        low, high = auc_interval(scores, labels)
        kind = kind_test(scores, kinds)
        edges = np.quantile(scores, [0.2, 0.4, 0.6, 0.8])
        quintile = np.searchsorted(edges, scores, side="right")
        rates = [round(float(labels[quintile == q].mean()), 4) for q in range(5)]
        result[name] = {
            "auc": round(auc(scores, labels), 4),
            "auc_interval": [round(low, 4), round(high, 4)],
            "auc_passes": not low <= 0.5 <= high,
            "kind": kind,
            "kind_passes": kind["p"] < ALPHA,
            "pass_rate_by_quintile": rates,
        }
    result["structure"] = any(result[n]["auc_passes"] or result[n]["kind_passes"] for n in scored)
    return result


@click.command()
@click.option("--table", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--codes", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--draws", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(table: Path, codes: Path, draws: int, out: Path) -> None:
    """Score each pole out of fold, run the four tests, and write the result.

    Args:
        table: The feature table, one row per attempt.
        codes: The codebook dataset.
        draws: The synthetic copies in each fold.
        out: Where the JSON result goes.
    """
    attempts = [json.loads(line) for line in table.open()]
    coded = {r["id"]: r for r in map(json.loads, codes.open())}
    rows = poles(attempts, coded)
    verified = {r["slug"] for r in attempts if r.get("verified")}
    for row in rows:
        row["passed"] = row["slug"] in verified
    scored = scores_out_of_fold(rows, folds(rows), draws)
    result = summary(rows, scored)
    out.write_text(json.dumps(result, indent=1) + "\n")
    click.echo(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
