"""Analysis 2 of what-predicts-verification: do cheap statistics find poles of one kind (#3536)?

Each pole is one row: the features of its latest attempt that are known before review. Its
kind is the coarse code of its latest explanation in the frozen codebook
(``docs/codebook/codes-v0.1.jsonl``). A random forest learns the kind on the training poles.
Then each held-out pole's ``k`` nearest training poles, by the forest's distance, vote. The
issue fixed two baselines before the run. One is a random guess at the training shares. The
other is the majority kind of the same model and layer.

The criterion was posted on #3536 before the run. Analysis 2 passes if the vote beats both
baselines, with the 95% bootstrap interval of each difference above 0, on five folds.

Run:

    uv run --with ydf python scripts/verify_neighbours.py \\
        --table papers/what-predicts-verification/results-features.jsonl \\
        --codes docs/codebook/codes-v0.1.jsonl \\
        --out papers/what-predicts-verification/results-neighbours.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_forest import EVIDENCE, FOLDS, SEED, TREES, _columns, folds  # noqa: E402

K = 5  # the voters, fixed before the run; 1 and 10 are reported too
RESAMPLES = 2000
# The unit's features, known before review. The proposer's own lookahead claim is left out,
# since it comes from the explanation that the kind is read from.
FEATURES = ["model", "depth", "log_max_activation", *[n for n in EVIDENCE if n != "is_lookahead"]]


def poles(table: list[dict], codes: dict[str, dict]) -> list[dict]:
    """One row per pole: its latest attempt's features, and that attempt's coarse code.

    Args:
        table: The feature table, one row per attempt.
        codes: The codebook dataset, by record ID.

    Returns:
        The rows, sorted by pole, each with its ``kind``.

    Examples:
        >>> table = [{"slug": "a", "timestamp": "1", "id": "a1"},
        ...          {"slug": "a", "timestamp": "2", "id": "a2"}]
        >>> poles(table, {"a1": {"coarse": "token"}, "a2": {"coarse": "chunk"}})[0]["kind"]
        'chunk'
    """
    latest: dict[str, dict] = {}
    for row in table:
        if row["id"] in codes and row["timestamp"] >= latest.get(row["slug"], {}).get(
            "timestamp", ""
        ):
            latest[row["slug"]] = row
    return [latest[s] | {"kind": codes[latest[s]["id"]]["coarse"]} for s in sorted(latest)]


def vote(distances: np.ndarray, kinds: list[str], k: int) -> str:
    """The kind that a held-out pole's ``k`` nearest training poles vote for.

    A tie goes to the kind whose voters are nearer, by the sum of their distances.

    Args:
        distances: The pole's distance to each training pole.
        kinds: Each training pole's kind.
        k: The voters.

    Returns:
        The winning kind.

    Examples:
        >>> vote(np.array([0.1, 0.2, 0.3, 0.9]), ["a", "b", "b", "a"], 3)
        'b'
        >>> vote(np.array([0.1, 0.5]), ["a", "b"], 2)  # a tie: "a" is nearer
        'a'
    """
    nearest = np.argsort(distances, kind="stable")[:k]
    count, near = Counter(), defaultdict(float)
    for i in nearest:
        count[kinds[i]] += 1
        near[kinds[i]] += float(distances[i])
    return min(count, key=lambda kind: (-count[kind], near[kind], kind))


def layer_majority(train: list[dict], pole: dict, fallback: str) -> str:
    """The commonest kind among the training poles of ``pole``'s model and layer.

    Args:
        train: The training poles.
        pole: The held-out pole.
        fallback: The kind when no training pole shares the layer.

    Returns:
        The kind, with ties broken by name.

    Examples:
        >>> train = [{"model": "m", "layer": 1, "kind": k} for k in "abb"]
        >>> layer_majority(train, {"model": "m", "layer": 1}, "z")
        'b'
        >>> layer_majority(train, {"model": "m", "layer": 2}, "z")
        'z'
    """
    count = Counter(
        r["kind"] for r in train if (r["model"], r["layer"]) == (pole["model"], pole["layer"])
    )
    if not count:
        return fallback
    return min(count, key=lambda kind: (-count[kind], kind))


def chance(train: list[dict]) -> float:
    """The expected accuracy of a guess drawn from the training shares: the sum of p².

    Args:
        train: The training poles.

    Returns:
        The expected accuracy.

    Examples:
        >>> chance([{"kind": "a"}, {"kind": "a"}, {"kind": "b"}, {"kind": "b"}])
        0.5
    """
    count = Counter(r["kind"] for r in train)
    return sum((n / len(train)) ** 2 for n in count.values())


# long-function: one fold loop that keeps each method's predictions side by side
def out_of_fold(rows: list[dict], groups: list, ks=(1, K, 10)) -> dict:
    """Each method's out-of-fold prediction for each pole, and the chance accuracy.

    Args:
        rows: The poles.
        groups: Each pole's held-out group (a fold, or a model).
        ks: The numbers of voters to report.

    Returns:
        ``{"knn<k>": [...], "forest": [...], "layer": [...], "majority": [...]}`` with one
        kind per pole, and ``"chance"``: one expected accuracy per pole.
    """
    import ydf

    out: dict = {
        name: [None] * len(rows)
        for name in [*(f"knn{k}" for k in ks), "forest", "layer", "majority"]
    }
    out["chance"] = [0.0] * len(rows)
    for group in sorted(set(groups), key=str):
        test = [i for i, g in enumerate(groups) if g == group]
        train = [rows[i] for i, g in enumerate(groups) if g != group]
        # Step 1: the forest learns the kind on the training poles alone.
        data = _columns(train, FEATURES) | {"kind": np.array([r["kind"] for r in train])}
        learner = ydf.RandomForestLearner(
            label="kind", num_trees=TREES, random_seed=SEED, num_threads=1
        )
        model = learner.train(data, verbose=0)
        held = [rows[i] for i in test]
        # YDF's distance asks for the label's column but doesn't read it: a placeholder.
        filler = {"kind": np.array([train[0]["kind"]] * len(held))}
        both = {"kind": np.array([train[0]["kind"]] * len(train))}
        distances = np.asarray(model.distance(_columns(held, FEATURES) | filler,
                                              _columns(train, FEATURES) | both))  # fmt: skip
        predicted = model.predict(_columns(held, FEATURES))
        labels = model.label_classes()
        kinds = [r["kind"] for r in train]
        majority = min(Counter(kinds), key=lambda kind: (-kinds.count(kind), kind))
        # Step 2: each held-out pole's vote, the forest's own guess and the baselines.
        for j, i in enumerate(test):
            for k in ks:
                out[f"knn{k}"][i] = vote(distances[j], kinds, k)
            out["forest"][i] = labels[int(np.argmax(predicted[j]))]
            out["layer"][i] = layer_majority(train, rows[i], majority)
            out["majority"][i] = majority
            out["chance"][i] = chance(train)
    return out


def interval(hits_a: np.ndarray, hits_b: np.ndarray, seed: int = SEED) -> tuple[float, float]:
    """A 95% bootstrap interval for accuracy(a) − accuracy(b), resampling poles.

    Args:
        hits_a: 1 where method a was right, else 0 (or its expected accuracy).
        hits_b: The same for method b.
        seed: The resampling's seed.

    Returns:
        The 2.5% and 97.5% points.

    Examples:
        >>> interval(np.ones(50), np.zeros(50))
        (1.0, 1.0)
    """
    rng = np.random.default_rng(seed)
    n = len(hits_a)
    diffs = [
        float(np.mean(hits_a[idx] - hits_b[idx]))
        for idx in (rng.integers(0, n, n) for _ in range(RESAMPLES))
    ]
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def summary(rows: list[dict], predicted: dict) -> dict:
    """Each method's accuracy, the criterion's two differences, and the per-kind recall.

    Args:
        rows: The poles.
        predicted: :func:`out_of_fold`'s result.

    Returns:
        The accuracies, the differences with their intervals, whether it passes, the
        recall of the k-NN vote for each kind, and its confusion matrix.
    """
    truth = [r["kind"] for r in rows]
    hits = {name: np.array([float(p == t) for p, t in zip(kinds, truth, strict=True)])
            for name, kinds in predicted.items() if name != "chance"}  # fmt: skip
    hits["chance"] = np.array(predicted["chance"])
    knn = hits[f"knn{K}"]
    diffs = {}
    for base in ("chance", "layer"):
        low, high = interval(knn, hits[base])
        diffs[base] = {"diff": float(np.mean(knn - hits[base])), "low": low, "high": high}
    confusion: dict[str, Counter] = defaultdict(Counter)
    for t, p in zip(truth, predicted[f"knn{K}"], strict=True):
        confusion[t][p] += 1
    return {
        "poles": len(rows),
        "accuracy": {name: float(np.mean(h)) for name, h in hits.items()},
        "differences": diffs,
        "passes": all(d["low"] > 0 for d in diffs.values()),
        "recall": {
            kind: confusion[kind][kind] / sum(confusion[kind].values())
            for kind in sorted(confusion)
        },
        "confusion": {kind: dict(sorted(confusion[kind].items())) for kind in sorted(confusion)},
        "shares": {kind: n / len(rows) for kind, n in sorted(Counter(truth).items())},
    }


@click.command()
@click.option(
    "--table", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--codes", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(table: Path, codes: Path, out: Path) -> None:
    """Run analysis 2 on five folds and on held-out models, and write the results.

    Args:
        table: The feature table.
        codes: The codebook dataset.
        out: The JSON to write.
    """
    rows = poles(
        [json.loads(line) for line in table.read_text().splitlines() if line.strip()],
        {
            json.loads(line)["id"]: json.loads(line)
            for line in codes.read_text().splitlines()
            if line.strip()
        },
    )
    checks = {"grouped_cv": folds(rows, FOLDS), "leave_one_model_out": [r["model"] for r in rows]}
    result = {"codebook": "0.1", "k": K, "features": FEATURES}
    for name, groups in checks.items():
        result[name] = summary(rows, out_of_fold(rows, groups))
        a = result[name]["accuracy"]
        line = ", ".join(f"{m} {a[m]:.3f}" for m in (f"knn{K}", "layer", "chance", "forest"))
        click.echo(f"{name}: {line}; passes {result[name]['passes']}")
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
